//! Clean-Room **Thermal `D3Q7` + `D3Q19` Boussinesq GPU-Native LBM** (`De Vahl Davis 3D`,
//! `Pr = 0.71`) resident on `wgpu / WGSL` with single-buffer `Esoteric-Pull` + `FP16S`
//! (`pack2x16float`) for BOTH momentum (`38 B/cell`) and thermal (`14 B/cell`) distributions.
//!
//! ## Formulation (Guo et al. 2002; Ginzburg 2005; Krüger et al. 2017)
//! - **Momentum (`D3Q19`):** Shifted `FP16S` (`g_q = f_q - w_q`), Two-Relaxation-Time (`TRT`,
//!   `Lambda = 1/4`), exact second-order Guo (2002) Boussinesq buoyancy forcing
//!   `F_y = rho * g_beta * (T - T_ref)` (`T_ref = 0`, `Delta T = 1`).
//! - **Thermal (`D3Q7`, `c_{s,T}^2 = 1/4`):** `w_0 = 1/4`, `w_{1..6} = 1/8`, linear advection-diffusion
//!   equilibrium `h_q^{eq}(T, u) = w_q^T * T * (1 + 4 (c_q . u))`, relaxation `tau_T = 4*alpha + 0.5`.
//! - **Thermal Wall BCs:**
//!   - Hot (`x = 0`, `T = +0.5`) & Cold (`x = nx - 1`, `T = -0.5`): 2nd-order anti-bounce-back
//!     `h_{opp(q)}^{out} = -h_q^{in} + 2 w_q^T T_w` (places exact Dirichlet boundary at `x = 0.5`
//!     and `x = nx - 1.5`, giving exact `L_eff = nx - 2`).
//!   - Top/Bottom (`y = 0, ny - 1`) & Front/Back (`z = 0, nz - 1`): Adiabatic bounce-back
//!     (`dT/dn = 0`, identically zero wall heat flux).
//! - **VRAM Budget:** `38` (`f_buf`) + `14` (`h_buf`) + `1` (`flags`) + `16` (`macro`) + `4` (`T`)
//!   = **`73.0 B/cell`** (`18.25 MiB` at `64^3`, `146.0 MiB` at `128^3`).
//! - **3D Benchmark Reference (`Pr = 0.71`):** Tric, Labrosse & Betrouni (2000), *Int. J. Heat
//!   Mass Transfer* 43, 4043–4056: `Nu_mean(Ra=1e4) = 2.0542`, `Nu_mean(Ra=1e5) = 4.3370`.

use std::time::Instant;

use crate::lbm_gpu::{LbmConfig, LbmPreset, LbmRunReport, D3Q19_C, D3Q19_W, FLAG_FLUID, FLAG_WALL};

/// Cell flag: isothermal hot wall (`x = 0`, `T = +0.5`, no-slip).
pub const FLAG_WALL_HOT: u8 = 6;
/// Cell flag: isothermal cold wall (`x = nx - 1`, `T = -0.5`, no-slip).
pub const FLAG_WALL_COLD: u8 = 7;

/// D3Q7 lattice weights (`c_{s,T}^2 = 1/4`).
pub const D3Q7_W: [f32; 7] = [0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125];

/// Extracted 3D natural-convection heat transfer & thermal conservation metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbmThermalMetrics {
    pub rayleigh: f64,
    pub prandtl: f64,
    pub tau_t: f32,
    /// Mean hot-wall Nusselt number (`x = 0.5`, 2nd-order 3-point one-sided gradient).
    pub nu_hot: f64,
    /// Mean cold-wall Nusselt number (`x = nx - 1.5`).
    pub nu_cold: f64,
    /// Mid-plane (`z = nz / 2`) hot-wall Nusselt number.
    pub nu_midplane: f64,
    /// Reference 3D cubic cavity mean `Nu` (Tric, Labrosse & Betrouni 2000, `Pr = 0.71`).
    pub nu_ref_3d: f64,
    /// Relative percentage error `100 * |nu_hot - nu_ref_3d| / nu_ref_3d`.
    pub nu_err_pct: f64,
    /// Global hot-vs-cold heat-flux balance drift `|nu_hot - nu_cold| / nu_avg`.
    pub energy_drift: f64,
    /// Domain bulk mean temperature shift `|mean(T_fluid) - T_ref| / Delta_T`.
    pub bulk_temp_drift: f64,
    pub t_min: f64,
    pub t_max: f64,
}

/// Reference 3D cubic differentially heated cavity mean `Nu` (`Pr = 0.71`, Tric et al. 2000).
#[must_use]
pub fn reference_dvd3d_nu(rayleigh: f64) -> f64 {
    const ANCHORS: [(f64, f64); 4] = [
        (1.0e3, 1.0700),
        (1.0e4, 2.0542),
        (1.0e5, 4.3370),
        (1.0e6, 8.6407),
    ];
    let ra = rayleigh.clamp(1.0e3, 1.0e6);
    for w in ANCHORS.windows(2) {
        if ra >= w[0].0 && ra <= w[1].0 {
            let t = (ra.ln() - w[0].0.ln()) / (w[1].0.ln() - w[0].0.ln());
            return (w[0].1.ln() + t * (w[1].1.ln() - w[0].1.ln())).exp();
        }
    }
    4.3370
}

/// Derived lattice thermal & buoyancy parameters for `De Vahl Davis 3D`.
#[derive(Debug, Clone, Copy)]
pub struct ThermalLatticeParams {
    pub l_eff: f32,
    pub nu: f32,
    pub alpha: f32,
    pub tau_nu: f32,
    pub tau_t: f32,
    pub g_beta: f32,
}

/// Compute consistent `(nu, alpha, tau_nu, tau_t, g_beta)` from `(nx, Ra, Pr, u_char)`.
#[must_use]
pub fn compute_thermal_params(cfg: &LbmConfig) -> ThermalLatticeParams {
    let l_eff = (cfg.nx.saturating_sub(2)).max(2) as f64;
    let ra = cfg.rayleigh.max(100.0);
    let pr = cfg.prandtl.max(0.05);
    let u_b = f64::from(cfg.u_char);
    let nu = u_b * l_eff * (pr / ra).sqrt();
    let alpha = nu / pr;
    let g_beta = (u_b * u_b) / l_eff; // Delta_T = 1.0
    ThermalLatticeParams {
        l_eff: l_eff as f32,
        nu: nu as f32,
        alpha: alpha as f32,
        tau_nu: (3.0 * nu + 0.5) as f32,
        tau_t: (4.0 * alpha + 0.5) as f32,
        g_beta: g_beta as f32,
    }
}

/// Build cell flags for 3D cubic De Vahl Davis cavity (`x=0` hot, `x=nx-1` cold, others adiabatic).
#[must_use]
pub fn build_dvd3d_flags(nx: usize, ny: usize, nz: usize) -> Vec<u8> {
    let mut flags = vec![FLAG_FLUID; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let c = x + nx * (y + ny * z);
                let inner_yz = y > 0 && y + 1 < ny && z > 0 && z + 1 < nz;
                if x == 0 && inner_yz {
                    flags[c] = FLAG_WALL_HOT;
                } else if x + 1 == nx && inner_yz {
                    flags[c] = FLAG_WALL_COLD;
                } else if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz {
                    flags[c] = FLAG_WALL;
                }
            }
        }
    }
    flags
}

/// Extract 2nd-order hot/cold/mid-plane Nusselt numbers and energy balance drift from `T`.
#[must_use]
pub fn extract_dvd3d_metrics(
    cfg: &LbmConfig,
    tp: ThermalLatticeParams,
    temp: &[f32],
    flags: &[u8],
) -> LbmThermalMetrics {
    let nx = cfg.nx;
    let ny = cfg.ny;
    let nz = cfg.nz;
    let l_eff = f64::from(tp.l_eff);
    let t_hot = 0.5_f64;
    let t_cold = -0.5_f64;

    let mut nu_hot_sum = 0.0_f64;
    let mut nu_cold_sum = 0.0_f64;
    let mut nu_mid_sum = 0.0_f64;
    let mut count_wall = 0_usize;
    let mut count_mid = 0_usize;
    let k_mid = nz / 2;

    for z in 1..nz.saturating_sub(1) {
        for y in 1..ny.saturating_sub(1) {
            // 2nd-order 3-point one-sided derivative at x = 0.5 (anti-bounce-back boundary)
            let t1 = f64::from(temp[1 + nx * (y + ny * z)]);
            let t2 = f64::from(temp[2 + nx * (y + ny * z)]);
            let grad_hot = (8.0 / 3.0) * t_hot - 3.0 * t1 + (1.0 / 3.0) * t2;
            let nu_h = l_eff * grad_hot;
            nu_hot_sum += nu_h;

            // Symmetric 2nd-order derivative at cold wall x = nx - 1.5
            let tm1 = f64::from(temp[(nx - 2) + nx * (y + ny * z)]);
            let tm2 = f64::from(temp[(nx - 3) + nx * (y + ny * z)]);
            let grad_cold = -((8.0 / 3.0) * t_cold - 3.0 * tm1 + (1.0 / 3.0) * tm2);
            nu_cold_sum += l_eff * grad_cold;
            count_wall += 1;

            if z == k_mid {
                nu_mid_sum += nu_h;
                count_mid += 1;
            }
        }
    }

    let nu_hot = nu_hot_sum / count_wall.max(1) as f64;
    let nu_cold = nu_cold_sum / count_wall.max(1) as f64;
    let nu_midplane = nu_mid_sum / count_mid.max(1) as f64;
    let nu_ref = reference_dvd3d_nu(cfg.rayleigh);
    let nu_err_pct = 100.0 * (nu_hot - nu_ref).abs() / nu_ref.max(1e-12);
    let nu_avg = (0.5 * (nu_hot + nu_cold)).abs().max(1e-12);
    let energy_drift = (nu_hot - nu_cold).abs() / nu_avg;

    let mut t_sum = 0.0_f64;
    let mut n_fl = 0_usize;
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for (c, &tv) in temp.iter().enumerate() {
        if flags[c] == FLAG_FLUID {
            let v = f64::from(tv);
            t_sum += v;
            n_fl += 1;
            t_min = t_min.min(v);
            t_max = t_max.max(v);
        }
    }
    let bulk_temp_drift = if n_fl > 0 {
        (t_sum / n_fl as f64).abs()
    } else {
        0.0
    };

    LbmThermalMetrics {
        rayleigh: cfg.rayleigh,
        prandtl: cfg.prandtl,
        tau_t: tp.tau_t,
        nu_hot,
        nu_cold,
        nu_midplane,
        nu_ref_3d: nu_ref,
        nu_err_pct,
        energy_drift,
        bulk_temp_drift,
        t_min,
        t_max,
    }
}

fn extract_midplane_scalar(nx: usize, ny: usize, nz: usize, vals: &[f32]) -> Vec<f32> {
    let k = nz / 2;
    let mut slice = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            slice.push(vals[i + nx * (j + ny * k)]);
        }
    }
    slice
}

// ============================================================================
// WGSL Shaders: Fused D3Q19 (TRT + Guo Buoyancy) + D3Q7 (Thermal Esoteric-Pull FP16S)
// ============================================================================

#[cfg(feature = "gpu")]
const LBM_THERMAL_INIT_WGSL: &str = r#"
struct TInitParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_pairs: u32,
    plane_words: u32,
    l_eff: f32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> p: TInitParams;
@group(0) @binding(1) var<storage, read> flags_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> f_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> h_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> macro_buf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> temp_buf: array<f32>;

fn read_flag(idx: u32) -> u32 {
    let word = flags_packed[idx >> 2u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn init_temp(x: u32, fl: u32) -> f32 {
    if (fl == 6u) { return 0.5; }
    if (fl == 7u) { return -0.5; }
    let t = 0.5 - (f32(x) - 0.5) / max(p.l_eff, 1.0);
    return clamp(t, -0.5, 0.5);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    let y = gid.y;
    let z = gid.z;
    if (g >= p.n_pairs || y >= p.ny || z >= p.nz) {
        return;
    }
    let idx = g + p.n_pairs * (y + p.ny * z);
    let pw = p.plane_words;
    let x0 = 2u * g;
    let x1 = x0 + 1u;
    let c0 = x0 + p.nx * (y + p.ny * z);
    let c1 = x1 + p.nx * (y + p.ny * z);
    let fl0 = read_flag(c0);
    let fl1 = read_flag(c1);

    // Zero velocity initial state -> shifted D3Q19 g_q = 0 identically
    let zpack = pack2x16float(vec2<f32>(0.0, 0.0));
    for (var q: u32 = 0u; q < 19u; q = q + 1u) {
        f_buf[q * pw + idx] = zpack;
    }
    macro_buf[c0] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    macro_buf[c1] = vec4<f32>(1.0, 0.0, 0.0, 0.0);

    // Linear conduction initial temperature field accelerates natural convection spin-up
    let t0 = init_temp(x0, fl0);
    let t1 = init_temp(x1, fl1);
    temp_buf[c0] = t0;
    temp_buf[c1] = t1;

    let h0_pack = pack2x16float(vec2<f32>(0.25 * t0, 0.25 * t1));
    let h1_pack = pack2x16float(vec2<f32>(0.125 * t0, 0.125 * t1));
    h_buf[idx] = h0_pack;
    h_buf[1u * pw + idx] = h1_pack;
    h_buf[2u * pw + idx] = h1_pack;
    h_buf[3u * pw + idx] = h1_pack;
    h_buf[4u * pw + idx] = h1_pack;
    h_buf[5u * pw + idx] = h1_pack;
    h_buf[6u * pw + idx] = h1_pack;
}
"#;

#[cfg(feature = "gpu")]
const LBM_THERMAL_STEP_WGSL: &str = r#"
struct TStepParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_pairs: u32,
    plane_words: u32,
    parity: u32,
    sub_pass: u32,
    write_macro: u32,
    tau_nu: f32,
    tau_t: f32,
    g_beta: f32,
    smag_c2_18: f32,
}

struct Pop19 {
    g0: f32,
    g1: f32, g2: f32,
    g3: f32, g4: f32,
    g5: f32, g6: f32,
    g7: f32, g8: f32,
    g9: f32, g10: f32,
    g11: f32, g12: f32,
    g13: f32, g14: f32,
    g15: f32, g16: f32,
    g17: f32, g18: f32,
    mac: vec4<f32>,
}

struct Pop7 {
    h0: f32,
    h1: f32, h2: f32,
    h3: f32, h4: f32,
    h5: f32, h6: f32,
    temp: f32,
}

@group(0) @binding(0) var<uniform> p: TStepParams;
@group(0) @binding(1) var<storage, read> flags_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> f_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> h_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> macro_buf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> temp_buf: array<f32>;

fn read_flag(idx: u32) -> u32 {
    let word = flags_packed[idx >> 2u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn wrap_inc(v: u32, lim: u32) -> u32 {
    let nxt = v + 1u;
    return select(nxt, 0u, nxt >= lim);
}

fn wrap_dec(v: u32, lim: u32) -> u32 {
    return select(v - 1u, lim - 1u, v == 0u);
}

fn pair_idx(g: u32, y: u32, z: u32) -> u32 {
    return g + p.n_pairs * (y + p.ny * z);
}

fn trt_pair(gp: f32, gm: f32, ep: f32, em: f32, wp: f32, wm: f32) -> vec2<f32> {
    let d_plus  = wp * (0.5 * (gp + gm) - 0.5 * (ep + em));
    let d_minus = wm * (0.5 * (gp - gm) - 0.5 * (ep - em));
    return vec2<f32>(gp - d_plus - d_minus, gm - d_plus + d_minus);
}

fn guo_trt_y(sf_odd: f32, sf_even: f32, w: f32, cx: f32, cy: f32, cz: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let cu = cx * ux + cy * uy + cz * uz;
    let s_odd = 3.0 * cy;
    let s_even = -3.0 * uy + 9.0 * cu * cy;
    return w * (sf_odd * s_odd + sf_even * s_even);
}

fn collide_momentum(fl: u32, temp: f32, s: Pop19) -> Pop19 {
    let W0: f32 = 1.0 / 3.0;
    let W1: f32 = 1.0 / 18.0;
    let W2: f32 = 1.0 / 36.0;

    // All walls (adiabatic=1, hot=6, cold=7) are stationary no-slip bounce-back
    if (fl != 0u) {
        return Pop19(
            s.g0,
            s.g2, s.g1, s.g4, s.g3, s.g6, s.g5,
            s.g8, s.g7, s.g10, s.g9, s.g12, s.g11,
            s.g14, s.g13, s.g16, s.g15, s.g18, s.g17,
            vec4<f32>(1.0, 0.0, 0.0, 0.0)
        );
    }

    let drho = s.g0 + s.g1 + s.g2 + s.g3 + s.g4 + s.g5 + s.g6
             + s.g7 + s.g8 + s.g9 + s.g10 + s.g11 + s.g12
             + s.g13 + s.g14 + s.g15 + s.g16 + s.g17 + s.g18;
    let rho = 1.0 + drho;
    let inv_rho = 1.0 / max(rho, 0.25);

    // Guo (2002) Boussinesq buoyancy along +y: F_y = rho * g_beta * T
    let fy = rho * p.g_beta * temp;
    let ux = ((s.g1 - s.g2) + (s.g7 - s.g8) + (s.g9 - s.g10) + (s.g11 - s.g12) + (s.g13 - s.g14)) * inv_rho;
    let uy = ((s.g3 - s.g4) + (s.g7 - s.g8) - (s.g9 - s.g10) + (s.g15 - s.g16) + (s.g17 - s.g18) + 0.5 * fy) * inv_rho;
    let uz = ((s.g5 - s.g6) + (s.g11 - s.g12) - (s.g13 - s.g14) + (s.g15 - s.g16) - (s.g17 - s.g18)) * inv_rho;

    let dr = rho - 1.0;
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    let e0  = W0 * (dr - rho * uu);
    let e1  = W1 * (dr + rho * ( 3.0 * ux + 4.5 * ux * ux - uu));
    let e2  = W1 * (dr + rho * (-3.0 * ux + 4.5 * ux * ux - uu));
    let e3  = W1 * (dr + rho * ( 3.0 * uy + 4.5 * uy * uy - uu));
    let e4  = W1 * (dr + rho * (-3.0 * uy + 4.5 * uy * uy - uu));
    let e5  = W1 * (dr + rho * ( 3.0 * uz + 4.5 * uz * uz - uu));
    let e6  = W1 * (dr + rho * (-3.0 * uz + 4.5 * uz * uz - uu));

    let c7  = ux + uy;
    let e7  = W2 * (dr + rho * ( 3.0 * c7 + 4.5 * c7 * c7 - uu));
    let e8  = W2 * (dr + rho * (-3.0 * c7 + 4.5 * c7 * c7 - uu));
    let c9  = ux - uy;
    let e9  = W2 * (dr + rho * ( 3.0 * c9 + 4.5 * c9 * c9 - uu));
    let e10 = W2 * (dr + rho * (-3.0 * c9 + 4.5 * c9 * c9 - uu));
    let c11 = ux + uz;
    let e11 = W2 * (dr + rho * ( 3.0 * c11 + 4.5 * c11 * c11 - uu));
    let e12 = W2 * (dr + rho * (-3.0 * c11 + 4.5 * c11 * c11 - uu));
    let c13 = ux - uz;
    let e13 = W2 * (dr + rho * ( 3.0 * c13 + 4.5 * c13 * c13 - uu));
    let e14 = W2 * (dr + rho * (-3.0 * c13 + 4.5 * c13 * c13 - uu));
    let c15 = uy + uz;
    let e15 = W2 * (dr + rho * ( 3.0 * c15 + 4.5 * c15 * c15 - uu));
    let e16 = W2 * (dr + rho * (-3.0 * c15 + 4.5 * c15 * c15 - uu));
    let c17 = uy - uz;
    let e17 = W2 * (dr + rho * ( 3.0 * c17 + 4.5 * c17 * c17 - uu));
    let e18 = W2 * (dr + rho * (-3.0 * c17 + 4.5 * c17 * c17 - uu));

    let wp = 1.0 / p.tau_nu;
    let wm = clamp(2.0 - wp, 0.15, 1.95);
    let sf_odd  = (1.0 - 0.5 * wm) * fy;
    let sf_even = (1.0 - 0.5 * wp) * fy;

    let o0  = s.g0 - wp * (s.g0 - e0) + guo_trt_y(sf_odd, sf_even, W0, 0.0, 0.0, 0.0, ux, uy, uz);
    let o12 = trt_pair(s.g1,  s.g2,  e1,  e2,  wp, wm);
    let o34 = trt_pair(s.g3,  s.g4,  e3,  e4,  wp, wm);
    let o56 = trt_pair(s.g5,  s.g6,  e5,  e6,  wp, wm);
    let o78 = trt_pair(s.g7,  s.g8,  e7,  e8,  wp, wm);
    let o9a = trt_pair(s.g9,  s.g10, e9,  e10, wp, wm);
    let obc = trt_pair(s.g11, s.g12, e11, e12, wp, wm);
    let ode = trt_pair(s.g13, s.g14, e13, e14, wp, wm);
    let ofg = trt_pair(s.g15, s.g16, e15, e16, wp, wm);
    let ohi = trt_pair(s.g17, s.g18, e17, e18, wp, wm);

    return Pop19(
        o0,
        o12.x + guo_trt_y(sf_odd, sf_even, W1,  1.0,  0.0,  0.0, ux, uy, uz),
        o12.y + guo_trt_y(sf_odd, sf_even, W1, -1.0,  0.0,  0.0, ux, uy, uz),
        o34.x + guo_trt_y(sf_odd, sf_even, W1,  0.0,  1.0,  0.0, ux, uy, uz),
        o34.y + guo_trt_y(sf_odd, sf_even, W1,  0.0, -1.0,  0.0, ux, uy, uz),
        o56.x + guo_trt_y(sf_odd, sf_even, W1,  0.0,  0.0,  1.0, ux, uy, uz),
        o56.y + guo_trt_y(sf_odd, sf_even, W1,  0.0,  0.0, -1.0, ux, uy, uz),
        o78.x + guo_trt_y(sf_odd, sf_even, W2,  1.0,  1.0,  0.0, ux, uy, uz),
        o78.y + guo_trt_y(sf_odd, sf_even, W2, -1.0, -1.0,  0.0, ux, uy, uz),
        o9a.x + guo_trt_y(sf_odd, sf_even, W2,  1.0, -1.0,  0.0, ux, uy, uz),
        o9a.y + guo_trt_y(sf_odd, sf_even, W2, -1.0,  1.0,  0.0, ux, uy, uz),
        obc.x + guo_trt_y(sf_odd, sf_even, W2,  1.0,  0.0,  1.0, ux, uy, uz),
        obc.y + guo_trt_y(sf_odd, sf_even, W2, -1.0,  0.0, -1.0, ux, uy, uz),
        ode.x + guo_trt_y(sf_odd, sf_even, W2,  1.0,  0.0, -1.0, ux, uy, uz),
        ode.y + guo_trt_y(sf_odd, sf_even, W2, -1.0,  0.0,  1.0, ux, uy, uz),
        ofg.x + guo_trt_y(sf_odd, sf_even, W2,  0.0,  1.0,  1.0, ux, uy, uz),
        ofg.y + guo_trt_y(sf_odd, sf_even, W2,  0.0, -1.0, -1.0, ux, uy, uz),
        ohi.x + guo_trt_y(sf_odd, sf_even, W2,  0.0,  1.0, -1.0, ux, uy, uz),
        ohi.y + guo_trt_y(sf_odd, sf_even, W2,  0.0, -1.0,  1.0, ux, uy, uz),
        vec4<f32>(rho, ux, uy, uz)
    );
}

fn collide_thermal(fl: u32, h: Pop7, u: vec3<f32>) -> Pop7 {
    // Adiabatic wall (fl == 1): zero-flux bounce-back
    if (fl == 1u) {
        return Pop7(h.h0, h.h2, h.h1, h.h4, h.h3, h.h6, h.h5, h.temp);
    }
    // Hot (fl == 6, T=+0.5) or Cold (fl == 7, T=-0.5): 2nd-order anti-bounce-back
    if (fl == 6u || fl == 7u) {
        let tw = select(-0.5, 0.5, fl == 6u);
        let c = 0.25 * tw; // 2 * (1/8) * tw
        return Pop7(
            0.25 * tw,
            -h.h2 + c, -h.h1 + c,
            -h.h4 + c, -h.h3 + c,
            -h.h6 + c, -h.h5 + c,
            tw
        );
    }
    let temp = h.temp;
    let wt = 1.0 / p.tau_t;
    let he0 = 0.25 * temp;
    let he1 = 0.125 * temp * (1.0 + 4.0 * u.x);
    let he2 = 0.125 * temp * (1.0 - 4.0 * u.x);
    let he3 = 0.125 * temp * (1.0 + 4.0 * u.y);
    let he4 = 0.125 * temp * (1.0 - 4.0 * u.y);
    let he5 = 0.125 * temp * (1.0 + 4.0 * u.z);
    let he6 = 0.125 * temp * (1.0 - 4.0 * u.z);
    return Pop7(
        h.h0 - wt * (h.h0 - he0),
        h.h1 - wt * (h.h1 - he1),
        h.h2 - wt * (h.h2 - he2),
        h.h3 - wt * (h.h3 - he3),
        h.h4 - wt * (h.h4 - he4),
        h.h5 - wt * (h.h5 - he5),
        h.h6 - wt * (h.h6 - he6),
        temp
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = 2u * gid.x + p.sub_pass;
    let y = gid.y;
    let z = gid.z;
    if (g >= p.n_pairs || y >= p.ny || z >= p.nz) {
        return;
    }

    let pw = p.plane_words;
    let idx_here = pair_idx(g, y, z);
    let g_next = select(g + 1u, 0u, g + 1u >= p.n_pairs);
    let yp = wrap_inc(y, p.ny);
    let ym = wrap_dec(y, p.ny);
    let zp = wrap_inc(z, p.nz);
    let zm = wrap_dec(z, p.nz);

    let x0 = 2u * g;
    let x1 = x0 + 1u;
    let c0 = x0 + p.nx * (y + p.ny * z);
    let c1 = x1 + p.nx * (y + p.ny * z);
    let fl0 = read_flag(c0);
    let fl1 = read_flag(c1);
    let odd = (p.parity == 1u);

    let idx_yp    = pair_idx(g, yp, z);
    let idx_zp    = pair_idx(g, y, zp);
    let idx_yp_zp = pair_idx(g, yp, zp);
    let idx_yp_zm = pair_idx(g, yp, zm);

    let idx_x0_0  = idx_here;            let idx_x1_0  = pair_idx(g_next, y, z);
    let idx_x0_yp = idx_yp;              let idx_x1_yp = pair_idx(g_next, yp, z);
    let idx_x0_ym = pair_idx(g, ym, z);  let idx_x1_ym = pair_idx(g_next, ym, z);
    let idx_x0_zp = idx_zp;              let idx_x1_zp = pair_idx(g_next, y, zp);
    let idx_x0_zm = pair_idx(g, y, zm);  let idx_x1_zm = pair_idx(g_next, y, zm);

    let p1h = select(1u, 2u, odd);   let p1n = select(2u, 1u, odd);
    let p3h = select(3u, 4u, odd);   let p3n = select(4u, 3u, odd);
    let p5h = select(5u, 6u, odd);   let p5n = select(6u, 5u, odd);

    // --- 1. LOAD D3Q7 Thermal populations & extract T0, T1 ---
    let hw0  = unpack2x16float(h_buf[idx_here]);
    let hv1  = unpack2x16float(h_buf[p1h * pw + idx_here]);
    let hn1a = unpack2x16float(h_buf[p1n * pw + idx_x0_0]);
    let hn1b = unpack2x16float(h_buf[p1n * pw + idx_x1_0]);
    let hv3  = unpack2x16float(h_buf[p3h * pw + idx_here]);
    let hn3  = unpack2x16float(h_buf[p3n * pw + idx_yp]);
    let hv5  = unpack2x16float(h_buf[p5h * pw + idx_here]);
    let hn5  = unpack2x16float(h_buf[p5n * pw + idx_zp]);

    let t0_val = hw0.x + hv1.x + hn1a.y + hv3.x + hn3.x + hv5.x + hn5.x;
    let t1_val = hw0.y + hv1.y + hn1b.x + hv3.y + hn3.y + hv5.y + hn5.y;

    // --- 2. LOAD & COLLIDE D3Q19 Momentum with Guo Boussinesq force ---
    let w0 = unpack2x16float(f_buf[idx_here]);
    let v1  = unpack2x16float(f_buf[p1h * pw + idx_here]);
    let n1a = unpack2x16float(f_buf[p1n * pw + idx_x0_0]);
    let n1b = unpack2x16float(f_buf[p1n * pw + idx_x1_0]);
    let v3  = unpack2x16float(f_buf[p3h * pw + idx_here]);
    let n3  = unpack2x16float(f_buf[p3n * pw + idx_yp]);
    let v5  = unpack2x16float(f_buf[p5h * pw + idx_here]);
    let n5  = unpack2x16float(f_buf[p5n * pw + idx_zp]);

    let p7h = select(7u, 8u, odd);   let p7n = select(8u, 7u, odd);
    let v7  = unpack2x16float(f_buf[p7h * pw + idx_here]);
    let n7a = unpack2x16float(f_buf[p7n * pw + idx_x0_yp]);
    let n7b = unpack2x16float(f_buf[p7n * pw + idx_x1_yp]);

    let p9h = select(9u, 10u, odd);  let p9n = select(10u, 9u, odd);
    let v9  = unpack2x16float(f_buf[p9h * pw + idx_here]);
    let n9a = unpack2x16float(f_buf[p9n * pw + idx_x0_ym]);
    let n9b = unpack2x16float(f_buf[p9n * pw + idx_x1_ym]);

    let pbh = select(11u, 12u, odd); let pbn = select(12u, 11u, odd);
    let vb  = unpack2x16float(f_buf[pbh * pw + idx_here]);
    let nba = unpack2x16float(f_buf[pbn * pw + idx_x0_zp]);
    let nbb = unpack2x16float(f_buf[pbn * pw + idx_x1_zp]);

    let pdh = select(13u, 14u, odd); let pdn = select(14u, 13u, odd);
    let vd  = unpack2x16float(f_buf[pdh * pw + idx_here]);
    let nda = unpack2x16float(f_buf[pdn * pw + idx_x0_zm]);
    let ndb = unpack2x16float(f_buf[pdn * pw + idx_x1_zm]);

    let pfh = select(15u, 16u, odd); let pfn = select(16u, 15u, odd);
    let vf  = unpack2x16float(f_buf[pfh * pw + idx_here]);
    let nf  = unpack2x16float(f_buf[pfn * pw + idx_yp_zp]);

    let phh = select(17u, 18u, odd); let phn = select(18u, 17u, odd);
    let vh  = unpack2x16float(f_buf[phh * pw + idx_here]);
    let nh  = unpack2x16float(f_buf[phn * pw + idx_yp_zm]);

    let o0 = collide_momentum(fl0, t0_val, Pop19(
        w0.x,
        v1.x, n1a.y, v3.x, n3.x, v5.x, n5.x,
        v7.x, n7a.y, v9.x, n9a.y, vb.x, nba.y,
        vd.x, nda.y, vf.x, nf.x, vh.x, nh.x,
        vec4<f32>(1.0, 0.0, 0.0, 0.0)
    ));
    let o1 = collide_momentum(fl1, t1_val, Pop19(
        w0.y,
        v1.y, n1b.x, v3.y, n3.y, v5.y, n5.y,
        v7.y, n7b.x, v9.y, n9b.x, vb.y, nbb.x,
        vd.y, ndb.x, vf.y, nf.y, vh.y, nh.y,
        vec4<f32>(1.0, 0.0, 0.0, 0.0)
    ));

    // --- 3. STORE D3Q19 Momentum (Esoteric-Pull Swap) ---
    f_buf[idx_here] = pack2x16float(vec2<f32>(o0.g0, o1.g0));
    f_buf[p1h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g2, o1.g2));
    f_buf[p1n * pw + idx_x0_0]  = pack2x16float(vec2<f32>(n1a.x, o0.g1));
    f_buf[p1n * pw + idx_x1_0]  = pack2x16float(vec2<f32>(o1.g1, n1b.y));
    f_buf[p3h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g4, o1.g4));
    f_buf[p3n * pw + idx_yp]    = pack2x16float(vec2<f32>(o0.g3, o1.g3));
    f_buf[p5h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g6, o1.g6));
    f_buf[p5n * pw + idx_zp]    = pack2x16float(vec2<f32>(o0.g5, o1.g5));
    f_buf[p7h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g8, o1.g8));
    f_buf[p7n * pw + idx_x0_yp] = pack2x16float(vec2<f32>(n7a.x, o0.g7));
    f_buf[p7n * pw + idx_x1_yp] = pack2x16float(vec2<f32>(o1.g7, n7b.y));
    f_buf[p9h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g10, o1.g10));
    f_buf[p9n * pw + idx_x0_ym] = pack2x16float(vec2<f32>(n9a.x, o0.g9));
    f_buf[p9n * pw + idx_x1_ym] = pack2x16float(vec2<f32>(o1.g9, n9b.y));
    f_buf[pbh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g12, o1.g12));
    f_buf[pbn * pw + idx_x0_zp] = pack2x16float(vec2<f32>(nba.x, o0.g11));
    f_buf[pbn * pw + idx_x1_zp] = pack2x16float(vec2<f32>(o1.g11, nbb.y));
    f_buf[pdh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g14, o1.g14));
    f_buf[pdn * pw + idx_x0_zm] = pack2x16float(vec2<f32>(nda.x, o0.g13));
    f_buf[pdn * pw + idx_x1_zm] = pack2x16float(vec2<f32>(o1.g13, ndb.y));
    f_buf[pfh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g16, o1.g16));
    f_buf[pfn * pw + idx_yp_zp] = pack2x16float(vec2<f32>(o0.g15, o1.g15));
    f_buf[phh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g18, o1.g18));
    f_buf[phn * pw + idx_yp_zm] = pack2x16float(vec2<f32>(o0.g17, o1.g17));

    // --- 4. COLLIDE & STORE D3Q7 Thermal using updated velocity u ---
    let ho0 = collide_thermal(fl0, Pop7(hw0.x, hv1.x, hn1a.y, hv3.x, hn3.x, hv5.x, hn5.x, t0_val), o0.mac.yzw);
    let ho1 = collide_thermal(fl1, Pop7(hw0.y, hv1.y, hn1b.x, hv3.y, hn3.y, hv5.y, hn5.y, t1_val), o1.mac.yzw);

    h_buf[idx_here]             = pack2x16float(vec2<f32>(ho0.h0, ho1.h0));
    h_buf[p1h * pw + idx_here]  = pack2x16float(vec2<f32>(ho0.h2, ho1.h2));
    h_buf[p1n * pw + idx_x0_0]  = pack2x16float(vec2<f32>(hn1a.x, ho0.h1));
    h_buf[p1n * pw + idx_x1_0]  = pack2x16float(vec2<f32>(ho1.h1, hn1b.y));
    h_buf[p3h * pw + idx_here]  = pack2x16float(vec2<f32>(ho0.h4, ho1.h4));
    h_buf[p3n * pw + idx_yp]    = pack2x16float(vec2<f32>(ho0.h3, ho1.h3));
    h_buf[p5h * pw + idx_here]  = pack2x16float(vec2<f32>(ho0.h6, ho1.h6));
    h_buf[p5n * pw + idx_zp]    = pack2x16float(vec2<f32>(ho0.h5, ho1.h5));

    if (p.write_macro != 0u) {
        macro_buf[c0] = o0.mac;
        macro_buf[c1] = o1.mac;
        temp_buf[c0] = ho0.temp;
        temp_buf[c1] = ho1.temp;
    }
}
"#;

// ============================================================================
// GPU Implementation (wgpu / Vulkan / DX12)
// ============================================================================

#[cfg(feature = "gpu")]
mod gpu_thermal_impl {
    use std::sync::mpsc;
    use std::time::Instant;

    use ok_linalg::bytemuck;
    use ok_linalg::pollster;
    use ok_linalg::wgpu;

    use super::*;

    fn pack_flags(flags: &[u8]) -> Vec<u32> {
        let mut out = vec![0_u32; flags.len().div_ceil(4)];
        for (i, &fl) in flags.iter().enumerate() {
            out[i >> 2] |= u32::from(fl) << ((i & 3) * 8);
        }
        out
    }

    fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn build_pipeline(
        device: &wgpu::Device,
        label: &str,
        wgsl: &str,
        bgl: &wgpu::BindGroupLayout,
    ) -> wgpu::ComputePipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[bgl],
            push_constant_ranges: &[],
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    }

    fn map_read_f32(
        device: &wgpu::Device,
        staging: &wgpu::Buffer,
        len: usize,
    ) -> Result<Vec<f32>, String> {
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|e| format!("GPU thermal readback channel error: {e}"))?;
        res.map_err(|e| format!("GPU thermal buffer map failed: {e}"))?;
        let out = {
            let data = slice.get_mapped_range();
            let vals: &[f32] = bytemuck::cast_slice(&data);
            vals[..len].to_vec()
        };
        staging.unmap();
        Ok(out)
    }

    #[allow(clippy::too_many_lines)]
    pub fn run_thermal_gpu(cfg: &LbmConfig, total_start: Instant) -> Result<LbmRunReport, String> {
        let tp = compute_thermal_params(cfg);
        if tp.tau_nu <= 0.502 || tp.tau_t <= 0.502 {
            return Err(format!(
                "thermal LBM unstable relaxation times tau_nu={:.4}, tau_t={:.4}",
                tp.tau_nu, tp.tau_t
            ));
        }

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no compatible Vulkan/DX12 GPU adapter found".to_owned())?;

        let raw_info = adapter.get_info();
        let limits = adapter.limits();
        let total_vram =
            ok_linalg::detect_host_dedicated_vram_bytes(raw_info.vendor, raw_info.device)
                .unwrap_or(0);
        let os_reserve = 1024_u64 * 1024 * 1024;
        let safe_budget = if total_vram > os_reserve {
            (total_vram - os_reserve).min(ok_linalg::gpu::SAFE_VRAM_BUDGET_BYTES)
        } else {
            1024_u64 * 1024 * 1024
        };

        let n_cells = cfg.n_cells();
        let f_bytes = (19_u64 * (n_cells as u64 / 2)) * 4; // 38 B/cell
        let h_bytes = (7_u64 * (n_cells as u64 / 2)) * 4; // 14 B/cell
        let flags_bytes = (n_cells.div_ceil(4) as u64) * 4; // 1 B/cell
        let macro_bytes = (n_cells as u64) * 16; // 16 B/cell
        let temp_bytes = (n_cells as u64) * 4; // 4 B/cell
        let vram_bytes = f_bytes + h_bytes + flags_bytes + macro_bytes + temp_bytes;
        if vram_bytes > safe_budget {
            return Err(format!(
                "Thermal LBM VRAM ({:.1} MiB) exceeds safe budget ({:.1} MiB)",
                vram_bytes as f64 / (1024.0 * 1024.0),
                safe_budget as f64 / (1024.0 * 1024.0)
            ));
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ok-cfd-lbm-thermal-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("GPU thermal device request failed: {e}"))?;

        let flags_host = build_dvd3d_flags(cfg.nx, cfg.ny, cfg.nz);
        let flags_words = pack_flags(&flags_host);

        let flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-flags"),
            size: flags_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&flags_buf, 0, bytemuck::cast_slice(&flags_words));

        let f_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-f"),
            size: f_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let h_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-h"),
            size: h_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let macro_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-macro"),
            size: macro_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let temp_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-temp"),
            size: temp_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let common_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ok-lbm-thermal-bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let init_pl = build_pipeline(&device, "ok-lbm-t-init", LBM_THERMAL_INIT_WGSL, &common_bgl);
        let step_pl = build_pipeline(&device, "ok-lbm-t-step", LBM_THERMAL_STEP_WGSL, &common_bgl);

        let n_pairs = (cfg.nx / 2) as u32;
        let plane_words = (n_pairs as usize * cfg.ny * cfg.nz) as u32;

        // Initialize D3Q19 (zero velocity) + D3Q7 (linear conduction T)
        let init_words: [u32; 8] = [
            cfg.nx as u32,
            cfg.ny as u32,
            cfg.nz as u32,
            n_pairs,
            plane_words,
            tp.l_eff.to_bits(),
            0,
            0,
        ];
        let init_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-init-u"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&init_ubuf, 0, bytemuck::cast_slice(&init_words));
        let init_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ok-lbm-t-init-bg"),
            layout: &common_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: init_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: f_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: h_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: macro_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: temp_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ok-lbm-t-init-enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ok-lbm-t-init-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&init_pl);
                pass.set_bind_group(0, &init_bg, &[]);
                pass.dispatch_workgroups(
                    n_pairs.div_ceil(8),
                    (cfg.ny as u32).div_ceil(8),
                    cfg.nz as u32,
                );
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
        }

        // Pre-build 8 static bind groups for stepping
        let mut step_bgs = Vec::with_capacity(8);
        for write_macro in 0..2_u32 {
            for parity in 0..2_u32 {
                for sub_pass in 0..2_u32 {
                    let u_words: [u32; 12] = [
                        cfg.nx as u32,
                        cfg.ny as u32,
                        cfg.nz as u32,
                        n_pairs,
                        plane_words,
                        parity,
                        sub_pass,
                        write_macro,
                        tp.tau_nu.to_bits(),
                        tp.tau_t.to_bits(),
                        tp.g_beta.to_bits(),
                        0,
                    ];
                    let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("ok-lbm-t-step-u"),
                        size: 48,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(&u_buf, 0, bytemuck::cast_slice(&u_words));
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ok-lbm-t-step-bg"),
                        layout: &common_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: u_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: flags_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: f_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: h_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: macro_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: temp_buf.as_entire_binding(),
                            },
                        ],
                    });
                    step_bgs.push(bg);
                }
            }
        }

        let half_pairs = (cfg.nx / 4) as u32;
        let wg_x = half_pairs.div_ceil(8);
        let wg_y = (cfg.ny as u32).div_ceil(8);
        let wg_z = cfg.nz as u32;
        let chunk = cfg.chunk_steps.clamp(8, 64);

        let t_compute = Instant::now();
        let mut done = 0_usize;
        while done < cfg.steps {
            let batch_end = (done + chunk).min(cfg.steps);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ok-lbm-t-chunk"),
            });
            for step_i in done..batch_end {
                let parity = step_i & 1;
                let is_last = step_i + 1 == cfg.steps;
                let base = if is_last { 4 } else { 0 } + parity * 2;
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ok-lbm-t-sub0"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&step_pl);
                    pass.set_bind_group(0, &step_bgs[base], &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                }
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ok-lbm-t-sub1"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&step_pl);
                    pass.set_bind_group(0, &step_bgs[base + 1], &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                }
            }
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Wait);
            done = batch_end;
        }
        let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;

        // Single final readback of macro_buf + temp_buf
        let macro_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-macro-stage"),
            size: macro_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let temp_stage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ok-lbm-t-temp-stage"),
            size: temp_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ok-lbm-t-readback"),
        });
        enc.copy_buffer_to_buffer(&macro_buf, 0, &macro_stage, 0, macro_bytes);
        enc.copy_buffer_to_buffer(&temp_buf, 0, &temp_stage, 0, temp_bytes);
        queue.submit(Some(enc.finish()));

        let macro_raw = map_read_f32(&device, &macro_stage, n_cells * 4)?;
        let temp_raw = map_read_f32(&device, &temp_stage, n_cells)?;

        let mut rho = Vec::with_capacity(n_cells);
        let mut ux = Vec::with_capacity(n_cells);
        let mut uy = Vec::with_capacity(n_cells);
        let mut uz = Vec::with_capacity(n_cells);
        let mut n_fluid = 0_usize;
        let mut mass_final = 0.0_f64;
        let mut max_u2 = 0.0_f64;
        for c in 0..n_cells {
            let r = macro_raw[4 * c];
            let u = macro_raw[4 * c + 1];
            let v = macro_raw[4 * c + 2];
            let w = macro_raw[4 * c + 3];
            rho.push(r);
            ux.push(u);
            uy.push(v);
            uz.push(w);
            if flags_host[c] == FLAG_FLUID {
                n_fluid += 1;
                mass_final += f64::from(r);
                let u2 = f64::from(u).powi(2) + f64::from(v).powi(2) + f64::from(w).powi(2);
                if u2 > max_u2 {
                    max_u2 = u2;
                }
            }
        }

        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let mlups = (n_cells as f64 * cfg.steps as f64) / (compute_ms.max(1e-6) * 1e3);
        // Nominal D3Q19+D3Q7 FP16S: (38+14) B read + (38+14) B write = 104 B/cell
        let effective_gb_s = mlups * 104.0 / 1e3;
        // Hardware u32 bus transactions (6 split cx=+1 RMW planes + flags = 129 B/cell)
        let hardware_gb_s = mlups * 129.0 / 1e3;
        let mass_drift = if n_fluid > 0 {
            (mass_final - n_fluid as f64).abs() / n_fluid as f64
        } else {
            0.0
        };

        let mut midplane_umag = Vec::with_capacity(cfg.nx * cfg.ny);
        let k_mid = cfg.nz / 2;
        for j in 0..cfg.ny {
            for i in 0..cfg.nx {
                let c = i + cfg.nx * (j + cfg.ny * k_mid);
                midplane_umag.push((ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]).sqrt());
            }
        }
        let midplane_temp = extract_midplane_scalar(cfg.nx, cfg.ny, cfg.nz, &temp_raw);
        let thermal_metrics = extract_dvd3d_metrics(cfg, tp, &temp_raw, &flags_host);

        Ok(LbmRunReport {
            backend: format!(
                "wgpu-{:?} ({}) — D3Q19+D3Q7 Boussinesq Esoteric-Pull FP16S TRT",
                raw_info.backend, raw_info.name
            ),
            used_gpu: true,
            storage_scheme: "Dual-Lattice Single-Buffer Esoteric-Pull FP16S (D3Q19+D3Q7)"
                .to_owned(),
            preset: LbmPreset::DeVahlDavis3D,
            nx: cfg.nx,
            ny: cfg.ny,
            nz: cfg.nz,
            n_cells,
            n_fluid_cells: n_fluid,
            reynolds: cfg.rayleigh,
            u_char: cfg.u_char,
            tau: tp.tau_nu,
            smagorinsky: false,
            steps: cfg.steps,
            compute_ms,
            total_ms,
            mlups_per_s: mlups,
            effective_gb_per_s: effective_gb_s,
            hardware_gb_per_s: hardware_gb_s,
            vram_bytes,
            vram_mib: vram_bytes as f64 / (1024.0 * 1024.0),
            bytes_per_cell: vram_bytes as f64 / n_cells as f64,
            mass_drift,
            max_u_mag: max_u2.sqrt(),
            midplane_umag,
            midplane_temp: Some(midplane_temp),
            cavity_metrics: None,
            cylinder_metrics: None,
            thermal_metrics: Some(thermal_metrics),
            force_samples: Vec::new(),
            rho,
            ux,
            uy,
            uz,
            temperature: Some(temp_raw),
            flags: flags_host,
        })
    }
}

// ============================================================================
// CPU Fallback (Exact Same D3Q19 + D3Q7 Boussinesq Physics)
// ============================================================================

#[inline]
fn wrap_cpu(v: usize, d: i32, lim: usize) -> usize {
    ((v as isize + d as isize + lim as isize) as usize) % lim
}

/// CPU fallback for thermal `D3Q19 + D3Q7` Boussinesq natural convection.
#[allow(clippy::too_many_lines)]
pub fn run_thermal_lbm_cpu(cfg: &LbmConfig, reason: &str) -> Result<LbmRunReport, String> {
    let total_start = Instant::now();
    let tp = compute_thermal_params(cfg);
    let nx = cfg.nx;
    let ny = cfg.ny;
    let nz = cfg.nz;
    let n_cells = cfg.n_cells();
    let flags = build_dvd3d_flags(nx, ny, nz);

    let mut f = vec![0.0_f32; 19 * n_cells];
    let mut h = vec![0.0_f32; 7 * n_cells];
    let mut rho = vec![1.0_f32; n_cells];
    let mut ux = vec![0.0_f32; n_cells];
    let mut uy = vec![0.0_f32; n_cells];
    let mut uz = vec![0.0_f32; n_cells];
    let mut temp = vec![0.0_f32; n_cells];

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let c = x + nx * (y + ny * z);
                let tv = match flags[c] {
                    FLAG_WALL_HOT => 0.5_f32,
                    FLAG_WALL_COLD => -0.5_f32,
                    _ => (0.5 - (x as f32 - 0.5) / tp.l_eff.max(1.0)).clamp(-0.5, 0.5),
                };
                temp[c] = tv;
                for (q, &wq) in D3Q7_W.iter().enumerate() {
                    h[q * n_cells + c] = wq * tv;
                }
            }
        }
    }

    let wp = 1.0 / tp.tau_nu;
    let wm = (2.0 - wp).clamp(0.15, 1.95);
    let wt = 1.0 / tp.tau_t;

    let t_compute = Instant::now();
    for step in 0..cfg.steps {
        let odd = (step & 1) == 1;
        let is_last = step + 1 == cfg.steps;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let c = x + nx * (y + ny * z);
                    let fl = flags[c];

                    let mut g_in = [0.0_f32; 19];
                    let mut nbr = [0_usize; 9];
                    g_in[0] = f[c];
                    for (k, slot) in nbr.iter_mut().enumerate() {
                        let qp = 2 * k + 1;
                        let qm = qp + 1;
                        let ph = if odd { qm } else { qp };
                        let pn = if odd { qp } else { qm };
                        let xp = wrap_cpu(x, D3Q19_C[qp][0], nx);
                        let yp = wrap_cpu(y, D3Q19_C[qp][1], ny);
                        let zp = wrap_cpu(z, D3Q19_C[qp][2], nz);
                        let nc = xp + nx * (yp + ny * zp);
                        *slot = nc;
                        g_in[qp] = f[ph * n_cells + c];
                        g_in[qm] = f[pn * n_cells + nc];
                    }

                    let mut h_in = [0.0_f32; 7];
                    h_in[0] = h[c];
                    for k in 0..3 {
                        let qp = 2 * k + 1;
                        let qm = qp + 1;
                        let ph = if odd { qm } else { qp };
                        let pn = if odd { qp } else { qm };
                        h_in[qp] = h[ph * n_cells + c];
                        h_in[qm] = h[pn * n_cells + nbr[k]];
                    }
                    let t_val: f32 = h_in.iter().sum();

                    let mut g_out = [0.0_f32; 19];
                    let mut r_v = 1.0_f32;
                    let mut ux_v = 0.0_f32;
                    let mut uy_v = 0.0_f32;
                    let mut uz_v = 0.0_f32;

                    if fl != FLAG_FLUID {
                        g_out[0] = g_in[0];
                        for k in 0..9 {
                            let qp = 2 * k + 1;
                            let qm = qp + 1;
                            g_out[qp] = g_in[qm];
                            g_out[qm] = g_in[qp];
                        }
                    } else {
                        let drho: f32 = g_in.iter().sum();
                        r_v = 1.0 + drho;
                        let inv_r = 1.0 / r_v.max(0.25);
                        let fy = r_v * tp.g_beta * t_val;
                        ux_v = ((g_in[1] - g_in[2])
                            + (g_in[7] - g_in[8])
                            + (g_in[9] - g_in[10])
                            + (g_in[11] - g_in[12])
                            + (g_in[13] - g_in[14]))
                            * inv_r;
                        uy_v = ((g_in[3] - g_in[4]) + (g_in[7] - g_in[8]) - (g_in[9] - g_in[10])
                            + (g_in[15] - g_in[16])
                            + (g_in[17] - g_in[18])
                            + 0.5 * fy)
                            * inv_r;
                        uz_v = ((g_in[5] - g_in[6]) + (g_in[11] - g_in[12])
                            - (g_in[13] - g_in[14])
                            + (g_in[15] - g_in[16])
                            - (g_in[17] - g_in[18]))
                            * inv_r;

                        let dr = r_v - 1.0;
                        let uu = 1.5 * (ux_v * ux_v + uy_v * uy_v + uz_v * uz_v);
                        let mut geq = [0.0_f32; 19];
                        for (q, slot) in geq.iter_mut().enumerate() {
                            let cu = D3Q19_C[q][0] as f32 * ux_v
                                + D3Q19_C[q][1] as f32 * uy_v
                                + D3Q19_C[q][2] as f32 * uz_v;
                            *slot = D3Q19_W[q] * (dr + r_v * (3.0 * cu + 4.5 * cu * cu - uu));
                        }
                        let sf_odd = (1.0 - 0.5 * wm) * fy;
                        let sf_even = (1.0 - 0.5 * wp) * fy;
                        g_out[0] = g_in[0] - wp * (g_in[0] - geq[0])
                            + D3Q19_W[0] * (sf_even * (-3.0 * uy_v));
                        for k in 0..9 {
                            let qp = 2 * k + 1;
                            let qm = qp + 1;
                            let dp = wp * (0.5 * (g_in[qp] + g_in[qm]) - 0.5 * (geq[qp] + geq[qm]));
                            let dm = wm * (0.5 * (g_in[qp] - g_in[qm]) - 0.5 * (geq[qp] - geq[qm]));
                            let cx = D3Q19_C[qp][0] as f32;
                            let cy = D3Q19_C[qp][1] as f32;
                            let cz = D3Q19_C[qp][2] as f32;
                            let cu = cx * ux_v + cy * uy_v + cz * uz_v;
                            let s_even = -3.0 * uy_v + 9.0 * cu * cy;
                            let gp_s = D3Q19_W[qp] * (sf_odd * (3.0 * cy) + sf_even * s_even);
                            let gm_s = D3Q19_W[qm] * (sf_odd * (-3.0 * cy) + sf_even * s_even);
                            g_out[qp] = g_in[qp] - dp - dm + gp_s;
                            g_out[qm] = g_in[qm] - dp + dm + gm_s;
                        }
                    }

                    let (h_out, t_out) = if fl == FLAG_WALL {
                        (
                            [
                                h_in[0], h_in[2], h_in[1], h_in[4], h_in[3], h_in[6], h_in[5],
                            ],
                            t_val,
                        )
                    } else if fl == FLAG_WALL_HOT || fl == FLAG_WALL_COLD {
                        let tw = if fl == FLAG_WALL_HOT {
                            0.5_f32
                        } else {
                            -0.5_f32
                        };
                        let cw = 0.25 * tw;
                        (
                            [
                                0.25 * tw,
                                -h_in[2] + cw,
                                -h_in[1] + cw,
                                -h_in[4] + cw,
                                -h_in[3] + cw,
                                -h_in[6] + cw,
                                -h_in[5] + cw,
                            ],
                            tw,
                        )
                    } else {
                        let he = [
                            0.25 * t_val,
                            0.125 * t_val * (1.0 + 4.0 * ux_v),
                            0.125 * t_val * (1.0 - 4.0 * ux_v),
                            0.125 * t_val * (1.0 + 4.0 * uy_v),
                            0.125 * t_val * (1.0 - 4.0 * uy_v),
                            0.125 * t_val * (1.0 + 4.0 * uz_v),
                            0.125 * t_val * (1.0 - 4.0 * uz_v),
                        ];
                        (
                            [
                                h_in[0] - wt * (h_in[0] - he[0]),
                                h_in[1] - wt * (h_in[1] - he[1]),
                                h_in[2] - wt * (h_in[2] - he[2]),
                                h_in[3] - wt * (h_in[3] - he[3]),
                                h_in[4] - wt * (h_in[4] - he[4]),
                                h_in[5] - wt * (h_in[5] - he[5]),
                                h_in[6] - wt * (h_in[6] - he[6]),
                            ],
                            t_val,
                        )
                    };

                    f[c] = g_out[0];
                    for k in 0..9 {
                        let qp = 2 * k + 1;
                        let qm = qp + 1;
                        let ph = if odd { qm } else { qp };
                        let pn = if odd { qp } else { qm };
                        f[ph * n_cells + c] = g_out[qm];
                        f[pn * n_cells + nbr[k]] = g_out[qp];
                    }
                    h[c] = h_out[0];
                    for k in 0..3 {
                        let qp = 2 * k + 1;
                        let qm = qp + 1;
                        let ph = if odd { qm } else { qp };
                        let pn = if odd { qp } else { qm };
                        h[ph * n_cells + c] = h_out[qm];
                        h[pn * n_cells + nbr[k]] = h_out[qp];
                    }

                    if is_last {
                        rho[c] = r_v;
                        ux[c] = ux_v;
                        uy[c] = uy_v;
                        uz[c] = uz_v;
                        temp[c] = t_out;
                    }
                }
            }
        }
    }
    let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    let mut n_fluid = 0_usize;
    let mut mass_final = 0.0_f64;
    let mut max_u2 = 0.0_f64;
    for c in 0..n_cells {
        if flags[c] == FLAG_FLUID {
            n_fluid += 1;
            mass_final += f64::from(rho[c]);
            let u2 = f64::from(ux[c]).powi(2) + f64::from(uy[c]).powi(2) + f64::from(uz[c]).powi(2);
            if u2 > max_u2 {
                max_u2 = u2;
            }
        }
    }
    let mlups = (n_cells as f64 * cfg.steps as f64) / (compute_ms.max(1e-6) * 1e3);
    let mem_bytes = ((19 + 7) * n_cells * 4 + n_cells + 5 * n_cells * 4) as u64;
    let mass_drift = if n_fluid > 0 {
        (mass_final - n_fluid as f64).abs() / n_fluid as f64
    } else {
        0.0
    };
    let mut midplane_umag = Vec::with_capacity(nx * ny);
    let k_mid = nz / 2;
    for j in 0..ny {
        for i in 0..nx {
            let c = i + nx * (j + ny * k_mid);
            midplane_umag.push((ux[c] * ux[c] + uy[c] * uy[c] + uz[c] * uz[c]).sqrt());
        }
    }
    let midplane_temp = extract_midplane_scalar(nx, ny, nz, &temp);
    let thermal_metrics = extract_dvd3d_metrics(cfg, tp, &temp, &flags);

    Ok(LbmRunReport {
        backend: format!("cpu-f32-fallback-thermal ({reason})"),
        used_gpu: false,
        storage_scheme: "Dual-Lattice Esoteric-Pull FP32 (CPU fallback D3Q19+D3Q7)".to_owned(),
        preset: LbmPreset::DeVahlDavis3D,
        nx,
        ny,
        nz,
        n_cells,
        n_fluid_cells: n_fluid,
        reynolds: cfg.rayleigh,
        u_char: cfg.u_char,
        tau: tp.tau_nu,
        smagorinsky: false,
        steps: cfg.steps,
        compute_ms,
        total_ms,
        mlups_per_s: mlups,
        effective_gb_per_s: mlups * 208.0 / 1e3,
        hardware_gb_per_s: mlups * 209.0 / 1e3,
        vram_bytes: mem_bytes,
        vram_mib: mem_bytes as f64 / (1024.0 * 1024.0),
        bytes_per_cell: mem_bytes as f64 / n_cells as f64,
        mass_drift,
        max_u_mag: max_u2.sqrt(),
        midplane_umag,
        midplane_temp: Some(midplane_temp),
        cavity_metrics: None,
        cylinder_metrics: None,
        thermal_metrics: Some(thermal_metrics),
        force_samples: Vec::new(),
        rho,
        ux,
        uy,
        uz,
        temperature: Some(temp),
        flags,
    })
}

/// Execute a thermal `D3Q19 + D3Q7` Boussinesq simulation on GPU when available, else CPU fallback.
pub fn run_thermal_lbm_simulation(cfg: &LbmConfig) -> Result<LbmRunReport, String> {
    if !cfg.force_cpu {
        #[cfg(feature = "gpu")]
        {
            let total_start = Instant::now();
            match gpu_thermal_impl::run_thermal_gpu(cfg, total_start) {
                Ok(rep) => return Ok(rep),
                Err(err) => return run_thermal_lbm_cpu(cfg, &err),
            }
        }
    }
    run_thermal_lbm_cpu(
        cfg,
        if cfg.force_cpu {
            "user requested CPU"
        } else {
            "built without --features gpu"
        },
    )
}
