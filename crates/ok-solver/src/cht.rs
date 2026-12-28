//! Clean-Room **Monolithic Multi-Region Conjugate Heat Transfer (`CHT`)** solver using exact
//! **harmonic-mean face conductivity** across solid–fluid and solid–solid interfaces:
//!
//! ```text
//! k_f = (d_P + d_N) / (d_P / k_P + d_N / k_N)
//! ```
//!
//! Guarantees exact continuity of temperature and heat flux at every interface without loose
//! staggered coupling lag. Velocity is strictly zero (`u = 0`) inside solid regions.
//!
//! Three coursework presets:
//! 1. `composite-wall`: 2- or 3-layer planar wall vs analytical resistance network `Σ L_i / k_i`.
//! 2. `cylindrical-pipe`: 2D Axisymmetric insulated pipe vs exact `ln(r_o / r_i) / (2π k L)`.
//! 3. `channel-slab`: steady laminar fluid channel coupled monolithically to a conducting solid slab.

use ok_core::{CoreError, FluidMaterial, SolidMaterial};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::generate_rect_2d;

use crate::{SimpleConfig, SimpleSolver};

/// Exact harmonic-mean face thermal conductivity across distance `(d_p, d_n)` with `(k_p, k_n)`.
#[inline]
#[must_use]
pub fn harmonic_mean_k(d_p: f64, k_p: f64, d_n: f64, k_n: f64) -> f64 {
    let num = d_p + d_n;
    let den = d_p / k_p.max(1e-30) + d_n / k_n.max(1e-30);
    if den > 0.0 && num.is_finite() && den.is_finite() {
        num / den
    } else {
        0.5 * (k_p + k_n)
    }
}

/// Supported built-in CHT coursework configurations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChtPreset {
    #[default]
    CompositeWall,
    CylindricalPipe,
    ChannelSlab,
}

impl ChtPreset {
    pub const ALL: [Self; 3] = [
        Self::CompositeWall,
        Self::CylindricalPipe,
        Self::ChannelSlab,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompositeWall => "composite-wall",
            Self::CylindricalPipe => "cylindrical-pipe",
            Self::ChannelSlab => "channel-slab",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "composite-wall" | "composite_wall" | "wall" => Ok(Self::CompositeWall),
            "cylindrical-pipe" | "cylindrical_pipe" | "pipe" => Ok(Self::CylindricalPipe),
            "channel-slab" | "channel_slab" | "slab" => Ok(Self::ChannelSlab),
            other => Err(CoreError::Validation(format!(
                "Unsupported CHT preset '{other}' (use composite-wall|cylindrical-pipe|channel-slab)"
            ))),
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::CompositeWall => "Composite Wall (2-Layer)",
            Self::CylindricalPipe => "Cylindrical Insulated Pipe (Axi)",
            Self::ChannelSlab => "Laminar Channel + Solid Slab",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::CompositeWall => "دیوار مرکب (2 لایه)",
            Self::CylindricalPipe => "لوله استوانه‌ای عایق‌شده",
            Self::ChannelSlab => "کانال آرام + اسلب جامد",
        }
    }
}

/// One sampled profile point across a CHT cross-section (`x` or `r` or `y` vs `T`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChtProfilePoint {
    pub coord: f64,
    pub temperature_k: f64,
    pub is_solid: bool,
}

/// Unified result payload from any CHT preset solve.
#[derive(Debug, Clone, PartialEq)]
pub struct ChtResult {
    pub preset: ChtPreset,
    pub fluid_id: String,
    pub solid_id: String,
    pub insulation_id: Option<String>,
    pub n_cells: usize,
    pub iters: usize,
    pub converged: bool,
    /// Total heat input rate `Q_in` [W] (for unit depth `1 m`, or full `2π` for pipe).
    pub q_in_w: f64,
    /// Total heat output rate `Q_out` [W].
    pub q_out_w: f64,
    /// Relative energy conservation error `|Q_in - Q_out| / max(|Q_in|, |Q_out|)`.
    pub energy_imbalance: f64,
    /// Numerical vs analytical thermal resistance error (`Some` on analytical presets).
    pub analytical_q_ref_w: Option<f64>,
    pub resistance_k_per_w: Option<f64>,
    pub resistance_err_pct: Option<f64>,
    /// Interface temperature [K] (mean or exact 1D value).
    pub t_interface_k: f64,
    pub t_interface_exact_k: Option<f64>,
    /// Interface heat flux jump `|q_- - q_+| / |q|` (zero to machine precision on harmonic FVM).
    pub flux_jump_rel: f64,
    /// Solid temperature drop across slab thickness [K].
    pub dt_solid_k: f64,
    /// Temperature bounds over full multi-region domain [K].
    pub t_min_k: f64,
    pub t_max_k: f64,
    /// Average convection Nusselt number (for `channel-slab`).
    pub nu_avg: Option<f64>,
    /// Cross-section profile across solid–fluid / solid–insulation interface.
    pub profile: Vec<ChtProfilePoint>,
    pub profile_axis_label: String,
    /// Interface coordinate (for vertical dashed marker in `<svg>` chart).
    pub interface_coord: f64,
}

/// Solve a 2-layer planar composite wall (`solid` + `insulation`) monolithically with harmonic mean
/// face conductivity (`T_hot = 400 K` at `x = 0`, `T_cold = 300 K` at `x = L1 + L2`).
pub fn solve_composite_wall_cht(
    solid: &SolidMaterial,
    insulation: &SolidMaterial,
) -> Result<ChtResult, CoreError> {
    let l1 = 0.05_f64;
    let l2 = 0.05_f64;
    let n1 = 20_usize;
    let n2 = 20_usize;
    let nc = n1 + n2;
    let dx1 = l1 / n1 as f64;
    let dx2 = l2 / n2 as f64;
    let t_hot = 400.0_f64;
    let t_cold = 300.0_f64;

    let mut xc = Vec::with_capacity(nc);
    let mut dx = Vec::with_capacity(nc);
    let mut kc = Vec::with_capacity(nc);
    for i in 0..n1 {
        xc.push((i as f64 + 0.5) * dx1);
        dx.push(dx1);
        kc.push(solid.k);
    }
    for i in 0..n2 {
        xc.push(l1 + (i as f64 + 0.5) * dx2);
        dx.push(dx2);
        kc.push(insulation.k);
    }

    let owners: Vec<usize> = (0..(nc - 1)).collect();
    let neighbors: Vec<usize> = (1..nc).collect();
    let mut mat = LduMatrix::new(nc, nc - 1);
    mat.clear();

    // Left Dirichlet face (x = 0, T = T_hot)
    let g_left = kc[0] / (0.5 * dx[0]);
    mat.diag[0] += g_left;
    mat.rhs[0] += g_left * t_hot;

    // Right Dirichlet face (x = L1 + L2, T = T_cold)
    let g_right = kc[nc - 1] / (0.5 * dx[nc - 1]);
    mat.diag[nc - 1] += g_right;
    mat.rhs[nc - 1] += g_right * t_cold;

    for f in 0..(nc - 1) {
        let dp = 0.5 * dx[f];
        let dn = 0.5 * dx[f + 1];
        let kf = harmonic_mean_k(dp, kc[f], dn, kc[f + 1]);
        let g = kf / (dp + dn);
        mat.diag[f] += g;
        mat.diag[f + 1] += g;
        mat.upper[f] = -g;
        mat.lower[f] = -g;
    }

    let mut temp = vec![0.5 * (t_hot + t_cold); nc];
    let mut ws = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    let sr = ws.solve_pcg(
        &mat,
        &owners,
        &neighbors,
        &mut temp,
        SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 1e-14,
            abs_tol: 1e-14,
            max_iters: 2000,
        },
    );

    let q_in = g_left * (t_hot - temp[0]);
    let q_out = g_right * (temp[nc - 1] - t_cold);
    let r_exact = l1 / solid.k + l2 / insulation.k;
    let q_exact = (t_hot - t_cold) / r_exact;
    let t_int_exact = t_hot - q_exact * l1 / solid.k;

    // Exact interface flux continuity check: q_- = k1*(T_l - T_int)/dp, q_+ = k2*(T_int - T_r)/dn.
    let dp_i = 0.5 * dx[n1 - 1];
    let dn_i = 0.5 * dx[n1];
    let c_l = solid.k / dp_i;
    let c_r = insulation.k / dn_i;
    let t_int_num = (c_l * temp[n1 - 1] + c_r * temp[n1]) / (c_l + c_r);
    let q_minus = c_l * (temp[n1 - 1] - t_int_num);
    let q_plus = c_r * (t_int_num - temp[n1]);
    let flux_jump = (q_minus - q_plus).abs() / q_exact.abs().max(1e-30);
    let r_num = (t_hot - t_cold) / q_in.abs().max(1e-30);
    let r_err = ((r_num - r_exact) / r_exact).abs() * 100.0;
    let e_imb = (q_in - q_out).abs() / q_in.abs().max(q_out.abs()).max(1e-30);

    let profile: Vec<ChtProfilePoint> = (0..nc)
        .map(|i| ChtProfilePoint {
            coord: xc[i],
            temperature_k: temp[i],
            is_solid: i < n1,
        })
        .collect();

    Ok(ChtResult {
        preset: ChtPreset::CompositeWall,
        fluid_id: "none (conduction)".to_owned(),
        solid_id: solid.id.to_owned(),
        insulation_id: Some(insulation.id.to_owned()),
        n_cells: nc,
        iters: sr.iterations,
        converged: sr.converged,
        q_in_w: q_in,
        q_out_w: q_out,
        energy_imbalance: e_imb,
        analytical_q_ref_w: Some(q_exact),
        resistance_k_per_w: Some(r_num),
        resistance_err_pct: Some(r_err),
        t_interface_k: t_int_num,
        t_interface_exact_k: Some(t_int_exact),
        flux_jump_rel: flux_jump,
        dt_solid_k: t_hot - t_int_num,
        t_min_k: temp.iter().copied().fold(f64::INFINITY, f64::min),
        t_max_k: temp.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        nu_avg: None,
        profile,
        profile_axis_label: "x [m]".to_owned(),
        interface_coord: l1,
    })
}

/// Solve a `2D Axisymmetric` insulated cylindrical pipe (`r_in=0.05 -> r_mid=0.06 -> r_out=0.10`,
/// `L=1.0 m`, `T_in=380 K`, `T_out=290 K`) against exact `ln(r_o/r_i)/(2π k L)`.
pub fn solve_cylindrical_pipe_cht(
    pipe_solid: &SolidMaterial,
    insulation: &SolidMaterial,
) -> Result<ChtResult, CoreError> {
    let r_in = 0.05_f64;
    let r_mid = 0.06_f64;
    let r_out = 0.10_f64;
    let length = 1.0_f64;
    let t_in = 380.0_f64;
    let t_out = 290.0_f64;
    let n1 = 20_usize;
    let n2 = 32_usize;
    let nc = n1 + n2;

    // Exact log-area-consistent radial grid with finite-volume face radii `r_f`.
    let mut r_faces = Vec::with_capacity(nc + 1);
    for i in 0..=n1 {
        let t = i as f64 / n1 as f64;
        r_faces.push(r_in * (r_mid / r_in).powf(t));
    }
    for i in 1..=n2 {
        let t = i as f64 / n2 as f64;
        r_faces.push(r_mid * (r_out / r_mid).powf(t));
    }
    let mut r_c = Vec::with_capacity(nc);
    let mut kc = Vec::with_capacity(nc);
    for i in 0..nc {
        r_c.push((r_faces[i] * r_faces[i + 1]).sqrt());
        kc.push(if i < n1 { pipe_solid.k } else { insulation.k });
    }

    let owners: Vec<usize> = (0..(nc - 1)).collect();
    let neighbors: Vec<usize> = (1..nc).collect();
    let mut mat = LduMatrix::new(nc, nc - 1);
    mat.clear();

    // Full cylinder (2*pi*L) exact cylindrical face conductances using log-mean radii / harmonic k.
    let g_in = 2.0 * std::f64::consts::PI * length * pipe_solid.k / (r_c[0] / r_in).ln();
    mat.diag[0] += g_in;
    mat.rhs[0] += g_in * t_in;

    let g_out = 2.0 * std::f64::consts::PI * length * insulation.k / (r_out / r_c[nc - 1]).ln();
    mat.diag[nc - 1] += g_out;
    mat.rhs[nc - 1] += g_out * t_out;

    for f in 0..(nc - 1) {
        let rf = r_faces[f + 1];
        let rp = (rf / r_c[f]).ln();
        let rn = (r_c[f + 1] / rf).ln();
        // Exact cylindrical harmonic-series conductance (reduces identically to planar harmonic mean).
        let g = 2.0 * std::f64::consts::PI * length / (rp / kc[f] + rn / kc[f + 1]);
        mat.diag[f] += g;
        mat.diag[f + 1] += g;
        mat.upper[f] = -g;
        mat.lower[f] = -g;
    }

    let mut temp = vec![0.5 * (t_in + t_out); nc];
    let mut ws = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    let sr = ws.solve_pcg(
        &mat,
        &owners,
        &neighbors,
        &mut temp,
        SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 1e-14,
            abs_tol: 1e-14,
            max_iters: 2000,
        },
    );

    let q_in = g_in * (t_in - temp[0]);
    let q_out = g_out * (temp[nc - 1] - t_out);
    let r1 = (r_mid / r_in).ln() / (2.0 * std::f64::consts::PI * pipe_solid.k * length);
    let r2 = (r_out / r_mid).ln() / (2.0 * std::f64::consts::PI * insulation.k * length);
    let r_exact = r1 + r2;
    let q_exact = (t_in - t_out) / r_exact;
    let t_int_exact = t_in - q_exact * r1;

    let g_l = 2.0 * std::f64::consts::PI * length * pipe_solid.k / (r_mid / r_c[n1 - 1]).ln();
    let g_r = 2.0 * std::f64::consts::PI * length * insulation.k / (r_c[n1] / r_mid).ln();
    let t_int_num = (g_l * temp[n1 - 1] + g_r * temp[n1]) / (g_l + g_r);
    let q_minus = g_l * (temp[n1 - 1] - t_int_num);
    let q_plus = g_r * (t_int_num - temp[n1]);
    let flux_jump = (q_minus - q_plus).abs() / q_exact.abs().max(1e-30);
    let r_num = (t_in - t_out) / q_in.abs().max(1e-30);
    let r_err = ((r_num - r_exact) / r_exact).abs() * 100.0;
    let e_imb = (q_in - q_out).abs() / q_in.abs().max(q_out.abs()).max(1e-30);

    let profile: Vec<ChtProfilePoint> = (0..nc)
        .map(|i| ChtProfilePoint {
            coord: r_c[i],
            temperature_k: temp[i],
            is_solid: i < n1,
        })
        .collect();

    Ok(ChtResult {
        preset: ChtPreset::CylindricalPipe,
        fluid_id: "none (axisym conduction)".to_owned(),
        solid_id: pipe_solid.id.to_owned(),
        insulation_id: Some(insulation.id.to_owned()),
        n_cells: nc,
        iters: sr.iterations,
        converged: sr.converged,
        q_in_w: q_in,
        q_out_w: q_out,
        energy_imbalance: e_imb,
        analytical_q_ref_w: Some(q_exact),
        resistance_k_per_w: Some(r_num),
        resistance_err_pct: Some(r_err),
        t_interface_k: t_int_num,
        t_interface_exact_k: Some(t_int_exact),
        flux_jump_rel: flux_jump,
        dt_solid_k: t_in - t_int_num,
        t_min_k: temp.iter().copied().fold(f64::INFINITY, f64::min),
        t_max_k: temp.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        nu_avg: None,
        profile,
        profile_axis_label: "r [m]".to_owned(),
        interface_coord: r_mid,
    })
}

/// Solve a **monolithic laminar channel + conducting solid slab** (`y in [0, H_s]` solid with
/// `u = 0`, `y in [H_s, H_s + H_f]` fluid channel with `SimpleSolver` flow). Bottom face `y = 0`
/// is held at `T_bot = 360 K`; fluid enters at `T_in = 300 K`. Exact harmonic-mean `k_f` couples
/// the solid–fluid interface directly inside ONE energy linear system.
#[allow(clippy::too_many_lines)]
pub fn solve_channel_slab_cht(
    fluid: &FluidMaterial,
    solid: &SolidMaterial,
) -> Result<ChtResult, CoreError> {
    let lx = 0.40_f64;
    let h_solid = 0.02_f64;
    let h_fluid = 0.04_f64;
    let nx = 32_usize;
    let ny_s = 10_usize;
    let ny_f = 16_usize;
    let dx = lx / nx as f64;
    let dy_s = h_solid / ny_s as f64;
    let dy_f = h_fluid / ny_f as f64;
    let t_bot = 360.0_f64;
    let t_in = 300.0_f64;
    let u_in = 0.02_f64;

    // 1. Solve steady laminar flow strictly inside fluid sub-region (solid has u = 0).
    let f_mesh = generate_rect_2d(nx, ny_f, lx, h_fluid)?;
    let mut vb = Vec::new();
    let mut pb = Vec::new();
    let mut tb = Vec::new();
    for p in &f_mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let scfg = SimpleConfig {
        rho: fluid.rho,
        mu: fluid.mu,
        cp: fluid.cp,
        k: fluid.k,
        max_iterations: 600,
        residual_tolerance: 1e-6,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::Upwind,
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [u_in, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: t_in,
        log_every: None,
    };
    let (fsol, _f_rep, _) = SimpleSolver::solve_with_precond(
        &f_mesh,
        &bcs,
        &scfg,
        Preconditioner::Amg,
        "cht_flow",
        "p21",
    )?;

    // 2. Build monolithic energy matrix across solid (j=0..ny_s) + fluid (j=ny_s..ny_tot).
    let ny_tot = ny_s + ny_f;
    let nc = nx * ny_tot;
    let cid = |i: usize, j: usize| j * nx + i;
    let cell_dy = |j: usize| if j < ny_s { dy_s } else { dy_f };
    let cell_k = |j: usize| if j < ny_s { solid.k } else { fluid.k };
    let cell_y = |j: usize| {
        if j < ny_s {
            (j as f64 + 0.5) * dy_s
        } else {
            h_solid + ((j - ny_s) as f64 + 0.5) * dy_f
        }
    };

    let mut owners = Vec::with_capacity(2 * nc);
    let mut neighbors = Vec::with_capacity(2 * nc);
    for j in 0..ny_tot {
        for i in 0..nx {
            let p = cid(i, j);
            if i + 1 < nx {
                owners.push(p);
                neighbors.push(cid(i + 1, j));
            }
            if j + 1 < ny_tot {
                owners.push(p);
                neighbors.push(cid(i, j + 1));
            }
        }
    }
    let ni = owners.len();
    let mut mat = LduMatrix::new(nc, ni);
    mat.clear();

    // Map exact divergence-free face mass fluxes from `fsol.mass_flux` (`f_mesh` internal faces).
    let mut fx_flux = vec![vec![0.0_f64; nx.saturating_sub(1)]; ny_f];
    let mut fy_flux = vec![vec![0.0_f64; nx]; ny_f.saturating_sub(1)];
    for fm in 0..f_mesh.n_internal_faces {
        let p = f_mesh.owner[fm];
        let n = f_mesh.neighbor[fm];
        let ip = p % nx;
        let jp = p / nx;
        if n == p + 1 && ip + 1 < nx {
            fx_flux[jp][ip] = fsol.mass_flux[fm];
        } else if n == p + nx && jp + 1 < ny_f {
            fy_flux[jp][ip] = fsol.mass_flux[fm];
        }
    }
    let mut out_flux = vec![0.0_f64; ny_f];
    for patch in &f_mesh.patches {
        if patch.name == "outlet" {
            for fm in patch.start..patch.end {
                let jf = f_mesh.owner[fm] / nx;
                if jf < ny_f {
                    out_flux[jf] = fsol.mass_flux[fm];
                }
            }
        }
    }

    // Solve for excess temperature `theta = T - T_in` to eliminate `T_in = 300 K` cancellation error!
    let theta_bot = t_bot - t_in;

    // Populate internal face diffusion (exact harmonic mean k_f) + exact fluid advection (upwind).
    for f in 0..ni {
        let p = owners[f];
        let n = neighbors[f];
        let ip = p % nx;
        let jp = p / nx;
        let jn = n / nx;

        if jp == jn {
            // Horizontal (x-direction) face between (ip, jp) and (ip+1, jp)
            let area = cell_dy(jp);
            let kp = cell_k(jp);
            let g_diff = kp * area / dx;
            mat.diag[p] += g_diff;
            mat.diag[n] += g_diff;
            mat.upper[f] = -g_diff;
            mat.lower[f] = -g_diff;

            if jp >= ny_s {
                let jf = jp - ny_s;
                let f_cap = fx_flux[jf][ip] * fluid.cp;
                if f_cap >= 0.0 {
                    mat.diag[p] += f_cap;
                    mat.lower[f] -= f_cap;
                } else {
                    mat.diag[n] += -f_cap;
                    mat.upper[f] -= -f_cap;
                }
            }
        } else {
            // Vertical (y-direction) face — includes solid–fluid interface when jp == ny_s - 1!
            let dp = 0.5 * cell_dy(jp);
            let dn = 0.5 * cell_dy(jn);
            let kf = harmonic_mean_k(dp, cell_k(jp), dn, cell_k(jn));
            let g_diff = kf * dx / (dp + dn);
            mat.diag[p] += g_diff;
            mat.diag[n] += g_diff;
            mat.upper[f] = -g_diff;
            mat.lower[f] = -g_diff;

            if jp >= ny_s {
                let jf_p = jp - ny_s;
                let f_cap = fy_flux[jf_p][ip] * fluid.cp;
                if f_cap >= 0.0 {
                    mat.diag[p] += f_cap;
                    mat.lower[f] -= f_cap;
                } else {
                    mat.diag[n] += -f_cap;
                    mat.upper[f] -= -f_cap;
                }
            }
        }
    }

    // Bottom wall boundary (y = 0, solid Dirichlet theta = theta_bot)
    let g_bot = solid.k * dx / (0.5 * dy_s);
    for i in 0..nx {
        let p = cid(i, 0);
        mat.diag[p] += g_bot;
        mat.rhs[p] += g_bot * theta_bot;
    }

    // Fluid inlet (i = 0, j >= ny_s): theta_in = 0 (Dirichlet conduction only; incoming advection
    // flux `m_in * cp * theta_in` is 0 on RHS and must NOT be added to `mat.diag[p]`).
    for jf in 0..ny_f {
        let p = cid(0, ny_s + jf);
        let g_cond = fluid.k * dy_f / (0.5 * dx);
        mat.diag[p] += g_cond;
    }
    // Fluid outlet (i = nx - 1, j >= ny_s): zero-gradient advective exit
    for (jf, &m_out) in out_flux.iter().enumerate() {
        let p = cid(nx - 1, ny_s + jf);
        let f_cap = m_out.max(0.0) * fluid.cp;
        mat.diag[p] += f_cap;
    }

    // Solve monolithic excess-temperature system using BiCGSTAB + SGS to tight tolerance.
    let mut theta = vec![0.0_f64; nc];
    let mut ws = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    let sr = ws.solve_bicgstab(
        &mat,
        &owners,
        &neighbors,
        &mut theta,
        SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 1e-12,
            abs_tol: 1e-13,
            max_iters: 4000,
        },
    );
    let temp: Vec<f64> = theta.iter().map(|&th| t_in + th).collect();

    // Exact global energy balance:
    // Q_wall = sum g_bot*(theta_bot - theta_0), Q_in_cond = sum g_cond*(0 - theta_0), Q_out_adv = sum m_out*cp*theta_out.
    let mut q_wall = 0.0_f64;
    for i in 0..nx {
        q_wall += g_bot * (theta_bot - theta[cid(i, 0)]);
    }
    let mut q_in_cond = 0.0_f64;
    let mut q_out_adv = 0.0_f64;
    for (jf, &m_out) in out_flux.iter().enumerate() {
        let g_cond = fluid.k * dy_f / (0.5 * dx);
        q_in_cond += g_cond * (-theta[cid(0, ny_s + jf)]);
        q_out_adv += m_out.max(0.0) * fluid.cp * theta[cid(nx - 1, ny_s + jf)];
    }
    let q_in_tot = q_wall + q_in_cond;
    let e_imb = (q_in_tot - q_out_adv).abs() / q_in_tot.abs().max(q_out_adv.abs()).max(1e-30);

    // Interface temperature mean & mid-channel vertical profile across solid–fluid interface.
    let dp_s = 0.5 * dy_s;
    let dn_f = 0.5 * dy_f;
    let c_s = solid.k / dp_s;
    let c_f = fluid.k / dn_f;
    let mut t_int_sum = 0.0_f64;
    let mut q_jump_max = 0.0_f64;
    for i in 0..nx {
        let ts = temp[cid(i, ny_s - 1)];
        let tf = temp[cid(i, ny_s)];
        let ti = (c_s * ts + c_f * tf) / (c_s + c_f);
        t_int_sum += ti;
        let qm = c_s * (ts - ti);
        let qp = c_f * (ti - tf);
        let rel = (qm - qp).abs() / qm.abs().max(1e-12);
        q_jump_max = q_jump_max.max(rel);
    }
    let t_int_avg = t_int_sum / nx as f64;
    let q_flux_avg = q_wall / lx;
    let dt_conv = (t_int_avg - t_in).max(1e-6);
    let d_h = 2.0 * h_fluid;
    let nu_avg = (q_flux_avg / dt_conv) * d_h / fluid.k;

    let i_mid = nx / 2;
    let profile: Vec<ChtProfilePoint> = (0..ny_tot)
        .map(|j| ChtProfilePoint {
            coord: cell_y(j),
            temperature_k: temp[cid(i_mid, j)],
            is_solid: j < ny_s,
        })
        .collect();

    Ok(ChtResult {
        preset: ChtPreset::ChannelSlab,
        fluid_id: fluid.id.to_owned(),
        solid_id: solid.id.to_owned(),
        insulation_id: None,
        n_cells: nc,
        iters: sr.iterations,
        converged: sr.converged,
        q_in_w: q_in_tot,
        q_out_w: q_out_adv,
        energy_imbalance: e_imb,
        analytical_q_ref_w: None,
        resistance_k_per_w: None,
        resistance_err_pct: None,
        t_interface_k: t_int_avg,
        t_interface_exact_k: None,
        flux_jump_rel: q_jump_max,
        dt_solid_k: t_bot - t_int_avg,
        t_min_k: temp.iter().copied().fold(f64::INFINITY, f64::min),
        t_max_k: temp.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        nu_avg: Some(nu_avg),
        profile,
        profile_axis_label: "y [m]".to_owned(),
        interface_coord: h_solid,
    })
}
