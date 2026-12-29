//! Clean-Room **1D & Quasi-1D Compressible Euler Gas Dynamics** solver (`crates/ok-solver/src/compressible.rs`).
//!
//! Covers:
//! 1. **Ideal Gas Thermodynamics (SI):** configurable `gamma`, `R_gas` (presets: Air `1.4`,
//!    Helium/Argon `1.667`, CO2 `1.289`), `c_p`, `c_v`, speed of sound `a`, Mach `M`,
//!    isentropic stagnation `(T0, p0)`, and strict physical validation.
//! 2. **1D Sod Shock Tube (transient Euler):** conservative `U = [rho, rho*u, E]`,
//!    `FluxScheme::{Rusanov, Hllc}` (PVRS wave-speed estimate), `ReconScheme::{FirstOrder, Muscl}`
//!    (`vanLeer` limiter on primitive `[rho, u, p]` + `SSP-RK2`), and **exact Newton–Raphson
//!    Riemann solver** covering rarefactions, contact discontinuities, and shocks.
//! 3. **Quasi-1D `De Laval` Converging-Diverging Nozzle:** smooth parabolic area `A(x)` with
//!    conservative geometric source `p_i * (A_{i+1/2} - A_{i-1/2}) / dx`, exact quiescent patch
//!    test, three textbook regimes (`nozzle-subsonic`, `nozzle-supersonic`, `nozzle-shock`), and
//!    exact analytical isentropic + Rankine–Hugoniot normal-shock solution.
//!
//! Zero external dependencies; derived from Toro (*Riemann Solvers and Numerical Methods for Fluid
//! Dynamics*) and Anderson (*Modern Compressible Flow*). Status label: **`AnalyticalEuler`**.

use ok_core::CoreError;

/// Ideal gas properties in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdealGas {
    /// Ratio of specific heats `gamma = c_p / c_v` (`> 1.0`).
    pub gamma: f64,
    /// Specific gas constant `R` (`J/(kg·K)`, `> 0.0`).
    pub r_gas: f64,
}

impl Default for IdealGas {
    fn default() -> Self {
        Self::air()
    }
}

impl IdealGas {
    /// Dry air (`gamma = 1.4`, `R = 287.058 J/(kg·K)`).
    #[must_use]
    pub const fn air() -> Self {
        Self {
            gamma: 1.4,
            r_gas: 287.058,
        }
    }

    /// Helium monatomic gas (`gamma = 1.667`, `R = 2077.0 J/(kg·K)`).
    #[must_use]
    pub const fn helium() -> Self {
        Self {
            gamma: 1.667,
            r_gas: 2077.0,
        }
    }

    /// Argon monatomic gas (`gamma = 1.667`, `R = 208.13 J/(kg·K)`).
    #[must_use]
    pub const fn argon() -> Self {
        Self {
            gamma: 1.667,
            r_gas: 208.13,
        }
    }

    /// Carbon dioxide (`gamma = 1.289`, `R = 188.92 J/(kg·K)`).
    #[must_use]
    pub const fn co2() -> Self {
        Self {
            gamma: 1.289,
            r_gas: 188.92,
        }
    }

    /// Validate gas parameters (`gamma > 1.0`, `r_gas > 0.0`, finite).
    pub fn validate(self) -> Result<(), CoreError> {
        if !self.gamma.is_finite() || self.gamma <= 1.0 || self.gamma >= 5.0 {
            return Err(CoreError::Validation(format!(
                "IdealGas gamma must be finite and in (1.0, 5.0), got {}",
                self.gamma
            )));
        }
        if !self.r_gas.is_finite() || self.r_gas <= 0.0 {
            return Err(CoreError::Validation(format!(
                "IdealGas r_gas must be finite and > 0, got {}",
                self.r_gas
            )));
        }
        Ok(())
    }

    /// Validate primitive density and pressure (`> 0`, finite).
    pub fn validate_state(self, rho: f64, p: f64) -> Result<(), CoreError> {
        self.validate()?;
        if !rho.is_finite() || rho <= 0.0 {
            return Err(CoreError::Validation(format!(
                "Gas density rho must be finite and > 0, got {rho}"
            )));
        }
        if !p.is_finite() || p <= 0.0 {
            return Err(CoreError::Validation(format!(
                "Gas pressure p must be finite and > 0, got {p}"
            )));
        }
        Ok(())
    }

    /// Specific heat at constant volume `c_v = R / (gamma - 1)`.
    #[must_use]
    pub fn cv(self) -> f64 {
        self.r_gas / (self.gamma - 1.0)
    }

    /// Specific heat at constant pressure `c_p = gamma * R / (gamma - 1)`.
    #[must_use]
    pub fn cp(self) -> f64 {
        self.gamma * self.cv()
    }

    /// Static temperature `T = p / (rho * R)`.
    #[must_use]
    pub fn temperature(self, rho: f64, p: f64) -> f64 {
        p / (rho * self.r_gas)
    }

    /// Speed of sound `a = sqrt(gamma * p / rho)`.
    #[must_use]
    pub fn speed_of_sound(self, rho: f64, p: f64) -> f64 {
        (self.gamma * p / rho).sqrt()
    }

    /// Local Mach number `M = |u| / a`.
    #[must_use]
    pub fn mach(self, rho: f64, u: f64, p: f64) -> f64 {
        u.abs() / self.speed_of_sound(rho, p)
    }

    /// Isentropic stagnation temperature `T0 = T * (1 + 0.5*(gamma-1)*M^2)`.
    #[must_use]
    pub fn stagnation_temp(self, t_static: f64, mach: f64) -> f64 {
        t_static * (1.0 + 0.5 * (self.gamma - 1.0) * mach * mach)
    }

    /// Isentropic stagnation pressure `p0 = p * (1 + 0.5*(gamma-1)*M^2)^(gamma/(gamma-1))`.
    #[must_use]
    pub fn stagnation_pressure(self, p_static: f64, mach: f64) -> f64 {
        let g = self.gamma;
        p_static * (1.0 + 0.5 * (g - 1.0) * mach * mach).powf(g / (g - 1.0))
    }

    /// Convert primitive `(rho, u, p)` to conservative `[rho, rho*u, E]`.
    #[must_use]
    pub fn prim_to_cons(self, rho: f64, u: f64, p: f64) -> [f64; 3] {
        let e = p / (self.gamma - 1.0) + 0.5 * rho * u * u;
        [rho, rho * u, e]
    }

    /// Convert conservative `[rho, rho*u, E]` to primitive `(rho, u, p)` with safe floor check.
    pub fn cons_to_prim(self, u_vec: [f64; 3]) -> Result<(f64, f64, f64), CoreError> {
        let rho = u_vec[0];
        if !rho.is_finite() || rho <= 0.0 {
            return Err(CoreError::Validation(format!(
                "Non-positive density encountered: {rho}"
            )));
        }
        let u = u_vec[1] / rho;
        let p = (self.gamma - 1.0) * (u_vec[2] - 0.5 * rho * u * u);
        if !p.is_finite() || p <= 0.0 {
            return Err(CoreError::Validation(format!(
                "Non-positive pressure encountered: {p}"
            )));
        }
        Ok((rho, u, p))
    }

    #[inline]
    fn euler_flux(self, prim: (f64, f64, f64)) -> [f64; 3] {
        let (rho, u, p) = prim;
        let e = p / (self.gamma - 1.0) + 0.5 * rho * u * u;
        [rho * u, rho * u * u + p, u * (e + p)]
    }
}

/// Numerical Riemann flux function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FluxScheme {
    Rusanov,
    #[default]
    Hllc,
}

impl FluxScheme {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rusanov => "rusanov",
            Self::Hllc => "hllc",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rusanov" | "llf" => Ok(Self::Rusanov),
            "hllc" => Ok(Self::Hllc),
            other => Err(CoreError::Validation(format!(
                "Unsupported flux scheme '{other}' (use hllc|rusanov)"
            ))),
        }
    }
}

/// Spatial/temporal reconstruction order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReconScheme {
    FirstOrder,
    #[default]
    Muscl,
}

impl ReconScheme {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstOrder => "o1",
            Self::Muscl => "muscl",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "o1" | "first" | "first-order" => Ok(Self::FirstOrder),
            "muscl" | "o2" | "second" => Ok(Self::Muscl),
            other => Err(CoreError::Validation(format!(
                "Unsupported reconstruction scheme '{other}' (use o1|muscl)"
            ))),
        }
    }
}

/// Supported built-in compressible gas-dynamics presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressiblePreset {
    #[default]
    Sod,
    NozzleSubsonic,
    NozzleSupersonic,
    NozzleShock,
}

impl CompressiblePreset {
    pub const ALL: [Self; 4] = [
        Self::Sod,
        Self::NozzleSubsonic,
        Self::NozzleSupersonic,
        Self::NozzleShock,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sod => "sod",
            Self::NozzleSubsonic => "nozzle-subsonic",
            Self::NozzleSupersonic => "nozzle-supersonic",
            Self::NozzleShock => "nozzle-shock",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sod" | "shock-tube" => Ok(Self::Sod),
            "nozzle-subsonic" | "subsonic" => Ok(Self::NozzleSubsonic),
            "nozzle-supersonic" | "supersonic" => Ok(Self::NozzleSupersonic),
            "nozzle-shock" | "normal-shock" | "shock" => Ok(Self::NozzleShock),
            other => Err(CoreError::Validation(format!(
                "Unsupported compressible preset '{other}' (use sod|nozzle-subsonic|nozzle-supersonic|nozzle-shock)"
            ))),
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Sod => "Sod Shock Tube",
            Self::NozzleSubsonic => "De Laval Nozzle (Subsonic)",
            Self::NozzleSupersonic => "De Laval Nozzle (Supersonic)",
            Self::NozzleShock => "De Laval Nozzle (Normal Shock)",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Sod => "لوله ضربه Sod",
            Self::NozzleSubsonic => "نازل همگرا-واگرا (زیرصوتی)",
            Self::NozzleSupersonic => "نازل همگرا-واگرا (فوق‌صوتی)",
            Self::NozzleShock => "نازل همگرا-واگرا (موج ضربه‌ای قائم)",
        }
    }
}

/// Sampled cell profile comparing numerical vs exact analytical Euler solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressibleSample {
    pub x: f64,
    pub area: f64,
    pub rho: f64,
    pub u: f64,
    pub p: f64,
    pub temp_k: f64,
    pub a: f64,
    pub mach: f64,
    pub p0: f64,
    pub t0: f64,
    pub exact_rho: f64,
    pub exact_u: f64,
    pub exact_p: f64,
    pub exact_mach: f64,
}

/// Relative error metrics against the exact analytical Euler solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldErrorPair {
    pub l1_rel: f64,
    pub l2_rel: f64,
}

/// Unified result payload from Sod Shock Tube or Quasi-1D De Laval Nozzle.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressibleResult {
    pub preset: CompressiblePreset,
    pub flux: FluxScheme,
    pub recon: ReconScheme,
    pub gamma: f64,
    pub n_cells: usize,
    pub steps: usize,
    pub t_end: f64,
    pub converged: bool,
    pub mass_cons_err: f64,
    pub mom_cons_err: f64,
    pub energy_cons_err: f64,
    pub err_rho: FieldErrorPair,
    pub err_u: FieldErrorPair,
    pub err_p: FieldErrorPair,
    pub err_mach: FieldErrorPair,
    pub m_dot_num: Option<f64>,
    pub m_dot_exact: Option<f64>,
    pub m_dot_err_rel: Option<f64>,
    pub shock_x_num: Option<f64>,
    pub shock_x_exact: Option<f64>,
    pub p02_over_p01_num: Option<f64>,
    pub p02_over_p01_exact: Option<f64>,
    pub samples: Vec<CompressibleSample>,
}

/// van Leer TVD slope limiter for primitive MUSCL reconstruction.
#[inline]
fn van_leer(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        (2.0 * a * b) / (a + b)
    }
}

/// Compute Rusanov (local Lax-Friedrichs) or HLLC interface flux between primitive states.
#[must_use]
pub fn riemann_flux(
    gas: IdealGas,
    scheme: FluxScheme,
    l: (f64, f64, f64),
    r: (f64, f64, f64),
) -> [f64; 3] {
    let (rho_l, u_l, p_l) = l;
    let (rho_r, u_r, p_r) = r;
    let a_l = gas.speed_of_sound(rho_l, p_l);
    let a_r = gas.speed_of_sound(rho_r, p_r);
    let fl = gas.euler_flux(l);
    let fr = gas.euler_flux(r);
    let ul = gas.prim_to_cons(rho_l, u_l, p_l);
    let ur = gas.prim_to_cons(rho_r, u_r, p_r);

    match scheme {
        FluxScheme::Rusanov => {
            let smax = (u_l.abs() + a_l).max(u_r.abs() + a_r);
            [
                0.5 * (fl[0] + fr[0]) - 0.5 * smax * (ur[0] - ul[0]),
                0.5 * (fl[1] + fr[1]) - 0.5 * smax * (ur[1] - ul[1]),
                0.5 * (fl[2] + fr[2]) - 0.5 * smax * (ur[2] - ul[2]),
            ]
        }
        FluxScheme::Hllc => {
            let g = gas.gamma;
            // PVRS pressure-based wave-speed estimate (Toro Ch. 10.5).
            let rho_bar = 0.5 * (rho_l + rho_r);
            let a_bar = 0.5 * (a_l + a_r);
            let p_pvrs = 0.5 * (p_l + p_r) - 0.5 * (u_r - u_l) * rho_bar * a_bar;
            let p_star = p_pvrs.max(0.0);
            let q_factor = |p_k: f64| {
                if p_star <= p_k {
                    1.0
                } else {
                    (1.0 + ((g + 1.0) / (2.0 * g)) * (p_star / p_k - 1.0)).sqrt()
                }
            };
            let s_l = u_l - a_l * q_factor(p_l);
            let s_r = u_r + a_r * q_factor(p_r);
            if s_l >= 0.0 {
                return fl;
            }
            if s_r <= 0.0 {
                return fr;
            }
            let num = p_r - p_l + rho_l * u_l * (s_l - u_l) - rho_r * u_r * (s_r - u_r);
            let den = rho_l * (s_l - u_l) - rho_r * (s_r - u_r);
            let s_star = if den.abs() > 1e-30 {
                num / den
            } else {
                0.5 * (u_l + u_r)
            };
            if s_star >= 0.0 {
                let d_l = (s_l - s_star).abs().max(1e-30) * (s_l - s_star).signum();
                let fac = rho_l * (s_l - u_l) / d_l;
                let e_star =
                    ul[2] / rho_l + (s_star - u_l) * (s_star + p_l / (rho_l * (s_l - u_l)));
                let u_sl = [fac, fac * s_star, fac * e_star];
                [
                    fl[0] + s_l * (u_sl[0] - ul[0]),
                    fl[1] + s_l * (u_sl[1] - ul[1]),
                    fl[2] + s_l * (u_sl[2] - ul[2]),
                ]
            } else {
                let d_r = (s_r - s_star).abs().max(1e-30) * (s_r - s_star).signum();
                let fac = rho_r * (s_r - u_r) / d_r;
                let e_star =
                    ur[2] / rho_r + (s_star - u_r) * (s_star + p_r / (rho_r * (s_r - u_r)));
                let u_sr = [fac, fac * s_star, fac * e_star];
                [
                    fr[0] + s_r * (u_sr[0] - ur[0]),
                    fr[1] + s_r * (u_sr[1] - ur[1]),
                    fr[2] + s_r * (u_sr[2] - ur[2]),
                ]
            }
        }
    }
}

/// Exact Riemann solver pressure function and derivative for side `K` (Toro Ch. 4).
fn riemann_fk(p: f64, rho_k: f64, p_k: f64, a_k: f64, g: f64) -> (f64, f64) {
    if p > p_k {
        let ak = 2.0 / ((g + 1.0) * rho_k);
        let bk = ((g - 1.0) / (g + 1.0)) * p_k;
        let q = (ak / (p + bk)).sqrt();
        let f = (p - p_k) * q;
        let df = q * (1.0 - 0.5 * (p - p_k) / (p + bk));
        (f, df)
    } else {
        let ratio = (p / p_k).max(1e-30);
        let exp1 = (g - 1.0) / (2.0 * g);
        let f = (2.0 * a_k / (g - 1.0)) * (ratio.powf(exp1) - 1.0);
        let df = (1.0 / (rho_k * a_k)) * ratio.powf(-(g + 1.0) / (2.0 * g));
        (f, df)
    }
}

/// Exact Riemann solver for 1D Euler initial states `l`, `r` at similarity coordinate `xi = (x-x0)/t`.
#[must_use]
pub fn exact_riemann_sample(
    gas: IdealGas,
    l: (f64, f64, f64),
    r: (f64, f64, f64),
    p_star: f64,
    u_star: f64,
    xi: f64,
) -> (f64, f64, f64) {
    let (rho_l, u_l, p_l) = l;
    let (rho_r, u_r, p_r) = r;
    let g = gas.gamma;
    let a_l = gas.speed_of_sound(rho_l, p_l);
    let a_r = gas.speed_of_sound(rho_r, p_r);
    let gm1_o_gp1 = (g - 1.0) / (g + 1.0);

    if xi <= u_star {
        if p_star > p_l {
            // Left shock
            let rho_sl = rho_l * ((p_star / p_l + gm1_o_gp1) / (gm1_o_gp1 * (p_star / p_l) + 1.0));
            let s_l = u_l
                - a_l * (((g + 1.0) / (2.0 * g)) * (p_star / p_l) + (g - 1.0) / (2.0 * g)).sqrt();
            if xi <= s_l {
                l
            } else {
                (rho_sl, u_star, p_star)
            }
        } else {
            // Left rarefaction
            let s_hl = u_l - a_l;
            if xi <= s_hl {
                return l;
            }
            let a_sl = a_l * (p_star / p_l).powf((g - 1.0) / (2.0 * g));
            let s_tl = u_star - a_sl;
            if xi > s_tl {
                let rho_sl = rho_l * (p_star / p_l).powf(1.0 / g);
                (rho_sl, u_star, p_star)
            } else {
                let u = (2.0 / (g + 1.0)) * (a_l + 0.5 * (g - 1.0) * u_l + xi);
                let c = (2.0 / (g + 1.0)) * (a_l + 0.5 * (g - 1.0) * (u_l - xi));
                let rho = rho_l * (c / a_l).powf(2.0 / (g - 1.0));
                let p = p_l * (c / a_l).powf(2.0 * g / (g - 1.0));
                (rho, u, p)
            }
        }
    } else if p_star > p_r {
        // Right shock
        let rho_sr = rho_r * ((p_star / p_r + gm1_o_gp1) / (gm1_o_gp1 * (p_star / p_r) + 1.0));
        let s_r =
            u_r + a_r * (((g + 1.0) / (2.0 * g)) * (p_star / p_r) + (g - 1.0) / (2.0 * g)).sqrt();
        if xi >= s_r {
            r
        } else {
            (rho_sr, u_star, p_star)
        }
    } else {
        // Right rarefaction
        let s_hr = u_r + a_r;
        if xi >= s_hr {
            return r;
        }
        let a_sr = a_r * (p_star / p_r).powf((g - 1.0) / (2.0 * g));
        let s_tr = u_star + a_sr;
        if xi <= s_tr {
            let rho_sr = rho_r * (p_star / p_r).powf(1.0 / g);
            (rho_sr, u_star, p_star)
        } else {
            let u = (2.0 / (g + 1.0)) * (-a_r + 0.5 * (g - 1.0) * u_r + xi);
            let c = (2.0 / (g + 1.0)) * (a_r - 0.5 * (g - 1.0) * (u_r - xi));
            let rho = rho_r * (c / a_r).powf(2.0 / (g - 1.0));
            let p = p_r * (c / a_r).powf(2.0 * g / (g - 1.0));
            (rho, u, p)
        }
    }
}

/// Solve exact star-region `(p_star, u_star)` via Newton–Raphson.
pub fn exact_riemann_star(
    gas: IdealGas,
    l: (f64, f64, f64),
    r: (f64, f64, f64),
) -> Result<(f64, f64), CoreError> {
    gas.validate_state(l.0, l.2)?;
    gas.validate_state(r.0, r.2)?;
    let g = gas.gamma;
    let a_l = gas.speed_of_sound(l.0, l.2);
    let a_r = gas.speed_of_sound(r.0, r.2);
    let mut p = (0.5 * (l.2 + r.2) - 0.125 * (r.1 - l.1) * (l.0 + r.0) * (a_l + a_r)).max(1e-6);
    for _ in 0..80 {
        let (fl, dfl) = riemann_fk(p, l.0, l.2, a_l, g);
        let (fr, dfr) = riemann_fk(p, r.0, r.2, a_r, g);
        let f = fl + fr + (r.1 - l.1);
        let df = (dfl + dfr).max(1e-30);
        let p_new = (p - f / df).max(1e-12);
        let rel = (p_new - p).abs() / (0.5 * (p_new + p)).max(1e-30);
        p = p_new;
        if rel < 1e-13 {
            break;
        }
    }
    let (fl, _) = riemann_fk(p, l.0, l.2, a_l, g);
    let (fr, _) = riemann_fk(p, r.0, r.2, a_r, g);
    let u_star = 0.5 * (l.1 + r.1) + 0.5 * (fr - fl);
    Ok((p, u_star))
}

fn compute_err_pair(num: &[f64], ex: &[f64]) -> FieldErrorPair {
    let mut num1 = 0.0_f64;
    let mut den1 = 0.0_f64;
    let mut num2 = 0.0_f64;
    let mut den2 = 0.0_f64;
    for (&a, &b) in num.iter().zip(ex.iter()) {
        let d = (a - b).abs();
        num1 += d;
        den1 += b.abs();
        num2 += d * d;
        den2 += b * b;
    }
    FieldErrorPair {
        l1_rel: num1 / den1.max(1e-12),
        l2_rel: (num2 / den2.max(1e-24)).sqrt(),
    }
}

/// Compute MUSCL reconstructed left/right primitive states at interior face `f` (`cell[f]` | `cell[f+1]`).
fn reconstruct_pair(
    prim: &[(f64, f64, f64)],
    f: usize,
    recon: ReconScheme,
) -> ((f64, f64, f64), (f64, f64, f64)) {
    let n = prim.len();
    let cl = prim[f];
    let cr = prim[f + 1];
    if recon == ReconScheme::FirstOrder || n < 3 {
        return (cl, cr);
    }
    let slope_at = |i: usize| -> (f64, f64, f64) {
        if i == 0 || i + 1 >= n {
            return (0.0, 0.0, 0.0);
        }
        let pm = prim[i - 1];
        let pc = prim[i];
        let pp = prim[i + 1];
        (
            van_leer(pc.0 - pm.0, pp.0 - pc.0),
            van_leer(pc.1 - pm.1, pp.1 - pc.1),
            van_leer(pc.2 - pm.2, pp.2 - pc.2),
        )
    };
    let sl = slope_at(f);
    let sr = slope_at(f + 1);
    let cand_l = (cl.0 + 0.5 * sl.0, cl.1 + 0.5 * sl.1, cl.2 + 0.5 * sl.2);
    let cand_r = (cr.0 - 0.5 * sr.0, cr.1 - 0.5 * sr.1, cr.2 - 0.5 * sr.2);
    let left = if cand_l.0 > 1e-10 && cand_l.2 > 1e-10 {
        cand_l
    } else {
        cl
    };
    let right = if cand_r.0 > 1e-10 && cand_r.2 > 1e-10 {
        cand_r
    } else {
        cr
    };
    (left, right)
}

/// Solve the classic 1D Sod Shock Tube (`[0, 1]`, diaphragm at `x = 0.5`,
/// `rho_L=1.0, p_L=1.0, u_L=0.0 | rho_R=0.125, p_R=0.1, u_R=0.0`).
pub fn solve_sod_shock_tube(
    gas: IdealGas,
    flux: FluxScheme,
    recon: ReconScheme,
    n_cells: usize,
    t_end: f64,
    cfl: f64,
) -> Result<CompressibleResult, CoreError> {
    gas.validate()?;
    if n_cells < 16 {
        return Err(CoreError::Validation(
            "Sod shock tube requires n_cells >= 16".to_owned(),
        ));
    }
    if !t_end.is_finite() || t_end <= 0.0 || t_end > 0.24 {
        return Err(CoreError::Validation(format!(
            "Sod shock tube t_end must be in (0, 0.24] to keep waves inside [0, 1], got {t_end}"
        )));
    }
    let cfl = cfl.clamp(0.05, 0.8);
    let dx = 1.0 / n_cells as f64;
    let l_init = (1.0_f64, 0.0_f64, 1.0_f64);
    let r_init = (0.125_f64, 0.0_f64, 0.1_f64);
    let (p_star, u_star) = exact_riemann_star(gas, l_init, r_init)?;

    let mut u_state: Vec<[f64; 3]> = (0..n_cells)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx;
            let st = if x < 0.5 { l_init } else { r_init };
            gas.prim_to_cons(st.0, st.1, st.2)
        })
        .collect();

    let tot = |arr: &[[f64; 3]]| -> [f64; 3] {
        let mut s = [0.0_f64; 3];
        for v in arr {
            s[0] += v[0] * dx;
            s[1] += v[1] * dx;
            s[2] += v[2] * dx;
        }
        s
    };
    let init_tot = tot(&u_state);

    let rhs_fn = |arr: &[[f64; 3]]| -> Result<Vec<[f64; 3]>, CoreError> {
        let prim: Vec<(f64, f64, f64)> = arr
            .iter()
            .map(|&v| gas.cons_to_prim(v))
            .collect::<Result<_, _>>()?;
        let mut fluxes = Vec::with_capacity(n_cells + 1);
        // Zero-gradient ghost boundaries (waves stay strictly interior for t_end <= 0.24).
        fluxes.push(riemann_flux(gas, flux, prim[0], prim[0]));
        for f in 0..(n_cells - 1) {
            let (pl, pr) = reconstruct_pair(&prim, f, recon);
            fluxes.push(riemann_flux(gas, flux, pl, pr));
        }
        fluxes.push(riemann_flux(
            gas,
            flux,
            prim[n_cells - 1],
            prim[n_cells - 1],
        ));
        let mut rhs = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            rhs.push([
                -(fluxes[i + 1][0] - fluxes[i][0]) / dx,
                -(fluxes[i + 1][1] - fluxes[i][1]) / dx,
                -(fluxes[i + 1][2] - fluxes[i][2]) / dx,
            ]);
        }
        Ok(rhs)
    };

    let mut t = 0.0_f64;
    let mut steps = 0_usize;
    while t < t_end - 1e-15 {
        let mut smax = 1e-6_f64;
        for &uv in &u_state {
            let (rho, u, p) = gas.cons_to_prim(uv)?;
            smax = smax.max(u.abs() + gas.speed_of_sound(rho, p));
        }
        let dt = (cfl * dx / smax).min(t_end - t);
        let r0 = rhs_fn(&u_state)?;
        let mut u1 = vec![[0.0; 3]; n_cells];
        for i in 0..n_cells {
            u1[i] = [
                u_state[i][0] + dt * r0[i][0],
                u_state[i][1] + dt * r0[i][1],
                u_state[i][2] + dt * r0[i][2],
            ];
        }
        if recon == ReconScheme::Muscl {
            let r1 = rhs_fn(&u1)?;
            for i in 0..n_cells {
                u_state[i] = [
                    0.5 * (u_state[i][0] + u1[i][0] + dt * r1[i][0]),
                    0.5 * (u_state[i][1] + u1[i][1] + dt * r1[i][1]),
                    0.5 * (u_state[i][2] + u1[i][2] + dt * r1[i][2]),
                ];
            }
        } else {
            u_state = u1;
        }
        t += dt;
        steps += 1;
        if steps > 50_000 {
            return Err(CoreError::Validation(
                "Sod shock tube exceeded safety step cap (50000)".to_owned(),
            ));
        }
    }

    let final_tot = tot(&u_state);
    let mass_err = (final_tot[0] - init_tot[0]).abs() / init_tot[0].abs().max(1e-30);
    // Waves remain strictly inside (0, 1), so net boundary pressure impulse is `(p_L - p_R) * t_end`.
    let expected_mom = init_tot[1] + (l_init.2 - r_init.2) * t_end;
    let mom_err = (final_tot[1] - expected_mom).abs() / (l_init.2 * t_end).max(1e-30);
    let energy_err = (final_tot[2] - init_tot[2]).abs() / init_tot[2].abs().max(1e-30);

    let mut samples = Vec::with_capacity(n_cells);
    let (mut nr, mut nu, mut np, mut nm) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut er, mut eu, mut ep, mut em) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, &uv) in u_state.iter().enumerate() {
        let x = (i as f64 + 0.5) * dx;
        let (rho, u, p) = gas.cons_to_prim(uv)?;
        let a = gas.speed_of_sound(rho, p);
        let mach = u.abs() / a;
        let temp_k = gas.temperature(rho, p);
        let ex = exact_riemann_sample(gas, l_init, r_init, p_star, u_star, (x - 0.5) / t_end);
        let ex_m = gas.mach(ex.0, ex.1, ex.2);
        nr.push(rho);
        nu.push(u);
        np.push(p);
        nm.push(mach);
        er.push(ex.0);
        eu.push(ex.1);
        ep.push(ex.2);
        em.push(ex_m);
        samples.push(CompressibleSample {
            x,
            area: 1.0,
            rho,
            u,
            p,
            temp_k,
            a,
            mach,
            p0: gas.stagnation_pressure(p, mach),
            t0: gas.stagnation_temp(temp_k, mach),
            exact_rho: ex.0,
            exact_u: ex.1,
            exact_p: ex.2,
            exact_mach: ex_m,
        });
    }

    Ok(CompressibleResult {
        preset: CompressiblePreset::Sod,
        flux,
        recon,
        gamma: gas.gamma,
        n_cells,
        steps,
        t_end,
        converged: true,
        mass_cons_err: mass_err,
        mom_cons_err: mom_err,
        energy_cons_err: energy_err,
        err_rho: compute_err_pair(&nr, &er),
        err_u: compute_err_pair(&nu, &eu),
        err_p: compute_err_pair(&np, &ep),
        err_mach: compute_err_pair(&nm, &em),
        m_dot_num: None,
        m_dot_exact: None,
        m_dot_err_rel: None,
        shock_x_num: None,
        shock_x_exact: None,
        p02_over_p01_num: None,
        p02_over_p01_exact: None,
        samples,
    })
}

/// Smooth symmetric parabolic De Laval nozzle area profile `A(x) = 1.0 + 1.2 * ((x - 1.5)/1.5)^2`
/// on `[0, 3.0]` (`A_in = A_out = 2.2`, throat `A* = 1.0` at `x_t = 1.5`).
#[inline]
#[must_use]
pub fn nozzle_area(x: f64) -> f64 {
    let s = (x - 1.5) / 1.5;
    1.0 + 1.2 * s * s
}

fn area_mach_ratio(m: f64, g: f64) -> f64 {
    let fac = (2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * m * m);
    (1.0 / m.max(1e-12)) * fac.powf((g + 1.0) / (2.0 * (g - 1.0)))
}

fn solve_mach_from_area(a_ratio: f64, g: f64, supersonic: bool) -> f64 {
    if a_ratio <= 1.0 + 1e-12 {
        return 1.0;
    }
    let (mut lo, mut hi) = if supersonic {
        (1.0 + 1e-9, 10.0)
    } else {
        (1e-6, 1.0 - 1e-9)
    };
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let val = area_mach_ratio(mid, g);
        if supersonic {
            if val < a_ratio {
                lo = mid;
            } else {
                hi = mid;
            }
        } else if val > a_ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn normal_shock_p0_ratio(m1: f64, g: f64) -> f64 {
    let t1 = ((g + 1.0) * m1 * m1) / (2.0 + (g - 1.0) * m1 * m1);
    let t2 = (g + 1.0) / (2.0 * g * m1 * m1 - (g - 1.0));
    t1.powf(g / (g - 1.0)) * t2.powf(1.0 / (g - 1.0))
}

fn normal_shock_m2(m1: f64, g: f64) -> f64 {
    ((1.0 + 0.5 * (g - 1.0) * m1 * m1) / (g * m1 * m1 - 0.5 * (g - 1.0))).sqrt()
}

/// Quiescent patch test on the variable-area De Laval nozzle (`u = 0`, uniform `rho, p`).
/// Verifies conservative geometric source `p_i * (A_{i+1/2} - A_{i-1/2}) / dx` balances
/// pressure fluxes exactly to machine precision (`|u| < 1e-12`).
pub fn run_nozzle_quiescent_patch_test(
    gas: IdealGas,
    flux: FluxScheme,
    n_cells: usize,
    steps: usize,
) -> Result<f64, CoreError> {
    gas.validate()?;
    let length = 3.0_f64;
    let dx = length / n_cells as f64;
    let af: Vec<f64> = (0..=n_cells).map(|i| nozzle_area(i as f64 * dx)).collect();
    let ac: Vec<f64> = (0..n_cells).map(|i| 0.5 * (af[i] + af[i + 1])).collect();
    let rho0 = 1.2_f64;
    let p0 = 101_325.0_f64;
    let mut w: Vec<[f64; 3]> = (0..n_cells)
        .map(|i| {
            let uv = gas.prim_to_cons(rho0, 0.0, p0);
            [ac[i] * uv[0], ac[i] * uv[1], ac[i] * uv[2]]
        })
        .collect();
    let a0 = gas.speed_of_sound(rho0, p0);
    let dt = 0.4 * dx / a0;
    for _ in 0..steps {
        let prim: Vec<(f64, f64, f64)> = (0..n_cells)
            .map(|i| {
                gas.cons_to_prim([w[i][0] / ac[i], w[i][1] / ac[i], w[i][2] / ac[i]])
                    .expect("quiescent state")
            })
            .collect();
        let mut flxs = Vec::with_capacity(n_cells + 1);
        flxs.push(riemann_flux(gas, flux, prim[0], prim[0]));
        for f in 0..(n_cells - 1) {
            flxs.push(riemann_flux(gas, flux, prim[f], prim[f + 1]));
        }
        flxs.push(riemann_flux(
            gas,
            flux,
            prim[n_cells - 1],
            prim[n_cells - 1],
        ));
        for i in 0..n_cells {
            let da = (af[i + 1] - af[i]) / dx;
            w[i][0] -= (dt / dx) * (af[i + 1] * flxs[i + 1][0] - af[i] * flxs[i][0]);
            w[i][1] +=
                dt * (-(af[i + 1] * flxs[i + 1][1] - af[i] * flxs[i][1]) / dx + prim[i].2 * da);
            w[i][2] -= (dt / dx) * (af[i + 1] * flxs[i + 1][2] - af[i] * flxs[i][2]);
        }
    }
    let mut max_u = 0.0_f64;
    for i in 0..n_cells {
        let (_, u, _) = gas.cons_to_prim([w[i][0] / ac[i], w[i][1] / ac[i], w[i][2] / ac[i]])?;
        max_u = max_u.max(u.abs());
    }
    Ok(max_u)
}

/// Solve Quasi-1D De Laval nozzle (`subsonic`, `supersonic`, or `normal-shock`) against
/// exact analytical isentropic + Rankine–Hugoniot normal-shock solution.
#[allow(clippy::too_many_lines)]
pub fn solve_de_laval_nozzle(
    gas: IdealGas,
    preset: CompressiblePreset,
    flux: FluxScheme,
    recon: ReconScheme,
    n_cells: usize,
    pb_ratio_override: Option<f64>,
) -> Result<CompressibleResult, CoreError> {
    gas.validate()?;
    if preset == CompressiblePreset::Sod {
        return Err(CoreError::Validation(
            "Use solve_sod_shock_tube for Sod preset".to_owned(),
        ));
    }
    if n_cells < 20 {
        return Err(CoreError::Validation(
            "De Laval nozzle requires n_cells >= 20".to_owned(),
        ));
    }
    let g = gas.gamma;
    let p0_in = 101_325.0_f64;
    let t0_in = 300.0_f64;
    let length = 3.0_f64;
    let dx = length / n_cells as f64;
    let a_t = 1.0_f64;
    let a_e = nozzle_area(length);

    let m_sup_e = solve_mach_from_area(a_e / a_t, g, true);
    let p_sup_ratio = (1.0 + 0.5 * (g - 1.0) * m_sup_e * m_sup_e).powf(-g / (g - 1.0));
    let m_sub_e = solve_mach_from_area(a_e / a_t, g, false);
    let p_sub_limit = (1.0 + 0.5 * (g - 1.0) * m_sub_e * m_sub_e).powf(-g / (g - 1.0));
    let p_ns_exit = p_sup_ratio * (1.0 + (2.0 * g / (g + 1.0)) * (m_sup_e * m_sup_e - 1.0));

    let pb_ratio = match preset {
        CompressiblePreset::NozzleSubsonic => pb_ratio_override.unwrap_or(0.97),
        CompressiblePreset::NozzleSupersonic => pb_ratio_override.unwrap_or(p_sup_ratio),
        CompressiblePreset::NozzleShock => pb_ratio_override.unwrap_or(0.65),
        CompressiblePreset::Sod => unreachable!(),
    };
    if !pb_ratio.is_finite() || pb_ratio <= 0.0 || pb_ratio >= 1.0 {
        return Err(CoreError::Validation(format!(
            "Nozzle pb_ratio must be in (0, 1), got {pb_ratio}"
        )));
    }
    let pb = pb_ratio * p0_in;

    // Build exact analytical reference profile and mass flow.
    type ExactNozzleFn = Box<dyn Fn(f64) -> (f64, f64, f64, f64)>;
    let mut shock_x_exact = None;
    let mut p02_exact = None;
    let choked_factor =
        (g / gas.r_gas).sqrt() * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
    let (m_dot_exact, exact_at): (f64, ExactNozzleFn) = match preset {
        CompressiblePreset::NozzleSubsonic => {
            let pr = pb_ratio.max(p_sub_limit + 1e-4);
            let me = ((2.0 / (g - 1.0)) * (pr.powf(-(g - 1.0) / g) - 1.0))
                .max(1e-8)
                .sqrt();
            let a_star = a_e / area_mach_ratio(me, g);
            let mdot = a_star * p0_in / t0_in.sqrt() * choked_factor;
            (
                mdot,
                Box::new(move |x: f64| {
                    let a = nozzle_area(x);
                    let m = solve_mach_from_area(a / a_star, g, false);
                    let t = t0_in / (1.0 + 0.5 * (g - 1.0) * m * m);
                    let p = p0_in * (t / t0_in).powf(g / (g - 1.0));
                    let rho = p / (gas.r_gas * t);
                    (rho, m * gas.speed_of_sound(rho, p), p, m)
                }),
            )
        }
        CompressiblePreset::NozzleSupersonic => {
            let mdot = a_t * p0_in / t0_in.sqrt() * choked_factor;
            (
                mdot,
                Box::new(move |x: f64| {
                    let a = nozzle_area(x);
                    let m = solve_mach_from_area(a / a_t, g, x > 1.5);
                    let t = t0_in / (1.0 + 0.5 * (g - 1.0) * m * m);
                    let p = p0_in * (t / t0_in).powf(g / (g - 1.0));
                    let rho = p / (gas.r_gas * t);
                    (rho, m * gas.speed_of_sound(rho, p), p, m)
                }),
            )
        }
        CompressiblePreset::NozzleShock => {
            if pb_ratio <= p_ns_exit || pb_ratio >= p_sub_limit {
                return Err(CoreError::Validation(format!(
                    "nozzle-shock requires pb_ratio in ({p_ns_exit:.4}, {p_sub_limit:.4}), got {pb_ratio:.4}"
                )));
            }
            let mdot = a_t * p0_in / t0_in.sqrt() * choked_factor;
            let c_val =
                (a_t / (pb_ratio * a_e)) * (2.0 / (g + 1.0)).powf((g + 1.0) / (2.0 * (g - 1.0)));
            let me = ((-1.0 + (1.0 + 2.0 * (g - 1.0) * c_val * c_val).sqrt()) / (g - 1.0)).sqrt();
            let p02_r = pb_ratio * (1.0 + 0.5 * (g - 1.0) * me * me).powf(g / (g - 1.0));
            // Invert normal_shock_p0_ratio(m1) == p02_r (monotonically decreasing in m1 > 1).
            let mut lo = 1.0 + 1e-6;
            let mut hi = m_sup_e;
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                if normal_shock_p0_ratio(mid, g) > p02_r {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let m1_s = 0.5 * (lo + hi);
            let a_shock = a_t * area_mach_ratio(m1_s, g);
            let xs = 1.5 + 1.5 * ((a_shock - 1.0) / 1.2).max(0.0).sqrt();
            let a_star2 = a_t / p02_r;
            let p02_abs = p02_r * p0_in;
            shock_x_exact = Some(xs);
            p02_exact = Some(p02_r);
            (
                mdot,
                Box::new(move |x: f64| {
                    let a = nozzle_area(x);
                    if x <= xs {
                        let m = solve_mach_from_area(a / a_t, g, x > 1.5);
                        let t = t0_in / (1.0 + 0.5 * (g - 1.0) * m * m);
                        let p = p0_in * (t / t0_in).powf(g / (g - 1.0));
                        let rho = p / (gas.r_gas * t);
                        (rho, m * gas.speed_of_sound(rho, p), p, m)
                    } else {
                        let m = solve_mach_from_area(a / a_star2, g, false);
                        let t = t0_in / (1.0 + 0.5 * (g - 1.0) * m * m);
                        let p = p02_abs * (t / t0_in).powf(g / (g - 1.0));
                        let rho = p / (gas.r_gas * t);
                        (rho, m * gas.speed_of_sound(rho, p), p, m)
                    }
                }),
            )
        }
        CompressiblePreset::Sod => unreachable!(),
    };

    // Discretize geometry and initialize conservative state `W_i = A_i * U_i`.
    let af: Vec<f64> = (0..=n_cells).map(|i| nozzle_area(i as f64 * dx)).collect();
    let ac: Vec<f64> = (0..n_cells).map(|i| 0.5 * (af[i] + af[i + 1])).collect();
    let mut w: Vec<[f64; 3]> = (0..n_cells)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx;
            let t_init = t0_in * (1.0 - 0.1 * (x / length)).max(0.5);
            let p_init = p0_in * (1.0 - (1.0 - pb_ratio) * (x / length)).max(pb_ratio * 0.5);
            let rho_init = p_init / (gas.r_gas * t_init);
            let u_init = if preset == CompressiblePreset::NozzleSubsonic {
                60.0
            } else {
                200.0 + 180.0 * (x / length)
            };
            let uv = gas.prim_to_cons(rho_init, u_init, p_init);
            [ac[i] * uv[0], ac[i] * uv[1], ac[i] * uv[2]]
        })
        .collect();

    let cp = gas.cp();
    let max_steps = 40_000_usize;
    let cfl_base = 0.6_f64;
    let cfl_high = 2.2_f64;
    let mut steps = 0_usize;
    let mut converged = false;

    // Jameson (1983) conservative tridiagonal Implicit Residual Smoothing (IRS):
    // `(1 + 2*eps) R_bar_i - eps * (R_bar_{i-1} + R_bar_{i+1}) = R_i` (zero-flux endpoints).
    // Preserves exact steady-state (`R == 0 <=> R_bar == 0`) and couples cleanly with
    // Jameson 4-stage Runge-Kutta (`alpha = [1/4, 1/3, 1/2, 1]`, imaginary-axis limit 2*sqrt(2)).
    let smooth_residual = |r: &[[f64; 3]], eps: f64, out: &mut [[f64; 3]]| {
        let n = r.len();
        if eps <= 1e-12 || n < 3 {
            out.copy_from_slice(r);
            return;
        }
        let mut c_prime = vec![0.0_f64; n];
        let mut d_prime = vec![[0.0_f64; 3]; n];
        let b0 = 1.0 + eps;
        c_prime[0] = -eps / b0;
        for k in 0..3 {
            d_prime[0][k] = r[0][k] / b0;
        }
        for i in 1..(n - 1) {
            let denom = (1.0 + 2.0 * eps) + eps * c_prime[i - 1];
            c_prime[i] = -eps / denom;
            for k in 0..3 {
                d_prime[i][k] = (r[i][k] + eps * d_prime[i - 1][k]) / denom;
            }
        }
        let denom_last = (1.0 + eps) + eps * c_prime[n - 2];
        for k in 0..3 {
            out[n - 1][k] = (r[n - 1][k] + eps * d_prime[n - 2][k]) / denom_last;
        }
        for i in (0..(n - 1)).rev() {
            for k in 0..3 {
                out[i][k] = d_prime[i][k] - c_prime[i] * out[i + 1][k];
            }
        }
    };

    let state_positive = |arr: &[[f64; 3]]| -> bool {
        arr.iter().enumerate().all(|(i, &wv)| {
            gas.cons_to_prim([wv[0] / ac[i], wv[1] / ac[i], wv[2] / ac[i]])
                .is_ok()
        })
    };

    let rhs_nozzle = |arr: &[[f64; 3]]| -> Result<Vec<[f64; 3]>, CoreError> {
        let mut prim = Vec::with_capacity(n_cells);
        for (i, &wv) in arr.iter().enumerate() {
            prim.push(gas.cons_to_prim([wv[0] / ac[i], wv[1] / ac[i], wv[2] / ac[i]])?);
        }
        // Non-reflecting subsonic inlet fixing stagnation `(p0_in, T0_in)` using outgoing
        // Riemann invariant `R^- = u_0 - 2*a_0/(gamma-1)` and constant stagnation enthalpy.
        let p0_cell = prim[0];
        let a0_cell = gas.speed_of_sound(p0_cell.0, p0_cell.2);
        let r_minus = p0_cell.1 - 2.0 * a0_cell / (g - 1.0);
        let a_stag_sq = g * gas.r_gas * t0_in;
        let qa = 0.5 * (g + 1.0);
        let qb = -(g - 1.0) * r_minus;
        let qc = 0.5 * (g - 1.0) * r_minus * r_minus - 2.0 * a_stag_sq / (g - 1.0);
        let disc = (qb * qb - 4.0 * qa * qc).max(0.0);
        let u_in = ((-qb + disc.sqrt()) / (2.0 * qa)).clamp(0.5, (1.8 * cp * t0_in).sqrt());
        let t_in = (t0_in - 0.5 * u_in * u_in / cp).max(0.2 * t0_in);
        let p_in = p0_in * (t_in / t0_in).powf(g / (g - 1.0));
        let rho_in = p_in / (gas.r_gas * t_in);
        let ghost_l = (rho_in, u_in, p_in);

        // Outlet: supersonic extrapolation or non-reflecting characteristic back-pressure outflow.
        let pr_last = prim[n_cells - 1];
        let ghost_r = if preset == CompressiblePreset::NozzleSupersonic {
            pr_last
        } else {
            let a_e_loc = gas.speed_of_sound(pr_last.0, pr_last.2);
            let rho_o = (pr_last.0 + (pb - pr_last.2) / (a_e_loc * a_e_loc)).max(0.05 * pr_last.0);
            let u_o = (pr_last.1 + (pr_last.2 - pb) / (pr_last.0 * a_e_loc)).max(0.5);
            (rho_o, u_o, pb)
        };

        let mut flxs = Vec::with_capacity(n_cells + 1);
        flxs.push(riemann_flux(gas, flux, ghost_l, prim[0]));
        for f in 0..(n_cells - 1) {
            let (pl, pr) = reconstruct_pair(&prim, f, recon);
            flxs.push(riemann_flux(gas, flux, pl, pr));
        }
        flxs.push(riemann_flux(gas, flux, pr_last, ghost_r));

        let mut rhs = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            let da = (af[i + 1] - af[i]) / dx;
            rhs.push([
                -(af[i + 1] * flxs[i + 1][0] - af[i] * flxs[i][0]) / dx,
                -(af[i + 1] * flxs[i + 1][1] - af[i] * flxs[i][1]) / dx + prim[i].2 * da,
                -(af[i + 1] * flxs[i + 1][2] - af[i] * flxs[i][2]) / dx,
            ]);
        }
        Ok(rhs)
    };

    let mut t_sim = 0.0_f64;
    let rho_ref = p0_in / (gas.r_gas * t0_in);
    let mut dt_loc = vec![0.0_f64; n_cells];
    let mut w_stage = vec![[0.0; 3]; n_cells];
    let mut r_smooth = vec![[0.0; 3]; n_cells];
    let mut cfl_cap = cfl_high;
    const RK4_ALPHA: [f64; 4] = [0.25, 1.0 / 3.0, 0.5, 1.0];

    for step in 1..=max_steps {
        let ramp = ((step.saturating_sub(50)) as f64 / 300.0).clamp(0.0, 1.0);
        let mut cfl_try = (cfl_base + ramp * (cfl_cap - cfl_base)).max(cfl_base);
        let r0 = rhs_nozzle(&w)?;
        // Measure true unsmoothed steady-state continuity residual.
        let mut max_drho = 0.0_f64;
        for i in 0..n_cells {
            max_drho = max_drho.max((r0[i][0] / ac[i]).abs() / rho_ref);
        }

        let mut dt_min = f64::INFINITY;
        let mut accepted = false;
        for attempt in 0..2 {
            if attempt == 1 {
                cfl_try = cfl_base;
                cfl_cap = (0.75 * cfl_cap).max(cfl_base);
            }
            let eps = if cfl_try > 1.2 {
                0.25 * ((cfl_try / 1.2).powi(2) - 1.0)
            } else {
                0.0
            };
            dt_min = f64::INFINITY;
            for (i, &wv) in w.iter().enumerate() {
                let (rho, u, p) =
                    gas.cons_to_prim([wv[0] / ac[i], wv[1] / ac[i], wv[2] / ac[i]])?;
                let smax = u.abs() + gas.speed_of_sound(rho, p);
                let dti = cfl_try * dx / smax.max(1e-6);
                dt_loc[i] = dti;
                dt_min = dt_min.min(dti);
            }
            let mut stage_ok = true;
            for (s_idx, &alpha) in RK4_ALPHA.iter().enumerate() {
                let r_cur = if s_idx == 0 {
                    r0.clone()
                } else {
                    match rhs_nozzle(&w_stage) {
                        Ok(rv) => rv,
                        Err(_) => {
                            stage_ok = false;
                            break;
                        }
                    }
                };
                smooth_residual(&r_cur, eps, &mut r_smooth);
                for i in 0..n_cells {
                    let adt = alpha * dt_loc[i];
                    w_stage[i] = [
                        w[i][0] + adt * r_smooth[i][0],
                        w[i][1] + adt * r_smooth[i][1],
                        w[i][2] + adt * r_smooth[i][2],
                    ];
                }
                if !state_positive(&w_stage) {
                    stage_ok = false;
                    break;
                }
            }
            if stage_ok {
                w.copy_from_slice(&w_stage);
                accepted = true;
                break;
            }
        }
        if !accepted {
            return Err(CoreError::Validation(
                "De Laval nozzle step encountered non-positive state even at base CFL".to_owned(),
            ));
        }

        t_sim += dt_min;
        steps = step;
        if step >= 300 && step % 100 == 0 && max_drho < 1e-5 {
            converged = true;
            break;
        }
    }

    let mut samples = Vec::with_capacity(n_cells);
    let (mut nr, mut nu, mut np, mut nm) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut er, mut eu, mut ep, mut em) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut m_in_val = 0.0_f64;
    let mut m_out_val = 0.0_f64;
    let mut max_jump = 0.0_f64;
    let mut shock_x_num = None;
    let mut prev_m = 0.0_f64;
    let mut p01 = p0_in;
    let mut p02 = p0_in;

    for (i, &wv) in w.iter().enumerate() {
        let x = (i as f64 + 0.5) * dx;
        let (rho, u, p) = gas.cons_to_prim([wv[0] / ac[i], wv[1] / ac[i], wv[2] / ac[i]])?;
        let a = gas.speed_of_sound(rho, p);
        let mach = u.abs() / a;
        let temp_k = gas.temperature(rho, p);
        let p0 = gas.stagnation_pressure(p, mach);
        let t0 = gas.stagnation_temp(temp_k, mach);
        if i == 0 {
            m_in_val = ac[i] * rho * u;
            p01 = p0;
        }
        if i + 1 == n_cells {
            m_out_val = ac[i] * rho * u;
            p02 = p0;
        }
        if preset == CompressiblePreset::NozzleShock && i > 0 && x > 1.5 {
            let jump = prev_m - mach;
            if prev_m > 1.0 && jump > max_jump {
                max_jump = jump;
                shock_x_num = Some(x - 0.5 * dx);
            }
        }
        prev_m = mach;
        let ex = exact_at(x);
        nr.push(rho);
        nu.push(u);
        np.push(p);
        nm.push(mach);
        er.push(ex.0);
        eu.push(ex.1);
        ep.push(ex.2);
        em.push(ex.3);
        samples.push(CompressibleSample {
            x,
            area: ac[i],
            rho,
            u,
            p,
            temp_k,
            a,
            mach,
            p0,
            t0,
            exact_rho: ex.0,
            exact_u: ex.1,
            exact_p: ex.2,
            exact_mach: ex.3,
        });
    }

    let m_dot_num = 0.5 * (m_in_val + m_out_val);
    let m_dot_err_rel = (m_dot_num - m_dot_exact).abs() / m_dot_exact.max(1e-30);
    let mass_cons_err = (m_out_val - m_in_val).abs() / m_dot_exact.max(1e-30);
    let e_in = samples[0].t0;
    let e_out = samples[n_cells - 1].t0;
    let energy_cons_err = (e_out - e_in).abs() / t0_in;

    // Suppress unused helper warning if future tests inspect M2 directly.
    let _ = normal_shock_m2(1.5, g);

    Ok(CompressibleResult {
        preset,
        flux,
        recon,
        gamma: g,
        n_cells,
        steps,
        t_end: t_sim,
        converged,
        mass_cons_err,
        mom_cons_err: 0.0,
        energy_cons_err,
        err_rho: compute_err_pair(&nr, &er),
        err_u: compute_err_pair(&nu, &eu),
        err_p: compute_err_pair(&np, &ep),
        err_mach: compute_err_pair(&nm, &em),
        m_dot_num: Some(m_dot_num),
        m_dot_exact: Some(m_dot_exact),
        m_dot_err_rel: Some(m_dot_err_rel),
        shock_x_num,
        shock_x_exact,
        p02_over_p01_num: (preset == CompressiblePreset::NozzleShock)
            .then_some(p02 / p01.max(1e-30)),
        p02_over_p01_exact: p02_exact,
        samples,
    })
}
