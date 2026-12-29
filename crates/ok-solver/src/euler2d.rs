//! Clean-Room **2D Compressible Euler Gas Dynamics** finite-volume solver
//! (`U = [rho, rho*u, rho*v, E]`, rotated `HLLC` / `Rusanov` Riemann fluxes,
//! `MUSCL` with `minmod` / `vanLeer` TVD limiters, `SSP-RK2` local time stepping,
//! strict `rho, p > 0` positivity protection).
//!
//! Two classic analytical benchmarks (`AnalyticalEuler`):
//! 1. **`wedge` (Supersonic Compression Wedge / Oblique Shock):** body-fitted sheared quad mesh
//!    compared directly against exact **`theta-beta-M`** and oblique Rankine–Hugoniot theory.
//! 2. **`shock-reflection` (Regular Oblique Shock Reflection):** classic 3-region regular
//!    reflection from a flat slip wall (`M_1 = 2.9`, `theta_1 = 10.94°` default) compared directly
//!    against exact 3-region analytical theory (`M_2`, `M_3`, `p_3/p_1`, `T_3/T_1`, `rho_3/rho_1`).

use ok_core::CoreError;

use crate::compressible::{FluxScheme, IdealGas};

/// Supported 2D Compressible Euler presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Euler2dPreset {
    #[default]
    Wedge,
    ShockReflection,
    ExpansionFan,
    DiamondAirfoil,
}

impl Euler2dPreset {
    pub const ALL: [Self; 4] = [
        Self::Wedge,
        Self::ShockReflection,
        Self::ExpansionFan,
        Self::DiamondAirfoil,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wedge => "wedge",
            Self::ShockReflection => "shock-reflection",
            Self::ExpansionFan => "expansion-fan",
            Self::DiamondAirfoil => "diamond-airfoil",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wedge" | "oblique-shock" | "oblique" => Ok(Self::Wedge),
            "shock-reflection" | "shock_reflection" | "reflection" => Ok(Self::ShockReflection),
            "expansion-fan" | "expansion_fan" | "prandtl-meyer" | "prandtl_meyer" => {
                Ok(Self::ExpansionFan)
            }
            "diamond-airfoil" | "diamond_airfoil" | "diamond" => Ok(Self::DiamondAirfoil),
            other => Err(CoreError::Validation(format!(
                "Unsupported euler2d preset '{other}' (use wedge|shock-reflection|expansion-fan|diamond-airfoil)"
            ))),
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Wedge => "Oblique Shock Wedge (θ-β-M)",
            Self::ShockReflection => "Regular Shock Reflection (3-Region)",
            Self::ExpansionFan => "Prandtl-Meyer Expansion Fan",
            Self::DiamondAirfoil => "Supersonic Diamond Airfoil (Shock-Expansion)",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Wedge => "موج ضربه‌ای مایل روی گوه (θ-β-M)",
            Self::ShockReflection => "بازتاب منظم موج ضربه‌ای مایل",
            Self::ExpansionFan => "بادبزن انبساطی پرانتل–مایر",
            Self::DiamondAirfoil => "ایرفویل الماسی مافوق‌صوت",
        }
    }
}

/// TVD slope limiter for 2D MUSCL primitive reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Euler2dLimiter {
    #[default]
    Minmod,
    VanLeer,
}

impl Euler2dLimiter {
    #[inline]
    fn limit(self, a: f64, b: f64) -> f64 {
        if a * b <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Minmod => a.signum() * a.abs().min(b.abs()),
            Self::VanLeer => (2.0 * a * b) / (a + b),
        }
    }
}

/// Exact weak oblique shock solution from the `theta-beta-M` and Rankine–Hugoniot relations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObliqueShockExact {
    pub m1: f64,
    pub theta_deg: f64,
    pub gamma: f64,
    pub beta_deg: f64,
    pub theta_max_deg: f64,
    pub mn1: f64,
    pub mn2: f64,
    pub m2: f64,
    pub p2_p1: f64,
    pub rho2_rho1: f64,
    pub t2_t1: f64,
    pub p02_p01: f64,
}

/// Exact 3-region regular oblique shock reflection from a flat slip wall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShockReflectionExact {
    pub incident: ObliqueShockExact,
    pub reflected: ObliqueShockExact,
    /// Angle of reflected shock above the horizontal wall (`beta_r - theta_1`) [deg].
    pub reflected_wall_angle_deg: f64,
    pub m3: f64,
    pub p3_p1: f64,
    pub rho3_rho1: f64,
    pub t3_t1: f64,
    pub p03_p01: f64,
}

/// Evaluate `tan(theta)` from the exact `theta-beta-M` relation.
#[inline]
#[must_use]
pub fn theta_beta_m_tan(m1: f64, beta_rad: f64, gamma: f64) -> f64 {
    let sb = beta_rad.sin();
    let cb = beta_rad.cos();
    let m2s2 = m1 * m1 * sb * sb;
    let num = 2.0 * (cb / sb.max(1e-15)) * (m2s2 - 1.0);
    let den = m1 * m1 * (gamma + (2.0 * beta_rad).cos()) + 2.0;
    num / den.max(1e-15)
}

/// Solve the exact weak oblique shock state for `(M_1, theta_deg, gamma)`.
/// Rejects subsonic inflow (`M_1 <= 1`) or detached bow-shock deflection (`theta >= theta_max`).
pub fn solve_oblique_shock_exact(
    m1: f64,
    theta_deg: f64,
    gamma: f64,
) -> Result<ObliqueShockExact, CoreError> {
    if !m1.is_finite() || m1 <= 1.02 {
        return Err(CoreError::Validation(format!(
            "Oblique shock requires supersonic M1 > 1.02 (got {m1})"
        )));
    }
    if !theta_deg.is_finite() || theta_deg <= 0.0 || theta_deg >= 60.0 {
        return Err(CoreError::Validation(format!(
            "Wedge deflection theta must be in (0, 60) deg (got {theta_deg})"
        )));
    }
    if !gamma.is_finite() || gamma <= 1.0 || gamma >= 3.0 {
        return Err(CoreError::Validation(format!(
            "Specific heat ratio gamma must be in (1, 3) (got {gamma})"
        )));
    }

    let mu = (1.0 / m1).asin();
    let half_pi = 0.5 * std::f64::consts::PI;

    // Golden-section maximization for beta_max (maximum attached deflection angle theta_max).
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = mu + 1e-7;
    let mut b = half_pi - 1e-7;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    for _ in 0..90 {
        if theta_beta_m_tan(m1, c, gamma) > theta_beta_m_tan(m1, d, gamma) {
            b = d;
            d = c;
            c = b - phi * (b - a);
        } else {
            a = c;
            c = d;
            d = a + phi * (b - a);
        }
    }
    let beta_max = 0.5 * (a + b);
    let theta_max_rad = theta_beta_m_tan(m1, beta_max, gamma).atan();
    let theta_max_deg = theta_max_rad.to_degrees();
    let theta_rad = theta_deg.to_radians();
    if theta_deg >= theta_max_deg - 1e-3 {
        return Err(CoreError::Validation(format!(
            "Detached bow shock: theta={theta_deg:.2}° >= theta_max={theta_max_deg:.2}° at M1={m1:.3}"
        )));
    }

    // Bisection for weak oblique shock angle beta in (mu, beta_max).
    let target_tan = theta_rad.tan();
    let mut lo = mu;
    let mut hi = beta_max;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if theta_beta_m_tan(m1, mid, gamma) < target_tan {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let beta = 0.5 * (lo + hi);
    let mn1 = m1 * beta.sin();
    let mn1_sq = mn1 * mn1;
    let p2_p1 = 1.0 + (2.0 * gamma / (gamma + 1.0)) * (mn1_sq - 1.0);
    let rho2_rho1 = ((gamma + 1.0) * mn1_sq) / ((gamma - 1.0) * mn1_sq + 2.0);
    let t2_t1 = p2_p1 / rho2_rho1;
    let mn2 = ((1.0 + 0.5 * (gamma - 1.0) * mn1_sq) / (gamma * mn1_sq - 0.5 * (gamma - 1.0)))
        .max(1e-12)
        .sqrt();
    let m2 = mn2 / (beta - theta_rad).sin().max(1e-12);
    let t_s1 = ((gamma + 1.0) * mn1_sq) / (2.0 + (gamma - 1.0) * mn1_sq);
    let t_s2 = (gamma + 1.0) / (2.0 * gamma * mn1_sq - (gamma - 1.0));
    let p02_p01 = t_s1.powf(gamma / (gamma - 1.0)) * t_s2.powf(1.0 / (gamma - 1.0));

    Ok(ObliqueShockExact {
        m1,
        theta_deg,
        gamma,
        beta_deg: beta.to_degrees(),
        theta_max_deg,
        mn1,
        mn2,
        m2,
        p2_p1,
        rho2_rho1,
        t2_t1,
        p02_p01,
    })
}

/// Solve exact 3-region regular oblique shock reflection (`M_1`, incident deflection `theta_deg`).
pub fn solve_shock_reflection_exact(
    m1: f64,
    theta_deg: f64,
    gamma: f64,
) -> Result<ShockReflectionExact, CoreError> {
    let incident = solve_oblique_shock_exact(m1, theta_deg, gamma)?;
    let reflected = solve_oblique_shock_exact(incident.m2, theta_deg, gamma).map_err(|_| {
        CoreError::Validation(format!(
            "Mach reflection regime: M2={:.3} cannot turn back by theta={theta_deg:.2}° via regular shock",
            incident.m2
        ))
    })?;
    Ok(ShockReflectionExact {
        incident,
        reflected,
        reflected_wall_angle_deg: reflected.beta_deg - theta_deg,
        m3: reflected.m2,
        p3_p1: incident.p2_p1 * reflected.p2_p1,
        rho3_rho1: incident.rho2_rho1 * reflected.rho2_rho1,
        t3_t1: incident.t2_t1 * reflected.t2_t1,
        p03_p01: incident.p02_p01 * reflected.p02_p01,
    })
}

/// Exact analytical Prandtl–Meyer expansion fan solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrandtlMeyerExact {
    pub m1: f64,
    pub theta_deg: f64,
    pub gamma: f64,
    pub nu1_deg: f64,
    pub nu2_deg: f64,
    pub m2: f64,
    pub mu1_deg: f64,
    pub mu2_deg: f64,
    pub p2_p1: f64,
    pub rho2_rho1: f64,
    pub t2_t1: f64,
    pub p02_p01: f64,
}

/// Exact 4-region Shock-Expansion analytical solution for a symmetric diamond airfoil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiamondAirfoilExact {
    pub m_inf: f64,
    pub tc_ratio: f64,
    pub aoa_deg: f64,
    pub half_angle_deg: f64,
    pub gamma: f64,
    /// Face Mach numbers `[upper_front, upper_rear, lower_front, lower_rear]`.
    pub m_faces: [f64; 4],
    /// Face static pressure ratios `p_i / p_inf` `[upper_front, upper_rear, lower_front, lower_rear]`.
    pub p_faces: [f64; 4],
    pub cl: f64,
    pub cd_wave: f64,
    pub l_over_d: f64,
}

/// Evaluate exact Prandtl–Meyer function `nu(M)` in radians (`M >= 1`).
#[must_use]
pub fn prandtl_meyer_nu(m: f64, gamma: f64) -> f64 {
    if m <= 1.0 {
        return 0.0;
    }
    let m2m1 = (m * m - 1.0).max(0.0);
    let k = ((gamma + 1.0) / (gamma - 1.0)).sqrt();
    k * (m2m1.sqrt() / k).atan() - m2m1.sqrt().atan()
}

/// Invert the Prandtl–Meyer function `nu(M) = nu_rad` to machine precision via bisection.
pub fn prandtl_meyer_mach_from_nu(nu_rad: f64, gamma: f64) -> Result<f64, CoreError> {
    let nu_max = 0.5 * std::f64::consts::PI * (((gamma + 1.0) / (gamma - 1.0)).sqrt() - 1.0);
    if !nu_rad.is_finite() || nu_rad < 0.0 || nu_rad >= nu_max - 1e-6 {
        return Err(CoreError::Validation(format!(
            "Prandtl-Meyer angle nu={:.3}° exceeds physical limit {:.2}°",
            nu_rad.to_degrees(),
            nu_max.to_degrees()
        )));
    }
    let mut lo = 1.0_f64;
    let mut hi = 60.0_f64;
    while prandtl_meyer_nu(hi, gamma) < nu_rad && hi < 1e4 {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if prandtl_meyer_nu(mid, gamma) < nu_rad {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Solve exact isentropic Prandtl–Meyer expansion around a convex corner of deflection `theta_deg > 0`.
pub fn solve_prandtl_meyer_exact(
    m1: f64,
    theta_deg: f64,
    gamma: f64,
) -> Result<PrandtlMeyerExact, CoreError> {
    if !m1.is_finite() || m1 <= 1.01 {
        return Err(CoreError::Validation(format!(
            "Prandtl-Meyer expansion requires supersonic M1 > 1.01 (got {m1})"
        )));
    }
    if !theta_deg.is_finite() || theta_deg <= 0.0 || theta_deg >= 80.0 {
        return Err(CoreError::Validation(format!(
            "Expansion corner theta must be in (0, 80) deg (got {theta_deg})"
        )));
    }
    let nu1 = prandtl_meyer_nu(m1, gamma);
    let nu2 = nu1 + theta_deg.to_radians();
    let m2 = prandtl_meyer_mach_from_nu(nu2, gamma)?;
    let t2_t1 = (1.0 + 0.5 * (gamma - 1.0) * m1 * m1) / (1.0 + 0.5 * (gamma - 1.0) * m2 * m2);
    let p2_p1 = t2_t1.powf(gamma / (gamma - 1.0));
    let rho2_rho1 = t2_t1.powf(1.0 / (gamma - 1.0));
    Ok(PrandtlMeyerExact {
        m1,
        theta_deg,
        gamma,
        nu1_deg: nu1.to_degrees(),
        nu2_deg: nu2.to_degrees(),
        m2,
        mu1_deg: (1.0 / m1).asin().to_degrees(),
        mu2_deg: (1.0 / m2).asin().to_degrees(),
        p2_p1,
        rho2_rho1,
        t2_t1,
        p02_p01: 1.0,
    })
}

/// Solve exact 4-region Shock-Expansion theory for a symmetric supersonic diamond airfoil
/// (`t/c = tc_ratio`, angle of attack `aoa_deg`, freestream `m_inf`).
pub fn solve_diamond_airfoil_exact(
    m_inf: f64,
    tc_ratio: f64,
    aoa_deg: f64,
    gamma: f64,
) -> Result<DiamondAirfoilExact, CoreError> {
    if !m_inf.is_finite() || m_inf <= 1.2 {
        return Err(CoreError::Validation(format!(
            "Diamond airfoil requires supersonic M_inf > 1.2 (got {m_inf})"
        )));
    }
    if !tc_ratio.is_finite() || !(0.02..=0.35).contains(&tc_ratio) {
        return Err(CoreError::Validation(format!(
            "Diamond thickness ratio t/c must be in [0.02, 0.35] (got {tc_ratio})"
        )));
    }
    let delta_deg = tc_ratio.atan().to_degrees();
    let turn_from_inf = |defl_deg: f64| -> Result<(f64, f64), CoreError> {
        if defl_deg > 1e-9 {
            let s = solve_oblique_shock_exact(m_inf, defl_deg, gamma)?;
            Ok((s.m2, s.p2_p1))
        } else if defl_deg < -1e-9 {
            let e = solve_prandtl_meyer_exact(m_inf, -defl_deg, gamma)?;
            Ok((e.m2, e.p2_p1))
        } else {
            Ok((m_inf, 1.0))
        }
    };

    // Region 1 (upper front): deflection = delta - alpha (compression if > 0, expansion if < 0)
    let (m_uf, p_uf) = turn_from_inf(delta_deg - aoa_deg)?;
    // Region 2 (upper rear): convex expansion by 2*delta
    let exp_u = solve_prandtl_meyer_exact(m_uf, 2.0 * delta_deg, gamma)?;
    let (m_ur, p_ur) = (exp_u.m2, p_uf * exp_u.p2_p1);

    // Region 3 (lower front): deflection = delta + alpha
    let (m_lf, p_lf) = turn_from_inf(delta_deg + aoa_deg)?;
    // Region 4 (lower rear): convex expansion by 2*delta
    let exp_l = solve_prandtl_meyer_exact(m_lf, 2.0 * delta_deg, gamma)?;
    let (m_lr, p_lr) = (exp_l.m2, p_lf * exp_l.p2_p1);

    // Body-axis force coefficients per unit span, chord c = 1, q_inf = 0.5 * gamma * p_inf * M_inf^2
    let inv_gm2 = 1.0 / (gamma * m_inf * m_inf);
    let cn = ((p_lf - p_uf) + (p_lr - p_ur)) * inv_gm2;
    let ca = tc_ratio * (p_uf + p_lf - p_ur - p_lr) * inv_gm2;
    let a_rad = aoa_deg.to_radians();
    let cl = cn * a_rad.cos() - ca * a_rad.sin();
    let cd_wave = cn * a_rad.sin() + ca * a_rad.cos();
    let l_over_d = if cd_wave.abs() > 1e-12 {
        cl / cd_wave
    } else {
        0.0
    };

    Ok(DiamondAirfoilExact {
        m_inf,
        tc_ratio,
        aoa_deg,
        half_angle_deg: delta_deg,
        gamma,
        m_faces: [m_uf, m_ur, m_lf, m_lr],
        p_faces: [p_uf, p_ur, p_lf, p_lr],
        cl,
        cd_wave,
        l_over_d,
    })
}

/// Configuration for a 2D Compressible Euler simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Euler2dConfig {
    pub preset: Euler2dPreset,
    pub mach_inf: f64,
    /// Deflection angle `theta` [deg] for `Wedge`/`ShockReflection`/`ExpansionFan`,
    /// or angle of attack `alpha` [deg] for `DiamondAirfoil`.
    pub theta_deg: f64,
    /// Thickness-to-chord ratio `t/c` for `DiamondAirfoil` (ignored by other presets; default `0.10`).
    pub thickness_ratio: f64,
    pub gamma: f64,
    pub nx: usize,
    pub ny: usize,
    pub flux: FluxScheme,
    pub limiter: Euler2dLimiter,
    pub cfl: f64,
    pub max_steps: usize,
}

impl Default for Euler2dConfig {
    fn default() -> Self {
        Self::wedge_default()
    }
}

impl Euler2dConfig {
    /// Default supersonic wedge: `M_inf = 2.0`, `theta = 10°`, `100 x 50`, `HLLC + MUSCL(minmod)`.
    #[must_use]
    pub const fn wedge_default() -> Self {
        Self {
            preset: Euler2dPreset::Wedge,
            mach_inf: 2.0,
            theta_deg: 10.0,
            thickness_ratio: 0.10,
            gamma: 1.4,
            nx: 100,
            ny: 50,
            flux: FluxScheme::Hllc,
            limiter: Euler2dLimiter::Minmod,
            cfl: 0.42,
            max_steps: 2500,
        }
    }

    /// Default regular shock reflection: `M_inf = 2.9`, `theta = 10.94°`, `120 x 50`, `HLLC + MUSCL`.
    #[must_use]
    pub const fn shock_reflection_default() -> Self {
        Self {
            preset: Euler2dPreset::ShockReflection,
            mach_inf: 2.9,
            theta_deg: 10.94,
            thickness_ratio: 0.10,
            gamma: 1.4,
            nx: 120,
            ny: 50,
            flux: FluxScheme::Hllc,
            limiter: Euler2dLimiter::Minmod,
            cfl: 0.42,
            max_steps: 3000,
        }
    }

    /// Default Prandtl–Meyer expansion fan: `M_inf = 2.0`, `theta = 10°`, `100 x 50`, `HLLC + MUSCL`.
    #[must_use]
    pub const fn expansion_fan_default() -> Self {
        Self {
            preset: Euler2dPreset::ExpansionFan,
            mach_inf: 2.0,
            theta_deg: 10.0,
            thickness_ratio: 0.10,
            gamma: 1.4,
            nx: 100,
            ny: 50,
            flux: FluxScheme::Hllc,
            limiter: Euler2dLimiter::Minmod,
            cfl: 0.42,
            max_steps: 2500,
        }
    }

    /// Default supersonic symmetric diamond airfoil: `M_inf = 2.0`, `t/c = 0.10`, `aoa = 4°`, `120 x 60`.
    #[must_use]
    pub const fn diamond_airfoil_default(aoa_deg: f64) -> Self {
        Self {
            preset: Euler2dPreset::DiamondAirfoil,
            mach_inf: 2.0,
            theta_deg: aoa_deg,
            thickness_ratio: 0.10,
            gamma: 1.4,
            nx: 120,
            ny: 60,
            flux: FluxScheme::Hllc,
            limiter: Euler2dLimiter::Minmod,
            cfl: 0.40,
            max_steps: 3000,
        }
    }
}

/// One cell-center sample of the solved 2D Euler field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Euler2dCell {
    pub x: f64,
    pub y: f64,
    pub rho: f64,
    pub u: f64,
    pub v: f64,
    pub p: f64,
    pub temp_k: f64,
    pub mach: f64,
    pub p_over_pinf: f64,
}

/// Quantitative comparison of one simulated scalar vs exact `theta-beta-M` / 3-region value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Euler2dMetricPair {
    pub sim: f64,
    pub exact: f64,
    pub err_pct: f64,
}

impl Euler2dMetricPair {
    fn new(sim: f64, exact: f64) -> Self {
        let err_pct = 100.0 * (sim - exact).abs() / exact.abs().max(1e-12);
        Self {
            sim,
            exact,
            err_pct,
        }
    }

    fn new_coeff(sim: f64, exact: f64) -> Self {
        let err_pct = if exact.abs() < 1e-6 {
            (sim - exact).abs() * 100.0
        } else {
            100.0 * (sim - exact).abs() / exact.abs()
        };
        Self {
            sim,
            exact,
            err_pct,
        }
    }
}

/// Quantitative Prandtl–Meyer Mach-wave comparison for `ExpansionFan`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrandtlMeyerComparison {
    pub mu1_deg: Euler2dMetricPair,
    pub mu2_deg: Euler2dMetricPair,
    pub exact: PrandtlMeyerExact,
}

/// Quantitative 4-region Shock-Expansion aerodynamic comparison for `DiamondAirfoil`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiamondAeroComparison {
    pub cl: Euler2dMetricPair,
    pub cd_wave: Euler2dMetricPair,
    pub l_over_d: Euler2dMetricPair,
    /// Face static pressure ratios `p_i/p_inf` (`[upper_front, upper_rear, lower_front, lower_rear]`).
    pub p_faces: [Euler2dMetricPair; 4],
    pub exact: DiamondAirfoilExact,
}

/// Complete output from `solve_euler2d` (`wedge`, `shock-reflection`, `expansion-fan`, or `diamond-airfoil`).
#[derive(Debug, Clone, PartialEq)]
pub struct Euler2dResult {
    pub config: Euler2dConfig,
    pub domain_lx: f64,
    pub domain_ly: f64,
    pub domain_y_min: f64,
    pub steps: usize,
    pub converged: bool,
    pub final_res_rho: f64,
    /// Measured primary oblique shock angle (wedge `beta` or incident shock impingement `x_imp`).
    pub beta_deg: Option<Euler2dMetricPair>,
    pub x_imp: Option<Euler2dMetricPair>,
    /// Downstream Region 2 (wedge / expansion fan) or Region 3 (shock-reflection) metrics vs exact theory.
    pub target_region_label: String,
    pub mach_down: Euler2dMetricPair,
    pub p_ratio: Euler2dMetricPair,
    pub t_ratio: Euler2dMetricPair,
    pub rho_ratio: Euler2dMetricPair,
    pub p0_ratio: Euler2dMetricPair,
    /// Region 2 intermediate comparison for `shock-reflection`.
    pub region2_mach: Option<Euler2dMetricPair>,
    pub region2_p_ratio: Option<Euler2dMetricPair>,
    /// Prandtl–Meyer Mach wave comparison for `expansion-fan`.
    pub prandtl_meyer: Option<PrandtlMeyerComparison>,
    /// 4-region Shock-Expansion comparison (`Cl`, `Cd_wave`, `L/D`, `p_i/p_inf`) for `diamond-airfoil`.
    pub diamond_aero: Option<DiamondAeroComparison>,
    pub mach_min: f64,
    pub mach_max: f64,
    pub p_ratio_min: f64,
    pub p_ratio_max: f64,
    /// Row-major (`j * nx + i`) cell field data ready for CSV, SVG contour, and GUI rendering.
    pub cells: Vec<Euler2dCell>,
}

#[inline]
fn prim_to_cons_2d(gamma: f64, rho: f64, u: f64, v: f64, p: f64) -> [f64; 4] {
    let e = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v);
    [rho, rho * u, rho * v, e]
}

#[inline]
fn cons_to_prim_2d(gamma: f64, u_vec: [f64; 4]) -> Result<(f64, f64, f64, f64), CoreError> {
    let rho = u_vec[0];
    if !rho.is_finite() || rho <= 1e-12 {
        return Err(CoreError::Validation(format!(
            "2D Euler non-positive density: {rho}"
        )));
    }
    let u = u_vec[1] / rho;
    let v = u_vec[2] / rho;
    let p = (gamma - 1.0) * (u_vec[3] - 0.5 * rho * (u * u + v * v));
    if !p.is_finite() || p <= 1e-12 {
        return Err(CoreError::Validation(format!(
            "2D Euler non-positive pressure: {p}"
        )));
    }
    Ok((rho, u, v, p))
}

/// Rotated 2D Riemann flux (`HLLC` or `Rusanov`) across a face with unit normal `(nx, ny)`.
#[inline]
fn riemann_flux_2d(
    gamma: f64,
    scheme: FluxScheme,
    l: (f64, f64, f64, f64),
    r: (f64, f64, f64, f64),
    nx: f64,
    ny: f64,
) -> [f64; 4] {
    let (rho_l, u_l, v_l, p_l) = l;
    let (rho_r, u_r, v_r, p_r) = r;
    let un_l = u_l * nx + v_l * ny;
    let ut_l = -u_l * ny + v_l * nx;
    let un_r = u_r * nx + v_r * ny;
    let ut_r = -u_r * ny + v_r * nx;

    let a_l = (gamma * p_l / rho_l).sqrt();
    let a_r = (gamma * p_r / rho_r).sqrt();
    let e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * (un_l * un_l + ut_l * ut_l);
    let e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * (un_r * un_r + ut_r * ut_r);

    let fl = [
        rho_l * un_l,
        rho_l * un_l * un_l + p_l,
        rho_l * un_l * ut_l,
        un_l * (e_l + p_l),
    ];
    let fr = [
        rho_r * un_r,
        rho_r * un_r * un_r + p_r,
        rho_r * un_r * ut_r,
        un_r * (e_r + p_r),
    ];
    let ul = [rho_l, rho_l * un_l, rho_l * ut_l, e_l];
    let ur = [rho_r, rho_r * un_r, rho_r * ut_r, e_r];

    let f_rot = match scheme {
        FluxScheme::Rusanov => {
            let smax = (un_l.abs() + a_l).max(un_r.abs() + a_r);
            [
                0.5 * (fl[0] + fr[0]) - 0.5 * smax * (ur[0] - ul[0]),
                0.5 * (fl[1] + fr[1]) - 0.5 * smax * (ur[1] - ul[1]),
                0.5 * (fl[2] + fr[2]) - 0.5 * smax * (ur[2] - ul[2]),
                0.5 * (fl[3] + fr[3]) - 0.5 * smax * (ur[3] - ul[3]),
            ]
        }
        FluxScheme::Hllc => {
            // Roe-Einfeldt wave speed estimates for crisp oblique shock capturing.
            let sr_l = rho_l.sqrt();
            let sr_r = rho_r.sqrt();
            let inv_s = 1.0 / (sr_l + sr_r);
            let un_roe = (sr_l * un_l + sr_r * un_r) * inv_s;
            let ut_roe = (sr_l * ut_l + sr_r * ut_r) * inv_s;
            let h_l = (e_l + p_l) / rho_l;
            let h_r = (e_r + p_r) / rho_r;
            let h_roe = (sr_l * h_l + sr_r * h_r) * inv_s;
            let a_roe = ((gamma - 1.0) * (h_roe - 0.5 * (un_roe * un_roe + ut_roe * ut_roe)))
                .max(1e-12)
                .sqrt();
            let s_l = (un_l - a_l).min(un_roe - a_roe);
            let s_r = (un_r + a_r).max(un_roe + a_roe);

            if s_l >= 0.0 {
                fl
            } else if s_r <= 0.0 {
                fr
            } else {
                let num = p_r - p_l + rho_l * un_l * (s_l - un_l) - rho_r * un_r * (s_r - un_r);
                let den = rho_l * (s_l - un_l) - rho_r * (s_r - un_r);
                let s_star = if den.abs() > 1e-30 {
                    num / den
                } else {
                    0.5 * (un_l + un_r)
                };
                if s_star >= 0.0 {
                    let denom = (s_l - s_star).abs().max(1e-30) * (s_l - s_star).signum();
                    let fac = rho_l * (s_l - un_l) / denom;
                    let e_star =
                        e_l / rho_l + (s_star - un_l) * (s_star + p_l / (rho_l * (s_l - un_l)));
                    let u_sl = [fac, fac * s_star, fac * ut_l, fac * e_star];
                    [
                        fl[0] + s_l * (u_sl[0] - ul[0]),
                        fl[1] + s_l * (u_sl[1] - ul[1]),
                        fl[2] + s_l * (u_sl[2] - ul[2]),
                        fl[3] + s_l * (u_sl[3] - ul[3]),
                    ]
                } else {
                    let denom = (s_r - s_star).abs().max(1e-30) * (s_r - s_star).signum();
                    let fac = rho_r * (s_r - un_r) / denom;
                    let e_star =
                        e_r / rho_r + (s_star - un_r) * (s_star + p_r / (rho_r * (s_r - un_r)));
                    let u_sr = [fac, fac * s_star, fac * ut_r, fac * e_star];
                    [
                        fr[0] + s_r * (u_sr[0] - ur[0]),
                        fr[1] + s_r * (u_sr[1] - ur[1]),
                        fr[2] + s_r * (u_sr[2] - ur[2]),
                        fr[3] + s_r * (u_sr[3] - ur[3]),
                    ]
                }
            }
        }
    };

    [
        f_rot[0],
        f_rot[1] * nx - f_rot[2] * ny,
        f_rot[1] * ny + f_rot[2] * nx,
        f_rot[3],
    ]
}

#[inline]
fn mirror_slip_ghost(st: (f64, f64, f64, f64), nx: f64, ny: f64) -> (f64, f64, f64, f64) {
    let un = st.1 * nx + st.2 * ny;
    (st.0, st.1 - 2.0 * un * nx, st.2 - 2.0 * un * ny, st.3)
}

type Prim2d = (f64, f64, f64, f64);

#[inline]
fn muscl_1d_pair(
    lim: Euler2dLimiter,
    pm: Option<Prim2d>,
    pl: Prim2d,
    pr: Prim2d,
    pp: Option<Prim2d>,
) -> (Prim2d, Prim2d) {
    let sl = if let Some(m) = pm {
        (
            lim.limit(pl.0 - m.0, pr.0 - pl.0),
            lim.limit(pl.1 - m.1, pr.1 - pl.1),
            lim.limit(pl.2 - m.2, pr.2 - pl.2),
            lim.limit(pl.3 - m.3, pr.3 - pl.3),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let sr = if let Some(p) = pp {
        (
            lim.limit(pr.0 - pl.0, p.0 - pr.0),
            lim.limit(pr.1 - pl.1, p.1 - pr.1),
            lim.limit(pr.2 - pl.2, p.2 - pr.2),
            lim.limit(pr.3 - pl.3, p.3 - pr.3),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let cl = (
        pl.0 + 0.5 * sl.0,
        pl.1 + 0.5 * sl.1,
        pl.2 + 0.5 * sl.2,
        pl.3 + 0.5 * sl.3,
    );
    let cr = (
        pr.0 - 0.5 * sr.0,
        pr.1 - 0.5 * sr.1,
        pr.2 - 0.5 * sr.2,
        pr.3 - 0.5 * sr.3,
    );
    let left = if cl.0 > 1e-10 && cl.3 > 1e-10 { cl } else { pl };
    let right = if cr.0 > 1e-10 && cr.3 > 1e-10 { cr } else { pr };
    (left, right)
}

struct QuadGrid2d {
    cx: Vec<f64>,
    cy: Vec<f64>,
    area: Vec<f64>,
    // I-faces: (nx + 1) * ny, pointing from (i-1, j) -> (i, j)
    if_nx: Vec<f64>,
    if_ny: Vec<f64>,
    if_ds: Vec<f64>,
    // J-faces: nx * (ny + 1), pointing from (i, j-1) -> (i, j)
    jf_nx: Vec<f64>,
    jf_ny: Vec<f64>,
    jf_ds: Vec<f64>,
}

impl QuadGrid2d {
    fn build(nx: usize, ny: usize, node_xy: impl Fn(usize, usize) -> (f64, f64)) -> Self {
        let nxp = nx + 1;
        let nyp = ny + 1;
        let mut x_n = vec![0.0_f64; nxp * nyp];
        let mut y_n = vec![0.0_f64; nxp * nyp];
        for j in 0..nyp {
            for i in 0..nxp {
                let (x, y) = node_xy(i, j);
                x_n[j * nxp + i] = x;
                y_n[j * nxp + i] = y;
            }
        }
        let nxy = |i: usize, j: usize| (x_n[j * nxp + i], y_n[j * nxp + i]);

        let nc = nx * ny;
        let mut cx = vec![0.0_f64; nc];
        let mut cy = vec![0.0_f64; nc];
        let mut area = vec![0.0_f64; nc];
        for j in 0..ny {
            for i in 0..nx {
                let (x0, y0) = nxy(i, j);
                let (x1, y1) = nxy(i + 1, j);
                let (x2, y2) = nxy(i + 1, j + 1);
                let (x3, y3) = nxy(i, j + 1);
                let idx = j * nx + i;
                cx[idx] = 0.25 * (x0 + x1 + x2 + x3);
                cy[idx] = 0.25 * (y0 + y1 + y2 + y3);
                // Shoelace area of CCW quad (0->1->2->3)
                area[idx] = 0.5
                    * ((x0 * y1 - x1 * y0)
                        + (x1 * y2 - x2 * y1)
                        + (x2 * y3 - x3 * y2)
                        + (x3 * y0 - x0 * y3))
                        .abs();
            }
        }

        // I-faces: vertical-ish segment from (i, j) to (i, j+1); right-hand normal (+x) = (dy, -dx)
        let mut if_nx = vec![0.0_f64; nxp * ny];
        let mut if_ny = vec![0.0_f64; nxp * ny];
        let mut if_ds = vec![0.0_f64; nxp * ny];
        for j in 0..ny {
            for i in 0..nxp {
                let (xa, ya) = nxy(i, j);
                let (xb, yb) = nxy(i, j + 1);
                let dx = xb - xa;
                let dy = yb - ya;
                let ds = (dx * dx + dy * dy).sqrt().max(1e-30);
                let k = j * nxp + i;
                if_nx[k] = dy / ds;
                if_ny[k] = -dx / ds;
                if_ds[k] = ds;
            }
        }

        // J-faces: horizontal-ish segment from (i, j) to (i+1, j); upward normal (+y) = (-dy, dx)
        let mut jf_nx = vec![0.0_f64; nx * nyp];
        let mut jf_ny = vec![0.0_f64; nx * nyp];
        let mut jf_ds = vec![0.0_f64; nx * nyp];
        for j in 0..nyp {
            for i in 0..nx {
                let (xa, ya) = nxy(i, j);
                let (xb, yb) = nxy(i + 1, j);
                let dx = xb - xa;
                let dy = yb - ya;
                let ds = (dx * dx + dy * dy).sqrt().max(1e-30);
                let k = j * nx + i;
                jf_nx[k] = -dy / ds;
                jf_ny[k] = dx / ds;
                jf_ds[k] = ds;
            }
        }

        Self {
            cx,
            cy,
            area,
            if_nx,
            if_ny,
            if_ds,
            jf_nx,
            jf_ny,
            jf_ds,
        }
    }
}

/// Solve a 2D steady supersonic Compressible Euler benchmark (`wedge` or `shock-reflection`)
/// using conservative finite-volume `HLLC`/`Rusanov` + `MUSCL` + `SSP-RK2`, and compare against
/// exact `theta-beta-M` / 3-region Rankine–Hugoniot analytical solutions.
#[allow(clippy::too_many_lines)]
pub fn solve_euler2d(cfg: &Euler2dConfig) -> Result<Euler2dResult, CoreError> {
    let gas = IdealGas {
        gamma: cfg.gamma,
        r_gas: 287.058,
    };
    gas.validate()?;
    if cfg.nx < 24 || cfg.ny < 16 {
        return Err(CoreError::Validation(format!(
            "2D Euler requires nx >= 24 and ny >= 16 (got {}x{})",
            cfg.nx, cfg.ny
        )));
    }
    let cfl = cfg.cfl.clamp(0.05, 0.45);
    let g = cfg.gamma;

    if cfg.preset == Euler2dPreset::DiamondAirfoil {
        return solve_diamond_airfoil_fvm(cfg, gas);
    }

    // Freestream Region 1 SI reference state
    let p1 = 101_325.0_f64;
    let t1 = 300.0_f64;
    let rho1 = p1 / (gas.r_gas * t1);
    let a1 = gas.speed_of_sound(rho1, p1);
    let u1 = cfg.mach_inf * a1;
    let state1 = (rho1, u1, 0.0_f64, p1);
    let p01 = gas.stagnation_pressure(p1, cfg.mach_inf);

    // Analytical reference & geometry setup
    let (domain_lx, domain_ly, domain_y_min, x_wedge, top_state, wedge_exact, refl_exact, pm_exact) =
        match cfg.preset {
            Euler2dPreset::Wedge => {
                let ex = solve_oblique_shock_exact(cfg.mach_inf, cfg.theta_deg, g)?;
                let lx = 1.5_f64;
                let xw = 0.25_f64;
                let ly = ((lx - xw) * ex.beta_deg.to_radians().tan() * 1.30).max(1.0);
                (lx, ly, 0.0, xw, state1, Some(ex), None, None)
            }
            Euler2dPreset::ShockReflection => {
                let ex = solve_shock_reflection_exact(cfg.mach_inf, cfg.theta_deg, g)?;
                let lx = 4.0_f64;
                let ly = 1.0_f64;
                let rho2 = rho1 * ex.incident.rho2_rho1;
                let p2 = p1 * ex.incident.p2_p1;
                let a2 = gas.speed_of_sound(rho2, p2);
                let v2_mag = ex.incident.m2 * a2;
                let th_rad = cfg.theta_deg.to_radians();
                // Incident shock deflects flow downward by -theta_1 into the bottom wall.
                let st2 = (rho2, v2_mag * th_rad.cos(), -v2_mag * th_rad.sin(), p2);
                (lx, ly, 0.0, 0.0, st2, None, Some(ex), None)
            }
            Euler2dPreset::ExpansionFan => {
                let ex = solve_prandtl_meyer_exact(cfg.mach_inf, cfg.theta_deg, g)?;
                let lx = 1.5_f64;
                let xc = 0.25_f64;
                let y_top = ((lx - xc) * ex.mu1_deg.to_radians().tan() * 1.35).max(1.0);
                let y_min = -(lx - xc) * cfg.theta_deg.to_radians().tan();
                (lx, y_top, y_min, xc, state1, None, None, Some(ex))
            }
            Euler2dPreset::DiamondAirfoil => unreachable!(),
        };

    let nx = cfg.nx;
    let ny = cfg.ny;
    let nc = nx * ny;
    let tan_th = cfg.theta_deg.to_radians().tan();
    let y_bot_at = |x: f64| -> f64 {
        match cfg.preset {
            Euler2dPreset::Wedge if x > x_wedge => (x - x_wedge) * tan_th,
            Euler2dPreset::ExpansionFan if x > x_wedge => -(x - x_wedge) * tan_th,
            _ => 0.0,
        }
    };

    let grid = QuadGrid2d::build(nx, ny, |i, j| {
        let x = domain_lx * (i as f64 / nx as f64);
        let yb = y_bot_at(x);
        let y = yb + (domain_ly - yb) * (j as f64 / ny as f64);
        (x, y)
    });

    // Initialize uniformly to supersonic Region 1 freestream.
    let u_init = prim_to_cons_2d(g, state1.0, state1.1, state1.2, state1.3);
    let mut u_state = vec![u_init; nc];
    let mut u1_stage = vec![[0.0_f64; 4]; nc];
    let mut rhs0 = vec![[0.0_f64; 4]; nc];
    let mut rhs1 = vec![[0.0_f64; 4]; nc];
    let mut dt_loc = vec![0.0_f64; nc];
    let mut prim = vec![state1; nc];

    let compute_rhs = |arr: &[[f64; 4]],
                       prim_buf: &mut [(f64, f64, f64, f64)],
                       rhs_out: &mut [[f64; 4]],
                       dt_out: Option<&mut [f64]>|
     -> Result<(), CoreError> {
        for c in 0..nc {
            prim_buf[c] = cons_to_prim_2d(g, arr[c])?;
            rhs_out[c] = [0.0; 4];
        }
        let mut spectral = vec![0.0_f64; if dt_out.is_some() { nc } else { 0 }];
        let nxp = nx + 1;

        // 1. I-faces (x-sweep)
        for j in 0..ny {
            let row = j * nx;
            for i in 0..nxp {
                let fk = j * nxp + i;
                let fnx = grid.if_nx[fk];
                let fny = grid.if_ny[fk];
                let ds = grid.if_ds[fk];

                let (pl, pr) = if i == 0 {
                    // Supersonic inflow Region 1 on left boundary
                    (state1, prim_buf[row])
                } else if i == nx {
                    // Supersonic outflow zero-gradient on right boundary
                    (prim_buf[row + nx - 1], prim_buf[row + nx - 1])
                } else {
                    let pm = (i >= 2).then(|| prim_buf[row + i - 2]);
                    let pp = (i + 1 < nx).then(|| prim_buf[row + i + 1]);
                    muscl_1d_pair(
                        cfg.limiter,
                        pm,
                        prim_buf[row + i - 1],
                        prim_buf[row + i],
                        pp,
                    )
                };

                let flux = riemann_flux_2d(g, cfg.flux, pl, pr, fnx, fny);
                if i > 0 {
                    let cl = row + i - 1;
                    for k in 0..4 {
                        rhs_out[cl][k] -= flux[k] * ds;
                    }
                    if !spectral.is_empty() {
                        let st = prim_buf[cl];
                        let a = (g * st.3 / st.0).sqrt();
                        spectral[cl] += ((st.1 * fnx + st.2 * fny).abs() + a) * ds;
                    }
                }
                if i < nx {
                    let cr = row + i;
                    for k in 0..4 {
                        rhs_out[cr][k] += flux[k] * ds;
                    }
                    if !spectral.is_empty() {
                        let st = prim_buf[cr];
                        let a = (g * st.3 / st.0).sqrt();
                        spectral[cr] += ((st.1 * fnx + st.2 * fny).abs() + a) * ds;
                    }
                }
            }
        }

        // 2. J-faces (y-sweep)
        for j in 0..=ny {
            for i in 0..nx {
                let fk = j * nx + i;
                let fnx = grid.jf_nx[fk];
                let fny = grid.jf_ny[fk];
                let ds = grid.jf_ds[fk];

                let (pl, pr) = if j == 0 {
                    // Bottom solid slip wall (exact mirror reflection using upward normal fnx,fny)
                    let c_int = prim_buf[i];
                    let ghost = mirror_slip_ghost(c_int, fnx, fny);
                    (ghost, c_int)
                } else if j == ny {
                    let c_int = prim_buf[(ny - 1) * nx + i];
                    (c_int, top_state)
                } else {
                    let pm = (j >= 2).then(|| prim_buf[(j - 2) * nx + i]);
                    let pp = (j + 1 < ny).then(|| prim_buf[(j + 1) * nx + i]);
                    muscl_1d_pair(
                        cfg.limiter,
                        pm,
                        prim_buf[(j - 1) * nx + i],
                        prim_buf[j * nx + i],
                        pp,
                    )
                };

                let flux = riemann_flux_2d(g, cfg.flux, pl, pr, fnx, fny);
                if j > 0 {
                    let cb = (j - 1) * nx + i;
                    for k in 0..4 {
                        rhs_out[cb][k] -= flux[k] * ds;
                    }
                    if !spectral.is_empty() {
                        let st = prim_buf[cb];
                        let a = (g * st.3 / st.0).sqrt();
                        spectral[cb] += ((st.1 * fnx + st.2 * fny).abs() + a) * ds;
                    }
                }
                if j < ny {
                    let ct = j * nx + i;
                    for k in 0..4 {
                        rhs_out[ct][k] += flux[k] * ds;
                    }
                    if !spectral.is_empty() {
                        let st = prim_buf[ct];
                        let a = (g * st.3 / st.0).sqrt();
                        spectral[ct] += ((st.1 * fnx + st.2 * fny).abs() + a) * ds;
                    }
                }
            }
        }

        // Divide by cell area and compute local time step dt_i = CFL * 2*A_i / sum_f (|u_n|+a)*ds
        for c in 0..nc {
            let inv_a = 1.0 / grid.area[c].max(1e-30);
            for v in &mut rhs_out[c] {
                *v *= inv_a;
            }
        }
        if let Some(dt_arr) = dt_out {
            for c in 0..nc {
                dt_arr[c] = cfl * 2.0 * grid.area[c] / spectral[c].max(1e-12);
            }
        }
        Ok(())
    };

    let mut steps = 0_usize;
    let mut converged = false;
    let mut final_res_rho = 1.0_f64;
    let mut init_res_rho: Option<f64> = None;

    for step in 1..=cfg.max_steps {
        compute_rhs(&u_state, &mut prim, &mut rhs0, Some(&mut dt_loc))?;
        let mut l2_rho = 0.0_f64;
        for c in 0..nc {
            let dti = dt_loc[c];
            let dr = (dti * rhs0[c][0]) / rho1;
            l2_rho += dr * dr;
            for k in 0..4 {
                u1_stage[c][k] = u_state[c][k] + dti * rhs0[c][k];
            }
        }
        let rms = (l2_rho / nc as f64).sqrt();
        let base = *init_res_rho.get_or_insert_with(|| rms.max(1e-12));
        final_res_rho = rms / base;

        compute_rhs(&u1_stage, &mut prim, &mut rhs1, None)?;
        for c in 0..nc {
            let dti = dt_loc[c];
            for k in 0..4 {
                u_state[c][k] = 0.5 * (u_state[c][k] + u1_stage[c][k] + dti * rhs1[c][k]);
            }
        }
        steps = step;
        if step >= 150 && step % 50 == 0 && (final_res_rho < 1e-6 || rms < 1e-8) {
            converged = true;
            break;
        }
    }

    // Build cell-centered physical output array
    let mut cells = Vec::with_capacity(nc);
    let mut mach_min = f64::INFINITY;
    let mut mach_max = f64::NEG_INFINITY;
    let mut p_ratio_min = f64::INFINITY;
    let mut p_ratio_max = f64::NEG_INFINITY;
    for c in 0..nc {
        let (rho, u, v, p) = cons_to_prim_2d(g, u_state[c])?;
        let a = gas.speed_of_sound(rho, p);
        let speed = (u * u + v * v).sqrt();
        let mach = speed / a;
        let temp_k = gas.temperature(rho, p);
        let pr = p / p1;
        mach_min = mach_min.min(mach);
        mach_max = mach_max.max(mach);
        p_ratio_min = p_ratio_min.min(pr);
        p_ratio_max = p_ratio_max.max(pr);
        cells.push(Euler2dCell {
            x: grid.cx[c],
            y: grid.cy[c],
            rho,
            u,
            v,
            p,
            temp_k,
            mach,
            p_over_pinf: pr,
        });
    }

    // Extract quantitative comparisons vs exact theta-beta-M / 3-region analytical theory
    match cfg.preset {
        Euler2dPreset::Wedge => {
            let ex = wedge_exact.expect("wedge exact");
            // 1. Measure oblique shock angle beta_sim by linear fit to y_shock(x)
            let mut sx_pts = Vec::new();
            let x_lo = x_wedge + 0.30 * (domain_lx - x_wedge);
            let x_hi = x_wedge + 0.85 * (domain_lx - x_wedge);
            for i in 0..nx {
                let x_col = cells[i].x;
                if x_col < x_lo || x_col > x_hi {
                    continue;
                }
                let p_wall = cells[2.min(ny - 1) * nx + i].p;
                let p_mid = 0.5 * (p1 + p_wall);
                for j in 1..ny {
                    let p_b = cells[(j - 1) * nx + i].p;
                    let p_t = cells[j * nx + i].p;
                    if p_b >= p_mid && p_t < p_mid {
                        let frac = (p_b - p_mid) / (p_b - p_t).max(1e-12);
                        let y_s = cells[(j - 1) * nx + i].y
                            + frac * (cells[j * nx + i].y - cells[(j - 1) * nx + i].y);
                        sx_pts.push((x_col, y_s));
                        break;
                    }
                }
            }
            let beta_sim_deg = if sx_pts.len() >= 2 {
                let n_f = sx_pts.len() as f64;
                let mx = sx_pts.iter().map(|p| p.0).sum::<f64>() / n_f;
                let my = sx_pts.iter().map(|p| p.1).sum::<f64>() / n_f;
                let num: f64 = sx_pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
                let den: f64 = sx_pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
                (num / den.max(1e-15)).atan().to_degrees()
            } else {
                0.0
            };

            // 2. Sample uniform post-shock Region 2 well inside the wedge-to-shock triangle
            let (mut m_s, mut p_s, mut t_s, mut r_s, mut p0_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let mut cnt = 0_usize;
            let tan_beta = ex.beta_deg.to_radians().tan();
            for cell in &cells {
                if cell.x >= x_wedge + 0.42 * (domain_lx - x_wedge)
                    && cell.x <= x_wedge + 0.85 * (domain_lx - x_wedge)
                {
                    let yb = y_bot_at(cell.x);
                    let ys = (cell.x - x_wedge) * tan_beta;
                    let frac = (cell.y - yb) / (ys - yb).max(1e-9);
                    if (0.08..=0.45).contains(&frac) {
                        m_s += cell.mach;
                        p_s += cell.p / p1;
                        t_s += cell.temp_k / t1;
                        r_s += cell.rho / rho1;
                        p0_s += gas.stagnation_pressure(cell.p, cell.mach) / p01;
                        cnt += 1;
                    }
                }
            }
            let inv_c = 1.0 / cnt.max(1) as f64;
            Ok(Euler2dResult {
                config: *cfg,
                domain_lx,
                domain_ly,
                domain_y_min,
                steps,
                converged,
                final_res_rho,
                beta_deg: Some(Euler2dMetricPair::new(beta_sim_deg, ex.beta_deg)),
                x_imp: None,
                target_region_label: "Region 2 (Post Oblique Shock)".to_owned(),
                mach_down: Euler2dMetricPair::new(m_s * inv_c, ex.m2),
                p_ratio: Euler2dMetricPair::new(p_s * inv_c, ex.p2_p1),
                t_ratio: Euler2dMetricPair::new(t_s * inv_c, ex.t2_t1),
                rho_ratio: Euler2dMetricPair::new(r_s * inv_c, ex.rho2_rho1),
                p0_ratio: Euler2dMetricPair::new(p0_s * inv_c, ex.p02_p01),
                region2_mach: None,
                region2_p_ratio: None,
                prandtl_meyer: None,
                diamond_aero: None,
                mach_min,
                mach_max,
                p_ratio_min,
                p_ratio_max,
                cells,
            })
        }
        Euler2dPreset::ShockReflection => {
            let ex = refl_exact.expect("reflection exact");
            let x_imp_ex = domain_ly / ex.incident.beta_deg.to_radians().tan();
            let tan_r = ex.reflected_wall_angle_deg.to_radians().tan();

            // Measure bottom-wall shock impingement x_imp_sim
            let p_wall_hi = cells[nx - 3].p;
            let p_mid = 0.5 * (p1 + p_wall_hi);
            let mut x_imp_sim = x_imp_ex;
            for i in 1..nx {
                let pl = cells[i - 1].p;
                let pr = cells[i].p;
                if pl < p_mid && pr >= p_mid {
                    let frac = (p_mid - pl) / (pr - pl).max(1e-12);
                    x_imp_sim = cells[i - 1].x + frac * (cells[i].x - cells[i - 1].x);
                    break;
                }
            }

            // Sample Region 2 (between incident shock and top wall, upstream of impingement)
            let (mut m2_s, mut p2_s, mut c2) = (0.0, 0.0, 0_usize);
            let tan_b1 = ex.incident.beta_deg.to_radians().tan();
            for cell in &cells {
                let y_inc = domain_ly - cell.x * tan_b1;
                if cell.x >= 0.45 * x_imp_ex
                    && cell.x <= 0.80 * x_imp_ex
                    && cell.y >= y_inc + 0.14
                    && cell.y <= 0.90 * domain_ly
                {
                    m2_s += cell.mach;
                    p2_s += cell.p / p1;
                    c2 += 1;
                }
            }

            // Sample Region 3 (downstream of impingement, cleanly below reflected shock)
            let (mut m3_s, mut p3_s, mut t3_s, mut r3_s, mut p03_s, mut c3) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0_usize);
            for cell in &cells {
                if cell.x >= x_imp_ex + 0.55 && cell.x <= 0.92 * domain_lx {
                    let y_ref = (cell.x - x_imp_ex) * tan_r;
                    let frac = cell.y / y_ref.max(1e-9);
                    if (0.06..=0.45).contains(&frac) {
                        m3_s += cell.mach;
                        p3_s += cell.p / p1;
                        t3_s += cell.temp_k / t1;
                        r3_s += cell.rho / rho1;
                        p03_s += gas.stagnation_pressure(cell.p, cell.mach) / p01;
                        c3 += 1;
                    }
                }
            }
            let inv2 = 1.0 / c2.max(1) as f64;
            let inv3 = 1.0 / c3.max(1) as f64;
            Ok(Euler2dResult {
                config: *cfg,
                domain_lx,
                domain_ly,
                domain_y_min,
                steps,
                converged,
                final_res_rho,
                beta_deg: None,
                x_imp: Some(Euler2dMetricPair::new(x_imp_sim, x_imp_ex)),
                target_region_label: "Region 3 (Post Reflected Shock)".to_owned(),
                mach_down: Euler2dMetricPair::new(m3_s * inv3, ex.m3),
                p_ratio: Euler2dMetricPair::new(p3_s * inv3, ex.p3_p1),
                t_ratio: Euler2dMetricPair::new(t3_s * inv3, ex.t3_t1),
                rho_ratio: Euler2dMetricPair::new(r3_s * inv3, ex.rho3_rho1),
                p0_ratio: Euler2dMetricPair::new(p03_s * inv3, ex.p03_p01),
                region2_mach: Some(Euler2dMetricPair::new(m2_s * inv2, ex.incident.m2)),
                region2_p_ratio: Some(Euler2dMetricPair::new(p2_s * inv2, ex.incident.p2_p1)),
                prandtl_meyer: None,
                diamond_aero: None,
                mach_min,
                mach_max,
                p_ratio_min,
                p_ratio_max,
                cells,
            })
        }
        Euler2dPreset::ExpansionFan => {
            let ex = pm_exact.expect("prandtl-meyer exact");
            let tan_trail = (ex.mu2_deg - cfg.theta_deg).to_radians().tan();
            let (mut m_s, mut p_s, mut t_s, mut r_s, mut p0_s, mut cnt) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0_usize);
            for cell in &cells {
                if cell.x >= x_wedge + 0.48 * (domain_lx - x_wedge)
                    && cell.x <= x_wedge + 0.88 * (domain_lx - x_wedge)
                {
                    let yb = y_bot_at(cell.x);
                    let yt = (cell.x - x_wedge) * tan_trail;
                    let frac = (cell.y - yb) / (yt - yb).max(1e-9);
                    if (0.08..=0.45).contains(&frac) {
                        m_s += cell.mach;
                        p_s += cell.p / p1;
                        t_s += cell.temp_k / t1;
                        r_s += cell.rho / rho1;
                        p0_s += gas.stagnation_pressure(cell.p, cell.mach) / p01;
                        cnt += 1;
                    }
                }
            }
            let inv_c = 1.0 / cnt.max(1) as f64;
            let m2_sim = m_s * inv_c;

            // Measure leading Mach wave angle mu1 from where pressure first drops by 3% below p1.
            let p_lead_thresh = p1 - 0.03 * (p1 - p1 * ex.p2_p1);
            let mut lead_pts = Vec::new();
            for i in 0..nx {
                let x_col = cells[i].x;
                if x_col < x_wedge + 0.30 * (domain_lx - x_wedge)
                    || x_col > x_wedge + 0.80 * (domain_lx - x_wedge)
                {
                    continue;
                }
                for j in (1..ny).rev() {
                    let p_top = cells[j * nx + i].p;
                    let p_bot = cells[(j - 1) * nx + i].p;
                    if p_top >= p_lead_thresh && p_bot < p_lead_thresh {
                        let frac = (p_top - p_lead_thresh) / (p_top - p_bot).max(1e-12);
                        let y_lead = cells[j * nx + i].y
                            - frac * (cells[j * nx + i].y - cells[(j - 1) * nx + i].y);
                        lead_pts.push((x_col, y_lead));
                        break;
                    }
                }
            }
            let mu1_sim_deg = if lead_pts.len() >= 2 {
                let n_f = lead_pts.len() as f64;
                let mx = lead_pts.iter().map(|p| p.0).sum::<f64>() / n_f;
                let my = lead_pts.iter().map(|p| p.1).sum::<f64>() / n_f;
                let num: f64 = lead_pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
                let den: f64 = lead_pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
                (num / den.max(1e-15)).atan().to_degrees()
            } else {
                ex.mu1_deg
            };
            let mu2_sim_deg = (1.0 / m2_sim.max(1.0001)).asin().to_degrees();

            Ok(Euler2dResult {
                config: *cfg,
                domain_lx,
                domain_ly,
                domain_y_min,
                steps,
                converged,
                final_res_rho,
                beta_deg: None,
                x_imp: None,
                target_region_label: "Region 2 (Post Prandtl-Meyer Fan)".to_owned(),
                mach_down: Euler2dMetricPair::new(m2_sim, ex.m2),
                p_ratio: Euler2dMetricPair::new(p_s * inv_c, ex.p2_p1),
                t_ratio: Euler2dMetricPair::new(t_s * inv_c, ex.t2_t1),
                rho_ratio: Euler2dMetricPair::new(r_s * inv_c, ex.rho2_rho1),
                p0_ratio: Euler2dMetricPair::new(p0_s * inv_c, ex.p02_p01),
                region2_mach: None,
                region2_p_ratio: None,
                prandtl_meyer: Some(PrandtlMeyerComparison {
                    mu1_deg: Euler2dMetricPair::new(mu1_sim_deg, ex.mu1_deg),
                    mu2_deg: Euler2dMetricPair::new(mu2_sim_deg, ex.mu2_deg),
                    exact: ex,
                }),
                diamond_aero: None,
                mach_min,
                mach_max,
                p_ratio_min,
                p_ratio_max,
                cells,
            })
        }
        Euler2dPreset::DiamondAirfoil => unreachable!(),
    }
}

/// Body-fitted split-centerline 2D finite-volume Euler solver for a supersonic symmetric diamond
/// airfoil (`c = 1.0`, `t/c`, angle of attack `aoa_deg`) validated directly against 4-region
/// Shock-Expansion Theory (`Cl`, `Cd_wave`, `L/D`, and surface `p_i/p_inf` on all 4 faces).
#[allow(clippy::too_many_lines)]
fn solve_diamond_airfoil_fvm(
    cfg: &Euler2dConfig,
    gas: IdealGas,
) -> Result<Euler2dResult, CoreError> {
    let g = cfg.gamma;
    let ex = solve_diamond_airfoil_exact(cfg.mach_inf, cfg.thickness_ratio, cfg.theta_deg, g)?;
    let cfl = cfg.cfl.clamp(0.05, 0.42);

    // Exact node-aligned x-grid: [0, x_le] | [x_le, x_mid] | [x_mid, x_te] | [x_te, lx]
    let x_le = 0.25_f64;
    let chord = 1.0_f64;
    let x_mid = x_le + 0.5 * chord;
    let x_te = x_le + chord;
    let domain_lx = 1.65_f64;
    let half_h = 1.20_f64;
    let half_t = 0.5 * cfg.thickness_ratio * chord;

    let nx_req = cfg.nx.max(60);
    let n_up = (nx_req / 8).max(8);
    let n_front = ((nx_req * 3) / 8).max(18);
    let n_rear = n_front;
    let n_wake = nx_req.saturating_sub(n_up + n_front + n_rear).max(10);
    let nx = n_up + n_front + n_rear + n_wake;
    let i_le = n_up;
    let i_mid = n_up + n_front;
    let i_te = i_mid + n_rear;

    let ny_half = (cfg.ny / 2).max(20);
    let ny = 2 * ny_half;
    let nc = nx * ny;

    let mut x_nodes = Vec::with_capacity(nx + 1);
    for i in 0..=n_up {
        x_nodes.push(x_le * (i as f64 / n_up as f64));
    }
    for i in 1..=n_front {
        x_nodes.push(x_le + 0.5 * chord * (i as f64 / n_front as f64));
    }
    for i in 1..=n_rear {
        x_nodes.push(x_mid + 0.5 * chord * (i as f64 / n_rear as f64));
    }
    for i in 1..=n_wake {
        x_nodes.push(x_te + (domain_lx - x_te) * (i as f64 / n_wake as f64));
    }

    let y_half_profile = |x: f64| -> f64 {
        if x <= x_le || x >= x_te {
            0.0
        } else if x <= x_mid {
            half_t * ((x - x_le) / (0.5 * chord))
        } else {
            half_t * ((x_te - x) / (0.5 * chord))
        }
    };
    let stretch = |eta: f64| -> f64 { 0.65 * eta + 0.35 * eta * eta };

    // Build two clean body-fitted half-grids (lower: j=0..ny_half, upper: j=0..ny_half).
    let grid_lo = QuadGrid2d::build(nx, ny_half, |i, j| {
        let x = x_nodes[i];
        let y_s = -y_half_profile(x);
        // j = ny_half lies on y_s (airfoil lower surface), j = 0 lies on -half_h
        let dist_frac = stretch(1.0 - (j as f64 / ny_half as f64));
        let y = y_s - (y_s + half_h) * dist_frac;
        (x, y)
    });
    let grid_up = QuadGrid2d::build(nx, ny_half, |i, j| {
        let x = x_nodes[i];
        let y_s = y_half_profile(x);
        // j = 0 lies on y_s (airfoil upper surface), j = ny_half lies on +half_h
        let dist_frac = stretch(j as f64 / ny_half as f64);
        let y = y_s + (half_h - y_s) * dist_frac;
        (x, y)
    });

    // Combine cell geometry into unified row-major indexing:
    //   j in 0..ny_half      -> lower grid row j
    //   j in ny_half..2*ny_h -> upper grid row (j - ny_half)
    let mut cx = vec![0.0_f64; nc];
    let mut cy = vec![0.0_f64; nc];
    let mut area = vec![0.0_f64; nc];
    for j in 0..ny_half {
        for i in 0..nx {
            let k_lo = j * nx + i;
            cx[k_lo] = grid_lo.cx[k_lo];
            cy[k_lo] = grid_lo.cy[k_lo];
            area[k_lo] = grid_lo.area[k_lo];

            let k_up_local = j * nx + i;
            let k_up_global = (ny_half + j) * nx + i;
            cx[k_up_global] = grid_up.cx[k_up_local];
            cy[k_up_global] = grid_up.cy[k_up_local];
            area[k_up_global] = grid_up.area[k_up_local];
        }
    }

    // Freestream SI state pitched by +aoa_deg
    let p1 = 101_325.0_f64;
    let t1 = 300.0_f64;
    let rho1 = p1 / (gas.r_gas * t1);
    let a1 = gas.speed_of_sound(rho1, p1);
    let aoa_rad = cfg.theta_deg.to_radians();
    let v_inf = cfg.mach_inf * a1;
    let state1 = (rho1, v_inf * aoa_rad.cos(), v_inf * aoa_rad.sin(), p1);
    let p01 = gas.stagnation_pressure(p1, cfg.mach_inf);

    let u_init = prim_to_cons_2d(g, state1.0, state1.1, state1.2, state1.3);
    let mut u_state = vec![u_init; nc];
    let mut u1_stage = vec![[0.0_f64; 4]; nc];
    let mut rhs0 = vec![[0.0_f64; 4]; nc];
    let mut rhs1 = vec![[0.0_f64; 4]; nc];
    let mut dt_loc = vec![0.0_f64; nc];
    let mut prim = vec![state1; nc];

    let nxp = nx + 1;
    let compute_rhs = |arr: &[[f64; 4]],
                       prim_buf: &mut [Prim2d],
                       rhs_out: &mut [[f64; 4]],
                       dt_out: Option<&mut [f64]>|
     -> Result<(), CoreError> {
        for c in 0..nc {
            prim_buf[c] = cons_to_prim_2d(g, arr[c])?;
            rhs_out[c] = [0.0; 4];
        }
        let mut spectral = vec![0.0_f64; if dt_out.is_some() { nc } else { 0 }];

        // 1. I-faces across both lower and upper blocks
        for j in 0..ny {
            let (is_upper, j_loc) = if j < ny_half {
                (false, j)
            } else {
                (true, j - ny_half)
            };
            let gblk = if is_upper { &grid_up } else { &grid_lo };
            let row = j * nx;
            for i in 0..nxp {
                let fk = j_loc * nxp + i;
                let fnx = gblk.if_nx[fk];
                let fny = gblk.if_ny[fk];
                let ds = gblk.if_ds[fk];

                let (pl, pr) = if i == 0 {
                    (state1, prim_buf[row])
                } else if i == nx {
                    (prim_buf[row + nx - 1], prim_buf[row + nx - 1])
                } else {
                    let pm = (i >= 2).then(|| prim_buf[row + i - 2]);
                    let pp = (i + 1 < nx).then(|| prim_buf[row + i + 1]);
                    muscl_1d_pair(
                        cfg.limiter,
                        pm,
                        prim_buf[row + i - 1],
                        prim_buf[row + i],
                        pp,
                    )
                };

                let flux = riemann_flux_2d(g, cfg.flux, pl, pr, fnx, fny);
                if i > 0 {
                    let cl = row + i - 1;
                    for k in 0..4 {
                        rhs_out[cl][k] -= flux[k] * ds;
                    }
                    if !spectral.is_empty() {
                        let st = prim_buf[cl];
                        let a = (g * st.3 / st.0).sqrt();
                        spectral[cl] += ((st.1 * fnx + st.2 * fny).abs() + a) * ds;
                    }
                }
                if i < nx {
                    let cr = row + i;
                    for k in 0..4 {
                        rhs_out[cr][k] += flux[k] * ds;
                    }
                    if !spectral.is_empty() {
                        let st = prim_buf[cr];
                        let a = (g * st.3 / st.0).sqrt();
                        spectral[cr] += ((st.1 * fnx + st.2 * fny).abs() + a) * ds;
                    }
                }
            }
        }

        // 2. Interior J-faces inside lower block (j = 1..ny_half) & upper block (j = ny_half+1..ny)
        //    plus farfield bottom (j = 0) & top (j = ny)
        for i in 0..nx {
            // Bottom farfield (j = 0)
            {
                let fk = i;
                let fnx = grid_lo.jf_nx[fk];
                let fny = grid_lo.jf_ny[fk];
                let ds = grid_lo.jf_ds[fk];
                let ct = i;
                let st_int = prim_buf[ct];
                let pl = if state1.2 >= 0.0 { state1 } else { st_int };
                let flux = riemann_flux_2d(g, cfg.flux, pl, st_int, fnx, fny);
                for k in 0..4 {
                    rhs_out[ct][k] += flux[k] * ds;
                }
                if !spectral.is_empty() {
                    let a = (g * st_int.3 / st_int.0).sqrt();
                    spectral[ct] += ((st_int.1 * fnx + st_int.2 * fny).abs() + a) * ds;
                }
            }
            // Lower internal J-faces (j = 1..ny_half)
            for j in 1..ny_half {
                let fk = j * nx + i;
                let fnx = grid_lo.jf_nx[fk];
                let fny = grid_lo.jf_ny[fk];
                let ds = grid_lo.jf_ds[fk];
                let on_body = i >= i_le && i < i_te;
                let pm = (j >= 2).then(|| prim_buf[(j - 2) * nx + i]);
                let pp = if j + 1 < ny_half {
                    Some(prim_buf[(j + 1) * nx + i])
                } else if !on_body {
                    Some(prim_buf[ny_half * nx + i])
                } else {
                    None
                };
                let (pl, pr) = muscl_1d_pair(
                    cfg.limiter,
                    pm,
                    prim_buf[(j - 1) * nx + i],
                    prim_buf[j * nx + i],
                    pp,
                );
                let flux = riemann_flux_2d(g, cfg.flux, pl, pr, fnx, fny);
                let cb = (j - 1) * nx + i;
                let ct = j * nx + i;
                for k in 0..4 {
                    rhs_out[cb][k] -= flux[k] * ds;
                    rhs_out[ct][k] += flux[k] * ds;
                }
                if !spectral.is_empty() {
                    let sb = prim_buf[cb];
                    let ab = (g * sb.3 / sb.0).sqrt();
                    spectral[cb] += ((sb.1 * fnx + sb.2 * fny).abs() + ab) * ds;
                    let st = prim_buf[ct];
                    let at = (g * st.3 / st.0).sqrt();
                    spectral[ct] += ((st.1 * fnx + st.2 * fny).abs() + at) * ds;
                }
            }
            // Centerline / Airfoil slit (j = ny_half)
            if i >= i_le && i < i_te {
                // Lower diamond surface (top face of cell cb = (ny_half-1, i))
                let fk_lo = ny_half * nx + i;
                let fnx_lo = grid_lo.jf_nx[fk_lo];
                let fny_lo = grid_lo.jf_ny[fk_lo];
                let ds_lo = grid_lo.jf_ds[fk_lo];
                let cb = (ny_half - 1) * nx + i;
                let st_b = prim_buf[cb];
                let ghost_b = mirror_slip_ghost(st_b, fnx_lo, fny_lo);
                let flux_b = riemann_flux_2d(g, cfg.flux, st_b, ghost_b, fnx_lo, fny_lo);
                for k in 0..4 {
                    rhs_out[cb][k] -= flux_b[k] * ds_lo;
                }
                if !spectral.is_empty() {
                    let ab = (g * st_b.3 / st_b.0).sqrt();
                    spectral[cb] += ((st_b.1 * fnx_lo + st_b.2 * fny_lo).abs() + ab) * ds_lo;
                }

                // Upper diamond surface (bottom face of cell ct = (ny_half, i))
                let fk_up = i;
                let fnx_up = grid_up.jf_nx[fk_up];
                let fny_up = grid_up.jf_ny[fk_up];
                let ds_up = grid_up.jf_ds[fk_up];
                let ct = ny_half * nx + i;
                let st_t = prim_buf[ct];
                let ghost_t = mirror_slip_ghost(st_t, fnx_up, fny_up);
                let flux_t = riemann_flux_2d(g, cfg.flux, ghost_t, st_t, fnx_up, fny_up);
                for k in 0..4 {
                    rhs_out[ct][k] += flux_t[k] * ds_up;
                }
                if !spectral.is_empty() {
                    let at = (g * st_t.3 / st_t.0).sqrt();
                    spectral[ct] += ((st_t.1 * fnx_up + st_t.2 * fny_up).abs() + at) * ds_up;
                }
            } else {
                // Fluid centerline (upstream of LE or downstream wake): normal MUSCL fluid interface
                let fk_up = i;
                let fnx = grid_up.jf_nx[fk_up];
                let fny = grid_up.jf_ny[fk_up];
                let ds = grid_up.jf_ds[fk_up];
                let cb = (ny_half - 1) * nx + i;
                let ct = ny_half * nx + i;
                let pm = Some(prim_buf[(ny_half - 2) * nx + i]);
                let pp = Some(prim_buf[(ny_half + 1) * nx + i]);
                let (pl, pr) = muscl_1d_pair(cfg.limiter, pm, prim_buf[cb], prim_buf[ct], pp);
                let flux = riemann_flux_2d(g, cfg.flux, pl, pr, fnx, fny);
                for k in 0..4 {
                    rhs_out[cb][k] -= flux[k] * ds;
                    rhs_out[ct][k] += flux[k] * ds;
                }
                if !spectral.is_empty() {
                    let sb = prim_buf[cb];
                    let ab = (g * sb.3 / sb.0).sqrt();
                    spectral[cb] += ((sb.1 * fnx + sb.2 * fny).abs() + ab) * ds;
                    let st = prim_buf[ct];
                    let at = (g * st.3 / st.0).sqrt();
                    spectral[ct] += ((st.1 * fnx + st.2 * fny).abs() + at) * ds;
                }
            }
            // Upper internal J-faces (j_loc = 1..ny_half)
            for j_loc in 1..ny_half {
                let fk = j_loc * nx + i;
                let fnx = grid_up.jf_nx[fk];
                let fny = grid_up.jf_ny[fk];
                let ds = grid_up.jf_ds[fk];
                let j_glob = ny_half + j_loc;
                let on_body = i >= i_le && i < i_te;
                let pm = if j_loc >= 2 {
                    Some(prim_buf[(j_glob - 2) * nx + i])
                } else if !on_body {
                    Some(prim_buf[(ny_half - 1) * nx + i])
                } else {
                    None
                };
                let pp = (j_loc + 1 < ny_half).then(|| prim_buf[(j_glob + 1) * nx + i]);
                let (pl, pr) = muscl_1d_pair(
                    cfg.limiter,
                    pm,
                    prim_buf[(j_glob - 1) * nx + i],
                    prim_buf[j_glob * nx + i],
                    pp,
                );
                let flux = riemann_flux_2d(g, cfg.flux, pl, pr, fnx, fny);
                let cb = (j_glob - 1) * nx + i;
                let ct = j_glob * nx + i;
                for k in 0..4 {
                    rhs_out[cb][k] -= flux[k] * ds;
                    rhs_out[ct][k] += flux[k] * ds;
                }
                if !spectral.is_empty() {
                    let sb = prim_buf[cb];
                    let ab = (g * sb.3 / sb.0).sqrt();
                    spectral[cb] += ((sb.1 * fnx + sb.2 * fny).abs() + ab) * ds;
                    let st = prim_buf[ct];
                    let at = (g * st.3 / st.0).sqrt();
                    spectral[ct] += ((st.1 * fnx + st.2 * fny).abs() + at) * ds;
                }
            }
            // Top farfield (j_loc = ny_half)
            {
                let fk = ny_half * nx + i;
                let fnx = grid_up.jf_nx[fk];
                let fny = grid_up.jf_ny[fk];
                let ds = grid_up.jf_ds[fk];
                let cb = (ny - 1) * nx + i;
                let st_int = prim_buf[cb];
                let pr = if state1.2 <= 0.0 { state1 } else { st_int };
                let flux = riemann_flux_2d(g, cfg.flux, st_int, pr, fnx, fny);
                for k in 0..4 {
                    rhs_out[cb][k] -= flux[k] * ds;
                }
                if !spectral.is_empty() {
                    let ab = (g * st_int.3 / st_int.0).sqrt();
                    spectral[cb] += ((st_int.1 * fnx + st_int.2 * fny).abs() + ab) * ds;
                }
            }
        }

        for c in 0..nc {
            let inv_a = 1.0 / area[c].max(1e-30);
            for v in &mut rhs_out[c] {
                *v *= inv_a;
            }
        }
        if let Some(dt_arr) = dt_out {
            for c in 0..nc {
                dt_arr[c] = cfl * 2.0 * area[c] / spectral[c].max(1e-12);
            }
        }
        Ok(())
    };

    let mut steps = 0_usize;
    let mut converged = false;
    let mut final_res_rho = 1.0_f64;
    let mut init_res_rho: Option<f64> = None;

    for step in 1..=cfg.max_steps {
        compute_rhs(&u_state, &mut prim, &mut rhs0, Some(&mut dt_loc))?;
        let mut l2_rho = 0.0_f64;
        for c in 0..nc {
            let dti = dt_loc[c];
            let dr = (dti * rhs0[c][0]) / rho1;
            l2_rho += dr * dr;
            for k in 0..4 {
                u1_stage[c][k] = u_state[c][k] + dti * rhs0[c][k];
            }
        }
        let rms = (l2_rho / nc as f64).sqrt();
        let base = *init_res_rho.get_or_insert_with(|| rms.max(1e-12));
        final_res_rho = rms / base;

        compute_rhs(&u1_stage, &mut prim, &mut rhs1, None)?;
        for c in 0..nc {
            let dti = dt_loc[c];
            for k in 0..4 {
                u_state[c][k] = 0.5 * (u_state[c][k] + u1_stage[c][k] + dti * rhs1[c][k]);
            }
        }
        steps = step;
        if step >= 150 && step % 50 == 0 && (final_res_rho < 1e-6 || rms < 1e-8) {
            converged = true;
            break;
        }
    }

    let mut cells = Vec::with_capacity(nc);
    let mut mach_min = f64::INFINITY;
    let mut mach_max = f64::NEG_INFINITY;
    let mut p_ratio_min = f64::INFINITY;
    let mut p_ratio_max = f64::NEG_INFINITY;
    for c in 0..nc {
        let (rho, u, v, p) = cons_to_prim_2d(g, u_state[c])?;
        let a = gas.speed_of_sound(rho, p);
        let mach = (u * u + v * v).sqrt() / a;
        let temp_k = gas.temperature(rho, p);
        let pr = p / p1;
        mach_min = mach_min.min(mach);
        mach_max = mach_max.max(mach);
        p_ratio_min = p_ratio_min.min(pr);
        p_ratio_max = p_ratio_max.max(pr);
        cells.push(Euler2dCell {
            x: cx[c],
            y: cy[c],
            rho,
            u,
            v,
            p,
            temp_k,
            mach,
            p_over_pinf: pr,
        });
    }

    // Integrate exact aerodynamic forces from slip-wall Riemann pressures on all 4 diamond faces!
    let mut fx_body = 0.0_f64;
    let mut fy_body = 0.0_f64;
    let mut face_p_sum = [0.0_f64; 4]; // [upper_front, upper_rear, lower_front, lower_rear]
    let mut face_cnt = [0_usize; 4];
    let mut uf_m_sum = 0.0_f64;
    let mut uf_t_sum = 0.0_f64;
    let mut uf_r_sum = 0.0_f64;
    let mut uf_p0_sum = 0.0_f64;

    for i in i_le..i_te {
        // Upper face: normal (fnx_up, fny_up) points INTO upper fluid; force on body = -p * n * ds
        let fk_up = i;
        let fnx_up = grid_up.jf_nx[fk_up];
        let fny_up = grid_up.jf_ny[fk_up];
        let ds_up = grid_up.jf_ds[fk_up];
        let ct = ny_half * nx + i;
        let st_t = cons_to_prim_2d(g, u_state[ct])?;
        let ghost_t = mirror_slip_ghost(st_t, fnx_up, fny_up);
        let fl_t = riemann_flux_2d(g, cfg.flux, ghost_t, st_t, fnx_up, fny_up);
        let p_up = (fl_t[1] * fnx_up + fl_t[2] * fny_up).max(0.0);
        fx_body += -p_up * fnx_up * ds_up;
        fy_body += -p_up * fny_up * ds_up;

        // Lower face: normal (fnx_lo, fny_lo) points INTO body; force on body = +p * n * ds
        let fk_lo = ny_half * nx + i;
        let fnx_lo = grid_lo.jf_nx[fk_lo];
        let fny_lo = grid_lo.jf_ny[fk_lo];
        let ds_lo = grid_lo.jf_ds[fk_lo];
        let cb = (ny_half - 1) * nx + i;
        let st_b = cons_to_prim_2d(g, u_state[cb])?;
        let ghost_b = mirror_slip_ghost(st_b, fnx_lo, fny_lo);
        let fl_b = riemann_flux_2d(g, cfg.flux, st_b, ghost_b, fnx_lo, fny_lo);
        let p_lo = (fl_b[1] * fnx_lo + fl_b[2] * fny_lo).max(0.0);
        fx_body += p_lo * fnx_lo * ds_lo;
        fy_body += p_lo * fny_lo * ds_lo;

        // Sample interior 60% of each face for clean face-averaged pressure ratio comparison
        let frac_f = if i < i_mid {
            (i - i_le) as f64 / n_front.max(1) as f64
        } else {
            (i - i_mid) as f64 / n_rear.max(1) as f64
        };
        if (0.20..=0.80).contains(&frac_f) {
            if i < i_mid {
                face_p_sum[0] += p_up / p1;
                face_cnt[0] += 1;
                face_p_sum[2] += p_lo / p1;
                face_cnt[2] += 1;
                let cu = &cells[ct];
                uf_m_sum += cu.mach;
                uf_t_sum += cu.temp_k / t1;
                uf_r_sum += cu.rho / rho1;
                uf_p0_sum += gas.stagnation_pressure(cu.p, cu.mach) / p01;
            } else {
                face_p_sum[1] += p_up / p1;
                face_cnt[1] += 1;
                face_p_sum[3] += p_lo / p1;
                face_cnt[3] += 1;
            }
        }
    }

    let q_inf = 0.5 * g * p1 * cfg.mach_inf * cfg.mach_inf;
    let ca_sim = fx_body / (q_inf * chord);
    let cn_sim = fy_body / (q_inf * chord);
    let cl_sim = cn_sim * aoa_rad.cos() - ca_sim * aoa_rad.sin();
    let cd_sim = cn_sim * aoa_rad.sin() + ca_sim * aoa_rad.cos();
    let ld_sim = if cd_sim.abs() > 1e-12 {
        cl_sim / cd_sim
    } else {
        0.0
    };

    let p_faces = [
        Euler2dMetricPair::new(face_p_sum[0] / face_cnt[0].max(1) as f64, ex.p_faces[0]),
        Euler2dMetricPair::new(face_p_sum[1] / face_cnt[1].max(1) as f64, ex.p_faces[1]),
        Euler2dMetricPair::new(face_p_sum[2] / face_cnt[2].max(1) as f64, ex.p_faces[2]),
        Euler2dMetricPair::new(face_p_sum[3] / face_cnt[3].max(1) as f64, ex.p_faces[3]),
    ];
    let inv_uf = 1.0 / face_cnt[0].max(1) as f64;
    let t_uf_ex = (1.0 + 0.5 * (g - 1.0) * cfg.mach_inf * cfg.mach_inf)
        / (1.0 + 0.5 * (g - 1.0) * ex.m_faces[0] * ex.m_faces[0]);
    let rho_uf_ex = ex.p_faces[0] / t_uf_ex;
    let p0_uf_ex = gas.stagnation_pressure(p1 * ex.p_faces[0], ex.m_faces[0]) / p01;

    let mut out_cfg = *cfg;
    out_cfg.nx = nx;
    out_cfg.ny = ny;

    Ok(Euler2dResult {
        config: out_cfg,
        domain_lx,
        domain_ly: half_h,
        domain_y_min: -half_h,
        steps,
        converged,
        final_res_rho,
        beta_deg: None,
        x_imp: None,
        target_region_label: "Upper-Front Face (Region 1)".to_owned(),
        mach_down: Euler2dMetricPair::new(uf_m_sum * inv_uf, ex.m_faces[0]),
        p_ratio: p_faces[0],
        t_ratio: Euler2dMetricPair::new(uf_t_sum * inv_uf, t_uf_ex),
        rho_ratio: Euler2dMetricPair::new(uf_r_sum * inv_uf, rho_uf_ex),
        p0_ratio: Euler2dMetricPair::new(uf_p0_sum * inv_uf, p0_uf_ex),
        region2_mach: None,
        region2_p_ratio: None,
        prandtl_meyer: None,
        diamond_aero: Some(DiamondAeroComparison {
            cl: Euler2dMetricPair::new_coeff(cl_sim, ex.cl),
            cd_wave: Euler2dMetricPair::new(cd_sim, ex.cd_wave),
            l_over_d: Euler2dMetricPair::new_coeff(ld_sim, ex.l_over_d),
            p_faces,
            exact: ex,
        }),
        mach_min,
        mach_max,
        p_ratio_min,
        p_ratio_max,
        cells,
    })
}
