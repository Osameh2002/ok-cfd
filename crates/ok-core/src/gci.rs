//! Pure implementation of Celik et al. (2008) / Roache Grid Convergence Index (GCI).
//!
//! Reference: Celik, I. B., et al. (2008), *Procedure for Estimation and Reporting of
//! Uncertainty Due to Discretization in CFD Applications*, ASME J. Fluids Eng. 130(7).

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Standard Roache/Celik safety factor for 3-grid convergence studies.
pub const GCI_SAFETY_FACTOR: f64 = 1.25;

/// Minimum recommended grid refinement ratio ($r_{21}, r_{32} \ge 1.3$).
pub const MIN_REFINEMENT_RATIO: f64 = 1.3;

const FIXED_POINT_TOL: f64 = 1e-12;
const MAX_FIXED_POINT_ITERS: usize = 200;
const DENOM_EPS: f64 = 1e-15;

/// Classification of the observed 3-grid convergence behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConvergenceType {
    /// Strictly monotonic convergence ($0 < \varepsilon_{21} / \varepsilon_{32} < 1$) with finite positive $p$.
    Monotonic,
    /// Oscillatory, zero-difference, divergent, or non-converging fixed-point triplet.
    /// Reported honestly as `Unknown` rather than fabricating an order.
    Unknown,
}

/// Input triplet for a 3-grid GCI study (fine `1`, medium `2`, coarse `3`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GciInput {
    /// Total computational domain volume $V$ in `m^3` (`> 0`).
    pub domain_volume: f64,
    /// Cell count on the fine grid ($N_1$).
    pub cells_fine: u64,
    /// Cell count on the medium grid ($N_2 < N_1$).
    pub cells_medium: u64,
    /// Cell count on the coarse grid ($N_3 < N_2$).
    pub cells_coarse: u64,
    /// Quantity of interest on the fine grid ($\phi_1$).
    pub phi_fine: f64,
    /// Quantity of interest on the medium grid ($\phi_2$).
    pub phi_medium: f64,
    /// Quantity of interest on the coarse grid ($\phi_3$).
    pub phi_coarse: f64,
}

/// Complete output report from [`compute_gci`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GciReport {
    /// Representative grid sizes $h_i = (V / N_i)^{1/3}$.
    pub h1: f64,
    /// Medium grid representative size.
    pub h2: f64,
    /// Coarse grid representative size.
    pub h3: f64,
    /// Refinement factor $r_{21} = h_2 / h_1$.
    pub r21: f64,
    /// Refinement factor $r_{32} = h_3 / h_2$.
    pub r32: f64,
    /// Solution difference $\varepsilon_{21} = \phi_2 - \phi_1$.
    pub epsilon_21: f64,
    /// Solution difference $\varepsilon_{32} = \phi_3 - \phi_2$.
    pub epsilon_32: f64,
    /// Observed convergence classification (`Monotonic` or `Unknown`).
    pub convergence_type: ConvergenceType,
    /// Observed apparent order $p$ (`None` when `convergence_type == Unknown`).
    pub observed_order_p: Option<f64>,
    /// Richardson extrapolated value $\phi_{\text{ext}}^{21}$ (`None` when `Unknown`).
    pub phi_ext_21: Option<f64>,
    /// Approximate relative error $e_a^{21}$ (fractional, `None` when `Unknown`).
    pub ea_21: Option<f64>,
    /// Extrapolated relative error $e_{\text{ext}}^{21}$ (fractional, `None` when `Unknown`).
    pub e_ext_21: Option<f64>,
    /// Fine-grid convergence index $GCI_{\text{fine}}^{21}$ with $F_s = 1.25$ (fractional).
    pub gci_fine_21: Option<f64>,
    /// Number of fixed-point iterations executed to solve for $p$.
    pub iterations: usize,
}

/// Spatial dimensionality used to compute representative grid spacing `h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpatialDimension {
    /// Planar 2D study: `h = (A / N)^(1/2)`.
    TwoD,
    /// Volumetric 3D study: `h = (V / N)^(1/3)`.
    ThreeD,
}

/// Compute Celik et al. (2008) / Roache Grid Convergence Index assuming 3D (`h = (V / N)^(1/3)`).
///
/// Signature is preserved for Phase 0 backwards compatibility; use [`compute_gci_with_dim`]
/// for planar 2D studies where `h = (A / N)^(1/2)`.
pub fn compute_gci(input: &GciInput) -> Result<GciReport, CoreError> {
    compute_gci_with_dim(input, SpatialDimension::ThreeD)
}

/// Compute Celik et al. (2008) / Roache Grid Convergence Index for either 2D or 3D meshes.
pub fn compute_gci_with_dim(
    input: &GciInput,
    dimension: SpatialDimension,
) -> Result<GciReport, CoreError> {
    if !input.domain_volume.is_finite() || input.domain_volume <= 0.0 {
        return Err(CoreError::Gci(format!(
            "domain_volume must be finite and positive (got {})",
            input.domain_volume
        )));
    }
    if input.cells_coarse == 0 || input.cells_medium == 0 || input.cells_fine == 0 {
        return Err(CoreError::Gci("cell counts must all be > 0".to_owned()));
    }
    if !(input.cells_fine > input.cells_medium && input.cells_medium > input.cells_coarse) {
        return Err(CoreError::Gci(
            "cell counts must satisfy cells_fine > cells_medium > cells_coarse".to_owned(),
        ));
    }
    if !input.phi_fine.is_finite() || !input.phi_medium.is_finite() || !input.phi_coarse.is_finite()
    {
        return Err(CoreError::Gci(
            "all phi values must be finite real numbers".to_owned(),
        ));
    }

    let grid_size = |cells: u64| -> f64 {
        let ratio = input.domain_volume / cells as f64;
        match dimension {
            SpatialDimension::TwoD => ratio.sqrt(),
            SpatialDimension::ThreeD => ratio.cbrt(),
        }
    };
    let h1 = grid_size(input.cells_fine);
    let h2 = grid_size(input.cells_medium);
    let h3 = grid_size(input.cells_coarse);

    let r21 = h2 / h1;
    let r32 = h3 / h2;
    if r21 < MIN_REFINEMENT_RATIO || r32 < MIN_REFINEMENT_RATIO {
        return Err(CoreError::Gci(format!(
            "refinement ratios must both be >= {MIN_REFINEMENT_RATIO} (got r21={r21:.6}, r32={r32:.6})"
        )));
    }

    let epsilon_21 = input.phi_medium - input.phi_fine;
    let epsilon_32 = input.phi_coarse - input.phi_medium;

    let unknown_report = |iterations: usize| GciReport {
        h1,
        h2,
        h3,
        r21,
        r32,
        epsilon_21,
        epsilon_32,
        convergence_type: ConvergenceType::Unknown,
        observed_order_p: None,
        phi_ext_21: None,
        ea_21: None,
        e_ext_21: None,
        gci_fine_21: None,
        iterations,
    };

    if epsilon_21 == 0.0 || epsilon_32 == 0.0 {
        return Ok(unknown_report(0));
    }

    let ratio = epsilon_21 / epsilon_32;
    if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
        return Ok(unknown_report(0));
    }

    // Monotonic convergence: 0 < epsilon_21 / epsilon_32 < 1 => s = sign(epsilon_32 / epsilon_21) = +1.0
    let s = (epsilon_32 / epsilon_21).signum();
    let ln_r21 = r21.ln();
    let abs_log_term = (epsilon_32 / epsilon_21).abs().ln();

    let mut p = abs_log_term.abs() / ln_r21;
    let mut converged = false;
    let mut iterations = 0;

    for iter in 1..=MAX_FIXED_POINT_ITERS {
        iterations = iter;
        let num = r21.powf(p) - s;
        let den = r32.powf(p) - s;
        if num <= 0.0 || den <= 0.0 || !num.is_finite() || !den.is_finite() {
            return Ok(unknown_report(iterations));
        }
        let q = (num / den).ln();
        let p_next = (abs_log_term + q).abs() / ln_r21;
        if !p_next.is_finite() || p_next <= 0.0 {
            return Ok(unknown_report(iterations));
        }
        if (p_next - p).abs() < FIXED_POINT_TOL {
            p = p_next;
            converged = true;
            break;
        }
        p = p_next;
    }

    if !converged {
        return Ok(unknown_report(iterations));
    }

    let r21_p = r21.powf(p);
    let denom_r = r21_p - 1.0;
    if denom_r <= 0.0 || !denom_r.is_finite() {
        return Ok(unknown_report(iterations));
    }

    let phi_ext_21 = (r21_p * input.phi_fine - input.phi_medium) / denom_r;
    let ea_21 = (input.phi_fine - input.phi_medium).abs() / input.phi_fine.abs().max(DENOM_EPS);
    let e_ext_21 = (phi_ext_21 - input.phi_fine).abs() / phi_ext_21.abs().max(DENOM_EPS);
    let gci_fine_21 = GCI_SAFETY_FACTOR * ea_21 / denom_r;

    if !phi_ext_21.is_finite()
        || !ea_21.is_finite()
        || !e_ext_21.is_finite()
        || !gci_fine_21.is_finite()
    {
        return Ok(unknown_report(iterations));
    }

    Ok(GciReport {
        h1,
        h2,
        h3,
        r21,
        r32,
        epsilon_21,
        epsilon_32,
        convergence_type: ConvergenceType::Monotonic,
        observed_order_p: Some(p),
        phi_ext_21: Some(phi_ext_21),
        ea_21: Some(ea_21),
        e_ext_21: Some(e_ext_21),
        gci_fine_21: Some(gci_fine_21),
        iterations,
    })
}
