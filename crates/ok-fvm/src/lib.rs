//! Collocated finite-volume discretization operators for OK (`ok-cfd`).
//!
//! Includes:
//! - SoA cell-centered fields and slice-indexed patch boundary conditions
//! - Precomputed over-relaxed non-orthogonal face metrics (`S_f = E_f + T_f`)
//! - Precomputed Weighted Least-Squares (WLS) cell-centered gradients
//! - Conservative convection (Upwind + Central Deferred Correction) and diffusion assembly
//! - Rhie–Chow collocated face mass-flux interpolation

pub mod assembly;
pub mod fields;
pub mod gradient;
pub mod limiters;
pub mod metrics;
pub mod rhie_chow;

pub use assembly::{
    assemble_pressure_correction, assemble_scalar_transport, assemble_scalar_transport_var_gamma,
    assemble_scalar_transport_with_limiter, ConvectionScheme, ScalarBoundaryCondition,
};
pub use fields::{BoundarySet, PressureBc, ScalarField, ThermalBc, VectorField, VelocityBc};
pub use gradient::{WlsGradient, WLS_PARALLEL_THRESHOLD};
pub use limiters::{LimiterWorkspace, SlopeLimiter};
pub use metrics::FaceMetrics;
pub use rhie_chow::{compute_rhie_chow_flux, correct_mass_flux};

/// Gradient reconstruction strategy for cell-centered scalar fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradientScheme {
    /// Weighted Least Squares cell-centered reconstruction.
    WeightedLeastSquares,
}

/// Slope limiter strategy for bounded convective reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimiterScheme {
    /// No slope limiting.
    None,
    /// Barth–Jespersen piecewise-linear limiter.
    BarthJespersen,
    /// Venkatakrishnan smooth differentiable limiter.
    Venkatakrishnan,
}
