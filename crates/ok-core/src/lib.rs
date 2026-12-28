//! Core contracts for OK (`ok-cfd`).
//!
//! Includes:
//! - Strict SI-unit [`schema::CaseSpec`] with `#[serde(deny_unknown_fields)]`
//! - Deterministic `SHA256` provenance and honest [`provenance::RunVerdict`]
//! - Pure [`gci`] implementation of Celik et al. (2008) / Roache Grid Convergence Index

pub mod error;
pub mod gci;
pub mod provenance;
pub mod schema;

pub use error::CoreError;
pub use gci::{
    compute_gci, compute_gci_with_dim, ConvergenceType, GciInput, GciReport, SpatialDimension,
    GCI_SAFETY_FACTOR, MIN_REFINEMENT_RATIO,
};
pub use provenance::{
    sha256_file, sha256_hex, RunStatus, RunVerdict, TerminationReason, ValidationStatus,
    VerificationStatus,
};
pub use schema::{
    BoundaryConditionSpec, BoundaryKind, CaseSpec, FlowRegime, FluidProperties, SolverConfig,
    SCHEMA_VERSION,
};

/// Package version reported across CLI and provenance outputs.
pub const OK_VERSION: &str = env!("CARGO_PKG_VERSION");

/// SPDX license expression for OK (`ok-cfd`).
pub const OK_LICENSE: &str = "MIT OR Apache-2.0";
