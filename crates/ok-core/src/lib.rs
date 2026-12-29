//! Core contracts for OK (`ok-cfd`).
//!
//! Includes:
//! - Strict SI-unit [`schema::CaseSpec`] with `#[serde(deny_unknown_fields)]`
//! - Deterministic `SHA256` provenance and honest [`provenance::RunVerdict`]
//! - Pure [`gci`] implementation of Celik et al. (2008) / Roache Grid Convergence Index

pub mod error;
pub mod gci;
pub mod materials;
pub mod provenance;
pub mod schema;
pub mod validation;

pub use error::CoreError;
pub use gci::{
    compute_gci, compute_gci_with_dim, ConvergenceType, GciInput, GciReport, SpatialDimension,
    GCI_SAFETY_FACTOR, MIN_REFINEMENT_RATIO,
};
pub use materials::{
    find_fluid_material, find_solid_material, FluidMaterial, SolidMaterial, FLUID_MATERIALS,
    MATERIAL_SOURCE_STATUS, SOLID_MATERIALS,
};
pub use provenance::{
    sha256_file, sha256_hex, RunStatus, RunVerdict, TerminationReason, ValidationStatus,
    VerificationStatus,
};
pub use schema::{
    BoundaryConditionSpec, BoundaryKind, CaseSpec, FlowRegime, FluidProperties, SolverConfig,
    SCHEMA_VERSION,
};
pub use validation::{
    compare_code_to_code_scalar, compare_curve_in_overlap, compare_profile, compare_profile_entry,
    compare_scalar_entry, compute_error_metrics, log_law_u_plus, parse_backstep_exp_cf_curve,
    parse_backstep_exp_cf_reattachment, parse_backstep_exp_cp_bottom_curve,
    parse_tmr_flatplate_cf_zone, parse_tmr_flatplate_fun3d_finest_cf,
    parse_tmr_flatplate_uplus_yplus, percent_error, schlichting_cf_turbulent,
    verify_dataset_source_hash, white_cf_turbulent, CurveOverlapMetrics, ErrorMetrics,
    ProfileComparisonResult, ProfileRef, ScalarComparisonResult, ScalarRef, SourceStatus,
    Tier2Verdict, ValidationDataset,
};

/// Package version reported across CLI and provenance outputs.
pub const OK_VERSION: &str = env!("CARGO_PKG_VERSION");

/// SPDX license expression for OK (`ok-cfd`).
pub const OK_LICENSE: &str = "MIT OR Apache-2.0";

/// Single-source-of-truth project URLs and academic branding metadata.
/// Note: External URLs appear ONLY in docs, CLI metadata, and interactive desktop modals —
/// NEVER inside offline exported HTML reports.
pub const REPO_URL: &str = "https://github.com/Osameh2002/ok-cfd";
pub const RELEASES_URL: &str = "https://github.com/Osameh2002/ok-cfd/releases";
/// Preserved for frozen Phase 28 contract compatibility; current active release is [`CURRENT_RELEASE_TAG`].
pub const LATEST_RELEASE_TAG: &str = "v1.1.0";
pub const LATEST_RELEASE_URL: &str = "https://github.com/Osameh2002/ok-cfd/releases/tag/v1.1.0";
pub const CURRENT_RELEASE_TAG: &str = "v1.2.0";
pub const CURRENT_RELEASE_URL: &str = "https://github.com/Osameh2002/ok-cfd/releases/tag/v1.2.0";
/// Phase 30 (`v1.3.0`) release tag & URL (keeps `LATEST_RELEASE_TAG`/`CURRENT_RELEASE_TAG` frozen for Phase 28/29 tests).
pub const PHASE30_RELEASE_TAG: &str = "v1.3.0";
pub const PHASE30_RELEASE_URL: &str = "https://github.com/Osameh2002/ok-cfd/releases/tag/v1.3.0";
/// Phase 31 (`v1.4.0`) release tag & URL (keeps frozen Phase 28/29/30 constants untouched).
pub const PHASE31_RELEASE_TAG: &str = "v1.4.0";
pub const PHASE31_RELEASE_URL: &str = "https://github.com/Osameh2002/ok-cfd/releases/tag/v1.4.0";
pub const DOCS_URL: &str = "https://github.com/Osameh2002/ok-cfd/tree/master/docs";
pub const ISSUES_URL: &str = "https://github.com/Osameh2002/ok-cfd/issues";
pub const AUTHOR_CREDIT: &str = "Design by Osameh Karimi";
