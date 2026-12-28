//! Error types returned by `ok-core`.

use thiserror::Error;

/// Unified error type for schema parsing, validation, provenance, and GCI calculations.
#[derive(Debug, Error)]
pub enum CoreError {
    /// I/O failure when reading or writing case files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON syntax or schema rejection (including unknown fields).
    #[error("JSON schema error: {0}")]
    Json(#[from] serde_json::Error),

    /// Domain validation failure on SI properties, boundaries, or solver settings.
    #[error("Validation error: {0}")]
    Validation(String),

    /// Invalid input supplied to the Grid Convergence Index (GCI) evaluator.
    #[error("GCI input error: {0}")]
    Gci(String),
}
