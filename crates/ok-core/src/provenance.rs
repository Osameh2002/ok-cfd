//! Deterministic `SHA256` provenance and honest [`RunVerdict`] reporting.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::CoreError;

/// Compute the deterministic lowercase 64-character hex `SHA256` digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Read a file and return its deterministic lowercase `SHA256` hex digest.
pub fn sha256_file(path: &Path) -> Result<String, CoreError> {
    let bytes = fs::read(path)?;
    Ok(sha256_hex(&bytes))
}

/// Mandatory 5-state outcome vocabulary enforced across OK (`ok-cfd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RunStatus {
    /// Quantitative checks passed completely.
    Pass,
    /// Subset of checks passed; remaining items still pending.
    Partial,
    /// Halted by a missing prerequisite or environment constraint.
    Blocked,
    /// Not yet executed or missing locked primary reference data.
    Unproven,
    /// Violation, rejection, or quantitative mismatch detected.
    Failed,
}

/// Honest solver termination reason, kept distinct from verification and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminationReason {
    /// Solver reached target residual tolerance.
    Converged,
    /// Iteration budget exhausted before meeting tolerance.
    MaxIterationsReached,
    /// Residuals diverged beyond stability bounds.
    Diverged,
    /// Non-finite state or linear solver breakdown encountered.
    NumericalFailure,
    /// Input `CaseSpec` failed strict schema or physical validation.
    ValidationRejected,
    /// Case was validated only; solver was not executed.
    NotRun,
}

/// Code/numerical verification state (analytical solutions, MMS, conservation, GCI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerificationStatus {
    /// Verified against exact solutions and/or GCI criteria.
    Verified,
    /// Partially verified; some checks remain open.
    Partial,
    /// Verification has not been run yet.
    Unproven,
    /// Verification check failed.
    Failed,
}

/// Physical/benchmark validation state (experiments or peer-reviewed benchmark tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValidationStatus {
    /// Validated against locked benchmark or experimental reference data.
    Validated,
    /// Partially validated.
    Partial,
    /// Validation has not been run yet or reference table is not yet locked.
    Unproven,
    /// Quantitative mismatch against reference data.
    Failed,
}

/// Immutable provenance and verdict summary for a case check or simulation run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunVerdict {
    /// Case name from `CaseSpec`.
    pub case_name: String,
    /// Deterministic `SHA256` hex digest of the raw case JSON bytes.
    pub case_sha256: String,
    /// Schema version string.
    pub schema_version: String,
    /// Overall 5-state outcome.
    pub overall_status: RunStatus,
    /// Execution termination reason.
    pub termination: TerminationReason,
    /// Separate numerical verification status.
    pub verification: VerificationStatus,
    /// Separate physical validation status.
    pub validation: ValidationStatus,
    /// Structured explanatory notes.
    pub notes: Vec<String>,
}

impl RunVerdict {
    /// Build a Phase 0 validation-only verdict (never claims numerical verification or validation).
    #[must_use]
    pub fn validated_schema_only(
        case_name: String,
        case_sha256: String,
        schema_version: String,
    ) -> Self {
        Self {
            case_name,
            case_sha256,
            schema_version,
            overall_status: RunStatus::Pass,
            termination: TerminationReason::NotRun,
            verification: VerificationStatus::Unproven,
            validation: ValidationStatus::Unproven,
            notes: vec![
                "CaseSpec passed strict schema and SI checks; no physical solver executed in Phase 0."
                    .to_owned(),
            ],
        }
    }

    /// Return `false` if internal status fields contradict project honesty rules.
    #[must_use]
    pub fn is_honest(&self) -> bool {
        if self.termination == TerminationReason::ValidationRejected {
            return self.overall_status == RunStatus::Failed;
        }
        if self.termination == TerminationReason::NotRun
            && (self.verification == VerificationStatus::Verified
                || self.validation == ValidationStatus::Validated)
        {
            return false;
        }
        if self.overall_status == RunStatus::Pass
            && (self.verification == VerificationStatus::Failed
                || self.validation == ValidationStatus::Failed)
        {
            return false;
        }
        true
    }
}
