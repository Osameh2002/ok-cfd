//! Tier 2 experimental & benchmark validation framework (ASME V&V 20 anti-fabrication guard).
//!
//! Strict honesty rules:
//! - Only datasets with `source_status == SourceStatus::LockedPrimary`, a matching on-disk
//!   `SHA256` digest of `source_file`, and passing quantitative tolerances may return
//!   [`Tier2Verdict::Validated`].
//! - Datasets marked `PENDING_PRIMARY_SOURCE` ALWAYS return
//!   [`Tier2Verdict::UnprovenPendingPrimarySource`].
//! - Datasets marked `SECONDARY_BENCHMARK` (such as values recorded in `docs/VV_PLAN.md` without
//!   a primary raw source file locked on disk) compute exact percentage/profile errors while
//!   ALWAYS returning [`Tier2Verdict::UnprovenSecondaryBenchmark`].

use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::CoreError;
use crate::provenance::sha256_file;

/// Provenance lock status for a Tier 2 validation dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SourceStatus {
    /// Raw primary benchmark/experimental file is locked on disk with verified SHA256.
    LockedPrimary,
    /// Secondary benchmark summary (e.g. recorded in `docs/VV_PLAN.md`, primary PDF not locked).
    SecondaryBenchmark,
    /// Primary source table is not yet locked on disk; never yields `Validated`.
    PendingPrimarySource,
}

impl SourceStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LockedPrimary => "LOCKED_PRIMARY",
            Self::SecondaryBenchmark => "SECONDARY_BENCHMARK",
            Self::PendingPrimarySource => "PENDING_PRIMARY_SOURCE",
        }
    }
}

/// Scalar benchmark reference entry (e.g. `Nu_avg` at `Ra`, `xr/H` at `Re_H`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalarRef {
    pub param: f64,
    pub quantity: String,
    pub value: f64,
    #[serde(default)]
    pub tolerance_pct: Option<f64>,
    #[serde(default)]
    pub source_location: Option<String>,
}

/// 1D profile benchmark reference entry (e.g. `u(y)`, `v(x)`, `Cf(Re_x)`, `U+(y+)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileRef {
    pub param: f64,
    pub quantity: String,
    pub x_label: String,
    pub y_label: String,
    pub points: Vec<[f64; 2]>,
}

/// Strict schema representation of `validation/datasets/*.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidationDataset {
    pub name: String,
    pub reference_citation: String,
    pub doi_or_url: String,
    pub source_status: SourceStatus,
    #[serde(default)]
    pub source_file: Option<String>,
    pub sha256: Option<String>,
    pub re_or_ra: Value,
    pub quantities: Vec<String>,
    pub license_note: String,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub scalar_refs: Vec<ScalarRef>,
    #[serde(default)]
    pub profiles: Vec<ProfileRef>,
}

impl ValidationDataset {
    /// Load and validate a dataset JSON file against the strict Tier 2 contract.
    pub fn from_json_file(path: &Path) -> Result<Self, CoreError> {
        let bytes = fs::read(path)?;
        let ds: Self = serde_json::from_slice(&bytes)?;
        ds.validate_metadata()?;
        Ok(ds)
    }

    /// Parse and validate a dataset JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self, CoreError> {
        let ds: Self = serde_json::from_str(raw)?;
        ds.validate_metadata()?;
        Ok(ds)
    }

    /// Verify mandatory metadata invariants (non-empty strings, valid 64-hex SHA256 when set).
    pub fn validate_metadata(&self) -> Result<(), CoreError> {
        for (label, val) in [
            ("name", self.name.as_str()),
            ("reference_citation", self.reference_citation.as_str()),
            ("doi_or_url", self.doi_or_url.as_str()),
            ("license_note", self.license_note.as_str()),
        ] {
            if val.trim().is_empty() {
                return Err(CoreError::Validation(format!(
                    "validation dataset field '{label}' cannot be empty"
                )));
            }
        }
        if self.quantities.is_empty() {
            return Err(CoreError::Validation(
                "validation dataset 'quantities' must contain at least one entry".to_owned(),
            ));
        }
        if let Some(hash) = &self.sha256 {
            let valid_hex = hash.len() == 64
                && hash
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
            if !valid_hex {
                return Err(CoreError::Validation(format!(
                    "validation dataset sha256 must be 64 lowercase hex chars, got '{hash}'"
                )));
            }
        }
        if self.source_status == SourceStatus::LockedPrimary
            && (self.source_file.as_deref().unwrap_or("").trim().is_empty()
                || self.sha256.is_none())
        {
            return Err(CoreError::Validation(
                "LOCKED_PRIMARY dataset requires both source_file and sha256".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Compute actual lowercase `SHA256` of `dataset.source_file` relative to `repo_root`, if present.
#[must_use]
pub fn verify_dataset_source_hash(dataset: &ValidationDataset, repo_root: &Path) -> Option<String> {
    let rel = dataset.source_file.as_deref()?.trim();
    if rel.is_empty() {
        return None;
    }
    let full = repo_root.join(rel);
    sha256_file(&full).ok()
}

/// Quantitative comparison metrics between simulated and reference values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ErrorMetrics {
    pub count: usize,
    /// Root-mean-square L2 norm: `sqrt(sum((sim - ref)^2) / n)`.
    pub l2_norm: f64,
    /// Relative RMS L2 error: `l2_norm / sqrt(sum(ref^2) / n)`.
    pub l2_relative: f64,
    /// Infinity norm (maximum absolute error): `max(|sim - ref|)`.
    pub l_inf: f64,
    /// Maximum pointwise percentage error: `max(100 * |sim - ref| / max(|ref|, 1e-15))`.
    pub max_pct_error: f64,
}

/// Honest Tier 2 comparator verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tier2Verdict {
    /// Only possible for locked primary experimental data with matching SHA256 and passing error.
    Validated,
    /// Code-to-code benchmark parity (distinct from experimental validation).
    CodeToCodeParity,
    /// Primary source table is not yet locked on disk.
    UnprovenPendingPrimarySource,
    /// Compared against a secondary benchmark summary (e.g. `docs/VV_PLAN.md`), not primary raw data.
    UnprovenSecondaryBenchmark,
    /// Numerical curve or scalar error exceeds locked acceptance tolerance (honest rejection).
    OutOfTolerance,
    /// `LOCKED_PRIMARY` check failed due to SHA256 mismatch, missing source, `Re_x` mismatch, or excess error.
    Failed,
}

impl Tier2Verdict {
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Validated => "Validated",
            Self::CodeToCodeParity => "CodeToCodeParity (FUN3D SST/SST-V)",
            Self::UnprovenPendingPrimarySource => "Unproven (PENDING_PRIMARY_SOURCE)",
            Self::UnprovenSecondaryBenchmark => "Unproven (SECONDARY_BENCHMARK)",
            Self::OutOfTolerance => "OutOfTolerance",
            Self::Failed => "Failed",
        }
    }
}

impl fmt::Display for Tier2Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_label())
    }
}

/// Result of comparing a single scalar simulation quantity (`Nu_avg`, `xr/H`, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarComparisonResult {
    pub dataset_name: String,
    pub quantity: String,
    pub param: f64,
    pub sim_value: f64,
    pub ref_value: Option<f64>,
    pub abs_error: Option<f64>,
    pub pct_error: Option<f64>,
    pub source_status: SourceStatus,
    pub hash_verified: bool,
    pub verdict: Tier2Verdict,
    pub note: String,
}

/// Result of comparing a 1D simulation profile (`u(y)`, `v(x)`, `Cf(Re_x)`, `U+(y+)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileComparisonResult {
    pub dataset_name: String,
    pub quantity: String,
    pub param: f64,
    pub metrics: Option<ErrorMetrics>,
    pub source_status: SourceStatus,
    pub hash_verified: bool,
    pub verdict: Tier2Verdict,
    pub note: String,
}

/// Compute exact pointwise percentage error `100 * |sim - reference| / max(|reference|, 1e-15)`.
pub fn percent_error(sim: f64, reference: f64) -> Result<f64, CoreError> {
    if !sim.is_finite() || !reference.is_finite() {
        return Err(CoreError::Validation(
            "percent_error requires finite sim and reference values".to_owned(),
        ));
    }
    let denom = reference.abs().max(1e-15);
    Ok(100.0 * (sim - reference).abs() / denom)
}

/// Compute RMS `L2`, relative `L2`, `L_inf`, and max percentage error for matched `(sim, ref)` slices.
pub fn compute_error_metrics(sim: &[f64], reference: &[f64]) -> Result<ErrorMetrics, CoreError> {
    if sim.is_empty() || sim.len() != reference.len() {
        return Err(CoreError::Validation(
            "compute_error_metrics requires non-empty equal-length slices".to_owned(),
        ));
    }
    let mut sum_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let mut l_inf = 0.0_f64;
    let mut max_pct = 0.0_f64;
    for (&s, &r) in sim.iter().zip(reference.iter()) {
        if !s.is_finite() || !r.is_finite() {
            return Err(CoreError::Validation(
                "compute_error_metrics encountered non-finite value".to_owned(),
            ));
        }
        let d = (s - r).abs();
        sum_sq += d * d;
        ref_sq += r * r;
        if d > l_inf {
            l_inf = d;
        }
        let pct = 100.0 * d / r.abs().max(1e-15);
        if pct > max_pct {
            max_pct = pct;
        }
    }
    let n = sim.len() as f64;
    let l2_norm = (sum_sq / n).sqrt();
    let ref_rms = (ref_sq / n).sqrt();
    let l2_relative = if ref_rms > 0.0 {
        l2_norm / ref_rms
    } else {
        l2_norm
    };
    Ok(ErrorMetrics {
        count: sim.len(),
        l2_norm,
        l2_relative,
        l_inf,
        max_pct_error: max_pct,
    })
}

/// Linearly interpolate `sim_pts` (sorted by coordinate) onto each `ref_pt[0]` and compute metrics.
pub fn compare_profile(
    ref_pts: &[[f64; 2]],
    sim_pts: &[[f64; 2]],
) -> Result<ErrorMetrics, CoreError> {
    if ref_pts.is_empty() || sim_pts.len() < 2 {
        return Err(CoreError::Validation(
            "compare_profile requires non-empty reference points and at least 2 simulation points"
                .to_owned(),
        ));
    }
    for &[x, y] in ref_pts.iter().chain(sim_pts.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(CoreError::Validation(
                "compare_profile encountered non-finite coordinate or value".to_owned(),
            ));
        }
    }
    let mut sorted_sim = sim_pts.to_vec();
    sorted_sim.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let x_min = sorted_sim[0][0];
    let x_max = sorted_sim[sorted_sim.len() - 1][0];

    let mut interp_sim = Vec::with_capacity(ref_pts.len());
    let mut ref_vals = Vec::with_capacity(ref_pts.len());
    for &[rx, ry] in ref_pts {
        if rx < x_min - 1e-12 || rx > x_max + 1e-12 {
            return Err(CoreError::Validation(format!(
                "reference coordinate {rx} lies outside simulation range [{x_min}, {x_max}]"
            )));
        }
        let val = interp_linear(&sorted_sim, rx);
        interp_sim.push(val);
        ref_vals.push(ry);
    }
    compute_error_metrics(&interp_sim, &ref_vals)
}

fn interp_linear(sorted: &[[f64; 2]], x: f64) -> f64 {
    if x <= sorted[0][0] {
        return sorted[0][1];
    }
    let last = sorted.len() - 1;
    if x >= sorted[last][0] {
        return sorted[last][1];
    }
    for w in sorted.windows(2) {
        let [x0, y0] = w[0];
        let [x1, y1] = w[1];
        if x >= x0 && x <= x1 {
            let span = x1 - x0;
            if span.abs() <= 1e-15 {
                return 0.5 * (y0 + y1);
            }
            let t = (x - x0) / span;
            return y0 + t * (y1 - y0);
        }
    }
    sorted[last][1]
}

fn hash_matches(dataset: &ValidationDataset, actual_source_sha256: Option<&str>) -> bool {
    match (dataset.sha256.as_deref(), actual_source_sha256) {
        (Some(expected), Some(actual)) => expected.eq_ignore_ascii_case(actual),
        _ => false,
    }
}

/// Compare a scalar simulation result against a dataset while strictly preventing false `Validated`.
#[must_use]
pub fn compare_scalar_entry(
    dataset: &ValidationDataset,
    param: f64,
    quantity: &str,
    sim_value: f64,
    actual_source_sha256: Option<&str>,
) -> ScalarComparisonResult {
    let hash_verified = hash_matches(dataset, actual_source_sha256);
    let matched_ref = dataset
        .scalar_refs
        .iter()
        .find(|r| r.quantity == quantity && (r.param - param).abs() <= 1e-9 * param.abs().max(1.0));

    let (ref_value, abs_error, pct_error, tol_pct) = match matched_ref {
        Some(r) if sim_value.is_finite() && r.value.is_finite() => {
            let abs_e = (sim_value - r.value).abs();
            let pct_e = percent_error(sim_value, r.value).ok();
            (
                Some(r.value),
                Some(abs_e),
                pct_e,
                r.tolerance_pct.unwrap_or(5.0),
            )
        }
        _ => (None, None, None, 5.0),
    };

    let (verdict, note) = match dataset.source_status {
        SourceStatus::PendingPrimarySource => (
            Tier2Verdict::UnprovenPendingPrimarySource,
            "Primary source table is not locked on disk; cannot claim Validated.".to_owned(),
        ),
        SourceStatus::SecondaryBenchmark => {
            let note = match pct_error {
                Some(p) => format!(
                    "Compared against secondary benchmark summary ({}); error={p:.3}% (SHA256 verified={hash_verified}). Primary source not locked.",
                    dataset.source_file.as_deref().unwrap_or("unspecified")
                ),
                None => "No matching secondary reference entry for this parameter.".to_owned(),
            };
            (Tier2Verdict::UnprovenSecondaryBenchmark, note)
        }
        SourceStatus::LockedPrimary => {
            if !hash_verified {
                (
                    Tier2Verdict::Failed,
                    "LOCKED_PRIMARY dataset source_file SHA256 is missing or mismatched."
                        .to_owned(),
                )
            } else if let Some(p) = pct_error {
                if p <= tol_pct {
                    (
                        Tier2Verdict::Validated,
                        format!(
                            "Matched LOCKED_PRIMARY source within {tol_pct:.2}% (err={p:.3}%)."
                        ),
                    )
                } else {
                    (
                        Tier2Verdict::Failed,
                        format!("Exceeded LOCKED_PRIMARY tolerance {tol_pct:.2}% (err={p:.3}%)."),
                    )
                }
            } else {
                (
                    Tier2Verdict::Failed,
                    "No matching LOCKED_PRIMARY reference entry for this parameter.".to_owned(),
                )
            }
        }
    };

    ScalarComparisonResult {
        dataset_name: dataset.name.clone(),
        quantity: quantity.to_owned(),
        param,
        sim_value,
        ref_value,
        abs_error,
        pct_error,
        source_status: dataset.source_status,
        hash_verified,
        verdict,
        note,
    }
}

/// Compare a simulation scalar against a locked **code-to-code** reference (e.g. NASA TMR `FUN3D`),
/// enforcing local `Re_x` alignment (`<= 5%`) and NEVER emitting experimental `Validated`.
#[must_use]
pub fn compare_code_to_code_scalar(
    dataset: &ValidationDataset,
    param: f64,
    quantity: &str,
    sim_value: f64,
    re_x_sim: f64,
    re_x_ref: f64,
    actual_source_sha256: Option<&str>,
) -> ScalarComparisonResult {
    let base = compare_scalar_entry(dataset, param, quantity, sim_value, actual_source_sha256);
    let re_mismatch_pct = if re_x_ref.is_finite() && re_x_ref > 0.0 && re_x_sim.is_finite() {
        100.0 * (re_x_sim - re_x_ref).abs() / re_x_ref
    } else {
        f64::INFINITY
    };
    let (verdict, note) = match dataset.source_status {
        SourceStatus::PendingPrimarySource => (
            Tier2Verdict::UnprovenPendingPrimarySource,
            "Primary code-to-code table not locked on disk.".to_owned(),
        ),
        SourceStatus::SecondaryBenchmark => (
            Tier2Verdict::UnprovenSecondaryBenchmark,
            "Secondary reference only; not a locked primary file.".to_owned(),
        ),
        SourceStatus::LockedPrimary => {
            if !base.hash_verified {
                (
                    Tier2Verdict::Failed,
                    "LOCKED_PRIMARY source SHA256 missing or mismatched.".to_owned(),
                )
            } else if re_mismatch_pct > 5.0 {
                (
                    Tier2Verdict::Failed,
                    format!(
                        "MISALIGNED_REX: Re_x_sim={re_x_sim:.3e} vs Re_x_ref={re_x_ref:.3e} (mismatch={re_mismatch_pct:.2}% > 5.0%)."
                    ),
                )
            } else if base.verdict == Tier2Verdict::Validated {
                (
                    Tier2Verdict::CodeToCodeParity,
                    format!(
                        "Code-to-code parity matched (Re_x mismatch={re_mismatch_pct:.2}%, Cf err={:.2}%). Distinct from experimental validation.",
                        base.pct_error.unwrap_or(0.0)
                    ),
                )
            } else {
                (base.verdict, base.note)
            }
        }
    };
    ScalarComparisonResult {
        verdict,
        note,
        ..base
    }
}

/// Compare a 1D simulation profile against a dataset while strictly preventing false `Validated`.
#[must_use]
pub fn compare_profile_entry(
    dataset: &ValidationDataset,
    param: f64,
    quantity: &str,
    sim_pts: &[[f64; 2]],
    tol_l2_rel: f64,
    actual_source_sha256: Option<&str>,
) -> ProfileComparisonResult {
    let hash_verified = hash_matches(dataset, actual_source_sha256);
    let matched = dataset
        .profiles
        .iter()
        .find(|p| p.quantity == quantity && (p.param - param).abs() <= 1e-9 * param.abs().max(1.0));

    let metrics_res = matched.map(|p| compare_profile(&p.points, sim_pts));
    let (metrics, err_note) = match metrics_res {
        Some(Ok(m)) => (Some(m), None),
        Some(Err(e)) => (None, Some(e.to_string())),
        None => (None, None),
    };

    let (verdict, note) = match dataset.source_status {
        SourceStatus::PendingPrimarySource => (
            Tier2Verdict::UnprovenPendingPrimarySource,
            "Primary profile table is not locked on disk; cannot claim Validated.".to_owned(),
        ),
        SourceStatus::SecondaryBenchmark => (
            Tier2Verdict::UnprovenSecondaryBenchmark,
            match &metrics {
                Some(m) => format!(
                    "Secondary benchmark profile comparison: L2_rel={:.4}, L_inf={:.4e} (primary source not locked).",
                    m.l2_relative, m.l_inf
                ),
                None => err_note.unwrap_or_else(|| "No matching secondary profile entry.".to_owned()),
            },
        ),
        SourceStatus::LockedPrimary => {
            if !hash_verified {
                (
                    Tier2Verdict::Failed,
                    "LOCKED_PRIMARY dataset source_file SHA256 is missing or mismatched.".to_owned(),
                )
            } else if let Some(m) = metrics {
                if m.l2_relative <= tol_l2_rel {
                    (
                        Tier2Verdict::Validated,
                        format!(
                            "Matched LOCKED_PRIMARY profile within L2_rel<={tol_l2_rel:.4} (got {:.4}).",
                            m.l2_relative
                        ),
                    )
                } else {
                    (
                        Tier2Verdict::Failed,
                        format!(
                            "Exceeded LOCKED_PRIMARY L2_rel tolerance {tol_l2_rel:.4} (got {:.4}).",
                            m.l2_relative
                        ),
                    )
                }
            } else {
                (
                    Tier2Verdict::Failed,
                    err_note.unwrap_or_else(|| "No matching LOCKED_PRIMARY profile.".to_owned()),
                )
            }
        }
    };

    ProfileComparisonResult {
        dataset_name: dataset.name.clone(),
        quantity: quantity.to_owned(),
        param,
        metrics,
        source_status: dataset.source_status,
        hash_verified,
        verdict,
        note,
    }
}

/// Classic textbook correlation: Prandtl–Schlichting turbulent flat-plate skin friction
/// `Cf(Re_x) = 0.0592 * Re_x^(-1/5)` (secondary sanity check only, never `LOCKED_PRIMARY`).
#[must_use]
pub fn schlichting_cf_turbulent(re_x: f64) -> Option<f64> {
    if !re_x.is_finite() || re_x <= 0.0 {
        return None;
    }
    Some(0.0592 * re_x.powf(-0.2))
}

/// Classic textbook correlation: White turbulent flat-plate skin friction
/// `Cf(Re_x) = 0.455 / (ln(0.06 * Re_x))^2` (secondary sanity check only, never `LOCKED_PRIMARY`).
#[must_use]
pub fn white_cf_turbulent(re_x: f64) -> Option<f64> {
    if !re_x.is_finite() || re_x <= 1.0 / 0.06 {
        return None;
    }
    let ln_term = (0.06 * re_x).ln();
    if ln_term <= 0.0 {
        return None;
    }
    Some(0.455 / (ln_term * ln_term))
}

/// Standard incompressible turbulent boundary-layer law of the wall (`kappa=0.41, B=5.2`).
/// Secondary analytical sanity reference only (not primary NASA TMR data).
#[must_use]
pub fn log_law_u_plus(y_plus: f64) -> Option<f64> {
    if !y_plus.is_finite() || y_plus <= 0.0 {
        return None;
    }
    if y_plus < 11.0 {
        Some(y_plus)
    } else {
        Some((1.0 / 0.41) * y_plus.ln() + 5.2)
    }
}

/// Parse the raw NASA TMR / TMBWG `Backstep_validation/cf.exp.dat` table and linearly interpolate
/// the experimental reattachment point `x_r/H` where bottom-wall `Cf` crosses zero (`-` to `+`).
pub fn parse_backstep_exp_cf_reattachment(raw: &str) -> Result<f64, CoreError> {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.to_ascii_lowercase().starts_with("variables")
            || trimmed.to_ascii_lowercase().starts_with("zone")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 2 {
            let x = cols[0].parse::<f64>().map_err(|e| {
                CoreError::Validation(format!("invalid x/H in cf.exp.dat line '{trimmed}': {e}"))
            })?;
            let cf = cols[1].parse::<f64>().map_err(|e| {
                CoreError::Validation(format!("invalid Cf in cf.exp.dat line '{trimmed}': {e}"))
            })?;
            if x.is_finite() && cf.is_finite() {
                pts.push((x, cf));
            }
        }
    }
    for w in pts.windows(2) {
        let (x0, c0) = w[0];
        let (x1, c1) = w[1];
        if x0 > 0.0 && c0 < 0.0 && c1 >= 0.0 && (c1 - c0).abs() > 1e-18 {
            return Ok(x0 + (-c0 / (c1 - c0)) * (x1 - x0));
        }
    }
    Err(CoreError::Validation(
        "no negative-to-positive Cf zero crossing found in backstep cf.exp.dat".to_owned(),
    ))
}

/// Parse the finest-grid `FUN3D incompressible SST/SST-V` `Cf` at `x=0.970084071` from raw
/// NASA TMR / TMBWG `FlatPlate_validation/cf_incomp_results_sstv.dat`.
pub fn parse_tmr_flatplate_fun3d_finest_cf(raw: &str) -> Result<f64, CoreError> {
    let mut in_fun3d = false;
    let mut best_n = 0.0_f64;
    let mut best_cf: Option<f64> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        let low = trimmed.to_ascii_lowercase();
        if low.starts_with("zone") {
            in_fun3d = low.contains("fun3d");
            continue;
        }
        if !in_fun3d || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 4 {
            if let (Ok(n_val), Ok(cf_val)) = (cols[0].parse::<f64>(), cols[3].parse::<f64>()) {
                if n_val.is_finite() && cf_val.is_finite() && n_val > best_n {
                    best_n = n_val;
                    best_cf = Some(cf_val);
                }
            }
        }
    }
    best_cf.ok_or_else(|| {
        CoreError::Validation(
            "could not find FUN3D SST/SST-V row in cf_incomp_results_sstv.dat".to_owned(),
        )
    })
}

/// Metrics returned when comparing a simulated 1D curve against reference points within the
/// overlapping X-coordinate range `[x_min, x_max]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CurveOverlapMetrics {
    pub n_points: usize,
    pub x_min: f64,
    pub x_max: f64,
    /// Root-mean-square error (`sqrt(sum((sim - ref)^2) / n)`).
    pub rmse: f64,
    /// Relative L2 RMS error (`rmse / rms(ref)`).
    pub l2_rel: f64,
    /// Infinity norm / maximum absolute pointwise error (`max |sim - ref|`).
    pub l_inf: f64,
    /// Maximum pointwise percentage error relative to `max(|ref|, 1e-15)`.
    pub max_pct_error: f64,
}

/// Interpolate `sim_pts` onto every reference point lying within the overlapping X range of
/// `sim_pts` and compute exact `RMSE` (`L2`), `L2_rel`, `L_inf`, and `max_pct_error`.
pub fn compare_curve_in_overlap(
    ref_pts: &[[f64; 2]],
    sim_pts: &[[f64; 2]],
) -> Result<CurveOverlapMetrics, CoreError> {
    if ref_pts.is_empty() || sim_pts.len() < 2 {
        return Err(CoreError::Validation(
            "compare_curve_in_overlap requires non-empty ref_pts and >= 2 sim_pts".to_owned(),
        ));
    }
    let mut sorted_sim: Vec<[f64; 2]> = sim_pts
        .iter()
        .copied()
        .filter(|&[x, y]| x.is_finite() && y.is_finite())
        .collect();
    if sorted_sim.len() < 2 {
        return Err(CoreError::Validation(
            "compare_curve_in_overlap needs >= 2 finite simulation points".to_owned(),
        ));
    }
    sorted_sim.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let s_min = sorted_sim[0][0];
    let s_max = sorted_sim[sorted_sim.len() - 1][0];

    let mut sim_vals = Vec::new();
    let mut ref_vals = Vec::new();
    let mut ox_min = f64::INFINITY;
    let mut ox_max = f64::NEG_INFINITY;
    for &[rx, ry] in ref_pts {
        if rx.is_finite() && ry.is_finite() && rx >= s_min && rx <= s_max {
            sim_vals.push(interp_linear(&sorted_sim, rx));
            ref_vals.push(ry);
            ox_min = ox_min.min(rx);
            ox_max = ox_max.max(rx);
        }
    }
    if sim_vals.is_empty() {
        return Err(CoreError::Validation(format!(
            "no reference points overlap simulation range [{s_min:.4}, {s_max:.4}]"
        )));
    }
    let m = compute_error_metrics(&sim_vals, &ref_vals)?;
    Ok(CurveOverlapMetrics {
        n_points: m.count,
        x_min: ox_min,
        x_max: ox_max,
        rmse: m.l2_norm,
        l2_rel: m.l2_relative,
        l_inf: m.l_inf,
        max_pct_error: m.max_pct_error,
    })
}

/// Parse the raw Driver & Seegmiller bottom-wall `Cf(x/H)` curve from `Backstep_validation__cf.exp.dat`.
pub fn parse_backstep_exp_cf_curve(raw: &str) -> Result<Vec<[f64; 2]>, CoreError> {
    let mut pts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        let low = trimmed.to_ascii_lowercase();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || low.starts_with("variables")
            || low.starts_with("zone")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 2 {
            let x = cols[0].parse::<f64>().map_err(|e| {
                CoreError::Validation(format!("invalid x/H in cf.exp.dat line '{trimmed}': {e}"))
            })?;
            let cf = cols[1].parse::<f64>().map_err(|e| {
                CoreError::Validation(format!("invalid Cf in cf.exp.dat line '{trimmed}': {e}"))
            })?;
            if x.is_finite() && cf.is_finite() {
                pts.push([x, cf]);
            }
        }
    }
    if pts.is_empty() {
        return Err(CoreError::Validation(
            "no valid Cf points parsed from Backstep_validation__cf.exp.dat".to_owned(),
        ));
    }
    Ok(pts)
}

/// Parse the raw Driver & Seegmiller bottom-wall `Cp(x/H)` curve from `Backstep_validation__cp.expnew.dat`.
/// When `use_orig` is `true`, returns column 3 (`cp_orig`, referenced near `x/H = -4`);
/// otherwise returns column 2 (`cp`, shifted so `Cp = 0` near `x/H = 40`).
pub fn parse_backstep_exp_cp_bottom_curve(
    raw: &str,
    use_orig: bool,
) -> Result<Vec<[f64; 2]>, CoreError> {
    let mut in_bottom = false;
    let mut pts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        let low = trimmed.to_ascii_lowercase();
        if trimmed.is_empty() || trimmed.starts_with('#') || low.starts_with("variables") {
            continue;
        }
        if low.starts_with("zone") {
            in_bottom = low.contains("bottom");
            continue;
        }
        if !in_bottom {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 3 {
            let x = cols[0].parse::<f64>().map_err(|e| {
                CoreError::Validation(format!("invalid x/H in cp.expnew.dat '{trimmed}': {e}"))
            })?;
            let cp_col = if use_orig { cols[2] } else { cols[1] };
            let cp = cp_col.parse::<f64>().map_err(|e| {
                CoreError::Validation(format!("invalid Cp in cp.expnew.dat '{trimmed}': {e}"))
            })?;
            if x.is_finite() && cp.is_finite() {
                pts.push([x, cp]);
            }
        }
    }
    if pts.is_empty() {
        return Err(CoreError::Validation(
            "no bottom-wall Cp points parsed from Backstep_validation__cp.expnew.dat".to_owned(),
        ));
    }
    Ok(pts)
}

/// Parse a named zone `(x, cf)` curve from NASA TMR flat-plate `Cf(x)` raw files
/// (e.g. `"FUN3D"` from `FlatPlate__SST__cf_plate_sstv.dat` or `"theory 1"` from
/// `FlatPlate_validation__cf_as_function_of_x.dat`).
pub fn parse_tmr_flatplate_cf_zone(
    raw: &str,
    zone_substr: &str,
) -> Result<Vec<[f64; 2]>, CoreError> {
    let needle = zone_substr.to_ascii_lowercase();
    let mut in_zone = false;
    let mut pts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        let low = trimmed.to_ascii_lowercase();
        if trimmed.is_empty() || trimmed.starts_with('#') || low.starts_with("variables") {
            continue;
        }
        if low.starts_with("zone") {
            if in_zone && !pts.is_empty() {
                break;
            }
            in_zone = low.contains(&needle);
            continue;
        }
        if !in_zone {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 2 {
            if let (Ok(x), Ok(cf)) = (cols[0].parse::<f64>(), cols[1].parse::<f64>()) {
                if x.is_finite() && cf.is_finite() {
                    pts.push([x, cf]);
                }
            }
        }
    }
    if pts.is_empty() {
        return Err(CoreError::Validation(format!(
            "no Cf(x) points parsed for zone matching '{zone_substr}'"
        )));
    }
    Ok(pts)
}

/// Parse the `(log10(y+), u+)` curve for the `x ≈ 0.97008` station from NASA TMR
/// `FlatPlate__SST__flatplate_u+y+_sstv.dat`.
pub fn parse_tmr_flatplate_uplus_yplus(raw: &str) -> Result<Vec<[f64; 2]>, CoreError> {
    let mut in_zone = false;
    let mut pts = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        let low = trimmed.to_ascii_lowercase();
        if trimmed.is_empty() || trimmed.starts_with('#') || low.starts_with("variables") {
            continue;
        }
        if low.starts_with("zone") {
            if in_zone && !pts.is_empty() {
                break;
            }
            in_zone = low.contains("0.97008");
            continue;
        }
        if !in_zone {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() >= 2 {
            if let (Ok(log_yp), Ok(up)) = (cols[0].parse::<f64>(), cols[1].parse::<f64>()) {
                if log_yp.is_finite() && up.is_finite() {
                    pts.push([log_yp, up]);
                }
            }
        }
    }
    if pts.is_empty() {
        return Err(CoreError::Validation(
            "no U+(log10(y+)) points parsed from x=0.97008 zone in flatplate_u+y+_sstv.dat"
                .to_owned(),
        ));
    }
    Ok(pts)
}
