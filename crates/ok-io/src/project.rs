//! Clean-Room versioned **`.okproj` v1** unified project file format (zero external dependencies;
//! keeps `Cargo.lock` unchanged at 0 bytes diff).
//!
//! Stores complete student simulation state:
//! - Provenance metadata (`schema_version`, `app_target`, `saved_at`, `checksum_sha256`)
//! - Full case setup (preset / parametric geometry / custom `.msh` or `.json`, `CoordinateSystem`,
//!   fluid properties, `CustomPatchBc` including `Axis` and `HeatFlux`, solver settings)
//! - Optional saved results (residuals history, `Cd`/`Cl` force series, `XY` profiles, `GCI` summary)
//!
//! Opening strictly validates JSON syntax, rejects unknown keys, rejects unsupported versions,
//! verifies `SHA256` integrity over the canonical payload, and rejects non-finite numbers or
//! unphysical fluid parameters with clear bilingual (`EN` / `FA`) error messages.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use ok_core::{sha256_hex, CoreError};
use ok_mesh::CoordinateSystem;

use crate::export::{ReportGciInfo, ResidualPoint};

/// Current `.okproj` schema version.
pub const OKPROJ_SCHEMA_VERSION: &str = "1.0";
/// Application release target stamped into newly saved `.okproj` files.
pub const OKPROJ_APP_TARGET: &str = "v1.0.0-rc1";

/// Fluid properties persisted in `.okproj`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectFluid {
    pub rho: f64,
    pub mu: f64,
    pub cp: f64,
    pub k: f64,
    pub solve_energy: bool,
}

impl Default for ProjectFluid {
    fn default() -> Self {
        Self {
            rho: 1000.0,
            mu: 0.001,
            cp: 4182.0,
            k: 0.6,
            solve_energy: false,
        }
    }
}

/// One patch boundary condition entry persisted in `.okproj` (supports `Axis` and `HeatFlux`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectPatchBc {
    pub patch_name: String,
    /// `"Inlet" | "Outlet" | "Wall" | "Symmetry" | "Axis"`
    pub kind: String,
    pub u: f64,
    pub v: f64,
    pub gauge_pressure: f64,
    pub wall_u: f64,
    /// `"Adiabatic" | "FixedTemp" | "HeatFlux"`
    pub wall_thermal_mode: String,
    pub wall_heat_flux: f64,
    pub temp_k: Option<f64>,
}

/// Solver settings persisted in `.okproj`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectSolverSettings {
    /// `"auto" | "gpu_first" | "cpu"`
    pub backend: String,
    /// `"amg" | "gpu_pcg" | "sgs"`
    pub preconditioner: String,
    pub max_iters: usize,
    pub tol_requested: f64,
    pub dt: Option<f64>,
    pub steps: Option<usize>,
    pub max_threads: usize,
}

impl Default for ProjectSolverSettings {
    fn default() -> Self {
        Self {
            backend: "gpu_first".to_owned(),
            preconditioner: "amg".to_owned(),
            max_iters: 2000,
            tol_requested: 1e-6,
            dt: None,
            steps: None,
            max_threads: 2,
        }
    }
}

/// Case configuration persisted in `.okproj`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectCaseSpec {
    /// `"preset" | "parametric" | "custom_msh" | "custom_json" | "transient_vortex"`
    pub mode: String,
    pub preset_id: Option<String>,
    pub case_name: String,
    pub grid_n: usize,
    pub param: f64,
    pub stretch_beta: f64,
    pub use_wall_stretch: bool,
    pub mesh_path: Option<String>,
    pub parametric_shape: Option<String>,
    pub parametric_params_json: Option<String>,
    pub coord_system: CoordinateSystem,
    pub fluid: ProjectFluid,
    pub patch_bcs: Vec<ProjectPatchBc>,
    pub solver: ProjectSolverSettings,
}

/// One saved analytical `XY` curve inside `.okproj`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectXyCurve {
    pub id: String,
    pub title_en: String,
    pub title_fa: String,
    pub x_label: String,
    pub y_label: String,
    pub points: Vec<[f64; 2]>,
}

/// Optional solved results snapshot persisted in `.okproj`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectResults {
    pub case_name: String,
    pub iterations: usize,
    pub converged: bool,
    pub termination: String,
    pub verification: String,
    pub validation: String,
    pub res_u: f64,
    pub res_v: f64,
    pub res_p: f64,
    pub tol_effective: f64,
    pub mass_imbalance: f64,
    pub backend_used: String,
    pub elapsed_ms: f64,
    pub qoi_summary: String,
    pub y_plus_min: Option<f64>,
    pub y_plus_max: Option<f64>,
    pub residuals: Vec<ResidualPoint>,
    /// Transient force history entries `[t, Cd, Cl]`.
    pub force_series: Vec<[f64; 3]>,
    pub xy_profiles: Vec<ProjectXyCurve>,
    pub gci: Option<ReportGciInfo>,
}

/// Complete versioned `.okproj` v1 document with tamper-evident `SHA256` checksum.
#[derive(Debug, Clone)]
pub struct OkProject {
    pub schema_version: String,
    pub app_target: String,
    pub saved_at: String,
    pub checksum_sha256: String,
    pub case: ProjectCaseSpec,
    pub results: Option<ProjectResults>,
}

impl OkProject {
    /// Construct a new `.okproj` v1 document stamped with current UTC time and valid `SHA256`.
    #[must_use]
    pub fn new(case: ProjectCaseSpec, results: Option<ProjectResults>) -> Self {
        let mut proj = Self {
            schema_version: OKPROJ_SCHEMA_VERSION.to_owned(),
            app_target: OKPROJ_APP_TARGET.to_owned(),
            saved_at: current_utc_iso8601(),
            checksum_sha256: String::new(),
            case,
            results,
        };
        proj.checksum_sha256 = proj.compute_checksum();
        proj
    }

    /// Recompute the deterministic `SHA256` digest over the canonical JSON payload.
    #[must_use]
    pub fn compute_checksum(&self) -> String {
        sha256_hex(self.canonical_payload_json().as_bytes())
    }

    /// Update `checksum_sha256` after modifying fields in memory.
    pub fn seal(&mut self) {
        self.checksum_sha256 = self.compute_checksum();
    }

    /// Serialize the canonical payload covered by `checksum_sha256` (everything except the hash).
    #[must_use]
    pub fn canonical_payload_json(&self) -> String {
        let mut s = String::with_capacity(2048);
        s.push('{');
        push_kv_str(&mut s, "schema_version", &self.schema_version, false);
        push_kv_str(&mut s, "app_target", &self.app_target, true);
        push_kv_str(&mut s, "saved_at", &self.saved_at, true);
        s.push_str(",\"case\":");
        write_case_json(&mut s, &self.case);
        s.push_str(",\"results\":");
        match &self.results {
            Some(r) => write_results_json(&mut s, r),
            None => s.push_str("null"),
        }
        s.push('}');
        s
    }

    /// Validate schema version, physical values, finite numbers, and `SHA256` integrity.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version != OKPROJ_SCHEMA_VERSION {
            return Err(CoreError::Validation(format!(
                "Unsupported .okproj schema_version '{}' (expected '{OKPROJ_SCHEMA_VERSION}') / نسخه فایل پروژه پشتیبانی نمی‌شود: '{}'",
                self.schema_version, self.schema_version
            )));
        }
        if self.checksum_sha256.len() != 64
            || !self.checksum_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(CoreError::Validation(
                "Invalid .okproj checksum_sha256 format / قالب کد بررسی SHA256 فایل پروژه نامعتبر است."
                    .to_owned(),
            ));
        }
        let expected = self.compute_checksum();
        if !expected.eq_ignore_ascii_case(&self.checksum_sha256) {
            return Err(CoreError::Validation(format!(
                "Project SHA256 checksum mismatch (file corrupted or modified): expected {expected}, got {} / عدم تطابق SHA256؛ فایل پروژه دستکاری یا خراب شده است.",
                self.checksum_sha256
            )));
        }
        validate_case(&self.case)?;
        if let Some(res) = &self.results {
            validate_results(res)?;
        }
        Ok(())
    }

    /// Serialize this project as formatted JSON (re-seals `checksum_sha256` before emitting).
    pub fn to_json_string(&self) -> Result<String, CoreError> {
        let mut sealed = self.clone();
        sealed.seal();
        validate_case(&sealed.case)?;
        if let Some(res) = &sealed.results {
            validate_results(res)?;
        }
        let payload = sealed.canonical_payload_json();
        let inner = payload
            .strip_prefix('{')
            .and_then(|t| t.strip_suffix('}'))
            .unwrap_or(&payload);
        let compact = format!(
            "{{\"checksum_sha256\":{},{inner}}}",
            json_quote(&sealed.checksum_sha256)
        );
        Ok(pretty_print_json(&compact))
    }

    /// Strictly parse, schema-validate, and `SHA256`-verify a `.okproj` JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self, CoreError> {
        let val = parse_json(raw).map_err(|e| {
            CoreError::Validation(format!(
                "Corrupt .okproj JSON ({e}) / ساختار JSON فایل پروژه خراب است: {e}"
            ))
        })?;
        let root = expect_obj(&val, "root")?;
        check_allowed_keys(
            root,
            &[
                "schema_version",
                "app_target",
                "saved_at",
                "checksum_sha256",
                "case",
                "results",
            ],
            "root",
        )?;

        let schema_version = req_str(root, "schema_version", "root")?;
        if schema_version != OKPROJ_SCHEMA_VERSION {
            return Err(CoreError::Validation(format!(
                "Unsupported .okproj schema_version '{schema_version}' (expected '{OKPROJ_SCHEMA_VERSION}') / نسخه فایل پروژه پشتیبانی نمی‌شود: '{schema_version}'"
            )));
        }
        let app_target = req_str(root, "app_target", "root")?;
        let saved_at = req_str(root, "saved_at", "root")?;
        let checksum_sha256 = req_str(root, "checksum_sha256", "root")?;
        let case = parse_case(req_val(root, "case", "root")?)?;
        let results = match root.get("results") {
            None | Some(JVal::Null) => None,
            Some(rv) => Some(parse_results(rv)?),
        };

        let proj = Self {
            schema_version,
            app_target,
            saved_at,
            checksum_sha256,
            case,
            results,
        };
        proj.validate()?;
        Ok(proj)
    }

    /// Save `.okproj` to disk (creates parent directories when needed).
    pub fn save_to_file(&self, path: &Path) -> Result<(), CoreError> {
        let content = self.to_json_string()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, content)?;
        Ok(())
    }

    /// Read and strictly verify an `.okproj` file from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            CoreError::Validation(format!(
                "Cannot read .okproj file '{}': {e} / خطا در خواندن فایل پروژه",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }
}

/// Convenience wrapper to save an [`OkProject`] to disk.
pub fn save_okproj(project: &OkProject, path: &Path) -> Result<(), CoreError> {
    project.save_to_file(path)
}

/// Convenience wrapper to load and verify an [`OkProject`] from disk.
pub fn load_okproj(path: &Path) -> Result<OkProject, CoreError> {
    OkProject::load_from_file(path)
}

fn validate_case(case: &ProjectCaseSpec) -> Result<(), CoreError> {
    if !matches!(
        case.mode.as_str(),
        "preset" | "parametric" | "custom_msh" | "custom_json" | "transient_vortex"
    ) {
        return Err(CoreError::Validation(format!(
            "Invalid project mode '{}' / نوع کیس پروژه نامعتبر است",
            case.mode
        )));
    }
    if case.case_name.trim().is_empty() {
        return Err(CoreError::Validation(
            "Project case_name cannot be empty / نام کیس نمی‌تواند خالی باشد".to_owned(),
        ));
    }
    if case.grid_n == 0 || case.grid_n > 512 {
        return Err(CoreError::Validation(format!(
            "Project grid_n={} out of range 1..=512 / اندازه مش نامعتبر است",
            case.grid_n
        )));
    }
    if !case.param.is_finite() || !case.stretch_beta.is_finite() {
        return Err(CoreError::Validation(
            "Non-finite parameter or stretch_beta in project / مقدار غیرمتناهی در پارامترها"
                .to_owned(),
        ));
    }
    if case.stretch_beta < 0.0 || case.stretch_beta > 6.0 {
        return Err(CoreError::Validation(format!(
            "Project stretch_beta={} out of safe range 0.0..=6.0",
            case.stretch_beta
        )));
    }
    let f = &case.fluid;
    if !f.rho.is_finite()
        || f.rho <= 0.0
        || !f.mu.is_finite()
        || f.mu <= 0.0
        || !f.cp.is_finite()
        || f.cp <= 0.0
        || !f.k.is_finite()
        || f.k <= 0.0
    {
        return Err(CoreError::Validation(
            "Fluid properties (rho, mu, cp, k) must be finite and > 0 / خواص سیال باید مثبت و متناهی باشند."
                .to_owned(),
        ));
    }
    for bc in &case.patch_bcs {
        if !matches!(
            bc.kind.as_str(),
            "Inlet" | "Outlet" | "Wall" | "Symmetry" | "Axis"
        ) {
            return Err(CoreError::Validation(format!(
                "Invalid BC kind '{}' on patch '{}' / نوع شرط مرزی نامعتبر است",
                bc.kind, bc.patch_name
            )));
        }
        if !matches!(
            bc.wall_thermal_mode.as_str(),
            "Adiabatic" | "FixedTemp" | "HeatFlux"
        ) {
            return Err(CoreError::Validation(format!(
                "Invalid wall_thermal_mode '{}' on patch '{}'",
                bc.wall_thermal_mode, bc.patch_name
            )));
        }
        if !bc.u.is_finite()
            || !bc.v.is_finite()
            || !bc.gauge_pressure.is_finite()
            || !bc.wall_u.is_finite()
            || !bc.wall_heat_flux.is_finite()
            || bc.temp_k.is_some_and(|t| !t.is_finite() || t <= 0.0)
        {
            return Err(CoreError::Validation(format!(
                "Invalid numeric BC value on patch '{}'",
                bc.patch_name
            )));
        }
    }
    let s = &case.solver;
    if s.max_iters == 0 || !s.tol_requested.is_finite() || s.tol_requested <= 0.0 {
        return Err(CoreError::Validation(
            "Invalid solver max_iters or tol_requested / تنظیمات حلگر نامعتبر است".to_owned(),
        ));
    }
    if s.dt.is_some_and(|d| !d.is_finite() || d <= 0.0) {
        return Err(CoreError::Validation(
            "Invalid transient dt (must be finite and > 0)".to_owned(),
        ));
    }
    Ok(())
}

fn validate_results(r: &ProjectResults) -> Result<(), CoreError> {
    if !r.res_u.is_finite()
        || !r.res_v.is_finite()
        || !r.res_p.is_finite()
        || !r.tol_effective.is_finite()
        || !r.mass_imbalance.is_finite()
        || !r.elapsed_ms.is_finite()
        || r.y_plus_min.is_some_and(|v| !v.is_finite())
        || r.y_plus_max.is_some_and(|v| !v.is_finite())
    {
        return Err(CoreError::Validation(
            "Non-finite scalar in saved project results".to_owned(),
        ));
    }
    for pt in &r.residuals {
        if !pt.res_u.is_finite()
            || !pt.res_v.is_finite()
            || !pt.res_p.is_finite()
            || !pt.res_t.is_finite()
            || !pt.mass_imbalance.is_finite()
        {
            return Err(CoreError::Validation(
                "Non-finite residual point in saved project results".to_owned(),
            ));
        }
    }
    for row in &r.force_series {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::Validation(
                "Non-finite force sample in saved project results".to_owned(),
            ));
        }
    }
    for c in &r.xy_profiles {
        if c.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(CoreError::Validation(format!(
                "Non-finite point in saved XY curve '{}'",
                c.id
            )));
        }
    }
    Ok(())
}

fn current_utc_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    // Howard Hinnant civil-from-days algorithm (public domain)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

// ---------- Canonical Deterministic JSON Serializer ----------

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    if v == 0.0 {
        return "0".to_owned();
    }
    // Round-trip-exact shortest decimal via standard `{:?}` formatting.
    let s = format!("{v:?}");
    if s.ends_with(".0") {
        s.strip_suffix(".0").unwrap_or(&s).to_owned()
    } else {
        s
    }
}

fn push_kv_str(out: &mut String, k: &str, v: &str, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push_str(&json_quote(k));
    out.push(':');
    out.push_str(&json_quote(v));
}

fn push_kv_opt_str(out: &mut String, k: &str, v: Option<&str>, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push_str(&json_quote(k));
    out.push(':');
    match v {
        Some(s) => out.push_str(&json_quote(s)),
        None => out.push_str("null"),
    }
}

fn push_kv_f64(out: &mut String, k: &str, v: f64, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push_str(&json_quote(k));
    out.push(':');
    out.push_str(&fmt_f64(v));
}

fn push_kv_opt_f64(out: &mut String, k: &str, v: Option<f64>, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push_str(&json_quote(k));
    out.push(':');
    match v {
        Some(x) => out.push_str(&fmt_f64(x)),
        None => out.push_str("null"),
    }
}

fn push_kv_usize(out: &mut String, k: &str, v: usize, comma: bool) {
    if comma {
        out.push(',');
    }
    let _ = write!(out, "{}:{v}", json_quote(k));
}

fn push_kv_opt_usize(out: &mut String, k: &str, v: Option<usize>, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push_str(&json_quote(k));
    out.push(':');
    match v {
        Some(x) => {
            let _ = write!(out, "{x}");
        }
        None => out.push_str("null"),
    }
}

fn push_kv_bool(out: &mut String, k: &str, v: bool, comma: bool) {
    if comma {
        out.push(',');
    }
    let _ = write!(
        out,
        "{}:{}",
        json_quote(k),
        if v { "true" } else { "false" }
    );
}

fn write_case_json(out: &mut String, c: &ProjectCaseSpec) {
    out.push('{');
    push_kv_str(out, "mode", &c.mode, false);
    push_kv_opt_str(out, "preset_id", c.preset_id.as_deref(), true);
    push_kv_str(out, "case_name", &c.case_name, true);
    push_kv_usize(out, "grid_n", c.grid_n, true);
    push_kv_f64(out, "param", c.param, true);
    push_kv_f64(out, "stretch_beta", c.stretch_beta, true);
    push_kv_bool(out, "use_wall_stretch", c.use_wall_stretch, true);
    push_kv_opt_str(out, "mesh_path", c.mesh_path.as_deref(), true);
    push_kv_opt_str(out, "parametric_shape", c.parametric_shape.as_deref(), true);
    push_kv_opt_str(
        out,
        "parametric_params_json",
        c.parametric_params_json.as_deref(),
        true,
    );
    let coord = match c.coord_system {
        CoordinateSystem::Planar2D => "Planar2D",
        CoordinateSystem::Axisymmetric2D => "Axisymmetric2D",
    };
    push_kv_str(out, "coord_system", coord, true);
    out.push_str(",\"fluid\":{");
    push_kv_f64(out, "rho", c.fluid.rho, false);
    push_kv_f64(out, "mu", c.fluid.mu, true);
    push_kv_f64(out, "cp", c.fluid.cp, true);
    push_kv_f64(out, "k", c.fluid.k, true);
    push_kv_bool(out, "solve_energy", c.fluid.solve_energy, true);
    out.push('}');
    out.push_str(",\"patch_bcs\":[");
    for (i, bc) in c.patch_bcs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        push_kv_str(out, "patch_name", &bc.patch_name, false);
        push_kv_str(out, "kind", &bc.kind, true);
        push_kv_f64(out, "u", bc.u, true);
        push_kv_f64(out, "v", bc.v, true);
        push_kv_f64(out, "gauge_pressure", bc.gauge_pressure, true);
        push_kv_f64(out, "wall_u", bc.wall_u, true);
        push_kv_str(out, "wall_thermal_mode", &bc.wall_thermal_mode, true);
        push_kv_f64(out, "wall_heat_flux", bc.wall_heat_flux, true);
        push_kv_opt_f64(out, "temp_k", bc.temp_k, true);
        out.push('}');
    }
    out.push(']');
    out.push_str(",\"solver\":{");
    push_kv_str(out, "backend", &c.solver.backend, false);
    push_kv_str(out, "preconditioner", &c.solver.preconditioner, true);
    push_kv_usize(out, "max_iters", c.solver.max_iters, true);
    push_kv_f64(out, "tol_requested", c.solver.tol_requested, true);
    push_kv_opt_f64(out, "dt", c.solver.dt, true);
    push_kv_opt_usize(out, "steps", c.solver.steps, true);
    push_kv_usize(out, "max_threads", c.solver.max_threads, true);
    out.push('}');
    out.push('}');
}

fn write_results_json(out: &mut String, r: &ProjectResults) {
    out.push('{');
    push_kv_str(out, "case_name", &r.case_name, false);
    push_kv_usize(out, "iterations", r.iterations, true);
    push_kv_bool(out, "converged", r.converged, true);
    push_kv_str(out, "termination", &r.termination, true);
    push_kv_str(out, "verification", &r.verification, true);
    push_kv_str(out, "validation", &r.validation, true);
    push_kv_f64(out, "res_u", r.res_u, true);
    push_kv_f64(out, "res_v", r.res_v, true);
    push_kv_f64(out, "res_p", r.res_p, true);
    push_kv_f64(out, "tol_effective", r.tol_effective, true);
    push_kv_f64(out, "mass_imbalance", r.mass_imbalance, true);
    push_kv_str(out, "backend_used", &r.backend_used, true);
    push_kv_f64(out, "elapsed_ms", r.elapsed_ms, true);
    push_kv_str(out, "qoi_summary", &r.qoi_summary, true);
    push_kv_opt_f64(out, "y_plus_min", r.y_plus_min, true);
    push_kv_opt_f64(out, "y_plus_max", r.y_plus_max, true);
    out.push_str(",\"residuals\":[");
    for (i, pt) in r.residuals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "[{},{},{},{},{},{}]",
            pt.iter,
            fmt_f64(pt.res_u),
            fmt_f64(pt.res_v),
            fmt_f64(pt.res_p),
            fmt_f64(pt.res_t),
            fmt_f64(pt.mass_imbalance)
        );
    }
    out.push_str("],\"force_series\":[");
    for (i, row) in r.force_series.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "[{},{},{}]",
            fmt_f64(row[0]),
            fmt_f64(row[1]),
            fmt_f64(row[2])
        );
    }
    out.push_str("],\"xy_profiles\":[");
    for (i, c) in r.xy_profiles.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        push_kv_str(out, "id", &c.id, false);
        push_kv_str(out, "title_en", &c.title_en, true);
        push_kv_str(out, "title_fa", &c.title_fa, true);
        push_kv_str(out, "x_label", &c.x_label, true);
        push_kv_str(out, "y_label", &c.y_label, true);
        out.push_str(",\"points\":[");
        for (j, pt) in c.points.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{},{}]", fmt_f64(pt[0]), fmt_f64(pt[1]));
        }
        out.push_str("]}");
    }
    out.push_str("],\"gci\":");
    match &r.gci {
        Some(g) => {
            out.push('{');
            push_kv_str(out, "case_name", &g.case_name, false);
            push_kv_str(out, "param_label", &g.param_label, true);
            let _ = write!(
                out,
                ",\"grids\":[{},{},{}]",
                g.grids[0], g.grids[1], g.grids[2]
            );
            push_kv_opt_f64(out, "observed_order_p", g.observed_order_p, true);
            push_kv_opt_f64(out, "gci_fine_percent", g.gci_fine_percent, true);
            push_kv_str(out, "json_path", &g.json_path, true);
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

fn pretty_print_json(compact: &str) -> String {
    let mut out = String::with_capacity(compact.len() + compact.len() / 3);
    let mut indent = 0_usize;
    let mut in_str = false;
    let mut esc = false;
    let bytes = compact.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = compact[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
        if in_str {
            out.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                out.push('"');
            }
            '{' | '[' => {
                let next_is_close = i < bytes.len() && matches!(bytes[i], b'}' | b']');
                out.push(ch);
                if !next_is_close {
                    indent += 1;
                    out.push('\n');
                    for _ in 0..indent {
                        out.push_str("  ");
                    }
                }
            }
            '}' | ']' => {
                let prev_is_open = out.ends_with('{') || out.ends_with('[');
                if !prev_is_open {
                    indent = indent.saturating_sub(1);
                    out.push('\n');
                    for _ in 0..indent {
                        out.push_str("  ");
                    }
                }
                out.push(ch);
            }
            ',' => {
                out.push(',');
                out.push('\n');
                for _ in 0..indent {
                    out.push_str("  ");
                }
            }
            ':' => {
                out.push_str(": ");
            }
            other => out.push(other),
        }
    }
    out.push('\n');
    out
}

// ---------- Strict Minimal RFC 8259 JSON Parser (Zero External Deps) ----------

#[derive(Debug, Clone)]
enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(BTreeMap<String, JVal>),
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

fn parse_json(raw: &str) -> Result<JVal, String> {
    let trimmed = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    let mut p = JsonParser {
        src: trimmed.as_bytes(),
        pos: 0,
    };
    let val = p.parse_val(0)?;
    p.skip_ws();
    if p.pos != p.src.len() {
        return Err(format!("trailing bytes at offset {}", p.pos));
    }
    Ok(val)
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_val(&mut self, depth: usize) -> Result<JVal, String> {
        if depth > 64 {
            return Err("nesting depth exceeded".to_owned());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(depth + 1),
            Some(b'[') => self.parse_arr(depth + 1),
            Some(b'"') => Ok(JVal::Str(self.parse_str()?)),
            Some(b't') => self.expect_kw(b"true", JVal::Bool(true)),
            Some(b'f') => self.expect_kw(b"false", JVal::Bool(false)),
            Some(b'n') => self.expect_kw(b"null", JVal::Null),
            Some(b'-' | b'0'..=b'9') => Ok(JVal::Num(self.parse_num()?)),
            Some(b) => Err(format!("unexpected byte 0x{b:02x} at {}", self.pos)),
            None => Err("unexpected EOF".to_owned()),
        }
    }

    fn expect_kw(&mut self, kw: &[u8], val: JVal) -> Result<JVal, String> {
        if self.src[self.pos..].starts_with(kw) {
            self.pos += kw.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Result<JVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JVal::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected string key at {}", self.pos));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_val(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate key '{key}'"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }

    fn parse_arr(&mut self, depth: usize) -> Result<JVal, String> {
        self.pos += 1;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JVal::Arr(arr));
        }
        loop {
            arr.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(arr));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1; // opening quote
        let mut buf = Vec::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => {
                    return String::from_utf8(buf)
                        .map_err(|e| format!("invalid UTF-8 string: {e}"));
                }
                b'\\' => {
                    if self.pos >= self.src.len() {
                        return Err("unterminated escape".to_owned());
                    }
                    let esc = self.src[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => buf.push(b'"'),
                        b'\\' => buf.push(b'\\'),
                        b'/' => buf.push(b'/'),
                        b'b' => buf.push(0x08),
                        b'f' => buf.push(0x0C),
                        b'n' => buf.push(b'\n'),
                        b'r' => buf.push(b'\r'),
                        b't' => buf.push(b'\t'),
                        b'u' => {
                            let cp = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&cp) {
                                if !self.src[self.pos..].starts_with(b"\\u") {
                                    return Err("missing low surrogate".to_owned());
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("invalid low surrogate".to_owned());
                                }
                                let full = 0x10000
                                    + (((u32::from(cp) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                                char::from_u32(full).ok_or("invalid unicode scalar")?
                            } else {
                                char::from_u32(u32::from(cp)).ok_or("invalid unicode scalar")?
                            };
                            let mut enc = [0_u8; 4];
                            buf.extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                        }
                        _ => return Err(format!("invalid escape '\\{}'", esc as char)),
                    }
                }
                c if c < 0x20 => return Err("unescaped control character in string".to_owned()),
                c => buf.push(c),
            }
        }
        Err("unterminated string".to_owned())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("short \\u escape".to_owned());
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| "invalid hex escape".to_owned())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex '{s}'"))
    }

    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|_| "bad number")?;
        let val = s
            .parse::<f64>()
            .map_err(|e| format!("invalid number '{s}': {e}"))?;
        if !val.is_finite() {
            return Err(format!("non-finite number '{s}'"));
        }
        Ok(val)
    }
}

fn expect_obj<'a>(v: &'a JVal, ctx: &str) -> Result<&'a BTreeMap<String, JVal>, CoreError> {
    match v {
        JVal::Obj(m) => Ok(m),
        _ => Err(CoreError::Validation(format!(
            "Expected JSON object for {ctx}"
        ))),
    }
}

fn check_allowed_keys(
    m: &BTreeMap<String, JVal>,
    allowed: &[&str],
    ctx: &str,
) -> Result<(), CoreError> {
    for k in m.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(CoreError::Validation(format!(
                "Unknown key '{k}' in .okproj section '{ctx}' / کلید ناشناخته '{k}'"
            )));
        }
    }
    Ok(())
}

fn req_val<'a>(m: &'a BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<&'a JVal, CoreError> {
    m.get(key)
        .ok_or_else(|| CoreError::Validation(format!("Missing required key '{key}' in {ctx}")))
}

fn req_str(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<String, CoreError> {
    match req_val(m, key, ctx)? {
        JVal::Str(s) => Ok(s.clone()),
        _ => Err(CoreError::Validation(format!(
            "Expected string for '{key}' in {ctx}"
        ))),
    }
}

fn opt_str(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<Option<String>, CoreError> {
    match m.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(JVal::Str(s)) => Ok(Some(s.clone())),
        _ => Err(CoreError::Validation(format!(
            "Expected string or null for '{key}' in {ctx}"
        ))),
    }
}

fn req_f64(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<f64, CoreError> {
    match req_val(m, key, ctx)? {
        JVal::Num(n) if n.is_finite() => Ok(*n),
        _ => Err(CoreError::Validation(format!(
            "Expected finite number for '{key}' in {ctx}"
        ))),
    }
}

fn opt_f64(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<Option<f64>, CoreError> {
    match m.get(key) {
        None | Some(JVal::Null) => Ok(None),
        Some(JVal::Num(n)) if n.is_finite() => Ok(Some(*n)),
        _ => Err(CoreError::Validation(format!(
            "Expected finite number or null for '{key}' in {ctx}"
        ))),
    }
}

fn req_usize(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<usize, CoreError> {
    let v = req_f64(m, key, ctx)?;
    if v < 0.0 || v.fract() != 0.0 {
        return Err(CoreError::Validation(format!(
            "Expected non-negative integer for '{key}' in {ctx}"
        )));
    }
    Ok(v as usize)
}

fn opt_usize(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<Option<usize>, CoreError> {
    match opt_f64(m, key, ctx)? {
        None => Ok(None),
        Some(v) if v >= 0.0 && v.fract() == 0.0 => Ok(Some(v as usize)),
        _ => Err(CoreError::Validation(format!(
            "Expected non-negative integer or null for '{key}' in {ctx}"
        ))),
    }
}

fn req_bool(m: &BTreeMap<String, JVal>, key: &str, ctx: &str) -> Result<bool, CoreError> {
    match req_val(m, key, ctx)? {
        JVal::Bool(b) => Ok(*b),
        _ => Err(CoreError::Validation(format!(
            "Expected boolean for '{key}' in {ctx}"
        ))),
    }
}

fn parse_case(v: &JVal) -> Result<ProjectCaseSpec, CoreError> {
    let m = expect_obj(v, "case")?;
    check_allowed_keys(
        m,
        &[
            "mode",
            "preset_id",
            "case_name",
            "grid_n",
            "param",
            "stretch_beta",
            "use_wall_stretch",
            "mesh_path",
            "parametric_shape",
            "parametric_params_json",
            "coord_system",
            "fluid",
            "patch_bcs",
            "solver",
        ],
        "case",
    )?;
    let coord_s = req_str(m, "coord_system", "case")?;
    let coord_system = match coord_s.as_str() {
        "Planar2D" => CoordinateSystem::Planar2D,
        "Axisymmetric2D" => CoordinateSystem::Axisymmetric2D,
        other => {
            return Err(CoreError::Validation(format!(
                "Invalid coord_system '{other}' in case"
            )));
        }
    };
    let fm = expect_obj(req_val(m, "fluid", "case")?, "case.fluid")?;
    check_allowed_keys(fm, &["rho", "mu", "cp", "k", "solve_energy"], "case.fluid")?;
    let fluid = ProjectFluid {
        rho: req_f64(fm, "rho", "case.fluid")?,
        mu: req_f64(fm, "mu", "case.fluid")?,
        cp: req_f64(fm, "cp", "case.fluid")?,
        k: req_f64(fm, "k", "case.fluid")?,
        solve_energy: req_bool(fm, "solve_energy", "case.fluid")?,
    };
    let bc_arr = match req_val(m, "patch_bcs", "case")? {
        JVal::Arr(a) => a,
        _ => {
            return Err(CoreError::Validation(
                "Expected array for case.patch_bcs".to_owned(),
            ));
        }
    };
    let mut patch_bcs = Vec::with_capacity(bc_arr.len());
    for (idx, bv) in bc_arr.iter().enumerate() {
        let bm = expect_obj(bv, &format!("case.patch_bcs[{idx}]"))?;
        patch_bcs.push(ProjectPatchBc {
            patch_name: req_str(bm, "patch_name", "patch_bc")?,
            kind: req_str(bm, "kind", "patch_bc")?,
            u: req_f64(bm, "u", "patch_bc")?,
            v: req_f64(bm, "v", "patch_bc")?,
            gauge_pressure: req_f64(bm, "gauge_pressure", "patch_bc")?,
            wall_u: req_f64(bm, "wall_u", "patch_bc")?,
            wall_thermal_mode: req_str(bm, "wall_thermal_mode", "patch_bc")?,
            wall_heat_flux: req_f64(bm, "wall_heat_flux", "patch_bc")?,
            temp_k: opt_f64(bm, "temp_k", "patch_bc")?,
        });
    }
    let sm = expect_obj(req_val(m, "solver", "case")?, "case.solver")?;
    let solver = ProjectSolverSettings {
        backend: req_str(sm, "backend", "case.solver")?,
        preconditioner: req_str(sm, "preconditioner", "case.solver")?,
        max_iters: req_usize(sm, "max_iters", "case.solver")?,
        tol_requested: req_f64(sm, "tol_requested", "case.solver")?,
        dt: opt_f64(sm, "dt", "case.solver")?,
        steps: opt_usize(sm, "steps", "case.solver")?,
        max_threads: req_usize(sm, "max_threads", "case.solver")?,
    };
    Ok(ProjectCaseSpec {
        mode: req_str(m, "mode", "case")?,
        preset_id: opt_str(m, "preset_id", "case")?,
        case_name: req_str(m, "case_name", "case")?,
        grid_n: req_usize(m, "grid_n", "case")?,
        param: req_f64(m, "param", "case")?,
        stretch_beta: req_f64(m, "stretch_beta", "case")?,
        use_wall_stretch: req_bool(m, "use_wall_stretch", "case")?,
        mesh_path: opt_str(m, "mesh_path", "case")?,
        parametric_shape: opt_str(m, "parametric_shape", "case")?,
        parametric_params_json: opt_str(m, "parametric_params_json", "case")?,
        coord_system,
        fluid,
        patch_bcs,
        solver,
    })
}

fn parse_results(v: &JVal) -> Result<ProjectResults, CoreError> {
    let m = expect_obj(v, "results")?;
    let res_arr = match req_val(m, "residuals", "results")? {
        JVal::Arr(a) => a,
        _ => {
            return Err(CoreError::Validation(
                "Expected array for results.residuals".to_owned(),
            ));
        }
    };
    let mut residuals = Vec::with_capacity(res_arr.len());
    for item in res_arr {
        let JVal::Arr(row) = item else {
            return Err(CoreError::Validation(
                "Residual entry must be array".to_owned(),
            ));
        };
        if row.len() != 6 {
            return Err(CoreError::Validation(
                "Residual entry must have 6 values".to_owned(),
            ));
        }
        let num = |i: usize| -> Result<f64, CoreError> {
            match &row[i] {
                JVal::Num(n) if n.is_finite() => Ok(*n),
                _ => Err(CoreError::Validation("Invalid residual number".to_owned())),
            }
        };
        residuals.push(ResidualPoint {
            iter: num(0)? as usize,
            res_u: num(1)?,
            res_v: num(2)?,
            res_p: num(3)?,
            res_t: num(4)?,
            mass_imbalance: num(5)?,
        });
    }
    let frc_arr = match req_val(m, "force_series", "results")? {
        JVal::Arr(a) => a,
        _ => {
            return Err(CoreError::Validation(
                "Expected array for results.force_series".to_owned(),
            ));
        }
    };
    let mut force_series = Vec::with_capacity(frc_arr.len());
    for item in frc_arr {
        let JVal::Arr(row) = item else {
            return Err(CoreError::Validation(
                "Force entry must be array".to_owned(),
            ));
        };
        if row.len() != 3 {
            return Err(CoreError::Validation(
                "Force entry must have 3 values".to_owned(),
            ));
        }
        let num = |i: usize| -> Result<f64, CoreError> {
            match &row[i] {
                JVal::Num(n) if n.is_finite() => Ok(*n),
                _ => Err(CoreError::Validation("Invalid force number".to_owned())),
            }
        };
        force_series.push([num(0)?, num(1)?, num(2)?]);
    }
    let xy_arr = match req_val(m, "xy_profiles", "results")? {
        JVal::Arr(a) => a,
        _ => {
            return Err(CoreError::Validation(
                "Expected array for results.xy_profiles".to_owned(),
            ));
        }
    };
    let mut xy_profiles = Vec::with_capacity(xy_arr.len());
    for cv in xy_arr {
        let cm = expect_obj(cv, "results.xy_profiles[]")?;
        let pts_arr = match req_val(cm, "points", "xy_profile")? {
            JVal::Arr(a) => a,
            _ => return Err(CoreError::Validation("XY points must be array".to_owned())),
        };
        let mut points = Vec::with_capacity(pts_arr.len());
        for pv in pts_arr {
            let JVal::Arr(pair) = pv else {
                return Err(CoreError::Validation("XY point must be [x, y]".to_owned()));
            };
            if pair.len() != 2 {
                return Err(CoreError::Validation(
                    "XY point must have length 2".to_owned(),
                ));
            }
            let (JVal::Num(x), JVal::Num(y)) = (&pair[0], &pair[1]) else {
                return Err(CoreError::Validation("XY point must be numeric".to_owned()));
            };
            points.push([*x, *y]);
        }
        xy_profiles.push(ProjectXyCurve {
            id: req_str(cm, "id", "xy_profile")?,
            title_en: req_str(cm, "title_en", "xy_profile")?,
            title_fa: req_str(cm, "title_fa", "xy_profile")?,
            x_label: req_str(cm, "x_label", "xy_profile")?,
            y_label: req_str(cm, "y_label", "xy_profile")?,
            points,
        });
    }
    let gci = match m.get("gci") {
        None | Some(JVal::Null) => None,
        Some(gv) => {
            let gm = expect_obj(gv, "results.gci")?;
            let garr = match req_val(gm, "grids", "gci")? {
                JVal::Arr(a) if a.len() == 3 => a,
                _ => {
                    return Err(CoreError::Validation(
                        "gci.grids must be array of 3 integers".to_owned(),
                    ));
                }
            };
            let gi = |i: usize| -> Result<usize, CoreError> {
                match &garr[i] {
                    JVal::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Ok(*n as usize),
                    _ => Err(CoreError::Validation("Invalid gci grid size".to_owned())),
                }
            };
            Some(ReportGciInfo {
                case_name: req_str(gm, "case_name", "gci")?,
                param_label: req_str(gm, "param_label", "gci")?,
                grids: [gi(0)?, gi(1)?, gi(2)?],
                observed_order_p: opt_f64(gm, "observed_order_p", "gci")?,
                gci_fine_percent: opt_f64(gm, "gci_fine_percent", "gci")?,
                json_path: req_str(gm, "json_path", "gci")?,
            })
        }
    };
    Ok(ProjectResults {
        case_name: req_str(m, "case_name", "results")?,
        iterations: req_usize(m, "iterations", "results")?,
        converged: req_bool(m, "converged", "results")?,
        termination: req_str(m, "termination", "results")?,
        verification: req_str(m, "verification", "results")?,
        validation: req_str(m, "validation", "results")?,
        res_u: req_f64(m, "res_u", "results")?,
        res_v: req_f64(m, "res_v", "results")?,
        res_p: req_f64(m, "res_p", "results")?,
        tol_effective: req_f64(m, "tol_effective", "results")?,
        mass_imbalance: req_f64(m, "mass_imbalance", "results")?,
        backend_used: req_str(m, "backend_used", "results")?,
        elapsed_ms: req_f64(m, "elapsed_ms", "results")?,
        qoi_summary: req_str(m, "qoi_summary", "results")?,
        y_plus_min: opt_f64(m, "y_plus_min", "results")?,
        y_plus_max: opt_f64(m, "y_plus_max", "results")?,
        residuals,
        force_series,
        xy_profiles,
        gci,
    })
}
