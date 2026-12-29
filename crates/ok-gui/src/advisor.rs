//! Smart Advisor: one-click solver presets, backend routing rationale, and post-solve checks.

use ok_linalg::{ComputeBackend, ComputeGovernor, RuntimeTelemetry, SolverWorkloadKind};

use crate::i18n::Lang;
use crate::worker::{BackendChoice, CaseChoice, RunOutcome};

/// One-click accuracy/speed preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverPreset {
    Fast,
    Balanced,
    Accurate,
}

/// Recommended `(grid_n, max_iterations, log10_tol)` for a `(case, preset)` pair.
#[must_use]
pub fn preset_values(case: CaseChoice, preset: SolverPreset) -> (usize, usize, f64) {
    match (case, preset) {
        (CaseChoice::Bfs, SolverPreset::Fast) => (10, 600, -3.5),
        (CaseChoice::Bfs, SolverPreset::Balanced) => (18, 1500, -4.0),
        (CaseChoice::Bfs, SolverPreset::Accurate) => (27, 3000, -4.5),

        (CaseChoice::DeVahlDavis, SolverPreset::Fast) => (16, 1200, -4.5),
        (CaseChoice::DeVahlDavis, SolverPreset::Balanced) => (32, 3500, -6.0),
        (CaseChoice::DeVahlDavis, SolverPreset::Accurate) => (48, 6000, -6.5),

        (CaseChoice::Cavity, SolverPreset::Fast) => (16, 1000, -4.5),
        (CaseChoice::Cavity, SolverPreset::Balanced) => (32, 3000, -6.0),
        (CaseChoice::Cavity, SolverPreset::Accurate) => (48, 5000, -6.5),

        (_, SolverPreset::Fast) => (10, 400, -4.5),
        (_, SolverPreset::Balanced) => (20, 1500, -6.0),
        (_, SolverPreset::Accurate) => (36, 3000, -7.0),
    }
}

/// Estimate total cell count for structured preset cases.
#[must_use]
pub fn estimate_cells(case: CaseChoice, grid_n: usize) -> usize {
    match case {
        CaseChoice::Poiseuille2D | CaseChoice::PipeAxisym => 2 * grid_n * grid_n,
        CaseChoice::Cavity | CaseChoice::DeVahlDavis => grid_n * grid_n,
        CaseChoice::Bfs => (grid_n / 2).max(4) * grid_n + 3 * grid_n * 2 * grid_n,
        CaseChoice::CustomFile => 0,
    }
}

/// Explain concisely why the solver selects `CPU (f64, AMG)`, `GPU (Vulkan)`, or `CPU (f64, SST)`
/// using the live calibrated [`ComputeGovernor`] rather than a static cell threshold.
#[must_use]
pub fn backend_explanation_with_governor(
    lang: Lang,
    case: CaseChoice,
    grid_n: usize,
    backend: BackendChoice,
    force_gpu: bool,
    gov: &ComputeGovernor,
) -> String {
    let est = estimate_cells(case, grid_n);
    let workload = if matches!(case, CaseChoice::Bfs) {
        SolverWorkloadKind::TurbulentSst
    } else {
        SolverWorkloadKind::LaminarSimple
    };
    let req = if force_gpu && !matches!(backend, BackendChoice::Cpu) {
        ComputeBackend::Gpu
    } else {
        match backend {
            BackendChoice::Cpu => ComputeBackend::Cpu,
            BackendChoice::Auto | BackendChoice::GpuFirst => ComputeBackend::Auto,
        }
    };
    let dec = gov.decide(req, workload, est.max(64), est.max(64).saturating_mul(2));
    let mem_mb = dec.memory.ram_bytes as f64 / (1024.0 * 1024.0);
    let en = format!(
        "{} | Profile: {} ({}t) | Crossover: {} cells | Est RAM: {:.1} MiB | GPU: {}",
        dec.reason_en,
        dec.profile.label_en(),
        dec.recommended_threads,
        dec.effective_crossover_cells,
        mem_mb,
        gov.cal.hw.gpu_name
    );
    let fa = format!(
        "{} | پروفایل: {} ({} ترد) | سر‌به‌سر: {} سلول | RAM تخمینی: {:.1} MiB",
        dec.reason_fa,
        dec.profile.label_fa(),
        dec.recommended_threads,
        dec.effective_crossover_cells,
        mem_mb
    );
    lang.t_wrap(&en, &fa, 36)
}

/// Format live `iter/s`, `cells/s`, `ETA`, and estimated RAM for the Smart Advisor / Status Bar.
#[must_use]
pub fn format_live_telemetry(lang: Lang, t: &RuntimeTelemetry, _gov: &ComputeGovernor) -> String {
    lang.t(&t.summary_en, &t.summary_fa)
}

/// Explain concisely why the solver selects `CPU (f64, AMG)`, `GPU (Vulkan)`, or `CPU (f64, SST)`.
#[must_use]
pub fn backend_explanation(
    lang: Lang,
    case: CaseChoice,
    grid_n: usize,
    backend: BackendChoice,
    force_gpu: bool,
) -> String {
    let gov = ComputeGovernor::init(None, ok_linalg::PowerProfile::Balanced, false);
    backend_explanation_with_governor(lang, case, grid_n, backend, force_gpu, &gov)
}

/// Produce short, actionable post-solve warnings (never fabricates metrics).
#[must_use]
pub fn post_solve_warnings(lang: Lang, outcome: &RunOutcome, tol: f64) -> Vec<String> {
    let mut out = Vec::new();
    if !outcome.converged {
        out.push(lang.t_wrap(
            "Did not reach target tolerance; try increasing Max Iters or choosing Balanced/Accurate preset.",
            "حل به تلرانس هدف نرسید؛ حداکثر تکرار را بیشتر کنید یا پریست متعادل/دقیق بزنید.",
            34,
        ));
    }
    if outcome.mass_imbalance > 1e-6 {
        out.push(lang.t_wrap(
            &format!(
                "Mass imbalance is elevated ({:.2e}); tighten tolerance.",
                outcome.mass_imbalance
            ),
            &format!(
                "عدم تعادل جرم بالاست ({:.2e})؛ تلرانس را دقیق‌تر کنید.",
                outcome.mass_imbalance
            ),
            34,
        ));
    }
    if tol > 1e-5 {
        out.push(lang.t_wrap(
            "Loose tolerance (> 1e-5): good for preview, tighten to <= 1e-6 for engineering numbers.",
            "تلرانس باز است (> 1e-5)؛ برای نتایج مهندسی <= 1e-6 توصیه می‌شود.",
            34,
        ));
    }
    if let (Some(min_y), Some(max_y)) = (outcome.y_plus_min, outcome.y_plus_max) {
        if max_y > 30.0 {
            out.push(lang.t_wrap(
                &format!("Wall y+ reaches {max_y:.1} (> 30, log-law region active)."),
                &format!(
                    "مقدار y+ دیواره تا {max_y:.1} (> 30) می‌رسد؛ تابع دیواره لگاریتمی فعال است."
                ),
                34,
            ));
        } else if min_y > 5.0 || max_y > 5.0 {
            out.push(lang.t_wrap(
                &format!(
                    "Wall y+ = [{min_y:.1}, {max_y:.1}] overlaps the buffer layer (5-30); refine near wall for sublayer."
                ),
                &format!(
                    "مقدار y+ = [{min_y:.1}, {max_y:.1}] در لایه بافر (5-30) است؛ نزدیک دیواره ریزتر کنید."
                ),
                34,
            ));
        }
    }
    out
}
