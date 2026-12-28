//! Smart Advisor: one-click solver presets, backend routing rationale, and post-solve checks.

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

/// Explain concisely why the solver selects `CPU (f64, AMG)`, `GPU (Vulkan)`, or `CPU (f64, SST)`.
#[must_use]
pub fn backend_explanation(
    lang: Lang,
    case: CaseChoice,
    grid_n: usize,
    backend: BackendChoice,
    force_gpu: bool,
) -> String {
    if matches!(case, CaseChoice::Bfs) {
        return lang.t_wrap(
            "RANS k-ω SST runs on CPU (f64, SST/AMG) for tight turbulence stability.",
            "مدل توربولانس k-ω SST برای پایداری دقیق روی CPU (f64, SST/AMG) اجرا می‌شود.",
            34,
        );
    }
    let est = estimate_cells(case, grid_n);
    if matches!(backend, BackendChoice::Cpu) {
        return lang.t_wrap(
            "CPU (f64, AMG) explicitly selected; reliable and exact for any mesh size.",
            "اجرای صریح روی CPU (f64, AMG) انتخاب شده؛ دقیق و پایدار برای هر اندازه مش.",
            34,
        );
    }
    if force_gpu {
        return lang.t_wrap(
            "GPU-Resident Jacobi-PCG (f32 VRAM + f64 refinement) forced by user.",
            "اجرای اجباری روی GPU-Resident Jacobi-PCG (حافظه f32 با بازپالایش f64).",
            34,
        );
    }
    if est > 0 && est < 50_000 {
        return lang.t_wrap(
            &format!(
                "Smart routing: ~{est} cells < 50,000 -> CPU (f64, AMG) avoids GPU launch overhead."
            ),
            &format!(
                "انتخاب هوشمند: مش {est} سلولی (کمتر از 50,000) روی CPU (f64, AMG) سریع‌تر است."
            ),
            34,
        );
    }
    lang.t_wrap(
        "Smart routing: >= 50,000 cells -> GPU-Resident (Vulkan) offloads linear sweeps.",
        "انتخاب هوشمند: مش بزرگ (>= 50,000) روی GPU-Resident (Vulkan) اجرا می‌شود.",
        34,
    )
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
