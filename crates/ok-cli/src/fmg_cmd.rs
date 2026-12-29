//! CLI subcommand `ok-cfd fmg` — Full Multigrid (`FMG`, `N/2 -> N`) coarse-to-fine FVM
//! initialization benchmark vs Cold-Start `SIMPLE + FP32-AMG`.

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{run_fmg_benchmark, FmgCaseKind, FmgConfig};
use serde_json::json;

pub fn run_fmg_command(
    case_raw: &str,
    n: usize,
    re: f64,
    tol: f64,
    out_dir: Option<&Path>,
) -> ExitCode {
    let case = match FmgCaseKind::parse(case_raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut cfg = FmgConfig::new(case, n, re);
    cfg.fine_tol = tol;

    println!(
        "FMG_START case={} fine_n={} coarse_n={} Re={:.1} tol={:.1e}",
        cfg.case.as_str(),
        cfg.fine_n,
        (cfg.fine_n / 2).max(8),
        cfg.reynolds,
        cfg.fine_tol
    );

    let rep = match run_fmg_benchmark(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: FMG benchmark error: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "FMG_RESULT case={} fine={} ({} cells) coarse={} ({} cells) | cold: iters={} ({:.1}ms, conv={}) | FMG: coarse={} ({:.1}ms) + prolong={:.2}ms + fine={} ({:.1}ms) = total {:.1}ms (conv={}) | iter_drop={:.1}% | speedup={:.2}x | L2_parity={:.2e}",
        rep.case.as_str(),
        rep.fine_n,
        rep.fine_cells,
        rep.coarse_n,
        rep.coarse_cells,
        rep.iters_cold,
        rep.time_cold_ms,
        rep.cold_converged,
        rep.iters_coarse,
        rep.time_coarse_ms,
        rep.time_prolong_ms,
        rep.iters_fmg_fine,
        rep.time_fmg_fine_ms,
        rep.time_fmg_total_ms,
        rep.fmg_converged,
        rep.iter_reduction_pct,
        rep.speedup_ratio,
        rep.solution_l2_parity
    );

    if let Some(dir) = out_dir {
        let _ = fs::create_dir_all(dir);
        let p = dir.join("fmg_summary.json");
        let j = json!({
            "release_target": ok_core::PHASE31_RELEASE_TAG,
            "designed_by": ok_core::AUTHOR_CREDIT,
            "case": rep.case.as_str(),
            "fine_n": rep.fine_n,
            "coarse_n": rep.coarse_n,
            "fine_cells": rep.fine_cells,
            "coarse_cells": rep.coarse_cells,
            "reynolds": rep.reynolds,
            "fine_tol": rep.fine_tol,
            "iters_cold": rep.iters_cold,
            "iters_coarse": rep.iters_coarse,
            "iters_fmg_fine": rep.iters_fmg_fine,
            "time_cold_ms": rep.time_cold_ms,
            "time_coarse_ms": rep.time_coarse_ms,
            "time_prolong_ms": rep.time_prolong_ms,
            "time_fmg_fine_ms": rep.time_fmg_fine_ms,
            "time_fmg_total_ms": rep.time_fmg_total_ms,
            "iter_reduction_pct": rep.iter_reduction_pct,
            "speedup_ratio": rep.speedup_ratio,
            "solution_l2_parity": rep.solution_l2_parity,
            "cold_converged": rep.cold_converged,
            "fmg_converged": rep.fmg_converged,
        });
        if let Ok(pretty) = serde_json::to_string_pretty(&j) {
            let _ = fs::write(&p, pretty);
            println!("FMG_JSON: {}", p.display());
        }
    }
    println!("FMG_DONE=PASS");
    ExitCode::SUCCESS
}
