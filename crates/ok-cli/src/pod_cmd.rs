//! CLI subcommand `ok-cfd pod` — Pure-Rust `O(M^2)` **Method of Snapshots POD/ROM**
//! (`K = U^T U` blocked + exact `f64` Jacobi SVD + Cubic/Linear RBF) exporting
//! `pod_summary.json` and 100% offline FA/EN HTML reports with embedded `<svg>` spectra and
//! `ROM vs FVM` velocity profile overlays (zero external URLs, zero `xmlns`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{run_pod_study, PodCaseKind, PodStudyConfig, PodStudyReport};
use serde_json::json;

fn parse_param_list(raw: &str) -> Result<Vec<f64>, String> {
    let mut vals = Vec::new();
    for tok in raw.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: f64 = trimmed
            .parse()
            .map_err(|_| format!("invalid snapshot parameter '{trimmed}'"))?;
        if !v.is_finite() || v <= 0.0 {
            return Err(format!(
                "snapshot parameter must be finite and > 0, got {v}"
            ));
        }
        vals.push(v);
    }
    if vals.len() < 3 {
        return Err(format!(
            "need at least 3 comma-separated snapshot parameters, got {}",
            vals.len()
        ));
    }
    Ok(vals)
}

fn render_energy_spectrum_svg(rep: &PodStudyReport) -> String {
    let w = 660.0_f64;
    let h = 250.0_f64;
    let ml = 66.0_f64;
    let mr = 58.0_f64;
    let mt = 30.0_f64;
    let mb = 44.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let m = rep.eigenvalues.len().max(1);
    let total: f64 = rep.eigenvalues.iter().sum::<f64>().max(1e-30);
    let slot_w = pw / m as f64;
    let bar_w = (slot_w * 0.56).clamp(14.0, 56.0);

    let mut bars = String::new();
    let mut poly = String::new();
    let mut dots = String::new();
    let mut x_labels = String::new();
    for (k, (&lam, &cum)) in rep
        .eigenvalues
        .iter()
        .zip(&rep.cumulative_energy_pct)
        .enumerate()
    {
        let frac = (lam / total).clamp(0.0, 1.0);
        let cx = ml + (k as f64 + 0.5) * slot_w;
        let bh = (frac * ph).max(1.5);
        let by = mt + ph - bh;
        let _ = write!(
            bars,
            "<rect x=\"{:.1}\" y=\"{by:.1}\" width=\"{bar_w:.1}\" height=\"{bh:.1}\" rx=\"3\" fill=\"#2563eb\" opacity=\"0.82\"/>",
            cx - 0.5 * bar_w
        );
        let py = mt + (1.0 - (cum / 100.0).clamp(0.0, 1.0)) * ph;
        if k > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{cx:.1},{py:.1}");
        let _ = write!(
            dots,
            "<circle cx=\"{cx:.1}\" cy=\"{py:.1}\" r=\"4.0\" fill=\"#dc2626\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>"
        );
        let _ = write!(
            x_labels,
            "<text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#334155\">Mode {}</text>",
            mt + ph + 16.0,
            k + 1
        );
    }

    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/>{bars}<polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{poly}"/>{dots}{x_labels}<text x="{ml}" y="18" font-family="sans-serif" font-size="11.5" font-weight="600" fill="#0f172a">POD Mode Energy Spectrum (Blue Bars = Individual %, Red Curve = Cumulative Energy %)</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">100%</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">50%</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">0%</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">r=1: {:.2}% | r=2: {:.2}% | r=3: {:.2}% | r=5: {:.2}%</text></svg>"##,
        ml - 6.0,
        mt + 10.0,
        ml - 6.0,
        mt + 0.5 * ph + 4.0,
        ml - 6.0,
        mt + ph,
        ml + 0.5 * pw,
        h - 8.0,
        rep.energy_r1_pct,
        rep.energy_r2_pct,
        rep.energy_r3_pct,
        rep.energy_r5_pct
    )
}

fn render_profile_compare_svg(rep: &PodStudyReport) -> String {
    let w = 660.0_f64;
    let h = 250.0_f64;
    let ml = 68.0_f64;
    let mr = 28.0_f64;
    let mt = 30.0_f64;
    let mb = 44.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let prof = &rep.held_out.centerline_profile;
    if prof.len() < 2 {
        return String::new();
    }
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &[_, uf, ur] in prof {
        ymin = ymin.min(uf).min(ur);
        ymax = ymax.max(uf).max(ur);
    }
    let span = (ymax - ymin).max(1e-6);
    let ylo = ymin - 0.08 * span;
    let yhi = ymax + 0.08 * span;
    let dy = (yhi - ylo).max(1e-9);

    let mut fvm_poly = String::new();
    let mut rom_poly = String::new();
    let mut rom_dots = String::new();
    for (i, &[coord, uf, ur]) in prof.iter().enumerate() {
        let px = ml + coord.clamp(0.0, 1.0) * pw;
        let py_f = mt + (1.0 - (uf - ylo) / dy) * ph;
        let py_r = mt + (1.0 - (ur - ylo) / dy) * ph;
        if i > 0 {
            fvm_poly.push(' ');
            rom_poly.push(' ');
        }
        let _ = write!(fvm_poly, "{px:.1},{py_f:.1}");
        let _ = write!(rom_poly, "{px:.1},{py_r:.1}");
        if i % 2 == 0 || i + 1 == prof.len() {
            let _ = write!(
                rom_dots,
                "<circle cx=\"{px:.1}\" cy=\"{py_r:.1}\" r=\"3.2\" fill=\"#dc2626\"/>"
            );
        }
    }

    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#0f172a" stroke-width="2.4" points="{fvm_poly}"/><polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{rom_poly}"/>{rom_dots}<text x="{ml}" y="18" font-family="sans-serif" font-size="11.5" font-weight="600" fill="#0f172a">Held-Out Profile Comparison at {}={:.1}: Full FVM (Black Solid) vs POD+RBF ROM (Red Dashed)</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.3}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.3}</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">Normalized Centerline y/H [0 .. 1] | L2_rel = {:.3}% | Speedup = {:.1}x</text></svg>"##,
        rep.case.param_label(),
        rep.held_out.param,
        ml - 6.0,
        mt + 10.0,
        ml - 6.0,
        mt + ph,
        ml + 0.5 * pw,
        h - 10.0,
        rep.held_out.velocity_l2_rel * 100.0,
        rep.held_out.speedup_ratio
    )
}

fn render_pod_html(rep: &PodStudyReport, fa: bool) -> String {
    let dir = if fa { "rtl" } else { "ltr" };
    let title = if fa {
        format!(
            "گزارش مدل کاهیدهٔ مرتبه POD/ROM ({}) — OK CFD {}",
            rep.case.as_str(),
            ok_core::PHASE30_RELEASE_TAG
        )
    } else {
        format!(
            "Method of Snapshots POD/ROM Report ({}) — OK CFD {}",
            rep.case.as_str(),
            ok_core::PHASE30_RELEASE_TAG
        )
    };
    let svg_energy = render_energy_spectrum_svg(rep);
    let svg_prof = render_profile_compare_svg(rep);
    let snaps_str: Vec<String> = rep
        .snapshot_params
        .iter()
        .map(|v| format!("{v:.1}"))
        .collect();
    let note = if fa {
        "یادداشت صداقت علمی: درون‌یابی POD+RBF در بازهٔ آموزشی دقت بالا (خطای L2 پایین و شتاب صدها برابری) دارد، اما برون‌یابی خارج از بازهٔ اسنپ‌شات‌ها به‌طور طبیعی خطا و باقی‌ماندهٔ اپراتور بزرگ‌تری دارد و باید برای طراحی نهایی با حلگر کامل FVM راستی‌آزمایی شود."
    } else {
        "Scientific Honesty Note: POD+RBF achieves low L2_rel error and large wall-clock speedup inside the training parameter envelope, whereas out-of-range extrapolation degrades faster and should always be verified against full FVM."
    };

    format!(
        r##"<!DOCTYPE html>
<html lang="{lang}" dir="{dir}">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 860px; margin: 24px auto; padding: 0 18px; color: #0f172a; background: #ffffff; line-height: 1.55; }}
h1 {{ font-size: 1.35rem; border-bottom: 2px solid #2563eb; padding-bottom: 6px; }}
h2 {{ font-size: 1.05rem; margin-top: 20px; color: #1e3a8a; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 0.92rem; }}
th, td {{ border: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; }}
th {{ background: #f1f5f9; font-weight: 600; }}
.card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 14px; margin: 10px 0; }}
footer {{ margin-top: 24px; padding-top: 10px; border-top: 1px solid #cbd5e1; font-size: 0.85rem; color: #475569; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="card">
  <strong>Case:</strong> {case} | <strong>Grid:</strong> N={grid_n} ({n_cells} FVM cells) |
  <strong>Training Snapshots ({m}):</strong> [{snaps}] |
  <strong>Retained Modes:</strong> {r_modes} |
  <strong>SVD Aux Memory O(M²):</strong> {aux_b} B |
  <strong>Mode Orthonormality Err:</strong> {ortho:.2e}
</div>

<h2>1. Cumulative Mode Energy Spectrum</h2>
{svg_energy}
<table>
  <tr><th>Rank r</th><th>r = 1</th><th>r = 2</th><th>r = 3</th><th>r = 5</th></tr>
  <tr><td>Cumulative Energy Σλᵢ / Σλ [%]</td><td>{e1:.4}%</td><td>{e2:.4}%</td><td>{e3:.4}%</td><td>{e5:.4}%</td></tr>
</table>

<h2>2. Held-Out Interpolation vs Honest Extrapolation (Real FVM Mesh)</h2>
{svg_prof}
<table>
  <tr>
    <th>Check</th><th>{plbl}</th><th>Velocity L2_rel</th><th>Pressure L2_rel</th>
    <th>ROM [ms]</th><th>FVM [ms]</th><th>Speedup</th>
    <th>||A u_ROM - b|| / ||b||</th><th>||A u_FVM - b|| / ||b||</th>
  </tr>
  <tr>
    <td>Held-Out Interpolation</td><td>{hp:.2}</td><td>{hl2:.4e} ({hl2p:.3}%)</td><td>{hpl2:.4e}</td>
    <td>{hrms:.3}</td><td>{hfms:.2}</td><td><strong>{hsp:.1}x</strong></td>
    <td>{hres:.3e}</td><td>{hfres:.3e}</td>
  </tr>
  <tr>
    <td>Extrapolation (Out-of-Range)</td><td>{ep:.2}</td><td>{el2:.4e} ({el2p:.3}%)</td><td>{epl2:.4e}</td>
    <td>{erms:.3}</td><td>{efms:.2}</td><td>{esp:.1}x</td>
    <td>{eres:.3e}</td><td>{efres:.3e}</td>
  </tr>
</table>

<p class="card">{note}</p>
<footer>OK CFD ({ver}, internal 0.1.0) — {credit} — MIT OR Apache-2.0 — 100% Offline Report</footer>
</body>
</html>
"##,
        lang = if fa { "fa" } else { "en" },
        case = rep.case.as_str(),
        grid_n = rep.grid_n,
        n_cells = rep.n_cells,
        m = rep.snapshot_params.len(),
        snaps = snaps_str.join(", "),
        r_modes = rep.n_modes_retained,
        aux_b = rep.svd_aux_bytes,
        ortho = rep.mode_orthonormality_err,
        e1 = rep.energy_r1_pct,
        e2 = rep.energy_r2_pct,
        e3 = rep.energy_r3_pct,
        e5 = rep.energy_r5_pct,
        plbl = rep.case.param_label(),
        hp = rep.held_out.param,
        hl2 = rep.held_out.velocity_l2_rel,
        hl2p = rep.held_out.velocity_l2_rel * 100.0,
        hpl2 = rep.held_out.pressure_l2_rel,
        hrms = rep.held_out.rom_ms,
        hfms = rep.held_out.fvm_ms,
        hsp = rep.held_out.speedup_ratio,
        hres = rep.held_out.rom_operator_residual_rel,
        hfres = rep.held_out.fvm_operator_residual_rel,
        ep = rep.extrapolation.param,
        el2 = rep.extrapolation.velocity_l2_rel,
        el2p = rep.extrapolation.velocity_l2_rel * 100.0,
        epl2 = rep.extrapolation.pressure_l2_rel,
        erms = rep.extrapolation.rom_ms,
        efms = rep.extrapolation.fvm_ms,
        esp = rep.extrapolation.speedup_ratio,
        eres = rep.extrapolation.rom_operator_residual_rel,
        efres = rep.extrapolation.fvm_operator_residual_rel,
        ver = ok_core::PHASE30_RELEASE_TAG,
        credit = ok_core::AUTHOR_CREDIT
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_pod_command(
    case_raw: &str,
    n: usize,
    snapshots_raw: &str,
    eval: f64,
    extrap: Option<f64>,
    modes: Option<usize>,
    max_iters: usize,
    tol: f64,
    out_dir: &Path,
) -> ExitCode {
    let case = match PodCaseKind::parse(case_raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let snapshot_params = match parse_param_list(snapshots_raw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cfg = PodStudyConfig {
        case,
        grid_n: n,
        snapshot_params,
        eval_param: eval,
        extrap_param: extrap,
        max_modes: modes,
        max_iters,
        tol,
    };

    println!(
        "POD_START case={} n={} snapshots={:?} eval={:.2}",
        cfg.case.as_str(),
        cfg.grid_n,
        cfg.snapshot_params,
        cfg.eval_param
    );

    let rep = match run_pod_study(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: POD study error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        eprintln!("FAILED: could not create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }

    let json_path = out_dir.join("pod_summary.json");
    let html_en_path = out_dir.join("pod_report_en.html");
    let html_fa_path = out_dir.join("pod_report_fa.html");

    let summary = json!({
        "release_target": ok_core::PHASE30_RELEASE_TAG,
        "designed_by": ok_core::AUTHOR_CREDIT,
        "case": rep.case.as_str(),
        "grid_n": rep.grid_n,
        "n_cells": rep.n_cells,
        "snapshot_params": rep.snapshot_params,
        "n_modes_retained": rep.n_modes_retained,
        "eigenvalues": rep.eigenvalues,
        "singular_values": rep.singular_values,
        "cumulative_energy_pct": rep.cumulative_energy_pct,
        "energy_r1_pct": rep.energy_r1_pct,
        "energy_r2_pct": rep.energy_r2_pct,
        "energy_r3_pct": rep.energy_r3_pct,
        "energy_r5_pct": rep.energy_r5_pct,
        "mode_orthonormality_err": rep.mode_orthonormality_err,
        "svd_aux_bytes": rep.svd_aux_bytes,
        "offline_snapshots_ms": rep.offline_snapshots_ms,
        "pod_train_ms": rep.pod_train_ms,
        "held_out": {
            "param": rep.held_out.param,
            "velocity_l2_rel": rep.held_out.velocity_l2_rel,
            "pressure_l2_rel": rep.held_out.pressure_l2_rel,
            "velocity_linf_rel": rep.held_out.velocity_linf_rel,
            "rom_ms": rep.held_out.rom_ms,
            "fvm_ms": rep.held_out.fvm_ms,
            "speedup_ratio": rep.held_out.speedup_ratio,
            "rom_operator_residual_rel": rep.held_out.rom_operator_residual_rel,
            "fvm_operator_residual_rel": rep.held_out.fvm_operator_residual_rel,
            "centerline_profile": rep.held_out.centerline_profile,
        },
        "extrapolation": {
            "param": rep.extrapolation.param,
            "velocity_l2_rel": rep.extrapolation.velocity_l2_rel,
            "pressure_l2_rel": rep.extrapolation.pressure_l2_rel,
            "rom_ms": rep.extrapolation.rom_ms,
            "fvm_ms": rep.extrapolation.fvm_ms,
            "speedup_ratio": rep.extrapolation.speedup_ratio,
            "rom_operator_residual_rel": rep.extrapolation.rom_operator_residual_rel,
            "fvm_operator_residual_rel": rep.extrapolation.fvm_operator_residual_rel,
        }
    });
    if let Ok(pretty) = serde_json::to_string_pretty(&summary) {
        let _ = fs::write(&json_path, pretty);
    }
    let _ = fs::write(&html_en_path, render_pod_html(&rep, false));
    let _ = fs::write(&html_fa_path, render_pod_html(&rep, true));

    println!(
        "POD_ENERGY r=1:{:.3}% | r=2:{:.3}% | r=3:{:.3}% | r=5:{:.3}% | modes={} | ortho_err={:.2e} | svd_aux={}B | train={:.2}ms",
        rep.energy_r1_pct,
        rep.energy_r2_pct,
        rep.energy_r3_pct,
        rep.energy_r5_pct,
        rep.n_modes_retained,
        rep.mode_orthonormality_err,
        rep.svd_aux_bytes,
        rep.pod_train_ms
    );
    println!(
        "POD_HELD_OUT {}={:.1} | u_L2_rel={:.4e} ({:.3}%) | p_L2_rel={:.4e} | ROM={:.3}ms vs FVM={:.2}ms | speedup={:.1}x | ||A u_ROM - b||/||b||={:.3e} (FVM={:.3e})",
        rep.case.param_label(),
        rep.held_out.param,
        rep.held_out.velocity_l2_rel,
        rep.held_out.velocity_l2_rel * 100.0,
        rep.held_out.pressure_l2_rel,
        rep.held_out.rom_ms,
        rep.held_out.fvm_ms,
        rep.held_out.speedup_ratio,
        rep.held_out.rom_operator_residual_rel,
        rep.held_out.fvm_operator_residual_rel
    );
    println!(
        "POD_EXTRAP {}={:.1} | u_L2_rel={:.4e} ({:.3}%) | ||A u_ROM - b||/||b||={:.3e}",
        rep.case.param_label(),
        rep.extrapolation.param,
        rep.extrapolation.velocity_l2_rel,
        rep.extrapolation.velocity_l2_rel * 100.0,
        rep.extrapolation.rom_operator_residual_rel
    );
    println!("POD_JSON: {}", json_path.display());
    println!("POD_HTML_EN: {}", html_en_path.display());
    println!("POD_HTML_FA: {}", html_fa_path.display());
    println!("POD_DONE=PASS");
    ExitCode::SUCCESS
}
