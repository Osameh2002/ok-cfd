//! Clean-Room Conjugate Heat Transfer (`ok-cfd cht`) CLI command, JSON/CSV writers,
//! and 100% offline printable HTML `<svg>` report generator.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_core::{find_fluid_material, find_solid_material};
use ok_solver::{
    solve_channel_slab_cht, solve_composite_wall_cht, solve_cylindrical_pipe_cht, ChtPreset,
    ChtResult,
};
use serde_json::json;

const RELEASE_LABEL: &str = "v1.0.0-rc8";

fn render_cht_svg(res: &ChtResult) -> String {
    let w = 640.0_f64;
    let h = 240.0_f64;
    let ml = 62.0_f64;
    let mr = 24.0_f64;
    let mt = 24.0_f64;
    let mb = 40.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    if res.profile.len() < 2 {
        return "<svg width=\"640\" height=\"60\"><text x=\"16\" y=\"34\">No CHT profile</text></svg>".to_owned();
    }
    let xmin = res.profile.first().map_or(0.0, |p| p.coord);
    let xmax = res.profile.last().map_or(1.0, |p| p.coord);
    let dx = (xmax - xmin).max(1e-12);
    let ymin = res
        .profile
        .iter()
        .map(|p| p.temperature_k)
        .fold(f64::INFINITY, f64::min);
    let ymax = res
        .profile
        .iter()
        .map(|p| p.temperature_k)
        .fold(f64::NEG_INFINITY, f64::max);
    let span = (ymax - ymin).max(1e-6);
    let ylo = ymin - 0.06 * span;
    let yhi = ymax + 0.06 * span;
    let yspan = (yhi - ylo).max(1e-6);

    let mut poly = String::new();
    for (i, p) in res.profile.iter().enumerate() {
        let px = ml + ((p.coord - xmin) / dx) * pw;
        let py = mt + (1.0 - (p.temperature_k - ylo) / yspan) * ph;
        if i > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
    }
    let ix = ml + ((res.interface_coord - xmin) / dx).clamp(0.0, 1.0) * pw;
    let shade_w = (ix - ml).max(0.0);
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px"><rect x="{ml}" y="{mt}" width="{shade_w:.1}" height="{ph}" fill="#fee2e2" opacity="0.55"/><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><line x1="{ix:.1}" y1="{mt}" x2="{ix:.1}" y2="{:.1}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/><polyline fill="none" stroke="#0b63ce" stroke-width="2.2" points="{poly}"/><text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="#0f172a">Temperature T across Solid / Interface / Second Region (dashed = interface)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">{}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.1} K</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.1} K</text></svg>"##,
        mt + ph,
        ml + 0.5 * pw,
        h - 10.0,
        res.profile_axis_label,
        ml - 6.0,
        mt + 9.0,
        ml - 6.0,
        mt + ph
    )
}

fn render_cht_html(res: &ChtResult, fa: bool) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش انتقال حرارت مزدوج CHT ({RELEASE_LABEL})"),
            "رسانایی میانگین همساز روی فصل مشترک جامد–سیال؛ خواص مواد از مرجع کتب درسی (SecondaryReference).",
        )
    } else {
        (
            "ltr",
            "en",
            format!("Conjugate Heat Transfer (CHT) Report ({RELEASE_LABEL})"),
            "Monolithic harmonic-mean face conductivity k_f=(dP+dN)/(dP/kP+dN/kN). Material properties: SecondaryReference (Incropera/Cengel).",
        )
    };
    let svg = render_cht_svg(res);
    let r_str = res
        .resistance_k_per_w
        .map_or("—".to_owned(), |v| format!("{v:.6}"));
    let r_err = res
        .resistance_err_pct
        .map_or("—".to_owned(), |v| format!("{v:.4}%"));
    let nu_str = res.nu_avg.map_or("—".to_owned(), |v| format!("{v:.4}"));
    let t_ex = res
        .t_interface_exact_k
        .map_or("—".to_owned(), |v| format!("{v:.4} K"));
    let conv_cls = if res.converged { "ok" } else { "warn" };

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:12.5px}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}.ok{{background:#dcfce7;color:#166534;font-weight:700}}.warn{{background:#fef3c7;color:#92400e;font-weight:700}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Preset: <strong>{}</strong> | Solid: <strong>{}</strong> | Fluid/Ins: <strong>{} / {}</strong> | Cells: <strong>{}</strong></div>
<div class="meta">{note}</div>
<div class="card" dir="ltr">{svg}</div>
<div class="card"><table>
<tr><th>Q_in [W]</th><th>Q_out [W]</th><th>energy_imb</th><th>T_int [K]</th><th>T_int exact</th><th>flux_jump</th><th>dT_solid [K]</th><th>R_th [K/W]</th><th>R_err</th><th>Nu_avg</th><th>conv</th></tr>
<tr><td class="num">{:.4}</td><td class="num">{:.4}</td><td class="num">{:.2e}</td><td class="num">{:.4}</td><td class="num">{t_ex}</td><td class="num">{:.2e}</td><td class="num">{:.4}</td><td class="num">{r_str}</td><td class="num">{r_err}</td><td class="num">{nu_str}</td><td class="{conv_cls}">{}</td></tr>
</table></div><footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        res.preset.as_str(),
        res.solid_id,
        res.fluid_id,
        res.insulation_id.as_deref().unwrap_or("—"),
        res.n_cells,
        res.q_in_w,
        res.q_out_w,
        res.energy_imbalance,
        res.t_interface_k,
        res.flux_jump_rel,
        res.dt_solid_k,
        res.converged
    )
}

pub fn run_cht_command(
    preset_raw: &str,
    fluid_id: &str,
    solid_id: &str,
    insulation_id: &str,
    out_dir: &Path,
) -> ExitCode {
    let preset = match ChtPreset::parse(preset_raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let Some(solid) = find_solid_material(solid_id) else {
        eprintln!("FAILED: unknown solid material id '{solid_id}'");
        return ExitCode::FAILURE;
    };
    let res = match preset {
        ChtPreset::CompositeWall => {
            let Some(ins) = find_solid_material(insulation_id) else {
                eprintln!("FAILED: unknown insulation material id '{insulation_id}'");
                return ExitCode::FAILURE;
            };
            solve_composite_wall_cht(solid, ins)
        }
        ChtPreset::CylindricalPipe => {
            let Some(ins) = find_solid_material(insulation_id) else {
                eprintln!("FAILED: unknown insulation material id '{insulation_id}'");
                return ExitCode::FAILURE;
            };
            solve_cylindrical_pipe_cht(solid, ins)
        }
        ChtPreset::ChannelSlab => {
            let Some(fluid) = find_fluid_material(fluid_id) else {
                eprintln!("FAILED: unknown fluid material id '{fluid_id}'");
                return ExitCode::FAILURE;
            };
            solve_channel_slab_cht(fluid, solid)
        }
    };
    let res = match res {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: CHT solve error: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "CHT_RESULT preset={} solid={} fluid={} ins={} cells={} iters={} conv={} Q_in={:.5} Q_out={:.5} energy_imb={:.2e} T_int={:.4}K dT_solid={:.4}K flux_jump={:.2e} R_err={} Nu={}",
        res.preset.as_str(),
        res.solid_id,
        res.fluid_id,
        res.insulation_id.as_deref().unwrap_or("—"),
        res.n_cells,
        res.iters,
        res.converged,
        res.q_in_w,
        res.q_out_w,
        res.energy_imbalance,
        res.t_interface_k,
        res.dt_solid_k,
        res.flux_jump_rel,
        res.resistance_err_pct.map_or("—".to_owned(), |v| format!("{v:.4}%")),
        res.nu_avg.map_or("—".to_owned(), |v| format!("{v:.4}"))
    );

    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("FAILED: cannot create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }
    let json_p = out_dir.join("cht_summary.json");
    let csv_p = out_dir.join("cht_profile.csv");
    let fa_p = out_dir.join("cht_report_fa.html");
    let en_p = out_dir.join("cht_report_en.html");

    let summary = json!({
        "preset": res.preset.as_str(),
        "fluid_id": res.fluid_id,
        "solid_id": res.solid_id,
        "insulation_id": res.insulation_id,
        "n_cells": res.n_cells,
        "iters": res.iters,
        "converged": res.converged,
        "q_in_w": res.q_in_w,
        "q_out_w": res.q_out_w,
        "energy_imbalance": res.energy_imbalance,
        "t_interface_k": res.t_interface_k,
        "t_interface_exact_k": res.t_interface_exact_k,
        "flux_jump_rel": res.flux_jump_rel,
        "dt_solid_k": res.dt_solid_k,
        "resistance_k_per_w": res.resistance_k_per_w,
        "resistance_err_pct": res.resistance_err_pct,
        "nu_avg": res.nu_avg,
        "source_status": "SecondaryReference"
    });
    let write_res = (|| -> std::io::Result<()> {
        std::fs::write(
            &json_p,
            serde_json::to_string_pretty(&summary).unwrap_or_default(),
        )?;
        let mut cw = BufWriter::new(File::create(&csv_p)?);
        writeln!(cw, "coord,temperature_k,region")?;
        for p in &res.profile {
            let reg = if p.is_solid { "solid" } else { "second_region" };
            writeln!(cw, "{:.8e},{:.8e},{reg}", p.coord, p.temperature_k)?;
        }
        cw.flush()?;
        std::fs::write(&fa_p, render_cht_html(&res, true))?;
        std::fs::write(&en_p, render_cht_html(&res, false))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        eprintln!("FAILED: could not write CHT outputs: {e}");
        return ExitCode::FAILURE;
    }

    println!("CHT_SUMMARY_JSON: {}", json_p.display());
    println!("CHT_PROFILE_CSV: {}", csv_p.display());
    println!("CHT_HTML_FA: {}", fa_p.display());
    println!("CHT_HTML_EN: {}", en_p.display());
    println!("CHT_DONE=PASS");
    ExitCode::SUCCESS
}
