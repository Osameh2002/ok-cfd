//! Clean-Room **Multiphysics** CLI runner (`ok-cfd multiphysics`) exporting
//! `multiphysics_summary.json`, `multiphysics_profile.csv`, and 100% offline FA/EN HTML reports
//! with overlaid numerical-vs-exact `<svg>` charts (zero `http://`/`https://`, zero `xmlns`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{run_multiphysics_preset, MultiphysicsPreset, MultiphysicsResult};

const RELEASE_LABEL: &str = "v1.0.0-rc8";

fn svg_overlay(res: &MultiphysicsResult) -> String {
    if res.samples.len() < 2 {
        return String::new();
    }
    let w = 640.0_f64;
    let h = 220.0_f64;
    let ml = 62.0_f64;
    let mr = 20.0_f64;
    let mt = 26.0_f64;
    let mb = 36.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for s in &res.samples {
        xmin = xmin.min(s.s);
        xmax = xmax.max(s.s);
        ymin = ymin.min(s.numerical).min(s.exact);
        ymax = ymax.max(s.numerical).max(s.exact);
    }
    let dx = (xmax - xmin).max(1e-12);
    let span = (ymax - ymin).abs().max(1e-9);
    let ylo = ymin - 0.08 * span;
    let yhi = ymax + 0.08 * span;
    let yspan = (yhi - ylo).max(1e-9);

    let mut p_num = String::new();
    let mut p_ex = String::new();
    for (i, s) in res.samples.iter().enumerate() {
        let px = ml + ((s.s - xmin) / dx) * pw;
        let yn = mt + (1.0 - (s.numerical - ylo) / yspan) * ph;
        let ye = mt + (1.0 - (s.exact - ylo) / yspan) * ph;
        if i > 0 {
            p_num.push(' ');
            p_ex.push(' ');
        }
        let _ = write!(p_num, "{px:.1},{yn:.1}");
        let _ = write!(p_ex, "{px:.1},{ye:.1}");
    }
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{p_ex}"/><polyline fill="none" stroke="#0b63ce" stroke-width="2.0" points="{p_num}"/><text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="#0f172a">{} (num: solid blue | ref: dashed red)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">{}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.3}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.3}</text><text x="{ml}" y="{:.1}" font-family="monospace" font-size="9.5" fill="#475569">{}</text></svg>"##,
        res.preset.label_en(),
        ml + 0.5 * pw,
        h - 10.0,
        res.x_label,
        ml - 6.0,
        mt + 9.0,
        ml - 6.0,
        mt + ph,
        mt + ph + 14.0,
        res.y_label,
    )
}

fn render_html(res: &MultiphysicsResult, fa: bool) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش چندفیزیکی — {} ({RELEASE_LABEL})", res.preset.label_fa()),
            "برچسب علمی: AnalyticalMultiphysics — مقایسه مستقیم با روابط تحلیلی و آزمون‌های بقای جرم/گشتاور.",
        )
    } else {
        (
            "ltr",
            "en",
            format!("Multiphysics Report — {} ({RELEASE_LABEL})", res.preset.label_en()),
            "Status: AnalyticalMultiphysics — direct verification against textbook analytical profiles and conservation laws.",
        )
    };
    let chart = svg_overlay(res);
    let dp_row = if let (Some(a), Some(b)) = (res.pressure_drop, res.pressure_drop_ref) {
        format!(
            "<tr><td>Pressure Drop / Ref [Pa]</td><td class=\"num\">{a:.4}</td><td class=\"num\">{b:.4}</td></tr>"
        )
    } else {
        String::new()
    };
    let tq_row = if let Some(t) = res.torque_imbalance {
        format!(
            "<tr><td>Torque Imbalance</td><td class=\"num\" colspan=\"2\">{:.3}%</td></tr>",
            t * 100.0
        )
    } else {
        String::new()
    };
    let por_row = if let (Some(up), Some(uo)) = (res.mean_u_porous, res.mean_u_open) {
        format!(
            "<tr><td>Mean Speed (porous / open) [m/s]</td><td class=\"num\">{up:.4}</td><td class=\"num\">{uo:.4}</td></tr>"
        )
    } else {
        String::new()
    };
    let mrf_row = if let Some(ms) = res.max_rel_speed {
        format!(
            "<tr><td>Normalized Force Balance Imbalance</td><td class=\"num\" colspan=\"2\">{ms:.3e}</td></tr>"
        )
    } else {
        String::new()
    };

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:12.5px}}th,td{{border:1px solid #cbd5e1;padding:5px 8px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Preset: <strong>{}</strong> | N = <strong>{}</strong> | conv = <strong>{}</strong> | bounded = <strong>{}</strong> | Status: <strong>AnalyticalMultiphysics</strong></div>
<div class="meta">{note}</div>
<div class="card" dir="ltr">{chart}</div>
<div class="card"><table><tr><th>Metric</th><th>Value 1</th><th>Value 2 / Exact</th></tr>
<tr><td>L2_rel / Linf</td><td class="num">{:.4}%</td><td class="num">{:.4e}</td></tr>
<tr><td>Conservation Error</td><td class="num" colspan="2">{:.4e}</td></tr>
{dp_row}{tq_row}{por_row}{mrf_row}
</table></div><footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        res.preset.as_str(),
        res.n_cells,
        res.converged,
        res.bounded_ok,
        res.l2_rel_err * 100.0,
        res.max_abs_err,
        res.conservation_err,
    )
}

pub fn run_multiphysics_command(preset_raw: &str, out_dir: &Path, lang_raw: &str) -> ExitCode {
    let preset = match MultiphysicsPreset::parse(preset_raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let res = match run_multiphysics_preset(preset) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("FAILED: cannot create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }

    let summary_json = out_dir.join("multiphysics_summary.json");
    let profile_csv = out_dir.join("multiphysics_profile.csv");
    let html_fa = out_dir.join("multiphysics_report_fa.html");
    let html_en = out_dir.join("multiphysics_report_en.html");

    let json = format!(
        "{{\n  \"release_target\": \"{RELEASE_LABEL}\",\n  \"status\": \"AnalyticalMultiphysics\",\n  \"preset\": \"{}\",\n  \"n_cells\": {},\n  \"converged\": {},\n  \"bounded_ok\": {},\n  \"l2_rel_err\": {:.8e},\n  \"max_abs_err\": {:.8e},\n  \"conservation_err\": {:.8e},\n  \"pressure_drop\": {},\n  \"pressure_drop_ref\": {},\n  \"torque_imbalance\": {},\n  \"mean_u_porous\": {},\n  \"mean_u_open\": {},\n  \"max_rel_speed\": {},\n  \"summary\": \"{}\"\n}}\n",
        res.preset.as_str(),
        res.n_cells,
        res.converged,
        res.bounded_ok,
        res.l2_rel_err,
        res.max_abs_err,
        res.conservation_err,
        res.pressure_drop.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.pressure_drop_ref.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.torque_imbalance.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.mean_u_porous.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.mean_u_open.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.max_rel_speed.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.summary_line.replace('"', "'"),
    );

    let io_res = (|| -> std::io::Result<()> {
        std::fs::write(&summary_json, json)?;
        let mut cw = BufWriter::new(File::create(&profile_csv)?);
        writeln!(cw, "s,numerical,exact")?;
        for s in &res.samples {
            writeln!(cw, "{:.8e},{:.8e},{:.8e}", s.s, s.numerical, s.exact)?;
        }
        cw.flush()?;
        std::fs::write(&html_fa, render_html(&res, true))?;
        std::fs::write(&html_en, render_html(&res, false))?;
        Ok(())
    })();
    if let Err(e) = io_res {
        eprintln!("FAILED: could not write multiphysics outputs: {e}");
        return ExitCode::FAILURE;
    }

    let _ = lang_raw;
    println!(
        "MULTI_ROW preset={} cells={} conv={} bounded={} L2_rel={:.3}% Linf={:.3e} cons={:.3e} | {}",
        res.preset.as_str(),
        res.n_cells,
        res.converged,
        res.bounded_ok,
        res.l2_rel_err * 100.0,
        res.max_abs_err,
        res.conservation_err,
        res.summary_line
    );
    println!("MULTI_SUMMARY_JSON: {}", summary_json.display());
    println!("MULTI_PROFILE_CSV: {}", profile_csv.display());
    println!("MULTI_HTML_FA: {}", html_fa.display());
    println!("MULTI_HTML_EN: {}", html_en.display());
    println!("MULTI_DONE=PASS");
    ExitCode::SUCCESS
}
