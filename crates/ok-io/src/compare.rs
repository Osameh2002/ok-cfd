//! Side-by-side comparison of two `.okproj` or `.json` cases (`Case A` vs `Case B`),
//! computing percentage deltas (`n_cells`, `iters`, `mass_imbalance`, `dP`, `f`, `Nu`, `xr/H`,
//! `max_u`) and generating a 100% offline HTML comparison report with overlaid `<svg>` `XY` curves
//! (zero `http://`/`https://`, zero `xmlns`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use ok_core::{CaseSpec, CoreError};

use crate::export::ReportLang;
use crate::project::{load_okproj, OkProject};

/// Extracted scalar summary for one side of a comparison.
#[derive(Debug, Clone, Default)]
pub struct CompareSide {
    pub label: String,
    pub path: String,
    pub n_cells: Option<f64>,
    pub iters: Option<f64>,
    pub mass_imbalance: Option<f64>,
    pub dp: Option<f64>,
    pub friction_factor: Option<f64>,
    pub nu_avg: Option<f64>,
    pub xr_over_h: Option<f64>,
    pub max_u: Option<f64>,
    pub xy_label: Option<String>,
    pub xy_points: Vec<[f64; 2]>,
}

/// One row of the comparison delta table.
#[derive(Debug, Clone)]
pub struct CompareRow {
    pub metric: &'static str,
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub delta_pct: Option<f64>,
}

/// Complete comparison result for two cases.
#[derive(Debug, Clone)]
pub struct CompareReport {
    pub a: CompareSide,
    pub b: CompareSide,
    pub rows: Vec<CompareRow>,
}

fn parse_qoi_number(summary: &str, keys: &[&str]) -> Option<f64> {
    let lower = summary.to_ascii_lowercase();
    for key in keys {
        if let Some(pos) = lower.find(key) {
            let tail = &summary[pos + key.len()..];
            let trimmed = tail.trim_start_matches([' ', '=', ':']);
            let tok: String = trimmed
                .chars()
                .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
                .collect();
            if let Ok(v) = tok.parse::<f64>() {
                if v.is_finite() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn side_from_okproj(proj: &OkProject, path: &Path) -> CompareSide {
    let mut side = CompareSide {
        label: proj.case.case_name.clone(),
        path: path.display().to_string(),
        n_cells: Some((proj.case.grid_n * proj.case.grid_n) as f64),
        ..Default::default()
    };
    if let Some(res) = &proj.results {
        side.iters = Some(res.iterations as f64);
        side.mass_imbalance = Some(res.mass_imbalance);
        side.dp = parse_qoi_number(&res.qoi_summary, &["dp", "dpdx"]);
        side.friction_factor = parse_qoi_number(&res.qoi_summary, &["f_dev", "f_full", "f="]);
        side.nu_avg = parse_qoi_number(&res.qoi_summary, &["nu_dev", "nu_sim", "nu_avg", "nu="]);
        side.xr_over_h = parse_qoi_number(&res.qoi_summary, &["xr/h", "x_r/h"]);
        side.max_u = parse_qoi_number(&res.qoi_summary, &["max_u", "u_max"]);
        if let Some(curve) = res.xy_profiles.first() {
            side.xy_label = Some(format!("{} ({})", curve.title_en, curve.y_label));
            side.xy_points = curve.points.clone();
            if side.max_u.is_none() {
                side.max_u = curve
                    .points
                    .iter()
                    .map(|p| p[1].abs())
                    .fold(None, |acc: Option<f64>, v| {
                        Some(acc.map_or(v, |m| m.max(v)))
                    });
            }
        }
    }
    side
}

fn load_compare_side(path: &Path) -> Result<CompareSide, CoreError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "okproj" {
        let proj = load_okproj(path)?;
        return Ok(side_from_okproj(&proj, path));
    }
    if ext == "json" {
        let (spec, _) = CaseSpec::from_json_file(path)?;
        return Ok(CompareSide {
            label: spec.case_name,
            path: path.display().to_string(),
            ..Default::default()
        });
    }
    Err(CoreError::Validation(format!(
        "Unsupported comparison file '{}' (expected .okproj or .json)",
        path.display()
    )))
}

fn pct_delta(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    let (va, vb) = (a?, b?);
    let denom = va.abs();
    if denom < 1e-30 {
        return None;
    }
    Some(((vb - va) / denom) * 100.0)
}

/// Load and compare two `.okproj` or `.json` files (`Case A` vs `Case B`).
pub fn compare_case_files(path_a: &Path, path_b: &Path) -> Result<CompareReport, CoreError> {
    let a = load_compare_side(path_a)?;
    let b = load_compare_side(path_b)?;
    let rows = vec![
        CompareRow {
            metric: "n_cells",
            a: a.n_cells,
            b: b.n_cells,
            delta_pct: pct_delta(a.n_cells, b.n_cells),
        },
        CompareRow {
            metric: "iters",
            a: a.iters,
            b: b.iters,
            delta_pct: pct_delta(a.iters, b.iters),
        },
        CompareRow {
            metric: "mass_imbalance",
            a: a.mass_imbalance,
            b: b.mass_imbalance,
            delta_pct: pct_delta(a.mass_imbalance, b.mass_imbalance),
        },
        CompareRow {
            metric: "dP",
            a: a.dp,
            b: b.dp,
            delta_pct: pct_delta(a.dp, b.dp),
        },
        CompareRow {
            metric: "f",
            a: a.friction_factor,
            b: b.friction_factor,
            delta_pct: pct_delta(a.friction_factor, b.friction_factor),
        },
        CompareRow {
            metric: "Nu",
            a: a.nu_avg,
            b: b.nu_avg,
            delta_pct: pct_delta(a.nu_avg, b.nu_avg),
        },
        CompareRow {
            metric: "xr/H",
            a: a.xr_over_h,
            b: b.xr_over_h,
            delta_pct: pct_delta(a.xr_over_h, b.xr_over_h),
        },
        CompareRow {
            metric: "max_u",
            a: a.max_u,
            b: b.max_u,
            delta_pct: pct_delta(a.max_u, b.max_u),
        },
    ];
    Ok(CompareReport { a, b, rows })
}

fn fmt_opt(v: Option<f64>) -> String {
    match v {
        None => "—".to_owned(),
        Some(x) if x.abs() >= 1e-2 && x.abs() < 1e5 => format!("{x:.4}"),
        Some(x) => format!("{x:.3e}"),
    }
}

fn svg_overlay_xy(a: &CompareSide, b: &CompareSide) -> String {
    if a.xy_points.len() < 2 && b.xy_points.len() < 2 {
        return String::new();
    }
    let w = 640.0_f64;
    let h = 220.0_f64;
    let ml = 60.0_f64;
    let mr = 20.0_f64;
    let mt = 26.0_f64;
    let mb = 32.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in a.xy_points.iter().chain(b.xy_points.iter()) {
        if p[0].is_finite() && p[1].is_finite() {
            xmin = xmin.min(p[0]);
            xmax = xmax.max(p[0]);
            ymin = ymin.min(p[1]);
            ymax = ymax.max(p[1]);
        }
    }
    if !xmin.is_finite() {
        return String::new();
    }
    let dx = (xmax - xmin).max(1e-12);
    let dy = (ymax - ymin).max(1e-12);
    let mk = |pts: &[[f64; 2]]| {
        let mut s = String::new();
        for (i, p) in pts.iter().enumerate() {
            let sx = ml + ((p[0] - xmin) / dx) * pw;
            let sy = mt + (1.0 - (p[1] - ymin) / dy) * ph;
            if i > 0 {
                s.push(' ');
            }
            let _ = write!(s, "{sx:.1},{sy:.1}");
        }
        s
    };
    let pa = mk(&a.xy_points);
    let pb = mk(&b.xy_points);
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#0b63ce" stroke-width="2.0" points="{pa}"/><polyline fill="none" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="5,3" points="{pb}"/><text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="#0f172a">XY Overlay (Case A: solid blue | Case B: dashed red)</text></svg>"##
    )
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Render a 100% offline HTML comparison report (zero `http://`/`https://`, zero `xmlns`).
#[must_use]
pub fn render_compare_html(rep: &CompareReport, lang: ReportLang, release_label: &str) -> String {
    let (hlang, dir, title) = match lang {
        ReportLang::Fa => (
            "fa",
            "rtl",
            format!("گزارش مقایسه دو کیس — OK CFD ({release_label})"),
        ),
        ReportLang::En => (
            "en",
            "ltr",
            format!("Case A vs Case B Comparison — OK CFD ({release_label})"),
        ),
    };
    let mut tr = String::new();
    for r in &rep.rows {
        let dp = r.delta_pct.map_or("—".to_owned(), |v| format!("{v:+.2}%"));
        let _ = writeln!(
            tr,
            "<tr><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{dp}</td></tr>",
            r.metric,
            fmt_opt(r.a),
            fmt_opt(r.b),
        );
    }
    let svg = svg_overlay_xy(&rep.a, &rep.b);
    format!(
        r#"<!DOCTYPE html><html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:20px}}table{{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}footer{{margin-top:16px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569}}</style></head>
<body><h1>{title}</h1>
<p><strong>Case A:</strong> {} &nbsp;|&nbsp; <strong>Case B:</strong> {}</p>
<div dir="ltr">{svg}</div>
<table><tr><th>Metric</th><th>Case A</th><th>Case B</th><th>Δ% (B vs A)</th></tr>{tr}</table>
<footer>Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer>
</body></html>"#,
        esc(&rep.a.label),
        esc(&rep.b.label),
    )
}

/// Write `compare_report_fa.html` and `compare_report_en.html` into `out_dir`.
pub fn write_compare_outputs(
    path_a: &Path,
    path_b: &Path,
    out_dir: &Path,
    release_label: &str,
) -> Result<(CompareReport, PathBuf, PathBuf), CoreError> {
    let rep = compare_case_files(path_a, path_b)?;
    std::fs::create_dir_all(out_dir)?;
    let fa_p = out_dir.join("compare_report_fa.html");
    let en_p = out_dir.join("compare_report_en.html");
    std::fs::write(
        &fa_p,
        render_compare_html(&rep, ReportLang::Fa, release_label),
    )?;
    std::fs::write(
        &en_p,
        render_compare_html(&rep, ReportLang::En, release_label),
    )?;
    Ok((rep, fa_p, en_p))
}
