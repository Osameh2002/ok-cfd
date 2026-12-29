//! Clean-Room **One-Click Celik (2008) / Roache GCI** report builder and offline exporter
//! (`gci_auto.json`, `gci_auto.csv`, `gci_report_fa.html`, `gci_report_en.html`).
//!
//! Computes `r_21`, `r_32`, observed order `p`, Richardson extrapolated `phi_ext^21`,
//! `e_a^21 [%]`, `e_ext^21 [%]`, `GCI_fine^21 [%]`, `GCI_coarse^32 [%]`, and the Roache
//! asymptotic-range ratio `AR = GCI_32 / (r_21^p * GCI_21)` (~`1.0`), then renders an
//! offline `<svg>` convergence plot `phi(h)` with horizontal `phi_ext` asymptote and
//! `±GCI_fine` error bar at `h_1` (zero external URLs, zero `xmlns` on `<svg>`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use ok_core::{
    compute_gci_with_dim, ConvergenceType, CoreError, GciInput, SpatialDimension, GCI_SAFETY_FACTOR,
};

/// One executed grid level inside a 3-grid GCI study (`fine`, `medium`, `coarse`).
#[derive(Debug, Clone, PartialEq)]
pub struct GciGridLevel {
    pub label: String,
    pub n_param: usize,
    pub n_cells: usize,
    pub h: f64,
    pub phi: f64,
    pub iterations: usize,
    pub converged: bool,
    pub mass_imbalance: f64,
    pub elapsed_ms: f64,
}

/// Complete ASME V&V 20 / Celik (2008) / Roache GCI report payload.
#[derive(Debug, Clone, PartialEq)]
pub struct GciAutoReport {
    pub release_label: String,
    pub designed_by: String,
    pub case_name: String,
    pub metric_name: String,
    pub metric_unit: String,
    pub analytical_ref: Option<f64>,
    pub domain_measure: f64,
    pub config_sha256: String,
    pub safety_factor: f64,
    pub r21: f64,
    pub r32: f64,
    pub convergence_type: String,
    pub observed_order_p: Option<f64>,
    pub phi_ext_21: Option<f64>,
    pub ea_21_pct: Option<f64>,
    pub e_ext_21_pct: Option<f64>,
    pub gci_fine_21_pct: Option<f64>,
    pub gci_coarse_32_pct: Option<f64>,
    /// Roache asymptotic range check `GCI_32 / (r_21^p * GCI_21)` (ideal ≈ `1.0`).
    pub asymptotic_ratio: Option<f64>,
    pub verdict: String,
    pub levels: [GciGridLevel; 3],
}

/// Paths written by [`write_gci_auto_outputs`].
#[derive(Debug, Clone)]
pub struct GciAutoPaths {
    pub json_path: PathBuf,
    pub csv_path: PathBuf,
    pub html_fa_path: PathBuf,
    pub html_en_path: PathBuf,
}

/// Build a full [`GciAutoReport`] from three executed grids `(fine, medium, coarse)` using the
/// frozen `ok_core::compute_gci_with_dim` implementation plus `GCI_coarse^32` & asymptotic ratio.
#[allow(clippy::too_many_arguments)]
pub fn build_gci_auto_report(
    release_label: &str,
    case_name: &str,
    metric_name: &str,
    metric_unit: &str,
    analytical_ref: Option<f64>,
    domain_measure: f64,
    dim: SpatialDimension,
    config_sha256: &str,
    levels: [GciGridLevel; 3],
) -> Result<GciAutoReport, CoreError> {
    let gci = compute_gci_with_dim(
        &GciInput {
            domain_volume: domain_measure,
            cells_fine: levels[0].n_cells as u64,
            cells_medium: levels[1].n_cells as u64,
            cells_coarse: levels[2].n_cells as u64,
            phi_fine: levels[0].phi,
            phi_medium: levels[1].phi,
            phi_coarse: levels[2].phi,
        },
        dim,
    )?;

    let (gci_coarse_32, asymptotic_ratio) =
        if let (Some(p), Some(g21)) = (gci.observed_order_p, gci.gci_fine_21) {
            let ea_32 = (levels[1].phi - levels[2].phi).abs() / levels[1].phi.abs().max(1e-15);
            let denom_32 = gci.r32.powf(p) - 1.0;
            if denom_32 > 0.0 && denom_32.is_finite() {
                let g32 = GCI_SAFETY_FACTOR * ea_32 / denom_32;
                let r21_p = gci.r21.powf(p);
                let ar = if g21 > 1e-15 && r21_p.is_finite() {
                    Some(g32 / (r21_p * g21))
                } else {
                    None
                };
                (Some(g32), ar)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

    let all_conv = levels.iter().all(|l| l.converged);
    let max_mass = levels
        .iter()
        .map(|l| l.mass_imbalance)
        .fold(0.0_f64, f64::max);
    let verdict = if max_mass > 1e-5 {
        "FAIL_CONSERVATION".to_owned()
    } else if gci.convergence_type == ConvergenceType::Unknown {
        "UNKNOWN_NON_MONOTONIC".to_owned()
    } else if gci.gci_fine_21.is_some_and(|v| v <= 0.05) && all_conv {
        "PASS".to_owned()
    } else {
        "CAUTION".to_owned()
    };

    Ok(GciAutoReport {
        release_label: release_label.to_owned(),
        designed_by: "Osameh Karimi".to_owned(),
        case_name: case_name.to_owned(),
        metric_name: metric_name.to_owned(),
        metric_unit: metric_unit.to_owned(),
        analytical_ref,
        domain_measure,
        config_sha256: config_sha256.to_owned(),
        safety_factor: GCI_SAFETY_FACTOR,
        r21: gci.r21,
        r32: gci.r32,
        convergence_type: format!("{:?}", gci.convergence_type),
        observed_order_p: gci.observed_order_p,
        phi_ext_21: gci.phi_ext_21,
        ea_21_pct: gci.ea_21.map(|v| v * 100.0),
        e_ext_21_pct: gci.e_ext_21.map(|v| v * 100.0),
        gci_fine_21_pct: gci.gci_fine_21.map(|v| v * 100.0),
        gci_coarse_32_pct: gci_coarse_32.map(|v| v * 100.0),
        asymptotic_ratio,
        verdict,
        levels,
    })
}

/// Render an offline `<svg>` plot of `phi(h)` vs representative spacing `h`, with horizontal
/// dashed `phi_ext^21` asymptote, Richardson `h -> 0` dot, and `±GCI_fine` error bar at `h_1`.
#[must_use]
pub fn render_gci_convergence_svg(rep: &GciAutoReport) -> String {
    let w = 660.0_f64;
    let h_svg = 260.0_f64;
    let ml = 76.0_f64;
    let mr = 28.0_f64;
    let mt = 28.0_f64;
    let mb = 44.0_f64;
    let pw = w - ml - mr;
    let ph = h_svg - mt - mb;

    let h_max = rep
        .levels
        .iter()
        .map(|l| l.h)
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let xhi = h_max * 1.12;

    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for l in &rep.levels {
        ymin = ymin.min(l.phi);
        ymax = ymax.max(l.phi);
    }
    if let Some(ext) = rep.phi_ext_21 {
        ymin = ymin.min(ext);
        ymax = ymax.max(ext);
    }
    if let Some(ar) = rep.analytical_ref {
        ymin = ymin.min(ar);
        ymax = ymax.max(ar);
    }
    let gci_half = rep
        .gci_fine_21_pct
        .map_or(0.0, |pct| rep.levels[0].phi.abs() * (pct / 100.0));
    ymin = ymin.min(rep.levels[0].phi - gci_half);
    ymax = ymax.max(rep.levels[0].phi + gci_half);

    let span = (ymax - ymin).abs().max(1e-9);
    let ylo = ymin - 0.14 * span;
    let yhi = ymax + 0.14 * span;
    let dy = (yhi - ylo).max(1e-12);

    let to_xy = |hv: f64, pv: f64| -> (f64, f64) {
        (ml + (hv / xhi) * pw, mt + (1.0 - (pv - ylo) / dy) * ph)
    };

    // Grid points sorted from fine (h1) -> medium (h2) -> coarse (h3)
    let mut poly = String::new();
    if let Some(ext) = rep.phi_ext_21 {
        let (px0, py0) = to_xy(0.0, ext);
        let _ = write!(poly, "{px0:.1},{py0:.1}");
    }
    for (k, l) in rep.levels.iter().enumerate() {
        let (px, py) = to_xy(l.h, l.phi);
        if !poly.is_empty() || k > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
    }

    let mut extras = String::new();
    // Asymptote horizontal dashed line for phi_ext
    if let Some(ext) = rep.phi_ext_21 {
        let (px0, py0) = to_xy(0.0, ext);
        let _ = write!(
            extras,
            "<line x1=\"{ml:.1}\" y1=\"{py0:.1}\" x2=\"{:.1}\" y2=\"{py0:.1}\" stroke=\"#16a34a\" stroke-width=\"1.6\" stroke-dasharray=\"6,3\"/>",
            ml + pw
        );
        let _ = write!(
            extras,
            "<circle cx=\"{px0:.1}\" cy=\"{py0:.1}\" r=\"4.8\" fill=\"#16a34a\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>"
        );
        let _ = write!(
            extras,
            "<text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"9.5\" fill=\"#15803d\">φ_ext={ext:.5}</text>",
            ml + 8.0,
            (py0 - 6.0).max(mt + 12.0)
        );
    }
    // Optional analytical reference dotted line
    if let Some(ar) = rep.analytical_ref {
        let (_, py_a) = to_xy(0.0, ar);
        let _ = write!(
            extras,
            "<line x1=\"{ml:.1}\" y1=\"{py_a:.1}\" x2=\"{:.1}\" y2=\"{py_a:.1}\" stroke=\"#7c3aed\" stroke-width=\"1.3\" stroke-dasharray=\"2,3\"/>",
            ml + pw
        );
    }
    // Vertical ±GCI_fine error bar on fine grid point h1
    if gci_half > 0.0 {
        let (px1, py_hi) = to_xy(rep.levels[0].h, rep.levels[0].phi + gci_half);
        let (_, py_lo) = to_xy(rep.levels[0].h, rep.levels[0].phi - gci_half);
        let _ = write!(
            extras,
            "<line x1=\"{px1:.1}\" y1=\"{py_hi:.1}\" x2=\"{px1:.1}\" y2=\"{py_lo:.1}\" stroke=\"#dc2626\" stroke-width=\"2.2\"/><line x1=\"{:.1}\" y1=\"{py_hi:.1}\" x2=\"{:.1}\" y2=\"{py_hi:.1}\" stroke=\"#dc2626\" stroke-width=\"2.0\"/><line x1=\"{:.1}\" y1=\"{py_lo:.1}\" x2=\"{:.1}\" y2=\"{py_lo:.1}\" stroke=\"#dc2626\" stroke-width=\"2.0\"/>",
            px1 - 6.0,
            px1 + 6.0,
            px1 - 6.0,
            px1 + 6.0
        );
    }

    let mut dots = String::new();
    for l in &rep.levels {
        let (px, py) = to_xy(l.h, l.phi);
        let _ = write!(
            dots,
            "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"4.6\" fill=\"#0b63ce\" stroke=\"#ffffff\" stroke-width=\"1.2\"/><text x=\"{:.1}\" y=\"{:.1}\" font-family=\"monospace\" font-size=\"9\" fill=\"#1e293b\">{} ({:.5})</text>",
            (px + 6.0).min(ml + pw - 84.0),
            (py - 7.0).max(mt + 12.0),
            l.label,
            l.phi
        );
    }

    let p_str = rep
        .observed_order_p
        .map_or("N/A".to_owned(), |v| format!("{v:.3}"));
    let g_str = rep
        .gci_fine_21_pct
        .map_or("N/A".to_owned(), |v| format!("{v:.3}%"));

    format!(
        r##"<svg viewBox="0 0 {w} {h_svg}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/>{extras}<polyline fill="none" stroke="#0b63ce" stroke-width="2.0" points="{poly}"/>{dots}<text x="{ml}" y="17" font-family="sans-serif" font-size="11.5" font-weight="600" fill="#0f172a">Grid Convergence φ(h) — {} ({}) | p={p_str} | GCI_fine={g_str} (red bar = ±GCI)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">Representative grid size h [m] (0 → {xhi:.4e})</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.5}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.5}</text></svg>"##,
        rep.case_name,
        rep.metric_name,
        ml + 0.5 * pw,
        h_svg - 10.0,
        ml - 6.0,
        mt + 10.0,
        ml - 6.0,
        mt + ph
    )
}

/// Render 100% offline FA or EN HTML report for a 3-grid Celik (2008) / Roache GCI study.
#[must_use]
pub fn render_gci_auto_html(rep: &GciAutoReport, fa: bool) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!(
                "گزارش همگرایی مش GCI (Celik 2008 / Roache) — {} ({})",
                rep.case_name, rep.release_label
            ),
            "تحلیل خودکار ۳ مش متوالی با ضریب ایمنی F_s = 1.25، برون‌یابی ریچاردسون و نسبت محدوده مجانبی GCI_32 / (r_21^p · GCI_21).",
        )
    } else {
        (
            "ltr",
            "en",
            format!(
                "Automated 3-Grid GCI Report (Celik 2008 / Roache) — {} ({})",
                rep.case_name, rep.release_label
            ),
            "Automated 3-grid convergence study with safety factor F_s = 1.25, Richardson extrapolation φ_ext^21, and Roache asymptotic ratio GCI_32 / (r_21^p · GCI_21).",
        )
    };
    let svg = render_gci_convergence_svg(rep);
    let fmt_opt =
        |v: Option<f64>, suf: &str| v.map_or_else(|| "—".to_owned(), |x| format!("{x:.5}{suf}"));

    let mut level_rows = String::new();
    for l in &rep.levels {
        let _ = writeln!(
            level_rows,
            "<tr><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{:.6e}</td><td class=\"num\">{:.6}</td><td class=\"num\">{}</td><td>{}</td><td class=\"num\">{:.2e}</td><td class=\"num\">{:.1}</td></tr>",
            l.label,
            l.n_param,
            l.n_cells,
            l.h,
            l.phi,
            l.iterations,
            l.converged,
            l.mass_imbalance,
            l.elapsed_ms
        );
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:12.5px}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}.ok{{background:#dcfce7;color:#166534;font-weight:700}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Case: <strong>{}</strong> | QoI: <strong>{} [{}]</strong> | Type: <strong>{}</strong> | Verdict: <strong class="ok">{}</strong> | SHA256: <span class="num">{}</span></div>
<div class="meta">{note}</div>
<div class="card" dir="ltr">{svg}</div>
<div class="card"><table>
<tr><th>r_21</th><th>r_32</th><th>Order p</th><th>φ_ext^21</th><th>e_a^21</th><th>e_ext^21</th><th>GCI_fine^21</th><th>GCI_coarse^32</th><th>Asymptotic Ratio</th></tr>
<tr><td class="num">{:.4}</td><td class="num">{:.4}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{}</td></tr>
</table></div>
<div class="card"><table>
<tr><th>Grid</th><th>N</th><th>Cells</th><th>h [m]</th><th>φ</th><th>Iters</th><th>Conv</th><th>Mass Imb</th><th>Time [ms]</th></tr>
{level_rows}
</table></div><footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        rep.case_name,
        rep.metric_name,
        rep.metric_unit,
        rep.convergence_type,
        rep.verdict,
        &rep.config_sha256[..16.min(rep.config_sha256.len())],
        rep.r21,
        rep.r32,
        fmt_opt(rep.observed_order_p, ""),
        fmt_opt(rep.phi_ext_21, ""),
        fmt_opt(rep.ea_21_pct, "%"),
        fmt_opt(rep.e_ext_21_pct, "%"),
        fmt_opt(rep.gci_fine_21_pct, "%"),
        fmt_opt(rep.gci_coarse_32_pct, "%"),
        fmt_opt(rep.asymptotic_ratio, "")
    )
}

fn json_opt(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.10e}"),
        _ => "null".to_owned(),
    }
}

/// Format deterministic, dependency-free JSON for [`GciAutoReport`].
#[must_use]
pub fn render_gci_auto_json(rep: &GciAutoReport) -> String {
    let mut lvls = String::new();
    for (i, l) in rep.levels.iter().enumerate() {
        if i > 0 {
            lvls.push_str(",\n");
        }
        let _ = write!(
            lvls,
            "    {{\"label\": \"{}\", \"n_param\": {}, \"n_cells\": {}, \"h\": {:.10e}, \"phi\": {:.10e}, \"iterations\": {}, \"converged\": {}, \"mass_imbalance\": {:.6e}, \"elapsed_ms\": {:.2}}}",
            l.label, l.n_param, l.n_cells, l.h, l.phi, l.iterations, l.converged, l.mass_imbalance, l.elapsed_ms
        );
    }
    format!(
        "{{\n  \"release_label\": \"{}\",\n  \"designed_by\": \"{}\",\n  \"case_name\": \"{}\",\n  \"metric_name\": \"{}\",\n  \"metric_unit\": \"{}\",\n  \"analytical_ref\": {},\n  \"domain_measure\": {:.10e},\n  \"config_sha256\": \"{}\",\n  \"safety_factor\": {:.4},\n  \"r21\": {:.8},\n  \"r32\": {:.8},\n  \"convergence_type\": \"{}\",\n  \"observed_order_p\": {},\n  \"phi_ext_21\": {},\n  \"ea_21_pct\": {},\n  \"e_ext_21_pct\": {},\n  \"gci_fine_21_pct\": {},\n  \"gci_coarse_32_pct\": {},\n  \"asymptotic_ratio\": {},\n  \"verdict\": \"{}\",\n  \"levels\": [\n{lvls}\n  ]\n}}\n",
        rep.release_label,
        rep.designed_by,
        rep.case_name,
        rep.metric_name,
        rep.metric_unit,
        json_opt(rep.analytical_ref),
        rep.domain_measure,
        rep.config_sha256,
        rep.safety_factor,
        rep.r21,
        rep.r32,
        rep.convergence_type,
        json_opt(rep.observed_order_p),
        json_opt(rep.phi_ext_21),
        json_opt(rep.ea_21_pct),
        json_opt(rep.e_ext_21_pct),
        json_opt(rep.gci_fine_21_pct),
        json_opt(rep.gci_coarse_32_pct),
        json_opt(rep.asymptotic_ratio),
        rep.verdict
    )
}

/// Write `gci_auto.json`, `gci_auto.csv`, `gci_report_fa.html`, and `gci_report_en.html`.
pub fn write_gci_auto_outputs(
    rep: &GciAutoReport,
    out_dir: &Path,
) -> Result<GciAutoPaths, CoreError> {
    std::fs::create_dir_all(out_dir)?;
    let json_path = out_dir.join("gci_auto.json");
    let csv_path = out_dir.join("gci_auto.csv");
    let html_fa_path = out_dir.join("gci_report_fa.html");
    let html_en_path = out_dir.join("gci_report_en.html");

    std::fs::write(&json_path, render_gci_auto_json(rep))?;

    {
        let mut w = BufWriter::new(File::create(&csv_path)?);
        writeln!(
            w,
            "grid,n_param,n_cells,h,phi,iterations,converged,mass_imbalance,elapsed_ms"
        )?;
        for l in &rep.levels {
            writeln!(
                w,
                "{},{},{},{:.8e},{:.8e},{},{},{:.3e},{:.2}",
                l.label,
                l.n_param,
                l.n_cells,
                l.h,
                l.phi,
                l.iterations,
                l.converged,
                l.mass_imbalance,
                l.elapsed_ms
            )?;
        }
        writeln!(
            w,
            "# summary: case={},metric={},r21={:.6},r32={:.6},p={},phi_ext_21={},ea_21_pct={},gci_fine_21_pct={},gci_coarse_32_pct={},asymptotic_ratio={}",
            rep.case_name,
            rep.metric_name,
            rep.r21,
            rep.r32,
            rep.observed_order_p.map_or("NA".to_owned(), |v| format!("{v:.6}")),
            rep.phi_ext_21.map_or("NA".to_owned(), |v| format!("{v:.8}")),
            rep.ea_21_pct.map_or("NA".to_owned(), |v| format!("{v:.6}")),
            rep.gci_fine_21_pct.map_or("NA".to_owned(), |v| format!("{v:.6}")),
            rep.gci_coarse_32_pct.map_or("NA".to_owned(), |v| format!("{v:.6}")),
            rep.asymptotic_ratio.map_or("NA".to_owned(), |v| format!("{v:.6}")),
        )?;
        w.flush()?;
    }

    std::fs::write(&html_fa_path, render_gci_auto_html(rep, true))?;
    std::fs::write(&html_en_path, render_gci_auto_html(rep, false))?;

    Ok(GciAutoPaths {
        json_path,
        csv_path,
        html_fa_path,
        html_en_path,
    })
}
