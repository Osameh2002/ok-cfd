//! Clean-Room Parametric Sweep specification, CSV summary writer, and 100% offline printable
//! bilingual (`EN` / `FA`) HTML comparative `<svg>` report generator.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use ok_core::CoreError;

use crate::export::ReportLang;

/// Supported built-in cases for automated parametric sweeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SweepCaseKind {
    #[default]
    Poiseuille,
    PipeAxisym,
    DeVahlDavis,
    Cavity,
    Bfs,
    Diffuser,
    Elbow90,
    CdNozzle,
    ChannelBlock,
}

impl SweepCaseKind {
    pub const ALL: [Self; 9] = [
        Self::Poiseuille,
        Self::PipeAxisym,
        Self::DeVahlDavis,
        Self::Cavity,
        Self::Bfs,
        Self::Diffuser,
        Self::Elbow90,
        Self::CdNozzle,
        Self::ChannelBlock,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Poiseuille => "poiseuille",
            Self::PipeAxisym => "pipe_axisym",
            Self::DeVahlDavis => "de_vahl_davis",
            Self::Cavity => "cavity",
            Self::Bfs => "bfs",
            Self::Diffuser => "diffuser",
            Self::Elbow90 => "elbow_90",
            Self::CdNozzle => "cd_nozzle",
            Self::ChannelBlock => "channel_block",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "poiseuille" | "poiseuille_2d" | "channel" => Ok(Self::Poiseuille),
            "pipe_axisym" | "pipe" | "hagen_poiseuille" => Ok(Self::PipeAxisym),
            "de_vahl_davis" | "dvd" => Ok(Self::DeVahlDavis),
            "cavity" | "lid_driven_cavity" => Ok(Self::Cavity),
            "bfs" | "backward_step" | "backstep" => Ok(Self::Bfs),
            "diffuser" | "nozzle_diffuser" => Ok(Self::Diffuser),
            "elbow_90" | "elbow" => Ok(Self::Elbow90),
            "cd_nozzle" | "nozzle" => Ok(Self::CdNozzle),
            "channel_block" | "block" => Ok(Self::ChannelBlock),
            other => Err(CoreError::Validation(format!(
                "Unsupported sweep case '{other}' / کیس جاروب پارامتریک نامعتبر است: '{other}'"
            ))),
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Poiseuille => "Poiseuille 2D Channel",
            Self::PipeAxisym => "Axisymmetric Pipe (Hagen-Poiseuille)",
            Self::DeVahlDavis => "De Vahl Davis Cavity",
            Self::Cavity => "Lid-Driven Cavity",
            Self::Bfs => "Backward-Facing Step (SST)",
            Self::Diffuser => "Diffuser / Nozzle",
            Self::Elbow90 => "90° Elbow / Bend",
            Self::CdNozzle => "CD Nozzle",
            Self::ChannelBlock => "Channel + Block",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Poiseuille => "کانال آرام (Poiseuille 2D)",
            Self::PipeAxisym => "لوله متقارن‌محوری (Hagen-Poiseuille)",
            Self::DeVahlDavis => "حفره حرارتی (De Vahl Davis)",
            Self::Cavity => "حفره درب‌متحرک (Cavity)",
            Self::Bfs => "پله پس‌رو توربولانس (BFS SST)",
            Self::Diffuser => "دیفیوزر / نازل",
            Self::Elbow90 => "زانویی 90 درجه",
            Self::CdNozzle => "نازل همگرا-واگرا (CD)",
            Self::ChannelBlock => "کانال + مانع مستطیلی",
        }
    }
}

/// Supported swept physical or mesh parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SweepParamKind {
    #[default]
    Re,
    Ra,
    UIn,
    QFlux,
    GridN,
}

impl SweepParamKind {
    pub const ALL: [Self; 5] = [Self::Re, Self::Ra, Self::UIn, Self::QFlux, Self::GridN];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Re => "re",
            Self::Ra => "ra",
            Self::UIn => "u_in",
            Self::QFlux => "q_flux",
            Self::GridN => "n",
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Re => "Reynolds Number (Re)",
            Self::Ra => "Rayleigh Number (Ra)",
            Self::UIn => "Inlet Velocity (U_in)",
            Self::QFlux => "Heat Flux (q'')",
            Self::GridN => "Grid Resolution (N)",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Re => "عدد رینولدز (Re)",
            Self::Ra => "عدد رایلی (Ra)",
            Self::UIn => "سرعت ورودی (U_in)",
            Self::QFlux => "شار حرارتی ثابت (q'')",
            Self::GridN => "اندازه مش (N)",
        }
    }

    #[must_use]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::Re | Self::Ra | Self::GridN => "-",
            Self::UIn => "m/s",
            Self::QFlux => "W/m²",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "re" | "reynolds" => Ok(Self::Re),
            "ra" | "rayleigh" => Ok(Self::Ra),
            "u_in" | "u" | "uin" | "vel" => Ok(Self::UIn),
            "q_flux" | "q" | "qflux" | "heat_flux" => Ok(Self::QFlux),
            "n" | "grid_n" | "grid" => Ok(Self::GridN),
            other => Err(CoreError::Validation(format!(
                "Unsupported sweep parameter '{other}' (use re|ra|u_in|q_flux|n) / پارامتر جاروب نامعتبر است: '{other}'"
            ))),
        }
    }
}

/// Complete specification of a 1D parametric sweep (`2..=10` positive finite values).
#[derive(Debug, Clone, PartialEq)]
pub struct SweepSpec {
    pub case: SweepCaseKind,
    pub param: SweepParamKind,
    pub values: Vec<f64>,
    pub base_grid_n: usize,
    pub base_param: f64,
    pub max_iters: usize,
    pub tol: f64,
}

impl SweepSpec {
    /// Strictly validate sweep parameter list and bounds (`2..=10` values, strictly finite & `> 0`).
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.values.len() < 2 || self.values.len() > 10 {
            return Err(CoreError::Validation(format!(
                "Sweep requires 2..=10 parameter values, got {} / جاروب پارامتریک به 2 تا 10 مقدار نیاز دارد.",
                self.values.len()
            )));
        }
        if self.base_grid_n < 4 || self.base_grid_n > 256 {
            return Err(CoreError::Validation(format!(
                "base_grid_n={} out of safe range 4..=256",
                self.base_grid_n
            )));
        }
        if !self.tol.is_finite() || self.tol <= 0.0 || self.max_iters == 0 {
            return Err(CoreError::Validation(
                "Invalid sweep solver tolerance or max_iters".to_owned(),
            ));
        }
        for (idx, &v) in self.values.iter().enumerate() {
            if !v.is_finite() || v <= 0.0 {
                return Err(CoreError::Validation(format!(
                    "Sweep value[{idx}]={v} must be finite and > 0 / تمام مقادیر جاروب باید مثبت و متناهی باشند."
                )));
            }
            if self.param == SweepParamKind::GridN
                && ((v - v.round()).abs() > 1e-9 || !(4.0..=256.0).contains(&v))
            {
                return Err(CoreError::Validation(format!(
                    "GridN sweep value[{idx}]={v} must be an integer in 4..=256"
                )));
            }
        }
        Ok(())
    }
}

/// Parse a comma-separated list of positive numbers (`"1e3,1e4,1e5"`) for CLI & GUI inputs.
pub fn parse_sweep_values(raw: &str) -> Result<Vec<f64>, CoreError> {
    let mut vals = Vec::new();
    for tok in raw.split([',', ';', ' ']) {
        let s = tok.trim();
        if s.is_empty() {
            continue;
        }
        let v = s.parse::<f64>().map_err(|e| {
            CoreError::Validation(format!(
                "Invalid numeric sweep value '{s}': {e} / مقدار عددی نامعتبر: '{s}'"
            ))
        })?;
        vals.push(v);
    }
    if vals.len() < 2 || vals.len() > 10 {
        return Err(CoreError::Validation(format!(
            "Sweep values list must contain 2..=10 items, got {} / لیست مقادیر باید بین 2 تا 10 عدد باشد.",
            vals.len()
        )));
    }
    if vals.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(CoreError::Validation(
            "All sweep values must be finite and > 0 / تمام مقادیر باید مثبت و متناهی باشند."
                .to_owned(),
        ));
    }
    Ok(vals)
}

/// One completed row in a parametric sweep study.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepRow {
    pub param_value: f64,
    pub n_cells: usize,
    pub iters: usize,
    pub converged: bool,
    pub mass_imbalance: f64,
    pub dp: Option<f64>,
    pub friction_factor: Option<f64>,
    pub max_u: f64,
    pub nu_avg: Option<f64>,
    pub xr_over_h: Option<f64>,
    pub elapsed_ms: f64,
}

fn opt_csv(v: Option<f64>) -> String {
    v.filter(|x| x.is_finite())
        .map_or_else(String::new, |x| format!("{x:.8e}"))
}

fn opt_disp(v: Option<f64>, digits: usize) -> String {
    v.filter(|x| x.is_finite())
        .map_or_else(|| "—".to_owned(), |x| format!("{x:.digits$}"))
}

/// Export `sweep_summary.csv` with exact numeric columns.
pub fn write_sweep_csv(
    spec: &SweepSpec,
    rows: &[SweepRow],
    output_path: &Path,
) -> Result<PathBuf, CoreError> {
    spec.validate()?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let f = File::create(output_path)?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "{},n_cells,iters,conv,mass_imbalance,dP,f,max_u,Nu_avg,xr_over_H,elapsed_ms",
        spec.param.as_str()
    )?;
    for r in rows {
        writeln!(
            w,
            "{:.8e},{},{},{},{:.8e},{},{},{:.8e},{},{},{:.3}",
            r.param_value,
            r.n_cells,
            r.iters,
            r.converged,
            r.mass_imbalance,
            opt_csv(r.dp),
            opt_csv(r.friction_factor),
            r.max_u,
            opt_csv(r.nu_avg),
            opt_csv(r.xr_over_h),
            r.elapsed_ms
        )?;
    }
    w.flush()?;
    Ok(output_path.to_path_buf())
}

fn pick_primary_qoi(rows: &[SweepRow]) -> (&'static str, Vec<(f64, f64)>) {
    let nu_pts: Vec<(f64, f64)> = rows
        .iter()
        .filter_map(|r| {
            r.nu_avg
                .filter(|v| v.is_finite())
                .map(|v| (r.param_value, v))
        })
        .collect();
    if nu_pts.len() >= 2 {
        return ("Nu_avg [-]", nu_pts);
    }
    let xr_pts: Vec<(f64, f64)> = rows
        .iter()
        .filter_map(|r| {
            r.xr_over_h
                .filter(|v| v.is_finite())
                .map(|v| (r.param_value, v))
        })
        .collect();
    if xr_pts.len() >= 2 {
        return ("xr/H [-]", xr_pts);
    }
    let dp_pts: Vec<(f64, f64)> = rows
        .iter()
        .filter_map(|r| r.dp.filter(|v| v.is_finite()).map(|v| (r.param_value, v)))
        .collect();
    if dp_pts.len() >= 2 {
        return ("ΔP [Pa]", dp_pts);
    }
    (
        "max |u| [m/s]",
        rows.iter().map(|r| (r.param_value, r.max_u)).collect(),
    )
}

fn esc(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn fmt_sig(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 || (1e-2..1e4).contains(&a) {
        if (v - v.round()).abs() < 1e-9 && a < 1e4 {
            format!("{v:.0}")
        } else {
            format!("{v:.3}")
        }
    } else {
        format!("{v:.2e}")
    }
}

fn render_sweep_svg(
    x_label: &str,
    y_label: &str,
    pts: &[(f64, f64)],
    secondary: &[(f64, f64)],
) -> String {
    let w = 680.0_f64;
    let h = 250.0_f64;
    let ml = 68.0_f64;
    let mr = 24.0_f64;
    let mt = 24.0_f64;
    let mb = 44.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &(x, y) in pts {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    if !x_min.is_finite() || pts.is_empty() {
        return "<svg width=\"680\" height=\"80\"><text x=\"20\" y=\"42\" font-family=\"monospace\" font-size=\"12\">No finite sweep data</text></svg>".to_owned();
    }
    // Use log10 x-axis automatically when sweeping multiple orders of magnitude (e.g. Ra=1e3..1e6).
    let use_log_x = x_min > 0.0 && (x_max / x_min) >= 20.0;
    let tx = |x: f64| {
        if use_log_x {
            x.max(1e-30).log10()
        } else {
            x
        }
    };
    let tx_min = tx(x_min);
    let tx_max = tx(x_max);
    let tdx = (tx_max - tx_min).max(1e-12);
    let dy_raw = (y_max - y_min).abs();
    let y_lo = if dy_raw < 1e-12 {
        y_min - 0.5
    } else {
        y_min - 0.08 * dy_raw
    };
    let y_hi = if dy_raw < 1e-12 {
        y_max + 0.5
    } else {
        y_max + 0.08 * dy_raw
    };
    let y_span = (y_hi - y_lo).max(1e-12);

    let mut svg = format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px">"##
    );
    for t in 0..=4 {
        let f = t as f64 / 4.0;
        let gy = mt + (1.0 - f) * ph;
        let yv = y_lo + f * y_span;
        let _ = write!(
            svg,
            r##"<line x1="{ml}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="#e2e8f0" stroke-width="1"/><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="10" fill="#475569">{}</text>"##,
            ml + pw,
            ml - 6.0,
            gy + 3.5,
            fmt_sig(yv)
        );
    }
    let _ = write!(
        svg,
        r##"<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/>"##
    );

    let mut poly = String::new();
    for (i, &(x, y)) in pts.iter().enumerate() {
        let px = ml + ((tx(x) - tx_min) / tdx) * pw;
        let py = mt + (1.0 - (y - y_lo) / y_span) * ph;
        if i > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
        let _ = write!(
            svg,
            r##"<circle cx="{px:.1}" cy="{py:.1}" r="4" fill="#0b63ce" stroke="#ffffff" stroke-width="1.2"/>"##
        );
        let _ = write!(
            svg,
            r##"<text x="{px:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="9.5" fill="#334155">{}</text>"##,
            mt + ph + 16.0,
            fmt_sig(x)
        );
    }
    let _ = write!(
        svg,
        r##"<polyline fill="none" stroke="#0b63ce" stroke-width="2.2" points="{poly}"/>"##
    );

    // Optional normalized dashed overlay for friction factor / max_u comparison
    if secondary.len() >= 2 {
        let s_min = secondary.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let s_max = secondary
            .iter()
            .map(|p| p.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let s_span = (s_max - s_min).max(1e-12);
        let mut spoly = String::new();
        for (i, &(x, sv)) in secondary.iter().enumerate() {
            let px = ml + ((tx(x) - tx_min) / tdx) * pw;
            let py = mt + (1.0 - (sv - s_min) / s_span) * ph;
            if i > 0 {
                spoly.push(' ');
            }
            let _ = write!(spoly, "{px:.1},{py:.1}");
        }
        let _ = write!(
            svg,
            r##"<polyline fill="none" stroke="#0f766e" stroke-width="1.5" stroke-dasharray="5,4" points="{spoly}"/>"##
        );
    }

    let log_tag = if use_log_x { " (log10)" } else { "" };
    let _ = write!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#1e293b">{}{log_tag}</text>"##,
        ml + 0.5 * pw,
        h - 8.0,
        esc(x_label)
    );
    let _ = write!(
        svg,
        r##"<text x="{ml}" y="15" font-family="sans-serif" font-size="11" font-weight="600" fill="#0b63ce">{}</text></svg>"##,
        esc(y_label)
    );
    svg
}

/// Render a self-contained offline printable HTML sweep report (zero `http://`/`https://` links).
#[must_use]
pub fn render_sweep_html_report(
    spec: &SweepSpec,
    rows: &[SweepRow],
    lang: ReportLang,
    release_label: &str,
) -> String {
    let (dir, html_lang, title, case_lbl, param_lbl, summary_note) = match lang {
        ReportLang::Fa => (
            "rtl",
            "fa",
            format!("گزارش جاروب پارامتریک OK CFD ({release_label})"),
            spec.case.label_fa(),
            spec.param.label_fa(),
            "تولیدشده به‌صورت 100% آفلاین — قابل چاپ با Ctrl+P و ذخیره به PDF بدون نیاز به اینترنت.",
        ),
        ReportLang::En => (
            "ltr",
            "en",
            format!("OK CFD Parametric Sweep Report ({release_label})"),
            spec.case.label_en(),
            spec.param.label_en(),
            "Generated 100% offline — print with Ctrl+P to save as PDF with zero external links.",
        ),
    };
    let (qoi_lbl, primary_pts) = pick_primary_qoi(rows);
    let secondary_pts: Vec<(f64, f64)> = if qoi_lbl != "max |u| [m/s]" && rows.len() >= 2 {
        rows.iter().map(|r| (r.param_value, r.max_u)).collect()
    } else {
        Vec::new()
    };
    let svg = render_sweep_svg(
        &format!("{} [{}]", spec.param.as_str(), spec.param.unit()),
        qoi_lbl,
        &primary_pts,
        &secondary_pts,
    );

    let mut tr_buf = String::new();
    for r in rows {
        let cls = if r.converged { "ok" } else { "warn" };
        let conv_txt = if r.converged { "true" } else { "false" };
        let _ = writeln!(
            tr_buf,
            r#"<tr><td class="num">{}</td><td class="num">{}</td><td class="num">{}</td><td class="{cls}">{conv_txt}</td><td class="num">{:.2e}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{:.4}</td><td class="num">{}</td><td class="num">{}</td><td class="num">{:.1}</td></tr>"#,
            fmt_sig(r.param_value),
            r.n_cells,
            r.iters,
            r.mass_imbalance,
            opt_disp(r.dp, 4),
            opt_disp(r.friction_factor, 4),
            r.max_u,
            opt_disp(r.nu_avg, 4),
            opt_disp(r.xr_over_h, 4),
            r.elapsed_ms
        );
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="{html_lang}" dir="{dir}">
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:24px;color:#1e293b;background:#ffffff;line-height:1.55}}
h1{{margin:0 0 6px;font-size:21px;color:#0b63ce}}
.meta{{color:#475569;font-size:13px;margin-bottom:14px}}
.card{{border:1px solid #cbd5e1;border-radius:8px;padding:14px 16px;margin:14px 0}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:8px}}
th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:center}}
th{{background:#eff6ff;color:#0f172a}}
.num{{font-family:monospace;direction:ltr}}
.ok{{background:#dcfce7;color:#166534;font-weight:700}}
.warn{{background:#fef3c7;color:#92400e;font-weight:700}}
@media print{{body{{margin:10px}}}}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="meta"><strong>Case:</strong> {case_lbl} | <strong>Sweep:</strong> {param_lbl} ({}) | <strong>Base N:</strong> {}</div>
<div class="meta">{summary_note}</div>
<div class="card" dir="ltr">{svg}</div>
<div class="card">
<table>
<tr><th>{}</th><th>cells</th><th>iters</th><th>conv</th><th>mass_imb</th><th>ΔP [Pa]</th><th>f [-]</th><th>max |u|</th><th>Nu_avg</th><th>xr/H</th><th>ms</th></tr>
{tr_buf}
</table>
</div>
<footer style="margin-top:16px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer>
</body>
</html>"#,
        rows.len(),
        spec.base_grid_n,
        esc(spec.param.as_str())
    )
}

/// Write `sweep_summary.csv`, `sweep_report_fa.html`, and `sweep_report_en.html` into `out_dir`.
pub fn write_sweep_outputs(
    spec: &SweepSpec,
    rows: &[SweepRow],
    out_dir: &Path,
    release_label: &str,
) -> Result<(PathBuf, PathBuf, PathBuf), CoreError> {
    spec.validate()?;
    std::fs::create_dir_all(out_dir)?;
    let csv_path = out_dir.join("sweep_summary.csv");
    let fa_path = out_dir.join("sweep_report_fa.html");
    let en_path = out_dir.join("sweep_report_en.html");
    write_sweep_csv(spec, rows, &csv_path)?;
    std::fs::write(
        &fa_path,
        render_sweep_html_report(spec, rows, ReportLang::Fa, release_label),
    )?;
    std::fs::write(
        &en_path,
        render_sweep_html_report(spec, rows, ReportLang::En, release_label),
    )?;
    Ok((csv_path, fa_path, en_path))
}
