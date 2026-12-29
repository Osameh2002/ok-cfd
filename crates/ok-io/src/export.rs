//! Clean-Room CSV (field + centerline/wall profile) and self-contained offline printable HTML
//! engineering report exporters for `ok-cfd` (zero external dependencies, zero CDN/HTTP links).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use ok_core::CoreError;
use ok_mesh::Mesh;

use crate::profiles::{select_centerline_and_wall, XyCurve};

/// Language selector for offline printable HTML engineering reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReportLang {
    #[default]
    En,
    Fa,
}

/// One convergence-history sample rendered inside the report's embedded SVG `log10` plot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualPoint {
    pub iter: usize,
    pub res_u: f64,
    pub res_v: f64,
    pub res_p: f64,
    pub res_t: f64,
    pub mass_imbalance: f64,
}

/// Optional GCI study data embedded when computed in the same session.
#[derive(Debug, Clone, PartialEq)]
pub struct ReportGciInfo {
    pub case_name: String,
    pub param_label: String,
    pub grids: [usize; 3],
    pub observed_order_p: Option<f64>,
    pub gci_fine_percent: Option<f64>,
    pub json_path: String,
}

/// Complete structured payload rendered into the offline printable HTML report.
#[derive(Debug, Clone)]
pub struct HtmlReportData {
    pub lang: ReportLang,
    pub release_label: String,
    pub internal_version: String,
    pub title: String,
    pub case_name: String,
    pub case_source: String,
    pub case_sha256: String,
    pub backend_used: String,
    pub fluid_summary: String,
    pub bc_lines: Vec<String>,
    pub mesh_n_cells: usize,
    pub mesh_n_nodes: usize,
    pub mesh_n_internal_faces: usize,
    pub mesh_n_boundary_faces: usize,
    pub mesh_quality_status: String,
    pub mesh_max_non_orth_deg: f64,
    pub mesh_max_skewness: f64,
    pub mesh_max_aspect_ratio: f64,
    pub mesh_gauss_closure_err: f64,
    pub iterations: usize,
    pub elapsed_ms: f64,
    pub termination: String,
    pub verification: String,
    pub validation: String,
    pub res_u: f64,
    pub res_v: f64,
    pub res_p: f64,
    pub res_t: Option<f64>,
    pub tol_requested: f64,
    pub tol_effective: f64,
    pub mass_imbalance: f64,
    pub max_u: f64,
    pub qoi_summary: String,
    pub y_plus_min: Option<f64>,
    pub y_plus_max: Option<f64>,
    pub nu_value: Option<f64>,
    pub xr_over_h: Option<f64>,
    pub history: Vec<ResidualPoint>,
    pub gci: Option<ReportGciInfo>,
}

/// Derive the companion force-history CSV path (`foo.csv` -> `foo_forces.csv`).
#[must_use]
pub fn forces_csv_path(main_csv: &Path) -> PathBuf {
    let parent = main_csv.parent().unwrap_or_else(|| Path::new(""));
    let stem = main_csv
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ok_cfd");
    parent.join(format!("{stem}_forces.csv"))
}

/// Export transient aerodynamic force time series (`t,Cd,Cl`) to CSV.
pub fn write_forces_csv(samples: &[[f64; 3]], output_path: &Path) -> Result<PathBuf, CoreError> {
    if samples.iter().flatten().any(|v| !v.is_finite()) {
        return Err(CoreError::Validation(
            "forces CSV export encountered non-finite value".to_owned(),
        ));
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let f = File::create(output_path)?;
    let mut w = BufWriter::new(f);
    writeln!(w, "t,Cd,Cl")?;
    for &[t, cd, cl] in samples {
        writeln!(w, "{t:.8e},{cd:.8e},{cl:.8e}")?;
    }
    w.flush()?;
    Ok(output_path.to_path_buf())
}

/// Derive the companion profile CSV path (`foo.csv` -> `foo_profile.csv`).
#[must_use]
pub fn profile_csv_path(main_csv: &Path) -> PathBuf {
    let parent = main_csv.parent().unwrap_or_else(|| Path::new(""));
    let stem = main_csv
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ok_cfd");
    parent.join(format!("{stem}_profile.csv"))
}

/// Export cell-centered fields to CSV (`cell_id,x,y,u,v,u_mag,p[,T]`) AND a companion
/// centerline/bottom-wall profile CSV (`<stem>_profile.csv`) ready for Excel/Origin/Python.
pub fn write_csv_with_profile(
    mesh: &Mesh,
    ux: &[f64],
    uy: &[f64],
    p: &[f64],
    temp: Option<&[f64]>,
    main_csv_path: &Path,
) -> Result<(PathBuf, PathBuf), CoreError> {
    let nc = mesh.n_cells;
    if ux.len() != nc || uy.len() != nc || p.len() != nc {
        return Err(CoreError::Validation(format!(
            "CSV export length mismatch: expected n_cells={nc}, got ux={}, uy={}, p={}",
            ux.len(),
            uy.len(),
            p.len()
        )));
    }
    if let Some(t) = temp {
        if t.len() != nc {
            return Err(CoreError::Validation(format!(
                "CSV export temperature length {} != n_cells {nc}",
                t.len()
            )));
        }
        if t.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::Validation(
                "CSV export encountered non-finite temperature value".to_owned(),
            ));
        }
    }
    if ux
        .iter()
        .chain(uy.iter())
        .chain(p.iter())
        .any(|v| !v.is_finite())
    {
        return Err(CoreError::Validation(
            "CSV export encountered non-finite velocity or pressure value".to_owned(),
        ));
    }

    if let Some(parent) = main_csv_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let profile_path = profile_csv_path(main_csv_path);
    let has_t = temp.is_some();

    // 1. Write full cell field CSV
    {
        let f = File::create(main_csv_path)?;
        let mut w = BufWriter::with_capacity(128 * 1024, f);
        if has_t {
            writeln!(w, "cell_id,x,y,u,v,u_mag,p,T")?;
        } else {
            writeln!(w, "cell_id,x,y,u,v,u_mag,p")?;
        }
        for c in 0..nc {
            let x = mesh.cell_centers_x[c];
            let y = mesh.cell_centers_y[c];
            let u = ux[c];
            let v = uy[c];
            let um = (u * u + v * v).sqrt();
            if let Some(t) = temp {
                writeln!(
                    w,
                    "{c},{x:.8e},{y:.8e},{u:.8e},{v:.8e},{um:.8e},{:.8e},{:.8e}",
                    p[c], t[c]
                )?;
            } else {
                writeln!(
                    w,
                    "{c},{x:.8e},{y:.8e},{u:.8e},{v:.8e},{um:.8e},{:.8e}",
                    p[c]
                )?;
            }
        }
        w.flush()?;
    }

    // 2. Write companion centerline & bottom-wall profile CSV using shared single-source selection
    let sel = select_centerline_and_wall(mesh);

    {
        let f = File::create(&profile_path)?;
        let mut w = BufWriter::with_capacity(64 * 1024, f);
        if has_t {
            writeln!(w, "profile_kind,coord,x,y,u,v,u_mag,p,T")?;
        } else {
            writeln!(w, "profile_kind,coord,x,y,u,v,u_mag,p")?;
        }
        let write_row =
            |w: &mut BufWriter<File>, kind: &str, coord: f64, c: usize| -> Result<(), CoreError> {
                let x = mesh.cell_centers_x[c];
                let y = mesh.cell_centers_y[c];
                let u = ux[c];
                let v = uy[c];
                let um = (u * u + v * v).sqrt();
                if let Some(t) = temp {
                    writeln!(
                        w,
                        "{kind},{coord:.8e},{x:.8e},{y:.8e},{u:.8e},{v:.8e},{um:.8e},{:.8e},{:.8e}",
                        p[c], t[c]
                    )?;
                } else {
                    writeln!(
                        w,
                        "{kind},{coord:.8e},{x:.8e},{y:.8e},{u:.8e},{v:.8e},{um:.8e},{:.8e}",
                        p[c]
                    )?;
                }
                Ok(())
            };
        for c in sel.centerline_x {
            write_row(&mut w, "centerline_x", mesh.cell_centers_x[c], c)?;
        }
        for c in sel.centerline_y {
            write_row(&mut w, "centerline_y", mesh.cell_centers_y[c], c)?;
        }
        for (xf, c) in sel.bottom_wall {
            write_row(&mut w, "bottom_wall", xf, c)?;
        }
        w.flush()?;
    }

    Ok((main_csv_path.to_path_buf(), profile_path))
}

/// Render a completely self-contained, offline printable HTML engineering report (`Ctrl+P -> PDF`).
/// Contains zero external URLs (`http://` or `https://`), zero CDNs, zero external fonts or scripts.
#[must_use]
pub fn render_offline_html_report(data: &HtmlReportData) -> String {
    render_offline_html_report_with_xy(data, &[])
}

/// Render an offline printable HTML report embedding both the `log10` convergence chart and
/// single-source analytical `XY` line plots as inline HTML5 `<svg>` (zero `http://`/`https://`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn render_offline_html_report_with_xy(data: &HtmlReportData, xy_curves: &[XyCurve]) -> String {
    let is_fa = matches!(data.lang, ReportLang::Fa);
    let (lang_attr, dir_attr) = if is_fa { ("fa", "rtl") } else { ("en", "ltr") };
    let ts = format_utc_timestamp_now();

    let (
        subtitle,
        print_hint,
        sec_prov,
        sec_phys,
        sec_mesh,
        sec_qoi,
        sec_conv,
        sec_gci,
        sec_vv,
        lbl_case,
        lbl_source,
        lbl_backend,
        lbl_fluid,
        lbl_bcs,
        lbl_verif,
        lbl_valid,
        lbl_gci_none,
        lbl_limits,
    ) = if is_fa {
        (
            "گزارش مهندسی کاملاً آفلاین و قابل چاپ (Ctrl+P ← Save as PDF)",
            "چاپ / ذخیره PDF",
            "۱. مشخصات کیس و اصالت (Provenance)",
            "۲. خواص سیال و شرایط مرزی",
            "۳. آمار و کیفیت مش",
            "۴. خلاصهٔ کمیت‌های کلیدی (QOI) و همگرایی",
            "۵. نمودار همگرایی log10 (SVG توکار)",
            "۶. تحلیل استقلال از مش (GCI)",
            "۷. صداقت علمی: راستی‌آزمایی در برابر اعتبارسنجی",
            "نام کیس",
            "منبع کیس / مش",
            "موتور حل",
            "خواص فیزیکی سیال",
            "شرایط مرزی اعمال‌شده",
            "تأیید عددی (Verification)",
            "اعتبارسنجی تجربی (Validation)",
            "در این نشست محاسبه نشده است (از دکمهٔ GCI استفاده کنید).",
            "محدودیت‌های شفاف: داده‌های مرجع Ghia 1982 همچنان در وضعیت Pending Primary Source، مقایسهٔ خارجی Tier 3 (OpenFOAM) در وضعیت Blocked و نتایج مقایسهٔ صفحهٔ تخت با FUN3D فقط Code-to-Code Parity هستند. ضریب اصطکاک دارسی جریان داخلی مسطح با D_h = 2H (f = 96/Re_Dh) و در لولهٔ متقارن‌محوری (2D Axisymmetric) با D = 2R (f = 64/Re_D) تعریف شده؛ عدد نوسلت محلی از Nu(x) = h(x)*D_h/k با h(x) = q''/(T_w(x)-T_bulk(x)) و دمای تودهٔ وزن‌دار شار جرمی T_bulk(x) محاسبه می‌شود (هدف تحلیلی شار ثابت: صفحات تخت 140/17 = 8.2353، لوله دایره‌ای 48/11 = 4.3636). این فایل ۱۰۰٪ آفلاین تولید شده و فاقد هرگونه لینک یا فونت خارجی است.",
        )
    } else {
        (
            "Self-contained offline engineering report (Ctrl+P -> Save as PDF)",
            "Print / Save PDF",
            "1. Case Identification & Provenance",
            "2. Fluid Properties & Boundary Conditions",
            "3. Mesh Statistics & Quality Metrics",
            "4. Summary of QOIs & Convergence Metrics",
            "5. Convergence History log10 (Embedded SVG)",
            "6. Grid Convergence Index (GCI)",
            "7. Honest V&V Status & Known Limitations",
            "Case Name",
            "Case / Mesh Source",
            "Backend Used",
            "Fluid Properties",
            "Applied Boundary Conditions",
            "Verification (Numerical)",
            "Validation (Experimental)",
            "Not computed in this session (use the GCI button or `ok-cfd gci`).",
            "Honest limitations: Ghia 1982 remains Pending Primary Source; Tier 3 external OpenFOAM cross-comparison remains Blocked; Flat-Plate comparison against FUN3D is labeled Code-to-Code Parity (distinct from experimental validation). Internal-flow Darcy friction uses f = dP*D_h/(0.5*rho*U_m^2*L) with D_h = 2H (planar plates: 96/Re_Dh) or D = 2R (2D Axisymmetric pipe: 64/Re_D); local Nusselt uses Nu(x) = h(x)*D_h/k with h(x) = q''/(T_w(x)-T_bulk(x)) and cross-sectional mass-flux-weighted T_bulk(x) (exact constant-q'' limits: plates 140/17 = 8.2353, circular pipe 48/11 = 4.3636). This HTML file is 100% offline with zero external links, fonts, CDNs, or scripts.",
        )
    };

    let svg = render_convergence_svg(&data.history, is_fa);
    let xy_section = render_xy_section_html(xy_curves, is_fa);
    let mut bc_html = String::new();
    if data.bc_lines.is_empty() {
        let _ = writeln!(bc_html, "<li>-</li>");
    } else {
        for line in &data.bc_lines {
            let _ = writeln!(bc_html, "<li class=\"mono\">{}</li>", html_escape(line));
        }
    }

    let mut extra_qoi = String::new();
    if let Some(nu) = data.nu_value {
        let _ = writeln!(
            extra_qoi,
            "<tr><th>Nu</th><td class=\"mono\">{nu:.4}</td></tr>"
        );
    }
    if let Some(xr) = data.xr_over_h {
        let _ = writeln!(
            extra_qoi,
            "<tr><th>xr/H</th><td class=\"mono\">{xr:.4}</td></tr>"
        );
    }
    if let (Some(ymin), Some(ymax)) = (data.y_plus_min, data.y_plus_max) {
        let _ = writeln!(
            extra_qoi,
            "<tr><th>y+</th><td class=\"mono\">[{ymin:.2}, {ymax:.2}]</td></tr>"
        );
    } else {
        let _ = writeln!(extra_qoi, "<tr><th>y+</th><td class=\"mono\">N/A</td></tr>");
    }
    if let Some(rt) = data.res_t {
        let _ = writeln!(
            extra_qoi,
            "<tr><th>res_T / res_turb</th><td class=\"mono\">{rt:.3e}</td></tr>"
        );
    }

    let gci_html = if let Some(g) = &data.gci {
        let p_s = g
            .observed_order_p
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.4}"));
        let g_s = g
            .gci_fine_percent
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.4}%"));
        format!(
            "<table dir=\"ltr\"><tr><th>Case</th><td>{} ({})</td></tr><tr><th>Grids (coarse/med/fine)</th><td class=\"mono\">{} / {} / {}</td></tr><tr><th>Observed Order p</th><td class=\"mono\">{p_s}</td></tr><tr><th>GCI_fine</th><td class=\"mono\">{g_s}</td></tr><tr><th>Report File</th><td class=\"mono\">{}</td></tr></table>",
            html_escape(&g.case_name),
            html_escape(&g.param_label),
            g.grids[2],
            g.grids[1],
            g.grids[0],
            html_escape(&g.json_path)
        )
    } else {
        format!("<p class=\"muted\">{}</p>", html_escape(lbl_gci_none))
    };

    let verif_cls = if data.verification == "Verified" {
        "badge ok"
    } else {
        "badge warn"
    };
    let valid_cls = if data.validation == "Validated" {
        "badge ok"
    } else {
        "badge warn"
    };

    let mut out = String::with_capacity(8192);
    let _ = write!(
        out,
        r#"<!DOCTYPE html>
<html lang="{lang_attr}" dir="{dir_attr}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — OK (ok-cfd {rel})</title>
<style>
  :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --line:#cbd5e1; --accent:#0284c7; --ok:#15803d; --warn:#b45309; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--ink); font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif; line-height:1.55; }}
  .sheet {{ max-width:920px; margin:0 auto; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:28px 32px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:12px; border-bottom:2px solid var(--accent); padding-bottom:14px; margin-bottom:18px; }}
  h1 {{ margin:0; font-size:1.35rem; color:var(--ink); }}
  h2 {{ margin:20px 0 8px; font-size:1.05rem; color:#0369a1; border-bottom:1px solid #e2e8f0; padding-bottom:4px; }}
  .subtitle {{ color:var(--muted); font-size:0.88rem; margin:4px 0 0; }}
  .meta {{ color:var(--muted); font-size:0.82rem; font-family:Consolas,"Courier New",monospace; }}
  .mono {{ font-family:Consolas,"Courier New",monospace; direction:ltr; unicode-bidi:embed; }}
  table {{ width:100%; border-collapse:collapse; margin:8px 0 12px; font-size:0.9rem; }}
  th, td {{ border:1px solid var(--line); padding:6px 10px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; width:34%; font-weight:600; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:10px; margin:8px 0; }}
  .badge {{ display:inline-block; padding:5px 12px; border-radius:999px; font-size:0.85rem; font-weight:600; }}
  .badge.ok {{ background:#dcfce7; color:var(--ok); border:1px solid #86efac; }}
  .badge.warn {{ background:#fef3c7; color:var(--warn); border:1px solid #fcd34d; }}
  .svg-wrap {{ border:1px solid var(--line); border-radius:6px; padding:10px; background:#0f172a; margin-top:8px; }}
  .muted {{ color:var(--muted); font-size:0.88rem; }}
  .btn {{ padding:6px 12px; border:1px solid var(--accent); background:#e0f2fe; color:#0369a1; border-radius:6px; font-size:0.84rem; font-weight:600; cursor:pointer; }}
  ul {{ margin:6px 0; padding-inline-start:20px; }}
  footer {{ margin-top:20px; padding-top:10px; border-top:1px solid var(--line); font-size:0.78rem; color:var(--muted); }}
  @media print {{
    body {{ background:#ffffff; padding:0; }}
    .sheet {{ border:none; border-radius:0; padding:0; max-width:none; }}
    .no-print {{ display:none !important; }}
    .svg-wrap {{ background:#ffffff; border-color:#94a3b8; }}
    .svg-wrap svg text {{ fill:#0f172a !important; }}
    .svg-wrap svg rect.plot-bg {{ fill:#ffffff !important; }}
    .svg-wrap svg line.grid {{ stroke:#cbd5e1 !important; }}
  }}
  @media (max-width:680px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="sheet">
  <header>
    <div>
      <h1>{title}</h1>
      <p class="subtitle">{subtitle}</p>
    </div>
    <div style="text-align:end">
      <div class="meta">OK (ok-cfd) {rel} (internal {int_ver})</div>
      <div class="meta">{ts}</div>
      <button class="btn no-print" type="button" onclick="window.print()">{print_hint}</button>
    </div>
  </header>

  <h2>{sec_prov}</h2>
  <table dir="ltr">
    <tr><th>{lbl_case}</th><td>{case_name}</td></tr>
    <tr><th>{lbl_source}</th><td class="mono">{case_source}</td></tr>
    <tr><th>SHA256</th><td class="mono" style="word-break:break-all">{sha}</td></tr>
    <tr><th>{lbl_backend}</th><td class="mono">{backend}</td></tr>
  </table>

  <h2>{sec_phys}</h2>
  <p><strong>{lbl_fluid}:</strong> <span class="mono">{fluid}</span></p>
  <p><strong>{lbl_bcs}:</strong></p>
  <ul>
{bcs}  </ul>

  <h2>{sec_mesh}</h2>
  <div class="grid2">
    <table dir="ltr">
      <tr><th>n_cells</th><td class="mono">{n_cells}</td></tr>
      <tr><th>n_nodes</th><td class="mono">{n_nodes}</td></tr>
      <tr><th>n_internal_faces</th><td class="mono">{n_int}</td></tr>
      <tr><th>n_boundary_faces</th><td class="mono">{n_bnd}</td></tr>
    </table>
    <table dir="ltr">
      <tr><th>quality_status</th><td class="mono">{q_stat}</td></tr>
      <tr><th>max_non_orth_deg</th><td class="mono">{non_orth:.4}</td></tr>
      <tr><th>max_skewness</th><td class="mono">{skew:.4e}</td></tr>
      <tr><th>max_aspect_ratio</th><td class="mono">{ar:.4}</td></tr>
      <tr><th>gauss_closure_err</th><td class="mono">{gauss:.4e}</td></tr>
    </table>
  </div>

  <h2>{sec_qoi}</h2>
  <div class="grid2">
    <table dir="ltr">
      <tr><th>Termination</th><td class="mono">{term}</td></tr>
      <tr><th>iters</th><td class="mono">{iters}</td></tr>
      <tr><th>elapsed_ms</th><td class="mono">{elapsed:.3}</td></tr>
      <tr><th>max_u</th><td class="mono">{max_u:.6e}</td></tr>
      <tr><th>QOI</th><td class="mono">{qoi}</td></tr>
{extra_qoi}    </table>
    <table dir="ltr">
      <tr><th>mass_imbalance</th><td class="mono">{mass:.4e}</td></tr>
      <tr><th>tol_requested</th><td class="mono">{tol_req:.3e}</td></tr>
      <tr><th>tol_effective</th><td class="mono">{tol_eff:.3e}</td></tr>
      <tr><th>res_u</th><td class="mono">{res_u:.3e}</td></tr>
      <tr><th>res_v</th><td class="mono">{res_v:.3e}</td></tr>
      <tr><th>res_p</th><td class="mono">{res_p:.3e}</td></tr>
    </table>
  </div>

  <h2>{sec_conv}</h2>
  <div class="svg-wrap" dir="ltr">{svg}</div>
{xy_section}
  <h2>{sec_gci}</h2>
  {gci_html}

  <h2>{sec_vv}</h2>
  <div class="badges">
    <span class="{verif_cls}">{lbl_verif}: {verif}</span>
    <span class="{valid_cls}">{lbl_valid}: {valid}</span>
  </div>
  <p class="muted">{limits}</p>

  <footer>
    OK (ok-cfd {rel}, internal crate {int_ver}) · Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی · Offline single-file deliverable (zero external requests).
  </footer>
</div>
</body>
</html>
"#,
        lang_attr = lang_attr,
        dir_attr = dir_attr,
        title = html_escape(&data.title),
        rel = html_escape(&data.release_label),
        int_ver = html_escape(&data.internal_version),
        subtitle = html_escape(subtitle),
        print_hint = html_escape(print_hint),
        ts = html_escape(&ts),
        sec_prov = html_escape(sec_prov),
        sec_phys = html_escape(sec_phys),
        sec_mesh = html_escape(sec_mesh),
        sec_qoi = html_escape(sec_qoi),
        sec_conv = html_escape(sec_conv),
        sec_gci = html_escape(sec_gci),
        sec_vv = html_escape(sec_vv),
        lbl_case = html_escape(lbl_case),
        lbl_source = html_escape(lbl_source),
        lbl_backend = html_escape(lbl_backend),
        lbl_fluid = html_escape(lbl_fluid),
        lbl_bcs = html_escape(lbl_bcs),
        lbl_verif = html_escape(lbl_verif),
        lbl_valid = html_escape(lbl_valid),
        case_name = html_escape(&data.case_name),
        case_source = html_escape(&data.case_source),
        sha = html_escape(&data.case_sha256),
        backend = html_escape(&data.backend_used),
        fluid = html_escape(&data.fluid_summary),
        bcs = bc_html,
        n_cells = data.mesh_n_cells,
        n_nodes = data.mesh_n_nodes,
        n_int = data.mesh_n_internal_faces,
        n_bnd = data.mesh_n_boundary_faces,
        q_stat = html_escape(&data.mesh_quality_status),
        non_orth = data.mesh_max_non_orth_deg,
        skew = data.mesh_max_skewness,
        ar = data.mesh_max_aspect_ratio,
        gauss = data.mesh_gauss_closure_err,
        term = html_escape(&data.termination),
        iters = data.iterations,
        elapsed = data.elapsed_ms,
        max_u = data.max_u,
        qoi = html_escape(&data.qoi_summary),
        extra_qoi = extra_qoi,
        mass = data.mass_imbalance,
        tol_req = data.tol_requested,
        tol_eff = data.tol_effective,
        res_u = data.res_u,
        res_v = data.res_v,
        res_p = data.res_p,
        svg = svg,
        xy_section = xy_section,
        gci_html = gci_html,
        verif_cls = verif_cls,
        valid_cls = valid_cls,
        verif = html_escape(&data.verification),
        valid = html_escape(&data.validation),
        limits = html_escape(lbl_limits),
    );
    out
}

/// Write a self-contained offline printable HTML report to disk.
pub fn write_offline_html_report(
    data: &HtmlReportData,
    output_path: &Path,
) -> Result<PathBuf, CoreError> {
    write_offline_html_report_with_xy(data, &[], output_path)
}

/// Write a self-contained offline printable HTML report with embedded `XY` SVG plots to disk.
pub fn write_offline_html_report_with_xy(
    data: &HtmlReportData,
    xy_curves: &[XyCurve],
    output_path: &Path,
) -> Result<PathBuf, CoreError> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let html = render_offline_html_report_with_xy(data, xy_curves);
    std::fs::write(output_path, html)?;
    Ok(output_path.to_path_buf())
}

fn render_xy_section_html(curves: &[XyCurve], is_fa: bool) -> String {
    if curves.is_empty() {
        return String::new();
    }
    let heading = if is_fa {
        "۵-ب. نمودارهای تحلیلی XY (SVG توکار، تک‌منبع با CSV)"
    } else {
        "5b. Analytical XY Plots (Embedded SVG, Single-Source with CSV)"
    };
    let mut out = format!(
        "\n  <h2>{}</h2>\n  <div class=\"grid2\">\n",
        html_escape(heading)
    );
    for curve in curves {
        let title = if is_fa {
            curve.title_fa
        } else {
            curve.title_en
        };
        let svg = render_xy_svg(curve);
        let _ = writeln!(
            out,
            "    <div><p style=\"margin:4px 0;font-weight:600;font-size:0.86rem\">{}</p><div class=\"svg-wrap\" dir=\"ltr\">{svg}</div></div>",
            html_escape(title)
        );
    }
    out.push_str("  </div>\n");
    out
}

/// Render one inline HTML5 `<svg>` `XY` curve (zero `xmlns` HTTP URI).
fn render_xy_svg(curve: &XyCurve) -> String {
    let w = 400.0_f64;
    let h = 190.0_f64;
    let pad_l = 58.0_f64;
    let pad_r = 16.0_f64;
    let pad_t = 18.0_f64;
    let pad_b = 34.0_f64;
    let pw = w - pad_l - pad_r;
    let ph = h - pad_t - pad_b;

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &[x, y] in &curve.points {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    let dx = (x_max - x_min).max(1e-12);
    let dy_raw = (y_max - y_min).abs();
    let dy = if dy_raw < 1e-12 { 1.0 } else { dy_raw };
    let y_lo = if dy_raw < 1e-12 {
        y_min - 0.5
    } else {
        y_min - 0.05 * dy
    };
    let y_hi = if dy_raw < 1e-12 {
        y_max + 0.5
    } else {
        y_max + 0.05 * dy
    };
    let y_span = (y_hi - y_lo).max(1e-12);

    let mut s = format!(
        r##"<svg viewBox="0 0 {w:.0} {h:.0}" width="100%" height="190" role="img" data-xy-id="{}" aria-label="{}">"##,
        html_escape(curve.id),
        html_escape(curve.title_en)
    );
    let _ = write!(
        s,
        r##"<rect class="plot-bg" x="0" y="0" width="{w:.0}" height="{h:.0}" fill="#0f172a"/>"##
    );
    for t in 0..=4 {
        let f = t as f64 / 4.0;
        let gy = pad_t + (1.0 - f) * ph;
        let yv = y_lo + f * y_span;
        let _ = write!(
            s,
            r##"<line class="grid" x1="{pad_l:.1}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="#334155" stroke-width="0.7"/>"##,
            pad_l + pw
        );
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="#cbd5e1" font-family="Consolas,monospace" font-size="9" text-anchor="end">{yv:.2e}</text>"##,
            pad_l - 6.0,
            gy + 3.0
        );
        let gx = pad_l + f * pw;
        let xv = x_min + f * dx;
        let _ = write!(
            s,
            r##"<line class="grid" x1="{gx:.1}" y1="{pad_t:.1}" x2="{gx:.1}" y2="{:.1}" stroke="#1e293b" stroke-width="0.6"/>"##,
            pad_t + ph
        );
        if t == 0 || t == 2 || t == 4 {
            let _ = write!(
                s,
                r##"<text x="{gx:.1}" y="{:.1}" fill="#cbd5e1" font-family="Consolas,monospace" font-size="9" text-anchor="middle">{xv:.3}</text>"##,
                pad_t + ph + 13.0
            );
        }
    }
    let _ = write!(
        s,
        r##"<rect x="{pad_l:.1}" y="{pad_t:.1}" width="{pw:.1}" height="{ph:.1}" fill="none" stroke="#64748b" stroke-width="1"/>"##
    );
    let mut pts = String::new();
    for &[x, y] in &curve.points {
        let sx = pad_l + ((x - x_min) / dx).clamp(0.0, 1.0) * pw;
        let sy = pad_t + (1.0 - ((y - y_lo) / y_span).clamp(0.0, 1.0)) * ph;
        let _ = write!(pts, "{sx:.1},{sy:.1} ");
    }
    let _ = write!(
        s,
        r##"<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="{}"/>"##,
        pts.trim_end()
    );
    let _ = write!(
        s,
        r##"<text x="{:.1}" y="{:.1}" fill="#94a3b8" font-family="Consolas,monospace" font-size="9" text-anchor="middle">{}</text>"##,
        pad_l + pw * 0.5,
        h - 4.0,
        html_escape(curve.x_label)
    );
    let _ = write!(
        s,
        r##"<text x="8" y="11" fill="#38bdf8" font-family="Consolas,monospace" font-size="9" font-weight="600">{} (n={})</text>"##,
        html_escape(curve.y_label),
        curve.points.len()
    );
    s.push_str("</svg>");
    s
}

/// Build an inline HTML5 `<svg>` `log10` convergence chart with zero `xmlns` HTTP URI.
fn render_convergence_svg(history: &[ResidualPoint], _is_fa: bool) -> String {
    let w = 720.0_f64;
    let h = 230.0_f64;
    let pad_l = 56.0_f64;
    let pad_r = 22.0_f64;
    let pad_t = 28.0_f64;
    let pad_b = 34.0_f64;
    let pw = w - pad_l - pad_r;
    let ph = h - pad_t - pad_b;
    let y_min = -10.0_f64;
    let y_max = 1.0_f64;

    let mut s = format!(
        r##"<svg viewBox="0 0 {w:.0} {h:.0}" width="100%" height="230" role="img" aria-label="log10 residual convergence">"##
    );
    let _ = write!(
        s,
        r##"<rect class="plot-bg" x="0" y="0" width="{w:.0}" height="{h:.0}" fill="#0f172a"/>"##
    );

    for g in [-10, -8, -6, -4, -2, 0] {
        let fy = 1.0 - (f64::from(g) - y_min) / (y_max - y_min);
        let y = pad_t + fy * ph;
        let _ = write!(
            s,
            r##"<line class="grid" x1="{pad_l:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#334155" stroke-width="0.8"/>"##,
            pad_l + pw
        );
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="#cbd5e1" font-family="Consolas,monospace" font-size="10" text-anchor="end">1e{g}</text>"##,
            pad_l - 8.0,
            y + 3.5
        );
    }

    let _ = write!(
        s,
        r##"<rect x="{pad_l:.1}" y="{pad_t:.1}" width="{pw:.1}" height="{ph:.1}" fill="none" stroke="#64748b" stroke-width="1"/>"##
    );

    if history.len() >= 2 {
        let max_it = history.last().map_or(1, |p| p.iter).max(2) as f64;
        for tick in 0..=4 {
            let frac = tick as f64 / 4.0;
            let x = pad_l + frac * pw;
            let it_val = (frac * max_it).round() as usize;
            let _ = write!(
                s,
                r##"<text x="{x:.1}" y="{:.1}" fill="#cbd5e1" font-family="Consolas,monospace" font-size="10" text-anchor="middle">{it_val}</text>"##,
                pad_t + ph + 16.0
            );
        }
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="#94a3b8" font-family="Consolas,monospace" font-size="10" text-anchor="middle">iteration</text>"##,
            pad_l + pw * 0.5,
            h - 5.0
        );

        type Series<'a> = (&'a str, &'a str, fn(&ResidualPoint) -> f64);
        let series: [Series<'_>; 4] = [
            ("res_u", "#38bdf8", |p| p.res_u),
            ("res_v", "#4ade80", |p| p.res_v),
            ("res_p", "#fbbf24", |p| p.res_p),
            ("mass", "#fb7185", |p| p.mass_imbalance),
        ];
        let mut lx = pad_l;
        for (name, color, f) in series {
            let mut pts = String::new();
            for p in history {
                let x = pad_l + (p.iter as f64 / max_it).clamp(0.0, 1.0) * pw;
                let lv = f(p).abs().max(1e-12).log10().clamp(y_min, y_max);
                let fy = 1.0 - (lv - y_min) / (y_max - y_min);
                let y = pad_t + fy * ph;
                let _ = write!(pts, "{x:.1},{y:.1} ");
            }
            let _ = write!(
                s,
                r##"<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{}"/>"##,
                pts.trim_end()
            );
            let _ = write!(
                s,
                r##"<text x="{lx:.1}" y="16" fill="{color}" font-family="Consolas,monospace" font-size="11" font-weight="600">{name}</text>"##
            );
            lx += 68.0;
        }
        if history.iter().any(|p| p.res_t > 0.0) {
            let mut pts = String::new();
            for p in history {
                let x = pad_l + (p.iter as f64 / max_it).clamp(0.0, 1.0) * pw;
                let lv = p.res_t.abs().max(1e-12).log10().clamp(y_min, y_max);
                let fy = 1.0 - (lv - y_min) / (y_max - y_min);
                let y = pad_t + fy * ph;
                let _ = write!(pts, "{x:.1},{y:.1} ");
            }
            let _ = write!(
                s,
                r##"<polyline fill="none" stroke="#c084fc" stroke-width="1.6" stroke-dasharray="4,2" points="{}"/>"##,
                pts.trim_end()
            );
            let _ = write!(
                s,
                r##"<text x="{lx:.1}" y="16" fill="#c084fc" font-family="Consolas,monospace" font-size="11" font-weight="600">res_t</text>"##
            );
        }
    } else {
        let _ = write!(
            s,
            r##"<text x="{:.1}" y="{:.1}" fill="#94a3b8" font-family="Consolas,monospace" font-size="12" text-anchor="middle">No multi-iteration history recorded for this snapshot</text>"##,
            pad_l + pw * 0.5,
            pad_t + ph * 0.5
        );
    }

    s.push_str("</svg>");
    s
}

fn html_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Pure-`std` UTC ISO-8601 timestamp (`YYYY-MM-DD HH:MM:SS UTC`) using Hinnant's civil algorithm.
fn format_utc_timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02} UTC")
}
