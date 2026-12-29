//! Clean-Room **Compressible Gas Dynamics** CLI runner (`ok-cfd compressible`) exporting
//! `compressible_summary.json`, `compressible_profile.csv`, and 100% offline FA/EN HTML reports
//! with overlaid numerical-vs-exact `<svg>` plots (zero `http://`/`https://`, zero `xmlns`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{
    solve_de_laval_nozzle, solve_sod_shock_tube, CompressiblePreset, CompressibleResult,
    FluxScheme, IdealGas, ReconScheme,
};

const RELEASE_LABEL: &str = "v1.0.0-rc9";

fn svg_overlay(
    res: &CompressibleResult,
    title: &str,
    y_lbl: &str,
    num_fn: impl Fn(&ok_solver::CompressibleSample) -> f64,
    ex_fn: impl Fn(&ok_solver::CompressibleSample) -> f64,
) -> String {
    let w = 640.0_f64;
    let h = 215.0_f64;
    let ml = 62.0_f64;
    let mr = 20.0_f64;
    let mt = 24.0_f64;
    let mb = 36.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let xmin = res.samples.first().map_or(0.0, |s| s.x);
    let xmax = res.samples.last().map_or(1.0, |s| s.x);
    let dx = (xmax - xmin).max(1e-12);
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for s in &res.samples {
        let a = num_fn(s);
        let b = ex_fn(s);
        if a.is_finite() {
            ymin = ymin.min(a);
            ymax = ymax.max(a);
        }
        if b.is_finite() {
            ymin = ymin.min(b);
            ymax = ymax.max(b);
        }
    }
    if !ymin.is_finite() {
        return String::new();
    }
    let span = (ymax - ymin).abs().max(1e-9);
    let ylo = ymin - 0.08 * span;
    let yhi = ymax + 0.08 * span;
    let yspan = (yhi - ylo).max(1e-9);

    let mut p_num = String::new();
    let mut p_ex = String::new();
    for (i, s) in res.samples.iter().enumerate() {
        let px = ml + ((s.x - xmin) / dx) * pw;
        let py_n = mt + (1.0 - (num_fn(s) - ylo) / yspan) * ph;
        let py_e = mt + (1.0 - (ex_fn(s) - ylo) / yspan) * ph;
        if i > 0 {
            p_num.push(' ');
            p_ex.push(' ');
        }
        let _ = write!(p_num, "{px:.1},{py_n:.1}");
        let _ = write!(p_ex, "{px:.1},{py_e:.1}");
    }
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{p_ex}"/><polyline fill="none" stroke="#0b63ce" stroke-width="2.0" points="{p_num}"/><text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="#0f172a">{title} (num: solid blue | exact: dashed red)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">x [m]</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.3}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.3}</text><text x="{ml}" y="{:.1}" font-family="monospace" font-size="9.5" fill="#475569">{y_lbl}</text></svg>"##,
        ml + 0.5 * pw,
        h - 10.0,
        ml - 6.0,
        mt + 9.0,
        ml - 6.0,
        mt + ph,
        mt + ph + 14.0
    )
}

fn render_html(res: &CompressibleResult, fa: bool) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش جریان تراکم‌پذیر — {} ({RELEASE_LABEL})", res.preset.label_fa()),
            "برچسب علمی صادقانه: AnalyticalEuler — مقایسه مستقیم با حل تحلیلی دقیق ریمان / ایزنتروپیک و Rankine-Hugoniot (بدون داده آزمایشگاهی جعلی).",
        )
    } else {
        (
            "ltr",
            "en",
            format!("Compressible Gas Dynamics Report — {} ({RELEASE_LABEL})", res.preset.label_en()),
            "Honest status: AnalyticalEuler — direct comparison against exact Riemann / isentropic + Rankine-Hugoniot solutions (NO fabricated experimental tables).",
        )
    };
    let s_rho = svg_overlay(res, "Density ρ(x)", "ρ [kg/m³]", |s| s.rho, |s| s.exact_rho);
    let s_p = svg_overlay(res, "Pressure p(x)", "p [Pa]", |s| s.p, |s| s.exact_p);
    let s_u = svg_overlay(res, "Velocity u(x)", "u [m/s]", |s| s.u, |s| s.exact_u);
    let s_m = svg_overlay(
        res,
        "Mach Number M(x)",
        "M [-]",
        |s| s.mach,
        |s| s.exact_mach,
    );

    let shock_extra = if let (Some(xs), Some(xe)) = (res.shock_x_num, res.shock_x_exact) {
        format!(
            "<tr><td>Shock position x_s [m]</td><td class=\"num\">{xs:.4}</td><td class=\"num\">{xe:.4}</td></tr>"
        )
    } else {
        String::new()
    };
    let p02_extra = if let (Some(pn), Some(pe)) = (res.p02_over_p01_num, res.p02_over_p01_exact) {
        format!(
            "<tr><td>p02 / p01 (RH)</td><td class=\"num\">{pn:.5}</td><td class=\"num\">{pe:.5}</td></tr>"
        )
    } else {
        String::new()
    };
    let mdot_extra = if let (Some(mn), Some(me)) = (res.m_dot_num, res.m_dot_exact) {
        format!(
            "<tr><td>Mass flow m_dot [kg/s]</td><td class=\"num\">{mn:.5}</td><td class=\"num\">{me:.5}</td></tr>"
        )
    } else {
        String::new()
    };

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:12.5px}}th,td{{border:1px solid #cbd5e1;padding:5px 8px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Flux: <strong>{}</strong> | Recon: <strong>{}</strong> | γ = <strong>{:.3}</strong> | N = <strong>{}</strong> | steps = <strong>{}</strong> | conv = <strong>{}</strong> | Status: <strong>AnalyticalEuler</strong></div>
<div class="meta">{note}</div>
<div class="card" dir="ltr">{s_rho}{s_p}{s_u}{s_m}</div>
<div class="card"><table><tr><th>Metric</th><th>L1_rel / Numerical</th><th>L2_rel / Exact</th></tr>
<tr><td>ρ</td><td class="num">{:.4}%</td><td class="num">{:.4}%</td></tr>
<tr><td>u</td><td class="num">{:.4}%</td><td class="num">{:.4}%</td></tr>
<tr><td>p</td><td class="num">{:.4}%</td><td class="num">{:.4}%</td></tr>
<tr><td>Mach</td><td class="num">{:.4}%</td><td class="num">{:.4}%</td></tr>
{mdot_extra}{shock_extra}{p02_extra}
<tr><td>Conservation (mass / mom / energy)</td><td class="num" colspan="2">{:.2e} / {:.2e} / {:.2e}</td></tr>
</table></div><footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        res.flux.as_str(),
        res.recon.as_str(),
        res.gamma,
        res.n_cells,
        res.steps,
        res.converged,
        res.err_rho.l1_rel * 100.0,
        res.err_rho.l2_rel * 100.0,
        res.err_u.l1_rel * 100.0,
        res.err_u.l2_rel * 100.0,
        res.err_p.l1_rel * 100.0,
        res.err_p.l2_rel * 100.0,
        res.err_mach.l1_rel * 100.0,
        res.err_mach.l2_rel * 100.0,
        res.mass_cons_err,
        res.mom_cons_err,
        res.energy_cons_err,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_compressible_command(
    preset_raw: &str,
    flux_raw: &str,
    scheme_raw: &str,
    n_cells: usize,
    gamma: f64,
    t_end: f64,
    pb_ratio: Option<f64>,
    out_dir: &Path,
) -> ExitCode {
    let preset = match CompressiblePreset::parse(preset_raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let flux = match FluxScheme::parse(flux_raw) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let recon = match ReconScheme::parse(scheme_raw) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let gas = IdealGas {
        gamma,
        r_gas: 287.058,
    };
    let res = match preset {
        CompressiblePreset::Sod => solve_sod_shock_tube(gas, flux, recon, n_cells, t_end, 0.45),
        _ => solve_de_laval_nozzle(gas, preset, flux, recon, n_cells, pb_ratio),
    };
    let res = match res {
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

    let summary_json = out_dir.join("compressible_summary.json");
    let profile_csv = out_dir.join("compressible_profile.csv");
    let html_fa = out_dir.join("compressible_report_fa.html");
    let html_en = out_dir.join("compressible_report_en.html");

    let json = format!(
        "{{\n  \"release_target\": \"{RELEASE_LABEL}\",\n  \"status\": \"AnalyticalEuler\",\n  \"preset\": \"{}\",\n  \"flux\": \"{}\",\n  \"scheme\": \"{}\",\n  \"gamma\": {:.6},\n  \"n_cells\": {},\n  \"steps\": {},\n  \"t_end\": {:.8e},\n  \"converged\": {},\n  \"mass_cons_err\": {:.8e},\n  \"mom_cons_err\": {:.8e},\n  \"energy_cons_err\": {:.8e},\n  \"rho_l1_rel\": {:.8e},\n  \"rho_l2_rel\": {:.8e},\n  \"u_l1_rel\": {:.8e},\n  \"u_l2_rel\": {:.8e},\n  \"p_l1_rel\": {:.8e},\n  \"p_l2_rel\": {:.8e},\n  \"mach_l1_rel\": {:.8e},\n  \"mach_l2_rel\": {:.8e},\n  \"m_dot_num\": {},\n  \"m_dot_exact\": {},\n  \"shock_x_num\": {},\n  \"shock_x_exact\": {},\n  \"p02_over_p01_num\": {},\n  \"p02_over_p01_exact\": {}\n}}\n",
        res.preset.as_str(),
        res.flux.as_str(),
        res.recon.as_str(),
        res.gamma,
        res.n_cells,
        res.steps,
        res.t_end,
        res.converged,
        res.mass_cons_err,
        res.mom_cons_err,
        res.energy_cons_err,
        res.err_rho.l1_rel,
        res.err_rho.l2_rel,
        res.err_u.l1_rel,
        res.err_u.l2_rel,
        res.err_p.l1_rel,
        res.err_p.l2_rel,
        res.err_mach.l1_rel,
        res.err_mach.l2_rel,
        res.m_dot_num.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.m_dot_exact.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.shock_x_num.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.shock_x_exact.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.p02_over_p01_num.map_or("null".to_owned(), |v| format!("{v:.8e}")),
        res.p02_over_p01_exact.map_or("null".to_owned(), |v| format!("{v:.8e}")),
    );

    let write_res = (|| -> std::io::Result<()> {
        std::fs::write(&summary_json, json)?;
        let mut cw = BufWriter::new(File::create(&profile_csv)?);
        writeln!(
            cw,
            "x,rho,u,p,T,a,mach,p0,T0,exact_rho,exact_u,exact_p,exact_mach"
        )?;
        for s in &res.samples {
            writeln!(
                cw,
                "{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}",
                s.x, s.rho, s.u, s.p, s.temp_k, s.a, s.mach, s.p0, s.t0,
                s.exact_rho, s.exact_u, s.exact_p, s.exact_mach
            )?;
        }
        cw.flush()?;
        std::fs::write(&html_fa, render_html(&res, true))?;
        std::fs::write(&html_en, render_html(&res, false))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        eprintln!("FAILED: could not write compressible outputs: {e}");
        return ExitCode::FAILURE;
    }

    println!(
        "COMP_ROW preset={} flux={} scheme={} N={} steps={} conv={} rho_L1={:.3}% u_L1={:.3}% p_L1={:.3}% M_L1={:.3}% mass={:.2e} mom={:.2e} E={:.2e}",
        res.preset.as_str(),
        res.flux.as_str(),
        res.recon.as_str(),
        res.n_cells,
        res.steps,
        res.converged,
        res.err_rho.l1_rel * 100.0,
        res.err_u.l1_rel * 100.0,
        res.err_p.l1_rel * 100.0,
        res.err_mach.l1_rel * 100.0,
        res.mass_cons_err,
        res.mom_cons_err,
        res.energy_cons_err
    );
    if let (Some(mn), Some(me)) = (res.m_dot_num, res.m_dot_exact) {
        println!(
            "COMP_NOZZLE m_dot={mn:.4} (exact {me:.4}, err={:.3}%) xs={} (exact {}) p02/p01={} (exact {})",
            res.m_dot_err_rel.unwrap_or(0.0) * 100.0,
            res.shock_x_num.map_or("—".to_owned(), |v| format!("{v:.4}")),
            res.shock_x_exact.map_or("—".to_owned(), |v| format!("{v:.4}")),
            res.p02_over_p01_num.map_or("—".to_owned(), |v| format!("{v:.5}")),
            res.p02_over_p01_exact.map_or("—".to_owned(), |v| format!("{v:.5}")),
        );
    }
    println!("COMP_SUMMARY_JSON: {}", summary_json.display());
    println!("COMP_PROFILE_CSV: {}", profile_csv.display());
    println!("COMP_HTML_FA: {}", html_fa.display());
    println!("COMP_HTML_EN: {}", html_en.display());
    println!("COMP_DONE=PASS");
    ExitCode::SUCCESS
}
