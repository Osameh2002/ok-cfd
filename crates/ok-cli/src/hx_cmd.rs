//! Clean-Room **Double-Pipe Concentric Heat Exchanger (`ok-cfd hx`)** CLI command.
//!
//! Solves `Parallel-Flow`, `Counter-Flow`, or side-by-side `both` using `materials.rs`,
//! verifies cylindrical wall conduction resistance `ln(r_o/r_i)/(2*pi*k_w*L)`, `LMTD`,
//! `UA`, `NTU`, effectiveness `epsilon`, and global energy conservation `< 1e-6`, and exports
//! `hx_profile.csv`, `hx_summary.json`, and 100% offline FA/EN HTML reports with classic
//! *Incropera* dual-curve `<svg>` temperature plots (`T_h(x)`, `T_w(x)`, `T_c(x)`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{
    compare_parallel_vs_counter_hx, solve_double_pipe_hx, HeatExchangerMode, HeatExchangerParams,
    HeatExchangerResult,
};
use serde_json::json;

const RELEASE_LABEL: &str = "v1.0.0";

fn render_hx_svg(res: &HeatExchangerResult, title: &str) -> String {
    let w = 640.0_f64;
    let h = 230.0_f64;
    let ml = 54.0_f64;
    let mr = 24.0_f64;
    let mt = 28.0_f64;
    let mb = 34.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let lx = res.params.length_m.max(1e-9);
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    for s in &res.profile {
        tmin = tmin.min(s.t_cold_k).min(s.t_hot_k);
        tmax = tmax.max(s.t_cold_k).max(s.t_hot_k);
    }
    let pad = (tmax - tmin).max(1.0) * 0.08;
    let y0 = tmin - pad;
    let y1 = tmax + pad;
    let ys = (y1 - y0).max(1e-9);

    let map_x = |x: f64| ml + (x / lx) * pw;
    let map_y = |t: f64| mt + (1.0 - (t - y0) / ys) * ph;

    let mut pts_h = String::new();
    let mut pts_w = String::new();
    let mut pts_c = String::new();
    for s in &res.profile {
        let px = map_x(s.x_m);
        let _ = write!(pts_h, "{px:.1},{:.1} ", map_y(s.t_hot_k));
        let _ = write!(pts_w, "{px:.1},{:.1} ", map_y(s.t_wall_k));
        let _ = write!(pts_c, "{px:.1},{:.1} ", map_y(s.t_cold_k));
    }

    // Subtle horizontal grid lines
    let mut grid = String::new();
    for k in 0..=4 {
        let frac = k as f64 / 4.0;
        let tv = y0 + frac * ys;
        let py = map_y(tv);
        let _ = write!(
            grid,
            "<line x1=\"{ml}\" y1=\"{py:.1}\" x2=\"{:.1}\" y2=\"{py:.1}\" stroke=\"#e2e8f0\" stroke-width=\"1\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.5\" fill=\"#475569\">{tv:.1}</text>",
            ml + pw,
            ml - 6.0,
            py + 3.0
        );
    }

    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0">{grid}<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#dc2626" stroke-width="2.4" points="{pts_h}"/><polyline fill="none" stroke="#64748b" stroke-width="1.4" stroke-dasharray="4,3" points="{pts_w}"/><polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{pts_c}"/><text x="{ml}" y="18" font-family="sans-serif" font-size="12" font-weight="600" fill="#0f172a">{title}</text><text x="{:.1}" y="18" text-anchor="end" font-family="monospace" font-size="10" fill="#334155">Red: T_hot | Dashed: T_wall | Blue: T_cold [K]</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">Axial Position x [m] (0 .. {lx:.2})</text></svg>"##,
        ml + pw,
        ml + 0.5 * pw,
        h - 8.0
    )
}

fn render_hx_html(
    par: Option<&HeatExchangerResult>,
    ctr: Option<&HeatExchangerResult>,
    fa: bool,
) -> String {
    let (dir, hlang, title, subtitle) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش مبدل حرارتی دولوله‌ای استاندارد Incropera ({RELEASE_LABEL})"),
            "اعتبارسنجی پروفیل دمای محوری، مقاومت استوانه‌ای دیواره و مقایسه دقیق با فرمول‌های تحلیلی LMTD و ε-NTU.",
        )
    } else {
        (
            "ltr",
            "en",
            format!("Double-Pipe Heat Exchanger Report — Incropera LMTD & ε-NTU ({RELEASE_LABEL})"),
            "Coupled axisymmetric FVM with exact cylindrical wall conduction resistance ln(r_o/r_i)/(2πk_w L) verified against exact LMTD and ε-NTU theory.",
        )
    };

    let mut svgs = String::new();
    let mut rows = String::new();
    for item in [par, ctr].into_iter().flatten() {
        let lbl = if fa {
            item.params.mode.label_fa()
        } else {
            item.params.mode.label_en()
        };
        svgs.push_str(&render_hx_svg(
            item,
            &format!(
                "{} — ε={:.4} (exact {:.4}), LMTD={:.2} K",
                item.params.mode.label_en(),
                item.effectiveness,
                item.exact.effectiveness,
                item.lmtd_k
            ),
        ));
        let _ = writeln!(
            rows,
            "<tr><td>{lbl}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.1}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.3}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.3}%</td><td class=\"num\">{:.2e}</td></tr>",
            item.t_hot_out_k,
            item.t_cold_out_k,
            item.q_total_w,
            item.lmtd_k,
            item.ntu,
            item.effectiveness,
            item.exact.effectiveness,
            item.effectiveness_err_pct,
            item.energy_imbalance
        );
    }

    let first = ctr.or(par).expect("at least one hx result");
    let gain_note = if let (Some(p), Some(c)) = (par, ctr) {
        let gain = 100.0 * (c.effectiveness - p.effectiveness) / p.effectiveness.max(1e-12);
        if fa {
            format!(
                "<p class=\"gain\">اثبات عددی: در هندسه و دبی یکسان، مبدل ناهمسو (ε = {:.4}) اثر بخشی <strong>+{gain:.2}%</strong> بالاتری از مبدل هم‌جهت (ε = {:.4}) دارد.</p>",
                c.effectiveness, p.effectiveness
            )
        } else {
            format!(
                "<p class=\"gain\">Numerical proof: for identical geometry and flow rates, Counter-Flow (ε = {:.4}) achieves <strong>+{gain:.2}%</strong> higher effectiveness than Parallel-Flow (ε = {:.4}).</p>",
                c.effectiveness, p.effectiveness
            )
        }
    } else {
        String::new()
    };

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}.gain{{background:#ecfdf5;border:1px solid #10b981;border-radius:6px;padding:8px 12px;color:#065f46;font-size:13px}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:6px 7px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}</style>
</head><body><h1>{title}</h1>
<div class="meta">{subtitle}</div>
<div class="meta">Hot: <strong>{}</strong> (Re={:.0}, h_i={:.1} W/m²K) | Cold: <strong>{}</strong> (Re={:.0}, h_o={:.1} W/m²K) | Wall: <strong>{}</strong> (R_wall={:.4e} K/W) | U_o={:.1} W/m²K | UA={:.1} W/K</div>
{gain_note}
<div class="card" dir="ltr">{svgs}</div>
<div class="card"><table>
<tr><th>Mode</th><th>T_h,out [K]</th><th>T_c,out [K]</th><th>Q [W]</th><th>LMTD [K]</th><th>NTU</th><th>ε (FVM)</th><th>ε (Exact)</th><th>Err %</th><th>|Q_h-Q_c|/Q</th></tr>
{rows}
</table></div>
<footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        first.hot_name_en,
        first.re_hot,
        first.h_inner_w_m2k,
        first.cold_name_en,
        first.re_cold,
        first.h_outer_w_m2k,
        first.wall_name_en,
        first.r_wall_k_per_w,
        first.u_o_w_per_m2k,
        first.ua_w_per_k
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_hx_command(
    mode_raw: &str,
    hot_id: &str,
    cold_id: &str,
    wall_id: &str,
    length_m: f64,
    m_dot_hot: f64,
    m_dot_cold: f64,
    t_hot_in: f64,
    t_cold_in: f64,
    nx: usize,
    out_dir: &Path,
    _lang: &str,
) -> ExitCode {
    let mut base = HeatExchangerParams::incropera_default(HeatExchangerMode::CounterFlow);
    base.hot_fluid_id = hot_id.to_owned();
    base.cold_fluid_id = cold_id.to_owned();
    base.wall_solid_id = wall_id.to_owned();
    base.length_m = length_m;
    base.m_dot_hot = m_dot_hot;
    base.m_dot_cold = m_dot_cold;
    base.t_hot_in_k = t_hot_in;
    base.t_cold_in_k = t_cold_in;
    base.nx = nx;

    let (par_res, ctr_res) = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "parallel" | "parallel-flow" => {
            base.mode = HeatExchangerMode::ParallelFlow;
            match solve_double_pipe_hx(&base) {
                Ok(r) => (Some(r), None),
                Err(e) => {
                    eprintln!("FAILED: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        "counter" | "counter-flow" => {
            base.mode = HeatExchangerMode::CounterFlow;
            match solve_double_pipe_hx(&base) {
                Ok(r) => (None, Some(r)),
                Err(e) => {
                    eprintln!("FAILED: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        "both" | "compare" => match compare_parallel_vs_counter_hx(&base) {
            Ok(cmp) => (Some(cmp.parallel), Some(cmp.counter)),
            Err(e) => {
                eprintln!("FAILED: {e}");
                return ExitCode::FAILURE;
            }
        },
        other => {
            eprintln!("FAILED: unsupported --mode '{other}' (use parallel|counter|both)");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    // 1. hx_profile.csv
    let csv_path = out_dir.join("hx_profile.csv");
    if let Err(e) = (|| -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(&csv_path)?);
        writeln!(w, "mode,x_m,t_hot_k,t_wall_k,t_cold_k,q_prime_w_per_m")?;
        for res in [par_res.as_ref(), ctr_res.as_ref()].into_iter().flatten() {
            let m = res.params.mode.as_str();
            for s in &res.profile {
                writeln!(
                    w,
                    "{m},{:.5},{:.4},{:.4},{:.4},{:.3}",
                    s.x_m, s.t_hot_k, s.t_wall_k, s.t_cold_k, s.q_prime_w_per_m
                )?;
            }
        }
        w.flush()
    })() {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    // 2. hx_summary.json
    let to_json = |r: &HeatExchangerResult| {
        json!({
            "mode": r.params.mode.as_str(),
            "hot_fluid": r.params.hot_fluid_id,
            "cold_fluid": r.params.cold_fluid_id,
            "wall_solid": r.params.wall_solid_id,
            "re_hot": r.re_hot,
            "re_cold": r.re_cold,
            "u_o_w_per_m2k": r.u_o_w_per_m2k,
            "ua_w_per_k": r.ua_w_per_k,
            "r_wall_k_per_w": r.r_wall_k_per_w,
            "ntu": r.ntu,
            "t_hot_out_k": r.t_hot_out_k,
            "t_cold_out_k": r.t_cold_out_k,
            "q_total_w": r.q_total_w,
            "lmtd_k": r.lmtd_k,
            "effectiveness": r.effectiveness,
            "effectiveness_exact": r.exact.effectiveness,
            "effectiveness_err_pct": r.effectiveness_err_pct,
            "q_err_pct": r.q_err_pct,
            "lmtd_err_pct": r.lmtd_err_pct,
            "energy_imbalance": r.energy_imbalance,
        })
    };
    let summary = json!({
        "release": RELEASE_LABEL,
        "designed_by": "Osameh Karimi",
        "status": "AnalyticalHeatExchanger",
        "parallel": par_res.as_ref().map(to_json),
        "counter": ctr_res.as_ref().map(to_json),
    });
    let json_path = out_dir.join("hx_summary.json");
    if let Err(e) = std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&summary).unwrap_or_default(),
    ) {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    // 3. Offline FA/EN HTML reports
    let fa_path = out_dir.join("hx_report_fa.html");
    let en_path = out_dir.join("hx_report_en.html");
    if let Err(e) = std::fs::write(
        &fa_path,
        render_hx_html(par_res.as_ref(), ctr_res.as_ref(), true),
    )
    .and_then(|()| {
        std::fs::write(
            &en_path,
            render_hx_html(par_res.as_ref(), ctr_res.as_ref(), false),
        )
    }) {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    for r in [par_res.as_ref(), ctr_res.as_ref()].into_iter().flatten() {
        println!(
            "HX_ROW mode={} hot={} cold={} wall={} T_h_out={:.3}K T_c_out={:.3}K Q={:.1}W LMTD={:.3}K NTU={:.4} eps={:.5} (ex {:.5}, {:.4}%) e_imb={:.2e}",
            r.params.mode.as_str(),
            r.params.hot_fluid_id,
            r.params.cold_fluid_id,
            r.params.wall_solid_id,
            r.t_hot_out_k,
            r.t_cold_out_k,
            r.q_total_w,
            r.lmtd_k,
            r.ntu,
            r.effectiveness,
            r.exact.effectiveness,
            r.effectiveness_err_pct,
            r.energy_imbalance
        );
    }
    println!("HX_PROFILE_CSV: {}", csv_path.display());
    println!("HX_SUMMARY_JSON: {}", json_path.display());
    println!("HX_HTML_FA: {}", fa_path.display());
    println!("HX_HTML_EN: {}", en_path.display());
    println!("HX_DONE=PASS");
    ExitCode::SUCCESS
}
