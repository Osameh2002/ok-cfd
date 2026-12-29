//! Clean-Room **Finned Heat Sink CHT + Pareto Front** CLI command (`ok-cfd heatsink`),
//! exporting `heatsink_summary.json`, `heatsink_pareto.csv`, `heatsink_field.csv`, and
//! 100% offline FA/EN HTML reports with `<svg>` Pareto chart + base temperature profile
//! + Copper vs Aluminum comparison table (zero `http://`/`https://`, zero `xmlns`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{
    run_heatsink_pareto_sweep, solve_finned_heatsink_cht, BaseThermalBc, HeatSinkParams,
    HeatSinkParetoReport, HeatSinkResult, ParetoDesignPoint,
};
use serde_json::json;

const RELEASE_LABEL: &str = "v1.2.0";

fn render_pareto_svg(points: &[ParetoDesignPoint], pareto_idx: &[usize]) -> String {
    let w = 660.0_f64;
    let h = 260.0_f64;
    let ml = 70.0_f64;
    let mr = 26.0_f64;
    let mt = 28.0_f64;
    let mb = 44.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    if points.is_empty() {
        return "<svg viewBox=\"0 0 660 60\" width=\"100%\"><text x=\"16\" y=\"34\">No Pareto data</text></svg>".to_owned();
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for p in points {
        xmin = xmin.min(p.w_pump_w);
        xmax = xmax.max(p.w_pump_w);
        ymin = ymin.min(p.r_th_k_per_w);
        ymax = ymax.max(p.r_th_k_per_w);
    }
    let xspan = (xmax - xmin).max(1e-9);
    let yspan = (ymax - ymin).max(1e-9);
    let xlo = (xmin - 0.08 * xspan).max(0.0);
    let xhi = xmax + 0.08 * xspan;
    let ylo = (ymin - 0.10 * yspan).max(0.0);
    let yhi = ymax + 0.10 * yspan;
    let dx = (xhi - xlo).max(1e-9);
    let dy = (yhi - ylo).max(1e-9);

    let to_xy = |wp: f64, rth: f64| -> (f64, f64) {
        (
            ml + ((wp - xlo) / dx) * pw,
            mt + (1.0 - (rth - ylo) / dy) * ph,
        )
    };

    let mut poly = String::new();
    for (k, &idx) in pareto_idx.iter().enumerate() {
        let p = &points[idx];
        let (px, py) = to_xy(p.w_pump_w, p.r_th_k_per_w);
        if k > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
    }

    let mut dots = String::new();
    for p in points {
        let (px, py) = to_xy(p.w_pump_w, p.r_th_k_per_w);
        let fill = if p.solid_id.contains("copper") {
            "#d97706"
        } else {
            "#2563eb"
        };
        let stroke = if p.is_pareto { "#16a34a" } else { "#64748b" };
        let r = if p.is_pareto { 5.2 } else { 3.5 };
        let sw = if p.is_pareto { 2.0 } else { 1.0 };
        let _ = write!(
            dots,
            "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"{r:.1}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw:.1}\"/>"
        );
    }

    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#16a34a" stroke-width="2.2" stroke-dasharray="6,3" points="{poly}"/>{dots}<text x="{ml}" y="17" font-family="sans-serif" font-size="11.5" font-weight="600" fill="#0f172a">Pareto Front: Thermal Resistance R_th [K/W] vs Pumping Power W_pump [W] (Blue=Al, Amber=Cu, Green=Pareto)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">W_pump [W/m] ({xlo:.3e} .. {xhi:.3e})</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.4}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.4}</text></svg>"##,
        ml + 0.5 * pw,
        h - 10.0,
        ml - 6.0,
        mt + 10.0,
        ml - 6.0,
        mt + ph
    )
}

fn render_base_temp_svg(res: &HeatSinkResult) -> String {
    let w = 660.0_f64;
    let h = 220.0_f64;
    let ml = 70.0_f64;
    let mr = 24.0_f64;
    let mt = 26.0_f64;
    let mb = 38.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    if res.base_profile.len() < 2 {
        return String::new();
    }
    let xmin = res.base_profile.first().map_or(0.0, |p| p.0);
    let xmax = res.base_profile.last().map_or(1.0, |p| p.0);
    let dx = (xmax - xmin).max(1e-12);
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &(_, t) in &res.base_profile {
        ymin = ymin.min(t);
        ymax = ymax.max(t);
    }
    let span = (ymax - ymin).max(1e-3);
    let ylo = ymin - 0.08 * span;
    let yhi = ymax + 0.08 * span;
    let dy = (yhi - ylo).max(1e-6);

    let mut poly = String::new();
    for (i, &(x, t)) in res.base_profile.iter().enumerate() {
        let px = ml + ((x - xmin) / dx) * pw;
        let py = mt + (1.0 - (t - ylo) / dy) * ph;
        if i > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
    }
    // Draw fin footprint shading strips
    let mut fin_rects = String::new();
    for (x0, x1) in res.params.fin_intervals() {
        let rx = ml + ((x0 - xmin) / dx).clamp(0.0, 1.0) * pw;
        let rw = (((x1 - x0) / dx) * pw).max(1.0);
        let _ = write!(
            fin_rects,
            "<rect x=\"{rx:.1}\" y=\"{mt:.1}\" width=\"{rw:.1}\" height=\"{ph:.1}\" fill=\"#fde68a\" opacity=\"0.45\"/>"
        );
    }
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0">{fin_rects}<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{poly}"/><text x="{ml}" y="17" font-family="sans-serif" font-size="11" font-weight="600" fill="#0f172a">Base Surface Temperature T_base(x) [K] ({}, n_fins={}, shaded = fin footprints)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">x [m] (0 .. {:.3})</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.2} K</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.2} K</text></svg>"##,
        res.params.solid_id,
        res.params.n_fins,
        ml + 0.5 * pw,
        h - 10.0,
        res.params.channel_length,
        ml - 6.0,
        mt + 10.0,
        ml - 6.0,
        mt + ph
    )
}

fn render_heatsink_html(
    points: &[ParetoDesignPoint],
    pareto_idx: &[usize],
    rep: &HeatSinkResult,
    fa: bool,
) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش هیت‌سینک پره‌دار CHT و مرز پارتو ({RELEASE_LABEL})"),
            "مدل یکپارچه میانگین همساز CHT روی مش منطبق بر پره‌ها (u=0 در جامد، در واحد عمق ۱ متر — per unit depth 1 m)؛ مقایسه مس در برابر آلومینیوم و بهینه‌سازی دوقطبی R_th در برابر W_pump.",
        )
    } else {
        (
            "ltr",
            "en",
            format!("Finned Heat Sink CHT & Pareto Front Report ({RELEASE_LABEL})"),
            "Monolithic harmonic-mean 2D CHT on body-fitted finned channel (u=0 in solid; all powers Q, W_pump and R_th reported per unit depth (1 m)); Copper vs Aluminum comparison and Pareto front minimizing R_th vs W_pump.",
        )
    };
    let pareto_svg = render_pareto_svg(points, pareto_idx);
    let temp_svg = render_base_temp_svg(rep);

    let mut rows = String::new();
    for p in points {
        let cls = if p.is_pareto { " class=\"ok\"" } else { "" };
        let tag = if p.is_pareto { "PARETO" } else { "dom" };
        let _ = writeln!(
            rows,
            "<tr{cls}><td>{}</td><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{:.4}</td><td class=\"num\">{:.3}</td><td class=\"num\">{:.6}</td><td class=\"num\">{:.3e}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2e}</td><td class=\"num\">{:.2e}</td><td>{tag}</td></tr>",
            p.id,
            p.solid_id,
            p.n_fins,
            p.h_fin_m,
            p.u_in,
            p.r_th_k_per_w,
            p.w_pump_w,
            p.t_base_max_k,
            p.t_bulk_out_k,
            p.delta_p_pa,
            p.nu_avg,
            p.energy_imbalance,
            p.flux_jump_rel
        );
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:5px 7px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}.ok{{background:#dcfce7;font-weight:600}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Designs: <strong>{}</strong> | Pareto optimal: <strong>{}</strong> | Fluid: <strong>{}</strong> | Best R_th: <strong>{:.6} K/W</strong> (T_base_max={:.2} K)</div>
<div class="meta">{note}</div>
<div class="card" dir="ltr">{pareto_svg}{temp_svg}</div>
<div class="card"><table>
<tr><th>#</th><th>Solid</th><th>n_fins</th><th>h_fin [m]</th><th>U_in [m/s]</th><th>R_th [K/W (per 1 m depth)]</th><th>W_pump [W (per 1 m depth)]</th><th>T_base_max [K]</th><th>T_bulk_out [K]</th><th>dP [Pa]</th><th>Nu_avg</th><th>e_imb</th><th>flux_jump</th><th>Front</th></tr>
{rows}
</table></div><footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        points.len(),
        pareto_idx.len(),
        rep.params.fluid_id,
        rep.r_th_k_per_w,
        rep.t_base_max_k
    )
}

fn write_outputs(
    out_dir: &Path,
    points: &[ParetoDesignPoint],
    pareto_idx: &[usize],
    rep: &HeatSinkResult,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    // 1. heatsink_pareto.csv
    let csv_path = out_dir.join("heatsink_pareto.csv");
    {
        let mut w = BufWriter::new(File::create(&csv_path).map_err(|e| e.to_string())?);
        writeln!(
            w,
            "id,solid_id,fluid_id,n_fins,h_fin_m,t_fin_m,u_in,r_th_k_per_w,w_pump_w,t_base_max_k,t_bulk_out_k,delta_p_pa,nu_avg,energy_imbalance,flux_jump_rel,mass_imbalance,is_pareto"
        )
        .map_err(|e| e.to_string())?;
        for p in points {
            writeln!(
                w,
                "{},{},{},{},{:.6e},{:.6e},{:.6e},{:.8e},{:.8e},{:.6},{:.6},{:.6e},{:.6},{:.3e},{:.3e},{:.3e},{}",
                p.id,
                p.solid_id,
                p.fluid_id,
                p.n_fins,
                p.h_fin_m,
                p.t_fin_m,
                p.u_in,
                p.r_th_k_per_w,
                p.w_pump_w,
                p.t_base_max_k,
                p.t_bulk_out_k,
                p.delta_p_pa,
                p.nu_avg,
                p.energy_imbalance,
                p.flux_jump_rel,
                p.mass_imbalance,
                p.is_pareto
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 2. heatsink_field.csv (2D cell centers ready for visualization/post-processing)
    let field_path = out_dir.join("heatsink_field.csv");
    {
        let mut w = BufWriter::new(File::create(&field_path).map_err(|e| e.to_string())?);
        writeln!(w, "x,y,is_solid,u,v,p,temp_k").map_err(|e| e.to_string())?;
        for c in &rep.cells {
            writeln!(
                w,
                "{:.6e},{:.6e},{},{:.6e},{:.6e},{:.6e},{:.6}",
                c.x, c.y, c.is_solid as u8, c.u, c.v, c.p, c.temp_k
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // 3. heatsink_summary.json
    let json_path = out_dir.join("heatsink_summary.json");
    let summary = json!({
        "release": RELEASE_LABEL,
        "designed_by": "Osameh Karimi",
        "designs_evaluated": points.len(),
        "pareto_count": pareto_idx.len(),
        "representative": {
            "solid_id": rep.params.solid_id,
            "fluid_id": rep.params.fluid_id,
            "n_fins": rep.params.n_fins,
            "h_fin_m": rep.params.h_fin,
            "u_in": rep.params.u_in,
            "r_th_k_per_w": rep.r_th_k_per_w,
            "w_pump_w": rep.w_pump_w,
            "t_base_max_k": rep.t_base_max_k,
            "t_bulk_out_k": rep.t_bulk_out_k,
            "delta_p_pa": rep.delta_p_pa,
            "nu_avg": rep.nu_avg,
            "q_total_w": rep.q_total_w,
            "energy_imbalance": rep.energy_imbalance,
            "flux_jump_rel": rep.flux_jump_rel,
            "mass_imbalance": rep.mass_imbalance,
            "flow_converged": rep.flow_converged,
            "energy_converged": rep.energy_converged,
        },
        "pareto_front": pareto_idx.iter().map(|&i| {
            let p = &points[i];
            json!({
                "id": p.id,
                "solid_id": p.solid_id,
                "n_fins": p.n_fins,
                "h_fin_m": p.h_fin_m,
                "u_in": p.u_in,
                "r_th_k_per_w": p.r_th_k_per_w,
                "w_pump_w": p.w_pump_w,
                "t_base_max_k": p.t_base_max_k,
                "delta_p_pa": p.delta_p_pa,
            })
        }).collect::<Vec<_>>(),
    });
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    // 4. Offline FA/EN HTML reports
    let fa_path = out_dir.join("heatsink_report_fa.html");
    let en_path = out_dir.join("heatsink_report_en.html");
    std::fs::write(
        &fa_path,
        render_heatsink_html(points, pareto_idx, rep, true),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(
        &en_path,
        render_heatsink_html(points, pareto_idx, rep, false),
    )
    .map_err(|e| e.to_string())?;

    println!("HEATSINK_SUMMARY_JSON: {}", json_path.display());
    println!("HEATSINK_PARETO_CSV: {}", csv_path.display());
    println!("HEATSINK_FIELD_CSV: {}", field_path.display());
    println!("HEATSINK_HTML_FA: {}", fa_path.display());
    println!("HEATSINK_HTML_EN: {}", en_path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_heatsink_command(
    pareto: bool,
    solid_id: &str,
    fluid_id: &str,
    n_fins: usize,
    h_fin: f64,
    t_fin: f64,
    t_base: f64,
    u_in: f64,
    q_base: f64,
    t_base_k: Option<f64>,
    out_dir: &Path,
) -> ExitCode {
    let base_bc = match t_base_k {
        Some(tb) => BaseThermalBc::FixedTemperature(tb),
        None => BaseThermalBc::FixedHeatFlux(q_base),
    };
    let params = HeatSinkParams {
        n_fins,
        h_fin,
        t_fin,
        t_base,
        u_in,
        base_bc,
        solid_id: solid_id.to_owned(),
        fluid_id: fluid_id.to_owned(),
        ..HeatSinkParams::default()
    };

    if pareto {
        let report: HeatSinkParetoReport = match run_heatsink_pareto_sweep(
            &params,
            &["aluminum_6061", "copper_pure"],
            &[2, 4, 6],
            &[0.40, 0.70],
            &[0.025, 0.055],
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FAILED: {e}");
                return ExitCode::FAILURE;
            }
        };
        for p in &report.points {
            println!(
                "HEATSINK_ROW id={:2} solid={:<13} fins={} h_fin={:.4} u_in={:.3} | R_th={:.6} W_pump={:.3e} T_max={:.2}K T_out={:.2}K dP={:.2}Pa Nu={:.2} e_imb={:.2e} jump={:.2e} pareto={}",
                p.id,
                p.solid_id,
                p.n_fins,
                p.h_fin_m,
                p.u_in,
                p.r_th_k_per_w,
                p.w_pump_w,
                p.t_base_max_k,
                p.t_bulk_out_k,
                p.delta_p_pa,
                p.nu_avg,
                p.energy_imbalance,
                p.flux_jump_rel,
                p.is_pareto
            );
        }
        if let Err(e) = write_outputs(
            out_dir,
            &report.points,
            &report.pareto_indices,
            &report.representative_result,
        ) {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
        println!(
            "HEATSINK_DONE=PASS (mode=pareto, designs={}, pareto_front={})",
            report.points.len(),
            report.pareto_indices.len()
        );
        ExitCode::SUCCESS
    } else {
        let res = match solve_finned_heatsink_cht(&params) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("FAILED: {e}");
                return ExitCode::FAILURE;
            }
        };
        println!(
            "HEATSINK_SINGLE solid={} fluid={} fins={} h_fin={:.4} u_in={:.3} cells={} | R_th={:.6} W_pump={:.3e} T_max={:.2}K T_out={:.2}K dP={:.2}Pa Nu={:.2} e_imb={:.2e} jump={:.2e} mass={:.2e}",
            res.params.solid_id,
            res.params.fluid_id,
            res.params.n_fins,
            res.params.h_fin,
            res.params.u_in,
            res.n_cells_total,
            res.r_th_k_per_w,
            res.w_pump_w,
            res.t_base_max_k,
            res.t_bulk_out_k,
            res.delta_p_pa,
            res.nu_avg,
            res.energy_imbalance,
            res.flux_jump_rel,
            res.mass_imbalance
        );
        let pt = ParetoDesignPoint {
            id: 1,
            solid_id: res.params.solid_id.clone(),
            fluid_id: res.params.fluid_id.clone(),
            n_fins: res.params.n_fins,
            h_fin_m: res.params.h_fin,
            t_fin_m: res.params.t_fin,
            u_in: res.params.u_in,
            r_th_k_per_w: res.r_th_k_per_w,
            w_pump_w: res.w_pump_w,
            t_base_max_k: res.t_base_max_k,
            t_bulk_out_k: res.t_bulk_out_k,
            delta_p_pa: res.delta_p_pa,
            nu_avg: res.nu_avg,
            energy_imbalance: res.energy_imbalance,
            flux_jump_rel: res.flux_jump_rel,
            mass_imbalance: res.mass_imbalance,
            is_pareto: true,
        };
        if let Err(e) = write_outputs(out_dir, &[pt], &[0], &res) {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
        println!("HEATSINK_DONE=PASS (mode=single)");
        ExitCode::SUCCESS
    }
}
