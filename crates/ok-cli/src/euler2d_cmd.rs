//! Clean-Room **2D Compressible Euler** CLI runner (`ok-cfd euler2d`), exporting
//! `euler2d_field.csv`, `euler2d_summary.json`, and 100% offline FA/EN HTML reports
//! with embedded `<svg>` 2D Mach / pressure contour maps and exact `theta-beta-M` comparison table.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_solver::{
    solve_euler2d, Euler2dConfig, Euler2dLimiter, Euler2dPreset, Euler2dResult, FluxScheme,
};
use serde_json::json;

const RELEASE_LABEL: &str = "v1.1.0";

/// Viridis-inspired clean scientific colormap `[r, g, b]` for `t in [0, 1]`.
fn color_ramp(t: f64) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    const STOPS: [(f64, u8, u8, u8); 5] = [
        (0.00, 30, 58, 138),  // deep navy
        (0.25, 14, 116, 144), // teal
        (0.50, 34, 197, 94),  // emerald
        (0.75, 234, 179, 8),  // amber
        (1.00, 220, 38, 38),  // crimson
    ];
    for w in STOPS.windows(2) {
        if t >= w[0].0 && t <= w[1].0 {
            let f = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-9);
            let r = w[0].1 as f64 + f * (w[1].1 as f64 - w[0].1 as f64);
            let g = w[0].2 as f64 + f * (w[1].2 as f64 - w[0].2 as f64);
            let b = w[0].3 as f64 + f * (w[1].3 as f64 - w[0].3 as f64);
            return (r.round() as u8, g.round() as u8, b.round() as u8);
        }
    }
    (220, 38, 38)
}

/// Render an offline `<svg>` 2D field heatmap (downsampled cleanly to <= 75x36 rects for compact HTML).
fn render_contour_svg(
    res: &Euler2dResult,
    title: &str,
    vmin: f64,
    vmax: f64,
    val_fn: impl Fn(&ok_solver::Euler2dCell) -> f64,
) -> String {
    let w = 680.0_f64;
    let h = 250.0_f64;
    let ml = 46.0_f64;
    let mr = 74.0_f64;
    let mt = 26.0_f64;
    let mb = 32.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let nx = res.config.nx;
    let ny = res.config.ny;
    let sx = (nx / 72).max(1);
    let sy = (ny / 36).max(1);
    let span = (vmax - vmin).max(1e-9);

    let mut rects = String::with_capacity(65_536);
    let dx_dom = res.domain_lx / nx as f64;
    let y_min = res.domain_y_min;
    let y_span = (res.domain_ly - y_min).max(1e-9);
    let rw = ((dx_dom * sx as f64) / res.domain_lx) * pw + 0.4;
    for j in (0..ny).step_by(sy) {
        for i in (0..nx).step_by(sx) {
            let c = &res.cells[j * nx + i];
            let v = val_fn(c);
            let t = (v - vmin) / span;
            let (r, g, b) = color_ramp(t);
            let y_top_next = if j + sy < ny {
                res.cells[(j + sy) * nx + i].y
            } else {
                res.domain_ly
            };
            let dy_cell = (y_top_next - c.y).abs().max(y_span / ny as f64);
            let px = ml + ((c.x - 0.5 * dx_dom).max(0.0) / res.domain_lx) * pw;
            let rh = ((dy_cell / y_span) * ph).max(1.2) + 0.5;
            let py = mt + (1.0 - ((c.y - y_min) / y_span).clamp(0.0, 1.0)) * ph - 0.5 * rh;
            let _ = write!(
                rects,
                "<rect x=\"{px:.1}\" y=\"{py:.1}\" width=\"{rw:.1}\" height=\"{rh:.1}\" fill=\"rgb({r},{g},{b})\"/>"
            );
        }
    }

    // Colorbar legend on right
    let mut bar = String::new();
    let bx = ml + pw + 12.0;
    for k in 0..20 {
        let tf = k as f64 / 19.0;
        let (r, g, b) = color_ramp(tf);
        let by = mt + (1.0 - tf) * ph - (ph / 20.0);
        let _ = write!(
            bar,
            "<rect x=\"{bx:.1}\" y=\"{:.1}\" width=\"12\" height=\"{:.1}\" fill=\"rgb({r},{g},{b})\"/>",
            by.max(mt),
            ph / 20.0 + 0.5
        );
    }

    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#0f172a;border:1px solid #334155;border-radius:6px;margin:6px 0">{rects}<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#cbd5e1" stroke-width="1.2"/>{bar}<text x="{ml}" y="17" font-family="sans-serif" font-size="11.5" font-weight="600" fill="#f8fafc">{title}</text><text x="{:.1}" y="{:.1}" font-family="monospace" font-size="9.5" fill="#e2e8f0">{vmax:.3}</text><text x="{:.1}" y="{:.1}" font-family="monospace" font-size="9.5" fill="#e2e8f0">{vmin:.3}</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#cbd5e1">x [m] (0 .. {:.2})</text></svg>"##,
        bx + 16.0,
        mt + 10.0,
        bx + 16.0,
        mt + ph,
        ml + 0.5 * pw,
        h - 8.0,
        res.domain_lx
    )
}

fn render_euler2d_html(res: &Euler2dResult, fa: bool) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!(
                "گزارش حلگر ۲بعدی اویلر تراکم‌پذیر — {} ({RELEASE_LABEL})",
                res.config.preset.label_fa()
            ),
            "مقایسه مستقیم با معادله تحلیلی دقیق θ-β-M و روابط Rankine-Hugoniot مایل (وضعیت علمی: AnalyticalEuler).",
        )
    } else {
        (
            "ltr",
            "en",
            format!(
                "2D Compressible Euler Report — {} ({RELEASE_LABEL})",
                res.config.preset.label_en()
            ),
            "Direct comparison against exact θ-β-M and oblique Rankine-Hugoniot theory (Honest status: AnalyticalEuler).",
        )
    };
    let svg_m = render_contour_svg(
        res,
        "2D Mach Number M(x, y)",
        res.mach_min,
        res.mach_max,
        |c| c.mach,
    );
    let svg_p = render_contour_svg(
        res,
        "2D Static Pressure Ratio p / p_∞ (x, y)",
        res.p_ratio_min,
        res.p_ratio_max,
        |c| c.p_over_pinf,
    );

    let mut rows = String::new();
    let add_row = |buf: &mut String, name: &str, m: ok_solver::Euler2dMetricPair| {
        let _ = writeln!(
            buf,
            "<tr><td>{name}</td><td class=\"num\">{:.5}</td><td class=\"num\">{:.5}</td><td class=\"num\">{:.3}%</td></tr>",
            m.sim, m.exact, m.err_pct
        );
    };
    if let Some(b) = res.beta_deg {
        add_row(&mut rows, "Shock angle β [deg]", b);
    }
    if let Some(xi) = res.x_imp {
        add_row(&mut rows, "Impingement x_imp [m]", xi);
    }
    if let Some(m2) = res.region2_mach {
        add_row(&mut rows, "Region 2 Mach M_2", m2);
    }
    if let Some(p2) = res.region2_p_ratio {
        add_row(&mut rows, "Region 2 p_2 / p_1", p2);
    }
    if let Some(pm) = res.prandtl_meyer {
        add_row(&mut rows, "Leading Mach angle μ_1 [deg]", pm.mu1_deg);
        add_row(&mut rows, "Trailing Mach angle μ_2 [deg]", pm.mu2_deg);
    }
    if let Some(da) = res.diamond_aero {
        add_row(&mut rows, "Lift Coefficient C_l", da.cl);
        add_row(&mut rows, "Wave Drag Coefficient C_d,wave", da.cd_wave);
        add_row(&mut rows, "Lift-to-Drag Ratio L/D", da.l_over_d);
        add_row(&mut rows, "Face 1 (Upper-Front) p/p_∞", da.p_faces[0]);
        add_row(&mut rows, "Face 2 (Upper-Rear) p/p_∞", da.p_faces[1]);
        add_row(&mut rows, "Face 3 (Lower-Front) p/p_∞", da.p_faces[2]);
        add_row(&mut rows, "Face 4 (Lower-Rear) p/p_∞", da.p_faces[3]);
    }
    add_row(
        &mut rows,
        &format!("{} Mach", res.target_region_label),
        res.mach_down,
    );
    add_row(
        &mut rows,
        &format!("{} p / p_1", res.target_region_label),
        res.p_ratio,
    );
    add_row(
        &mut rows,
        &format!("{} T / T_1", res.target_region_label),
        res.t_ratio,
    );
    add_row(
        &mut rows,
        &format!("{} ρ / ρ_1", res.target_region_label),
        res.rho_ratio,
    );
    add_row(
        &mut rows,
        &format!("{} p_0 / p_01", res.target_region_label),
        res.p0_ratio,
    );

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}table{{width:100%;border-collapse:collapse;font-size:12.5px}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Preset: <strong>{}</strong> | M_∞ = <strong>{:.3}</strong> | θ = <strong>{:.2}°</strong> | γ = <strong>{:.3}</strong> | Grid: <strong>{}×{}</strong> | Flux: <strong>{}</strong> | Steps: <strong>{}</strong> | Conv: <strong>{}</strong></div>
<div class="meta">{note}</div>
<div class="card" dir="ltr">{svg_m}{svg_p}</div>
<div class="card"><table>
<tr><th>Quantity</th><th>Simulated (2D FVM)</th><th>Exact (θ-β-M / RH)</th><th>Rel Error</th></tr>
{rows}
</table></div><footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer></body></html>"#,
        res.config.preset.as_str(),
        res.config.mach_inf,
        res.config.theta_deg,
        res.config.gamma,
        res.config.nx,
        res.config.ny,
        res.config.flux.as_str(),
        res.steps,
        res.converged
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_euler2d_command(
    preset_raw: &str,
    mach: Option<f64>,
    theta: Option<f64>,
    tc: Option<f64>,
    polar: Option<&str>,
    nx: Option<usize>,
    ny: Option<usize>,
    flux_raw: &str,
    out_dir: &Path,
    _lang: &str,
) -> ExitCode {
    let preset = match Euler2dPreset::parse(preset_raw) {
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
    let mut cfg = match preset {
        Euler2dPreset::Wedge => Euler2dConfig::wedge_default(),
        Euler2dPreset::ShockReflection => Euler2dConfig::shock_reflection_default(),
        Euler2dPreset::ExpansionFan => Euler2dConfig::expansion_fan_default(),
        Euler2dPreset::DiamondAirfoil => Euler2dConfig::diamond_airfoil_default(4.0),
    };
    if let Some(m) = mach {
        cfg.mach_inf = m;
    }
    if let Some(th) = theta {
        cfg.theta_deg = th;
    }
    if let Some(t) = tc {
        cfg.thickness_ratio = t;
    }
    if let Some(v) = nx {
        cfg.nx = v;
    }
    if let Some(v) = ny {
        cfg.ny = v;
    }
    cfg.flux = flux;
    cfg.limiter = Euler2dLimiter::Minmod;

    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    // Optional short polar sweep for supersonic diamond airfoil (e.g. `--polar 0,2,4`)
    if preset == Euler2dPreset::DiamondAirfoil {
        if let Some(polar_s) = polar {
            let angles: Vec<f64> = polar_s
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .collect();
            if !angles.is_empty() {
                let polar_csv = out_dir.join("diamond_polar.csv");
                if let Ok(mut pw) = File::create(&polar_csv).map(BufWriter::new) {
                    let _ = writeln!(
                        pw,
                        "aoa_deg,cl_sim,cl_exact,cl_err_pct,cd_wave_sim,cd_wave_exact,cd_err_pct,ld_sim,ld_exact"
                    );
                    for &a in &angles {
                        let mut pcfg = cfg;
                        pcfg.theta_deg = a;
                        if let Ok(pres) = solve_euler2d(&pcfg) {
                            if let Some(da) = pres.diamond_aero {
                                let _ = writeln!(
                                    pw,
                                    "{a:.2},{:.5},{:.5},{:.3},{:.5},{:.5},{:.3},{:.4},{:.4}",
                                    da.cl.sim,
                                    da.cl.exact,
                                    da.cl.err_pct,
                                    da.cd_wave.sim,
                                    da.cd_wave.exact,
                                    da.cd_wave.err_pct,
                                    da.l_over_d.sim,
                                    da.l_over_d.exact
                                );
                                println!(
                                    "DIAMOND_POLAR aoa={a:.2}° Cl={:.5} (ex {:.5}, {:.2}%) Cd_wave={:.5} (ex {:.5}, {:.2}%) L/D={:.3} (ex {:.3})",
                                    da.cl.sim, da.cl.exact, da.cl.err_pct, da.cd_wave.sim, da.cd_wave.exact, da.cd_wave.err_pct, da.l_over_d.sim, da.l_over_d.exact
                                );
                            }
                        }
                    }
                    let _ = pw.flush();
                }
                if let Some(&last_a) = angles.last() {
                    cfg.theta_deg = last_a;
                }
            }
        }
    }

    let res = match solve_euler2d(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };

    // 1. euler2d_field.csv
    let field_path = out_dir.join("euler2d_field.csv");
    if let Err(e) = (|| -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(&field_path)?);
        writeln!(w, "x,y,rho,u,v,p,temp_k,mach,p_over_pinf")?;
        for c in &res.cells {
            writeln!(
                w,
                "{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.4},{:.6},{:.6}",
                c.x, c.y, c.rho, c.u, c.v, c.p, c.temp_k, c.mach, c.p_over_pinf
            )?;
        }
        w.flush()
    })() {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    // 2. euler2d_summary.json
    let json_path = out_dir.join("euler2d_summary.json");
    let summary = json!({
        "release": RELEASE_LABEL,
        "designed_by": "Osameh Karimi",
        "status": "AnalyticalEuler",
        "preset": res.config.preset.as_str(),
        "mach_inf": res.config.mach_inf,
        "theta_deg": res.config.theta_deg,
        "gamma": res.config.gamma,
        "nx": res.config.nx,
        "ny": res.config.ny,
        "flux": res.config.flux.as_str(),
        "steps": res.steps,
        "converged": res.converged,
        "final_res_rho": res.final_res_rho,
        "beta_deg": res.beta_deg.map(|m| json!({"sim": m.sim, "exact": m.exact, "err_pct": m.err_pct})),
        "x_imp": res.x_imp.map(|m| json!({"sim": m.sim, "exact": m.exact, "err_pct": m.err_pct})),
        "target_region": res.target_region_label,
        "mach_down": {"sim": res.mach_down.sim, "exact": res.mach_down.exact, "err_pct": res.mach_down.err_pct},
        "p_ratio": {"sim": res.p_ratio.sim, "exact": res.p_ratio.exact, "err_pct": res.p_ratio.err_pct},
        "t_ratio": {"sim": res.t_ratio.sim, "exact": res.t_ratio.exact, "err_pct": res.t_ratio.err_pct},
        "rho_ratio": {"sim": res.rho_ratio.sim, "exact": res.rho_ratio.exact, "err_pct": res.rho_ratio.err_pct},
        "p0_ratio": {"sim": res.p0_ratio.sim, "exact": res.p0_ratio.exact, "err_pct": res.p0_ratio.err_pct},
        "prandtl_meyer": res.prandtl_meyer.map(|pm| json!({
            "mu1_deg": {"sim": pm.mu1_deg.sim, "exact": pm.mu1_deg.exact, "err_pct": pm.mu1_deg.err_pct},
            "mu2_deg": {"sim": pm.mu2_deg.sim, "exact": pm.mu2_deg.exact, "err_pct": pm.mu2_deg.err_pct},
        })),
        "diamond_aero": res.diamond_aero.map(|da| json!({
            "tc_ratio": da.exact.tc_ratio,
            "aoa_deg": da.exact.aoa_deg,
            "cl": {"sim": da.cl.sim, "exact": da.cl.exact, "err_pct": da.cl.err_pct},
            "cd_wave": {"sim": da.cd_wave.sim, "exact": da.cd_wave.exact, "err_pct": da.cd_wave.err_pct},
            "l_over_d": {"sim": da.l_over_d.sim, "exact": da.l_over_d.exact, "err_pct": da.l_over_d.err_pct},
            "p_faces": da.p_faces.iter().map(|m| json!({"sim": m.sim, "exact": m.exact, "err_pct": m.err_pct})).collect::<Vec<_>>(),
        })),
    });
    if let Err(e) = std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&summary).unwrap_or_default(),
    ) {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    // 3. Offline FA/EN HTML reports
    let fa_path = out_dir.join("euler2d_report_fa.html");
    let en_path = out_dir.join("euler2d_report_en.html");
    if let Err(e) = std::fs::write(&fa_path, render_euler2d_html(&res, true))
        .and_then(|()| std::fs::write(&en_path, render_euler2d_html(&res, false)))
    {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    let extra = if let Some(b) = res.beta_deg {
        format!(
            "beta={:.3}° (exact {:.3}°, err={:.3}%)",
            b.sim, b.exact, b.err_pct
        )
    } else if let Some(xi) = res.x_imp {
        format!(
            "x_imp={:.4} (exact {:.4}, err={:.3}%)",
            xi.sim, xi.exact, xi.err_pct
        )
    } else if let Some(pm) = res.prandtl_meyer {
        format!(
            "mu1={:.3}° (ex {:.3}°, {:.2}%) mu2={:.3}° (ex {:.3}°, {:.2}%)",
            pm.mu1_deg.sim,
            pm.mu1_deg.exact,
            pm.mu1_deg.err_pct,
            pm.mu2_deg.sim,
            pm.mu2_deg.exact,
            pm.mu2_deg.err_pct
        )
    } else if let Some(da) = res.diamond_aero {
        format!(
            "Cl={:.5} (ex {:.5}, {:.2}%) Cd_wave={:.5} (ex {:.5}, {:.2}%) L/D={:.3} (ex {:.3})",
            da.cl.sim,
            da.cl.exact,
            da.cl.err_pct,
            da.cd_wave.sim,
            da.cd_wave.exact,
            da.cd_wave.err_pct,
            da.l_over_d.sim,
            da.l_over_d.exact
        )
    } else {
        String::new()
    };
    println!(
        "EULER2D_ROW preset={} M_inf={:.2} theta={:.2}° grid={}x{} flux={} steps={} conv={} res={:.2e} | {extra} | M_down={:.4} (ex {:.4}, {:.3}%) p/p1={:.4} (ex {:.4}, {:.3}%) T/T1={:.4} (ex {:.4}, {:.3}%) rho/rho1={:.4} (ex {:.4}, {:.3}%) p0/p01={:.5} (ex {:.5}, {:.3}%)",
        res.config.preset.as_str(),
        res.config.mach_inf,
        res.config.theta_deg,
        res.config.nx,
        res.config.ny,
        res.config.flux.as_str(),
        res.steps,
        res.converged,
        res.final_res_rho,
        res.mach_down.sim,
        res.mach_down.exact,
        res.mach_down.err_pct,
        res.p_ratio.sim,
        res.p_ratio.exact,
        res.p_ratio.err_pct,
        res.t_ratio.sim,
        res.t_ratio.exact,
        res.t_ratio.err_pct,
        res.rho_ratio.sim,
        res.rho_ratio.exact,
        res.rho_ratio.err_pct,
        res.p0_ratio.sim,
        res.p0_ratio.exact,
        res.p0_ratio.err_pct
    );
    println!("EULER2D_FIELD_CSV: {}", field_path.display());
    println!("EULER2D_SUMMARY_JSON: {}", json_path.display());
    println!("EULER2D_HTML_FA: {}", fa_path.display());
    println!("EULER2D_HTML_EN: {}", en_path.display());
    println!("EULER2D_DONE=PASS");
    ExitCode::SUCCESS
}
