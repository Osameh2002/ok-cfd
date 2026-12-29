//! Clean-Room **NACA 4-Digit Airfoil** (`C-grid`) CLI runner, polar sweep, CSV writers,
//! and 100% offline printable HTML `<svg>` report generator (`-Cp(x/c)` + `Cl`/`Cd`/`L/D`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use ok_core::sha256_hex;
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_linalg::Preconditioner;
use ok_mesh::{generate_naca_cgrid_2d, AirfoilCGridParams, Mesh};
use ok_solver::{
    compute_airfoil_wind_axis_metrics, AirfoilAeroMetrics, SimpleConfig, SimpleSolver, SstConfig,
    SstSolver,
};

const RELEASE_LABEL: &str = "v1.1.0";

#[derive(Debug, Clone)]
struct AirfoilPolarRow {
    aoa_deg: f64,
    cl: f64,
    cd: f64,
    cd_p: f64,
    cd_v: f64,
    cm_c4: f64,
    l_over_d: Option<f64>,
    iters: usize,
    converged: bool,
    mass_imbalance: f64,
    res_u: f64,
    res_v: f64,
    res_p: f64,
    res_k: Option<f64>,
    res_omega: Option<f64>,
    y_plus_min: Option<f64>,
    y_plus_max: Option<f64>,
    elapsed_ms: f64,
    aero: AirfoilAeroMetrics,
}

fn parse_aoa_list(single: Option<f64>, polar: Option<&str>) -> Result<Vec<f64>, String> {
    if let Some(raw) = polar {
        let mut vals = Vec::new();
        for tok in raw.split([',', ';', ' ']) {
            let s = tok.trim();
            if s.is_empty() {
                continue;
            }
            let v = s
                .parse::<f64>()
                .map_err(|e| format!("Invalid angle of attack '{s}': {e}"))?;
            if !v.is_finite() || !(-30.0..=30.0).contains(&v) {
                return Err(format!(
                    "Angle of attack {v} out of safe range [-30, 30] deg"
                ));
            }
            vals.push(v);
        }
        if vals.is_empty() || vals.len() > 15 {
            return Err(format!(
                "Polar sweep requires 1..=15 angles, got {}",
                vals.len()
            ));
        }
        return Ok(vals);
    }
    let a = single.unwrap_or(0.0);
    if !a.is_finite() || !(-30.0..=30.0).contains(&a) {
        return Err(format!(
            "Angle of attack {a} out of safe range [-30, 30] deg"
        ));
    }
    Ok(vec![a])
}

fn build_airfoil_bcs(mesh: &Mesh, u_inf: f64, aoa_deg: f64) -> BoundarySet {
    let alpha = aoa_deg.to_radians();
    let ux = u_inf * alpha.cos();
    let uy = u_inf * alpha.sin();
    let mut vb = Vec::with_capacity(mesh.patches.len());
    let mut pb = Vec::with_capacity(mesh.patches.len());
    let mut tb = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "airfoil" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "farfield" => {
                vb.push(VelocityBc::Fixed([ux, uy, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_one_aoa(
    mesh: &Mesh,
    naca_code: &str,
    chord: f64,
    re: f64,
    model: &str,
    aoa_deg: f64,
    max_iters: usize,
    tol: f64,
    wall_resolved: bool,
) -> Result<AirfoilPolarRow, String> {
    let t0 = Instant::now();
    let rho = 1.0_f64;
    let u_inf = 1.0_f64;
    let mu = (rho * u_inf * chord / re).max(1e-9);
    let bcs = build_airfoil_bcs(mesh, u_inf, aoa_deg);
    let alpha = aoa_deg.to_radians();
    let sha = sha256_hex(format!("airfoil_{naca_code}_{model}_{re}_{aoa_deg}").as_bytes());

    if model.eq_ignore_ascii_case("sst") {
        let high_aoa = wall_resolved || aoa_deg.abs() >= 5.5;
        let cfg = SstConfig {
            rho,
            mu,
            k_inlet: 1.5 * (0.01 * u_inf).powi(2),
            omega_inlet: 5.0 * u_inf / chord,
            max_iterations: if wall_resolved {
                max_iters.max(2500)
            } else {
                max_iters
            },
            residual_tolerance: tol.max(1e-5),
            urf_u: if high_aoa { 0.30 } else { 0.45 },
            urf_p: if high_aoa { 0.15 } else { 0.2 },
            urf_turb: if high_aoa { 0.30 } else { 0.4 },
            initial_velocity: [u_inf * alpha.cos(), u_inf * alpha.sin(), 0.0],
            wall_patches: vec!["airfoil".to_owned()],
            log_every: None,
        };
        let mom_scheme = if wall_resolved {
            ConvectionScheme::Upwind
        } else {
            ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 })
        };
        let (sol, rep) = SstSolver::solve_with_options(
            mesh,
            &bcs,
            &cfg,
            mom_scheme,
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            "airfoil_sst",
            &sha,
        )
        .map_err(|e| e.to_string())?;
        let mu_eff: Vec<f64> = sol.mu_t.values.iter().map(|&mt| mu + mt.max(0.0)).collect();
        let aero = compute_airfoil_wind_axis_metrics(
            mesh,
            "airfoil",
            rho,
            mu,
            u_inf,
            chord,
            aoa_deg,
            &sol.flow,
            0.0,
            Some(&mu_eff),
        )
        .ok_or("airfoil patch missing")?;
        Ok(AirfoilPolarRow {
            aoa_deg,
            cl: aero.cl,
            cd: aero.cd,
            cd_p: aero.cd_pressure,
            cd_v: aero.cd_viscous,
            cm_c4: aero.cm_c4,
            l_over_d: aero.l_over_d,
            iters: rep.iterations,
            converged: rep.converged,
            mass_imbalance: rep.mass_imbalance,
            res_u: rep.res_u,
            res_v: rep.res_v,
            res_p: rep.res_p,
            res_k: Some(rep.res_k),
            res_omega: Some(rep.res_omega),
            y_plus_min: Some(rep.y_plus_min),
            y_plus_max: Some(rep.y_plus_max),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            aero,
        })
    } else {
        let cfg = SimpleConfig {
            rho,
            mu,
            cp: 1005.0,
            k: 0.026,
            max_iterations: max_iters,
            residual_tolerance: tol,
            urf_u: 0.55,
            urf_p: 0.25,
            urf_t: 0.9,
            convection_scheme: ConvectionScheme::Upwind,
            solve_energy: false,
            boussinesq: None,
            solve_z_momentum: false,
            initial_velocity: [u_inf * alpha.cos(), u_inf * alpha.sin(), 0.0],
            initial_pressure: 0.0,
            initial_temperature: 300.0,
            log_every: None,
        };
        let (sol, rep, _) = SimpleSolver::solve_with_precond(
            mesh,
            &bcs,
            &cfg,
            Preconditioner::Amg,
            "airfoil_lam",
            &sha,
        )
        .map_err(|e| e.to_string())?;
        let aero = compute_airfoil_wind_axis_metrics(
            mesh, "airfoil", rho, mu, u_inf, chord, aoa_deg, &sol, 0.0, None,
        )
        .ok_or("airfoil patch missing")?;
        Ok(AirfoilPolarRow {
            aoa_deg,
            cl: aero.cl,
            cd: aero.cd,
            cd_p: aero.cd_pressure,
            cd_v: aero.cd_viscous,
            cm_c4: aero.cm_c4,
            l_over_d: aero.l_over_d,
            iters: rep.iterations,
            converged: rep.converged,
            mass_imbalance: rep.mass_imbalance,
            res_u: rep.res_u,
            res_v: rep.res_v,
            res_p: rep.res_p,
            res_k: None,
            res_omega: None,
            y_plus_min: None,
            y_plus_max: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            aero,
        })
    }
}

fn opt_s(v: Option<f64>) -> String {
    v.filter(|x| x.is_finite())
        .map_or_else(String::new, |x| format!("{x:.6e}"))
}

fn svg_polyline(
    pts: &[(f64, f64)],
    title: &str,
    x_lbl: &str,
    y_lbl: &str,
    invert_y: bool,
    color: &str,
) -> String {
    let w = 640.0_f64;
    let h = 230.0_f64;
    let ml = 64.0_f64;
    let mr = 22.0_f64;
    let mt = 24.0_f64;
    let mb = 40.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    if pts.len() < 2 {
        return format!(
            r##"<svg viewBox="0 0 {w} 70" width="100%"><text x="20" y="38" font-family="monospace" font-size="11">{title}: single point</text></svg>"##
        );
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &(x, y) in pts {
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    let dx = (xmax - xmin).max(1e-12);
    let dy_raw = (ymax - ymin).abs();
    let ylo = if dy_raw < 1e-12 {
        ymin - 0.5
    } else {
        ymin - 0.08 * dy_raw
    };
    let yhi = if dy_raw < 1e-12 {
        ymax + 0.5
    } else {
        ymax + 0.08 * dy_raw
    };
    let yspan = (yhi - ylo).max(1e-12);

    let mut poly = String::new();
    for (i, &(x, y)) in pts.iter().enumerate() {
        let px = ml + ((x - xmin) / dx) * pw;
        let fy = (y - ylo) / yspan;
        let py = if invert_y {
            mt + fy * ph
        } else {
            mt + (1.0 - fy) * ph
        };
        if i > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
    }
    let top_lbl = if invert_y { ylo } else { yhi };
    let bot_lbl = if invert_y { yhi } else { ylo };
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="{color}" stroke-width="2.1" points="{poly}"/><text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="{color}">{title}</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">{x_lbl}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{top_lbl:.3}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{bot_lbl:.3}</text><text x="{ml}" y="{:.1}" font-family="monospace" font-size="9.5" fill="#475569">{y_lbl}</text></svg>"##,
        ml + 0.5 * pw,
        h - 10.0,
        ml - 6.0,
        mt + 9.0,
        ml - 6.0,
        mt + ph,
        mt + ph + 14.0
    )
}

fn svg_cp_chart(samples: &[ok_solver::AirfoilSurfaceSample], aoa_deg: f64) -> String {
    let w = 640.0_f64;
    let h = 250.0_f64;
    let ml = 64.0_f64;
    let mr = 22.0_f64;
    let mt = 24.0_f64;
    let mb = 40.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let up: Vec<(f64, f64)> = samples
        .iter()
        .filter(|s| s.is_upper)
        .map(|s| (s.x_over_c, -s.cp))
        .collect();
    let lo: Vec<(f64, f64)> = samples
        .iter()
        .filter(|s| !s.is_upper)
        .map(|s| (s.x_over_c, -s.cp))
        .collect();
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &(_, y) in up.iter().chain(lo.iter()) {
        if y.is_finite() {
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if !ymin.is_finite() {
        return "<svg width=\"640\" height=\"60\"><text x=\"16\" y=\"34\">No Cp samples</text></svg>".to_owned();
    }
    let span = (ymax - ymin).max(1e-6);
    let ylo = ymin - 0.08 * span;
    let yhi = ymax + 0.08 * span;
    let yspan = (yhi - ylo).max(1e-6);
    let mk_poly = |arr: &[(f64, f64)]| {
        let mut s = String::new();
        for (i, &(x, y)) in arr.iter().enumerate() {
            let px = ml + x.clamp(0.0, 1.0) * pw;
            let py = mt + (1.0 - (y - ylo) / yspan) * ph;
            if i > 0 {
                s.push(' ');
            }
            let _ = write!(s, "{px:.1},{py:.1}");
        }
        s
    };
    let p_up = mk_poly(&up);
    let p_lo = mk_poly(&lo);
    format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;margin:6px 0"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/><polyline fill="none" stroke="#dc2626" stroke-width="2.0" points="{p_up}"/><polyline fill="none" stroke="#0b63ce" stroke-width="2.0" stroke-dasharray="5,3" points="{p_lo}"/><text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="#0f172a">-Cp(x/c) at α = {aoa_deg:.1}° (upper: solid red, lower: dashed blue)</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">x / c</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{yhi:.2}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{ylo:.2}</text></svg>"##,
        ml + 0.5 * pw,
        h - 10.0,
        ml - 6.0,
        mt + 9.0,
        ml - 6.0,
        mt + ph
    )
}

fn render_html(
    naca_code: &str,
    model: &str,
    re: f64,
    n_cells: usize,
    rows: &[AirfoilPolarRow],
    ref_row: &AirfoilPolarRow,
    fa: bool,
) -> String {
    let (dir, hlang, title, note) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش آیرودینامیک ایرفویل NACA {naca_code} ({RELEASE_LABEL})"),
            "برچسب علمی صادقانه: SecondaryTheory — بدون ادعای تطابق آزمایشگاهی یا جدول جعل‌شده؛ گشتاور ربع وتری Cm,c/4 با قرارداد دماغه-بالا مثبت.",
        )
    } else {
        (
            "ltr",
            "en",
            format!("NACA {naca_code} Airfoil Polar Report ({RELEASE_LABEL})"),
            "Honest status: SecondaryTheory — thin-airfoil slope 2π rad⁻¹ shown only as analytical reference; NO fabricated wind-tunnel tables. Sign convention: nose-up Cm,c/4 positive.",
        )
    };
    let cp_svg = svg_cp_chart(&ref_row.aero.surface_samples, ref_row.aoa_deg);
    let cl_pts: Vec<(f64, f64)> = rows.iter().map(|r| (r.aoa_deg, r.cl)).collect();
    let cd_pts: Vec<(f64, f64)> = rows.iter().map(|r| (r.aoa_deg, r.cd)).collect();
    let ld_pts: Vec<(f64, f64)> = rows
        .iter()
        .filter_map(|r| r.l_over_d.map(|v| (r.aoa_deg, v)))
        .collect();
    let cl_svg = svg_polyline(&cl_pts, "Cl(α) [-]", "α [deg]", "Cl", false, "#0b63ce");
    let cd_svg = svg_polyline(&cd_pts, "Cd(α) [-]", "α [deg]", "Cd", false, "#b45309");
    let ld_svg = svg_polyline(&ld_pts, "L/D(α) [-]", "α [deg]", "L/D", false, "#0f766e");

    let has_unconv = rows.iter().any(|r| !r.converged);
    let unconv_banner = if has_unconv {
        if fa {
            r#"<div class="danger"><strong>هشدار علمی (UNCONVERGED / NOT FOR DESIGN):</strong> یک یا چند زاویهٔ حمله به تلرانس همگرایی نرسیده‌اند و نباید به‌عنوان دادهٔ طراحی یا منحنی پایدار استفاده شوند.</div>"#
        } else {
            r#"<div class="danger"><strong>WARNING — UNCONVERGED / NOT FOR DESIGN:</strong> One or more angles of attack did not reach residual tolerance and must NOT be used for aerodynamic design.</div>"#
        }
    } else {
        ""
    };
    let mut trows = String::new();
    for r in rows {
        let cls = if r.converged { "ok" } else { "danger-cell" };
        let conv_lbl = if r.converged {
            "true"
        } else {
            "false — UNCONVERGED / NOT FOR DESIGN"
        };
        let ld_s = r.l_over_d.map_or("—".to_owned(), |v| format!("{v:.3}"));
        let _ = writeln!(
            trows,
            r#"<tr><td class="num">{:.2}</td><td class="num">{:.5}</td><td class="num">{:.5}</td><td class="num">{:.5}</td><td class="num">{:.5}</td><td class="num">{:.5}</td><td class="num">{ld_s}</td><td class="num">{}</td><td class="{cls}">{conv_lbl}</td><td class="num">{:.2e}</td></tr>"#,
            r.aoa_deg, r.cl, r.cd, r.cd_p, r.cd_v, r.cm_c4, r.iters, r.mass_imbalance
        );
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:22px;color:#1e293b}}h1{{color:#0b63ce;font-size:21px;margin:0 0 6px}}.meta{{color:#475569;font-size:13px;margin:4px 0}}.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;margin:12px 0}}.danger{{background:#fef2f2;border:2px solid #dc2626;border-radius:6px;padding:9px 12px;color:#991b1b;font-size:13px;margin:10px 0}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:5px 6px;text-align:center}}th{{background:#eff6ff}}.num{{font-family:monospace;direction:ltr}}.ok{{background:#dcfce7;color:#166534;font-weight:700}}.danger-cell{{background:#fee2e2;color:#991b1b;font-weight:700}}</style>
</head><body><h1>{title}</h1>
<div class="meta">Model: <strong>{model}</strong> | Re = <strong>{re:.2e}</strong> | C-grid cells: <strong>{n_cells}</strong> | Status: <strong>SecondaryTheory</strong></div>
<div class="meta">{note}</div>
{unconv_banner}
<div class="card" dir="ltr">{cp_svg}{cl_svg}{cd_svg}{ld_svg}</div>
<div class="card"><table><tr><th>α [deg]</th><th>Cl</th><th>Cd</th><th>Cd_p</th><th>Cd_v</th><th>Cm,c/4</th><th>L/D</th><th>iters</th><th>conv / status</th><th>mass_imb</th></tr>{trows}</table></div>
<footer style="margin-top:14px;padding-top:8px;border-top:1px solid #cbd5e1;font-size:11.5px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0) · تولیدشده با OK CFD — طراحی و توسعه: اسامه کریمی (MIT OR Apache-2.0)</footer>
</body></html>"#
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_airfoil_command(
    naca_code: &str,
    aoa: Option<f64>,
    polar: Option<String>,
    re: f64,
    model: &str,
    n_chord: usize,
    n_normal: usize,
    n_wake: usize,
    beta: f64,
    wall_resolved: bool,
    out_dir: &Path,
    max_iters: usize,
    tol: f64,
) -> ExitCode {
    if !re.is_finite() || re <= 0.0 {
        eprintln!("FAILED: Re must be finite and > 0");
        return ExitCode::FAILURE;
    }
    if !model.eq_ignore_ascii_case("laminar") && !model.eq_ignore_ascii_case("sst") {
        eprintln!("FAILED: --model must be 'laminar' or 'sst'");
        return ExitCode::FAILURE;
    }
    let aoas = match parse_aoa_list(aoa, polar.as_deref()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };

    let eff_beta = if wall_resolved { beta.max(5.5) } else { beta };
    let eff_n_normal = if wall_resolved {
        n_normal.max(36)
    } else {
        n_normal
    };
    let params = AirfoilCGridParams {
        naca_code: naca_code.to_owned(),
        chord: 1.0,
        n_chord,
        n_normal: eff_n_normal,
        n_wake,
        farfield_radius: 10.0,
        wake_length: 12.0,
        stretch_beta: eff_beta,
    };
    let (mesh, naca) = match generate_naca_cgrid_2d(&params) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAILED: C-grid generation error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let q = mesh.inspect_quality();
    println!(
        "AIRFOIL_MESH naca={} cells={} max_no={:.2}° max_sk={:.4} max_ar={:.2} gauss={:.2e}",
        naca.as_str(),
        mesh.n_cells,
        q.max_non_orthogonality_deg,
        q.max_skewness,
        q.max_aspect_ratio,
        q.max_gauss_closure_error
    );

    let mut rows = Vec::with_capacity(aoas.len());
    for &a in &aoas {
        match solve_one_aoa(
            &mesh,
            naca.as_str(),
            1.0,
            re,
            model,
            a,
            max_iters,
            tol,
            wall_resolved,
        ) {
            Ok(r) => {
                let warn_tag = if r.converged {
                    ""
                } else {
                    " | WARNING: UNCONVERGED / NOT FOR DESIGN"
                };
                println!(
                    "AIRFOIL_ROW alpha={:.2} | Cl={:.5} | Cd={:.5} (p={:.5}, v={:.5}) | Cm_c4={:.5} | L/D={} | iters={} | conv={} | mass={:.2e} | ms={:.1}{warn_tag}",
                    r.aoa_deg,
                    r.cl,
                    r.cd,
                    r.cd_p,
                    r.cd_v,
                    r.cm_c4,
                    r.l_over_d.map_or("—".to_owned(), |v| format!("{v:.3}")),
                    r.iters,
                    r.converged,
                    r.mass_imbalance,
                    r.elapsed_ms
                );
                if let (Some(rk), Some(rw)) = (r.res_k, r.res_omega) {
                    println!(
                        "AIRFOIL_RES alpha={:.2} | res_u={:.3e} res_v={:.3e} res_p={:.3e} res_k={:.3e} res_w={:.3e}",
                        r.aoa_deg, r.res_u, r.res_v, r.res_p, rk, rw
                    );
                } else {
                    println!(
                        "AIRFOIL_RES alpha={:.2} | res_u={:.3e} res_v={:.3e} res_p={:.3e}",
                        r.aoa_deg, r.res_u, r.res_v, r.res_p
                    );
                }
                rows.push(r);
            }
            Err(e) => {
                eprintln!("FAILED: airfoil solve at aoa={a}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("FAILED: cannot create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }
    let polar_csv = out_dir.join("airfoil_polar.csv");
    let cp_csv = out_dir.join("airfoil_cp.csv");
    let html_fa = out_dir.join("airfoil_report_fa.html");
    let html_en = out_dir.join("airfoil_report_en.html");

    let write_res = (|| -> std::io::Result<()> {
        let mut pw = BufWriter::new(File::create(&polar_csv)?);
        writeln!(
            pw,
            "alpha_deg,cl,cd,cd_pressure,cd_viscous,cm_c4,l_over_d,iters,conv,mass_imbalance,y_plus_min,y_plus_max,status_flag"
        )?;
        for r in &rows {
            let sflag = if r.converged {
                "CONVERGED"
            } else {
                "UNCONVERGED / NOT FOR DESIGN"
            };
            writeln!(
                pw,
                "{:.4},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{},{},{},{:.6e},{},{},{sflag}",
                r.aoa_deg,
                r.cl,
                r.cd,
                r.cd_p,
                r.cd_v,
                r.cm_c4,
                opt_s(r.l_over_d),
                r.iters,
                r.converged,
                r.mass_imbalance,
                opt_s(r.y_plus_min),
                opt_s(r.y_plus_max)
            )?;
        }
        pw.flush()?;

        // Reference Cp(x/c) row: pick alpha closest to +4 deg (or first row).
        let ref_row = rows
            .iter()
            .min_by(|a, b| (a.aoa_deg - 4.0).abs().total_cmp(&(b.aoa_deg - 4.0).abs()))
            .unwrap_or(&rows[0]);
        let mut cw = BufWriter::new(File::create(&cp_csv)?);
        writeln!(cw, "x_over_c,surface,cp,cf")?;
        for s in &ref_row.aero.surface_samples {
            let surf = if s.is_upper { "upper" } else { "lower" };
            writeln!(cw, "{:.6},{surf},{:.8e},{:.8e}", s.x_over_c, s.cp, s.cf)?;
        }
        cw.flush()?;

        std::fs::write(
            &html_fa,
            render_html(naca.as_str(), model, re, mesh.n_cells, &rows, ref_row, true),
        )?;
        std::fs::write(
            &html_en,
            render_html(
                naca.as_str(),
                model,
                re,
                mesh.n_cells,
                &rows,
                ref_row,
                false,
            ),
        )?;
        Ok(())
    })();
    if let Err(e) = write_res {
        eprintln!("FAILED: could not write airfoil outputs: {e}");
        return ExitCode::FAILURE;
    }

    println!("AIRFOIL_POLAR_CSV: {}", polar_csv.display());
    println!("AIRFOIL_CP_CSV: {}", cp_csv.display());
    println!("AIRFOIL_HTML_FA: {}", html_fa.display());
    println!("AIRFOIL_HTML_EN: {}", html_en.display());
    println!("AIRFOIL_DONE=PASS (points={})", rows.len());
    ExitCode::SUCCESS
}
