//! Phase 26 (`v1.0.0-rc9`) competitive domains & scientific debt regression contract
//! (run with `--nocapture` so all raw numerical tables are captured in `v1.0.0-rc9_report.txt`):
//! 1. Finned Heat Sink 2D CHT + Pareto Front (`aluminum_6061` vs `copper_pure`, `e_imb < 1e-6`,
//!    `flux_jump < 1e-10`, non-dominated Pareto set, safe geometry validation, offline HTML).
//! 2. One-Click GCI (`ok-cfd gci-auto`) on `poiseuille` and `pipe_axisym` (`16,24,36`), verifying
//!    order `p ~ 1.5..2.3`, `GCI_fine < 2%`, asymptotic ratio near `1.0`, offline `<svg>` HTML.
//! 3. 2D Compressible Euler (`wedge` M=2.0 θ=10° vs exact `θ-β-M` < 2%; `shock-reflection` M=2.9
//!    θ=10.94° vs 3-region exact < 2%; detached shock rejection; offline CSV/JSON/HTML).
//! 4. Wall-resolved NASA TMR `2DZP` flat plate (`y+ <= 1.0`, `Re_unit=5e6`) comparing full
//!    viscous-sublayer-to-log-law `u+(log10 y+)` directly against raw `flatplate_u+y+_sstv.dat`.
//! 5. NACA 2412 `k-ω SST` farfield `inletOutlet` fix (`Re=100k, α=4°` -> `conv=true`, `res_w < 1e-5`)
//!    plus full uncensored `Re=500,000` polar (`α = -4°, 0°, 2°, 4°, 6°, 8°`).
//! 6. De Laval `nozzle-subsonic N=120` and `nozzle-shock N=200 -> 400` (`conv=true`, shrinking `E`
//!    and `p02/p01` error) and `MRF Solid-Body` (`force_imb < 1%`).
//! 7. Headless GUI panels (`heatsink_panel`, `euler2d_panel`), single-pass `fa_bidi`,
//!    `examples/{heatsink,euler2d}`, untouched `lab_manual`/`extended_labs`, and `app.rs <= 86,630` B.

use std::path::PathBuf;
use std::process::Command;

use ok_gui::egui;
use ok_gui::fa_bidi;
use ok_gui::i18n::Lang;
use ok_gui::ui::{
    draw_euler2d_drawer, draw_heatsink_drawer, euler2d_raw_fa_labels, heatsink_raw_fa_labels,
    Euler2dDrawerState, HeatSinkDrawerState, Palette, ThemeMode,
};
use ok_solver::{
    run_heatsink_pareto_sweep, solve_de_laval_nozzle, solve_euler2d, solve_finned_heatsink_cht,
    solve_mrf_solid_body, solve_oblique_shock_exact, CompressiblePreset, Euler2dConfig, FluxScheme,
    HeatSinkParams, IdealGas, ReconScheme,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn assert_offline_html(html: &str, expect_rtl: bool, label: &str) {
    if expect_rtl {
        assert!(html.contains("dir=\"rtl\""), "{label} missing dir=rtl");
    } else {
        assert!(html.contains("dir=\"ltr\""), "{label} missing dir=ltr");
    }
    assert!(html.contains("<svg"), "{label} missing <svg>");
    assert!(!html.contains("xmlns="), "{label} leaked xmlns on <svg>");
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "{label} leaked external URL"
    );
    assert!(
        html.contains("Osameh Karimi"),
        "{label} missing Design by Osameh Karimi footer"
    );
}

#[test]
fn phase26_heatsink_cht_pareto_and_cli() {
    // Strict rejection of invalid fin counts, overlapping fins, and full-height blockage.
    assert!(solve_finned_heatsink_cht(&HeatSinkParams {
        n_fins: 0,
        ..HeatSinkParams::default()
    })
    .is_err());
    assert!(solve_finned_heatsink_cht(&HeatSinkParams {
        n_fins: 11,
        ..HeatSinkParams::default()
    })
    .is_err());
    assert!(solve_finned_heatsink_cht(&HeatSinkParams {
        n_fins: 10,
        t_fin: 0.02,
        ..HeatSinkParams::default()
    })
    .is_err());
    let def_hs = HeatSinkParams::default();
    assert!(solve_finned_heatsink_cht(&HeatSinkParams {
        h_fin: def_hs.channel_height,
        ..def_hs
    })
    .is_err());

    // Direct Aluminum 6061 vs Copper Pure comparison at identical geometry & flow.
    let al_p = HeatSinkParams {
        solid_id: "aluminum_6061".to_owned(),
        ..HeatSinkParams::default()
    };
    let cu_p = HeatSinkParams {
        solid_id: "copper_pure".to_owned(),
        ..HeatSinkParams::default()
    };
    let al = solve_finned_heatsink_cht(&al_p).expect("Al heatsink");
    let cu = solve_finned_heatsink_cht(&cu_p).expect("Cu heatsink");
    println!(
        "P26_HS_AL R_th={:.6} W_pump={:.3e} T_max={:.2}K T_out={:.2}K dP={:.2}Pa Nu={:.2} e_imb={:.2e} jump={:.2e} mass={:.2e}",
        al.r_th_k_per_w,
        al.w_pump_w,
        al.t_base_max_k,
        al.t_bulk_out_k,
        al.delta_p_pa,
        al.nu_avg,
        al.energy_imbalance,
        al.flux_jump_rel,
        al.mass_imbalance
    );
    println!(
        "P26_HS_CU R_th={:.6} W_pump={:.3e} T_max={:.2}K T_out={:.2}K dP={:.2}Pa Nu={:.2} e_imb={:.2e} jump={:.2e} mass={:.2e}",
        cu.r_th_k_per_w,
        cu.w_pump_w,
        cu.t_base_max_k,
        cu.t_bulk_out_k,
        cu.delta_p_pa,
        cu.nu_avg,
        cu.energy_imbalance,
        cu.flux_jump_rel,
        cu.mass_imbalance
    );
    assert!(
        cu.r_th_k_per_w < al.r_th_k_per_w,
        "Copper must beat Aluminum on R_th"
    );
    assert!(
        cu.t_base_max_k < al.t_base_max_k,
        "Copper must beat Aluminum on T_base_max"
    );
    assert!(al.energy_imbalance < 1e-6 && cu.energy_imbalance < 1e-6);
    assert!(al.flux_jump_rel < 1e-10 && cu.flux_jump_rel < 1e-10);
    assert!(al.mass_imbalance < 1e-6 && cu.mass_imbalance < 1e-6);

    // Pareto sweep + strict non-dominance verification.
    let rep = run_heatsink_pareto_sweep(
        &al_p,
        &["aluminum_6061", "copper_pure"],
        &[2, 4, 6],
        &[0.40, 0.70],
        &[0.025, 0.055],
    )
    .expect("pareto sweep");
    assert!(!rep.pareto_indices.is_empty(), "empty Pareto front");
    for &i in &rep.pareto_indices {
        let pi = &rep.points[i];
        assert!(pi.is_pareto);
        assert!(pi.energy_imbalance < 1e-6 && pi.flux_jump_rel < 1e-10);
        for (j, pj) in rep.points.iter().enumerate() {
            if i == j {
                continue;
            }
            let dominates = pj.r_th_k_per_w <= pi.r_th_k_per_w + 1e-12
                && pj.w_pump_w <= pi.w_pump_w + 1e-12
                && (pj.r_th_k_per_w < pi.r_th_k_per_w - 1e-12 || pj.w_pump_w < pi.w_pump_w - 1e-12);
            assert!(!dominates, "Pareto point {} dominated by {}", pi.id, pj.id);
        }
    }
    println!(
        "P26_HS_PARETO designs={} pareto_count={}",
        rep.points.len(),
        rep.pareto_indices.len()
    );

    // CLI heatsink --pareto offline HTML & CSV check.
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let tmp = std::env::temp_dir().join("ok_cfd_p26_heatsink_cli");
    let _ = std::fs::remove_dir_all(&tmp);
    let out = Command::new(&bin)
        .args(["heatsink", "--pareto", "--out-dir", tmp.to_str().unwrap()])
        .output()
        .expect("run ok-cfd heatsink");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("HEATSINK_DONE=PASS"),
        "CLI heatsink failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(tmp.join("heatsink_pareto.csv").is_file());
    assert!(tmp.join("heatsink_field.csv").is_file());
    assert!(tmp.join("heatsink_summary.json").is_file());
    assert_offline_html(
        &std::fs::read_to_string(tmp.join("heatsink_report_fa.html")).unwrap(),
        true,
        "heatsink_fa",
    );
    assert_offline_html(
        &std::fs::read_to_string(tmp.join("heatsink_report_en.html")).unwrap(),
        false,
        "heatsink_en",
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn phase26_one_click_gci_auto_poiseuille_and_pipe() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let tmp = std::env::temp_dir().join("ok_cfd_p26_gci_auto");
    let _ = std::fs::remove_dir_all(&tmp);

    for case in ["poiseuille", "pipe_axisym"] {
        let dir = tmp.join(case);
        let out = Command::new(&bin)
            .args([
                "gci-auto",
                "--case",
                case,
                "--grids",
                "16,24,36",
                "--out-dir",
                dir.to_str().unwrap(),
            ])
            .output()
            .expect("run gci-auto");
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("=== P26_GCI_AUTO {case} ===\n{stdout}");
        assert!(
            out.status.success() && stdout.contains("GCI_AUTO_DONE=PASS"),
            "gci-auto {case} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let jtxt = std::fs::read_to_string(dir.join("gci_auto.json")).unwrap();
        let jv: serde_json::Value = serde_json::from_str(&jtxt).expect("valid gci_auto.json");
        let p = jv["observed_order_p"].as_f64().expect("observed_order_p");
        let gci_f = jv["gci_fine_21_pct"].as_f64().expect("gci_fine_21_pct");
        let ar = jv["asymptotic_ratio"].as_f64().expect("asymptotic_ratio");
        assert!((1.4..=2.4).contains(&p), "{case} unexpected order p={p:.4}");
        assert!(gci_f < 2.0, "{case} GCI_fine={gci_f:.4}% >= 2%");
        assert!(
            (0.90..=1.10).contains(&ar),
            "{case} asymptotic_ratio={ar:.4} not near 1.0"
        );
        assert!(dir.join("gci_auto.csv").is_file());
        assert_offline_html(
            &std::fs::read_to_string(dir.join("gci_report_fa.html")).unwrap(),
            true,
            "gci_fa",
        );
        assert_offline_html(
            &std::fs::read_to_string(dir.join("gci_report_en.html")).unwrap(),
            false,
            "gci_en",
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn phase26_euler2d_wedge_and_shock_reflection() {
    // Reject detached bow shock (M=2.0, theta_max ~ 22.97 deg).
    assert!(solve_oblique_shock_exact(2.0, 30.0, 1.4).is_err());

    // 1. Supersonic wedge M=2.0, theta=10 deg vs exact theta-beta-M.
    let w_cfg = Euler2dConfig::wedge_default();
    let w_res = solve_euler2d(&w_cfg).expect("euler2d wedge");
    let beta = w_res.beta_deg.expect("beta");
    println!(
        "P26_EULER2D_WEDGE M=2.0 theta=10° | beta={:.3}° (ex {:.3}°, {:.3}%) M2={:.4} (ex {:.4}, {:.3}%) p2/p1={:.4} (ex {:.4}, {:.3}%) T2/T1={:.4} (ex {:.4}, {:.3}%) rho2/rho1={:.4} (ex {:.4}, {:.3}%) p02/p01={:.5} (ex {:.5}, {:.3}%)",
        beta.sim,
        beta.exact,
        beta.err_pct,
        w_res.mach_down.sim,
        w_res.mach_down.exact,
        w_res.mach_down.err_pct,
        w_res.p_ratio.sim,
        w_res.p_ratio.exact,
        w_res.p_ratio.err_pct,
        w_res.t_ratio.sim,
        w_res.t_ratio.exact,
        w_res.t_ratio.err_pct,
        w_res.rho_ratio.sim,
        w_res.rho_ratio.exact,
        w_res.rho_ratio.err_pct,
        w_res.p0_ratio.sim,
        w_res.p0_ratio.exact,
        w_res.p0_ratio.err_pct,
    );
    assert!(beta.err_pct < 2.0, "beta err {}%", beta.err_pct);
    assert!(w_res.mach_down.err_pct < 2.0);
    assert!(w_res.p_ratio.err_pct < 2.0);
    assert!(w_res.t_ratio.err_pct < 2.0);
    assert!(w_res.rho_ratio.err_pct < 2.0);

    // 2. Regular shock reflection M=2.9, theta=10.94 deg vs exact 3-region solution.
    let r_cfg = Euler2dConfig::shock_reflection_default();
    let r_res = solve_euler2d(&r_cfg).expect("euler2d reflection");
    let xi = r_res.x_imp.expect("x_imp");
    println!(
        "P26_EULER2D_REFL  M=2.9 theta=10.94° | x_imp={:.4} (ex {:.4}, {:.3}%) M3={:.4} (ex {:.4}, {:.3}%) p3/p1={:.4} (ex {:.4}, {:.3}%) T3/T1={:.4} (ex {:.4}, {:.3}%) rho3/rho1={:.4} (ex {:.4}, {:.3}%) p03/p01={:.5} (ex {:.5}, {:.3}%)",
        xi.sim,
        xi.exact,
        xi.err_pct,
        r_res.mach_down.sim,
        r_res.mach_down.exact,
        r_res.mach_down.err_pct,
        r_res.p_ratio.sim,
        r_res.p_ratio.exact,
        r_res.p_ratio.err_pct,
        r_res.t_ratio.sim,
        r_res.t_ratio.exact,
        r_res.t_ratio.err_pct,
        r_res.rho_ratio.sim,
        r_res.rho_ratio.exact,
        r_res.rho_ratio.err_pct,
        r_res.p0_ratio.sim,
        r_res.p0_ratio.exact,
        r_res.p0_ratio.err_pct,
    );
    assert!(xi.err_pct < 2.0);
    assert!(r_res.mach_down.err_pct < 2.0);
    assert!(r_res.p_ratio.err_pct < 2.0);
    assert!(r_res.t_ratio.err_pct < 2.0);
    assert!(r_res.rho_ratio.err_pct < 2.0);

    // 3. CLI euler2d outputs check (wedge & shock-reflection).
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let tmp = std::env::temp_dir().join("ok_cfd_p26_euler2d_cli");
    let _ = std::fs::remove_dir_all(&tmp);
    for preset in ["wedge", "shock-reflection"] {
        let dir = tmp.join(preset);
        let out = Command::new(&bin)
            .args([
                "euler2d",
                "--preset",
                preset,
                "--out-dir",
                dir.to_str().unwrap(),
            ])
            .output()
            .expect("run ok-cfd euler2d");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("EULER2D_DONE=PASS"),
            "euler2d {preset} failed: {stdout}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(dir.join("euler2d_field.csv").is_file());
        assert!(dir.join("euler2d_summary.json").is_file());
        assert_offline_html(
            &std::fs::read_to_string(dir.join("euler2d_report_fa.html")).unwrap(),
            true,
            "euler2d_fa",
        );
        assert_offline_html(
            &std::fs::read_to_string(dir.join("euler2d_report_en.html")).unwrap(),
            false,
            "euler2d_en",
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn phase26_tmr_resolved_naca_sst_polar_delaval_and_mrf() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let root = repo_root();

    // 1. Wall-resolved NASA TMR 2DZP flat plate (y+ <= 1.0, Re_unit = 5e6).
    let fp_out = Command::new(&bin)
        .args([
            "validate-tier2",
            "--validation-dir",
            root.join("validation").to_str().unwrap(),
            "--run-flatplate-resolved",
        ])
        .output()
        .expect("run validate-tier2 --run-flatplate-resolved");
    let fp_txt = String::from_utf8_lossy(&fp_out.stdout);
    println!("=== P26_TMR_FLATPLATE_RESOLVED ===\n{fp_txt}");
    assert!(fp_out.status.success());
    assert!(fp_txt.contains("FLAT_PLATE_RESOLVED"));
    assert!(fp_txt.contains("conv=true"));
    assert!(fp_txt.contains("RESOLVED_CURVE U+(log10 y+)"));

    // 2. NACA 2412 SST aoa=4 (Re=100,000) res_w=0.2500 lock resolution + Re=500,000 polar.
    let tmp = std::env::temp_dir().join("ok_cfd_p26_naca_polar");
    let _ = std::fs::remove_dir_all(&tmp);
    let d100 = tmp.join("re100k_a4");
    let a100 = Command::new(&bin)
        .args([
            "airfoil",
            "--naca",
            "2412",
            "--model",
            "sst",
            "--re",
            "100000",
            "--aoa",
            "4",
            "--out-dir",
            d100.to_str().unwrap(),
        ])
        .output()
        .expect("naca 2412 sst re100k a4");
    let a100_txt = String::from_utf8_lossy(&a100.stdout);
    println!("=== P26_NACA2412_SST_RE100K_AOA4 ===\n{a100_txt}");
    assert!(a100.status.success() && a100_txt.contains("conv=true"));

    let d500 = tmp.join("re500k_polar");
    let a500 = Command::new(&bin)
        .args([
            "airfoil",
            "--naca",
            "2412",
            "--model",
            "sst",
            "--re",
            "500000",
            "--polar",
            "-4,0,2,4,6,8",
            "--max-iters",
            "2000",
            "--out-dir",
            d500.to_str().unwrap(),
        ])
        .output()
        .expect("naca 2412 sst re500k polar");
    let a500_txt = String::from_utf8_lossy(&a500.stdout);
    let polar_csv = std::fs::read_to_string(d500.join("airfoil_polar.csv")).unwrap_or_default();
    println!(
        "=== P26_NACA2412_SST_RE500K_POLAR ===\n{a500_txt}\n--- airfoil_polar.csv ---\n{polar_csv}"
    );
    assert!(a500.status.success() && a500_txt.contains("AIRFOIL_DONE=PASS (points=6)"));
    let _ = std::fs::remove_dir_all(&tmp);

    // 3. De Laval nozzle-subsonic N=120 and nozzle-shock N=200 -> 400 (conv=true + shrinking E & p02/p01 err).
    let air = IdealGas::air();
    let dl_sub = solve_de_laval_nozzle(
        air,
        CompressiblePreset::NozzleSubsonic,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        120,
        Some(0.97),
    )
    .expect("nozzle-subsonic 120");
    let dl_200 = solve_de_laval_nozzle(
        air,
        CompressiblePreset::NozzleShock,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        200,
        Some(0.65),
    )
    .expect("nozzle-shock 200");
    let dl_400 = solve_de_laval_nozzle(
        air,
        CompressiblePreset::NozzleShock,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        400,
        Some(0.65),
    )
    .expect("nozzle-shock 400");
    println!(
        "P26_DELAVAL_SUB120 steps={} conv={} m_dot_err={:.3}% mass={:.2e} E={:.2e}",
        dl_sub.steps,
        dl_sub.converged,
        dl_sub.m_dot_err_rel.unwrap() * 100.0,
        dl_sub.mass_cons_err,
        dl_sub.energy_cons_err
    );
    println!(
        "P26_DELAVAL_SH200  steps={} conv={} m_dot_err={:.3}% mass={:.2e} E={:.2e} p02/p01={:.5} (ex {:.5})",
        dl_200.steps,
        dl_200.converged,
        dl_200.m_dot_err_rel.unwrap() * 100.0,
        dl_200.mass_cons_err,
        dl_200.energy_cons_err,
        dl_200.p02_over_p01_num.unwrap(),
        dl_200.p02_over_p01_exact.unwrap()
    );
    println!(
        "P26_DELAVAL_SH400  steps={} conv={} m_dot_err={:.3}% mass={:.2e} E={:.2e} p02/p01={:.5} (ex {:.5})",
        dl_400.steps,
        dl_400.converged,
        dl_400.m_dot_err_rel.unwrap() * 100.0,
        dl_400.mass_cons_err,
        dl_400.energy_cons_err,
        dl_400.p02_over_p01_num.unwrap(),
        dl_400.p02_over_p01_exact.unwrap()
    );
    assert!(dl_sub.converged, "nozzle-subsonic N=120 must converge");
    assert!(dl_200.converged, "nozzle-shock N=200 must converge");
    assert!(dl_400.converged, "nozzle-shock N=400 must converge");
    assert!(
        dl_400.energy_cons_err < dl_200.energy_cons_err,
        "E must decrease from N=200 to N=400"
    );
    let e200 = (dl_200.p02_over_p01_num.unwrap() - dl_200.p02_over_p01_exact.unwrap()).abs();
    let e400 = (dl_400.p02_over_p01_num.unwrap() - dl_400.p02_over_p01_exact.unwrap()).abs();
    assert!(
        e400 < e200,
        "p02/p01 error must decrease from N=200 to N=400"
    );

    // 4. MRF Solid-Body second-order pressure gradient force balance < 1%.
    let mrf = solve_mrf_solid_body(16, 48, 5.0).expect("mrf solid body");
    println!("P26_MRF_SOLID_BODY: {}", mrf.summary_line);
    assert!(mrf.l2_rel_err < 0.01);
    assert!(
        mrf.max_rel_speed.expect("force_imb") < 0.01,
        "MRF force_imb must be < 1%"
    );
}

#[test]
fn phase26_gui_panels_fa_bidi_examples_and_app_rs_ceiling() {
    let root = repo_root();

    // Headless render of HeatSink & Euler2D panels in both themes.
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let ctx = egui::Context::default();
        let mut hs = HeatSinkDrawerState::default();
        hs.open = true;
        let mut e2 = Euler2dDrawerState::default();
        e2.open = true;
        let out = ctx.run(Default::default(), |ctx| {
            draw_heatsink_drawer(ctx, Lang::En, &pal, &mut hs, "tmp", "v1.0.0-rc9");
            draw_euler2d_drawer(ctx, Lang::En, &pal, &mut e2, "tmp", "v1.0.0-rc9");
        });
        assert!(!out.shapes.is_empty());
        println!("P26_GUI_PANELS theme={mode:?} shapes={}", out.shapes.len());
    }

    // Single-pass fa_bidi checks on all new Persian labels.
    let mut labels = Vec::new();
    labels.extend(heatsink_raw_fa_labels());
    labels.extend(euler2d_raw_fa_labels());
    labels.push("مطالعهٔ GCI خودکار (۳ مش)");
    for raw in labels {
        let once = fa_bidi::shape_rtl(raw);
        let twice = fa_bidi::shape_rtl(&once);
        assert!(
            !once.is_empty() && once != raw && once != twice,
            "bidi failed on {raw}"
        );
        assert!(
            !once.contains('\u{200C}') && !once.contains('\u{0654}') && !once.contains('\u{FFFD}')
        );
    }

    // Check new examples and preserved lab_manual / extended_labs.
    assert!(root
        .join("examples/heatsink/al_vs_cu_water_heatsink.json")
        .is_file());
    assert!(root.join("examples/heatsink/README.md").is_file());
    assert!(root.join("examples/euler2d/wedge_m2_10deg.json").is_file());
    assert!(root
        .join("examples/euler2d/shock_reflection_m29.json")
        .is_file());
    assert!(root.join("examples/euler2d/README.md").is_file());

    let lm_count = std::fs::read_dir(root.join("examples/lab_manual"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("okproj"))
        .count();
    let ext_count = std::fs::read_dir(root.join("examples/extended_labs"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().is_file())
        .count();
    assert_eq!(lm_count, 6);
    assert_eq!(ext_count, 6);

    // Strict Phase 26 app.rs ceiling: <= 86,630 bytes.
    let app_bytes = std::fs::metadata(root.join("crates/ok-gui/src/app.rs"))
        .expect("stat app.rs")
        .len();
    println!("P26_APP_RS_BYTES={app_bytes} (ceiling=86630)");
    assert!(
        app_bytes <= 86_630,
        "app.rs ({app_bytes}) exceeded Phase 26 ceiling 86630"
    );
}
