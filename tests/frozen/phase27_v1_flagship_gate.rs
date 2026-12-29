//! Phase 27 (`v1.0.0` Flagship Student Edition) Contract & Release Gate:
//! 1. `ComputeGovernor` (`Eco`/`Balanced`/`Performance`), cached `hw_profile.json`, RAM/VRAM
//!    estimation, `k-ω SST` CPU-f64 policy, and simulated runtime adaptive GPU->CPU fallback.
//! 2. 2D Compressible Euler: `expansion-fan` (`< 1%` vs Prandtl-Meyer) & `diamond-airfoil`
//!    (`< 3%` on `Cl` and `Cd_wave` vs 4-region Shock-Expansion theory).
//! 3. Incropera Double-Pipe Heat Exchanger (`Parallel-Flow` vs `Counter-Flow` vs exact `LMTD`
//!    & `ε-NTU`, `< 1%`, `ε_counter > ε_parallel`, `e_imb < 1e-6`).
//! 4. Finned Heat Sink `T_bulk_out` exact First-Law consistency (`< 0.5%` vs `Q/(ρ c_p V_dot)`).
//! 5. Real preset boundary patch audit (`Cavity`: `wall_left/wall_right/wall_bottom/wall_top (moving lid)`,
//!    zero `inlet`/`outlet`; `DeVahlDavis`: `wall_hot/wall_cold`; `PipeAxisym`: `axis/wall`; `BFS`/`ChannelBlock`).
//! 6. True Smooth bilinear contour on `Cavity 16×16` + 4 colormaps + 3 vector modes + live NASA TMR raw overlay.
//! 7. 10 clean `1280×720` PNGs (`89 50 4E 47`), extended handbooks (`>= 14 KB`, offline),
//!    professor briefs, outreach template (zero `[...]` placeholders), `app.rs <= 85,816` bytes,
//!    and single-pass `fa_bidi` Persian shaping check.
//! 8. Isolated extraction & verification of `dist\v1.0.0\ok-cfd-v1.0.0-windows-x64.zip` in `%TEMP%\ok_cfd_v1_isolated`.

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use ok_core::{find_fluid_material, sha256_file};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_gui::colormaps::{ColormapKind, ScalarRangeLock};
use ok_gui::fa_bidi;
use ok_gui::i18n::Lang;
use ok_gui::postproc::ContourStyle;
use ok_gui::smooth_contour::{build_smooth_contour_image, VectorScaleMode};
use ok_gui::ui::status_bar::format_cell_count_label;
use ok_gui::viewport::{FieldKind, FieldSnapshot};
use ok_gui::vv_overlay::{load_tmr_overlay_dataset, TmrOverlayKind};
use ok_gui::worker::{
    build_parametric_mesh_for_gui, preset_visible_patch_names, CaseChoice, ParametricBuilderState,
    ParametricShape,
};
use ok_io::inspect_png_header;
use ok_linalg::{
    ComputeBackend, ComputeGovernor, MemoryEstimate, PowerProfile, Preconditioner,
    SolverWorkloadKind,
};
use ok_mesh::generate_rect_2d;
use ok_solver::{
    compare_parallel_vs_counter_hx, solve_euler2d, solve_finned_heatsink_cht, BaseThermalBc,
    Euler2dConfig, HeatExchangerMode, HeatExchangerParams, HeatSinkParams, SimpleConfig,
    SimpleSolver, SimpleWorkspace,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf()
}

fn assert_offline_html(html: &str, expect_rtl: bool, tag: &str) {
    assert!(
        !html.contains("http://") && !html.contains("https://"),
        "{tag}: external URL detected"
    );
    assert!(
        !html.contains("xmlns="),
        "{tag}: forbidden xmlns attribute on SVG"
    );
    assert!(
        html.contains("Design by Osameh Karimi"),
        "{tag}: missing Osameh Karimi credit"
    );
    if expect_rtl {
        assert!(html.contains("dir=\"rtl\""), "{tag}: expected RTL");
    }
}

#[test]
fn phase27_compute_governor_profiles_cache_and_fallback() {
    let tmp = std::env::temp_dir().join("ok_cfd_p27_gov_cache");
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_p = tmp.join("hw_profile.json");

    let gov_eco = ComputeGovernor::init(None, PowerProfile::Eco, false);
    assert_eq!(gov_eco.cal.profile, PowerProfile::Eco);
    let gov_bal = ComputeGovernor::init(Some(&cache_p), PowerProfile::Balanced, true);
    let gov_perf = ComputeGovernor::init(None, PowerProfile::Performance, false);
    assert!(cache_p.is_file(), "hw_profile.json cache not written");

    let gov_cached = ComputeGovernor::init(Some(&cache_p), PowerProfile::Balanced, false);
    assert!(
        gov_cached.cal.loaded_from_cache,
        "expected hw_profile.json cache hit on second load"
    );

    let cores = gov_bal.cal.hw.logical_cores;
    let t_eco = PowerProfile::Eco.recommended_threads(cores);
    let t_bal = PowerProfile::Balanced.recommended_threads(cores);
    let t_perf = PowerProfile::Performance.recommended_threads(cores);
    assert!(t_eco >= 1 && t_eco <= t_bal && t_bal <= t_perf && t_perf == cores);

    let mem = MemoryEstimate::estimate(100_000, 200_000, gov_bal.cal.hw.safe_vram_budget_bytes);
    assert!(mem.ram_bytes > 10 * 1024 * 1024 && mem.vram_bytes > 0);

    // k-omega SST MUST remain on CPU f64 AMG under Auto routing.
    let sst_dec = gov_perf.decide(
        ComputeBackend::Auto,
        SolverWorkloadKind::TurbulentSst,
        250_000,
        500_000,
    );
    assert_eq!(sst_dec.selected_backend, ComputeBackend::Cpu);

    // Simulated runtime adaptive GPU->CPU fallback logs clearly and switches cleanly to CPU.
    let mut gov_fb = gov_perf.clone();
    let (en_msg, fa_msg) = gov_fb.record_runtime_gpu_fallback("simulated Vulkan device lost");
    assert!(en_msg.contains("Adaptive Fallback") && en_msg.contains("CPU f64 AMG"));
    assert!(fa_msg.contains("بازگشت خودکار"));
    let after_fb = gov_fb.decide(
        ComputeBackend::Gpu,
        SolverWorkloadKind::LaminarSimple,
        250_000,
        500_000,
    );
    assert_eq!(after_fb.selected_backend, ComputeBackend::Cpu);
    assert!(after_fb.fallback_triggered);

    // Workspace-level fallback trigger check
    let mesh = generate_rect_2d(8, 8, 1.0, 1.0).expect("mesh");
    let bcs = BoundarySet {
        velocity: vec![VelocityBc::Fixed([0.0; 3]); mesh.patches.len()],
        pressure: vec![PressureBc::ZeroGradient; mesh.patches.len()],
        thermal: vec![ThermalBc::Adiabatic; mesh.patches.len()],
    };
    let mut ws = SimpleWorkspace::new(&mesh, &bcs);
    let fb_lbl = ws.trigger_runtime_gpu_fallback("simulated OOM");
    assert!(fb_lbl.contains("runtime adaptive fallback") && fb_lbl.contains("CPU (f64, Amg)"));

    println!(
        "P27_GOVERNOR cores={cores} threads=({t_eco},{t_bal},{t_perf}) gpu='{}' cal_ms={:.1} xover={} cached={}",
        gov_bal.cal.hw.gpu_name,
        gov_bal.cal.calibration_ms,
        gov_bal.cal.crossover_cells,
        gov_cached.cal.loaded_from_cache
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn phase27_euler2d_prandtl_meyer_and_diamond_airfoil() {
    // 1. Prandtl-Meyer expansion fan (M=2.0, theta=10 deg)
    let exp_cfg = Euler2dConfig::expansion_fan_default();
    let exp = solve_euler2d(&exp_cfg).expect("expansion-fan");
    let pm = exp.prandtl_meyer.expect("prandtl_meyer metrics");
    println!(
        "P27_EULER2D_EXP M2={:.4} (ex {:.4}, {:.3}%) p2/p1={:.4} (ex {:.4}, {:.3}%) T2/T1={:.4} ({:.3}%) rho2/rho1={:.4} ({:.3}%) mu1={:.2}° ({:.2}%) mu2={:.2}° ({:.2}%)",
        exp.mach_down.sim,
        exp.mach_down.exact,
        exp.mach_down.err_pct,
        exp.p_ratio.sim,
        exp.p_ratio.exact,
        exp.p_ratio.err_pct,
        exp.t_ratio.sim,
        exp.t_ratio.err_pct,
        exp.rho_ratio.sim,
        exp.rho_ratio.err_pct,
        pm.mu1_deg.sim,
        pm.mu1_deg.err_pct,
        pm.mu2_deg.sim,
        pm.mu2_deg.err_pct
    );
    assert!(
        exp.mach_down.err_pct < 1.0,
        "M2 err {}%",
        exp.mach_down.err_pct
    );
    assert!(
        exp.p_ratio.err_pct < 1.0,
        "p2/p1 err {}%",
        exp.p_ratio.err_pct
    );
    assert!(
        exp.t_ratio.err_pct < 1.0,
        "T2/T1 err {}%",
        exp.t_ratio.err_pct
    );
    assert!(
        exp.rho_ratio.err_pct < 1.0,
        "rho2/rho1 err {}%",
        exp.rho_ratio.err_pct
    );
    assert!(pm.mu2_deg.err_pct < 1.0, "mu2 err {}%", pm.mu2_deg.err_pct);

    // 2. Supersonic symmetric diamond airfoil (M=2.0, t/c=0.10, AoA=0° and 4°)
    for aoa in [0.0_f64, 4.0_f64] {
        let d_cfg = Euler2dConfig::diamond_airfoil_default(aoa);
        let d_res = solve_euler2d(&d_cfg).expect("diamond-airfoil");
        let da = d_res.diamond_aero.expect("diamond_aero");
        println!(
            "P27_EULER2D_DIAMOND aoa={aoa:.1}° Cl={:.5} (ex {:.5}, {:.2}%) Cd_wave={:.5} (ex {:.5}, {:.2}%) L/D={:.3} (ex {:.3}) p_faces_err=({:.2}%,{:.2}%,{:.2}%,{:.2}%)",
            da.cl.sim,
            da.cl.exact,
            da.cl.err_pct,
            da.cd_wave.sim,
            da.cd_wave.exact,
            da.cd_wave.err_pct,
            da.l_over_d.sim,
            da.l_over_d.exact,
            da.p_faces[0].err_pct,
            da.p_faces[1].err_pct,
            da.p_faces[2].err_pct,
            da.p_faces[3].err_pct
        );
        assert!(da.cl.err_pct < 3.0, "aoa={aoa} Cl err {}%", da.cl.err_pct);
        assert!(
            da.cd_wave.err_pct < 3.0,
            "aoa={aoa} Cd_wave err {}%",
            da.cd_wave.err_pct
        );
        for (fi, fp) in da.p_faces.iter().enumerate() {
            assert!(
                fp.err_pct < 2.0,
                "aoa={aoa} face {fi} p_ratio err {}%",
                fp.err_pct
            );
        }
    }

    // 3. CLI offline HTML + polar CSV check
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let tmp = std::env::temp_dir().join("ok_cfd_p27_euler2d_cli");
    let _ = std::fs::remove_dir_all(&tmp);
    let out = Command::new(&bin)
        .args([
            "euler2d",
            "--preset",
            "diamond-airfoil",
            "--mach",
            "2.0",
            "--tc",
            "0.10",
            "--polar",
            "0,2,4",
            "--out-dir",
            tmp.to_str().unwrap(),
        ])
        .output()
        .expect("run ok-cfd euler2d diamond");
    assert!(
        out.status.success(),
        "CLI diamond-airfoil failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(tmp.join("diamond_polar.csv").is_file());
    assert_offline_html(
        &std::fs::read_to_string(tmp.join("euler2d_report_fa.html")).unwrap(),
        true,
        "diamond_fa",
    );
    assert_offline_html(
        &std::fs::read_to_string(tmp.join("euler2d_report_en.html")).unwrap(),
        false,
        "diamond_en",
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn phase27_heat_exchanger_and_heatsink_t_bulk_out() {
    // 1. Incropera Double-Pipe Heat Exchanger: Parallel vs Counter-Flow
    let base = HeatExchangerParams::incropera_default(HeatExchangerMode::CounterFlow);
    let cmp = compare_parallel_vs_counter_hx(&base).expect("hx compare");
    println!(
        "P27_HX parallel: Q={:.1}W LMTD={:.3}K eps={:.5} (ex {:.5}, {:.4}%) e_imb={:.2e} | counter: Q={:.1}W LMTD={:.3}K eps={:.5} (ex {:.5}, {:.4}%) e_imb={:.2e} | gain=+{:.2}%",
        cmp.parallel.q_total_w,
        cmp.parallel.lmtd_k,
        cmp.parallel.effectiveness,
        cmp.parallel.exact.effectiveness,
        cmp.parallel.effectiveness_err_pct,
        cmp.parallel.energy_imbalance,
        cmp.counter.q_total_w,
        cmp.counter.lmtd_k,
        cmp.counter.effectiveness,
        cmp.counter.exact.effectiveness,
        cmp.counter.effectiveness_err_pct,
        cmp.counter.energy_imbalance,
        cmp.effectiveness_gain_pct
    );
    assert!(cmp.parallel.effectiveness_err_pct < 1.0);
    assert!(cmp.counter.effectiveness_err_pct < 1.0);
    assert!(cmp.parallel.lmtd_err_pct < 1.0);
    assert!(cmp.counter.lmtd_err_pct < 1.0);
    assert!(cmp.parallel.q_err_pct < 1.0);
    assert!(cmp.counter.q_err_pct < 1.0);
    assert!(cmp.parallel.energy_imbalance < 1e-6);
    assert!(cmp.counter.energy_imbalance < 1e-6);
    assert!(
        cmp.counter.effectiveness > cmp.parallel.effectiveness,
        "Counter-Flow MUST beat Parallel-Flow effectiveness!"
    );

    // CLI hx offline HTML check
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let tmp = std::env::temp_dir().join("ok_cfd_p27_hx_cli");
    let _ = std::fs::remove_dir_all(&tmp);
    let out = Command::new(&bin)
        .args(["hx", "--mode", "both", "--out-dir", tmp.to_str().unwrap()])
        .output()
        .expect("run ok-cfd hx");
    assert!(out.status.success());
    assert!(tmp.join("hx_profile.csv").is_file());
    assert!(tmp.join("hx_summary.json").is_file());
    assert_offline_html(
        &std::fs::read_to_string(tmp.join("hx_report_fa.html")).unwrap(),
        true,
        "hx_fa",
    );
    assert_offline_html(
        &std::fs::read_to_string(tmp.join("hx_report_en.html")).unwrap(),
        false,
        "hx_en",
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // 2. Heatsink T_bulk_out First-Law consistency (< 0.5% vs Q / (rho * cp * V_dot))
    let hs_p = HeatSinkParams {
        base_bc: BaseThermalBc::FixedHeatFlux(25_000.0),
        ..HeatSinkParams::default()
    };
    let hs = solve_finned_heatsink_cht(&hs_p).expect("heatsink solve");
    let fl = find_fluid_material(&hs_p.fluid_id).expect("water");
    let dt_exact = hs.q_total_w / (fl.rho * fl.cp * hs_p.u_in * hs_p.channel_height);
    let dt_sim = hs.t_bulk_out_k - hs_p.t_in_k;
    let dt_err_pct = 100.0 * (dt_sim - dt_exact).abs() / dt_exact.abs().max(1e-12);
    println!(
        "P27_HS_TBULK T_out={:.4}K dT_sim={:.5}K dT_exact={:.5}K err={:.5}% e_imb={:.2e} jump={:.2e}",
        hs.t_bulk_out_k, dt_sim, dt_exact, dt_err_pct, hs.energy_imbalance, hs.flux_jump_rel
    );
    assert!(
        dt_err_pct < 0.5,
        "heatsink T_bulk_out mismatch {dt_err_pct:.4}% >= 0.5%"
    );
    assert!(hs.energy_imbalance < 1e-6 && hs.flux_jump_rel < 1e-10);
}

#[test]
fn phase27_preset_patches_smooth_contours_colormaps_and_tmr_overlay() {
    // 1. Audit REAL generated preset boundary patches!
    let cav = preset_visible_patch_names(CaseChoice::Cavity);
    println!("P27_PATCHES_CAVITY = {cav:?}");
    assert!(
        cav.iter().any(|p| p == "wall_left"),
        "Cavity missing wall_left"
    );
    assert!(
        cav.iter().any(|p| p == "wall_right"),
        "Cavity missing wall_right"
    );
    assert!(
        cav.iter().any(|p| p == "wall_bottom"),
        "Cavity missing wall_bottom"
    );
    assert!(
        cav.iter()
            .any(|p| p.contains("wall_top") && p.contains("moving lid")),
        "Cavity missing wall_top (moving lid)"
    );
    assert!(
        !cav.iter().any(|p| p == "inlet" || p == "outlet"),
        "Cavity MUST NOT contain inlet or outlet! got {cav:?}"
    );

    let dvd = preset_visible_patch_names(CaseChoice::DeVahlDavis);
    println!("P27_PATCHES_DVD    = {dvd:?}");
    assert!(dvd.iter().any(|p| p == "wall_hot") && dvd.iter().any(|p| p == "wall_cold"));
    assert!(!dvd.iter().any(|p| p == "inlet" || p == "outlet"));

    let pipe = preset_visible_patch_names(CaseChoice::PipeAxisym);
    println!("P27_PATCHES_PIPE   = {pipe:?}");
    assert!(
        pipe.iter().any(|p| p == "axis")
            && pipe.iter().any(|p| p == "wall")
            && pipe.iter().any(|p| p == "inlet")
            && pipe.iter().any(|p| p == "outlet")
    );

    let bfs = preset_visible_patch_names(CaseChoice::Bfs);
    println!("P27_PATCHES_BFS    = {bfs:?}");
    assert!(bfs.iter().any(|p| p == "wall_step"));

    let pst = ParametricBuilderState {
        shape: ParametricShape::ChannelBlock,
        ..Default::default()
    };
    let (cb_snap, _, _, _, _) = build_parametric_mesh_for_gui(&pst).expect("channel+block");
    let cb_patches: Vec<String> = cb_snap
        .mesh
        .patches
        .iter()
        .map(|p| p.name.clone())
        .collect();
    println!("P27_PATCHES_CHBLK  = {cb_patches:?}");
    assert!(cb_patches.iter().any(|p| p == "obstacle"));

    // 2. True Smooth bilinear contour on Cavity 16x16 (prove continuous variation INSIDE a single cell!)
    let mut mesh = generate_rect_2d(16, 16, 1.0, 1.0).expect("cavity 16x16");
    ok_gui::worker::normalize_preset_mesh_patches(CaseChoice::Cavity, &mut mesh);
    let mut vb = Vec::new();
    let mut pb = Vec::new();
    let mut tb = Vec::new();
    for p in &mesh.patches {
        if p.name.starts_with("wall_top") {
            vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
        } else if p.name == "front_and_back" {
            vb.push(VelocityBc::Symmetry);
        } else {
            vb.push(VelocityBc::Fixed([0.0; 3]));
        }
        pb.push(PressureBc::ZeroGradient);
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1.0,
        k: 1.0,
        max_iterations: 1500,
        residual_tolerance: 1e-6,
        urf_u: 0.65,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0; 3],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, _rep, _) = SimpleSolver::solve_with_precond(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        "p27_cav",
        "p27_cav",
    )
    .expect("cavity solve");
    let snap = FieldSnapshot::from_solution(
        "Cavity 16x16".to_owned(),
        mesh,
        sol.velocity.x,
        sol.velocity.y,
        sol.velocity.z,
        sol.pressure.values,
        None,
    );
    let (img, vmin, vmax, _lbl, isolines) = build_smooth_contour_image(
        &snap,
        FieldKind::VelocityMag,
        512,
        512,
        [245, 247, 251, 255],
        ContourStyle::Smooth,
        ColormapKind::Viridis,
        ScalarRangeLock::default(),
    );
    assert!(vmax > vmin && !isolines.is_empty());
    // Inspect pixels STRICTLY inside one single cell (cell (i=8, j=13) near top vortex shear: x in [256..288], y in [64..96]).
    let mut uniq = BTreeSet::new();
    for row in 68..92 {
        for col in 260..284 {
            let px = img.pixels[row * 512 + col];
            uniq.insert((px.r(), px.g(), px.b()));
        }
    }
    println!(
        "P27_SMOOTH_CAVITY_16x16 unique_colors_inside_single_cell={} isoline_levels={}",
        uniq.len(),
        isolines.len()
    );
    assert!(
        uniq.len() >= 12,
        "Smooth contour appears flat/blocky inside one 16x16 cell (only {} colors)",
        uniq.len()
    );

    // 3. Verify all 4 colormaps, manual min/max lock, and 3 vector modes
    assert_eq!(ColormapKind::ALL.len(), 4);
    assert_eq!(VectorScaleMode::ALL.len(), 3);
    let mut mid_cols = BTreeSet::new();
    for cm in ColormapKind::ALL {
        mid_cols.insert(cm.sample_rgba(0.5));
    }
    assert_eq!(mid_cols.len(), 4, "All 4 colormaps must be distinct");
    let lock = ScalarRangeLock {
        enabled: true,
        min_val: 0.1,
        max_val: 0.8,
    };
    let (_, lmin, lmax, _, _) = build_smooth_contour_image(
        &snap,
        FieldKind::VelocityMag,
        128,
        128,
        [20, 20, 24, 255],
        ContourStyle::Smooth,
        ColormapKind::Coolwarm,
        lock,
    );
    assert!((lmin - 0.1).abs() < 1e-12 && (lmax - 0.8).abs() < 1e-12);

    // 4. Live NASA TMR raw overlay datasets
    for kind in [
        TmrOverlayKind::BfsCfExp,
        TmrOverlayKind::BfsCpExp,
        TmrOverlayKind::FlatPlateUPlus,
    ] {
        let ser = load_tmr_overlay_dataset(kind)
            .unwrap_or_else(|| panic!("failed to load NASA TMR overlay {kind:?}"));
        assert!(ser.label.contains("NASA TMR Raw Data"));
        assert!(ser.points.len() >= 20);
        println!(
            "P27_VV_OVERLAY {:?} file={} points={}",
            kind,
            ser.source_file,
            ser.points.len()
        );
    }
}

#[test]
fn phase27_showcase_pngs_docs_outreach_and_bidi() {
    let root = repo_root();

    // 1. 10 clean 1280x720 showcase PNGs
    let expected_pngs = [
        "01_poiseuille_smooth.png",
        "02_cavity_re100_smooth_vectors.png",
        "03_de_vahl_davis_ra1e5_temp.png",
        "04_bfs_er1125_sst.png",
        "05_naca2412_airfoil_cgrid.png",
        "06_delaval_normal_shock.png",
        "07_euler2d_oblique_wedge.png",
        "08_euler2d_shock_reflection.png",
        "09_heatsink_pareto_cht.png",
        "10_tmr_flatplate_uplus.png",
    ];
    for fname in expected_pngs {
        let p = root.join("assets").join("showcase").join(fname);
        let bytes = std::fs::read(&p)
            .unwrap_or_else(|e| panic!("missing showcase PNG {}: {e}", p.display()));
        assert!(
            bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]),
            "{fname}: invalid PNG signature"
        );
        let (w, h) = inspect_png_header(&bytes).expect("valid IHDR");
        assert_eq!((w, h), (1280, 720), "{fname}: wrong dimensions {w}x{h}");
        assert!(
            bytes.len() > 20_000,
            "{fname}: suspiciously small ({} bytes)",
            bytes.len()
        );
    }

    // 2. Extended handbooks (>= 14 KB, offline, zero http/https/xmlns)
    for (fname, rtl) in [
        ("extended_handbook_fa.html", true),
        ("extended_handbook_en.html", false),
    ] {
        let p = root.join("examples").join("extended_labs").join(fname);
        let txt = std::fs::read_to_string(&p).expect("read extended handbook");
        assert!(
            txt.len() >= 14_000,
            "{fname} too short ({} bytes < 14000)",
            txt.len()
        );
        assert_offline_html(&txt, rtl, fname);
    }

    // 3. Professor briefs, Outreach template (zero bracket placeholders!), BENCHMARKS.md, app.rs ceiling
    let pb_fa = std::fs::read_to_string(root.join("docs/PROFESSOR_BRIEF_FA.md")).expect("brief fa");
    let pb_en = std::fs::read_to_string(root.join("docs/PROFESSOR_BRIEF_EN.md")).expect("brief en");
    assert!(pb_fa.contains("دانشگاه زابل") && pb_fa.contains("اسامه کریمی"));
    assert!(pb_en.contains("University of Zabol") && pb_en.contains("Osameh Karimi"));

    let outreach = std::fs::read_to_string(root.join("docs/OUTREACH_TEMPLATE_FA.md"))
        .expect("outreach template");
    assert!(
        outreach.contains("https://github.com/Osameh2002/ok-cfd/releases/tag/v1.0.0"),
        "outreach missing v1.0.0 release URL"
    );
    assert!(
        !outreach.contains('[') && !outreach.contains(']'),
        "OUTREACH_TEMPLATE_FA.md must contain ZERO bracket placeholders!"
    );

    let bench_md = std::fs::read_to_string(root.join("docs/BENCHMARKS.md")).expect("BENCHMARKS.md");
    assert!(bench_md.contains("25k") && bench_md.contains("100k"));

    let app_sz = std::fs::metadata(root.join("crates/ok-gui/src/app.rs"))
        .expect("app.rs")
        .len();
    println!("P27_APP_RS_BYTES = {app_sz}");
    assert!(
        app_sz <= 85_816,
        "app.rs grew past 85,816 byte Phase 27 ceiling ({app_sz} bytes)"
    );

    // 4. Single-pass fa_bidi Persian labels check
    let fa_labels = [
        "پروفایل مصرف",
        "اقتصادی",
        "متعادل",
        "حداکثر توان",
        "بادبزن انبساطی",
        "ایرفویل الماسی",
        "مبدل حرارتی ناهمسو",
        "ذخیره تصویر PNG",
        "1664 سلول",
    ];
    for raw in fa_labels {
        let shaped = fa_bidi::shape_rtl(raw);
        assert!(
            !shaped.is_empty(),
            "fa_bidi produced empty output for '{raw}'"
        );
        // Zero unshaped Persian/Arabic base letters left in Presentation Forms output
        let unshaped = shaped
            .chars()
            .filter(|&c| {
                (0x0621..=0x064A).contains(&(c as u32)) || (0x067E..=0x06CC).contains(&(c as u32))
            })
            .count();
        assert_eq!(
            unshaped, 0,
            "unshaped Persian glyph in '{raw}' -> '{shaped}'"
        );
    }
    let cell_lbl = format_cell_count_label(Lang::Fa, 1664);
    assert_eq!(cell_lbl, fa_bidi::shape_rtl("1664 سلول"));
    assert!(cell_lbl.contains("1664"));
}

#[test]
fn phase27_isolated_v1_release_zip_gate() {
    let root = repo_root();
    let zip_path = root
        .join("dist")
        .join("v1.0.0")
        .join("ok-cfd-v1.0.0-windows-x64.zip");
    if !zip_path.is_file() {
        panic!(
            "Release archive missing at {}; run deploy_current.ps1 -VersionDir dist\\v1.0.0 -ReleaseLabel v1.0.0 -StageFromTarget -CreateZip first",
            zip_path.display()
        );
    }

    let iso_dir = std::env::temp_dir().join("ok_cfd_v1_isolated");
    let _ = std::fs::remove_dir_all(&iso_dir);
    std::fs::create_dir_all(&iso_dir).expect("create isolated dir");

    let expand = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                zip_path.display(),
                iso_dir.display()
            ),
        ])
        .output()
        .expect("expand release zip");
    assert!(
        expand.status.success(),
        "Expand-Archive failed: {}",
        String::from_utf8_lossy(&expand.stderr)
    );

    // 1. Verify EVERY hash in FULL_PACKAGE_SHA256.txt (BAD=0)
    let sums_raw = std::fs::read_to_string(iso_dir.join("FULL_PACKAGE_SHA256.txt"))
        .expect("read FULL_PACKAGE_SHA256.txt");
    let mut checked = 0_usize;
    let mut bad = 0_usize;
    for line in sums_raw.lines() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        let expected_hash = &s[..64];
        let rel = s[66..].trim();
        let fp = iso_dir.join(rel);
        let actual = sha256_file(&fp).unwrap_or_default();
        if actual != expected_hash {
            eprintln!("BAD_SHA256 {rel}: expected={expected_hash} actual={actual}");
            bad += 1;
        }
        checked += 1;
    }
    println!("P27_ISOLATED_FULL_PACKAGE_SHA256 checked={checked} BAD={bad}");
    assert!(checked >= 45 && bad == 0);

    // 2. Verify bundled labs=6, extended_labs=6, showcase=10 PNGs
    let labs_n = std::fs::read_dir(iso_dir.join("examples/lab_manual"))
        .expect("lab_manual")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("okproj"))
        .count();
    let ext_n = std::fs::read_dir(iso_dir.join("examples/extended_labs"))
        .expect("extended_labs")
        .filter_map(Result::ok)
        .count();
    let sc_n = std::fs::read_dir(iso_dir.join("assets/showcase"))
        .expect("showcase")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("png"))
        .count();
    assert_eq!(labs_n, 6, "expected 6 .okproj in isolated lab_manual");
    assert_eq!(ext_n, 6, "expected 6 files in isolated extended_labs");
    assert_eq!(sc_n, 10, "expected 10 PNGs in isolated assets/showcase");

    // 3. Isolated ok-cfd.exe version + validate-tier2 + MCP 7 tools + Windows FileVersionInfo
    let iso_exe = iso_dir.join("ok-cfd.exe");
    let ver = Command::new(&iso_exe)
        .arg("version")
        .current_dir(&iso_dir)
        .output()
        .expect("isolated version");
    let ver_txt = String::from_utf8_lossy(&ver.stdout);
    assert!(ver.status.success());
    assert!(ver_txt.contains("ok-cfd 0.1.0"));
    assert!(ver_txt.contains("v1.0.0"));
    assert!(ver_txt.contains("v0.9.1"));
    assert!(ver_txt.contains("designed_by: Osameh Karimi"));

    let t2 = Command::new(&iso_exe)
        .arg("validate-tier2")
        .current_dir(&iso_dir)
        .output()
        .expect("isolated validate-tier2");
    let t2_txt = String::from_utf8_lossy(&t2.stdout);
    let file_missing = t2_txt.matches("FILE_MISSING").count();
    let sha_match = t2_txt.matches("sha256=MATCH").count();
    println!(
        "P27_ISOLATED_TIER2 FILE_MISSING={file_missing} SHA256_MATCH_ROWS={sha_match} labs={labs_n} extended_labs={ext_n} showcase={sc_n}"
    );
    assert!(t2.status.success() && file_missing == 0 && sha_match >= 3);

    // MCP tools/list -> exactly 7 tools
    let mut child = Command::new(&iso_exe)
        .args(["mcp", "--workspace-root", iso_dir.to_str().unwrap()])
        .current_dir(&iso_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn isolated mcp");
    {
        let stdin = child.stdin.as_mut().expect("mcp stdin");
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{{}}}}"#
        )
        .expect("write tools/list");
    }
    let mcp_out = child.wait_with_output().expect("mcp output");
    let mcp_txt = String::from_utf8_lossy(&mcp_out.stdout);
    let v: serde_json::Value = serde_json::from_str(mcp_txt.lines().next().unwrap_or("{}"))
        .expect("valid MCP JSON-RPC response");
    let n_tools = v["result"]["tools"].as_array().map_or(0, Vec::len);
    println!("P27_ISOLATED_MCP tools={n_tools}");
    assert_eq!(n_tools, 7, "MCP must expose exactly 7 tools");

    // Windows FileVersionInfo check
    let fvi = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "$vi=(Get-Item -LiteralPath '{}').VersionInfo; Write-Output ($vi.ProductVersion + '|' + $vi.FileVersion + '|' + $vi.CompanyName)",
                iso_exe.display()
            ),
        ])
        .output()
        .expect("FileVersionInfo");
    let fvi_s = String::from_utf8_lossy(&fvi.stdout).trim().to_owned();
    println!("P27_ISOLATED_FVI = {fvi_s}");
    assert!(fvi_s.starts_with("v1.0.0|0.1.0.0|Osameh Karimi"));

    // Clean isolated extraction directory completely
    let _ = std::fs::remove_dir_all(&iso_dir);
    assert!(!iso_dir.exists(), "isolated temp dir not cleaned up");
}
