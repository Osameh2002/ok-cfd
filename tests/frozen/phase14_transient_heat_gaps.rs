//! Phase 14 (`v0.9.7-beta`) regression contract:
//! 1. Transient von Kármán vortex shedding (`Channel + Block`, `Re=100`, `Cd/Cl/St`, `_forces.csv`,
//!    offline HTML `<svg>` with zero `http://`/`https://`, synthetic sine-wave Strouhal unit test).
//! 2. Analytical internal-flow Darcy friction factor (`f = 96 / Re_Dh` on laminar Poiseuille) and
//!    constant heat flux wall BC (`Wall: Heat Flux q''`, `-k dT/dn = q''`, parallel-plates
//!    fully-developed `Nu = 140/17 ≈ 8.235`).
//! 3. Real `SimpleSolver` solves of `cd_nozzle` and `elbow_90` (closing Phase 13 gap).
//! 4. Developed 1/7-power-law inlet study on `BFS ER=1.125` via `validate-tier2 --run-bfs`
//!    (`uniform N=24` vs `developed_1/7 N=24` vs `developed_1/7 N=36`, keeping strict `10%` tol).
//! 5. Persian `fa_bidi` shaping & ZWNJ stripping on new Phase 14 labels.

use std::path::PathBuf;
use std::process::Command;

use ok_fvm::{
    BoundarySet, ConvectionScheme, PressureBc, ScalarField, ThermalBc, VectorField, VelocityBc,
};
use ok_gui::fa_bidi::shape_rtl;
use ok_gui::worker::{
    build_simple_from_custom_msh, default_custom_patch_bc, CustomFluidConfig, WallThermalMode,
};
use ok_io::{
    forces_csv_path, write_forces_csv, write_offline_html_report_with_xy, HtmlReportData,
    ReportLang, ResidualPoint, XyCurve, XyPlotKind,
};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_channel_block_2d, generate_elbow_90_2d, generate_nozzle_diffuser_2d, generate_rect_2d,
    ChannelBlockParams, Elbow90Params, NozzleDiffuserParams,
};
use ok_solver::{
    compute_local_h_and_nu_heat_flux, compute_patch_forces, compute_pressure_drop_and_darcy_f,
    compute_strouhal_and_metrics, FlowSolution, ForceSample, PimpleSolver, SimpleConfig,
    SimpleSolver, TimeScheme, TransientConfig,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[allow(clippy::too_many_arguments)]
fn solve_uniform_inlet(
    mesh: &ok_mesh::Mesh,
    u_in: f64,
    rho: f64,
    mu: f64,
    max_iters: usize,
    tol: f64,
    urf_u: f64,
    urf_p: f64,
    label: &str,
) -> (FlowSolution, ok_solver::SolveReport) {
    let mut vel = Vec::with_capacity(mesh.patches.len());
    let mut pres = Vec::with_capacity(mesh.patches.len());
    let mut therm = Vec::with_capacity(mesh.patches.len());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vel.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vel.push(VelocityBc::ZeroGradient);
                pres.push(PressureBc::FixedValue(0.0));
            }
            "front_and_back" => {
                vel.push(VelocityBc::Symmetry);
                pres.push(PressureBc::ZeroGradient);
            }
            _ => {
                vel.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
            }
        }
        therm.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vel,
        pressure: pres,
        thermal: therm,
    };
    let cfg = SimpleConfig {
        rho,
        mu,
        cp: 1005.0,
        k: 0.026,
        max_iterations: max_iters,
        residual_tolerance: tol,
        urf_u,
        urf_p,
        urf_t: 0.85,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [u_in * 0.5, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _pi, _bk) = SimpleSolver::solve_with_options(
        mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        ok_solver::BackendOptions {
            backend: ok_linalg::ComputeBackend::Cpu,
            gpu_first: false,
            max_threads: None,
        },
        None,
        None,
        label,
        "phase14_test",
    )
    .expect("SimpleSolver solve");
    (sol, rep)
}

#[test]
fn phase14_strouhal_unit_and_vortex_shedding_channel_block() {
    // 1. Exact synthetic sine-wave Strouhal extractor unit test
    let freq_true = 0.15_f64;
    let d_char = 1.0_f64;
    let u_ref = 1.0_f64;
    let synth: Vec<ForceSample> = (0..400)
        .map(|i| {
            let t = i as f64 * 0.1;
            let cl = 0.30 * (2.0 * std::f64::consts::PI * freq_true * t).sin();
            let cd = 1.65 + 0.08 * (4.0 * std::f64::consts::PI * freq_true * t).cos();
            ForceSample {
                t,
                cd,
                cl,
                fx: cd * 0.5,
                fy: cl * 0.5,
            }
        })
        .collect();
    let sm = compute_strouhal_and_metrics(&synth, d_char, u_ref, 0.25);
    let st_est = sm.strouhal.expect("synthetic Strouhal must be detected");
    assert!(
        (st_est - freq_true * d_char / u_ref).abs() < 1e-3,
        "synthetic St={st_est} vs expected {freq_true}"
    );
    assert!((sm.cd_mean - 1.65).abs() < 0.02, "cd_mean={}", sm.cd_mean);
    assert!((sm.cl_amp - 0.30).abs() < 0.01, "cl_amp={}", sm.cl_amp);
    assert!(sm.n_cycles >= 3);

    let short = &synth[..30];
    let short_m = compute_strouhal_and_metrics(short, d_char, u_ref, 0.0);
    assert!(
        short_m.strouhal.is_none(),
        "short window must honestly return strouhal=None"
    );
    println!(
        "PHASE14_STROUHAL_UNIT=PASS St={st_est:.5} Cd_mean={:.4} Cl_amp={:.4} cycles={}",
        sm.cd_mean, sm.cl_amp, sm.n_cycles
    );

    // 2. Real transient PIMPLE/BDF2 run on Channel + Block (`obstacle` patch)
    let is_release = !cfg!(debug_assertions);
    let (nx, ny, dt, n_steps) = if is_release {
        (48, 24, 0.20, 200)
    } else {
        (24, 12, 0.20, 12)
    };
    let re = 100.0_f64;
    let rho = 1.0_f64;
    let u_in = 1.0_f64;
    let mu = rho * u_in * d_char / re;
    let mesh = generate_channel_block_2d(&ChannelBlockParams {
        channel_len: 18.0,
        channel_height: 8.0,
        block_x: 4.0,
        block_width: d_char,
        block_height: d_char,
        block_y_bottom: Some(3.48),
        nx,
        ny,
        stretch_y: 0.0,
    })
    .expect("channel_block mesh");

    let mut vel = Vec::with_capacity(mesh.patches.len());
    let mut pres = Vec::with_capacity(mesh.patches.len());
    let mut therm = Vec::with_capacity(mesh.patches.len());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vel.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vel.push(VelocityBc::ZeroGradient);
                pres.push(PressureBc::FixedValue(0.0));
            }
            "obstacle" => {
                vel.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
            }
            _ => {
                vel.push(VelocityBc::Symmetry);
                pres.push(PressureBc::ZeroGradient);
            }
        }
        therm.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vel,
        pressure: pres,
        thermal: therm,
    };
    let nc = mesh.n_cells;
    let init = FlowSolution {
        velocity: VectorField::new(nc, [u_in, 0.0, 0.0]),
        pressure: ScalarField::new(nc, 0.0),
        temperature: None,
        mass_flux: vec![0.0; mesh.n_faces()],
    };
    let cfg = TransientConfig {
        rho,
        mu,
        cp: 1005.0,
        k: 0.026,
        dt,
        n_steps,
        time_scheme: TimeScheme::Bdf2,
        convection_scheme: ConvectionScheme::CentralDeferred(0.85),
        n_piso_correctors: 2,
        n_outer_correctors: 3,
        urf_u: 0.7,
        urf_p: 0.3,
        outer_tolerance: 1e-4,
        solve_energy: false,
        solve_z_momentum: false,
        n_non_ortho_correctors: 0,
    };

    let mut samples = Vec::with_capacity(n_steps);
    let mref = &mesh;
    let (_sol, rep) = PimpleSolver::solve(&mesh, &bcs, &cfg, init, |step, t, sol| {
        let frc = compute_patch_forces(mref, "obstacle", rho, mu, u_in, d_char, sol)
            .expect("obstacle forces");
        assert!(frc.cd.is_finite() && frc.cl.is_finite());
        samples.push(ForceSample {
            t,
            cd: frc.cd,
            cl: frc.cl,
            fx: frc.fx_total,
            fy: frc.fy_total,
        });
        if is_release && (step == 1 || step % 40 == 0 || step == n_steps) {
            println!(
                "  VORTEX step={step:3}/{n_steps} t={t:5.2}s Cd={:.4} Cl={:.4}",
                frc.cd, frc.cl
            );
        }
        Ok(())
    })
    .expect("PIMPLE vortex solve");
    assert_eq!(samples.len(), n_steps);
    assert!(rep.max_cfl.is_finite() && rep.final_mass_imbalance.is_finite());
    let vm = compute_strouhal_and_metrics(&samples, d_char, u_in, 0.35);
    println!(
        "PHASE14_VORTEX_SHEDDING cells={nc} steps={} t_end={:.2}s max_cfl={:.3} mass={:.3e} Cd_mean={:.4} Cl_amp={:.4} St={:?} cycles={} note=\"{}\" [Secondary literature range for square cylinder Re=100: Cd~1.4-2.1, St~0.14-0.16; NOT a lab dataset]",
        rep.steps, rep.final_time, rep.max_cfl, rep.final_mass_imbalance, vm.cd_mean, vm.cl_amp, vm.strouhal, vm.n_cycles, vm.status_note
    );
    assert!(vm.cd_mean.is_finite() && vm.cd_mean > 0.2);

    // 3. Export _forces.csv + offline HTML report embedding Cd(t) and Cl(t) SVG
    let tmp = std::env::temp_dir().join("ok_cfd_phase14_vortex");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");
    let csv_main = tmp.join("vortex.csv");
    let fcsv = forces_csv_path(&csv_main);
    let rows: Vec<[f64; 3]> = samples.iter().map(|s| [s.t, s.cd, s.cl]).collect();
    write_forces_csv(&rows, &fcsv).expect("write forces csv");
    let ftxt = std::fs::read_to_string(&fcsv).expect("read forces csv");
    assert!(ftxt.starts_with("t,Cd,Cl"));
    assert_eq!(ftxt.lines().count(), n_steps + 1);

    let xy = vec![
        XyCurve {
            kind: XyPlotKind::DragCdT,
            id: "cd_t",
            title_en: "Drag Coefficient Cd(t)",
            title_fa: "ضریب درگ Cd(t)",
            x_label: "t [s]",
            y_label: "Cd",
            points: samples.iter().map(|s| [s.t, s.cd]).collect(),
        },
        XyCurve {
            kind: XyPlotKind::LiftClT,
            id: "cl_t",
            title_en: "Lift Coefficient Cl(t)",
            title_fa: "ضریب لیفت Cl(t)",
            x_label: "t [s]",
            y_label: "Cl",
            points: samples.iter().map(|s| [s.t, s.cl]).collect(),
        },
    ];
    let q = mesh.inspect_quality();
    let html_path = tmp.join("vortex_report.html");
    let report = HtmlReportData {
        lang: ReportLang::Fa,
        release_label: "v0.9.7-beta".to_owned(),
        internal_version: ok_core::OK_VERSION.to_owned(),
        title: "گزارش گردابه‌ریزی گذرا".to_owned(),
        case_name: "Channel+Block Re=100".to_owned(),
        case_source: "parametric:channel_block".to_owned(),
        case_sha256: ok_core::sha256_hex(b"phase14_vortex"),
        backend_used: "CPU-PIMPLE-BDF2".to_owned(),
        fluid_summary: format!("rho={rho}, mu={mu:.4}"),
        bc_lines: vec!["obstacle -> NoSlipWall".to_owned()],
        mesh_n_cells: mesh.n_cells,
        mesh_n_nodes: mesh.n_nodes(),
        mesh_n_internal_faces: mesh.n_internal_faces,
        mesh_n_boundary_faces: mesh.n_boundary_faces,
        mesh_quality_status: q.status.as_str().to_owned(),
        mesh_max_non_orth_deg: q.max_non_orthogonality_deg,
        mesh_max_skewness: q.max_skewness,
        mesh_max_aspect_ratio: q.max_aspect_ratio,
        mesh_gauss_closure_err: q.max_gauss_closure_error,
        iterations: rep.steps,
        elapsed_ms: 0.0,
        termination: "TransientCompleted".to_owned(),
        verification: "Unproven".to_owned(),
        validation: "SecondaryLitRange".to_owned(),
        res_u: 0.0,
        res_v: 0.0,
        res_p: 0.0,
        res_t: None,
        tol_requested: 1e-4,
        tol_effective: 1e-4,
        mass_imbalance: rep.final_mass_imbalance,
        max_u: u_in,
        qoi_summary: format!(
            "Cd_mean={:.4} Cl_amp={:.4} St={:?}",
            vm.cd_mean, vm.cl_amp, vm.strouhal
        ),
        y_plus_min: None,
        y_plus_max: None,
        nu_value: None,
        xr_over_h: None,
        history: vec![ResidualPoint {
            iter: 1,
            res_u: 1.0,
            res_v: 1.0,
            res_p: 1.0,
            res_t: 0.0,
            mass_imbalance: rep.final_mass_imbalance,
        }],
        gci: None,
    };
    write_offline_html_report_with_xy(&report, &xy, &html_path).expect("html vortex");
    let html = std::fs::read_to_string(&html_path).expect("read html");
    assert!(!html.to_ascii_lowercase().contains("http://"));
    assert!(!html.to_ascii_lowercase().contains("https://"));
    assert!(html.contains("data-xy-id=\"cd_t\""));
    assert!(html.contains("data-xy-id=\"cl_t\""));
    assert!(html.contains("dir=\"rtl\""));
    assert!(html.contains("<svg"));
    let _ = std::fs::remove_dir_all(&tmp);
    println!("PHASE14_VORTEX_EXPORT=PASS");
}

#[test]
fn phase14_analytical_darcy_f_and_constant_heat_flux_nu() {
    // Long low-Re 2D parallel-plate channel so entrance length << L
    let lx = 10.0_f64;
    let h = 0.2_f64;
    let d_h = 2.0 * h;
    let rho = 1.0_f64;
    let u_in = 1.0_f64;
    let mu = 0.02_f64; // Re_Dh = 1 * 1 * 0.4 / 0.02 = 20, L_e ~ 0.4 m (4% of L)
    let cp = 100.0_f64;
    let k_cond = 1.0_f64;
    let q_flux = 50.0_f64;
    let mesh = generate_rect_2d(50, 20, lx, h).expect("rect channel");

    let mut vel = Vec::with_capacity(mesh.patches.len());
    let mut pres = Vec::with_capacity(mesh.patches.len());
    let mut therm = Vec::with_capacity(mesh.patches.len());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vel.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
                therm.push(ThermalBc::FixedTemperature(300.0));
            }
            "outlet" => {
                vel.push(VelocityBc::ZeroGradient);
                pres.push(PressureBc::FixedValue(0.0));
                therm.push(ThermalBc::Adiabatic);
            }
            "wall_bottom" | "wall_top" => {
                vel.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
                therm.push(ThermalBc::FixedHeatFlux(q_flux));
            }
            _ => {
                vel.push(VelocityBc::Symmetry);
                pres.push(PressureBc::ZeroGradient);
                therm.push(ThermalBc::Adiabatic);
            }
        }
    }
    let bcs = BoundarySet {
        velocity: vel,
        pressure: pres,
        thermal: therm,
    };
    let cfg = SimpleConfig {
        rho,
        mu,
        cp,
        k: k_cond,
        max_iterations: 4000,
        residual_tolerance: 1e-7,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: true,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [u_in, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _pi, _bk) = SimpleSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        ok_solver::BackendOptions {
            backend: ok_linalg::ComputeBackend::Cpu,
            gpu_first: false,
            max_threads: None,
        },
        None,
        None,
        "poiseuille_heat_flux",
        "phase14_darcy_nu",
    )
    .expect("poiseuille heat flux solve");
    assert!(
        rep.converged,
        "did not converge: iters={} res_p={}",
        rep.iterations, rep.res_p
    );

    // 1. Darcy friction factor vs 96 / Re_Dh (report both full-channel and fully-developed interior window)
    let dm = compute_pressure_drop_and_darcy_f(&mesh, &sol, rho, mu, d_h).expect("darcy metrics");
    let full_err_pct = (dm.f_darcy - dm.f_laminar_plates).abs() / dm.f_laminar_plates * 100.0;

    let slice_p = |x_target: f64| -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for c in 0..mesh.n_cells {
            if (mesh.cell_centers_x[c] - x_target).abs() < 0.105 {
                num += sol.pressure.values[c] * mesh.cell_volumes[c];
                den += mesh.cell_volumes[c];
            }
        }
        num / den
    };
    let dp_dev = slice_p(3.0) - slice_p(8.0);
    let f_dev = dp_dev * d_h / (0.5 * rho * dm.u_mean * dm.u_mean * 5.0);
    let dev_err_pct = (f_dev - dm.f_laminar_plates).abs() / dm.f_laminar_plates * 100.0;
    println!(
        "PHASE14_DARCY iters={} Re_Dh={:.2} dP_full={:.4} f_full={:.4} (err={:.2}%) dP_dev={:.4} f_dev={:.4} f_exact={:.4} (err={:.2}%)",
        rep.iterations, dm.re_dh, dm.delta_p, dm.f_darcy, full_err_pct, dp_dev, f_dev, dm.f_laminar_plates, dev_err_pct
    );
    assert!(
        dev_err_pct < 3.0,
        "developed Darcy f error {dev_err_pct:.2}% exceeded 3%"
    );

    // 2. Constant heat flux Nu(x) vs exact 140/17 ≈ 8.2353 (two equally heated parallel plates)
    let t_field = sol.temperature.as_ref().expect("temperature field");
    let nu_samples =
        compute_local_h_and_nu_heat_flux(&mesh, "wall_bottom", q_flux, k_cond, d_h, &sol, t_field);
    let dev_nu_vals: Vec<f64> = nu_samples
        .iter()
        .filter(|s| s.x >= 5.0 && s.x <= 8.8)
        .map(|s| s.nu)
        .collect();
    assert!(!dev_nu_vals.is_empty());
    let nu_avg = dev_nu_vals.iter().sum::<f64>() / dev_nu_vals.len() as f64;
    let nu_exact = 140.0 / 17.0;
    let nu_err_pct = (nu_avg - nu_exact).abs() / nu_exact * 100.0;
    println!(
        "PHASE14_CONST_HEAT_FLUX n_dev={} Nu_sim={:.4} Nu_exact={:.4} (err={:.2}%)",
        dev_nu_vals.len(),
        nu_avg,
        nu_exact,
        nu_err_pct
    );
    assert!(
        nu_err_pct < 8.0,
        "constant heat flux Nu error {nu_err_pct:.2}% exceeded 8% (sim={nu_avg:.4}, exact={nu_exact:.4})"
    );

    // 3. Verify Custom BC Editor accepts WallThermalMode::HeatFlux and emits ThermalBc::FixedHeatFlux
    let mut wall_bc = default_custom_patch_bc("wall_bottom");
    wall_bc.wall_thermal_mode = WallThermalMode::HeatFlux;
    wall_bc.wall_heat_flux = q_flux;
    let mut top_bc = default_custom_patch_bc("wall_top");
    top_bc.wall_thermal_mode = WallThermalMode::HeatFlux;
    top_bc.wall_heat_flux = q_flux;
    let mut in_bc = default_custom_patch_bc("inlet");
    in_bc.u = u_in;
    in_bc.temp_k = Some(300.0);
    let out_bc = default_custom_patch_bc("outlet");
    let fluid = CustomFluidConfig {
        rho,
        mu,
        solve_energy: true,
        cp,
        k: k_cond,
    };
    let (_cfg2, bcs2, _spec2, bc_lines) = build_simple_from_custom_msh(
        &mesh,
        std::path::Path::new("test.msh"),
        &fluid,
        &[in_bc, out_bc, wall_bc, top_bc],
        500,
        1e-6,
        "hf_check",
    )
    .expect("custom bc heat flux");
    assert!(bcs2.thermal.contains(&ThermalBc::FixedHeatFlux(q_flux)));
    assert!(bc_lines.iter().any(|l| l.contains("q''=")));
    println!("PHASE14_CUSTOM_BC_HEAT_FLUX=PASS");
}

#[test]
fn phase14_solve_cd_nozzle_and_elbow_90() {
    // 1. Converging-diverging nozzle (`cd_nozzle`)
    let cd = generate_nozzle_diffuser_2d(&NozzleDiffuserParams {
        length: 1.0,
        inlet_height: 0.25,
        outlet_height: 0.25,
        throat_height: Some(0.14),
        throat_frac: 0.45,
        nx: 32,
        ny: 16,
        stretch_y: 0.0,
    })
    .expect("cd_nozzle mesh");
    let (sol_cd, rep_cd) =
        solve_uniform_inlet(&cd, 0.5, 1.0, 0.01, 2000, 1e-6, 0.7, 0.3, "cd_nozzle");
    let dm_cd = compute_pressure_drop_and_darcy_f(&cd, &sol_cd, 1.0, 0.01, 0.5);
    println!(
        "PHASE14_CD_NOZZLE cells={} iters={} conv={} mass={:.3e} res_p={:.3e} dP={:?}",
        cd.n_cells,
        rep_cd.iterations,
        rep_cd.converged,
        rep_cd.mass_imbalance,
        rep_cd.res_p,
        dm_cd.map(|m| m.delta_p)
    );
    assert!(rep_cd.mass_imbalance.is_finite() && rep_cd.mass_imbalance < 1e-4);
    assert!(rep_cd.converged, "cd_nozzle failed to converge");

    // 2. 90° curved elbow (`elbow_90`)
    let elbow = generate_elbow_90_2d(&Elbow90Params::default()).expect("elbow_90 mesh");
    let (sol_el, rep_el) =
        solve_uniform_inlet(&elbow, 0.5, 1.0, 0.01, 2500, 1e-6, 0.6, 0.25, "elbow_90");
    let inlet = elbow.patches.iter().find(|p| p.name == "inlet").unwrap();
    let outlet = elbow.patches.iter().find(|p| p.name == "outlet").unwrap();
    let avg_p = |start: usize, end: usize| -> f64 {
        let mut s = 0.0;
        let mut a = 0.0;
        for f in start..end {
            let fa = elbow.face_area_mag[f];
            s += sol_el.pressure.values[elbow.owner[f]] * fa;
            a += fa;
        }
        s / a
    };
    let dp_el = avg_p(inlet.start, inlet.end) - avg_p(outlet.start, outlet.end);
    println!(
        "PHASE14_ELBOW_90 cells={} iters={} conv={} mass={:.3e} res_p={:.3e} dP={dp_el:.4e}",
        elbow.n_cells, rep_el.iterations, rep_el.converged, rep_el.mass_imbalance, rep_el.res_p
    );
    assert!(rep_el.mass_imbalance.is_finite() && rep_el.mass_imbalance < 1e-4);
    assert!(rep_el.converged, "elbow_90 failed to converge");
}

#[test]
fn phase14_bfs_er1125_developed_inlet_cli() {
    if cfg!(debug_assertions) {
        println!("PHASE14_BFS_DEV_INLET=SKIP_DEBUG");
        return;
    }
    let root = repo_root();
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let out = Command::new(bin)
        .args([
            "validate-tier2",
            "--validation-dir",
            root.join("validation").to_str().expect("utf8"),
            "--run-bfs",
            "--bfs-n",
            "18",
        ])
        .output()
        .expect("validate-tier2 bfs");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    assert!(stdout.contains("ER=1.125"));
    assert!(stdout.contains("inlet=uniform"));
    assert!(stdout.contains("inlet=developed_1/7"));
    assert!(stdout.contains("O2(BJ)"));
    assert!(stdout.contains("N=24"));
    assert!(stdout.contains("N=36"));
    for line in stdout.lines() {
        if line.contains("scheme=O1") || line.contains("Coarse O1 screening") {
            assert!(!line.contains("verdict=Validated"));
        }
    }
    println!("PHASE14_BFS_DEV_INLET=PASS");
}

#[test]
fn phase14_fa_bidi_new_labels() {
    let cases = [
        "شار حرارتی ثابت",
        "گردابه‌ریزی گذرا",
        "ضریب درگ/لیفت/استروهال",
    ];
    for raw in cases {
        let shaped = shape_rtl(raw);
        let double_shaped = shape_rtl(&shaped);
        assert!(!shaped.is_empty());
        assert!(!shaped.contains('\u{200C}'), "ZWNJ leaked in {shaped:?}");
        assert!(
            !shaped.contains('\u{0654}'),
            "hamza above leaked in {shaped:?}"
        );
        assert_ne!(shaped, double_shaped, "double-shaping on {raw}");
    }
    println!("PHASE14_FA_BIDI=PASS");
}
