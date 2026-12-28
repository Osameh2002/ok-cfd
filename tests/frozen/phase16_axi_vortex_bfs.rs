//! Phase 16 (`v0.9.9-beta`) regression contract:
//! 1. Exact `2D Axisymmetric` 1-radian wedge FVM:
//!    - Hydrostatic/quiescent patch test (`p = 101,325 Pa` -> `|u| < 1e-12`).
//!    - Circular pipe `Hagen-Poiseuille`: `u(r)` vs `2*U_mean*(1 - (r/R)^2)`, `u_max/U_mean ≈ 2.0`,
//!      Darcy `f_dev` vs `64 / Re_D`, and constant heat-flux `q''` `Nu_D` vs `48/11 ≈ 4.3636`.
//!    - Axisymmetric converging-diverging nozzle mass conservation (`integral(u_x * 2*pi*r dr)`).
//! 2. Self-sustained `von Kármán` vortex shedding (`channel_block Re=100`, `CentralDeferred(1.0)`,
//!    6 cells across `D`, controlled symmetry-breaking startup kick, `cycles >= 4`, `decay_ratio >= 0.85`).
//! 3. `BFS ER=1.125 DevIn` convergence root-cause fix (`Barth-Jespersen` limiter stall vs
//!    smooth `Venkatakrishnan { k: 1.0 }` reaching `conv=true`, strict `10%` tol untouched).
//! 4. `fa_bidi` shaping & zero double-shaping on new Persian Axisymmetric labels + `Axis` BC auto-detection.

use std::path::PathBuf;

use ok_core::{
    compare_curve_in_overlap, parse_backstep_exp_cf_curve, parse_backstep_exp_cp_bottom_curve,
};
use ok_fvm::{
    BoundarySet, ConvectionScheme, PressureBc, ScalarField, SlopeLimiter, ThermalBc, VectorField,
    VelocityBc,
};
use ok_gui::fa_bidi::shape_rtl;
use ok_gui::i18n::Lang;
use ok_gui::worker::{default_custom_patch_bc, CustomBcKind, CustomFluidConfig};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_channel_block_2d, generate_nozzle_axisymmetric_2d, generate_parametric_bfs_2d,
    generate_pipe_axisymmetric_2d, generate_rect_2d, to_axisymmetric_1rad, ChannelBlockParams,
    NozzleDiffuserParams, ParametricBfsParams,
};
use ok_solver::{
    compute_axisym_mass_flow_rates, compute_local_h_and_nu_heat_flux, compute_patch_forces,
    compute_pressure_drop_and_darcy_f, compute_strouhal_and_metrics, BackendOptions,
    DevelopedInletProfile, FlowSolution, ForceSample, PimpleSolver, SimpleConfig, SimpleSolver,
    SstConfig, SstSolver, TimeScheme, TransientConfig, TransientKickConfig,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn pipe_or_nozzle_bcs(mesh: &ok_mesh::Mesh, u_in: f64, q_flux: Option<f64>) -> BoundarySet {
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
                tb.push(if q_flux.is_some() {
                    ThermalBc::FixedTemperature(300.0)
                } else {
                    ThermalBc::Adiabatic
                });
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
                tb.push(ThermalBc::Adiabatic);
            }
            "axis" | "front_and_back" => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
                tb.push(ThermalBc::Adiabatic);
            }
            _ => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
                tb.push(match q_flux {
                    Some(q) => ThermalBc::FixedHeatFlux(q),
                    None => ThermalBc::Adiabatic,
                });
            }
        }
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

#[test]
fn phase16_axisymmetric_quiescent_and_negative_radius_rejection() {
    // 1. Negative y (= r < 0) MUST be rejected cleanly.
    let mut neg_mesh = generate_rect_2d(4, 4, 1.0, 0.2).expect("rect");
    neg_mesh.nodes_y[0] = -0.05;
    assert!(
        to_axisymmetric_1rad(&neg_mesh).is_err(),
        "negative radius must be rejected"
    );

    // 2. Quiescent constant-pressure patch test at 1 atm (101,325 Pa) -> |u| < 1e-12.
    let pipe = generate_pipe_axisymmetric_2d(1.0, 0.1, 16, 10, 0.0).expect("axi pipe");
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &pipe.patches {
        match p.name.as_str() {
            "inlet" | "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(101_325.0));
            }
            "axis" | "front_and_back" => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
        }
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
        cp: 1000.0,
        k: 1.0,
        max_iterations: 40,
        residual_tolerance: 1e-12,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.85,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0, 0.0, 0.0],
        initial_pressure: 101_325.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _, _) = SimpleSolver::solve_with_options(
        &pipe,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        BackendOptions::default(),
        None,
        None,
        "phase16_quiescent",
        "phase16",
    )
    .expect("quiescent solve");
    let max_u = sol
        .velocity
        .x
        .iter()
        .zip(sol.velocity.y.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(0.0_f64, f64::max);
    println!(
        "PHASE16_AXI_QUIESCENT p0=101325 iters={} max_u={max_u:.3e}",
        rep.iterations
    );
    assert!(
        max_u < 1e-12,
        "axisymmetric quiescent patch test failed: max_u={max_u:.3e}"
    );
}

#[test]
fn phase16_axisymmetric_pipe_hagen_poiseuille_nu_and_nozzle() {
    let is_release = !cfg!(debug_assertions);
    let (nx, nr, max_it, tol) = if is_release {
        (60, 24, 1500, 1e-7)
    } else {
        (30, 12, 600, 1e-6)
    };
    let r_pipe = 0.05_f64;
    let d_pipe = 2.0 * r_pipe;
    let l_pipe = 3.0_f64;
    let u_mean = 1.0_f64;
    let rho = 1.0_f64;
    let mu = 0.005_f64; // Re_D = 20.0
    let k_cond = 1.0_f64;
    let q_flux = 50.0_f64;

    let pipe = generate_pipe_axisymmetric_2d(l_pipe, r_pipe, nx, nr, 0.0).expect("pipe mesh");
    let bcs = pipe_or_nozzle_bcs(&pipe, u_mean, Some(q_flux));
    let cfg = SimpleConfig {
        rho,
        mu,
        cp: 1000.0,
        k: k_cond,
        max_iterations: max_it,
        residual_tolerance: tol,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: true,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [u_mean, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _, _) = SimpleSolver::solve_with_options(
        &pipe,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        BackendOptions::default(),
        None,
        None,
        "phase16_axi_pipe",
        "phase16",
    )
    .expect("axi pipe solve");
    assert!(rep.converged, "axi pipe must converge");

    // 1. Parabolic profile u(r) = 2*U*(1-(r/R)^2) and u_max/U_mean ≈ 2.0
    let x_target = 2.2;
    let dx_best = (0..pipe.n_cells)
        .map(|c| (pipe.cell_centers_x[c] - x_target).abs())
        .fold(f64::INFINITY, f64::min);
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    let mut u_max_dev = 0.0_f64;
    for c in 0..pipe.n_cells {
        if (pipe.cell_centers_x[c] - x_target).abs() <= dx_best + 1e-6 {
            let r = pipe.cell_centers_y[c];
            let u_ex = 2.0 * u_mean * (1.0 - (r / r_pipe).powi(2));
            err2 += (sol.velocity.x[c] - u_ex).powi(2);
            ref2 += u_ex.powi(2);
            u_max_dev = u_max_dev.max(sol.velocity.x[c]);
        }
    }
    let u_l2_rel = (err2 / ref2).sqrt();
    let ratio = u_max_dev / u_mean;
    assert!(u_l2_rel < 0.02, "u(r) L2_rel too high: {u_l2_rel}");
    assert!((ratio - 2.0).abs() < 0.05, "u_max/U_mean={ratio} vs 2.0");

    // 2. Developed Darcy friction factor f vs 64/Re_D
    let dm = compute_pressure_drop_and_darcy_f(&pipe, &sol, rho, mu, d_pipe).expect("darcy");
    let p_at = |xt: f64| -> (f64, f64) {
        let best = (0..pipe.n_cells)
            .map(|c| (pipe.cell_centers_x[c] - xt).abs())
            .fold(f64::INFINITY, f64::min);
        let (mut num, mut den, mut xavg) = (0.0, 0.0, 0.0);
        for c in 0..pipe.n_cells {
            if (pipe.cell_centers_x[c] - xt).abs() <= best + 1e-6 {
                let w = pipe.cell_centers_y[c];
                num += sol.pressure.values[c] * w;
                xavg += pipe.cell_centers_x[c] * w;
                den += w;
            }
        }
        (xavg / den, num / den)
    };
    let (x1, p1) = p_at(1.5);
    let (x2, p2) = p_at(2.5);
    let f_dev = ((p1 - p2) / (x2 - x1)) * d_pipe / (0.5 * rho * u_mean * u_mean);
    let f_err = (f_dev - dm.f_laminar_plates).abs() / dm.f_laminar_plates;
    assert!((dm.f_laminar_plates - 64.0 / dm.re_dh).abs() < 1e-12);
    assert!(
        f_err < 0.02,
        "f_dev={f_dev} vs 64/Re_D={}",
        dm.f_laminar_plates
    );

    // 3. Constant heat-flux Nu_D vs 48/11 ≈ 4.3636
    let nu_samples = compute_local_h_and_nu_heat_flux(
        &pipe,
        "wall_top",
        q_flux,
        k_cond,
        d_pipe,
        &sol,
        sol.temperature.as_ref().expect("T field"),
    );
    let nu_dev: Vec<f64> = nu_samples
        .iter()
        .filter(|s| s.x >= 2.0 && s.x <= 2.8)
        .map(|s| s.nu)
        .collect();
    let nu_avg = nu_dev.iter().sum::<f64>() / nu_dev.len() as f64;
    let nu_exact = 48.0 / 11.0;
    let nu_err = (nu_avg - nu_exact).abs() / nu_exact;
    assert!(nu_err < 0.02, "Nu_dev={nu_avg} vs 48/11={nu_exact}");

    println!(
        "PHASE16_AXI_PIPE cells={} iters={} mass={:.2e} u_L2_rel={:.3}% u_max/U_mean={ratio:.4} Re_D={:.2} f_dev={f_dev:.4} f_64/Re={:.4} (err={:.2}%) Nu_dev={nu_avg:.4} Nu_48/11={nu_exact:.4} (err={:.2}%)",
        pipe.n_cells, rep.iterations, rep.mass_imbalance, u_l2_rel * 100.0, dm.re_dh, dm.f_laminar_plates, f_err * 100.0, nu_err * 100.0
    );

    // 4. Axisymmetric converging-diverging nozzle mass conservation (integral rho*u*2*pi*r dr)
    let noz = generate_nozzle_axisymmetric_2d(&NozzleDiffuserParams {
        length: 1.0,
        inlet_height: 0.2,
        outlet_height: 0.3,
        throat_height: Some(0.12),
        throat_frac: 0.45,
        nx: if is_release { 32 } else { 16 },
        ny: if is_release { 16 } else { 8 },
        stretch_y: 0.0,
    })
    .expect("axi nozzle");
    let noz_bcs = pipe_or_nozzle_bcs(&noz, 1.0, None);
    let (noz_sol, noz_rep, _, _) = SimpleSolver::solve_with_options(
        &noz,
        &noz_bcs,
        &SimpleConfig {
            solve_energy: false,
            max_iterations: 800,
            residual_tolerance: 1e-8,
            ..cfg
        },
        Preconditioner::Amg,
        BackendOptions::default(),
        None,
        None,
        "phase16_axi_nozzle",
        "phase16",
    )
    .expect("axi nozzle solve");
    assert!(noz_rep.converged);
    let outlet_patch = noz
        .patches
        .iter()
        .find(|p| p.name == "outlet")
        .expect("outlet");
    let backflow_faces = noz_sol.mass_flux[outlet_patch.start..outlet_patch.end]
        .iter()
        .filter(|&&mf| mf < 0.0)
        .count();
    let (m_in, m_out) = compute_axisym_mass_flow_rates(&noz, &noz_sol).expect("mass flow");
    let m_err = (m_in - m_out).abs() / m_in;
    let exact_m = std::f64::consts::PI * 0.1_f64.powi(2) * 1.0;
    println!(
        "PHASE16_AXI_NOZZLE cells={} iters={} solver_mass_imb={:.3e} outlet_backflow_faces={} m_in_2pi={m_in:.6e} m_out_2pi={m_out:.6e} exact={exact_m:.6e} mass_err={m_err:.3e}",
        noz.n_cells, noz_rep.iterations, noz_rep.mass_imbalance, backflow_faces
    );
    assert!(m_err < 1e-5, "nozzle mass conservation err={m_err:.3e}");
    assert!((m_in - exact_m).abs() / exact_m < 1e-12);
}

#[test]
fn phase16_von_karman_self_sustained_channel_block() {
    let is_release = !cfg!(debug_assertions);
    let (nx, ny, dt, n_steps) = if is_release {
        (88, 48, 0.08, 1000)
    } else {
        (24, 12, 0.10, 12)
    };
    let cb = generate_channel_block_2d(&ChannelBlockParams {
        channel_len: 18.0,
        channel_height: 8.0,
        block_x: 4.0,
        block_width: 1.0,
        block_height: 1.0,
        block_y_bottom: Some(3.5),
        nx,
        ny,
        stretch_y: 0.0,
    })
    .expect("channel_block");
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &cb.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "obstacle" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let init = FlowSolution {
        velocity: VectorField::new(cb.n_cells, [1.0, 0.0, 0.0]),
        pressure: ScalarField::new(cb.n_cells, 0.0),
        temperature: None,
        mass_flux: vec![0.0; cb.n_faces()],
    };
    let cfg = TransientConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1005.0,
        k: 0.026,
        dt,
        n_steps,
        time_scheme: TimeScheme::Bdf2,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        n_piso_correctors: 2,
        n_outer_correctors: if is_release { 5 } else { 3 },
        urf_u: 0.75,
        urf_p: 0.35,
        outer_tolerance: 1e-5,
        solve_energy: false,
        solve_z_momentum: false,
        n_non_ortho_correctors: 0,
    };
    let mut samples = Vec::with_capacity(n_steps);
    let cb_ref = &cb;
    let (_sol, rep) = PimpleSolver::solve_with_kick(
        &cb,
        &bcs,
        &cfg,
        init,
        Some(TransientKickConfig {
            v_amplitude: 0.15,
            duration_s: 2.0,
        }),
        |_step, t, sol| {
            let frc = compute_patch_forces(cb_ref, "obstacle", 1.0, 0.01, 1.0, 1.0, sol)
                .expect("obstacle forces");
            samples.push(ForceSample {
                t,
                cd: frc.cd,
                cl: frc.cl,
                fx: frc.fx_total,
                fy: frc.fy_total,
            });
            Ok(())
        },
    )
    .expect("pimple vortex run");
    let vm = compute_strouhal_and_metrics(&samples, 1.0, 1.0, 0.45);
    println!(
        "PHASE16_VORTEX cells={} steps={} t_end={:.2}s max_cfl={:.3} mass={:.2e} Cd_mean={:.4} Cl_amp={:.4} St={:?} cycles={} decay_ratio={:?} note=\"{}\"",
        cb.n_cells, rep.steps, rep.final_time, rep.max_cfl, rep.final_mass_imbalance, vm.cd_mean, vm.cl_amp, vm.strouhal, vm.n_cycles, vm.decay_ratio, vm.status_note
    );
    if is_release {
        assert!(
            vm.n_cycles >= 4,
            "expected >= 4 cycles, got {}",
            vm.n_cycles
        );
        assert!(
            vm.cl_amp > 0.05,
            "expected sustained Cl_amp > 0.05, got {}",
            vm.cl_amp
        );
        let dr = vm.decay_ratio.expect("decay_ratio must be computed");
        assert!(
            dr >= 0.85,
            "expected self-sustained decay_ratio >= 0.85, got {dr}"
        );
    }
}

#[test]
fn phase16_bfs_er1125_devin_venkatakrishnan_converges() {
    let root = repo_root();
    let cf_raw = std::fs::read_to_string(
        root.join("validation/datasets/raw/Backstep_validation__cf.exp.dat"),
    )
    .expect("cf.exp.dat");
    let cp_raw = std::fs::read_to_string(
        root.join("validation/datasets/raw/Backstep_validation__cp.expnew.dat"),
    )
    .expect("cp.expnew.dat");
    let exp_cf = parse_backstep_exp_cf_curve(&cf_raw).expect("parse cf");
    let exp_cp_raw = parse_backstep_exp_cp_bottom_curve(&cp_raw, true).expect("parse cp");
    let ref_at_m4 = exp_cp_raw
        .iter()
        .copied()
        .min_by(|a, b| (a[0] + 4.0).abs().total_cmp(&(b[0] + 4.0).abs()))
        .map_or(0.0, |p| p[1]);
    let exp_cp: Vec<[f64; 2]> = exp_cp_raw
        .iter()
        .map(|&[x, c]| [x, c - ref_at_m4])
        .collect();

    if cfg!(debug_assertions) {
        let prof = DevelopedInletProfile {
            u_bulk: 1.0,
            y_min: 1.0,
            y_max: 9.0,
            power_n: 7.0,
            ti: 0.045,
        };
        assert!(prof.velocity_at(5.0) > 1.0);
        assert!(prof.k_at(5.0) > 0.0 && prof.omega_at(5.0) > 0.0);
        println!("PHASE16_BFS_DEBUG=PASS (full solve executes in --release)");
        return;
    }

    for n in [24_usize, 36_usize] {
        let p = ParametricBfsParams::driver_seegmiller_er1125(n);
        let mesh = generate_parametric_bfs_2d(&p).expect("bfs mesh");
        let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
        for patch in &mesh.patches {
            match patch.name.as_str() {
                "inlet" => {
                    vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                }
                "outlet" => {
                    vb.push(VelocityBc::ZeroGradient);
                    pb.push(PressureBc::FixedValue(0.0));
                }
                "front_and_back" => {
                    vb.push(VelocityBc::Symmetry);
                    pb.push(PressureBc::ZeroGradient);
                }
                _ => {
                    vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                }
            }
            tb.push(ThermalBc::Adiabatic);
        }
        let bcs = BoundarySet {
            velocity: vb,
            pressure: pb,
            thermal: tb,
        };
        let mu = 1.0 / 36_000.0;
        let cfg = SstConfig {
            rho: 1.0,
            mu,
            k_inlet: 1.5 * 0.03_f64.powi(2),
            omega_inlet: 5.0,
            max_iterations: 3000,
            residual_tolerance: 1e-4,
            urf_u: 0.45,
            urf_p: 0.2,
            urf_turb: 0.4,
            initial_velocity: [1.0, 0.0, 0.0],
            wall_patches: vec![
                "wall_bottom".to_owned(),
                "wall_step".to_owned(),
                "wall_top".to_owned(),
            ],
            log_every: None,
        };
        let prof = DevelopedInletProfile {
            u_bulk: 1.0,
            y_min: p.step_height,
            y_max: p.step_height + p.inlet_height,
            power_n: 7.0,
            ti: 0.045,
        };
        let (sol, rep) = SstSolver::solve_with_inlet_profile(
            &mesh,
            &bcs,
            &cfg,
            ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 }),
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            prof,
            "phase16_bfs_venkat",
            "phase16",
        )
        .expect("bfs venkat solve");
        let xr = SstSolver::bfs_reattachment_x(&mesh, &sol).expect("xr");
        let (cf_c, cp_c) = SstSolver::bfs_full_bottom_wall_cf_cp(&mesh, 1.0, mu, 1.0, &sol);
        let cf_m = compare_curve_in_overlap(&exp_cf, &cf_c).expect("cf overlap");
        let cp_m = compare_curve_in_overlap(&exp_cp, &cp_c).expect("cp overlap");
        println!(
            "PHASE16_BFS_VENKAT N={n} cells={} iters={} conv={} res_u={:.2e} res_v={:.2e} res_p={:.2e} res_k={:.2e} res_w={:.2e} mass={:.2e} y+=[{:.2},{:.2}] xr/H={xr:.4} Cf_L2_rel={:.2}% Cp_L2_rel={:.2}%",
            mesh.n_cells,
            rep.iterations,
            rep.converged,
            rep.res_u,
            rep.res_v,
            rep.res_p,
            rep.res_k,
            rep.res_omega,
            rep.mass_imbalance,
            rep.y_plus_min,
            rep.y_plus_max,
            cf_m.l2_rel * 100.0,
            cp_m.l2_rel * 100.0
        );
        assert!(
            rep.converged,
            "expected Venkatakrishnan DevIn N={n} to converge cleanly"
        );
    }
}

#[test]
fn phase16_fa_bidi_and_axis_bc_detection() {
    let labels = [
        "متقارن‌محوری",
        "محور تقارن",
        "لوله دایره‌ای",
        "مسطح (2D Planar)",
        "متقارن‌محوری (2D Axisymmetric)",
        "لوله دایره‌ای (Hagen-Poiseuille)",
    ];
    for raw in labels {
        let shaped = shape_rtl(raw);
        assert!(!shaped.is_empty() && shaped != raw);
        assert!(
            !shaped.contains('\u{200C}') && !shaped.contains('\u{0654}') && !shaped.contains('ء')
        );
    }
    assert_eq!(
        Lang::Fa.case_label("pipe_axisym"),
        shape_rtl("لوله دایره‌ای (Hagen-Poiseuille)")
    );
    let axis_bc = default_custom_patch_bc("axis");
    assert_eq!(axis_bc.kind, CustomBcKind::Axis);
    let _fl = CustomFluidConfig::default();
}
