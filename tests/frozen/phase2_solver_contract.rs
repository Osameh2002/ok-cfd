//! FROZEN Phase 2 (`V0.2`) physics solver verification & validation contract tests.
//! Do NOT weaken or delete assertions.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_mesh::generate_rect_2d;
use ok_solver::{BoussinesqConfig, SimpleConfig, SimpleSolver};

fn tmp_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp")
}

fn case_file_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/cases/poiseuille_2d.json")
}

#[test]
fn couette_2d_matches_linear_analytical_profile() {
    let t0 = Instant::now();
    let (nx, ny, lx, ly) = (40_usize, 20_usize, 1.0_f64, 0.1_f64);
    let u0 = 1.0_f64;
    let mesh = generate_rect_2d(nx, ny, lx, ly).expect("couette mesh");

    let mut vel_bcs = Vec::with_capacity(mesh.patches.len());
    let mut p_bcs = Vec::with_capacity(mesh.patches.len());
    let mut t_bcs = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            // Uniform mean velocity U0/2 develops purely via wall shear diffusion into U0 * y/H.
            "inlet" => {
                vel_bcs.push(VelocityBc::Fixed([0.5 * u0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vel_bcs.push(VelocityBc::ZeroGradient);
                p_bcs.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" => {
                vel_bcs.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            "wall_top" => {
                vel_bcs.push(VelocityBc::Fixed([u0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            _ => {
                vel_bcs.push(VelocityBc::Symmetry);
                p_bcs.push(PressureBc::ZeroGradient);
            }
        }
        t_bcs.push(ThermalBc::Adiabatic);
    }

    let bcs = BoundarySet {
        velocity: vel_bcs,
        pressure: p_bcs,
        thermal: t_bcs,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1.0,
        k: 1.0,
        max_iterations: 4000,
        residual_tolerance: 1e-7,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.5 * u0, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };

    let (sol, report) =
        SimpleSolver::solve(&mesh, &bcs, &cfg, "couette_2d", "test").expect("solve couette");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let i_col = nx - 2;
    for j in 0..ny {
        let c = j * nx + i_col;
        let y = mesh.cell_centers_y[c];
        let u_exact = u0 * (y / ly);
        let u_num = sol.velocity.x[c];
        err_sq += (u_num - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;

    println!(
        "COUETTE | iters={} converged={} rel_l2={rel_l2_pct:.6}% mass_imb={:.3e} elapsed_ms={elapsed_ms:.2}",
        report.iterations, report.converged, report.mass_imbalance
    );
    assert!(report.converged, "couette did not converge: {:?}", report);
    assert!(
        rel_l2_pct < 0.1,
        "couette L2 error {rel_l2_pct:.6}% >= 0.1%"
    );
    assert!(
        report.mass_imbalance < 1e-6,
        "couette mass imbalance {:.3e} >= 1e-6",
        report.mass_imbalance
    );
}

#[test]
fn poiseuille_2d_matches_parabolic_profile_and_dpdx() {
    let t0 = Instant::now();
    let (nx, ny, lx, ly) = (80_usize, 24_usize, 1.0_f64, 0.1_f64);
    let rho = 1.0_f64;
    let mu = 0.01_f64;
    let u_avg = 1.0_f64; // Re_H = 10 -> L_e ~ 0.05 m << 1.0 m
    let mesh = generate_rect_2d(nx, ny, lx, ly).expect("poiseuille mesh");

    let mut vel_bcs = Vec::with_capacity(mesh.patches.len());
    let mut p_bcs = Vec::with_capacity(mesh.patches.len());
    let mut t_bcs = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vel_bcs.push(VelocityBc::Fixed([u_avg, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vel_bcs.push(VelocityBc::ZeroGradient);
                p_bcs.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vel_bcs.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            _ => {
                vel_bcs.push(VelocityBc::Symmetry);
                p_bcs.push(PressureBc::ZeroGradient);
            }
        }
        t_bcs.push(ThermalBc::Adiabatic);
    }

    let bcs = BoundarySet {
        velocity: vel_bcs,
        pressure: p_bcs,
        thermal: t_bcs,
    };
    let cfg = SimpleConfig {
        rho,
        mu,
        cp: 1.0,
        k: 1.0,
        max_iterations: 6000,
        residual_tolerance: 1e-7,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [u_avg, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };

    let (sol, report) =
        SimpleSolver::solve(&mesh, &bcs, &cfg, "poiseuille_2d", "test").expect("solve poiseuille");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    let i_out = nx - 2;
    for j in 0..ny {
        let c = j * nx + i_out;
        let eta = 2.0 * mesh.cell_centers_y[c] / ly - 1.0;
        let u_exact = 1.5 * u_avg * (1.0 - eta * eta);
        let u_num = sol.velocity.x[c];
        err_sq += (u_num - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;

    // Developed centerline pressure gradient between x = 0.5 and x = 0.85
    let i1 = (0.5 * nx as f64) as usize;
    let i2 = (0.85 * nx as f64) as usize;
    let j_mid = ny / 2;
    let c1 = j_mid * nx + i1;
    let c2 = j_mid * nx + i2;
    let dpdx_num = (sol.pressure.values[c2] - sol.pressure.values[c1])
        / (mesh.cell_centers_x[c2] - mesh.cell_centers_x[c1]);
    let dpdx_exact = -12.0 * mu * u_avg / (ly * ly);
    let dpdx_err_pct = ((dpdx_num - dpdx_exact) / dpdx_exact).abs() * 100.0;

    println!(
        "POISEUILLE | iters={} converged={} rel_l2={rel_l2_pct:.6}% dpdx_num={dpdx_num:.6} dpdx_ref={dpdx_exact:.6} dpdx_err={dpdx_err_pct:.4}% mass_imb={:.3e} elapsed_ms={elapsed_ms:.2}",
        report.iterations, report.converged, report.mass_imbalance
    );
    assert!(
        report.converged,
        "poiseuille did not converge: {:?}",
        report
    );
    assert!(
        rel_l2_pct < 0.5,
        "poiseuille L2 error {rel_l2_pct:.6}% >= 0.5%"
    );
    assert!(
        dpdx_err_pct < 1.0,
        "poiseuille dp/dx error {dpdx_err_pct:.4}% >= 1.0%"
    );
    assert!(
        report.mass_imbalance < 1e-6,
        "poiseuille mass imbalance {:.3e} >= 1e-6",
        report.mass_imbalance
    );
}

fn solve_de_vahl_davis(
    ra: f64,
    n: usize,
    max_iters: usize,
    urf_u: f64,
    urf_p: f64,
    urf_t: f64,
) -> (f64, f64, f64, f64, usize, bool, f64) {
    let t0 = Instant::now();
    let pr = 0.71_f64;
    let rho = 1.0_f64;
    let cp = 1.0_f64;
    let mu = (pr / ra).sqrt();
    let k = 1.0 / (ra * pr).sqrt();
    let t_hot = 1.0_f64;
    let t_cold = 0.0_f64;

    let mesh = generate_rect_2d(n, n, 1.0, 1.0).expect("dvd mesh");
    let mut vel_bcs = Vec::with_capacity(mesh.patches.len());
    let mut p_bcs = Vec::with_capacity(mesh.patches.len());
    let mut t_bcs = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                // Left wall: hot isothermal no-slip
                vel_bcs.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(ThermalBc::FixedTemperature(t_hot));
            }
            "outlet" => {
                // Right wall: cold isothermal no-slip
                vel_bcs.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(ThermalBc::FixedTemperature(t_cold));
            }
            "wall_bottom" | "wall_top" => {
                vel_bcs.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(ThermalBc::Adiabatic);
            }
            _ => {
                vel_bcs.push(VelocityBc::Symmetry);
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(ThermalBc::Adiabatic);
            }
        }
    }

    let bcs = BoundarySet {
        velocity: vel_bcs,
        pressure: p_bcs,
        thermal: t_bcs,
    };
    let cfg = SimpleConfig {
        rho,
        mu,
        cp,
        k,
        max_iterations: max_iters,
        residual_tolerance: 1e-6,
        urf_u,
        urf_p,
        urf_t,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: true,
        boussinesq: Some(BoussinesqConfig {
            gravity: [0.0, -1.0, 0.0],
            beta: 1.0,
            t_ref: 0.5,
        }),
        solve_z_momentum: false,
        initial_velocity: [0.0, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 0.5,
        log_every: None,
    };

    let (sol, report) = SimpleSolver::solve(&mesh, &bcs, &cfg, "de_vahl_davis", "test")
        .expect("solve de vahl davis");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t_field = sol.temperature.as_ref().expect("temperature field");
    let q_hot = SimpleSolver::patch_heat_flux(&mesh, "inlet", k, t_hot, t_field).expect("q_hot");
    let q_cold =
        SimpleSolver::patch_heat_flux(&mesh, "outlet", k, t_cold, t_field).expect("q_cold");
    let nu_hot = q_hot / (k * (t_hot - t_cold));
    let nu_cold = (-q_cold) / (k * (t_hot - t_cold));
    let heat_balance_pct = ((q_hot + q_cold).abs() / q_hot.abs().max(1e-30)) * 100.0;

    (
        nu_hot,
        nu_cold,
        heat_balance_pct,
        report.mass_imbalance,
        report.iterations,
        report.converged,
        elapsed_ms,
    )
}

#[test]
fn de_vahl_davis_ra1e3_and_ra1e4() {
    let cases = [
        (
            1e3_f64, 1.118_f64, 32_usize, 5000_usize, 0.65_f64, 0.3_f64, 0.9_f64,
        ),
        (
            1e4_f64, 2.243_f64, 40_usize, 6000_usize, 0.55_f64, 0.25_f64, 0.85_f64,
        ),
    ];

    for (ra, nu_ref, n, max_it, urf_u, urf_p, urf_t) in cases {
        let (nu_hot, nu_cold, hb_pct, mass_imb, iters, conv, ms) =
            solve_de_vahl_davis(ra, n, max_it, urf_u, urf_p, urf_t);
        let err_pct = ((nu_hot - nu_ref) / nu_ref).abs() * 100.0;
        println!(
            "DVD Ra={ra:.0e} ({n}x{n}) | Nu_hot={nu_hot:.4} Nu_cold={nu_cold:.4} ref={nu_ref:.3} err={err_pct:.3}% heat_bal={hb_pct:.4}% mass_imb={mass_imb:.3e} iters={iters} conv={conv} elapsed_ms={ms:.1}"
        );
        assert!(conv, "DVD Ra={ra:.0e} did not converge");
        assert!(
            err_pct < 2.0,
            "DVD Ra={ra:.0e} Nu error {err_pct:.3}% >= 2.0%"
        );
        assert!(
            hb_pct < 1.0,
            "DVD Ra={ra:.0e} heat balance error {hb_pct:.4}% >= 1.0%"
        );
    }
}

#[test]
fn de_vahl_davis_ra1e5_release_benchmark() {
    // Run Ra = 1e5 fully in --release (64x64 grid); keep debug test suite fast and honest.
    if cfg!(debug_assertions) {
        println!("DVD Ra=1e+05 skipped in debug profile (executed & asserted in --release).");
        return;
    }
    let ra = 1e5_f64;
    let nu_ref = 4.519_f64;
    let (nu_hot, nu_cold, hb_pct, mass_imb, iters, conv, ms) =
        solve_de_vahl_davis(ra, 64, 12000, 0.45, 0.2, 0.8);
    let err_pct = ((nu_hot - nu_ref) / nu_ref).abs() * 100.0;
    println!(
        "DVD Ra={ra:.0e} (64x64) | Nu_hot={nu_hot:.4} Nu_cold={nu_cold:.4} ref={nu_ref:.3} err={err_pct:.3}% heat_bal={hb_pct:.4}% mass_imb={mass_imb:.3e} iters={iters} conv={conv} elapsed_ms={ms:.1}"
    );
    assert!(conv, "DVD Ra=1e5 did not converge");
    assert!(err_pct < 2.5, "DVD Ra=1e5 Nu error {err_pct:.3}% >= 2.5%");
    assert!(
        hb_pct < 1.0,
        "DVD Ra=1e5 heat balance error {hb_pct:.4}% >= 1.0%"
    );
}

#[test]
fn cli_run_poiseuille_case_produces_valid_vtu() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let case_path = case_file_path();
    let out_vtu = tmp_dir().join("poiseuille_out.vtu");

    let out = Command::new(bin)
        .args([
            "run",
            case_path.to_str().expect("utf8"),
            "--out",
            out_vtu.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd run");
    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("case_name: poiseuille_2d_laminar"));
    assert!(stdout.contains("mass_imbalance:"));

    let xml = fs::read_to_string(&out_vtu).expect("read vtu");
    assert!(xml.contains("<VTKFile type=\"UnstructuredGrid\""));
    assert!(xml.contains("Name=\"velocity\""));
    assert!(xml.contains("Name=\"pressure\""));
    assert!(xml.contains("</VTKFile>"));
    let _ = fs::remove_file(&out_vtu);
}
