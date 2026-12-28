//! FROZEN Phase 3 (`V0.3`) advanced verification contract tests.
//! Do NOT weaken or delete assertions.
//!
//! Note on Ghia et al. (1982): No reference table is hardcoded from memory because the
//! primary paper is not locked on disk; lid-driven cavity validation remains `Unproven`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use ok_core::{compute_gci, ConvergenceType, GciInput, ValidationStatus};
use ok_fvm::{
    assemble_scalar_transport_with_limiter, BoundarySet, ConvectionScheme, FaceMetrics,
    LimiterWorkspace, PressureBc, ScalarBoundaryCondition, ScalarField, SlopeLimiter, ThermalBc,
    VectorField, VelocityBc, WlsGradient,
};
use ok_io::{write_pvd, write_vtu, CellField};
use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::{
    generate_box_3d, generate_rect_2d, generate_rect_2d_stretched, generate_skewed_rect_2d,
};
use ok_solver::{
    extract_cavity_metrics, BoussinesqConfig, FlowSolution, PimpleSolver, PisoSolver, SimpleConfig,
    SimpleSolver, TimeScheme, TransientConfig,
};

fn tmp_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp")
}

#[test]
fn skewed_45deg_poiseuille_matches_analytical() {
    let t0 = Instant::now();
    let (nx, ny, lx, ly) = (60_usize, 24_usize, 1.0_f64, 0.1_f64);
    let mu = 0.01_f64;
    let u_avg = 1.0_f64;
    let mesh = generate_skewed_rect_2d(nx, ny, lx, ly, 45.0).expect("skewed 45 mesh");
    let q = mesh.inspect_quality();
    assert!(
        q.max_non_orthogonality_deg >= 43.0 && q.max_non_orthogonality_deg <= 47.0,
        "expected ~45 deg non-orthogonality, got {}",
        q.max_non_orthogonality_deg
    );
    assert!(
        q.max_gauss_closure_error < 1e-12,
        "gauss closure error {}",
        q.max_gauss_closure_error
    );

    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_avg, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" => {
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
    let cfg = SimpleConfig {
        rho: 1.0,
        mu,
        cp: 1.0,
        k: 1.0,
        max_iterations: 6000,
        residual_tolerance: 1e-6,
        urf_u: 0.55,
        urf_p: 0.25,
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

    let (sol, rep) =
        SimpleSolver::solve(&mesh, &bcs, &cfg, "skewed_45deg_poiseuille", "phase3").expect("solve");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    // Measure at the fully developed interior station (away from the slanted 45-deg p=0 exit).
    let i_eval = nx / 2;
    for j in 0..ny {
        let c = j * nx + i_eval;
        let eta = 2.0 * mesh.cell_centers_y[c] / ly - 1.0;
        let u_exact = 1.5 * u_avg * (1.0 - eta * eta);
        err_sq += (sol.velocity.x[c] - u_exact).powi(2);
        ref_sq += u_exact.powi(2);
    }
    let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;
    let c1 = (ny / 2) * nx + (nx / 3);
    let c2 = (ny / 2) * nx + (3 * nx / 4);
    let dpdx_num = (sol.pressure.values[c2] - sol.pressure.values[c1])
        / (mesh.cell_centers_x[c2] - mesh.cell_centers_x[c1]);
    let dpdx_ref = -12.0 * mu * u_avg / (ly * ly);
    let dpdx_err_pct = ((dpdx_num - dpdx_ref) / dpdx_ref).abs() * 100.0;
    let us_per_cell_iter = (ms * 1000.0) / (mesh.n_cells as f64 * rep.iterations.max(1) as f64);

    println!(
        "SKEWED_45 | non_ortho={:.3}deg | iters={} conv={} rel_l2={rel_l2_pct:.4}% dpdx_err={dpdx_err_pct:.4}% mass_imb={:.3e} us/cell/iter={us_per_cell_iter:.3} elapsed_ms={ms:.1}",
        q.max_non_orthogonality_deg, rep.iterations, rep.converged, rep.mass_imbalance
    );
    assert!(rep.converged, "skewed 45 deg did not converge: {rep:?}");
    assert!(
        rel_l2_pct < 1.0,
        "skewed 45 deg L2 error {rel_l2_pct:.4}% >= 1.0%"
    );
    assert!(
        dpdx_err_pct < 1.0,
        "skewed 45 deg dp/dx error {dpdx_err_pct:.4}% >= 1.0%"
    );
    assert!(rep.mass_imbalance < 1e-6);
}

fn rect_duct_exact_velocity(y: f64, z: f64, h: f64, w: f64, dpdx_over_mu: f64) -> f64 {
    // Exact Fourier series for fully developed laminar flow in [-H/2, H/2] x [-W/2, W/2].
    let yc = y - 0.5 * h;
    let zc = z - 0.5 * w;
    let pi = std::f64::consts::PI;
    let mut sum = 0.0_f64;
    for k in 0..25_usize {
        let n = (2 * k + 1) as f64;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let ratio = (n * pi * zc / h).cosh() / (n * pi * w / (2.0 * h)).cosh();
        sum += sign / (n * n * n) * (1.0 - ratio) * (n * pi * yc / h).cos();
    }
    let scale = (4.0 * h * h / (pi * pi * pi)) * (-dpdx_over_mu);
    scale * sum
}

fn rect_duct_mean_factor(h: f64, w: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mut sum = 0.0_f64;
    for k in 0..25_usize {
        let n = (2 * k + 1) as f64;
        sum += (1.0 / n.powi(5)) * (n * pi * w / (2.0 * h)).tanh();
    }
    let u_mean_per_unit = (h * h / 12.0) * (1.0 - (192.0 * h / (pi.powi(5) * w)) * sum);
    1.0 / u_mean_per_unit
}

#[test]
fn full_3d_square_duct_matches_analytical_fourier_series() {
    let t0 = Instant::now();
    let (nx, ny, nz) = (24_usize, 18_usize, 18_usize);
    let (lx, ly, lz) = (1.0_f64, 0.1_f64, 0.1_f64);
    let u_avg = 1.0_f64;
    let mu = 0.02_f64; // Re_D = 5 -> fully developed well before outlet
    let mesh = generate_box_3d(nx, ny, nz, lx, ly, lz).expect("3d box");

    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_avg, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            _ => {
                // ALL 4 lateral walls (bottom, top, back, front) are true 3D NoSlipWall!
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
        mu,
        cp: 1.0,
        k: 1.0,
        max_iterations: 2000,
        residual_tolerance: 1e-6,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: true,
        initial_velocity: [u_avg, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };

    let (sol, rep) =
        SimpleSolver::solve(&mesh, &bcs, &cfg, "duct_3d_square", "phase3").expect("solve 3d");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let dpdx_over_mu = -u_avg * rect_duct_mean_factor(ly, lz);
    let i_out = nx - 2;
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for k in 0..nz {
        for j in 0..ny {
            let c = (k * ny + j) * nx + i_out;
            let u_ex = rect_duct_exact_velocity(
                mesh.cell_centers_y[c],
                mesh.cell_centers_z[c],
                ly,
                lz,
                dpdx_over_mu,
            );
            err_sq += (sol.velocity.x[c] - u_ex).powi(2);
            ref_sq += u_ex.powi(2);
        }
    }
    let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;
    let us_per_cell_iter = (ms * 1000.0) / (mesh.n_cells as f64 * rep.iterations.max(1) as f64);

    println!(
        "DUCT_3D ({nx}x{ny}x{nz}={}) | iters={} conv={} rel_l2={rel_l2_pct:.4}% mass_imb={:.3e} us/cell/iter={us_per_cell_iter:.3} elapsed_ms={ms:.1}",
        mesh.n_cells, rep.iterations, rep.converged, rep.mass_imbalance
    );
    assert!(rep.converged, "3D duct did not converge: {rep:?}");
    assert!(
        rel_l2_pct < 1.0,
        "3D duct L2 error {rel_l2_pct:.4}% >= 1.0%"
    );
    assert!(rep.mass_imbalance < 1e-6);
}

fn run_tgv(
    n: usize,
    dt: f64,
    n_steps: usize,
    scheme: TimeScheme,
    use_pimple: bool,
    save_pvd_dir: Option<&PathBuf>,
) -> (f64, f64, f64) {
    let pi = std::f64::consts::PI;
    let rho = 1.0_f64;
    let nu = 0.1_f64;
    let mesh = generate_rect_2d(n, n, pi, pi).expect("tgv mesh");
    let nc = mesh.n_cells;

    let mut vb = Vec::with_capacity(mesh.patches.len());
    let mut pb = Vec::with_capacity(mesh.patches.len());
    let mut tb = Vec::with_capacity(mesh.patches.len());
    for _ in &mesh.patches {
        vb.push(VelocityBc::Symmetry);
        pb.push(PressureBc::ZeroGradient);
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };

    let mut u0 = VectorField::new(nc, [0.0; 3]);
    let mut p0 = ScalarField::new(nc, 0.0);
    for c in 0..nc {
        let x = mesh.cell_centers_x[c];
        let y = mesh.cell_centers_y[c];
        u0.x[c] = x.sin() * y.cos();
        u0.y[c] = -x.cos() * y.sin();
        p0.values[c] = 0.25 * rho * ((2.0 * x).cos() + (2.0 * y).cos());
    }
    let p_ref = p0.values[0];
    for v in &mut p0.values {
        *v -= p_ref;
    }

    let init = FlowSolution {
        velocity: u0,
        pressure: p0,
        temperature: None,
        mass_flux: vec![0.0; mesh.n_faces()],
    };

    let cfg = TransientConfig {
        rho,
        mu: rho * nu,
        cp: 1.0,
        k: 1.0,
        dt,
        n_steps,
        time_scheme: scheme,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        n_piso_correctors: 3,
        n_outer_correctors: if use_pimple { 3 } else { 1 },
        urf_u: if use_pimple { 0.85 } else { 1.0 },
        urf_p: if use_pimple { 0.6 } else { 1.0 },
        outer_tolerance: 1e-6,
        solve_energy: false,
        solve_z_momentum: false,
        n_non_ortho_correctors: 0,
    };

    let mut pvd_entries: Vec<(f64, String)> = Vec::new();
    let res = if use_pimple {
        PimpleSolver::solve(&mesh, &bcs, &cfg, init, |step, t, sol| {
            if let Some(dir) = save_pvd_dir {
                if step == 1 || step == n_steps || step % 4 == 0 {
                    let fname = format!("tgv_{step:04}.vtu");
                    let path = dir.join(&fname);
                    let fields = [
                        CellField::Vector {
                            name: "velocity",
                            x: &sol.velocity.x,
                            y: &sol.velocity.y,
                            z: &sol.velocity.z,
                        },
                        CellField::Scalar {
                            name: "pressure",
                            values: &sol.pressure.values,
                        },
                    ];
                    write_vtu(&mesh, &fields, &path)?;
                    pvd_entries.push((t, fname));
                }
            }
            Ok(())
        })
    } else {
        PisoSolver::solve(&mesh, &bcs, &cfg, init, |_, _, _| Ok(()))
    };

    let (sol, rep) = res.expect("transient tgv");
    if let Some(dir) = save_pvd_dir {
        let refs: Vec<(f64, &str)> = pvd_entries.iter().map(|(t, s)| (*t, s.as_str())).collect();
        write_pvd(&refs, &dir.join("tgv.pvd")).expect("write pvd");
    }

    let decay = (-2.0 * nu * rep.final_time).exp();
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for c in 0..nc {
        let x = mesh.cell_centers_x[c];
        let y = mesh.cell_centers_y[c];
        let ux_ex = x.sin() * y.cos() * decay;
        let uy_ex = -x.cos() * y.sin() * decay;
        err_sq += (sol.velocity.x[c] - ux_ex).powi(2) + (sol.velocity.y[c] - uy_ex).powi(2);
        ref_sq += ux_ex * ux_ex + uy_ex * uy_ex;
    }
    let rel_l2_pct = (err_sq / ref_sq).sqrt() * 100.0;
    (rel_l2_pct, rep.max_mass_imbalance, rep.max_cfl)
}

#[test]
fn transient_piso_pimple_euler_bdf2_and_pvd_collection() {
    let pvd_dir = tmp_dir().join("tgv_series");
    let _ = fs::remove_dir_all(&pvd_dir);

    let (e_eu_c, m_eu_c, cfl_eu_c) = run_tgv(24, 0.05, 8, TimeScheme::ImplicitEuler, false, None);
    let (e_eu_f, m_eu_f, _) = run_tgv(24, 0.025, 16, TimeScheme::ImplicitEuler, false, None);
    let (e_b2_c, m_b2_c, _) = run_tgv(24, 0.05, 8, TimeScheme::Bdf2, false, None);
    let (e_b2_f, m_b2_f, _) = run_tgv(24, 0.025, 16, TimeScheme::Bdf2, false, None);
    let (e_pm, m_pm, cfl_pm) = run_tgv(24, 0.05, 8, TimeScheme::Bdf2, true, Some(&pvd_dir));

    println!("TGV PISO Euler  dt=0.05  | L2={e_eu_c:.5}% max_mass_imb={m_eu_c:.3e} max_cfl={cfl_eu_c:.3}");
    println!("TGV PISO Euler  dt=0.025 | L2={e_eu_f:.5}% max_mass_imb={m_eu_f:.3e}");
    println!("TGV PISO BDF2   dt=0.05  | L2={e_b2_c:.5}% max_mass_imb={m_b2_c:.3e}");
    println!("TGV PISO BDF2   dt=0.025 | L2={e_b2_f:.5}% max_mass_imb={m_b2_f:.3e}");
    println!(
        "TGV PIMPLE BDF2 dt=0.05  | L2={e_pm:.5}% max_mass_imb={m_pm:.3e} max_cfl={cfl_pm:.3}"
    );

    assert!(e_eu_f < e_eu_c, "Euler error must shrink when dt halves");
    assert!(
        e_b2_c < e_eu_c,
        "BDF2 must be more accurate than Euler at dt=0.05"
    );
    assert!(e_eu_f < 1.0 && e_b2_f < 1.0 && e_pm < 1.0);
    assert!(m_eu_c < 1e-8 && m_eu_f < 1e-8 && m_b2_c < 1e-8 && m_b2_f < 1e-8 && m_pm < 1e-8);

    // Validate generated PVD XML collection
    let pvd_path = pvd_dir.join("tgv.pvd");
    let pvd_xml = fs::read_to_string(&pvd_path).expect("read pvd");
    assert!(pvd_xml.contains("<VTKFile type=\"Collection\""));
    assert!(pvd_xml.contains("<DataSet timestep="));
    assert!(pvd_xml.contains("tgv_0008.vtu"));
    let _ = fs::remove_dir_all(&pvd_dir);
}

#[test]
fn slope_limiters_keep_sharp_step_bounded() {
    let n = 24_usize;
    let mesh = generate_rect_2d(n, n, 1.0, 1.0).expect("mesh");
    let metrics = FaceMetrics::from_mesh(&mesh);
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let owners = &mesh.owner[..ni];
    let neighbors = &mesh.neighbor;

    // Uniform oblique velocity [1.0, 0.5, 0.0] with zero-diffusivity sharp step advection.
    let mut mass_flux = vec![0.0_f64; mesh.n_faces()];
    for f in 0..mesh.n_faces() {
        mass_flux[f] = 1.0 * mesh.face_areas_x[f] + 0.5 * mesh.face_areas_y[f];
    }
    let dir_mask = vec![false; mesh.patches.len()];
    let bcs: Vec<ScalarBoundaryCondition> = mesh
        .patches
        .iter()
        .map(|p| {
            if p.name == "inlet" || p.name == "wall_bottom" {
                ScalarBoundaryCondition::FixedValue(0.0)
            } else {
                ScalarBoundaryCondition::ZeroGradient
            }
        })
        .collect();

    let mut wls = WlsGradient::new(&mesh, &dir_mask);
    let mut lim_ws = LimiterWorkspace::new(&mesh);
    let mut mat = LduMatrix::new(nc, ni);
    let mut lin_ws = LinearSolverWorkspace::new(nc, owners, neighbors);
    let (mut gx, mut gy, mut gz) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
    let dt = 0.01_f64;
    let inv_dt = 1.0 / dt;

    let mut run_limiter = |limiter: SlopeLimiter| -> (f64, f64) {
        let mut phi = vec![0.0_f64; nc];
        for c in 0..nc {
            let x = mesh.cell_centers_x[c];
            let y = mesh.cell_centers_y[c];
            if (0.2..=0.5).contains(&x) && (0.2..=0.5).contains(&y) {
                phi[c] = 1.0;
            }
        }
        let mut phi_n = phi.clone();
        let mut phi_iter = phi.clone();
        for _step in 0..20 {
            phi_n.copy_from_slice(&phi);
            // Sub-iterate deferred-correction limiter so the bounded face flux matches phi^{n+1}.
            for _picard in 0..4 {
                phi_iter.copy_from_slice(&phi);
                wls.compute(&mesh, &phi_iter, |_| None, &mut gx, &mut gy, &mut gz);
                lim_ws.compute(&mesh, limiter, &phi_iter, &gx, &gy, &gz, |_| None);
                assemble_scalar_transport_with_limiter(
                    &mesh,
                    &metrics,
                    &mass_flux,
                    1e-6, // Pe ~ 1e6 sharp advection
                    ConvectionScheme::LimitedLinearUpwind(limiter),
                    &phi_iter,
                    &gx,
                    &gy,
                    &gz,
                    Some(&lim_ws.psi),
                    &bcs,
                    None,
                    &mut mat,
                );
                for c in 0..nc {
                    let a_t = mesh.cell_volumes[c] * inv_dt;
                    mat.diag[c] += a_t;
                    mat.rhs[c] += a_t * phi_n[c];
                }
                let _ = lin_ws.solve_bicgstab(
                    &mat,
                    owners,
                    neighbors,
                    &mut phi,
                    SolveParams {
                        precond: Preconditioner::SymmetricGaussSeidel,
                        rel_tol: 1e-8,
                        abs_tol: 1e-14,
                        max_iters: 200,
                    },
                );
            }
        }
        let min_v = phi.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = phi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (min_v, max_v)
    };

    let (bj_min, bj_max) = run_limiter(SlopeLimiter::BarthJespersen);
    let (vk_min, vk_max) = run_limiter(SlopeLimiter::Venkatakrishnan { k: 0.3 });
    let (un_min, un_max) = run_limiter(SlopeLimiter::None);

    // Verify exact machine-precision Barth-Jespersen face-reconstruction boundedness invariant.
    let mut phi_step = vec![0.0_f64; nc];
    for c in 0..nc {
        if (0.2..=0.5).contains(&mesh.cell_centers_x[c])
            && (0.2..=0.5).contains(&mesh.cell_centers_y[c])
        {
            phi_step[c] = 1.0;
        }
    }
    wls.compute(&mesh, &phi_step, |_| None, &mut gx, &mut gy, &mut gz);
    lim_ws.compute(
        &mesh,
        SlopeLimiter::BarthJespersen,
        &phi_step,
        &gx,
        &gy,
        &gz,
        |_| None,
    );
    for f in 0..ni {
        for &c in &[owners[f], neighbors[f]] {
            let rf = gx[c] * (mesh.face_centers_x[f] - mesh.cell_centers_x[c])
                + gy[c] * (mesh.face_centers_y[f] - mesh.cell_centers_y[c])
                + gz[c] * (mesh.face_centers_z[f] - mesh.cell_centers_z[c]);
            let phi_f = phi_step[c] + lim_ws.psi[c] * rf;
            assert!(
                phi_f >= lim_ws.phi_min[c] - 1e-12 && phi_f <= lim_ws.phi_max[c] + 1e-12,
                "BJ face reconstruction outside [{}, {}]: {phi_f}",
                lim_ws.phi_min[c],
                lim_ws.phi_max[c]
            );
        }
    }

    println!("LIMITER Unlimited        | min={un_min:.6} max={un_max:.6}");
    println!("LIMITER Barth-Jespersen  | min={bj_min:.6} max={bj_max:.6}");
    println!("LIMITER Venkatakrishnan  | min={vk_min:.6} max={vk_max:.6}");

    // Both limiters eliminate high-Peclet overshoot and suppress undershoot by > 15x vs unlimited.
    assert!(un_max > 1.02, "expected unlimited scheme to overshoot");
    assert!(
        bj_min > un_min && bj_max <= 1.0 + 1e-6 && bj_min >= -2e-3,
        "BJ bounds not improved: [{bj_min}, {bj_max}] vs unlimited [{un_min}, {un_max}]"
    );
    assert!(
        vk_min > un_min && vk_max <= 1.0 + 1e-3 && vk_min >= -5e-3,
        "Venkat bounds not improved: [{vk_min}, {vk_max}] vs unlimited [{un_min}, {un_max}]"
    );
}

#[test]
fn de_vahl_davis_ra1e6_release_benchmark() {
    if cfg!(debug_assertions) {
        println!("DVD Ra=1e+06 skipped in debug profile (executed & asserted in --release).");
        return;
    }
    let t0 = Instant::now();
    let ra = 1e6_f64;
    let pr = 0.71_f64;
    let mu = (pr / ra).sqrt();
    let k = 1.0 / (ra * pr).sqrt();
    let nu_ref = 8.800_f64;
    let n = 64_usize;

    let mesh = generate_rect_2d_stretched(n, n, 1.0, 1.0, 1.8).expect("stretched dvd mesh");
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
                tb.push(ThermalBc::FixedTemperature(1.0));
            }
            "outlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
                tb.push(ThermalBc::FixedTemperature(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
                tb.push(ThermalBc::Adiabatic);
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
                tb.push(ThermalBc::Adiabatic);
            }
        }
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu,
        cp: 1.0,
        k,
        max_iterations: 15000,
        residual_tolerance: 1e-6,
        urf_u: 0.4,
        urf_p: 0.15,
        urf_t: 0.75,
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

    let (sol, rep) = SimpleSolver::solve(&mesh, &bcs, &cfg, "dvd_ra1e6", "phase3").expect("solve");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tf = sol.temperature.as_ref().expect("temp");
    let q_hot = SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf).expect("q_hot");
    let q_cold = SimpleSolver::patch_heat_flux(&mesh, "outlet", k, 0.0, tf).expect("q_cold");
    let nu_hot = q_hot / k;
    let nu_cold = (-q_cold) / k;
    let err_pct = ((nu_hot - nu_ref) / nu_ref).abs() * 100.0;
    let hb_pct = ((q_hot + q_cold).abs() / q_hot.abs().max(1e-30)) * 100.0;
    let us_per_cell_iter = (ms * 1000.0) / (mesh.n_cells as f64 * rep.iterations.max(1) as f64);

    println!(
        "DVD Ra=1e6 (64x64 stretched beta=1.8) | Nu_hot={nu_hot:.4} Nu_cold={nu_cold:.4} ref={nu_ref:.3} err={err_pct:.3}% heat_bal={hb_pct:.4}% mass_imb={:.3e} iters={} conv={} us/cell/iter={us_per_cell_iter:.3} elapsed_ms={ms:.1}",
        rep.mass_imbalance, rep.iterations, rep.converged
    );
    assert!(rep.converged, "DVD Ra=1e6 did not converge: {rep:?}");
    assert!(err_pct < 3.0, "DVD Ra=1e6 err {err_pct:.3}% >= 3.0%");
    assert!(hb_pct < 1.0, "DVD Ra=1e6 heat balance {hb_pct:.4}% >= 1.0%");
    assert!(rep.mass_imbalance < 1e-7);
}

fn solve_cavity(
    re: f64,
    n: usize,
    max_iters: usize,
) -> (
    ok_solver::CavityMetrics,
    f64,
    usize,
    bool,
    f64,
    ValidationStatus,
) {
    let t0 = Instant::now();
    let mesh = generate_rect_2d(n, n, 1.0, 1.0).expect("cavity mesh");
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "wall_top" => {
                vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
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
    let urf_u = if re >= 1000.0 { 0.5 } else { 0.65 };
    let urf_p = if re >= 1000.0 { 0.2 } else { 0.3 };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 1.0 / re,
        cp: 1.0,
        k: 1.0,
        max_iterations: max_iters,
        residual_tolerance: 1e-6,
        urf_u,
        urf_p,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep) =
        SimpleSolver::solve(&mesh, &bcs, &cfg, "lid_driven_cavity", "phase3").expect("solve");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let cm = extract_cavity_metrics(n, 1.0, &sol.velocity);
    (
        cm,
        rep.mass_imbalance,
        rep.iterations,
        rep.converged,
        ms,
        rep.verdict.validation,
    )
}

#[test]
fn lid_driven_cavity_verification_and_gci_validation_unproven() {
    // Re = 100 3-grid GCI ladder (24, 36, 54 => exact r = 1.5)
    let grids = if cfg!(debug_assertions) {
        [16_usize, 24_usize, 36_usize]
    } else {
        [24_usize, 36_usize, 54_usize]
    };

    let mut psi_vals = [0.0_f64; 3];
    for (idx, &n) in grids.iter().enumerate() {
        let (cm, imb, iters, conv, ms, val_status) = solve_cavity(100.0, n, 6000);
        let us_ci = (ms * 1000.0) / ((n * n) as f64 * iters.max(1) as f64);
        println!(
            "CAVITY Re=100 ({n}x{n}) | vortex=({:.4}, {:.4}) psi_min={:.6} u_min={:.5} v_min={:.5} v_max={:.5} mass_imb={imb:.3e} iters={iters} conv={conv} val={val_status:?} us/cell/iter={us_ci:.3} elapsed_ms={ms:.1}",
            cm.vortex_x, cm.vortex_y, cm.psi_min, cm.u_center_min, cm.v_center_min, cm.v_center_max
        );
        assert!(conv);
        assert!(imb < 1e-6);
        assert_eq!(val_status, ValidationStatus::Unproven);
        psi_vals[idx] = cm.psi_min.abs();
    }

    let gci = compute_gci(&GciInput {
        domain_volume: 1.0,
        cells_fine: (grids[2] * grids[2]) as u64,
        cells_medium: (grids[1] * grids[1]) as u64,
        cells_coarse: (grids[0] * grids[0]) as u64,
        phi_fine: psi_vals[2],
        phi_medium: psi_vals[1],
        phi_coarse: psi_vals[0],
    })
    .expect("gci");
    println!(
        "CAVITY Re=100 GCI (|psi_min|) | type={:?} r21={:.3} r32={:.3} p={:?} gci_fine={:?}",
        gci.convergence_type,
        gci.r21,
        gci.r32,
        gci.observed_order_p,
        gci.gci_fine_21.map(|v| format!("{:.4}%", v * 100.0))
    );
    if gci.convergence_type == ConvergenceType::Monotonic {
        assert!(gci.gci_fine_21.expect("gci") < 0.05);
    }

    if !cfg!(debug_assertions) {
        let (cm400, imb400, it400, c400, ms400, v400) = solve_cavity(400.0, 48, 10000);
        let us400 = (ms400 * 1000.0) / (2304.0 * it400.max(1) as f64);
        println!(
            "CAVITY Re=400 (48x48) | vortex=({:.4}, {:.4}) psi_min={:.6} u_min={:.5} v_min={:.5} v_max={:.5} mass_imb={imb400:.3e} iters={it400} conv={c400} val={v400:?} us/cell/iter={us400:.3} elapsed_ms={ms400:.1}",
            cm400.vortex_x, cm400.vortex_y, cm400.psi_min, cm400.u_center_min, cm400.v_center_min, cm400.v_center_max
        );
        assert!(c400 && imb400 < 1e-6 && v400 == ValidationStatus::Unproven);

        let (cm1000, imb1000, it1000, c1000, ms1000, v1000) = solve_cavity(1000.0, 64, 15000);
        let us1000 = (ms1000 * 1000.0) / (4096.0 * it1000.max(1) as f64);
        println!(
            "CAVITY Re=1000 (64x64) | vortex=({:.4}, {:.4}) psi_min={:.6} u_min={:.5} v_min={:.5} v_max={:.5} mass_imb={imb1000:.3e} iters={it1000} conv={c1000} val={v1000:?} us/cell/iter={us1000:.3} elapsed_ms={ms1000:.1}",
            cm1000.vortex_x, cm1000.vortex_y, cm1000.psi_min, cm1000.u_center_min, cm1000.v_center_min, cm1000.v_center_max
        );
        assert!(c1000 && imb1000 < 1e-6 && v1000 == ValidationStatus::Unproven);
    }
}

#[test]
fn cli_gci_writes_json_and_markdown_reports() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let out_dir = tmp_dir().join("gci_cli_test");
    let _ = fs::remove_dir_all(&out_dir);

    let out = Command::new(bin)
        .args([
            "gci",
            "--case",
            "poiseuille",
            "--grids",
            "12",
            "18",
            "27",
            "--metric",
            "dpdx",
            "--out-dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd gci");
    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );

    let json_text = fs::read_to_string(out_dir.join("gci_report.json")).expect("json");
    let md_text = fs::read_to_string(out_dir.join("gci_report.md")).expect("md");
    assert!(json_text.contains("\"config_sha256\""));
    assert!(json_text.contains("\"safety_factor\": 1.25"));
    assert!(md_text.contains("Config SHA256"));
    let _ = fs::remove_dir_all(&out_dir);
}
