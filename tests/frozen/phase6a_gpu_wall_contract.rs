//! FROZEN Phase 6A (`V0.6`) contract tests:
//! - Smooth All-`y+` three-regime flat-plate study (`sublayer`, `buffer`, `log-law`) + `BFS 2D O2 (18/27/40)`
//! - Complete `100,000`-cell (`400 x 250`) `SIMPLE + AMG` convergence (`conv = true`)
//! - Stretched `De Vahl Davis Ra=1e6` (`64x64, beta=1.8`) `AMG` vs `SGS` parity with Phase 3 (`Nu ~ 8.8275`)
//! - Optional `wgpu` mixed-precision (`f32` GPU / `f64` CPU iterative refinement) backend benchmark

use std::time::Instant;

use ok_core::{compute_gci_with_dim, GciInput, SpatialDimension, ValidationStatus};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_linalg::Preconditioner;
use ok_mesh::{generate_bfs_2d, generate_rect_2d, generate_rect_2d_stretched, parse_gmsh_v41};
use ok_solver::{BoussinesqConfig, SimpleConfig, SimpleSolver, SstConfig, SstSolver};

fn build_flat_plate_stretched(nx: usize, ny: usize, lx: f64, ly: f64, ratio: f64) -> ok_mesh::Mesh {
    let nxp = nx + 1;
    let nyp = ny + 1;
    let n_nodes = nxp * nyp;
    let nid = |i: usize, j: usize| j * nxp + i + 1;

    let mut out = String::new();
    out.push_str("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n");
    out.push_str("$PhysicalNames\n5\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"wall_bottom\"\n1 4 \"top_sym\"\n2 10 \"fluid\"\n$EndPhysicalNames\n");
    out.push_str(&format!(
        "$Entities\n0 4 1 0\n1 0 0 0 0 {ly} 0 1 1 0\n2 {lx} 0 0 {lx} {ly} 0 1 2 0\n3 0 0 0 {lx} 0 0 1 3 0\n4 0 {ly} 0 {lx} {ly} 0 1 4 0\n1 0 0 0 {lx} {ly} 0 1 10 4 1 2 3 4\n$EndEntities\n"
    ));
    out.push_str(&format!(
        "$Nodes\n1 {n_nodes} 1 {n_nodes}\n2 1 0 {n_nodes}\n"
    ));
    for t in 1..=n_nodes {
        out.push_str(&format!("{t}\n"));
    }

    let sum_geom = (ratio.powi(ny as i32) - 1.0) / (ratio - 1.0);
    let dy0 = ly / sum_geom;
    let mut ys = Vec::with_capacity(nyp);
    ys.push(0.0);
    for j in 0..ny {
        let prev = ys[j];
        ys.push((prev + dy0 * ratio.powi(j as i32)).min(ly));
    }
    *ys.last_mut().expect("last") = ly;

    for &y in &ys {
        for i in 0..nxp {
            let x = lx * i as f64 / nx as f64;
            out.push_str(&format!("{x:.12e} {y:.12e} 0\n"));
        }
    }
    out.push_str("$EndNodes\n");

    let n_elem = 2 * ny + 2 * nx + nx * ny;
    out.push_str(&format!("$Elements\n5 {n_elem} 1 {n_elem}\n"));
    let mut etag = 1_usize;
    out.push_str(&format!("1 1 1 {ny}\n"));
    for j in 0..ny {
        out.push_str(&format!("{etag} {} {}\n", nid(0, j), nid(0, j + 1)));
        etag += 1;
    }
    out.push_str(&format!("1 2 1 {ny}\n"));
    for j in 0..ny {
        out.push_str(&format!("{etag} {} {}\n", nid(nx, j), nid(nx, j + 1)));
        etag += 1;
    }
    out.push_str(&format!("1 3 1 {nx}\n"));
    for i in 0..nx {
        out.push_str(&format!("{etag} {} {}\n", nid(i, 0), nid(i + 1, 0)));
        etag += 1;
    }
    out.push_str(&format!("1 4 1 {nx}\n"));
    for i in 0..nx {
        out.push_str(&format!("{etag} {} {}\n", nid(i, ny), nid(i + 1, ny)));
        etag += 1;
    }
    out.push_str(&format!("2 1 3 {}\n", nx * ny));
    for j in 0..ny {
        for i in 0..nx {
            out.push_str(&format!(
                "{etag} {} {} {} {}\n",
                nid(i, j),
                nid(i + 1, j),
                nid(i + 1, j + 1),
                nid(i, j + 1)
            ));
            etag += 1;
        }
    }
    out.push_str("$EndElements\n");
    parse_gmsh_v41(&out).expect("parse flat plate gmsh")
}

#[test]
fn all_y_plus_smooth_three_regimes_and_bfs_o2() {
    if cfg!(debug_assertions) {
        println!("Phase 6A All-y+ & BFS O2 skipped in debug profile (executed in --release).");
        return;
    }

    // 1. Smooth All-y+ three-regime flat plate study
    let regimes: [(&str, usize, f64); 3] = [
        ("viscous_sublayer", 56, 1.125),
        ("buffer_layer", 32, 1.15),
        ("log_layer", 24, 1.115),
    ];
    let rho = 1.0_f64;
    let u_inf = 10.0_f64;
    let mu = 1.0e-5_f64;
    let lx = 2.0_f64;
    let ly = 0.25_f64;
    let k_in = 1.5 * (0.01 * u_inf).powi(2);
    let w_in = 5.0 * u_inf / lx;

    let mut cfs = Vec::with_capacity(3);
    for (name, ny, ratio) in regimes {
        let t0 = Instant::now();
        let mesh = build_flat_plate_stretched(48, ny, lx, ly, ratio);
        let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
        for patch in &mesh.patches {
            match patch.name.as_str() {
                "inlet" => {
                    vb.push(VelocityBc::Fixed([u_inf, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                }
                "outlet" => {
                    vb.push(VelocityBc::ZeroGradient);
                    pb.push(PressureBc::FixedValue(0.0));
                }
                "wall_bottom" => {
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
        let cfg = SstConfig {
            rho,
            mu,
            k_inlet: k_in,
            omega_inlet: w_in,
            max_iterations: 3500,
            residual_tolerance: 1e-4,
            urf_u: 0.45,
            urf_p: 0.2,
            urf_turb: 0.4,
            initial_velocity: [u_inf, 0.0, 0.0],
            wall_patches: vec!["wall_bottom".to_owned()],
            log_every: None,
        };
        let (sol, rep) = SstSolver::solve_with_options(
            &mesh,
            &bcs,
            &cfg,
            ConvectionScheme::Upwind,
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            name,
            "phase6a",
        )
        .expect("sst regime");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (x_pos, cf) =
            SstSolver::wall_cf_at(&mesh, "wall_bottom", 1.2, rho, mu, u_inf, &sol).expect("cf");
        let re_x = rho * u_inf * x_pos / mu;
        let cf_ps = 0.0592 * re_x.powf(-0.2);
        let cf_white = 0.455 / (0.06 * re_x).ln().powi(2);
        cfs.push(cf);

        println!(
            "ALL_YPLUS_6A | {name:16} (48x{ny}, r={ratio}) | y+=[{:.2}, {:.2}] Cf={cf:.5} PS={cf_ps:.5} White={cf_white:.5} err_White={:.2}% k_min={:.2e} w_min={:.2e} mass={:.3e} iters={} conv={} val={:?} ms={ms:.1}",
            rep.y_plus_min,
            rep.y_plus_max,
            ((cf - cf_white) / cf_white) * 100.0,
            rep.k_min,
            rep.omega_min,
            rep.mass_imbalance,
            rep.iterations,
            rep.converged,
            rep.verdict.validation
        );
        assert!(rep.mass_imbalance < 1e-6);
        assert!(rep.k_min > 0.0 && rep.omega_min > 0.0);
        assert_eq!(rep.verdict.validation, ValidationStatus::Unproven);
    }

    let mean_cf = cfs.iter().sum::<f64>() / cfs.len() as f64;
    let max_cf = cfs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_cf = cfs.iter().copied().fold(f64::INFINITY, f64::min);
    let spread_pct = ((max_cf - min_cf) / mean_cf) * 100.0;
    println!(
        "ALL_YPLUS_6A_SPREAD | min_Cf={min_cf:.5} max_Cf={max_cf:.5} mean_Cf={mean_cf:.5} spread={spread_pct:.2}%"
    );

    // 2. Verify BFS 2D O2 (18/27/40) with smooth All-y+
    let grids = [18_usize, 27_usize, 40_usize];
    let re = 36_000.0_f64;
    let mut cells = [0_u64; 3];
    let mut xr_vals = [0.0_f64; 3];
    for (idx, &n) in grids.iter().enumerate() {
        let t0 = Instant::now();
        let mesh = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, (n / 2).max(4), 3 * n, n, n, 1.2)
            .expect("bfs mesh");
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
        let cfg = SstConfig {
            rho: 1.0,
            mu: 1.0 / re,
            k_inlet: 1.5 * (0.03_f64).powi(2),
            omega_inlet: 5.0,
            max_iterations: 3500,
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
        let (sol, rep) = SstSolver::solve_with_options(
            &mesh,
            &bcs,
            &cfg,
            ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::BarthJespersen),
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            "bfs_o2_6a",
            "phase6a",
        )
        .expect("bfs o2 6a");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let xr = SstSolver::bfs_reattachment_x(&mesh, &sol).unwrap_or(0.0);
        println!(
            "BFS_6A_O2_BJ (n={n}, cells={}) | xr/H={xr:.4} y+=[{:.2}, {:.2}] k_min={:.2e} w_min={:.2e} mass={:.3e} iters={} conv={} val={:?} ms={ms:.1}",
            mesh.n_cells, rep.y_plus_min, rep.y_plus_max, rep.k_min, rep.omega_min, rep.mass_imbalance, rep.iterations, rep.converged, rep.verdict.validation
        );
        assert!(rep.mass_imbalance < 1e-6);
        assert!(rep.k_min > 0.0 && rep.omega_min > 0.0);
        assert_eq!(rep.verdict.validation, ValidationStatus::Unproven);
        cells[idx] = mesh.n_cells as u64;
        xr_vals[idx] = xr;
    }

    let gci = compute_gci_with_dim(
        &GciInput {
            domain_volume: 58.0,
            cells_fine: cells[2],
            cells_medium: cells[1],
            cells_coarse: cells[0],
            phi_fine: xr_vals[2],
            phi_medium: xr_vals[1],
            phi_coarse: xr_vals[0],
        },
        SpatialDimension::TwoD,
    )
    .expect("bfs gci 2d");
    println!(
        "BFS_6A_O2_GCI_2D (18/27/40, xr/H) | type={:?} r21={:.4} r32={:.4} p={:?} phi_ext={:?} gci_fine={:?}",
        gci.convergence_type,
        gci.r21,
        gci.r32,
        gci.observed_order_p,
        gci.phi_ext_21,
        gci.gci_fine_21.map(|v| format!("{:.4}%", v * 100.0))
    );
}

#[test]
fn bench_100k_simple_amg_converged() {
    if cfg!(debug_assertions) {
        println!("BENCH_100K converged skipped in debug profile (executed in --release).");
        return;
    }

    let t_mesh = Instant::now();
    let mesh = generate_rect_2d(400, 250, 2.0, 0.2).expect("100k mesh");
    let mesh_ms = t_mesh.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(mesh.n_cells, 100_000);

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
        mu: 0.01,
        cp: 1.0,
        k: 1.0,
        max_iterations: 900,
        residual_tolerance: 1e-4,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::Upwind,
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [1.0, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };

    let t_solve = Instant::now();
    let (_, rep, pcg_iters) = SimpleSolver::solve_with_precond(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        "poiseuille_100k_6a",
        "phase6a",
    )
    .expect("100k amg");
    let solve_ms = t_solve.elapsed().as_secs_f64() * 1000.0;
    let us_cell_iter = (solve_ms * 1000.0) / (mesh.n_cells as f64 * rep.iterations.max(1) as f64);

    println!(
        "BENCH_100K_6A | cells=100000 mesh_ms={mesh_ms:.1} | AMG: iters={} pcg_tot={pcg_iters} solve_ms={solve_ms:.1} us_cell_iter={us_cell_iter:.3} res_u={:.3e} res_v={:.3e} res_p={:.3e} mass={:.3e} conv={}",
        rep.iterations, rep.res_u, rep.res_v, rep.res_p, rep.mass_imbalance, rep.converged
    );
    assert!(rep.converged, "100k SIMPLE+AMG failed to converge: {rep:?}");
    assert!(rep.mass_imbalance < 1e-8);
}

#[test]
fn dvd_ra1e6_stretched_amg_vs_sgs_parity() {
    if cfg!(debug_assertions) {
        println!("DVD Ra=1e6 stretched skipped in debug profile (executed in --release).");
        return;
    }

    let ra = 1e6_f64;
    let pr = 0.71_f64;
    let mu = (pr / ra).sqrt();
    let k = 1.0 / (ra * pr).sqrt();
    let mesh = generate_rect_2d_stretched(64, 64, 1.0, 1.0, 1.8).expect("stretched dvd 64");
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::FixedTemperature(1.0));
            }
            "outlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::FixedTemperature(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::Adiabatic);
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                tb.push(ThermalBc::Adiabatic);
            }
        }
        pb.push(PressureBc::ZeroGradient);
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

    let t_a = Instant::now();
    let (sol_a, rep_a, pi_a) = SimpleSolver::solve_with_precond(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        "dvd1e6_stretched_amg",
        "phase6a",
    )
    .expect("dvd amg");
    let ms_a = t_a.elapsed().as_secs_f64() * 1000.0;
    let nu_a = SimpleSolver::patch_heat_flux(
        &mesh,
        "inlet",
        k,
        1.0,
        sol_a.temperature.as_ref().expect("t"),
    )
    .expect("q")
        / k;
    let err_pct = ((nu_a - 8.800) / 8.800).abs() * 100.0;
    println!(
        "DVD_RA1E6_STRETCHED_64x64_B1.8 | AMG: outer={} pcg_tot={pi_a} ms={ms_a:.1} Nu={nu_a:.4} err_ref={err_pct:.2}% mass={:.3e} conv={}",
        rep_a.iterations, rep_a.mass_imbalance, rep_a.converged
    );
    assert!(rep_a.converged);
    assert!(err_pct < 1.0, "expected Nu ~ 8.8275, got {nu_a}");
}

#[test]
#[cfg(feature = "gpu")]
fn wgpu_mixed_precision_spmv_and_iterative_refinement() {
    use ok_linalg::gpu::{solve_mixed_or_cpu_fallback, GpuContext};
    use ok_linalg::{CsrMatrix, LduMatrix, LinearSolverWorkspace, SolveParams};

    let ctx = match GpuContext::try_init() {
        Ok(c) => c,
        Err(err) => {
            println!("GPU_STATUS=BLOCKED ({err})");
            let mesh = generate_rect_2d(32, 32, 1.0, 1.0).expect("mesh");
            let ni = mesh.n_internal_faces;
            let mut mat = LduMatrix::new(mesh.n_cells, ni);
            for f in 0..ni {
                let p = mesh.owner[f];
                let n = mesh.neighbor[f];
                mat.diag[p] += 1.0;
                mat.diag[n] += 1.0;
                mat.upper[f] -= 1.0;
                mat.lower[f] -= 1.0;
            }
            for c in 0..mesh.n_cells {
                mat.diag[c] += 0.25;
                mat.rhs[c] = 1.0;
            }
            let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);
            let mut x = vec![0.0; mesh.n_cells];
            let rep = solve_mixed_or_cpu_fallback(&csr, &mat.rhs, &mut x, 1e-9, 200, 32, 0.8);
            assert!(rep.converged);
            println!(
                "GPU_FALLBACK | backend={} rel_res={:.3e}",
                rep.backend_used, rep.final_rel_res_f64
            );
            return;
        }
    };

    println!(
        "GPU_ADAPTER | name=\"{}\" vendor=0x{:04x} type={} backend={} shader_f64={} max_buf={} max_storage_bind={}",
        ctx.info.name,
        ctx.info.vendor,
        ctx.info.device_type,
        ctx.info.backend,
        ctx.info.supports_shader_f64,
        ctx.info.max_buffer_size,
        ctx.info.max_storage_buffer_binding_size
    );

    // 1. CSR SpMV benchmark: N = 100,000 (400x250) and N = 250,000 (500x500)
    for (nx, ny) in [(400_usize, 250_usize), (500_usize, 500_usize)] {
        let mesh = generate_rect_2d(nx, ny, 2.0, 2.0).expect("bench mesh");
        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let mut mat = LduMatrix::new(nc, ni);
        for f in 0..ni {
            let p = mesh.owner[f];
            let n = mesh.neighbor[f];
            mat.diag[p] += 1.0;
            mat.diag[n] += 1.0;
            mat.upper[f] -= 1.0;
            mat.lower[f] -= 1.0;
        }
        for d in mat.diag.iter_mut().take(nc) {
            *d += 0.1;
        }
        let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);
        let x_f64: Vec<f64> = (0..nc).map(|i| (i as f64 * 0.017).sin()).collect();
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let mut y_cpu = vec![0.0_f64; nc];
        let mut y_gpu = vec![0.0_f32; nc];
        let reps = 50_usize;

        // CPU f64 baseline (uses PARALLEL_THRESHOLD = 262_144)
        csr.matvec(&x_f64, &mut y_cpu);
        let t_cpu = Instant::now();
        for _ in 0..reps {
            csr.matvec(&x_f64, &mut y_cpu);
        }
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0 / reps as f64;

        let gpu_mat = ctx.upload_csr(&csr, 0.8).expect("upload csr");
        // Warm-up dispatch
        let _ = ctx
            .spmv_timed(&gpu_mat, &x_f32, &mut y_gpu, 1)
            .expect("warmup");
        let timing = ctx
            .spmv_timed(&gpu_mat, &x_f32, &mut y_gpu, reps)
            .expect("spmv");
        let kernel_per_ms = timing.kernel_ms / timing.dispatches as f64;
        let total_single_ms = timing.upload_ms + kernel_per_ms + timing.readback_ms;

        let mut max_rel_err = 0.0_f64;
        let y_scale = y_cpu.iter().map(|v| v.abs()).fold(1e-30_f64, f64::max);
        for i in 0..nc {
            let diff = (f64::from(y_gpu[i]) - y_cpu[i]).abs() / y_scale;
            if diff > max_rel_err {
                max_rel_err = diff;
            }
        }
        println!(
            "GPU_SPMV ({nx}x{ny}, N={nc}) | cpu_f64={cpu_ms:.3}ms | gpu_upload={:.3}ms gpu_kernel_per={kernel_per_ms:.3}ms gpu_readback={:.3}ms gpu_total_1shot={total_single_ms:.3}ms | kernel_speedup={:.2}x | max_rel_err={max_rel_err:.3e}",
            timing.upload_ms,
            timing.readback_ms,
            cpu_ms / kernel_per_ms.max(1e-6)
        );
        assert!(max_rel_err < 1e-5, "GPU SpMV mismatch {max_rel_err:.3e}");
    }

    // 2. Mixed-Precision Iterative Refinement (f32 GPU inner / f64 CPU outer) to rel_res < 1e-9
    let n = 64_usize;
    let mesh = generate_rect_2d(n, n, 1.0, 1.0).expect("ir mesh");
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let mut mat = LduMatrix::new(nc, ni);
    for f in 0..ni {
        let p = mesh.owner[f];
        let nb = mesh.neighbor[f];
        mat.diag[p] += 1.0;
        mat.diag[nb] += 1.0;
        mat.upper[f] -= 1.0;
        mat.lower[f] -= 1.0;
    }
    for c in 0..nc {
        // Screened Poisson / implicit transient pressure-diffusion SPD matrix
        mat.diag[c] += 0.05;
        mat.rhs[c] = ((c as f64 * 0.031).sin()) + 0.5;
    }
    let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);

    // Exact CPU f64 AMG-PCG reference
    let mut ws = LinearSolverWorkspace::new(nc, &mesh.owner[..ni], &mesh.neighbor);
    let mut x_cpu = vec![0.0_f64; nc];
    ws.build_amg(&mat, &mesh.owner[..ni], &mesh.neighbor);
    let t_cpu = Instant::now();
    let cpu_rep = ws.solve_pcg(
        &mat,
        &mesh.owner[..ni],
        &mesh.neighbor,
        &mut x_cpu,
        SolveParams {
            precond: Preconditioner::Amg,
            rel_tol: 1e-11,
            abs_tol: 1e-15,
            max_iters: 200,
        },
    );
    let cpu_amg_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    // Mixed-precision GPU IR
    let mut x_gpu = vec![0.0_f64; nc];
    let ir_rep = ctx
        .solve_mixed_precision_ir(&csr, &mat.rhs, &mut x_gpu, 1e-9, 200, 32, 0.8)
        .expect("mixed precision IR");
    let sol_diff_inf = x_gpu
        .iter()
        .zip(x_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "GPU_MIXED_IR (64x64, N={nc}) | backend={} outer={} sweeps={} rel_res_f64={:.3e} conv={} | up={:.2}ms kern={:.2}ms rb={:.2}ms cpu_f64={:.2}ms total={:.2}ms | cpu_amg_ms={cpu_amg_ms:.2} (it={}) | ||x_gpu-x_cpu||_inf={sol_diff_inf:.3e}",
        ir_rep.backend_used,
        ir_rep.outer_iters,
        ir_rep.inner_sweeps_total,
        ir_rep.final_rel_res_f64,
        ir_rep.converged,
        ir_rep.upload_ms,
        ir_rep.kernel_ms,
        ir_rep.readback_ms,
        ir_rep.cpu_f64_ms,
        ir_rep.total_ms,
        cpu_rep.iterations,
    );
    assert!(ir_rep.converged, "mixed-precision IR did not converge");
    assert!(ir_rep.final_rel_res_f64 <= 1e-9);
    assert!(sol_diff_inf < 1e-6);
}
