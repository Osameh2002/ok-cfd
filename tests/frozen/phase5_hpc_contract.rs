//! FROZEN Phase 5 (`V0.5`) HPC contract tests:
//! - Aggregation AMG vs Jacobi/SGS on 2D/3D Poisson, Cavity `Re=1000`, and De Vahl Davis `Ra=1e6`
//! - `rayon` CPU parallelism parity (`max_abs_diff < 1e-11`) for CSR SpMV, BVH wall distance, and WLS
//! - Three-regime All-`y+` turbulent flat-plate study (`sublayer`, `buffer`, `log-law`)
//! - Second-order limited `k-omega` SST BFS 2D GCI study (`O2` vs Phase 4 `O1` `33.92%`)
//! - `100,000`-cell (`400 x 250`) full `SIMPLE + AMG` release benchmark

use std::time::Instant;

use ok_core::{compute_gci_with_dim, GciInput, SpatialDimension, ValidationStatus};
use ok_fvm::{
    BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc, WlsGradient,
};
use ok_linalg::{CsrMatrix, LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::{
    generate_bfs_2d, generate_box_3d, generate_rect_2d, parse_gmsh_v41, WallDistanceBvh,
};
use ok_solver::{BoussinesqConfig, SimpleConfig, SimpleSolver, SstConfig, SstSolver};

fn build_poisson_ldu(mesh: &ok_mesh::Mesh) -> LduMatrix {
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let mut mat = LduMatrix::new(nc, ni);
    for f in 0..ni {
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let dx = mesh.d_pn_x[f];
        let dy = mesh.d_pn_y[f];
        let dz = mesh.d_pn_z[f];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-30);
        let coeff = mesh.face_area_mag[f] / dist;
        mat.diag[p] += coeff;
        mat.diag[n] += coeff;
        mat.upper[f] -= coeff;
        mat.lower[f] -= coeff;
    }
    for c in 0..nc {
        mat.rhs[c] = mesh.cell_volumes[c]
            * (std::f64::consts::PI * mesh.cell_centers_x[c]).sin()
            * (std::f64::consts::PI * mesh.cell_centers_y[c]).cos();
    }
    mat.pin_cell_symmetric(&mesh.owner[..ni], &mesh.neighbor, 0, 0.0);
    mat
}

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
fn amg_beats_jacobi_and_sgs_on_poisson_and_coupled_flows() {
    let poisson_cases: Vec<(&str, ok_mesh::Mesh)> = if cfg!(debug_assertions) {
        vec![
            (
                "Poisson_2D_32x32",
                generate_rect_2d(32, 32, 1.0, 1.0).expect("2d"),
            ),
            (
                "Poisson_3D_12x12x12",
                generate_box_3d(12, 12, 12, 1.0, 1.0, 1.0).expect("3d"),
            ),
        ]
    } else {
        vec![
            (
                "Poisson_2D_64x64",
                generate_rect_2d(64, 64, 1.0, 1.0).expect("2d"),
            ),
            (
                "Poisson_3D_24x24x24",
                generate_box_3d(24, 24, 24, 1.0, 1.0, 1.0).expect("3d"),
            ),
        ]
    };

    for (label, mesh) in poisson_cases {
        let ni = mesh.n_internal_faces;
        let owners = &mesh.owner[..ni];
        let neighbors = &mesh.neighbor;
        let mat = build_poisson_ldu(&mesh);

        let mut ws = LinearSolverWorkspace::new(mesh.n_cells, owners, neighbors);
        let mut x = vec![0.0_f64; mesh.n_cells];

        let t_j = Instant::now();
        let res_j = ws.solve_pcg(
            &mat,
            owners,
            neighbors,
            &mut x,
            SolveParams {
                precond: Preconditioner::Jacobi,
                rel_tol: 1e-8,
                abs_tol: 1e-14,
                max_iters: 2000,
            },
        );
        let ms_j = t_j.elapsed().as_secs_f64() * 1000.0;

        x.fill(0.0);
        let t_s = Instant::now();
        let res_s = ws.solve_pcg(
            &mat,
            owners,
            neighbors,
            &mut x,
            SolveParams {
                precond: Preconditioner::SymmetricGaussSeidel,
                rel_tol: 1e-8,
                abs_tol: 1e-14,
                max_iters: 2000,
            },
        );
        let ms_s = t_s.elapsed().as_secs_f64() * 1000.0;

        x.fill(0.0);
        let t_setup = Instant::now();
        ws.build_amg(&mat, owners, neighbors);
        let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;
        let t_a = Instant::now();
        let res_a = ws.solve_pcg(
            &mat,
            owners,
            neighbors,
            &mut x,
            SolveParams {
                precond: Preconditioner::Amg,
                rel_tol: 1e-8,
                abs_tol: 1e-14,
                max_iters: 2000,
            },
        );
        let ms_a = t_a.elapsed().as_secs_f64() * 1000.0;
        let lvls = ws.amg().map_or(0, ok_linalg::AmgWorkspace::n_levels);
        let coarse = ws.amg().map_or(0, ok_linalg::AmgWorkspace::coarse_size);

        println!(
            "AMG_AB | {label} (N={}) | Jacobi: it={} ms={ms_j:.2} conv={} res={:.2e} | SGS: it={} ms={ms_s:.2} conv={} res={:.2e} | AMG(L={lvls},c={coarse}): it={} setup={setup_ms:.2}ms solve={ms_a:.2}ms total={:.2}ms conv={} res={:.2e} | iter_speedup_vs_SGS={:.2}x solve_speedup_vs_SGS={:.2}x",
            mesh.n_cells,
            res_j.iterations,
            res_j.converged,
            res_j.final_residual,
            res_s.iterations,
            res_s.converged,
            res_s.final_residual,
            res_a.iterations,
            setup_ms + ms_a,
            res_a.converged,
            res_a.final_residual,
            res_s.iterations as f64 / res_a.iterations.max(1) as f64,
            ms_s / ms_a.max(1e-6),
        );
        assert!(res_a.converged, "{label} AMG failed to converge");
        assert!(
            res_a.iterations < res_s.iterations,
            "{label} AMG iters {} >= SGS {}",
            res_a.iterations,
            res_s.iterations
        );
        assert!(
            res_a.iterations < res_j.iterations,
            "{label} AMG iters {} >= Jacobi {}",
            res_a.iterations,
            res_j.iterations
        );
    }

    if cfg!(debug_assertions) {
        return;
    }

    // Coupled Cavity Re=1000 (64x64) A/B: SGS vs AMG
    {
        let mesh = generate_rect_2d(64, 64, 1.0, 1.0).expect("cavity 64");
        let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
        for patch in &mesh.patches {
            match patch.name.as_str() {
                "wall_top" => vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0])),
                "front_and_back" => vb.push(VelocityBc::Symmetry),
                _ => vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0])),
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
            mu: 1.0 / 1000.0,
            cp: 1.0,
            k: 1.0,
            max_iterations: 4000,
            residual_tolerance: 1e-6,
            urf_u: 0.6,
            urf_p: 0.3,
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

        let t_s = Instant::now();
        let (_, rep_s, pi_s) = SimpleSolver::solve_with_precond(
            &mesh,
            &bcs,
            &cfg,
            Preconditioner::SymmetricGaussSeidel,
            "cav1000_sgs",
            "phase5",
        )
        .expect("cav sgs");
        let ms_s = t_s.elapsed().as_secs_f64() * 1000.0;

        let t_a = Instant::now();
        let (_, rep_a, pi_a) = SimpleSolver::solve_with_precond(
            &mesh,
            &bcs,
            &cfg,
            Preconditioner::Amg,
            "cav1000_amg",
            "phase5",
        )
        .expect("cav amg");
        let ms_a = t_a.elapsed().as_secs_f64() * 1000.0;

        println!(
            "COUPLED_AB | Cavity_Re1000_64x64 | SGS: outer={} pcg_tot={pi_s} ms={ms_s:.1} conv={} res_u={:.2e} mass={:.2e} | AMG: outer={} pcg_tot={pi_a} ms={ms_a:.1} conv={} res_u={:.2e} mass={:.2e} | pcg_iter_ratio={:.2}x time_speedup={:.2}x",
            rep_s.iterations,
            rep_s.converged,
            rep_s.res_u,
            rep_s.mass_imbalance,
            rep_a.iterations,
            rep_a.converged,
            rep_a.res_u,
            rep_a.mass_imbalance,
            pi_s as f64 / pi_a.max(1) as f64,
            ms_s / ms_a.max(1e-6),
        );
        assert!(pi_a < pi_s, "Cavity AMG pcg_tot {pi_a} >= SGS {pi_s}");
        assert!(rep_a.mass_imbalance < 1e-6);
    }

    // Coupled De Vahl Davis Ra=1e6 (64x64) A/B: SGS vs AMG
    {
        let ra = 1e6_f64;
        let pr = 0.71_f64;
        let mu = (pr / ra).sqrt();
        let k = 1.0 / (ra * pr).sqrt();
        let mesh = generate_rect_2d(64, 64, 1.0, 1.0).expect("dvd 64");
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
                "front_and_back" => {
                    vb.push(VelocityBc::Symmetry);
                    tb.push(ThermalBc::Adiabatic);
                }
                _ => {
                    vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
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
            max_iterations: 6000,
            residual_tolerance: 1e-5,
            urf_u: 0.45,
            urf_p: 0.25,
            urf_t: 0.85,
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

        let t_s = Instant::now();
        let (sol_s, rep_s, pi_s) = SimpleSolver::solve_with_precond(
            &mesh,
            &bcs,
            &cfg,
            Preconditioner::SymmetricGaussSeidel,
            "dvd1e6_sgs",
            "phase5",
        )
        .expect("dvd sgs");
        let ms_s = t_s.elapsed().as_secs_f64() * 1000.0;

        let t_a = Instant::now();
        let (sol_a, rep_a, pi_a) = SimpleSolver::solve_with_precond(
            &mesh,
            &bcs,
            &cfg,
            Preconditioner::Amg,
            "dvd1e6_amg",
            "phase5",
        )
        .expect("dvd amg");
        let ms_a = t_a.elapsed().as_secs_f64() * 1000.0;

        let nu_s = SimpleSolver::patch_heat_flux(
            &mesh,
            "inlet",
            k,
            1.0,
            sol_s.temperature.as_ref().expect("t"),
        )
        .expect("q")
            / k;
        let nu_a = SimpleSolver::patch_heat_flux(
            &mesh,
            "inlet",
            k,
            1.0,
            sol_a.temperature.as_ref().expect("t"),
        )
        .expect("q")
            / k;

        println!(
            "COUPLED_AB | DVD_Ra1e6_64x64 | SGS: outer={} pcg_tot={pi_s} ms={ms_s:.1} Nu={nu_s:.4} conv={} mass={:.2e} | AMG: outer={} pcg_tot={pi_a} ms={ms_a:.1} Nu={nu_a:.4} conv={} mass={:.2e} | pcg_iter_ratio={:.2}x time_speedup={:.2}x",
            rep_s.iterations,
            rep_s.converged,
            rep_s.mass_imbalance,
            rep_a.iterations,
            rep_a.converged,
            rep_a.mass_imbalance,
            pi_s as f64 / pi_a.max(1) as f64,
            ms_s / ms_a.max(1e-6),
        );
        assert!(pi_a < pi_s, "DVD AMG pcg_tot {pi_a} >= SGS {pi_s}");
    }
}

#[test]
fn rayon_parallel_parity_spmv_bvh_and_wls() {
    let (nx, ny) = if cfg!(debug_assertions) {
        (80_usize, 60_usize)
    } else {
        (400_usize, 250_usize)
    };
    let mesh = generate_rect_2d(nx, ny, 2.0, 0.2).expect("mesh");
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let owners = &mesh.owner[..ni];
    let neighbors = &mesh.neighbor;

    // 1. CSR SpMV serial vs rayon
    let mat = build_poisson_ldu(&mesh);
    let csr = CsrMatrix::from_ldu(&mat, owners, neighbors);
    let x: Vec<f64> = (0..nc).map(|c| (c as f64 * 0.013).sin()).collect();
    let mut y_ser = vec![0.0_f64; nc];
    let mut y_par = vec![0.0_f64; nc];
    let reps_spmv = if cfg!(debug_assertions) { 5 } else { 50 };
    let t0 = Instant::now();
    for _ in 0..reps_spmv {
        csr.matvec_with_mode(&x, &mut y_ser, false);
    }
    let ms_spmv_ser = t0.elapsed().as_secs_f64() * 1000.0 / reps_spmv as f64;
    // Warm up rayon pool
    csr.matvec_with_mode(&x, &mut y_par, true);
    let t1 = Instant::now();
    for _ in 0..reps_spmv {
        csr.matvec_with_mode(&x, &mut y_par, true);
    }
    let ms_spmv_par = t1.elapsed().as_secs_f64() * 1000.0 / reps_spmv as f64;
    let spmv_diff = y_ser
        .iter()
        .zip(y_par.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // 2. BVH wall distance serial vs rayon
    let bvh = WallDistanceBvh::build(&mesh, &["wall_bottom", "wall_top"]).expect("bvh");
    let t2 = Instant::now();
    let d_ser = bvh.compute_all_cell_distances_with_mode(&mesh, false);
    let ms_bvh_ser = t2.elapsed().as_secs_f64() * 1000.0;
    let t3 = Instant::now();
    let d_par = bvh.compute_all_cell_distances_with_mode(&mesh, true);
    let ms_bvh_par = t3.elapsed().as_secs_f64() * 1000.0;
    let bvh_diff = d_ser
        .iter()
        .zip(d_par.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // 3. WLS gradient gather serial vs rayon
    let dir_mask: Vec<bool> = mesh
        .patches
        .iter()
        .map(|p| p.name == "inlet" || p.name == "wall_bottom")
        .collect();
    let wls = WlsGradient::new(&mesh, &dir_mask);
    let (mut gxs, mut gys, mut gzs) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
    let (mut gxp, mut gyp, mut gzp) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
    let reps_wls = if cfg!(debug_assertions) { 3 } else { 20 };
    let t4 = Instant::now();
    for _ in 0..reps_wls {
        wls.compute_with_mode(
            &mesh,
            &x,
            |pid| (dir_mask[pid]).then_some(0.0),
            &mut gxs,
            &mut gys,
            &mut gzs,
            false,
        );
    }
    let ms_wls_ser = t4.elapsed().as_secs_f64() * 1000.0 / reps_wls as f64;
    let t5 = Instant::now();
    for _ in 0..reps_wls {
        wls.compute_with_mode(
            &mesh,
            &x,
            |pid| (dir_mask[pid]).then_some(0.0),
            &mut gxp,
            &mut gyp,
            &mut gzp,
            true,
        );
    }
    let ms_wls_par = t5.elapsed().as_secs_f64() * 1000.0 / reps_wls as f64;
    let wls_diff = gxs
        .iter()
        .zip(gxp.iter())
        .chain(gys.iter().zip(gyp.iter()))
        .chain(gzs.iter().zip(gzp.iter()))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let threads = rayon::current_num_threads();
    println!(
        "RAYON_PARITY ({nx}x{ny}, N={nc}, threads={threads}) | SpMV: ser={ms_spmv_ser:.3}ms par={ms_spmv_par:.3}ms speedup={:.2}x diff={spmv_diff:.3e} | BVH: ser={ms_bvh_ser:.3}ms par={ms_bvh_par:.3}ms speedup={:.2}x diff={bvh_diff:.3e} | WLS: ser={ms_wls_ser:.3}ms par={ms_wls_par:.3}ms speedup={:.2}x diff={wls_diff:.3e}",
        ms_spmv_ser / ms_spmv_par.max(1e-6),
        ms_bvh_ser / ms_bvh_par.max(1e-6),
        ms_wls_ser / ms_wls_par.max(1e-6),
    );
    assert!(spmv_diff < 1e-11, "SpMV diff {spmv_diff:.3e}");
    assert!(bvh_diff < 1e-11, "BVH diff {bvh_diff:.3e}");
    assert!(wls_diff < 1e-11, "WLS diff {wls_diff:.3e}");
}

#[test]
fn flat_plate_all_y_plus_three_regimes_sst() {
    if cfg!(debug_assertions) {
        println!("All-y+ 3-regime study skipped in debug profile (executed in --release).");
        return;
    }

    let regimes: [(&str, usize, f64); 3] = [
        ("viscous_sublayer", 56, 1.125), // y+ ~ 0.5-2
        ("buffer_layer", 32, 1.15),      // y+ ~ 8-20
        ("log_layer", 24, 1.115),        // y+ ~ 35-90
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
            max_iterations: 2500,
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
            "phase5",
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
            "ALL_YPLUS | {name:16} (48x{ny}, r={ratio}) | y+=[{:.2}, {:.2}] Cf={cf:.5} PS={cf_ps:.5} White={cf_white:.5} err_White={:.2}% k_min={:.2e} w_min={:.2e} mass={:.3e} iters={} conv={} val={:?} ms={ms:.1}",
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
        "ALL_YPLUS_SPREAD | min_Cf={min_cf:.5} max_Cf={max_cf:.5} mean_Cf={mean_cf:.5} spread={spread_pct:.2}%"
    );
}

#[test]
fn bfs_sst_second_order_limited_and_gci_2d_release_benchmark() {
    if cfg!(debug_assertions) {
        println!("BFS SST O2 + 2D GCI skipped in debug profile (executed in --release).");
        return;
    }

    let grids = [12_usize, 18_usize, 27_usize];
    let re = 36_000.0_f64;
    let mut cells = [0_u64; 3];
    let mut xr_vals = [0.0_f64; 3];
    let mut maxu_vals = [0.0_f64; 3];

    for (idx, &n) in grids.iter().enumerate() {
        let t0 = Instant::now();
        let mesh = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, (n / 2).max(6), 3 * n, n, n, 1.2)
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
        let (sol, rep) = SstSolver::solve_with_options(
            &mesh,
            &bcs,
            &cfg,
            ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::BarthJespersen),
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            "bfs_sst_o2",
            "phase5",
        )
        .expect("bfs sst o2");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let xr = SstSolver::bfs_reattachment_x(&mesh, &sol).unwrap_or(0.0);

        println!(
            "BFS_SST_O2_BJ (n={n}, cells={}) | xr/H={xr:.4} y+=[{:.2}, {:.2}] k_min={:.2e} w_min={:.2e} mass={:.3e} iters={} conv={} val={:?} ms={ms:.1}",
            mesh.n_cells, rep.y_plus_min, rep.y_plus_max, rep.k_min, rep.omega_min, rep.mass_imbalance, rep.iterations, rep.converged, rep.verdict.validation
        );
        assert!(rep.mass_imbalance < 1e-6);
        assert!(rep.k_min > 0.0 && rep.omega_min > 0.0);
        assert_eq!(rep.verdict.validation, ValidationStatus::Unproven);
        cells[idx] = mesh.n_cells as u64;
        xr_vals[idx] = xr;
        maxu_vals[idx] = sol
            .flow
            .velocity
            .x
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
    }

    let gci_xr = compute_gci_with_dim(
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
    .expect("bfs o2 gci");
    let gci_u = compute_gci_with_dim(
        &GciInput {
            domain_volume: 58.0,
            cells_fine: cells[2],
            cells_medium: cells[1],
            cells_coarse: cells[0],
            phi_fine: maxu_vals[2],
            phi_medium: maxu_vals[1],
            phi_coarse: maxu_vals[0],
        },
        SpatialDimension::TwoD,
    )
    .expect("bfs o2 gci max_u");
    println!(
        "BFS_SST_O2_GCI_2D (xr/H)  | type={:?} r21={:.4} r32={:.4} p={:?} gci_fine={:?}",
        gci_xr.convergence_type,
        gci_xr.r21,
        gci_xr.r32,
        gci_xr.observed_order_p,
        gci_xr.gci_fine_21.map(|v| format!("{:.4}%", v * 100.0))
    );
    println!(
        "BFS_SST_O2_GCI_2D (max_u) | type={:?} r21={:.4} r32={:.4} p={:?} gci_fine={:?}",
        gci_u.convergence_type,
        gci_u.r21,
        gci_u.r32,
        gci_u.observed_order_p,
        gci_u.gci_fine_21.map(|v| format!("{:.4}%", v * 100.0))
    );
}

#[test]
fn benchmark_100k_cells_simple_amg_release() {
    if cfg!(debug_assertions) {
        println!(
            "100k-cell SIMPLE+AMG benchmark skipped in debug profile (executed in --release)."
        );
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
        max_iterations: 200,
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
        "poiseuille_100k_amg",
        "phase5",
    )
    .expect("100k amg");
    let solve_ms = t_solve.elapsed().as_secs_f64() * 1000.0;
    let us_per_cell_iter =
        (solve_ms * 1000.0) / (mesh.n_cells as f64 * rep.iterations.max(1) as f64);

    // Quick 10-iteration SGS timing sample on the exact same 100k mesh for fair A/B cost comparison.
    let mut cfg_sgs_sample = cfg.clone();
    cfg_sgs_sample.max_iterations = 10;
    let t_sgs = Instant::now();
    let (_, rep_sgs, pcg_sgs) = SimpleSolver::solve_with_precond(
        &mesh,
        &bcs,
        &cfg_sgs_sample,
        Preconditioner::SymmetricGaussSeidel,
        "poiseuille_100k_sgs_sample",
        "phase5",
    )
    .expect("100k sgs sample");
    let sgs_ms = t_sgs.elapsed().as_secs_f64() * 1000.0;
    let sgs_us_per_cell_iter =
        (sgs_ms * 1000.0) / (mesh.n_cells as f64 * rep_sgs.iterations.max(1) as f64);

    println!(
        "BENCH_100K | cells=100000 mesh_ms={mesh_ms:.1} | AMG: iters={} pcg_tot={pcg_iters} solve_ms={solve_ms:.1} us_cell_iter={us_per_cell_iter:.3} res_u={:.2e} res_p={:.2e} mass={:.3e} conv={} | SGS_10it: pcg_tot={pcg_sgs} ms={sgs_ms:.1} us_cell_iter={sgs_us_per_cell_iter:.3} mass={:.3e}",
        rep.iterations,
        rep.res_u,
        rep.res_p,
        rep.mass_imbalance,
        rep.converged,
        rep_sgs.mass_imbalance,
    );
    assert!(rep.mass_imbalance < 1e-6);
}
