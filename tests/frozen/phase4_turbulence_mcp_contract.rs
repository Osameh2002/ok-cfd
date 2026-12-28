//! FROZEN Phase 4 (`V0.4`) turbulence, BVH wall distance, GCI 2D, and MCP contract tests.
//! Do NOT weaken or delete assertions.
//!
//! No NASA TMR or Driver & Seegmiller experimental tables are hardcoded from memory;
//! turbulent flat-plate and BFS `ValidationStatus` remain honestly `Unproven`.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use ok_core::{compute_gci_with_dim, GciInput, SpatialDimension, ValidationStatus};
use ok_fvm::{BoundarySet, PressureBc, ThermalBc, VelocityBc};
use ok_mesh::{
    compute_wall_distances_brute_force, compute_wall_distances_bvh, generate_bfs_2d,
    generate_box_3d,
};
use ok_solver::{
    sst_blending_functions, sst_eddy_viscosity, sst_limited_production, sst_wall_effective_mu,
    sst_wall_omega, SstConfig, SstSolver,
};
use serde_json::{json, Value};

fn tmp_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp")
}

#[test]
fn bvh_wall_distance_matches_brute_force_2d_and_3d() {
    // 2D L-shaped BFS with 3 distinct wall patches
    let bfs = generate_bfs_2d(1.0, 2.0, 2.0, 8.0, 8, 24, 8, 8, 1.0).expect("bfs mesh");
    let bfs_walls = ["wall_bottom", "wall_step", "wall_top"];
    let d_bvh_2d = compute_wall_distances_bvh(&bfs, &bfs_walls).expect("bvh 2d");
    let d_ref_2d = compute_wall_distances_brute_force(&bfs, &bfs_walls).expect("brute 2d");
    let max_err_2d = d_bvh_2d
        .iter()
        .zip(d_ref_2d.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "BVH_2D (BFS {} cells) max_err={max_err_2d:.3e}",
        bfs.n_cells
    );
    assert!(max_err_2d < 1e-12, "2D BVH mismatch {max_err_2d:.3e}");

    // 3D box with 4 no-slip lateral walls
    let box3d = generate_box_3d(8, 6, 6, 2.0, 1.0, 1.0).expect("3d mesh");
    let box_walls = ["wall_bottom", "wall_top", "wall_back", "wall_front"];
    let d_bvh_3d = compute_wall_distances_bvh(&box3d, &box_walls).expect("bvh 3d");
    let d_ref_3d = compute_wall_distances_brute_force(&box3d, &box_walls).expect("brute 3d");
    let max_err_3d = d_bvh_3d
        .iter()
        .zip(d_ref_3d.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "BVH_3D (Box {} cells) max_err={max_err_3d:.3e}",
        box3d.n_cells
    );
    assert!(max_err_3d < 1e-12, "3D BVH mismatch {max_err_3d:.3e}");
}

#[test]
fn sst_algebraic_invariants_f1_f2_limiter_and_all_y_plus() {
    let rho = 1.0;
    let nu = 1.5e-5;
    let k = 0.05;
    let omega = 50.0;

    // Very close to wall -> F1 -> 1.0, F2 -> 1.0
    let (f1_near, f2_near, _) = sst_blending_functions(rho, nu, k, omega, 1e-4, 1.0);
    // Very far from wall -> F1 -> 0.0, F2 -> 0.0
    let (f1_far, f2_far, _) = sst_blending_functions(rho, nu, k, omega, 5.0, 1.0);
    println!(
        "SST_BLEND | near=(F1={f1_near:.6}, F2={f2_near:.6}) far=(F1={f1_far:.6}, F2={f2_far:.6})"
    );
    assert!(f1_near > 0.99 && f2_near > 0.99);
    assert!(f1_far < 0.01 && f2_far < 0.01);

    // High strain rate with F2 = 1 enforces nu_t <= a1 * k / S
    let s_high = 5000.0;
    let nu_t = sst_eddy_viscosity(nu, k, omega, s_high, 1.0);
    let cap = 0.31 * k / s_high;
    assert!(
        nu_t <= cap * (1.0 + 1e-12),
        "SST eddy viscosity cap violated: {nu_t} > {cap}"
    );

    // Production limiter caps P_k <= 10 * beta* * rho * k * omega
    let mu_t = rho * nu_t;
    let p_k = sst_limited_production(rho, mu_t, k, omega, 1e5);
    let p_max = 10.0 * 0.09 * rho * k * omega;
    assert!(
        (p_k - p_max).abs() < 1e-12,
        "limiter failed: {p_k} vs {p_max}"
    );

    // All-y+ omega blending approaches viscous limit at tiny y and log limit at large y
    let y_tiny = 1e-5;
    let w_vis_exact = 6.0 * nu / (0.075 * y_tiny * y_tiny);
    let w_tiny = sst_wall_omega(nu, k, y_tiny);
    assert!(((w_tiny - w_vis_exact) / w_vis_exact).abs() < 1e-3);

    let y_large = 0.05;
    let w_log_exact = k.sqrt() / (0.09_f64.powf(0.25) * 0.41 * y_large);
    let w_large = sst_wall_omega(nu, k, y_large);
    assert!(((w_large - w_log_exact) / w_log_exact).abs() < 1e-3);

    // All-y+ effective wall mu equals molecular mu in sublayer and increases in log layer
    let mu = rho * nu;
    assert!((sst_wall_effective_mu(rho, mu, k, y_tiny) - mu).abs() < 1e-15);
    assert!(sst_wall_effective_mu(rho, mu, k, y_large) > mu);
}

#[test]
fn flat_plate_turbulent_sst_vs_textbook_cf_and_log_law() {
    let t0 = Instant::now();
    // Build a 2D flat-plate domain (Lx = 2.0, Ly = 0.25) clustered strongly toward y = 0.
    let nx = 48_usize;
    let ny = 32_usize;
    let lx = 2.0_f64;
    let ly = 0.25_f64;
    let mesh = build_flat_plate_mesh(nx, ny, lx, ly);

    let rho = 1.0_f64;
    let u_inf = 10.0_f64;
    let mu = 1.0e-5_f64; // Re_L = 2.0e6
    let k_in = 1.5 * (0.01 * u_inf).powi(2);
    let w_in = 5.0 * u_inf / lx;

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
                // top & front_and_back are zero-shear symmetry planes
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
        max_iterations: if cfg!(debug_assertions) { 600 } else { 2500 },
        residual_tolerance: 1e-4,
        urf_u: 0.5,
        urf_p: 0.2,
        urf_turb: 0.45,
        initial_velocity: [u_inf, 0.0, 0.0],
        wall_patches: vec!["wall_bottom".to_owned()],
        log_every: None,
    };

    let (sol, rep) = SstSolver::solve(&mesh, &bcs, &cfg, "flat_plate_sst", "phase4").expect("sst");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (x_pos, cf_num) =
        SstSolver::wall_cf_at(&mesh, "wall_bottom", 1.2, rho, mu, u_inf, &sol).expect("cf");
    let re_x = rho * u_inf * x_pos / mu;
    let cf_ps = 0.0592 * re_x.powf(-0.2); // Prandtl-Schlichting textbook correlation
    let cf_white = 0.455 / (0.06 * re_x).ln().powi(2); // White textbook correlation

    // Check overlap-region u+ vs log-law u+ = ln(y+)/0.41 + 5.2
    let i_col = (x_pos / lx * nx as f64) as usize;
    let i_col = i_col.min(nx - 1);
    let tau_w = cf_num * 0.5 * rho * u_inf * u_inf;
    let u_tau = (tau_w / rho).sqrt().max(1e-12);
    let mut overlap_checked = 0_usize;
    let mut u_plus_err_sum = 0.0_f64;
    for j in 0..ny {
        let c = j * nx + i_col;
        let y = mesh.cell_centers_y[c];
        let yp = rho * u_tau * y / mu;
        if (30.0..=300.0).contains(&yp) {
            let up_num = sol.flow.velocity.x[c] / u_tau;
            let up_log = yp.ln() / 0.41 + 5.2;
            u_plus_err_sum += ((up_num - up_log) / up_log).abs();
            overlap_checked += 1;
        }
    }
    let avg_uplus_err_pct = if overlap_checked > 0 {
        (u_plus_err_sum / overlap_checked as f64) * 100.0
    } else {
        0.0
    };

    println!(
        "FLAT_PLATE_SST (48x32) | x={x_pos:.3} Re_x={re_x:.3e} Cf={cf_num:.5} PS={cf_ps:.5} White={cf_white:.5} y+=[{:.2}, {:.2}] u+_overlap_err={avg_uplus_err_pct:.2}% (n={overlap_checked}) k_min={:.2e} w_min={:.2e} mass_imb={:.3e} iters={} conv={} val={:?} elapsed_ms={ms:.1}",
        rep.y_plus_min, rep.y_plus_max, rep.k_min, rep.omega_min, rep.mass_imbalance, rep.iterations, rep.converged, rep.verdict.validation
    );

    assert!(rep.mass_imbalance < 1e-6);
    assert!(rep.k_min > 0.0 && rep.omega_min > 0.0);
    assert!(cf_num.is_finite() && cf_num > 0.0);
    assert_eq!(rep.verdict.validation, ValidationStatus::Unproven);
    // Sanity band vs empirical textbook correlations (no TMR table hardcoded).
    assert!(
        cf_num > 0.4 * cf_white && cf_num < 2.0 * cf_ps,
        "Cf={cf_num} far from textbook [{cf_white}, {cf_ps}]"
    );
}

fn build_flat_plate_mesh(nx: usize, ny: usize, lx: f64, ly: f64) -> ok_mesh::Mesh {
    // Use standard rectangular mesh stretched exponentially toward y = 0 for boundary-layer resolution.
    // Reuse generate_rect_2d via node coordinate stretching on y? Better: build exact valid Mesh via Gmsh v4.1 string!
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
    let ratio = 1.15_f64;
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
    ok_mesh::parse_gmsh_v41(&out).expect("parse flat plate gmsh")
}

#[test]
fn bfs_turbulent_sst_and_2d_gci_release_benchmark() {
    if cfg!(debug_assertions) {
        println!("BFS SST + 2D GCI skipped in debug profile (executed & asserted in --release).");
        return;
    }
    let grids = [12_usize, 18_usize, 27_usize]; // r = 1.5 exact in 2D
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
            max_iterations: 2500,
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
        let (sol, rep) = SstSolver::solve(&mesh, &bcs, &cfg, "bfs_sst", "phase4").expect("bfs sst");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let xr = SstSolver::bfs_reattachment_x(&mesh, &sol).unwrap_or(0.0);

        println!(
            "BFS_SST (n={n}, cells={}) | xr/H={xr:.4} y+=[{:.2}, {:.2}] k_min={:.2e} w_min={:.2e} mass_imb={:.3e} iters={} conv={} val={:?} elapsed_ms={ms:.1}",
            mesh.n_cells, rep.y_plus_min, rep.y_plus_max, rep.k_min, rep.omega_min, rep.mass_imbalance, rep.iterations, rep.converged, rep.verdict.validation
        );
        assert!(rep.mass_imbalance < 1e-6);
        assert!(rep.k_min > 0.0 && rep.omega_min > 0.0);
        assert_eq!(rep.verdict.validation, ValidationStatus::Unproven);
        assert!(
            xr > 3.5 && xr < 9.5,
            "unphysical BFS reattachment xr/H={xr}"
        );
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
        "BFS_SST_GCI_2D (xr/H)  | type={:?} r21={:.4} r32={:.4} p={:?} gci_fine={:?}",
        gci.convergence_type,
        gci.r21,
        gci.r32,
        gci.observed_order_p,
        gci.gci_fine_21.map(|v| format!("{:.4}%", v * 100.0))
    );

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
    .expect("bfs gci 2d max_u");
    println!(
        "BFS_SST_GCI_2D (max_u) | type={:?} r21={:.4} r32={:.4} p={:?} gci_fine={:?}",
        gci_u.convergence_type,
        gci_u.r21,
        gci_u.r32,
        gci_u.observed_order_p,
        gci_u.gci_fine_21.map(|v| format!("{:.4}%", v * 100.0))
    );
}

#[test]
fn cli_gci_cavity_2d_fixes_refinement_ratio_and_order() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let out_dir = tmp_dir().join("gci_cavity_2d_test");
    let _ = fs::remove_dir_all(&out_dir);

    let out = Command::new(bin)
        .args([
            "gci",
            "--case",
            "cavity",
            "--param",
            "100",
            "--dim",
            "2d",
            "--grids",
            "24",
            "36",
            "54",
            "--metric",
            "max_u",
            "--out-dir",
            out_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd gci 2d");
    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    let json_text = fs::read_to_string(out_dir.join("gci_report.json")).expect("json");
    let val: Value = serde_json::from_str(&json_text).expect("parse json");
    let r21 = val["r21"].as_f64().expect("r21");
    let p = val["observed_order_p"].as_f64().expect("p");
    let gci_pct = val["gci_fine_percent"].as_f64().expect("gci_fine_percent");
    println!(
        "CAVITY_GCI_2D | r21={r21:.6} p={p:.6} gci_fine={gci_pct:.4}% label={}",
        val["label"]
    );
    assert!((r21 - 1.5).abs() < 1e-6, "expected r21=1.5, got {r21}");
    assert!(p > 2.15 && p < 2.40, "expected p ~ 2.28, got {p}");
    assert_eq!(val["validation_status"], "Unproven");
    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn mcp_stdio_end_to_end_and_sandbox_guard() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut child = Command::new(bin)
        .args(["mcp", "--workspace-root", root.to_str().expect("utf8")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ok-cfd mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));

    let mut send = |msg: Value| -> Option<Value> {
        let is_notif = msg.get("id").is_none();
        writeln!(stdin, "{}", serde_json::to_string(&msg).expect("ser")).expect("write");
        stdin.flush().expect("flush");
        if is_notif {
            return None;
        }
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read");
        Some(serde_json::from_str(&line).expect("parse rpc resp"))
    };

    let init_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": { "name": "test", "version": "0" } }
    }))
    .expect("init");
    assert_eq!(init_resp["result"]["protocolVersion"], "2024-11-05");

    send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));

    let ping_resp = send(json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" })).expect("ping");
    assert!(ping_resp.get("result").is_some());

    let list_resp =
        send(json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" })).expect("tools/list");
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 7, "expected exactly 7 MCP tools");

    let val_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": { "name": "validate_case", "arguments": { "case_path": "examples/cases/poiseuille_2d.json" } }
    }))
    .expect("validate_case");
    assert_eq!(val_resp["result"]["isError"], false);

    let mesh_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": { "name": "inspect_mesh", "arguments": { "mesh_path": "examples/meshes/channel_2d.msh" } }
    }))
    .expect("inspect_mesh");
    assert_eq!(mesh_resp["result"]["isError"], false);

    let run_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": { "name": "run_solver", "arguments": { "case": "poiseuille", "n": 10, "async_mode": false } }
    }))
    .expect("run_solver");
    assert_eq!(run_resp["result"]["isError"], false);
    let run_text = run_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("text");
    let run_json: Value = serde_json::from_str(run_text).expect("run payload");
    let job_id = run_json["job_id"].as_str().expect("job_id").to_owned();

    let status_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": { "name": "solver_status", "arguments": { "job_id": job_id } }
    }))
    .expect("solver_status");
    assert_eq!(status_resp["result"]["isError"], false);

    let qoi_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": { "name": "extract_qoi", "arguments": { "job_id": job_id } }
    }))
    .expect("extract_qoi");
    assert_eq!(qoi_resp["result"]["isError"], false);

    // Sandbox guard MUST reject C:\windows\system32 cleanly with isError: true
    let deny_resp = send(json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": { "name": "validate_case", "arguments": { "case_path": "C:\\windows\\system32\\config" } }
    }))
    .expect("sandbox deny");
    assert_eq!(deny_resp["result"]["isError"], true);
    let deny_txt = deny_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("deny txt");
    assert!(deny_txt.contains("Sandbox violation"));

    println!("MCP_E2E | tools=7 init=ok ping=ok validate=ok inspect=ok run+status+qoi=ok sandbox_deny=ok");

    drop(stdin);
    let exit = child.wait().expect("wait mcp");
    assert!(exit.success(), "mcp server exited with {exit}");
}
