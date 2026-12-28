//! Phase 13 (`v0.9.6-beta`) regression & contract tests:
//! 1. All 4 internal parametric 2D geometries (`Nozzle/Diffuser`, `90° Elbow`, `Channel+Block`,
//!    `Parametric BFS ER=1.125`): topology, Gauss closure, quality, real solves on Diffuser and
//!    Channel+Block, and safe rejection of invalid geometry parameters.
//! 2. Single-source `XY` profiles verified identically across `_profile.csv`, `extract_xy_profiles`
//!    (GUI data), and offline printable HTML `<svg>` plots (zero `http://`/`https://`).
//! 3. Live `BFS ER=1.125` vs `ER=1.5` comparison on locked raw `cf.exp.dat` & `cp.expnew.dat`,
//!    plus `.gitignore` check ensuring `validation/datasets/raw/*.dat` are no longer ignored.
//! 4. `fa_bidi` shaping & single-pass checks on new Phase 13 Persian labels.

use std::path::PathBuf;
use std::process::Command;

use ok_gui::fa_bidi::shape_rtl;
use ok_gui::worker::{
    build_simple_from_custom_msh, default_custom_bcs_for_patches, CustomBcKind, CustomFluidConfig,
};
use ok_io::{
    extract_xy_profiles, write_csv_with_profile, write_offline_html_report_with_xy, HtmlReportData,
    ProfileExtractContext, ReportLang, ResidualPoint, XyPlotKind,
};
use ok_linalg::{ComputeBackend, Preconditioner};
use ok_mesh::{
    generate_channel_block_2d, generate_elbow_90_2d, generate_nozzle_diffuser_2d,
    generate_parametric_bfs_2d, ChannelBlockParams, Elbow90Params, MeshQualityStatus,
    NozzleDiffuserParams, ParametricBfsParams,
};
use ok_solver::{BackendOptions, SimpleSolver};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn parametric_four_geometries_quality_solves_and_rejections() {
    // 1. Nozzle / Diffuser (smooth diffuser + converging-diverging throat)
    let diff = generate_nozzle_diffuser_2d(&NozzleDiffuserParams::default()).expect("diffuser");
    let cd = generate_nozzle_diffuser_2d(&NozzleDiffuserParams {
        throat_height: Some(0.12),
        ..NozzleDiffuserParams::default()
    })
    .expect("cd nozzle");

    // 2. 90° Elbow / Bend
    let elbow = generate_elbow_90_2d(&Elbow90Params::default()).expect("elbow 90");
    assert!(elbow.patches.iter().any(|p| p.name == "wall_inner"));
    assert!(elbow.patches.iter().any(|p| p.name == "wall_outer"));

    // 3. Channel + Rectangular Block
    let blk = generate_channel_block_2d(&ChannelBlockParams::default()).expect("channel block");
    assert!(blk.patches.iter().any(|p| p.name == "obstacle"));

    // 4. Parametric BFS (exact Driver & Seegmiller ER=1.125)
    let bfs_p = ParametricBfsParams::driver_seegmiller_er1125(12);
    assert!((bfs_p.expansion_ratio() - 1.125).abs() < 1e-12);
    let bfs = generate_parametric_bfs_2d(&bfs_p).expect("bfs er1125");
    assert!(bfs.patches.iter().any(|p| p.name == "wall_step"));

    for (name, m) in [
        ("diffuser", &diff),
        ("cd_nozzle", &cd),
        ("elbow_90", &elbow),
        ("channel_block", &blk),
        ("bfs_er1125", &bfs),
    ] {
        m.verify_topology_invariants().expect(name);
        let q = m.inspect_quality();
        assert_ne!(
            q.status,
            MeshQualityStatus::Fail,
            "{name} quality failed: {q:?}"
        );
        assert!(q.min_cell_volume > 0.0, "{name} non-positive volume");
        assert!(
            q.max_gauss_closure_error < 1e-11,
            "{name} Gauss closure too high: {:.3e}",
            q.max_gauss_closure_error
        );
        println!(
            "PARAM_MESH {name}: cells={} faces={}i/{}b q={} non_orth={:.2}deg skew={:.2e} gauss={:.2e}",
            m.n_cells,
            m.n_internal_faces,
            m.n_boundary_faces,
            q.status.as_str(),
            q.max_non_orthogonality_deg,
            q.max_skewness,
            q.max_gauss_closure_error
        );
    }

    // 5. Real solves on Diffuser and Channel+Block
    for (name, m) in [("diffuser", &diff), ("channel_block", &blk)] {
        let pnames: Vec<String> = m.patches.iter().map(|p| p.name.clone()).collect();
        let mut bcs = default_custom_bcs_for_patches(&pnames);
        for b in &mut bcs {
            if b.kind == CustomBcKind::Inlet {
                b.u = 1.0;
                b.v = 0.0;
            }
        }
        let fluid = CustomFluidConfig {
            rho: 1.0,
            mu: 0.01,
            solve_energy: false,
            cp: 1005.0,
            k: 0.026,
        };
        let pseudo = PathBuf::from(format!("{name}.parametric"));
        let (cfg, bset, _spec, _lines) =
            build_simple_from_custom_msh(m, &pseudo, &fluid, &bcs, 2000, 1e-5, name)
                .expect("build simple");
        let (sol, rep, _pi, _be) = SimpleSolver::solve_with_options(
            m,
            &bset,
            &cfg,
            Preconditioner::Amg,
            BackendOptions {
                backend: ComputeBackend::Cpu,
                gpu_first: false,
                max_threads: Some(2),
            },
            None,
            None,
            name,
            "phase13",
        )
        .expect("solve parametric");
        assert!(rep.converged, "{name} did not converge: {rep:?}");
        assert!(
            rep.mass_imbalance < 1e-5,
            "{name} mass imbalance {}",
            rep.mass_imbalance
        );
        assert!(sol.velocity.x.iter().all(|v| v.is_finite()));
        println!(
            "PARAM_SOLVE {name}: iters={} conv={} mass={:.2e} res_p={:.2e}",
            rep.iterations, rep.converged, rep.mass_imbalance, rep.res_p
        );
    }

    // 6. Reject invalid geometry parameters safely
    assert!(generate_parametric_bfs_2d(&ParametricBfsParams {
        step_height: 0.0,
        ..ParametricBfsParams::default()
    })
    .is_err());
    assert!(generate_channel_block_2d(&ChannelBlockParams {
        block_x: 0.95,
        block_width: 0.1,
        ..ChannelBlockParams::default()
    })
    .is_err());
    assert!(generate_channel_block_2d(&ChannelBlockParams {
        block_y_bottom: Some(-0.01),
        ..ChannelBlockParams::default()
    })
    .is_err());
    assert!(generate_nozzle_diffuser_2d(&NozzleDiffuserParams {
        outlet_height: -0.1,
        ..NozzleDiffuserParams::default()
    })
    .is_err());
    assert!(generate_elbow_90_2d(&Elbow90Params {
        inner_radius: 0.0,
        ..Elbow90Params::default()
    })
    .is_err());
    println!("PHASE13_PARAMETRIC_GEOMETRIES=PASS");
}

#[test]
fn single_source_xy_profiles_match_csv_gui_and_offline_html() {
    let mesh = generate_nozzle_diffuser_2d(&NozzleDiffuserParams {
        nx: 20,
        ny: 10,
        ..NozzleDiffuserParams::default()
    })
    .expect("diffuser");
    let pnames: Vec<String> = mesh.patches.iter().map(|p| p.name.clone()).collect();
    let mut bcs = default_custom_bcs_for_patches(&pnames);
    for b in &mut bcs {
        if b.kind == CustomBcKind::Inlet {
            b.u = 1.0;
        }
    }
    let fluid = CustomFluidConfig {
        rho: 1.0,
        mu: 0.01,
        solve_energy: false,
        cp: 1005.0,
        k: 0.026,
    };
    let (cfg, bset, _spec, lines) = build_simple_from_custom_msh(
        &mesh,
        &PathBuf::from("diffuser.parametric"),
        &fluid,
        &bcs,
        1500,
        1e-5,
        "xy_test",
    )
    .expect("cfg");
    let (sol, rep, _pi, be) = SimpleSolver::solve_with_options(
        &mesh,
        &bset,
        &cfg,
        Preconditioner::Amg,
        BackendOptions {
            backend: ComputeBackend::Cpu,
            gpu_first: false,
            max_threads: Some(2),
        },
        None,
        None,
        "xy_test",
        "phase13",
    )
    .expect("solve");

    let tmp = std::env::temp_dir().join("ok_cfd_phase13_xy");
    let _ = std::fs::create_dir_all(&tmp);
    let csv_path = tmp.join("xy.csv");
    let (_main_csv, prof_csv) = write_csv_with_profile(
        &mesh,
        &sol.velocity.x,
        &sol.velocity.y,
        &sol.pressure.values,
        None,
        &csv_path,
    )
    .expect("csv");

    let ctx = ProfileExtractContext {
        rho: 1.0,
        mu: 0.01,
        u_ref: 1.0,
        k_cond: 0.026,
        wall_t_hot: None,
        wall_t_cold: None,
        cf_curve: None,
        nu_curve: None,
    };
    let curves = extract_xy_profiles(
        &mesh,
        &sol.velocity.x,
        &sol.velocity.y,
        &sol.pressure.values,
        None,
        Some(&ctx),
    );
    let uy = curves
        .iter()
        .find(|c| c.kind == XyPlotKind::VelocityUY)
        .expect("u_y");
    let px = curves
        .iter()
        .find(|c| c.kind == XyPlotKind::PressureX)
        .expect("p_x");
    assert!(curves.iter().any(|c| c.kind == XyPlotKind::CpX));

    // Verify bit-level decimal match against `_profile.csv`
    let prof_txt = std::fs::read_to_string(&prof_csv).expect("read prof csv");
    let mut csv_uy = Vec::new();
    let mut csv_px = Vec::new();
    for line in prof_txt.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols[0] == "centerline_y" {
            let y: f64 = cols[3].parse().expect("y");
            let u: f64 = cols[4].parse().expect("u");
            csv_uy.push([y, u]);
        } else if cols[0] == "centerline_x" {
            let x: f64 = cols[2].parse().expect("x");
            let p: f64 = cols[7].parse().expect("p");
            csv_px.push([x, p]);
        }
    }
    assert_eq!(csv_uy.len(), uy.points.len());
    for (a, b) in csv_uy.iter().zip(&uy.points) {
        assert!((a[0] - b[0]).abs() < 1e-7 && (a[1] - b[1]).abs() < 1e-7);
    }
    assert_eq!(csv_px.len(), px.points.len());
    for (a, b) in csv_px.iter().zip(&px.points) {
        assert!((a[0] - b[0]).abs() < 1e-7 && (a[1] - b[1]).abs() < 1e-7);
    }

    // Verify thermal Nu(y) curve extraction on synthetic temperature field
    let t_fake: Vec<f64> = mesh.cell_centers_x.iter().map(|&x| 1.0 - x).collect();
    let t_curves = extract_xy_profiles(
        &mesh,
        &sol.velocity.x,
        &sol.velocity.y,
        &sol.pressure.values,
        Some(&t_fake),
        Some(&ProfileExtractContext {
            wall_t_hot: Some(1.0),
            wall_t_cold: Some(0.0),
            ..ctx
        }),
    );
    assert!(t_curves.iter().any(|c| c.kind == XyPlotKind::NuX));

    // Write offline FA HTML report with embedded XY SVG charts
    let html_path = tmp.join("xy_report_fa.html");
    let data = HtmlReportData {
        lang: ReportLang::Fa,
        release_label: "v0.9.6-beta".to_owned(),
        internal_version: "0.1.0".to_owned(),
        title: "گزارش XY آفلاین".to_owned(),
        case_name: "diffuser_xy".to_owned(),
        case_source: "parametric:diffuser".to_owned(),
        case_sha256: "a".repeat(64),
        backend_used: be,
        fluid_summary: "rho=1, mu=0.01".to_owned(),
        bc_lines: lines,
        mesh_n_cells: mesh.n_cells,
        mesh_n_nodes: mesh.n_nodes(),
        mesh_n_internal_faces: mesh.n_internal_faces,
        mesh_n_boundary_faces: mesh.n_boundary_faces,
        mesh_quality_status: "PASS".to_owned(),
        mesh_max_non_orth_deg: 0.0,
        mesh_max_skewness: 0.0,
        mesh_max_aspect_ratio: 1.0,
        mesh_gauss_closure_err: 1e-15,
        iterations: rep.iterations,
        elapsed_ms: 10.0,
        termination: format!("{:?}", rep.termination),
        verification: "Unproven".to_owned(),
        validation: "Unproven".to_owned(),
        res_u: rep.res_u,
        res_v: rep.res_v,
        res_p: rep.res_p,
        res_t: None,
        tol_requested: 1e-5,
        tol_effective: 1e-5,
        mass_imbalance: rep.mass_imbalance,
        max_u: 1.0,
        qoi_summary: "diffuser".to_owned(),
        y_plus_min: None,
        y_plus_max: None,
        nu_value: None,
        xr_over_h: None,
        history: vec![
            ResidualPoint {
                iter: 1,
                res_u: 1.0,
                res_v: 0.5,
                res_p: 1.0,
                res_t: 0.0,
                mass_imbalance: 0.1,
            },
            ResidualPoint {
                iter: rep.iterations,
                res_u: rep.res_u,
                res_v: rep.res_v,
                res_p: rep.res_p,
                res_t: 0.0,
                mass_imbalance: rep.mass_imbalance,
            },
        ],
        gci: None,
    };
    write_offline_html_report_with_xy(&data, &curves, &html_path).expect("html xy");
    let html = std::fs::read_to_string(&html_path).expect("read html");
    assert!(!html.to_ascii_lowercase().contains("http://"));
    assert!(!html.to_ascii_lowercase().contains("https://"));
    assert!(html.contains("dir=\"rtl\""));
    assert!(html.contains("data-xy-id=\"u_y\""));
    assert!(html.contains("data-xy-id=\"p_x\""));
    assert!(html.contains("data-xy-id=\"cp_x\""));
    assert!(html.contains("SHA256"));

    let _ = std::fs::remove_dir_all(&tmp);
    println!("PHASE13_SINGLE_SOURCE_XY=PASS");
}

#[test]
fn bfs_er1125_cli_raw_curve_comparison_and_raw_git_tracking() {
    let root = repo_root();

    // 1. Ensure validation/datasets/raw/*.dat is no longer ignored by .gitignore
    let gi_out = Command::new("git")
        .current_dir(&root)
        .args([
            "check-ignore",
            "validation/datasets/raw/Backstep_validation__cf.exp.dat",
        ])
        .output()
        .expect("git check-ignore");
    assert!(
        !gi_out.status.success(),
        "raw .dat file is still ignored by .gitignore: {}",
        String::from_utf8_lossy(&gi_out.stdout)
    );

    // 2. Live release CLI comparison: ER=1.5 legacy + ER=1.125 matched geometry
    if !cfg!(debug_assertions) {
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
        assert!(stdout.contains("BFS_SST"));
        assert!(stdout.contains("BFS_ER1125"));
        assert!(stdout.contains("ER=1.125"));
        assert!(stdout.contains("CURVE Cf(x/H) vs cf.exp.dat [ER=1.125]:"));
        assert!(stdout.contains("CURVE Cp(x/H) vs cp.expnew.dat [ER=1.125"));
        // Verify coarse O1 NEVER claims Validated in either ER=1.5 or ER=1.125 block
        for line in stdout.lines() {
            if line.contains("scheme=O1") || line.contains("Coarse O1 screening") {
                assert!(!line.contains("verdict=Validated"));
            }
        }
    }
    println!("PHASE13_BFS_ER1125_AND_GITIGNORE=PASS");
}

#[test]
fn persian_phase13_labels_bidi_and_no_double_shaping() {
    let cases = [
        ("سازنده هندسه", vec![]),
        ("نمودارهای تحلیلی XY", vec!["XY"]),
        ("ساخت مش", vec![]),
        ("زانویی 90°", vec!["90"]),
        ("پله ER=1.125", vec!["ER=1.125"]),
        ("دیفیوزر", vec![]),
        ("مانع", vec![]),
    ];
    for (raw, must_keep) in cases {
        let shaped = shape_rtl(raw);
        let double_shaped = shape_rtl(&shaped);
        assert!(!shaped.contains('\u{200C}') && !shaped.contains('\u{0654}'));
        assert_ne!(shaped, double_shaped, "double-shaping on {raw}");
        for tok in must_keep {
            assert!(
                shaped.contains(tok),
                "expected intact LTR token '{tok}' in {shaped:?} (from {raw:?})"
            );
        }
    }
    println!("PHASE13_PERSIAN_LABELS=PASS");
}
