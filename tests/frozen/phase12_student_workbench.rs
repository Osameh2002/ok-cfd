//! Phase 12 (`v0.9.5-beta`) regression & contract tests:
//! 1. Custom BC Editor on external Gmsh v4.1 2D `.msh` (`poiseuille_2d_medium.msh`), real solve,
//!    and safe bilingual rejection of invalid inputs (missing outlet, `mu<=0`, `rho<=0`, 3D mesh).
//! 2. `CSV` (`cell_id,x,y,u,v,u_mag,p[,T]` + `_profile.csv`) and 100% offline printable HTML report
//!    (zero `http://`/`https://`, `SHA256`, `dir="rtl"` in FA, embedded `<svg`, honest V&V labels).
//! 3. Real raw curve parsers (`Backstep_validation__cf.exp.dat`, `cp.expnew.dat`, NASA TMR
//!    flat-plate `Cf(x)` & `U+(log10 y+)`), ensuring coarse `O1` BFS NEVER receives `Validated`.
//! 4. Student templates validation (`examples/student_templates/*`) and `fa_bidi` shaping checks
//!    on all new Phase 12 Persian UI labels.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};

use ok_core::{
    compare_curve_in_overlap, parse_backstep_exp_cf_curve, parse_backstep_exp_cp_bottom_curve,
    parse_tmr_flatplate_cf_zone, parse_tmr_flatplate_uplus_yplus, sha256_file, CaseSpec,
};
use ok_gui::fa_bidi::shape_rtl;
use ok_gui::worker::{
    build_simple_from_custom_msh, default_custom_bcs_for_patches, export_offline_html_report,
    export_snapshot_csv, inspect_gmsh_for_gui, spawn_custom_msh_solver_job, BackendChoice,
    CaseChoice, CustomBcKind, CustomFluidConfig, CustomMshSetup, PrecondChoice, RunParams,
    WorkerMsg,
};
use ok_io::{HtmlReportData, ReportLang, ResidualPoint};
use ok_mesh::gmsh::parse_gmsh_v41_file;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn custom_msh_bc_editor_solves_and_rejects_invalid_inputs() {
    let root = repo_root();
    let msh_path = root.join("examples/cases/meshes/poiseuille_2d_medium.msh");
    let (_snap, info) = inspect_gmsh_for_gui(&msh_path).expect("inspect poiseuille_2d_medium.msh");
    assert!(info.is_2d_compatible);
    assert!(info.patches.len() >= 4);

    // 1. Smart defaults infer Inlet, Outlet, Wall accurately from patch names
    let mut bcs = default_custom_bcs_for_patches(&info.patches);
    assert!(bcs.iter().any(|b| b.kind == CustomBcKind::Inlet));
    assert!(bcs.iter().any(|b| b.kind == CustomBcKind::Outlet));
    assert!(bcs.iter().any(|b| b.kind == CustomBcKind::Wall));

    // 2. Reject missing outlet safely (bilingual error, no panic)
    let mut no_outlet = bcs.clone();
    for b in &mut no_outlet {
        if b.kind == CustomBcKind::Outlet {
            b.kind = CustomBcKind::Wall;
        }
    }
    let mesh = parse_gmsh_v41_file(&msh_path).expect("parse mesh");
    let fluid = CustomFluidConfig::default();
    let err_out =
        build_simple_from_custom_msh(&mesh, &msh_path, &fluid, &no_outlet, 500, 1e-6, "no_outlet")
            .expect_err("missing outlet must fail");
    assert!(err_out.contains("Outlet") && err_out.contains("خروجی"));

    // 3. Reject non-positive rho / mu / cp / k safely
    for bad_fluid in [
        CustomFluidConfig {
            rho: 0.0,
            ..fluid.clone()
        },
        CustomFluidConfig {
            mu: -1e-3,
            ..fluid.clone()
        },
        CustomFluidConfig {
            solve_energy: true,
            cp: 0.0,
            ..fluid.clone()
        },
        CustomFluidConfig {
            solve_energy: true,
            k: -0.5,
            ..fluid.clone()
        },
    ] {
        assert!(
            build_simple_from_custom_msh(
                &mesh,
                &msh_path,
                &bad_fluid,
                &bcs,
                500,
                1e-6,
                "bad_fluid",
            )
            .is_err(),
            "invalid fluid must be rejected: {bad_fluid:?}"
        );
    }

    // 4. Reject 3D volume mesh (>2 Z planes) safely
    let tmp = std::env::temp_dir().join("ok_cfd_phase12_3d_reject");
    let _ = std::fs::create_dir_all(&tmp);
    let msh_3d = tmp.join("two_layer_3d.msh");
    let raw_3d = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 12 1 12
3 1 0 12
1
2
3
4
5
6
7
8
9
10
11
12
0 0 0
1 0 0
1 1 0
0 1 0
0 0 1
1 0 1
1 1 1
0 1 1
0 0 2
1 0 2
1 1 2
0 1 2
$EndNodes
$Elements
1 2 1 2
3 1 5 2
1 1 2 3 4 5 6 7 8
2 5 6 7 8 9 10 11 12
$EndElements
"#;
    std::fs::write(&msh_3d, raw_3d).expect("write 3d msh");
    let err_3d = inspect_gmsh_for_gui(&msh_3d)
        .err()
        .expect("3D mesh must be rejected");
    assert!(err_3d.contains("3D") && err_3d.contains("سه‌بعدی"));

    // 5. Real solver run via Custom BC Editor worker pipeline
    if let Some(inlet) = bcs.iter_mut().find(|b| b.kind == CustomBcKind::Inlet) {
        inlet.u = 0.01;
        inlet.v = 0.0;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    spawn_custom_msh_solver_job(
        RunParams {
            case_choice: CaseChoice::CustomFile,
            custom_path: Some(msh_path.clone()),
            grid_n: 16,
            param: 100.0,
            backend_choice: BackendChoice::Auto,
            max_threads: 2,
            precond_choice: PrecondChoice::Amg,
            max_iterations: 2000,
            residual_tol: 1e-6,
        },
        CustomMshSetup {
            mesh_path: msh_path,
            fluid,
            patch_bcs: bcs,
        },
        cancel,
        tx,
    );
    let mut solved = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            WorkerMsg::Progress(_) => {}
            WorkerMsg::Finished { snapshot, outcome } => {
                solved = Some((snapshot, outcome));
                break;
            }
            WorkerMsg::Error(e) => panic!("custom .msh solve failed: {e}"),
        }
    }
    let (snap, outcome) = solved.expect("expected Finished message");
    assert!(outcome.converged, "expected convergence, got: {outcome:?}");
    assert!(
        outcome.mass_imbalance < 1e-6,
        "mass imbalance too high: {}",
        outcome.mass_imbalance
    );
    let max_u = snap.ux.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_u > 0.012 && max_u < 0.02,
        "unexpected Poiseuille max_u={max_u}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    println!(
        "PHASE12_CUSTOM_BC_MSH=PASS (iters={}, mass={:.2e}, max_u={max_u:.5})",
        outcome.iterations, outcome.mass_imbalance
    );
}

#[test]
fn csv_and_offline_html_report_integrity() {
    let root = repo_root();
    let msh_path = root.join("examples/cases/meshes/poiseuille_2d_medium.msh");
    let (mut snap, _info) = inspect_gmsh_for_gui(&msh_path).expect("load mesh");
    for i in 0..snap.mesh.n_cells {
        snap.ux[i] = 0.01 + 0.001 * (i as f64 / snap.mesh.n_cells as f64);
        snap.uy[i] = 0.0;
        snap.p[i] = 1.0 - (i as f64 / snap.mesh.n_cells as f64);
    }
    snap.t = Some(vec![300.0; snap.mesh.n_cells]);

    let tmp = std::env::temp_dir().join("ok_cfd_phase12_exports");
    let _ = std::fs::create_dir_all(&tmp);
    let csv_path = tmp.join("field.csv");
    let (main_csv, prof_csv) = export_snapshot_csv(&snap, &csv_path).expect("csv export");
    assert!(main_csv.is_file() && prof_csv.is_file());

    let main_txt = std::fs::read_to_string(&main_csv).expect("read main csv");
    let mut main_lines = main_txt.lines();
    assert_eq!(main_lines.next(), Some("cell_id,x,y,u,v,u_mag,p,T"));
    let mut row_count = 0_usize;
    for line in main_lines {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 8, "unexpected CSV column count: {line}");
        for &c in &cols[1..] {
            let v: f64 = c.parse().expect("finite float");
            assert!(v.is_finite());
        }
        row_count += 1;
    }
    assert_eq!(row_count, snap.mesh.n_cells);

    let prof_txt = std::fs::read_to_string(&prof_csv).expect("read profile csv");
    assert!(prof_txt.starts_with("profile_kind,coord,x,y,u,v,u_mag,p,T"));
    assert!(prof_txt.contains("centerline_x,"));
    assert!(prof_txt.contains("centerline_y,"));
    assert!(prof_txt.contains("bottom_wall,"));

    let digest = sha256_file(&msh_path).expect("sha256");
    for (lang, expect_dir) in [
        (ReportLang::Fa, "dir=\"rtl\""),
        (ReportLang::En, "dir=\"ltr\""),
    ] {
        let html_path = tmp.join(format!("report_{lang:?}.html"));
        let data = HtmlReportData {
            lang,
            release_label: "v0.9.5-beta".to_owned(),
            internal_version: "0.1.0".to_owned(),
            title: "Student Report".to_owned(),
            case_name: "poiseuille_custom".to_owned(),
            case_source: msh_path.display().to_string(),
            case_sha256: digest.clone(),
            backend_used: "CPU (f64, Amg)".to_owned(),
            fluid_summary: "rho=1000, mu=0.001".to_owned(),
            bc_lines: vec!["inlet -> Inlet (u=0.01, v=0)".to_owned()],
            mesh_n_cells: snap.mesh.n_cells,
            mesh_n_nodes: snap.mesh.n_nodes(),
            mesh_n_internal_faces: snap.mesh.n_internal_faces,
            mesh_n_boundary_faces: snap.mesh.n_boundary_faces,
            mesh_quality_status: "PASS".to_owned(),
            mesh_max_non_orth_deg: 0.0,
            mesh_max_skewness: 0.0,
            mesh_max_aspect_ratio: 1.0,
            mesh_gauss_closure_err: 1e-15,
            iterations: 42,
            elapsed_ms: 12.3,
            termination: "Converged".to_owned(),
            verification: "Unproven".to_owned(),
            validation: "Unproven".to_owned(),
            res_u: 1e-7,
            res_v: 1e-7,
            res_p: 1e-7,
            res_t: Some(1e-8),
            tol_requested: 1e-6,
            tol_effective: 1e-6,
            mass_imbalance: 1e-9,
            max_u: 0.015,
            qoi_summary: "max_u=0.015".to_owned(),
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
                    res_t: 0.8,
                    mass_imbalance: 0.1,
                },
                ResidualPoint {
                    iter: 42,
                    res_u: 1e-7,
                    res_v: 1e-7,
                    res_p: 1e-7,
                    res_t: 1e-8,
                    mass_imbalance: 1e-9,
                },
            ],
            gci: None,
        };
        export_offline_html_report(&data, &html_path).expect("write html");
        let html = std::fs::read_to_string(&html_path).expect("read html");
        let low = html.to_ascii_lowercase();
        assert!(
            !low.contains("http://"),
            "forbidden http:// found in HTML report"
        );
        assert!(
            !low.contains("https://"),
            "forbidden https:// found in HTML report"
        );
        assert!(html.contains(expect_dir), "missing {expect_dir}");
        assert!(html.contains(&digest), "missing SHA256 digest");
        assert!(html.contains("<svg"), "missing embedded SVG plot");
        assert!(html.contains("Verification") && html.contains("Validation"));
        assert!(html.contains("Unproven"));
    }

    // Verify CLI --csv and --report-html integration end-to-end
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let case_file = root.join("examples/student_templates/01_pipe_channel_laminar.json");
    let cli_vtu = tmp.join("cli.vtu");
    let cli_csv = tmp.join("cli.csv");
    let cli_html = tmp.join("cli_fa.html");
    let out = Command::new(bin)
        .args([
            "run",
            case_file.to_str().expect("utf8"),
            "--out",
            cli_vtu.to_str().expect("utf8"),
            "--csv",
            cli_csv.to_str().expect("utf8"),
            "--report-html",
            cli_html.to_str().expect("utf8"),
            "--lang",
            "fa",
        ])
        .output()
        .expect("run ok-cfd with csv/html");
    assert!(
        out.status.success(),
        "cli run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let cli_html_txt = std::fs::read_to_string(&cli_html).expect("read cli html");
    assert!(!cli_html_txt.to_ascii_lowercase().contains("http://"));
    assert!(!cli_html_txt.to_ascii_lowercase().contains("https://"));
    assert!(cli_html_txt.contains("dir=\"rtl\"") && cli_html_txt.contains("<svg"));

    let _ = std::fs::remove_dir_all(&tmp);
    println!("PHASE12_CSV_HTML_OFFLINE=PASS");
}

#[test]
fn tier2_raw_curves_bfs_cp_cf_flatplate_and_no_false_validated_on_o1() {
    let root = repo_root();
    let raw_dir = root.join("validation/datasets/raw");

    let cf_raw = std::fs::read_to_string(raw_dir.join("Backstep_validation__cf.exp.dat"))
        .expect("read cf.exp.dat");
    let cf_pts = parse_backstep_exp_cf_curve(&cf_raw).expect("parse cf curve");
    assert_eq!(cf_pts.len(), 20);
    let cf_self = compare_curve_in_overlap(&cf_pts, &cf_pts).expect("self overlap cf");
    assert!(cf_self.rmse < 1e-15 && cf_self.l_inf < 1e-15);

    let cp_raw = std::fs::read_to_string(raw_dir.join("Backstep_validation__cp.expnew.dat"))
        .expect("read cp.expnew.dat");
    let cp_pts = parse_backstep_exp_cp_bottom_curve(&cp_raw, true).expect("parse cp bottom wall");
    assert!(cp_pts.len() >= 25);

    let fp_white_raw =
        std::fs::read_to_string(raw_dir.join("FlatPlate_validation__cf_as_function_of_x.dat"))
            .expect("read fp white");
    let white_pts = parse_tmr_flatplate_cf_zone(&fp_white_raw, "theory 1").expect("parse white");
    assert!(white_pts.len() > 100);

    let fp_fun3d_raw = std::fs::read_to_string(raw_dir.join("FlatPlate__SST__cf_plate_sstv.dat"))
        .expect("read fp sst cf");
    let fun3d_pts = parse_tmr_flatplate_cf_zone(&fp_fun3d_raw, "FUN3D").expect("parse fun3d");
    assert!(fun3d_pts.len() > 100);

    let fp_up_raw =
        std::fs::read_to_string(raw_dir.join("FlatPlate__SST__flatplate_u+y+_sstv.dat"))
            .expect("read fp u+y+");
    let up_pts = parse_tmr_flatplate_uplus_yplus(&fp_up_raw).expect("parse u+y+");
    assert!(up_pts.len() > 100);

    // Live release CLI check: coarse O1 BFS must NEVER claim Validated; O2(BJ) runs alongside.
    if !cfg!(debug_assertions) {
        let bin = env!("CARGO_BIN_EXE_ok-cfd");
        let out = Command::new(bin)
            .args([
                "validate-tier2",
                "--validation-dir",
                root.join("validation").to_str().expect("utf8"),
                "--run-flatplate",
                "--run-bfs",
                "--bfs-n",
                "18",
            ])
            .output()
            .expect("validate-tier2 phase12");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        assert!(stdout.contains("scheme=O1"));
        assert!(stdout.contains("scheme=O2(BJ)"));
        assert!(stdout.contains("CURVE Cf(x/H) vs cf.exp.dat:"));
        assert!(stdout.contains("CURVE Cp(x/H) vs cp.expnew.dat"));
        assert!(stdout.contains("CURVE Cf(x) vs TMR White 6-112a [CodeToCodeParity/Theory]:"));
        // Locate O1 verdict line and assert it NEVER says `verdict=Validated`.
        let o1_pos = stdout.find("scheme=O1").expect("O1 block");
        let o2_pos = stdout.find("scheme=O2(BJ)").expect("O2 block");
        let o1_block = &stdout[o1_pos..o2_pos];
        assert!(
            !o1_block.contains("verdict=Validated"),
            "coarse O1 BFS must NEVER claim Validated:\n{o1_block}"
        );
    }

    // Student templates integrity check
    let tpl_dir = root.join("examples/student_templates");
    for name in [
        "01_pipe_channel_laminar.json",
        "02_heated_cavity_natural_convection.json",
        "03_backward_step_turbulent.json",
    ] {
        let (spec, _) = CaseSpec::from_json_file(&tpl_dir.join(name)).expect(name);
        assert_eq!(spec.schema_version, "1.0");
    }
    let geo = std::fs::read_to_string(tpl_dir.join("04_custom_gmsh_starter.geo"))
        .expect("read gmsh starter geo");
    assert!(
        geo.contains("Physical Curve(\"inlet\")")
            && geo.contains("Physical Curve(\"outlet\")")
            && geo.contains("Mesh.MshFileVersion = 4.1")
    );
    assert!(tpl_dir.join("README.md").is_file());
    println!("PHASE12_CURVES_AND_TEMPLATES=PASS");
}

#[test]
fn persian_phase12_labels_bidi_and_no_double_shaping() {
    let cases = [
        ("ویرایشگر شرایط مرزی (.msh)", vec![".msh"]),
        ("خروجی CSV", vec!["CSV"]),
        ("گزارش HTML", vec!["HTML"]),
        ("حل انرژی (T)", vec!["T"]),
        ("صفحات جانبی 2D (خودکار Symmetry)", vec!["2D", "Symmetry"]),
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
    println!("PHASE12_PERSIAN_LABELS=PASS");
}
