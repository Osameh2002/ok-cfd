//! Phase 17 (`v0.9.10-beta`) regression contract:
//! 1. Versioned **`.okproj` v1** round-trip (geometry, fluid, `Axisymmetric2D`, `Axis`/`HeatFlux`
//!    BCs, solver settings, residuals, `Cd`/`Cl` force series, `XY` profiles, `GCI`, `SHA256`)
//!    + safe rejection of tampered, corrupt, unknown-version, unknown-key, and invalid files.
//! 2. Validation of all **6 solved offline labs** under `examples/lab_manual/` + printable
//!    `lab_handbook_fa.html` (`dir="rtl"`) and `lab_handbook_en.html` (`dir="ltr"`) with zero
//!    `http://`/`https://` links and authentic numerical agreement.
//! 3. Per-cell **Mesh Quality Map** (`non_orth_deg`, `skewness`, `aspect_ratio`) on structured
//!    (`Poiseuille 2D`) and curved (`elbow_90`) meshes with zero `NaN`/`Inf`, plus `ModelTree`
//!    amber `Warning` reflection at `non_orth > 45°` or `skew > 0.7`.
//! 4. Closure of the 3 UI bugs from `v0.9.8-beta`: real structured preset quality metrics,
//!    clearing Probe + cursor coords on domain exit, Liang–Barsky clipping of velocity arrow tips
//!    inside the domain rect, and clean `Fluid & Physics` `W/(m·K)` line layout.
//! 5. Non-blocking **`check_local_ollama_offline`** against a local mock `TcpListener` (online
//!    `/api/tags` model list, zero `Authorization` header, and offline closed-port fallback).
//! 6. Single-pass `fa_bidi` shaping on all new Persian labels (`ذخیره پروژه`, `آزمایشگاه‌ها`,
//!    `نقشه کیفیت مش`, `بررسی Ollama محلی`).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ok_gui::ai_hub::check_local_ollama_offline;
use ok_gui::egui::{Pos2, Rect, Vec2};
use ok_gui::fa_bidi::shape_rtl;
use ok_gui::project_bridge::BUILTIN_LABS;
use ok_gui::ui::{
    compute_model_tree_nodes_with_skew, ribbon_raw_fa_labels, update_cursor_probe,
    ModelTreeStatusInput, NodeStatus, RibbonTab, ViewportState,
};
use ok_gui::viewport::{clip_segment_to_rect, FieldSnapshot, ViewTransform};
use ok_io::{
    load_okproj, OkProject, ProjectCaseSpec, ProjectFluid, ProjectPatchBc, ProjectResults,
    ProjectSolverSettings, ProjectXyCurve, ReportGciInfo, ResidualPoint, OKPROJ_APP_TARGET,
    OKPROJ_SCHEMA_VERSION,
};
use ok_mesh::{generate_elbow_90_2d, generate_rect_2d, CoordinateSystem, Elbow90Params};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase17_okproj_roundtrip_and_tamper_rejection() {
    let case = ProjectCaseSpec {
        mode: "preset".to_owned(),
        preset_id: Some("pipe_axisym".to_owned()),
        case_name: "Axisym Pipe Test".to_owned(),
        grid_n: 24,
        param: 20.0,
        stretch_beta: 1.5,
        use_wall_stretch: true,
        mesh_path: Some("examples/cases/meshes/poiseuille_2d_medium.msh".to_owned()),
        parametric_shape: None,
        parametric_params_json: None,
        coord_system: CoordinateSystem::Axisymmetric2D,
        fluid: ProjectFluid {
            rho: 1.0,
            mu: 0.005,
            cp: 1000.0,
            k: 1.0,
            solve_energy: true,
        },
        patch_bcs: vec![
            ProjectPatchBc {
                patch_name: "inlet".to_owned(),
                kind: "Inlet".to_owned(),
                u: 1.0,
                v: 0.0,
                gauge_pressure: 0.0,
                wall_u: 0.0,
                wall_thermal_mode: "FixedTemp".to_owned(),
                wall_heat_flux: 0.0,
                temp_k: Some(300.0),
            },
            ProjectPatchBc {
                patch_name: "axis".to_owned(),
                kind: "Axis".to_owned(),
                u: 0.0,
                v: 0.0,
                gauge_pressure: 0.0,
                wall_u: 0.0,
                wall_thermal_mode: "Adiabatic".to_owned(),
                wall_heat_flux: 0.0,
                temp_k: None,
            },
            ProjectPatchBc {
                patch_name: "wall_top".to_owned(),
                kind: "Wall".to_owned(),
                u: 0.0,
                v: 0.0,
                gauge_pressure: 0.0,
                wall_u: 0.0,
                wall_thermal_mode: "HeatFlux".to_owned(),
                wall_heat_flux: 50.0,
                temp_k: None,
            },
        ],
        solver: ProjectSolverSettings {
            backend: "gpu_first".to_owned(),
            preconditioner: "amg".to_owned(),
            max_iters: 1500,
            tol_requested: 1e-7,
            dt: Some(0.08),
            steps: Some(100),
            max_threads: 2,
        },
    };
    let results = ProjectResults {
        case_name: "Axisym Pipe Test".to_owned(),
        iterations: 605,
        converged: true,
        termination: "Converged".to_owned(),
        verification: "Verified".to_owned(),
        validation: "Unproven".to_owned(),
        res_u: 1.2e-8,
        res_v: 2.3e-8,
        res_p: 9.1e-8,
        tol_effective: 1e-7,
        mass_imbalance: 3.19e-14,
        backend_used: "CPU (f64, Amg)".to_owned(),
        elapsed_ms: 420.5,
        qoi_summary: "Nu_dev=4.3697".to_owned(),
        y_plus_min: Some(0.5),
        y_plus_max: Some(12.3),
        residuals: vec![ResidualPoint {
            iter: 1,
            res_u: 0.5,
            res_v: 0.1,
            res_p: 0.9,
            res_t: 0.2,
            mass_imbalance: 1e-2,
        }],
        force_series: vec![[0.08, 1.5, 0.01], [0.16, 1.6, -0.02]],
        xy_profiles: vec![ProjectXyCurve {
            id: "u_y".to_owned(),
            title_en: "Axial velocity".to_owned(),
            title_fa: "سرعت محوری".to_owned(),
            x_label: "r [m]".to_owned(),
            y_label: "u [m/s]".to_owned(),
            points: vec![[0.0, 2.0], [0.05, 0.0]],
        }],
        gci: Some(ReportGciInfo {
            case_name: "pipe".to_owned(),
            param_label: "Re_D=20".to_owned(),
            grids: [60, 40, 26],
            observed_order_p: Some(1.98),
            gci_fine_percent: Some(0.42),
            json_path: "gci.json".to_owned(),
        }),
    };

    let proj = OkProject::new(case.clone(), Some(results.clone()));
    assert_eq!(proj.schema_version, OKPROJ_SCHEMA_VERSION);
    assert_eq!(proj.app_target, OKPROJ_APP_TARGET);
    assert_eq!(proj.checksum_sha256.len(), 64);

    let json = proj.to_json_string().expect("serialize okproj");
    let decoded = OkProject::from_json_str(&json).expect("decode okproj");
    assert_eq!(decoded.case, case);
    assert_eq!(decoded.results, Some(results));
    assert_eq!(decoded.checksum_sha256, proj.checksum_sha256);

    // Tampering with a fluid value MUST fail SHA256 verification.
    let tampered = json.replace("0.005", "0.05");
    let err_tamper = OkProject::from_json_str(&tampered)
        .expect_err("tampered okproj must be rejected")
        .to_string();
    assert!(
        err_tamper.contains("SHA256"),
        "expected bilingual SHA256 error, got: {err_tamper}"
    );

    // Corrupt JSON MUST fail safely without panic.
    assert!(OkProject::from_json_str("{not valid json").is_err());

    // Unsupported schema version MUST fail safely.
    let bad_ver = json.replace("\"schema_version\": \"1.0\"", "\"schema_version\": \"9.9\"");
    let err_ver = OkProject::from_json_str(&bad_ver)
        .expect_err("bad schema version must fail")
        .to_string();
    assert!(err_ver.contains("schema_version"));

    // Unknown top-level key MUST fail safely.
    let unknown_key = json.replacen('{', "{\n  \"unexpected_key\": 123,", 1);
    assert!(OkProject::from_json_str(&unknown_key).is_err());

    // File I/O round-trip inside repo tmp/.
    let tmp_dir = repo_root().join("tmp");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let p_path = tmp_dir.join("phase17_roundtrip_test.okproj");
    proj.save_to_file(&p_path).expect("save file");
    let reloaded = load_okproj(&p_path).expect("load file");
    assert_eq!(reloaded.checksum_sha256, proj.checksum_sha256);
    let _ = std::fs::remove_file(&p_path);
}

#[test]
fn phase17_six_offline_labs_and_html_handbooks() {
    let lab_dir = repo_root().join("examples").join("lab_manual");
    assert_eq!(BUILTIN_LABS.len(), 6);
    for lab in &BUILTIN_LABS {
        let p = lab_dir.join(lab.filename);
        assert!(p.is_file(), "missing lab file: {}", p.display());
        let loaded = load_okproj(&p).unwrap_or_else(|e| panic!("invalid {}: {e}", lab.filename));
        assert!(
            loaded.results.is_some(),
            "lab {} must carry real solved results",
            lab.filename
        );
        let r = loaded.results.as_ref().expect("results");
        assert!(r.iterations > 0 && r.mass_imbalance.is_finite());
        println!(
            "PHASE17_LAB{} OK: {} | iters={} | qoi=\"{}\"",
            lab.num, lab.filename, r.iterations, r.qoi_summary
        );
    }

    // Verify printable offline handbooks (FA RTL + EN LTR, zero external URLs)
    let fa_path = lab_dir.join("lab_handbook_fa.html");
    let en_path = lab_dir.join("lab_handbook_en.html");
    let fa_html = std::fs::read_to_string(&fa_path).expect("read lab_handbook_fa.html");
    let en_html = std::fs::read_to_string(&en_path).expect("read lab_handbook_en.html");
    assert!(fa_html.contains("dir=\"rtl\""), "FA handbook must be RTL");
    assert!(en_html.contains("dir=\"ltr\""), "EN handbook must be LTR");
    assert!(
        fa_html.contains("Vazirmatn") && en_html.contains("Vazirmatn"),
        "handbooks must specify Persian font stack"
    );
    for (name, txt) in [("fa", &fa_html), ("en", &en_html)] {
        assert!(!txt.contains("http://"), "{name} handbook leaked http://");
        assert!(!txt.contains("https://"), "{name} handbook leaked https://");
        for lab_tag in ["01", "02", "03", "04", "05", "06"] {
            assert!(
                txt.contains(lab_tag),
                "{name} handbook missing lab {lab_tag}"
            );
        }
        assert!(txt.contains("OutOfTolerance"));
        assert!(txt.contains("48 / 11") || txt.contains("48/11"));
        assert!(txt.contains("96 / Re_Dh") || txt.contains("96/Re_Dh"));
    }

    // Cross-check real lab numbers inside handbooks against loaded .okproj summaries.
    let lab2 = load_okproj(&lab_dir.join("02_axisym_hagen_poiseuille.okproj")).expect("lab2");
    let lab2_qoi = &lab2.results.expect("lab2 res").qoi_summary;
    assert!(lab2_qoi.contains("Nu_dev="));
    assert!(lab2_qoi.contains("f_dev="));
    let nu_token = lab2_qoi
        .split("Nu_dev=")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .expect("nu token");
    assert!(
        en_html.contains(nu_token) && fa_html.contains(nu_token),
        "handbook must embed exact computed Nu_dev={nu_token}"
    );
}

#[test]
fn phase17_mesh_quality_map_and_model_tree_warning() {
    // 1. Structured preset (Poiseuille 2D): real quality metrics, zero NaN/Inf.
    let rect = generate_rect_2d(20, 10, 1.0, 0.1).expect("poiseuille");
    let rq = rect.cell_quality_map();
    assert_eq!(rq.non_orth_deg.len(), rect.n_cells);
    assert_eq!(rq.skewness.len(), rect.n_cells);
    assert_eq!(rq.aspect_ratio.len(), rect.n_cells);
    assert!(rq.max_non_orth_deg < 1e-6);
    assert!(rq.max_skewness < 1e-6);
    assert!(rq.max_aspect_ratio > 1.0 && rq.max_aspect_ratio.is_finite());
    assert_eq!(rq.poor_non_orth_count, 0);
    assert_eq!(rq.poor_skew_count, 0);
    assert!(rect.inspect_quality().status.as_str() == "PASS");

    // 2. Curved geometry (90° Elbow): finite positive non-orthogonality and skewness.
    let elbow = generate_elbow_90_2d(&Elbow90Params::default()).expect("elbow_90");
    let eq = elbow.cell_quality_map();
    assert_eq!(eq.non_orth_deg.len(), elbow.n_cells);
    assert!(eq.non_orth_deg.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(eq.skewness.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(eq.aspect_ratio.iter().all(|v| v.is_finite() && *v >= 1.0));
    assert!(eq.max_non_orth_deg > 0.0 && eq.max_skewness > 0.0);
    println!(
        "PHASE17_QUALITY_ELBOW cells={} max_no={:.2}° mean_no={:.2}° max_sk={:.4} max_ar={:.2}",
        elbow.n_cells,
        eq.max_non_orth_deg,
        eq.mean_non_orth_deg,
        eq.max_skewness,
        eq.max_aspect_ratio
    );

    // 3. ModelTree warning threshold: non_orth > 45° OR skew > 0.7 -> Warning!
    let base_inp = ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "test",
        mesh_cells: Some(100),
        mesh_max_non_orth_deg: Some(48.0),
        fluid_summary: "rho=1 kg/m^3, mu=0.01 Pa.s, cp=1000 J/(kg.K), k=0.6 W/(m.K)",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: false,
        outcome: None,
        active_tab: RibbonTab::Mesh,
    };
    let nodes_no = compute_model_tree_nodes_with_skew(&base_inp, Some(0.1));
    assert_eq!(nodes_no[1].status, NodeStatus::Warning);
    // Check Fluid & Physics unit line layout (no bare comma-packed W/(m.K)).
    assert!(nodes_no[2].detail.contains('\n'));
    assert!(nodes_no[2].detail.contains("W/(m\u{00B7}K)"));

    let low_no_inp = ModelTreeStatusInput {
        mesh_max_non_orth_deg: Some(5.0),
        ..base_inp
    };
    let nodes_sk = compute_model_tree_nodes_with_skew(&low_no_inp, Some(0.75));
    assert_eq!(nodes_sk[1].status, NodeStatus::Warning);
    let nodes_ok = compute_model_tree_nodes_with_skew(&low_no_inp, Some(0.1));
    assert_eq!(nodes_ok[1].status, NodeStatus::Ready);
}

#[test]
fn phase17_ui_bug_fixes_probe_clear_and_vector_clip() {
    let mesh = generate_rect_2d(10, 5, 1.0, 0.2).expect("mesh");
    let nc = mesh.n_cells;
    let snap = FieldSnapshot::from_solution(
        "Poiseuille".to_owned(),
        mesh,
        vec![1.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        None,
    );
    let canvas = Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 300.0));
    let mut vp = ViewportState {
        transform: ViewTransform::fit_domain(
            canvas, snap.x_min, snap.x_max, snap.y_min, snap.y_max, 0.1,
        ),
        ..ViewportState::default()
    };
    let dom = vp
        .transform
        .domain_screen_rect(canvas, snap.x_min, snap.x_max, snap.y_min, snap.y_max);

    // 1. Inside domain populates BOTH cursor_world and probe.
    update_cursor_probe(&mut vp, &snap, canvas, dom, Some(dom.center()));
    assert!(vp.last_probe.is_some());
    assert!(vp.last_cursor_world.is_some());

    // 2. Exiting domain (still inside canvas margin) MUST clear BOTH fields.
    let outside_dom = Pos2::new(dom.left() - 12.0, dom.center().y);
    update_cursor_probe(&mut vp, &snap, canvas, dom, Some(outside_dom));
    assert!(vp.last_probe.is_none());
    assert!(vp.last_cursor_world.is_none());

    // 3. Leaving canvas completely (`None`) MUST clear BOTH fields.
    update_cursor_probe(&mut vp, &snap, canvas, dom, Some(dom.center()));
    update_cursor_probe(&mut vp, &snap, canvas, dom, None);
    assert!(vp.last_probe.is_none());
    assert!(vp.last_cursor_world.is_none());

    // 4. Velocity arrow tip poking past outlet MUST clip strictly to dom.right().
    let p0 = Pos2::new(dom.right() - 4.0, dom.center().y);
    let p1 = Pos2::new(dom.right() + 28.0, dom.center().y);
    let (c0, c1) = clip_segment_to_rect(p0, p1, dom).expect("clipped segment");
    assert!((c0.x - p0.x).abs() < 1e-4);
    assert!(
        c1.x <= dom.right() + 1e-4,
        "arrow tip escaped outlet: {}",
        c1.x
    );
    assert!((c1.x - dom.right()).abs() < 1e-3);
}

#[test]
fn phase17_check_local_ollama_mock_and_offline() {
    // 1. Online mock server returning /api/tags JSON (asserts NO Authorization header sent).
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock ollama");
    let addr = listener.local_addr().expect("addr");
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = [0_u8; 2048];
        let n = stream.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        assert!(
            req.starts_with("GET /api/tags"),
            "expected GET /api/tags, got: {req}"
        );
        assert!(
            !req.to_ascii_lowercase().contains("authorization:"),
            "Ollama check must never send API key/Authorization header"
        );
        let body = r#"{"models":[{"name":"llama3.1:8b"},{"name":"qwen2.5:7b"}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
    });
    let res_on = check_local_ollama_offline(&format!("http://{addr}/v1"));
    server.join().expect("server thread");
    assert!(res_on.online, "mock ollama must report online");
    assert_eq!(res_on.models, vec!["llama3.1:8b", "qwen2.5:7b"]);
    assert!(res_on.message_fa.contains("llama3.1:8b"));

    // 2. Offline closed port returns cleanly without hang or panic.
    let closed_port = {
        let tmp = TcpListener::bind("127.0.0.1:0").expect("ephemeral");
        tmp.local_addr().expect("addr").port()
    };
    let t0 = Instant::now();
    let res_off = check_local_ollama_offline(&format!("http://127.0.0.1:{closed_port}/v1"));
    assert!(!res_off.online);
    assert!(
        t0.elapsed() < Duration::from_secs(4),
        "offline check must time out quickly, took {:?}",
        t0.elapsed()
    );
    assert!(res_off.message_en.contains("Offline"));
    assert!(res_off.message_fa.contains("آفلاین"));
}

#[test]
fn phase17_fa_bidi_new_labels() {
    let required = [
        "ذخیره پروژه",
        "آزمایشگاه‌ها",
        "نقشه کیفیت مش",
        "بررسی Ollama محلی",
        "کشیدگی دیواره",
        "بدون نقشه",
        "عدم تعامد",
        "کجی سلول",
        "نسبت منظر",
    ];
    let ribbon_fa = ribbon_raw_fa_labels();
    for raw in required {
        assert!(
            ribbon_fa.contains(&raw),
            "missing '{raw}' in ribbon_raw_fa_labels()"
        );
        let shaped = shape_rtl(raw);
        assert!(!shaped.is_empty() && shaped != raw);
        assert!(
            !shaped.contains('\u{200C}') && !shaped.contains('\u{0654}') && !shaped.contains('ء'),
            "leaked ZWNJ/hamza in {raw} -> {shaped:?}"
        );
    }
}
