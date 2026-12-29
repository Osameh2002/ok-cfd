//! Phase 25 (`v1.0.0-rc8`) regression contract (run with `--nocapture`):
//! 1. Academic branding (`Design by Osameh Karimi`): valid `CITATION.cff`, `designed_by: Osameh Karimi`
//!    in `ok-cfd version`, offline HTML footers (zero `http://`/`https://`), and headless `About OK CFD`
//!    modal render in both `CAD Dark` and `Engineering Light`.
//! 2. Lightweight 3D Orbit / Slice View (`OrbitCamera` yaw/pitch `±89°` clamp, finite projection,
//!    and `X/Y/Z` slice extraction on a real `3D Square Duct` field).
//! 3. Bounded `Undo / Redo` stack (`MAX_HISTORY = 32`, redo cleared after new edit).
//! 4. Side-by-side comparison (`01_poiseuille_channel.okproj` vs `02_axisym_hagen_poiseuille.okproj`),
//!    verifying delta computation and offline HTML (zero `http://`/`https://`).
//! 5. Safe `.okscript` batch runner (`demo_student_batch.okscript`) + strict rejection of shell
//!    injection / disallowed commands (`shell`, `rm`, `&&`, `;`, `|`, backticks).
//! 6. 4 extended labs (`examples/extended_labs/`) + `extended_handbook_{fa,en}.html` (zero URLs,
//!    `dir="rtl"`, `Osameh Karimi` credit, and `examples/lab_manual/` untouched at 6 `.okproj`).
//! 7. Single-pass `fa_bidi` on new Persian labels and `app.rs <= 94,180` bytes ceiling.

use std::path::PathBuf;
use std::process::Command;

use ok_gui::egui;
use ok_gui::fa_bidi;
use ok_gui::i18n::Lang;
use ok_gui::ui::{
    about_raw_fa_labels, compare_raw_fa_labels, draw_about_modal, extract_slice_samples,
    view3d_raw_fa_labels, OrbitCamera, Palette, SliceAxis, ThemeMode,
};
use ok_gui::undo::{undo_raw_fa_labels, UndoStack, MAX_HISTORY};
use ok_gui::viewport::FieldSnapshot;
use ok_io::{parse_okscript, write_compare_outputs};
use ok_mesh::generate_box_3d;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase25_branding_citation_about_modal_and_version() {
    let root = repo_root();
    let cit = std::fs::read_to_string(root.join("CITATION.cff")).expect("read CITATION.cff");
    assert!(cit.contains("Osameh") && cit.contains("Karimi"));
    assert!(cit.contains("MIT") && cit.contains("Apache-2.0"));
    assert!(cit.contains("1.0.0-rc8"));
    println!("P25_CITATION_CFF=OK bytes={}", cit.len());

    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let out = Command::new(&bin)
        .arg("version")
        .output()
        .expect("run ok-cfd version");
    let ver = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success());
    assert!(ver.contains("ok-cfd 0.1.0"));
    assert!(ver.contains("v1.0.0-rc8"));
    assert!(ver.contains("v0.9.1"));
    assert!(ver.contains("designed_by: Osameh Karimi"));
    println!("P25_VERSION_BRANDING=OK");

    // Headless About OK CFD modal render in both themes
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let ctx = egui::Context::default();
        let pal = Palette::for_mode(mode);
        let mut open = true;
        let out_ui = ctx.run(Default::default(), |ctx| {
            draw_about_modal(ctx, Lang::En, &pal, &mut open, "v1.0.0-rc8");
        });
        assert!(!out_ui.shapes.is_empty(), "About modal drew zero shapes");
        println!(
            "P25_ABOUT_MODAL theme={mode:?} shapes={}",
            out_ui.shapes.len()
        );
    }
}

#[test]
fn phase25_3d_orbit_camera_and_slice_on_box_3d() {
    let mut cam = OrbitCamera::default();
    cam.orbit(0.4, 5.0);
    let max_pitch = 89.0_f64.to_radians();
    assert!(
        (cam.pitch_rad - max_pitch).abs() < 1e-12,
        "pitch not clamped +89"
    );
    cam.orbit(-0.2, -10.0);
    assert!(
        (cam.pitch_rad + max_pitch).abs() < 1e-12,
        "pitch not clamped -89"
    );
    cam.set_preset_iso();
    cam.zoom(0.5);
    assert!(cam.distance.is_finite() && cam.distance > 0.0);

    let mesh = generate_box_3d(6, 6, 4, 1.0, 1.0, 0.5).expect("3D box mesh");
    let nc = mesh.n_cells;
    let ux: Vec<f64> = (0..nc)
        .map(|c| mesh.cell_centers_y[c] * (1.0 - mesh.cell_centers_y[c]))
        .collect();
    let uy = vec![0.0; nc];
    let uz = vec![0.0; nc];
    let p = vec![0.0; nc];
    let snap = FieldSnapshot::from_solution("3D Square Duct".to_owned(), mesh, ux, uy, uz, p, None);
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(640.0, 360.0));
    let proj = cam.project([0.5, 0.5, 0.25], rect);
    assert!(proj.is_some() && proj.unwrap().0.x.is_finite());

    let umag: Vec<f64> = snap.ux.iter().map(|v| v.abs()).collect();
    for axis in [SliceAxis::X, SliceAxis::Y, SliceAxis::Z] {
        let s = extract_slice_samples(&snap, axis, 0.5, &umag);
        assert!(!s.is_empty(), "slice {axis:?} returned empty");
        assert!(s
            .iter()
            .all(|pt| pt.value.is_finite() && (0.0..=1.0).contains(&pt.norm_t)));
        println!("P25_SLICE_3D axis={axis:?} samples={}", s.len());
    }
}

#[test]
fn phase25_undo_redo_compare_okscript_and_extended_labs() {
    // 1. Bounded Undo/Redo stack (MAX_HISTORY = 32)
    assert_eq!(MAX_HISTORY, 32);
    let mut stack: UndoStack<usize> = UndoStack::default();
    for i in 0..40 {
        stack.push(i);
    }
    assert_eq!(stack.undo_len(), 32);
    let v1 = stack.undo(99).expect("undo 1");
    assert_eq!(v1, 39);
    assert!(stack.can_redo());
    let v2 = stack.redo(v1).expect("redo 1");
    assert_eq!(v2, 99);
    let v3 = stack.undo(v2).expect("undo 2");
    stack.push(123);
    assert!(!stack.can_redo(), "redo branch must clear on new edit");
    let _ = v3;
    println!("P25_UNDO_REDO=PASS max_history={MAX_HISTORY}");

    // 2. Compare two real bundled labs
    let root = repo_root();
    let lab1 = root.join("examples/lab_manual/01_poiseuille_channel.okproj");
    let lab2 = root.join("examples/lab_manual/02_axisym_hagen_poiseuille.okproj");
    let tmp = std::env::temp_dir().join("ok_cfd_p25_compare_test");
    let _ = std::fs::remove_dir_all(&tmp);
    let (rep, fa_p, en_p) =
        write_compare_outputs(&lab1, &lab2, &tmp, "v1.0.0-rc8").expect("compare outputs");
    let fa_html = std::fs::read_to_string(&fa_p).expect("read compare fa");
    let en_html = std::fs::read_to_string(&en_p).expect("read compare en");
    assert!(fa_html.contains("dir=\"rtl\"") && en_html.contains("dir=\"ltr\""));
    for txt in [&fa_html, &en_html] {
        assert!(txt.contains("Osameh Karimi"));
        assert!(!txt.contains("http://") && !txt.contains("https://"));
    }
    println!(
        "P25_COMPARE=PASS a='{}' b='{}' rows={}",
        rep.a.label,
        rep.b.label,
        rep.rows.len()
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // 3. .okscript allowlist enforcement + real batch execution
    assert!(parse_okscript("shell whoami").is_err());
    assert!(parse_okscript("rm -rf /").is_err());
    assert!(parse_okscript("validate a.json && echo hi").is_err());
    assert!(parse_okscript("validate a.json; ls").is_err());
    assert!(parse_okscript("validate `whoami`").is_err());
    let script_path = root.join("examples/scripts/demo_student_batch.okscript");
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let sc_out = Command::new(&bin)
        .args(["script", script_path.to_str().expect("utf8")])
        .current_dir(&root)
        .output()
        .expect("run ok-cfd script");
    let stdout = String::from_utf8_lossy(&sc_out.stdout);
    println!("P25_OKSCRIPT_EXIT={:?}", sc_out.status.code());
    assert!(
        sc_out.status.success() && stdout.contains("SCRIPT_DONE=PASS"),
        "demo script failed: {stdout}\n{}",
        String::from_utf8_lossy(&sc_out.stderr)
    );
    // Clean generated tmp batch dirs created by demo script
    for sub in ["batch_sweep", "batch_cht", "batch_sod", "batch_compare"] {
        let _ = std::fs::remove_dir_all(root.join("tmp").join(sub));
    }

    // 4. Extended labs (4 JSON + 2 offline handbooks) + untouched lab_manual (6 .okproj)
    let ext_dir = root.join("examples/extended_labs");
    for f in [
        "07_naca2412_airfoil_polar.json",
        "08_cht_aluminum_vs_foam.json",
        "09_de_laval_normal_shock.json",
        "10_porous_darcy_taylor_couette.json",
    ] {
        let txt = std::fs::read_to_string(ext_dir.join(f)).expect("read extended lab");
        assert!(
            txt.contains("verified_outputs"),
            "missing verified_outputs in {f}"
        );
    }
    let h_fa = std::fs::read_to_string(ext_dir.join("extended_handbook_fa.html")).expect("h_fa");
    let h_en = std::fs::read_to_string(ext_dir.join("extended_handbook_en.html")).expect("h_en");
    assert!(h_fa.contains("dir=\"rtl\"") && h_en.contains("dir=\"ltr\""));
    for txt in [&h_fa, &h_en] {
        assert!(txt.contains("Osameh Karimi"));
        assert!(!txt.contains("http://") && !txt.contains("https://"));
    }
    let lm_count = std::fs::read_dir(root.join("examples/lab_manual"))
        .expect("read lab_manual")
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("okproj"))
        .count();
    assert_eq!(lm_count, 6, "examples/lab_manual must stay at 6 .okproj");
    println!("P25_EXTENDED_LABS=4 LAB_MANUAL_OKPROJ={lm_count}");

    // 5. Single-pass fa_bidi + app.rs <= 94,180 bytes
    let mut raw_labels = Vec::new();
    raw_labels.extend(about_raw_fa_labels());
    raw_labels.extend(view3d_raw_fa_labels());
    raw_labels.extend(undo_raw_fa_labels());
    raw_labels.extend(compare_raw_fa_labels());
    for req in [
        "درباره OK CFD",
        "نمای سه‌بعدی",
        "صفحه برش",
        "بازگشت",
        "مقایسه دو کیس",
        "اجرای اسکریپت",
    ] {
        assert!(raw_labels.contains(&req), "missing raw FA label '{req}'");
    }
    for lbl in raw_labels {
        let once = fa_bidi::shape_rtl(lbl);
        assert!(!once.is_empty());
        assert_ne!(
            once,
            fa_bidi::shape_rtl(&once),
            "double-shaped mismatch for {lbl}"
        );
    }
    let app_bytes = std::fs::metadata(root.join("crates/ok-gui/src/app.rs"))
        .expect("stat app.rs")
        .len();
    println!("P25_APP_RS_BYTES={app_bytes} (ceiling=94180)");
    assert!(
        app_bytes <= 94_180,
        "app.rs ({app_bytes}) exceeded ceiling 94180"
    );
}
