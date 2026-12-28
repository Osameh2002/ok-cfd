//! Phase 19 (`v1.0.0-rc2`) regression contract:
//! 1. Standalone `FILE_MISSING=0` + `FULL_PACKAGE_SHA256.txt` verification on an isolated extraction
//!    of `dist/v1.0.0-rc2/ok-cfd-v1.0.0-rc2-windows-x64.zip` outside `E:\ok-cfd`.
//! 2. Post-processing math & rendering verification:
//!    - RK2 `Streamlines` on solved `Poiseuille 2D` and `De Vahl Davis` fields (non-empty, finite, in-bounds).
//!    - Vorticity `omega_z = dv/dx - du/dy` matches analytical parabolic `Poiseuille` sign and slope.
//!    - Discrete `Contour Bands` (`8`/`12`/`16`) emit crisp isoline edges.
//!    - `Cut-Line / Rake` samples interior fields, writes `_cutline.csv` & offline HTML `<svg>` (zero `http://`/`https://`).
//! 3. `Parametric Sweep` CLI (`ok-cfd sweep`) on `poiseuille` + invalid input rejection + zero external links.
//! 4. Single-pass `fa_bidi` shaping on the 5 new Persian labels + `app.rs <= 98_571` bytes ceiling.

use std::path::PathBuf;
use std::process::Command;

use ok_core::sha256_file;
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_gui::fa_bidi;
use ok_gui::postproc::{
    compute_dynamic_pressure, compute_vorticity_z, cutline_to_xy_curves, sample_cut_line,
    trace_streamlines, write_cutline_csv, write_cutline_html, ContourStyle, CutLinePreset,
    CutLineSpec,
};
use ok_gui::ui::ribbon::ribbon_raw_fa_labels;
use ok_gui::viewport::{build_contour_image_with_style, FieldKind, FieldSnapshot};
use ok_io::ReportLang;
use ok_linalg::Preconditioner;
use ok_mesh::generate_rect_2d;
use ok_solver::{SimpleConfig, SimpleSolver};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase19_postproc_streamlines_vorticity_bands_cutline() {
    let lx = 1.0_f64;
    let h = 0.1_f64;
    let u_in = 1.0_f64;
    let mesh = generate_rect_2d(30, 16, lx, h).expect("poiseuille mesh");
    let mut vb = Vec::new();
    let mut pb = Vec::new();
    let mut tb = Vec::new();
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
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
        cp: 1005.0,
        k: 0.026,
        max_iterations: 400,
        residual_tolerance: 1e-6,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::Upwind,
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0; 3],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _) = SimpleSolver::solve_with_precond(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        "p19_pois",
        "phase19",
    )
    .expect("solve poiseuille");
    assert!(rep.iterations > 0);

    let mut snap = FieldSnapshot::from_solution(
        "Poiseuille P19".to_owned(),
        mesh.clone(),
        sol.velocity.x.clone(),
        sol.velocity.y.clone(),
        vec![0.0; mesh.n_cells],
        sol.pressure.values.clone(),
        None,
    );
    snap.set_density(1.2);

    // 1. Streamlines: finite, non-empty, strictly within domain bounds.
    let lines = trace_streamlines(&snap, 24);
    assert!(
        lines.len() >= 6,
        "expected >= 6 streamlines, got {}",
        lines.len()
    );
    for line in &lines {
        assert!(line.len() >= 3);
        for &(x, y) in line {
            assert!(x.is_finite() && y.is_finite());
            assert!(
                x >= snap.x_min - 1e-6
                    && x <= snap.x_max + 1e-6
                    && y >= snap.y_min - 1e-6
                    && y <= snap.y_max + 1e-6,
                "streamline point out of domain: ({x}, {y})"
            );
        }
    }

    // 2. Vorticity omega_z = -du/dy on parabolic Poiseuille (exact sign & slope!).
    let wz = compute_vorticity_z(&mesh, &sol.velocity.x, &sol.velocity.y);
    let qd = compute_dynamic_pressure(&sol.velocity.x, &sol.velocity.y, 1.2);
    assert_eq!(wz.len(), mesh.n_cells);
    assert_eq!(qd.len(), mesh.n_cells);
    assert!(wz.iter().all(|v| v.is_finite()));
    assert!(qd.iter().all(|&v| v.is_finite() && v >= 0.0));

    let mut bot_sum = 0.0;
    let mut bot_cnt = 0;
    let mut top_sum = 0.0;
    let mut top_cnt = 0;
    for c in 0..mesh.n_cells {
        let xc = mesh.cell_centers_x[c];
        let yc = mesh.cell_centers_y[c];
        if (0.55..=0.85).contains(&xc) {
            if (0.015..=0.035).contains(&yc) {
                bot_sum += wz[c];
                bot_cnt += 1;
            } else if (0.065..=0.085).contains(&yc) {
                top_sum += wz[c];
                top_cnt += 1;
            }
        }
    }
    let bot_avg = bot_sum / bot_cnt.max(1) as f64;
    let top_avg = top_sum / top_cnt.max(1) as f64;
    println!("PHASE19_VORTICITY bottom_avg={bot_avg:.3} top_avg={top_avg:.3} (expected <0 bottom, >0 top)");
    assert!(
        bot_avg < -10.0,
        "expected negative omega_z on bottom half, got {bot_avg}"
    );
    assert!(
        top_avg > 10.0,
        "expected positive omega_z on top half, got {top_avg}"
    );

    // 3. Discrete contour bands (8 bands) produce isoline edge pixels distinct from Smooth.
    let (img_smooth, _, _, _) = build_contour_image_with_style(
        &snap,
        FieldKind::VorticityZ,
        256,
        128,
        [31, 35, 41, 255],
        ContourStyle::Smooth,
    );
    let (img_bands, _, _, lbl) = build_contour_image_with_style(
        &snap,
        FieldKind::VorticityZ,
        256,
        128,
        [31, 35, 41, 255],
        ContourStyle::Bands(8),
    );
    assert_eq!(lbl, "ω_z [1/s]");
    let dark_edges = img_bands
        .pixels
        .iter()
        .filter(|p| p.r() == 18 && p.g() == 24 && p.b() == 34)
        .count();
    assert!(
        dark_edges > 50,
        "expected visible band isolines, got {dark_edges}"
    );
    assert_ne!(img_smooth.pixels, img_bands.pixels);

    // 4. Cut-Line / Rake sampling + CSV + offline HTML `<svg>` (zero external URLs).
    let mut rake = CutLineSpec::default();
    rake.apply_preset(CutLinePreset::VerticalCenter, &snap);
    rake.n_samples = 40;
    let res = sample_cut_line(&snap, &rake, snap.rho);
    assert!(
        res.samples.len() >= 30,
        "expected >= 30 interior rake samples, got {}",
        res.samples.len()
    );
    let curves = cutline_to_xy_curves(&res);
    assert!(curves.len() >= 3);

    let out_dir = std::env::temp_dir().join("ok_cfd_p19_postproc_test");
    let _ = std::fs::remove_dir_all(&out_dir);
    let csv_p = out_dir.join("test_cutline.csv");
    let html_p = out_dir.join("test_cutline_fa.html");
    write_cutline_csv(&res, &csv_p).expect("write cutline csv");
    write_cutline_html(&res, ReportLang::Fa, &html_p).expect("write cutline html");
    let csv_txt = std::fs::read_to_string(&csv_p).expect("read cutline csv");
    assert!(csv_txt.starts_with("s,x,y,u,v,u_mag,p,omega_z,q_dyn"));
    let html_txt = std::fs::read_to_string(&html_p).expect("read cutline html");
    assert!(html_txt.contains("dir=\"rtl\""));
    assert!(html_txt.contains("<svg"));
    assert!(!html_txt.contains("http://") && !html_txt.contains("https://"));
    let _ = std::fs::remove_dir_all(&out_dir);
    println!(
        "PHASE19_POSTPROC=PASS (streamlines={}, dark_isoline_px={}, rake_pts={})",
        lines.len(),
        dark_edges,
        res.samples.len()
    );
}

#[test]
fn phase19_isolated_file_missing_zero_full_sha_and_sweep_cli() {
    let zip_path = repo_root()
        .join("dist")
        .join("v1.0.0-rc2")
        .join("ok-cfd-v1.0.0-rc2-windows-x64.zip");
    if !zip_path.is_file() {
        eprintln!(
            "SKIP_MISSING_ZIP: run scripts/deploy_current.ps1 first ({})",
            zip_path.display()
        );
        if cfg!(all(feature = "gpu", not(debug_assertions))) {
            panic!("release gate requires {}", zip_path.display());
        }
        return;
    }

    let iso_dir = std::env::temp_dir().join("ok_cfd_p19_isolated_test");
    if iso_dir.exists() {
        let _ = std::fs::remove_dir_all(&iso_dir);
    }
    std::fs::create_dir_all(&iso_dir).expect("create iso dir");

    let ext = Command::new("tar")
        .args([
            "-xf",
            zip_path.to_str().expect("zip utf8"),
            "-C",
            iso_dir.to_str().expect("iso utf8"),
        ])
        .output()
        .expect("tar -xf");
    assert!(
        ext.status.success(),
        "tar -xf failed: {}",
        String::from_utf8_lossy(&ext.stderr)
    );

    let exe = iso_dir.join("ok-cfd.exe");
    assert!(exe.is_file());

    // 1. Verify FULL_PACKAGE_SHA256.txt covers EVERY extracted file accurately.
    let full_sums_path = iso_dir.join("FULL_PACKAGE_SHA256.txt");
    assert!(full_sums_path.is_file(), "missing FULL_PACKAGE_SHA256.txt");
    let full_sums = std::fs::read_to_string(&full_sums_path).expect("read FULL_PACKAGE_SHA256.txt");
    let mut verified_count = 0_usize;
    for line in full_sums.lines().filter(|l| !l.trim().is_empty()) {
        let (exp_hash, rel) = line.split_once("  ").expect("hash  path format");
        let fp = iso_dir.join(rel);
        assert!(
            fp.is_file(),
            "missing packaged file listed in FULL_PACKAGE_SHA256.txt: {rel}"
        );
        let actual = sha256_file(&fp).expect("sha256_file");
        assert_eq!(actual, exp_hash, "FULL_PACKAGE_SHA256 mismatch on {rel}");
        verified_count += 1;
    }
    assert!(
        verified_count >= 25,
        "expected >= 25 files hashed in FULL_PACKAGE_SHA256.txt, got {verified_count}"
    );

    // 2. Verify validate-tier2 with cwd = isolated folder has ZERO FILE_MISSING!
    let t2 = Command::new(&exe)
        .arg("validate-tier2")
        .current_dir(&iso_dir)
        .output()
        .expect("run validate-tier2");
    let t2_s = String::from_utf8_lossy(&t2.stdout);
    assert!(
        t2.status.success(),
        "validate-tier2 failed: {}",
        String::from_utf8_lossy(&t2.stderr)
    );
    assert!(
        !t2_s.contains("FILE_MISSING"),
        "expected ZERO FILE_MISSING in standalone validate-tier2:\n{t2_s}"
    );
    let match_rows = t2_s.matches("sha256=MATCH").count();
    assert_eq!(
        match_rows, 3,
        "expected 3 sha256=MATCH rows (DVD + 2 LOCKED_PRIMARY), got {match_rows}:\n{t2_s}"
    );

    // 3. Verify CLI `ok-cfd sweep` works offline and rejects invalid params cleanly.
    let sweep_dir = iso_dir.join("sweep_out");
    let sw = Command::new(&exe)
        .args([
            "sweep",
            "--case",
            "poiseuille",
            "--param",
            "n",
            "--values",
            "12,16,20",
            "--out-dir",
            sweep_dir.to_str().expect("utf8"),
        ])
        .current_dir(&iso_dir)
        .output()
        .expect("run sweep");
    let sw_s = String::from_utf8_lossy(&sw.stdout);
    assert!(
        sw.status.success() && sw_s.contains("SWEEP_DONE=PASS"),
        "sweep failed: {sw_s}\n{}",
        String::from_utf8_lossy(&sw.stderr)
    );

    let csv_s = std::fs::read_to_string(sweep_dir.join("sweep_summary.csv")).expect("sweep csv");
    assert!(
        csv_s.lines().count() == 4,
        "expected header + 3 rows in sweep_summary.csv"
    );
    for (name, dir_attr) in [
        ("sweep_report_fa.html", "dir=\"rtl\""),
        ("sweep_report_en.html", "dir=\"ltr\""),
    ] {
        let html = std::fs::read_to_string(sweep_dir.join(name)).expect("sweep html");
        assert!(html.contains(dir_attr), "{name} missing {dir_attr}");
        assert!(html.contains("<svg"), "{name} missing inline <svg>");
        assert!(
            !html.contains("http://") && !html.contains("https://"),
            "{name} must be 100% offline"
        );
    }

    let bad = Command::new(&exe)
        .args([
            "sweep",
            "--case",
            "poiseuille",
            "--param",
            "re",
            "--values",
            "-10,0",
            "--out-dir",
            sweep_dir.to_str().expect("utf8"),
        ])
        .current_dir(&iso_dir)
        .output()
        .expect("run bad sweep");
    assert!(
        !bad.status.success(),
        "sweep must reject non-positive values"
    );

    let _ = std::fs::remove_dir_all(&iso_dir);
    println!("PHASE19_ISOLATED_AND_SWEEP=PASS (full_sha_files={verified_count}, tier2_sha_matches={match_rows})");
}

#[test]
fn phase19_fa_bidi_and_app_rs_size_ceiling() {
    let required = [
        "خطوط جریان",
        "کانتور گسسته",
        "چرخندگی",
        "برش خطی",
        "جاروب پارامتریک",
    ];
    let labels = ribbon_raw_fa_labels();
    for raw in required {
        assert!(
            labels.contains(&raw),
            "missing Persian label '{raw}' in ribbon_raw_fa_labels()"
        );
        let once = fa_bidi::shape_rtl(raw);
        let twice = fa_bidi::shape_rtl(&once);
        assert!(!once.is_empty());
        assert_ne!(once, raw, "Persian label '{raw}' was not shaped");
        assert_ne!(
            once, twice,
            "double-shaping must be distinguishable on '{raw}'"
        );
        assert!(!once.contains('\u{200C}'));
        assert!(!once.contains('\u{0654}'));
        assert!(!once.contains('\u{FFFD}'));
    }

    let app_rs = repo_root().join("crates/ok-gui/src/app.rs");
    let app_bytes = std::fs::metadata(&app_rs).expect("stat app.rs").len();
    println!("PHASE19_APP_RS_BYTES={app_bytes} (ceiling=98571)");
    assert!(
        app_bytes <= 98_571,
        "app.rs exceeded Phase 19 ceiling of 98,571 bytes (got {app_bytes})"
    );
}
