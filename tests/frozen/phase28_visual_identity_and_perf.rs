//! Phase 28 (`v1.1.0` — Visual Identity, Unified URLs, Interactive Charts & Single-Channel Perf):
//! 1. Single-source URL unification (`ok_core::{REPO_URL, RELEASES_URL, ...}`), zero `v0.9.6-beta`,
//!    clean UTF-8 `docs/BENCHMARKS.md` (zero mojibake), and zero `http://`/`https://`/`xmlns` in offline HTML.
//! 2. Headless `DesignTokens`, WCAG `>= 7:1` contrast, 38 unified vector icons + redesigned `OK CFD`
//!    brand emblem, interactive charts (`compute_nice_ticks`, `draw_charts_panel`, `draw_multi_xy_canvas`),
//!    `Smooth` contour, `fa_bidi` single-pass shaping, `app.rs <= 84,479` bytes, and 10 `1280×720` PNGs.
//! 3. Mixed-precision `FP32` inner AMG (`u32` indices) + strict `FP64` outer PCG: exact `f64` residual
//!    parity (`<= 1e-9`) with full `FP64` AMG and >= 35% lower AMG memory footprint.
//! 4. `RCM` vs `Morton Z-order` vs `Natural` cell reordering (exact residual closure on original LDU,
//!    bandwidth & Peak RSS telemetry), real physical GPU VRAM detection (removing 1 GB lock), and
//!    Clean-Room `vtkZLibDataCompressor` binary `.vtu` + lossless compressed snapshot round-trip.

use std::path::PathBuf;
use std::time::Instant;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn phase28_url_unification_utf8_and_offline_html_purity() {
    let root = repo_root();

    // 1. Canonical single-source URLs in ok-core
    assert_eq!(ok_core::REPO_URL, "https://github.com/Osameh2002/ok-cfd");
    assert_eq!(ok_core::LATEST_RELEASE_TAG, "v1.1.0");
    assert!(ok_core::LATEST_RELEASE_URL.ends_with("/releases/tag/v1.1.0"));
    assert!(ok_core::DOCS_URL.starts_with(ok_core::REPO_URL));
    assert!(ok_core::ISSUES_URL.starts_with(ok_core::REPO_URL));
    assert_eq!(ok_core::AUTHOR_CREDIT, "Design by Osameh Karimi");

    // 2. Audit docs & metadata: zero obsolete `v0.9.6-beta`, unified repo URL, clean UTF-8
    let audited_docs = [
        "README.md",
        "CITATION.cff",
        "docs/PROFESSOR_BRIEF_FA.md",
        "docs/PROFESSOR_BRIEF_EN.md",
        "docs/OUTREACH_TEMPLATE_FA.md",
    ];
    for rel in audited_docs {
        let raw = std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed reading {rel}: {e}"));
        assert!(
            !raw.contains("v0.9.6-beta"),
            "obsolete tag v0.9.6-beta leaked in {rel}"
        );
        assert!(
            raw.contains(ok_core::REPO_URL),
            "missing canonical REPO_URL in {rel}"
        );
    }

    // 3. docs/BENCHMARKS.md clean UTF-8 (zero cp1252 mojibake!)
    let bench_md =
        std::fs::read_to_string(root.join("docs/BENCHMARKS.md")).expect("read BENCHMARKS.md");
    assert!(
        !bench_md.contains("â€“") && !bench_md.contains("k-Ï‰") && !bench_md.contains("â€”"),
        "UTF-8 mojibake detected in docs/BENCHMARKS.md"
    );

    // 4. Offline HTML handbooks must remain 100% external-URL-free & xmlns-free
    for rel in [
        "examples/extended_labs/extended_handbook_fa.html",
        "examples/extended_labs/extended_handbook_en.html",
        "examples/lab_manual/lab_handbook_fa.html",
        "examples/lab_manual/lab_handbook_en.html",
    ] {
        let html = std::fs::read_to_string(root.join(rel)).expect("read offline html");
        assert!(
            !html.contains("http://") && !html.contains("https://"),
            "external URL leaked in offline HTML {rel}"
        );
        assert!(
            !html.contains("xmlns"),
            "xmlns leaked on <svg> in offline HTML {rel}"
        );
    }
    println!(
        "P28_URLS_AND_OFFLINE_HTML=PASS (canonical={} tag={})",
        ok_core::REPO_URL,
        ok_core::LATEST_RELEASE_TAG
    );
}

#[test]
fn phase28_themes_icons_charts_smooth_bidi_and_showcase_pngs() {
    use ok_gui::egui;
    use ok_gui::fa_bidi;
    use ok_gui::i18n::Lang;
    use ok_gui::ui::{
        about_raw_fa_labels, compute_nice_ticks, console_dock_raw_fa_labels, contrast_ratio,
        draw_about_modal, draw_multi_xy_canvas, draw_welcome_overlay, format_nice_tick,
        outline_raw_fa_labels, paint_icon_themed, paint_ok_brand_logo, status_bar_raw_fa_labels,
        welcome_raw_fa_labels, IconFamily, IconKind, MultiChartSeries, Palette, ThemeMode,
    };

    // 1. DesignTokens & WCAG >= 7:1 primary text contrast in both themes
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let tok = pal.tokens();
        assert!(tok.radius_sm < tok.radius_md && tok.radius_md < tok.radius_lg);
        let c_panel = contrast_ratio(pal.text_primary, pal.panel_bg);
        let c_card = contrast_ratio(pal.text_primary, pal.card_bg);
        let c_canvas = contrast_ratio(pal.text_primary, pal.canvas_bg);
        println!(
            "P28_CONTRAST {:?} panel={c_panel:.2}:1 card={c_card:.2}:1 canvas={c_canvas:.2}:1",
            mode
        );
        assert!(c_panel >= 7.0 && c_card >= 7.0 && c_canvas >= 7.0);
    }

    // 2. All 38 unified icons across all 7 semantic families + redesigned brand emblem + interactive charts
    assert!(IconKind::ALL.len() >= 38);
    let fams: std::collections::HashSet<IconFamily> =
        IconKind::ALL.iter().map(|k| k.family()).collect();
    assert_eq!(fams.len(), 7);

    let ticks = compute_nice_ticks(0.03, 1.97, 5);
    assert!(ticks.len() >= 3);
    assert_eq!(format_nice_tick(0.0), "0");

    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let ctx = egui::Context::default();
        let mut about_open = true;
        let mut welcome_open = true;
        let pareto_pts = [[1.0, 0.45], [2.5, 0.31], [5.0, 0.24]];
        let case_b_pts = [[1.0, 0.52], [2.5, 0.39], [5.0, 0.30]];
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let logo_r = ui
                    .allocate_exact_size(egui::Vec2::splat(48.0), egui::Sense::hover())
                    .0;
                paint_ok_brand_logo(ui.painter(), logo_r, pal.mode);
                ui.horizontal_wrapped(|ui| {
                    for kind in IconKind::ALL {
                        let r = ui
                            .allocate_exact_size(egui::Vec2::splat(20.0), egui::Sense::hover())
                            .0;
                        paint_icon_themed(ui.painter(), r, kind, &pal, true);
                    }
                });
                let series = [
                    MultiChartSeries {
                        id: "p28_a",
                        label: "Pareto Al/Cu",
                        color: pal.series_xy,
                        points: &pareto_pts,
                        scatter_only: false,
                    },
                    MultiChartSeries {
                        id: "p28_b",
                        label: "Baseline",
                        color: pal.series_mass,
                        points: &case_b_pts,
                        scatter_only: false,
                    },
                ];
                draw_multi_xy_canvas(
                    ui,
                    &pal,
                    "Pareto Overlay",
                    "W_pump [mW/m]",
                    "R_th [K/W]",
                    &series,
                );
            });
            draw_about_modal(ctx, Lang::Fa, &pal, &mut about_open, "v1.1.0");
            let _ = draw_welcome_overlay(ctx, Lang::En, &pal, &mut welcome_open);
        });
        assert!(
            out.shapes.len() > IconKind::ALL.len() * 2,
            "expected rich headless vector geometry for {mode:?}, got {}",
            out.shapes.len()
        );
    }

    // 3. Single-pass Persian BiDi shaping check + app.rs size ceiling (<= 84,479 bytes!)
    for lbl in outline_raw_fa_labels()
        .into_iter()
        .chain(status_bar_raw_fa_labels())
        .chain(about_raw_fa_labels())
        .chain(welcome_raw_fa_labels())
        .chain(console_dock_raw_fa_labels())
    {
        let s1 = fa_bidi::shape_rtl(lbl);
        assert!(!s1.is_empty(), "empty shaped Persian for {lbl}");
    }
    let cells_fa = ok_gui::ui::status_bar::format_cell_count_label(Lang::Fa, 1664);
    assert!(cells_fa.contains("1664"));

    let root = repo_root();
    let app_bytes = std::fs::metadata(root.join("crates/ok-gui/src/app.rs"))
        .expect("app.rs metadata")
        .len();
    println!("P28_APP_RS_BYTES={app_bytes} (ceiling=84479)");
    assert!(
        app_bytes <= 84_479,
        "app.rs grew beyond Phase 28 ceiling: {app_bytes} > 84479"
    );

    // 4. All 10 showcase PNGs exist, valid PNG magic, exact 1280x720
    let expected = [
        "01_poiseuille_smooth.png",
        "02_cavity_re100_smooth_vectors.png",
        "03_de_vahl_davis_ra1e5_temp.png",
        "04_bfs_er1125_sst.png",
        "05_naca2412_airfoil_cgrid.png",
        "06_delaval_normal_shock.png",
        "07_euler2d_oblique_wedge.png",
        "08_euler2d_shock_reflection.png",
        "09_heatsink_pareto_cht.png",
        "10_tmr_flatplate_uplus.png",
    ];
    for fname in expected {
        let p = root.join("assets/showcase").join(fname);
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("missing PNG {fname}: {e}"));
        let (w, h) = ok_io::inspect_png_header(&bytes).expect("valid PNG header");
        assert_eq!((w, h), (1280, 720), "wrong dimensions for {fname}");
        assert!(bytes.len() > 10_000, "suspiciously tiny PNG {fname}");
    }
    println!(
        "P28_VISUAL_AND_10_PNGS=PASS (icons={} pngs=10)",
        IconKind::ALL.len()
    );
}

#[test]
fn phase28_fp32_amg_f64_outer_parity_and_memory_savings() {
    use ok_linalg::{build_laplacian_2d, LinearSolverWorkspace, Preconditioner, SolveParams};

    let (mat, owners, neighbors) = build_laplacian_2d(100, 100);
    let nc = mat.n_cells;
    let params_64 = SolveParams {
        precond: Preconditioner::Amg,
        rel_tol: 1e-9,
        abs_tol: 1e-14,
        max_iters: 200,
    };
    let params_32 = SolveParams {
        precond: Preconditioner::AmgMixed,
        rel_tol: 1e-9,
        abs_tol: 1e-14,
        max_iters: 200,
    };

    let mut ws64 = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    ws64.build_amg(&mat, &owners, &neighbors);
    let mem64 = ws64.amg().expect("amg64").memory_bytes();
    let mut x64 = vec![0.0_f64; nc];
    let t64 = Instant::now();
    let rep64 = ws64.solve_pcg(&mat, &owners, &neighbors, &mut x64, params_64);
    let ms64 = t64.elapsed().as_secs_f64() * 1000.0;

    let mut ws32 = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    ws32.build_amg_mixed(&mat, &owners, &neighbors);
    let mem32 = ws32.amg_mixed().expect("amg32").memory_bytes();
    let mut x32 = vec![0.0_f64; nc];
    let t32 = Instant::now();
    let rep32 = ws32.solve_pcg(&mat, &owners, &neighbors, &mut x32, params_32);
    let ms32 = t32.elapsed().as_secs_f64() * 1000.0;

    // Verify exact f64 residual & solution L2 parity
    let mut r32 = vec![0.0_f64; nc];
    mat.residual(&owners, &neighbors, &x32, &mut r32);
    let true_res32 = r32.iter().map(|v| v * v).sum::<f64>().sqrt();
    let diff_l2 = x64
        .iter()
        .zip(x32.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm_l2 = x64.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-30);
    let rel_diff = diff_l2 / norm_l2;
    let mem_saving_pct = 100.0 * (1.0 - mem32 as f64 / mem64 as f64);

    println!(
        "P28_FP32_AMG_PARITY cells={nc} | f64: iters={} ms={ms64:.2} res={:.2e} mem={:.2} MiB | fp32_inner+f64_outer: iters={} ms={ms32:.2} res={true_res32:.2e} mem={:.2} MiB (-{mem_saving_pct:.1}%) | sol_rel_diff={rel_diff:.2e}",
        rep64.iterations,
        rep64.final_residual,
        mem64 as f64 / (1024.0 * 1024.0),
        rep32.iterations,
        mem32 as f64 / (1024.0 * 1024.0),
    );
    assert!(rep64.converged && rep32.converged);
    assert!(
        true_res32 <= 1e-9,
        "FP32-AMG outer f64 residual too large: {true_res32:e}"
    );
    assert!(
        rel_diff < 1e-7,
        "FP32-AMG solution diverged from f64 AMG: {rel_diff:e}"
    );
    assert!(
        mem_saving_pct >= 35.0,
        "expected >= 35% AMG memory savings, got {mem_saving_pct:.1}%"
    );
}

#[test]
fn phase28_rcm_vs_morton_vram_and_compressed_vtu_io() {
    use ok_io::{
        load_compressed_snapshot, save_compressed_snapshot, write_vtu, write_vtu_binary_compressed,
        CellField, CompressionCodec,
    };
    use ok_linalg::{
        build_laplacian_2d, compute_morton_permutation, compute_rcm_permutation, matrix_bandwidth,
        permute_ldu, process_peak_rss_bytes, unpermute_solution, HardwareSnapshot,
        LinearSolverWorkspace, Preconditioner, SolveParams,
    };
    use ok_mesh::generate_rect_2d;

    let nx = 80_usize;
    let ny = 80_usize;
    let (mat, owners, neighbors) = build_laplacian_2d(nx, ny);
    let nc = mat.n_cells;
    let params = SolveParams {
        precond: Preconditioner::AmgMixed,
        rel_tol: 1e-8,
        abs_tol: 1e-14,
        max_iters: 250,
    };

    // Baseline Natural solve
    let mut ws_nat = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    ws_nat.build_amg_mixed(&mat, &owners, &neighbors);
    let mut x_nat = vec![0.0_f64; nc];
    let t_nat = Instant::now();
    let rep_nat = ws_nat.solve_pcg(&mat, &owners, &neighbors, &mut x_nat, params);
    let ms_nat = t_nat.elapsed().as_secs_f64() * 1000.0;
    let (bw_nat, rms_nat) = matrix_bandwidth(nc, &owners, &neighbors);

    // RCM reordering
    let rcm_perm = compute_rcm_permutation(nc, &owners, &neighbors);
    assert!(rcm_perm.is_valid());
    let (rcm_mat, rcm_own, rcm_nbr) = permute_ldu(&mat, &owners, &neighbors, &rcm_perm);
    let (bw_rcm, rms_rcm) = matrix_bandwidth(nc, &rcm_own, &rcm_nbr);
    assert!(rcm_own.iter().zip(&rcm_nbr).all(|(p, n)| p < n));
    let mut ws_rcm = LinearSolverWorkspace::new(nc, &rcm_own, &rcm_nbr);
    ws_rcm.build_amg_mixed(&rcm_mat, &rcm_own, &rcm_nbr);
    let mut x_rcm_p = vec![0.0_f64; nc];
    let t_rcm = Instant::now();
    let rep_rcm = ws_rcm.solve_pcg(&rcm_mat, &rcm_own, &rcm_nbr, &mut x_rcm_p, params);
    let ms_rcm = t_rcm.elapsed().as_secs_f64() * 1000.0;
    let mut x_rcm = vec![0.0_f64; nc];
    unpermute_solution(&x_rcm_p, &rcm_perm, &mut x_rcm);
    let mut r_buf = vec![0.0_f64; nc];
    mat.residual(&owners, &neighbors, &x_rcm, &mut r_buf);
    let rcm_res_orig = r_buf.iter().map(|v| v * v).sum::<f64>().sqrt();

    // Morton Z-order reordering
    let mut xs = Vec::with_capacity(nc);
    let mut ys = Vec::with_capacity(nc);
    for j in 0..ny {
        for i in 0..nx {
            xs.push((i as f64 + 0.5) / nx as f64);
            ys.push((j as f64 + 0.5) / ny as f64);
        }
    }
    let mor_perm = compute_morton_permutation(&xs, &ys);
    assert!(mor_perm.is_valid());
    let (mor_mat, mor_own, mor_nbr) = permute_ldu(&mat, &owners, &neighbors, &mor_perm);
    let (bw_mor, rms_mor) = matrix_bandwidth(nc, &mor_own, &mor_nbr);
    let mut ws_mor = LinearSolverWorkspace::new(nc, &mor_own, &mor_nbr);
    ws_mor.build_amg_mixed(&mor_mat, &mor_own, &mor_nbr);
    let mut x_mor_p = vec![0.0_f64; nc];
    let t_mor = Instant::now();
    let rep_mor = ws_mor.solve_pcg(&mor_mat, &mor_own, &mor_nbr, &mut x_mor_p, params);
    let ms_mor = t_mor.elapsed().as_secs_f64() * 1000.0;
    let mut x_mor = vec![0.0_f64; nc];
    unpermute_solution(&x_mor_p, &mor_perm, &mut x_mor);
    mat.residual(&owners, &neighbors, &x_mor, &mut r_buf);
    let mor_res_orig = r_buf.iter().map(|v| v * v).sum::<f64>().sqrt();

    let rss_mb = process_peak_rss_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0);
    println!(
        "P28_REORDER Nat(bw={bw_nat}, rms={rms_nat:.1}, it={}, ms={ms_nat:.2}) | RCM(bw={bw_rcm}, rms={rms_rcm:.1}, it={}, ms={ms_rcm:.2}, res={rcm_res_orig:.2e}) | Morton(bw={bw_mor}, rms={rms_mor:.1}, it={}, ms={ms_mor:.2}, res={mor_res_orig:.2e}) | PeakRSS={rss_mb:.1} MiB",
        rep_nat.iterations, rep_rcm.iterations, rep_mor.iterations
    );
    assert!(rep_nat.converged && rep_rcm.converged && rep_mor.converged);
    assert!(rcm_res_orig <= 1e-8 && mor_res_orig <= 1e-8);

    // Real physical VRAM query (removes 1 GB artificial cap on 4 GB GPUs while keeping OS margin)
    let hw = HardwareSnapshot::detect();
    println!(
        "P28_VRAM gpu='{}' total_vram={:.0} MB safe_usable={:.0} MB",
        hw.gpu_name,
        hw.total_vram_bytes as f64 / (1024.0 * 1024.0),
        hw.safe_vram_budget_bytes as f64 / (1024.0 * 1024.0)
    );
    if hw.gpu_available && hw.total_vram_bytes >= 3 * 1024 * 1024 * 1024 {
        assert!(
            hw.safe_vram_budget_bytes > 1024 * 1024 * 1024,
            "expected > 1 GiB usable VRAM on >= 3 GB GPU, got {}",
            hw.safe_vram_budget_bytes
        );
    }

    // Compressed binary VTU & lossless snapshot round-trip
    let tmp = std::env::temp_dir().join("ok_cfd_p28_io_test");
    let _ = std::fs::remove_dir_all(&tmp);
    let mesh = generate_rect_2d(32, 32, 1.0, 1.0).expect("rect mesh");
    let p_field: Vec<f64> = (0..mesh.n_cells).map(|i| (i as f64 * 0.01).sin()).collect();
    let ux: Vec<f64> = (0..mesh.n_cells)
        .map(|i| 1.0 - (i % 32) as f64 / 32.0)
        .collect();
    let uy = vec![0.0_f64; mesh.n_cells];
    let uz = vec![0.0_f64; mesh.n_cells];
    let fields = [
        CellField::Scalar {
            name: "p",
            values: &p_field,
        },
        CellField::Vector {
            name: "U",
            x: &ux,
            y: &uy,
            z: &uz,
        },
    ];
    let ascii_p = tmp.join("field_ascii.vtu");
    let comp_p = tmp.join("field_compressed.vtu");
    write_vtu(&mesh, &fields, &ascii_p).expect("write ascii vtu");
    write_vtu_binary_compressed(&mesh, &fields, &comp_p).expect("write compressed vtu");
    let ascii_sz = std::fs::metadata(&ascii_p).expect("ascii meta").len();
    let comp_sz = std::fs::metadata(&comp_p).expect("comp meta").len();
    let comp_xml = std::fs::read_to_string(&comp_p).expect("read compressed vtu");
    assert!(comp_xml.contains("vtkZLibDataCompressor"));
    assert!(comp_xml.contains(r#"format="binary""#));
    assert!(
        comp_sz * 2 < ascii_sz,
        "expected compressed VTU < 50% of ASCII ({comp_sz} vs {ascii_sz})"
    );

    let snap_p = tmp.join("restart.oksnap");
    let raw_payload: Vec<u8> = p_field.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (comp_snap_sz, codec_name) =
        save_compressed_snapshot(&raw_payload, CompressionCodec::ZstdOrFallback, &snap_p)
            .expect("save snapshot");
    let restored = load_compressed_snapshot(&snap_p).expect("load snapshot");
    assert_eq!(
        restored, raw_payload,
        "compressed snapshot round-trip mismatch"
    );
    let _ = std::fs::remove_dir_all(&tmp);

    println!(
        "P28_COMPRESSED_IO vtu_ascii={ascii_sz}B vtu_zlib={comp_sz}B ({:.1}% smaller) | snap_raw={}B snap_comp={comp_snap_sz}B codec='{codec_name}'",
        100.0 * (1.0 - comp_sz as f64 / ascii_sz as f64),
        raw_payload.len()
    );
}
