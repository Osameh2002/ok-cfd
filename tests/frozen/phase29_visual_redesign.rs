//! Phase 29 (`v1.2.0` — Flagship Visual Redesign, Full-Canvas Landing Page, Pixel-Faithful
//! `OK` Brand Emblem, Non-Overlapping Viewport Toolbar, Single Unified Bottom Dock, Deep
//! Slate-Navy / Blueprint Themes, Modern Pill Charts & 10 Harmonized Showcase PNGs):
//!
//! 1. Mathematical proof that `Mesh Preview` and `100%` zoom NEVER overlap at `1280×720` or
//!    `1366×768` (with a `280px` fixed left sidebar), plus proof that `console_dock` renders
//!    strictly ONE unified tab bar with ZERO duplicate second-row tab labels.
//! 2. Full headless rendering of the redesigned full-canvas `Welcome` landing page, vector
//!    `OK CFD` emblem (`16/28/56px`), all `38` unified icons, 3-zone top `Ribbon`, active-rail
//!    `OutlineTree`, slim `StatusBar`, `About`, modern pill `Charts`, floating `Colorbar` &
//!    CAD `HUD`, and `3D View` across both `CadDark` and `EngineeringLight` (`>= 7:1` contrast),
//!    plus single-pass `fa_bidi` shaping and `app.rs <= 84,479` bytes.
//! 3. Unified `v1.2.0` URLs & metadata across `ok-core`, `ok-gui`, `ok-cli`, `README.md`,
//!    `CITATION.cff`, `ok-cfd.rc`, and academic docs; zero `v0.9.6-beta`; zero `http://`/`https://`
//!    or `xmlns` in offline HTML handbooks; and all 10 `1280×720` showcase PNGs verified.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn collect_shape_texts(shapes: &[ok_gui::egui::epaint::ClippedShape], out: &mut Vec<String>) {
    fn walk(shape: &ok_gui::egui::epaint::Shape, out: &mut Vec<String>) {
        match shape {
            ok_gui::egui::epaint::Shape::Text(ts) => {
                out.push(ts.galley.text().to_owned());
            }
            ok_gui::egui::epaint::Shape::Vec(v) => {
                for s in v {
                    walk(s, out);
                }
            }
            _ => {}
        }
    }
    for cs in shapes {
        walk(&cs.shape, out);
    }
}

fn make_sample_snapshot() -> ok_gui::viewport::FieldSnapshot {
    let mesh = ok_mesh::generate_rect_2d(16, 12, 1.0, 0.25).expect("rect mesh");
    let nc = mesh.n_cells;
    let ux: Vec<f64> = (0..nc)
        .map(|i| 0.4 + 0.6 * (i as f64 / nc as f64))
        .collect();
    let uy = vec![0.02_f64; nc];
    let p: Vec<f64> = (0..nc).map(|i| 1.0 - (i as f64 / nc as f64)).collect();
    let mut u_mag = Vec::with_capacity(nc);
    for i in 0..nc {
        u_mag.push(ux[i].hypot(uy[i]));
    }
    let t: Vec<f64> = (0..nc)
        .map(|i| 300.0 + 25.0 * (i as f64 / nc as f64))
        .collect();
    ok_gui::viewport::FieldSnapshot::from_solution(
        "Phase29 Test Snapshot".to_owned(),
        mesh,
        ux,
        uy,
        u_mag,
        p,
        Some(t),
    )
}

#[test]
fn phase29_viewport_no_overlap_and_single_dock_tab_bar() {
    use ok_gui::egui;
    use ok_gui::i18n::Lang;
    use ok_gui::ui::{
        draw_console_dock, draw_interactive_viewport, ConsoleDockTab, ConsoleLevel, ConsoleLog,
        Palette, ThemeMode, ViewportState,
    };
    use ok_io::XyCurve;
    use ok_solver::SolveProgress;

    let snap = make_sample_snapshot();
    let pal = Palette::for_mode(ThemeMode::CadDark);

    // 1. Verify ZERO overlap between `Mesh Preview` and `100%` zoom across compact & standard
    //    resolutions (1280x720 and 1366x768) with a 280px fixed LEFT sidebar consuming width.
    for (w, h) in [(1280.0_f32, 720.0_f32), (1366.0_f32, 768.0_f32)] {
        for lang in [Lang::En, Lang::Fa] {
            let ctx = egui::Context::default();
            let mut vp = ViewportState {
                is_preview_only: true,
                ..ViewportState::default()
            };
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(w, h),
                )),
                ..Default::default()
            };
            // Run 2 frames so egui layout converges completely
            for _ in 0..2 {
                let _ = ctx.run(raw.clone(), |ctx| {
                    egui::SidePanel::left("p29_left_sidebar")
                        .exact_width(280.0)
                        .show(ctx, |ui| {
                            ui.label("Sidebar");
                        });
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let _ = draw_interactive_viewport(
                            ctx,
                            ui,
                            lang,
                            &pal,
                            &mut vp,
                            Some(&snap),
                            false,
                            0,
                            500,
                        );
                    });
                });
            }
            let r_zoom: egui::Rect = ctx
                .data(|d| d.get_temp(egui::Id::new("ok_vp_rect_zoom_pct")))
                .expect("zoom pct rect recorded");
            let r_prev: egui::Rect = ctx
                .data(|d| d.get_temp(egui::Id::new("ok_vp_rect_mesh_preview")))
                .expect("mesh preview rect recorded");
            let r_central: egui::Rect = ctx
                .data(|d| d.get_temp(egui::Id::new("ok_central_canvas_rect")))
                .expect("central canvas rect recorded");

            println!(
                "P29_VIEWPORT_TOOLBAR {w:.0}x{h:.0} {lang:?} | preview={:?} | zoom={:?} | gap={:.1}px",
                r_prev,
                r_zoom,
                r_zoom.left() - r_prev.right()
            );
            assert!(r_zoom.width() > 10.0 && r_prev.width() > 20.0);
            assert!(
                !r_prev.intersects(r_zoom),
                "Mesh Preview overlapped zoom % at {w}x{h} ({lang:?}): prev={r_prev:?} zoom={r_zoom:?}"
            );
            assert!(
                r_prev.right() <= r_zoom.left() + 0.5,
                "Expected Mesh Preview strictly left of zoom %: prev={r_prev:?} zoom={r_zoom:?}"
            );
            assert!(r_central.width() >= 900.0 && r_central.height() >= 600.0);
        }
    }

    // 2. Verify console_dock renders strictly ONE unified tab bar (ZERO duplicate second tab row!)
    let history = vec![
        SolveProgress {
            iter: 1,
            res_u: 1e-1,
            res_v: 1e-1,
            res_w: 0.0,
            res_p: 1e-1,
            res_t: 0.0,
            mass_imbalance: 1e-2,
        },
        SolveProgress {
            iter: 20,
            res_u: 1e-5,
            res_v: 1e-5,
            res_w: 0.0,
            res_p: 1e-4,
            res_t: 0.0,
            mass_imbalance: 1e-6,
        },
    ];
    let xy_curves = vec![XyCurve {
        kind: ok_io::XyPlotKind::VelocityUY,
        id: "u_centerline",
        title_en: "Centerline u(y)",
        title_fa: "پروفیل سرعت u(y)",
        x_label: "y [m]",
        y_label: "u [m/s]",
        points: vec![[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]],
    }];
    let mut console = ConsoleLog::with_capacity(64);
    console.push_with_time("12:00:00", ConsoleLevel::Info, "Phase 29 dock check");

    for tab in [
        ConsoleDockTab::Residuals,
        ConsoleDockTab::XyPolar,
        ConsoleDockTab::Console,
    ] {
        let ctx = egui::Context::default();
        let mut active_tab = tab;
        let mut selected_xy = "u_centerline".to_owned();
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1000.0, 260.0),
            )),
            ..Default::default()
        };
        let out = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                draw_console_dock(
                    ctx,
                    ui,
                    Lang::En,
                    &pal,
                    &mut active_tab,
                    &history,
                    &xy_curves,
                    &mut selected_xy,
                    &mut console,
                );
            });
        });
        let mut texts = Vec::new();
        collect_shape_texts(&out.shapes, &mut texts);
        assert!(
            texts.iter().any(|t| t == "Convergence"),
            "missing unified Convergence tab for {tab:?}"
        );
        assert!(
            texts.iter().any(|t| t == "XY & V&V Plots"),
            "missing unified XY & V&V Plots tab for {tab:?}"
        );
        assert!(
            !texts.iter().any(|t| t.contains("Live Convergence (log10)")),
            "DUPLICATE second-row 'Live Convergence (log10)' tab detected in {tab:?}!"
        );
        assert!(
            !texts.iter().any(|t| t == "XY Plots"),
            "DUPLICATE second-row 'XY Plots' tab detected in {tab:?}!"
        );
    }
    println!("P29_VIEWPORT_AND_SINGLE_DOCK=PASS");
}

#[test]
fn phase29_landing_canvas_logo_icons_themes_charts_and_bidi() {
    use ok_gui::colormaps::ColormapKind;
    use ok_gui::egui;
    use ok_gui::fa_bidi;
    use ok_gui::i18n::Lang;
    use ok_gui::ui::{
        about_raw_fa_labels, apply_theme, console_dock_raw_fa_labels, contrast_ratio,
        draw_about_modal, draw_convergence_canvas, draw_multi_xy_canvas, draw_outline_tree,
        draw_ribbon, draw_status_bar, draw_view3d_canvas, draw_welcome_overlay,
        draw_xy_plot_canvas, outline_raw_fa_labels, paint_icon_themed, paint_ok_brand_logo,
        ribbon_raw_fa_labels, status_bar_raw_fa_labels, task_page_raw_fa_labels,
        view3d_raw_fa_labels, welcome_raw_fa_labels, IconFamily, IconKind, MultiChartSeries,
        OutlineTreeState, Palette, RibbonState, RibbonTab, StatusBarInput, ThemeMode, View3dState,
        WELCOME_CARDS,
    };
    use ok_gui::viewport::{paint_cad_overlay, paint_colorbar_with_cmap, FieldKind, ViewTransform};
    use ok_gui::worker::{BackendChoice, CaseChoice, PrecondChoice};
    use ok_io::XyCurve;
    use ok_mesh::CoordinateSystem;
    use ok_solver::SolveProgress;

    assert_eq!(WELCOME_CARDS.len(), 6);
    assert!(IconKind::ALL.len() >= 38);
    let fams: std::collections::HashSet<IconFamily> =
        IconKind::ALL.iter().map(|k| k.family()).collect();
    assert_eq!(fams.len(), 7);

    // 1. WCAG >= 7:1 contrast across every primary surface in both CadDark & EngineeringLight
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let c_panel = contrast_ratio(pal.text_primary, pal.panel_bg);
        let c_card = contrast_ratio(pal.text_primary, pal.card_bg);
        let c_canvas = contrast_ratio(pal.text_primary, pal.canvas_bg);
        let c_ribbon = contrast_ratio(pal.text_primary, pal.ribbon_bg);
        let c_status = contrast_ratio(pal.text_primary, pal.status_bar_bg);
        println!(
            "P29_CONTRAST {:?} panel={c_panel:.2} card={c_card:.2} canvas={c_canvas:.2} ribbon={c_ribbon:.2} status={c_status:.2}",
            mode
        );
        assert!(c_panel >= 7.0);
        assert!(c_card >= 7.0);
        assert!(c_canvas >= 7.0);
        assert!(c_ribbon >= 7.0);
        assert!(c_status >= 7.0);
    }

    // 2. Full headless render pass across BOTH themes exercising every redesigned module
    let snap = make_sample_snapshot();
    let history = vec![
        SolveProgress {
            iter: 1,
            res_u: 1e-1,
            res_v: 1e-1,
            res_w: 0.0,
            res_p: 1e-1,
            res_t: 0.0,
            mass_imbalance: 5e-3,
        },
        SolveProgress {
            iter: 30,
            res_u: 2e-6,
            res_v: 1e-6,
            res_w: 0.0,
            res_p: 5e-6,
            res_t: 0.0,
            mass_imbalance: 4e-8,
        },
    ];
    let xy_curves = vec![XyCurve {
        kind: ok_io::XyPlotKind::VelocityUY,
        id: "u_prof",
        title_en: "Velocity Profile u(y)",
        title_fa: "پروفیل سرعت u(y)",
        x_label: "y [m]",
        y_label: "u [m/s]",
        points: vec![[0.0, 0.0], [0.5, 1.5], [1.0, 0.0]],
    }];

    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let ctx = egui::Context::default();
        apply_theme(&ctx, mode);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1366.0, 768.0),
            )),
            ..Default::default()
        };

        let mut tab = RibbonTab::Geometry;
        let mut case_choice = CaseChoice::Poiseuille2D;
        let mut coord = CoordinateSystem::Planar2D;
        let mut geo_open = false;
        let mut grid_n = 16_usize;
        let mut param_val = 100.0_f64;
        let mut backend = BackendChoice::Auto;
        let mut precond = PrecondChoice::Amg;
        let mut max_threads = 6_usize;
        let mut max_iters = 500_usize;
        let mut tol_exp = -6.0_f64;
        let mut adv_open = false;
        let mut field_kind = FieldKind::VelocityMag;
        let mut show_vec = true;
        let mut show_wire = false;
        let mut smooth = true;
        let mut stretch = false;
        let mut stretch_beta = 0.0_f64;
        let mut vortex_re = 100.0_f64;
        let mut vortex_dt = 0.01_f64;
        let mut vortex_steps = 100_usize;
        let mut outline = OutlineTreeState::default();
        let mut about_open = true;
        let mut welcome_open = true;
        let mut v3d = View3dState::default();
        let patch_names: Vec<String> = snap.mesh.patches.iter().map(|p| p.name.clone()).collect();

        let out = ctx.run(raw, |ctx| {
            ctx.data_mut(|d| {
                d.insert_temp(
                    egui::Id::new("ok_central_canvas_rect"),
                    egui::Rect::from_min_max(
                        egui::Pos2::new(280.0, 44.0),
                        egui::Pos2::new(1366.0, 740.0),
                    ),
                );
            });
            let mut rstate = RibbonState {
                lang: Lang::En,
                theme: mode,
                release_label: ok_gui::app::RELEASE_LABEL,
                active_tab: &mut tab,
                case_choice: &mut case_choice,
                coord_system: &mut coord,
                geo_builder_open: &mut geo_open,
                grid_n: &mut grid_n,
                param_val: &mut param_val,
                backend_choice: &mut backend,
                precond_choice: &mut precond,
                max_threads: &mut max_threads,
                logical_cpus: 12,
                max_iterations: &mut max_iters,
                residual_tol_exp: &mut tol_exp,
                advanced_open: &mut adv_open,
                running: false,
                gci_running: false,
                has_snapshot: true,
                has_temperature: true,
                field_kind: &mut field_kind,
                show_vectors: &mut show_vec,
                show_wireframe: &mut show_wire,
                smooth_contour: &mut smooth,
                convergence_tab_active: true,
                vv_open: false,
                labs_open: false,
                sweep_open: false,
                airfoil_open: false,
                ai_open: false,
                is_dirty: false,
                transient_selected: false,
                selected_patch: None,
                mesh_cells: Some(192),
                mesh_quality: None,
                mesh_non_orth_deg: Some(0.0),
                mesh_skewness: Some(0.0),
                mesh_quality_summary: None,
                use_wall_stretch: &mut stretch,
                mesh_stretch_beta: &mut stretch_beta,
                vortex_re: &mut vortex_re,
                vortex_dt: &mut vortex_dt,
                vortex_steps: &mut vortex_steps,
                live_iter_label: "iter 30 / 500",
            };
            let _ = draw_ribbon(ctx, &mut rstate);
            draw_status_bar(
                ctx,
                Lang::Fa,
                &pal,
                &StatusBarInput {
                    status_text: "Ready",
                    running: false,
                    progress_frac: 0.0,
                    probe: None,
                    cursor_world: Some((0.25, 0.10)),
                    n_cells: Some(1664),
                    backend_label: "CPU AMG",
                    verification: "Verified",
                    validation: "Validated",
                    is_preview_only: false,
                },
            );
            egui::SidePanel::left("p29_outline")
                .exact_width(276.0)
                .show(ctx, |ui| {
                    let _ = draw_outline_tree(
                        ui,
                        Lang::En,
                        &pal,
                        &mut outline,
                        &[],
                        &patch_names,
                        None,
                    );
                });
            egui::CentralPanel::default().show(ctx, |ui| {
                // Logo at 16, 28, 56 px + all 38 icons
                ui.horizontal(|ui| {
                    for sz in [16.0_f32, 28.0, 56.0] {
                        let r = ui
                            .allocate_exact_size(egui::Vec2::splat(sz), egui::Sense::hover())
                            .0;
                        paint_ok_brand_logo(ui.painter(), r, mode);
                    }
                    for kind in IconKind::ALL {
                        let r = ui
                            .allocate_exact_size(egui::Vec2::splat(18.0), egui::Sense::hover())
                            .0;
                        paint_icon_themed(ui.painter(), r, kind, &pal, true);
                    }
                });
                // Colorbar + CAD overlay
                let (hud_r, _) =
                    ui.allocate_exact_size(egui::Vec2::new(420.0, 140.0), egui::Sense::hover());
                let tr = ViewTransform::fit_domain(hud_r, 0.0, 1.0, 0.0, 0.25, 0.08);
                paint_cad_overlay(ui.painter(), hud_r, &tr, &pal);
                paint_colorbar_with_cmap(
                    ui.painter(),
                    egui::Rect::from_min_size(
                        egui::Pos2::new(hud_r.right() - 78.0, hud_r.top() + 10.0),
                        egui::Vec2::new(14.0, 110.0),
                    ),
                    0.0,
                    1.0,
                    "|u| [m/s]",
                    &pal,
                    false,
                    ColormapKind::Turbo,
                );
                // Modern charts
                draw_convergence_canvas(ui, &pal, &history);
                draw_xy_plot_canvas(ui, Lang::En, &pal, &xy_curves, "u_prof");
                let pts = [[1.0, 0.45], [2.0, 0.30], [4.0, 0.22]];
                draw_multi_xy_canvas(
                    ui,
                    &pal,
                    "Pareto",
                    "W_pump [mW/m]",
                    "R_th [K/W]",
                    &[MultiChartSeries {
                        id: "p29_pareto",
                        label: "Al vs Cu",
                        color: pal.series_xy,
                        points: &pts,
                        scatter_only: false,
                    }],
                );
                // 3D canvas
                draw_view3d_canvas(ui, Lang::En, &pal, &mut v3d, Some(&snap));
            });
            let _ = draw_welcome_overlay(ctx, Lang::En, &pal, &mut welcome_open);
            draw_about_modal(ctx, Lang::Fa, &pal, &mut about_open, "v1.2.0");
        });

        println!("P29_HEADLESS_RENDER {:?} shapes={}", mode, out.shapes.len());
        assert!(
            out.shapes.len() > 250,
            "expected rich redesigned UI geometry for {mode:?}, got {}",
            out.shapes.len()
        );
    }

    // 3. Single-pass Persian BiDi shaping check across all redesigned panels + app.rs ceiling
    for lbl in welcome_raw_fa_labels()
        .into_iter()
        .chain(outline_raw_fa_labels())
        .chain(status_bar_raw_fa_labels())
        .chain(console_dock_raw_fa_labels())
        .chain(about_raw_fa_labels())
        .chain(task_page_raw_fa_labels())
        .chain(ribbon_raw_fa_labels())
        .chain(view3d_raw_fa_labels())
    {
        let shaped = fa_bidi::shape_rtl(lbl);
        assert!(!shaped.is_empty(), "empty shaped Persian label: {lbl}");
        assert!(
            !shaped.contains('\u{200C}'),
            "raw ZWNJ leaked in shaped Persian label: {lbl}"
        );
    }
    let cells_512 = ok_gui::ui::status_bar::format_cell_count_label(Lang::Fa, 512);
    let cells_1664 = ok_gui::ui::status_bar::format_cell_count_label(Lang::Fa, 1664);
    assert!(cells_512.contains("512") && cells_1664.contains("1664"));

    let app_bytes = std::fs::metadata(repo_root().join("crates/ok-gui/src/app.rs"))
        .expect("app.rs metadata")
        .len();
    println!("P29_APP_RS_BYTES={app_bytes} (ceiling=84479)");
    assert!(
        app_bytes <= 84_479,
        "app.rs exceeded Phase 29 ceiling: {app_bytes} > 84479"
    );
}

#[test]
fn phase29_v120_urls_offline_html_branding_and_10_showcase_pngs() {
    let root = repo_root();

    // 1. Unified v1.2.0 metadata & URLs (preserving Phase 28 LATEST_RELEASE_TAG = v1.1.0)
    assert_eq!(ok_core::REPO_URL, "https://github.com/Osameh2002/ok-cfd");
    assert_eq!(ok_core::CURRENT_RELEASE_TAG, "v1.2.0");
    assert_eq!(
        ok_core::CURRENT_RELEASE_URL,
        "https://github.com/Osameh2002/ok-cfd/releases/tag/v1.2.0"
    );
    assert_eq!(ok_core::AUTHOR_CREDIT, "Design by Osameh Karimi");
    assert_eq!(ok_gui::app::RELEASE_LABEL, "v1.2.0");

    // 2. Audit README.md (size, zero buzzwords, unified v1.2.0 URL)
    let readme = std::fs::read_to_string(root.join("README.md")).expect("read README.md");
    let readme_bytes = readme.len();
    println!("P29_README_BYTES={readme_bytes}");
    assert!(
        (8_000..=16_000).contains(&readme_bytes),
        "README.md size {readme_bytes} out of [8000, 16000]"
    );
    let lower = readme.to_ascii_lowercase();
    for buzz in [
        "revolutionary",
        "groundbreaking",
        "world-class",
        "enterprise-grade",
        "cutting-edge",
        "blazing-fast",
        "game-changing",
        "next-generation",
    ] {
        assert!(
            !lower.contains(buzz),
            "marketing buzzword '{buzz}' in README.md"
        );
    }

    // 3. Audit all public metadata & academic docs for unified v1.2.0 URL & zero stale tags
    for rel in [
        "README.md",
        "CITATION.cff",
        "docs/PROFESSOR_BRIEF_FA.md",
        "docs/PROFESSOR_BRIEF_EN.md",
        "docs/OUTREACH_TEMPLATE_FA.md",
    ] {
        let txt = std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed reading {rel}: {e}"));
        assert!(!txt.contains("v0.9.6-beta"), "stale v0.9.6-beta in {rel}");
        assert!(
            txt.contains(ok_core::CURRENT_RELEASE_URL),
            "missing v1.2.0 release URL in {rel}"
        );
        assert!(
            txt.contains(ok_core::REPO_URL),
            "missing canonical REPO_URL in {rel}"
        );
    }
    let outreach = std::fs::read_to_string(root.join("docs/OUTREACH_TEMPLATE_FA.md"))
        .expect("read OUTREACH_TEMPLATE_FA.md");
    assert!(
        !outreach.contains('[') && !outreach.contains(']'),
        "bracket placeholder leaked in OUTREACH_TEMPLATE_FA.md"
    );

    let rc = std::fs::read_to_string(root.join("crates/ok-cli/ok-cfd.rc")).expect("read ok-cfd.rc");
    assert!(rc.contains("PRODUCTVERSION 1,2,0,0") && rc.contains("\"v1.2.0\\0\""));

    // 4. Offline HTML handbooks: ZERO http:// / https:// / xmlns on all 4 handbooks,
    //    and Osameh Karimi credit verified on the extended handbooks & metadata.
    for rel in [
        "examples/lab_manual/lab_handbook_fa.html",
        "examples/lab_manual/lab_handbook_en.html",
        "examples/extended_labs/extended_handbook_fa.html",
        "examples/extended_labs/extended_handbook_en.html",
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
        if rel.contains("extended_handbook") {
            assert!(
                html.contains("Osameh Karimi"),
                "missing Osameh Karimi credit in offline HTML {rel}"
            );
        }
    }

    // 5. All 10 showcase PNGs valid 1280x720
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
        let bytes = std::fs::read(root.join("assets/showcase").join(fname))
            .unwrap_or_else(|e| panic!("missing PNG {fname}: {e}"));
        let (w, h) = ok_io::inspect_png_header(&bytes).expect("valid PNG header");
        assert_eq!((w, h), (1280, 720), "wrong dimensions for {fname}");
        assert!(bytes.len() > 10_000, "unexpectedly small PNG {fname}");
    }
    println!("P29_V120_URLS_HTML_AND_10_PNGS=PASS");
}
