//! Phase 23 (`v1.0.0-rc6`) regression contract:
//! 1. Clean-Room Fluent-style `OutlineTree` (`Setup / Solution / Results`), 1:1 mapping to
//!    `TaskPageKind`, and preserved `ModelTree` deterministic status integration.
//! 2. Multi-color Clean-Room vector icon library (`>= 24` icons, `>= 4` distinct semantic color
//!    families) rendered headlessly on `egui::Context` in BOTH `CAD Dark` and `Engineering Light`.
//! 3. `ConsoleDock` bounded ring buffer (`MAX_CONSOLE_LINES` cap, newest entries retained, clear)
//!    and `Welcome` overlay (`6` valid quick-start cards rendered headlessly in both themes).
//! 4. Concise, human `README.md` (`8,000 <= bytes <= 16,000`), zero hype buzzwords, valid links
//!    to `docs/VALIDATION.md` & `docs/ARCHITECTURE.md`, and honest caveats preserved.
//! 5. Single-pass `fa_bidi` shaping on all new Persian labels (`مرورگر مدل`, `صفحه وظیفه`,
//!    `کنسول`, `شروع سریع`, `روش‌های حل`, `گزارش‌ها`) and `app.rs <= 94,828` bytes ceiling.

use std::collections::HashSet;
use std::path::PathBuf;

use ok_gui::egui::{self, Pos2, RawInput, Rect, Vec2};
use ok_gui::fa_bidi;
use ok_gui::i18n::Lang;
use ok_gui::ui::{
    branch_status, compute_model_tree_nodes, console_dock_raw_fa_labels, draw_console_dock,
    draw_outline_tree, draw_welcome_overlay, outline_raw_fa_labels, paint_icon_themed,
    paint_ok_brand_logo, task_page_raw_fa_labels, welcome_raw_fa_labels, ConsoleDockTab,
    ConsoleLevel, ConsoleLog, IconFamily, IconKind, ModelTreeStatusInput, NodeStatus,
    OutlineBranch, OutlineNodeKind, OutlineTreeState, Palette, RibbonTab, TaskPageKind, ThemeMode,
    MAX_CONSOLE_LINES, WELCOME_CARDS,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase23_outline_tree_mapping_and_model_tree_statuses() {
    assert_eq!(OutlineBranch::ALL.len(), 3);
    assert_eq!(OutlineBranch::Setup.raw_en(), "Setup");
    assert_eq!(OutlineBranch::Solution.raw_en(), "Solution");
    assert_eq!(OutlineBranch::Results.raw_en(), "Results");

    let mut total_nodes = 0_usize;
    let mut seen_pages = HashSet::new();
    for branch in OutlineBranch::ALL {
        for &node in branch.nodes() {
            assert_eq!(node.branch(), branch);
            let page = node.task_page();
            assert!(
                seen_pages.insert(page),
                "duplicate TaskPageKind mapped from {node:?}"
            );
            total_nodes += 1;
        }
    }
    assert_eq!(total_nodes, OutlineNodeKind::ALL.len());
    assert_eq!(seen_pages.len(), 11);
    assert!(seen_pages.contains(&TaskPageKind::MethodsControls));
    assert!(seen_pages.contains(&TaskPageKind::ReportsExport));

    // Propagate Warning from ModelTree Mesh node -> MeshQuality -> Setup branch.
    let warned = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "BFS",
        mesh_cells: Some(2000),
        mesh_max_non_orth_deg: Some(72.0),
        fluid_summary: "air",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: false,
        outcome: None,
        active_tab: RibbonTab::Mesh,
    });
    assert_eq!(warned.len(), 6);
    assert_eq!(
        OutlineNodeKind::MeshQuality.status_from_model_tree(&warned),
        NodeStatus::Warning
    );
    assert_eq!(
        branch_status(OutlineBranch::Setup, &warned),
        NodeStatus::Warning
    );
    assert_eq!(
        OutlineNodeKind::General.status_from_model_tree(&warned),
        NodeStatus::Ready
    );
    assert_eq!(
        OutlineNodeKind::Graphics.status_from_model_tree(&warned),
        NodeStatus::NotRun
    );
}

#[test]
fn phase23_color_vector_icons_dual_themes_headless() {
    assert!(
        IconKind::ALL.len() >= 24,
        "expected >= 24 vector icons, got {}",
        IconKind::ALL.len()
    );
    let families: HashSet<IconFamily> = IconKind::ALL.iter().map(|k| k.family()).collect();
    assert!(
        families.len() >= 4,
        "expected >= 4 semantic color families, got {}",
        families.len()
    );

    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let distinct_primary: HashSet<[u8; 3]> = families
            .iter()
            .map(|f| {
                let (c, _, _) = f.colors(mode);
                [c.r(), c.g(), c.b()]
            })
            .collect();
        assert!(
            distinct_primary.len() >= 4,
            "expected >= 4 distinct primary RGB colors in {mode:?}"
        );

        let ctx = egui::Context::default();
        let raw_in = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 720.0))),
            ..Default::default()
        };
        let out = ctx.run(raw_in, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let lr = ui
                    .allocate_exact_size(Vec2::splat(32.0), egui::Sense::hover())
                    .0;
                paint_ok_brand_logo(ui.painter(), lr, mode);
                ui.horizontal_wrapped(|ui| {
                    for kind in IconKind::ALL {
                        let r = ui
                            .allocate_exact_size(Vec2::splat(24.0), egui::Sense::hover())
                            .0;
                        paint_icon_themed(ui.painter(), r, kind, &pal, true);
                    }
                });
            });
        });
        assert!(
            out.shapes.len() > IconKind::ALL.len(),
            "expected multi-layered vector icon shapes in {mode:?}, got {}",
            out.shapes.len()
        );
    }
    println!(
        "PHASE23_ICONS=PASS (count={}, families={})",
        IconKind::ALL.len(),
        families.len()
    );
}

#[test]
fn phase23_console_dock_bounded_and_welcome_six_cards() {
    // 1. Bounded console buffer prevents unbounded memory growth.
    let mut log = ConsoleLog::with_capacity(MAX_CONSOLE_LINES);
    for i in 0..(MAX_CONSOLE_LINES * 3) {
        log.push_with_time("12:00:00", ConsoleLevel::Info, format!("line {i}"));
    }
    assert_eq!(log.len(), MAX_CONSOLE_LINES);
    let last_msg = log.entries().back().expect("last entry").message.as_str();
    assert_eq!(last_msg, format!("line {}", MAX_CONSOLE_LINES * 3 - 1));
    let first_msg = log.entries().front().expect("first entry").message.as_str();
    assert_eq!(first_msg, format!("line {}", MAX_CONSOLE_LINES * 2));
    assert!(log.format_plain().contains("[12:00:00] [INFO]"));
    log.clear();
    assert!(log.is_empty());

    // 2. Welcome overlay has exactly 6 unique cards mapped to valid presets.
    assert_eq!(WELCOME_CARDS.len(), 6);
    let presets: HashSet<_> = WELCOME_CARDS.iter().map(|c| c.preset).collect();
    assert_eq!(presets.len(), 6);

    // 3. Headless render of OutlineTree + ConsoleDock + Welcome in both themes.
    let model_nodes = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "Poiseuille",
        mesh_cells: Some(200),
        mesh_max_non_orth_deg: Some(0.0),
        fluid_summary: "rho=1",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: false,
        outcome: None,
        active_tab: RibbonTab::Geometry,
    });
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let ctx = egui::Context::default();
        let mut outline = OutlineTreeState::default();
        let mut dock_tab = ConsoleDockTab::Console;
        let mut sel_xy = String::new();
        let mut welcome_open = true;
        let mut console = ConsoleLog::default();
        console.push_with_time("09:15:00", ConsoleLevel::Solver, "Started Poiseuille 2D");
        let raw_in = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0))),
            ..Default::default()
        };
        let out = ctx.run(raw_in, |ctx| {
            egui::SidePanel::left("p23_left")
                .exact_width(304.0)
                .show(ctx, |ui| {
                    let _ = draw_outline_tree(
                        ui,
                        Lang::En,
                        &pal,
                        &mut outline,
                        &model_nodes,
                        &[],
                        None,
                    );
                });
            egui::CentralPanel::default().show(ctx, |ui| {
                draw_console_dock(
                    ctx,
                    ui,
                    Lang::En,
                    &pal,
                    &mut dock_tab,
                    &[],
                    &[],
                    &mut sel_xy,
                    &mut console,
                );
            });
            let _ = draw_welcome_overlay(ctx, Lang::En, &pal, &mut welcome_open);
        });
        assert!(!out.shapes.is_empty());
    }
}

#[test]
fn phase23_readme_size_tone_links_and_validation_honesty() {
    let root = repo_root();
    let readme_path = root.join("README.md");
    let readme_bytes = std::fs::metadata(&readme_path).expect("stat README").len();
    println!("PHASE23_README_BYTES={readme_bytes} (target 8000..=16000)");
    assert!(
        (8_000..=16_000).contains(&readme_bytes),
        "README.md size {readme_bytes} outside 8,000..=16,000 bytes"
    );
    let readme = std::fs::read_to_string(&readme_path).expect("read README");
    let lower = readme.to_ascii_lowercase();
    for banned in [
        "revolutionary",
        "cutting-edge",
        "seamlessly",
        "game-changing",
        "holistic",
        "empower",
        "robust ecosystem",
        "next-generation",
    ] {
        assert!(
            !lower.contains(banned),
            "README.md contains banned hype phrase '{banned}'"
        );
    }
    assert!(readme.contains("docs/VALIDATION.md"));
    assert!(readme.contains("docs/ARCHITECTURE.md"));

    let val_path = root.join("docs/VALIDATION.md");
    let arch_path = root.join("docs/ARCHITECTURE.md");
    assert!(val_path.is_file(), "missing docs/VALIDATION.md");
    assert!(arch_path.is_file(), "missing docs/ARCHITECTURE.md");

    let val = std::fs::read_to_string(&val_path).expect("read VALIDATION.md");
    for required in [
        "OutOfTolerance",
        "PENDING_PRIMARY_SOURCE",
        "BLOCKED",
        "0.2500",
        "1.44e-3",
        "mock-tested",
    ] {
        assert!(
            val.to_ascii_lowercase()
                .contains(&required.to_ascii_lowercase()),
            "docs/VALIDATION.md missing honest marker '{required}'"
        );
    }
    println!("PHASE23_DOCS=PASS (readme={readme_bytes} B)");
}

#[test]
fn phase23_fa_bidi_labels_and_app_rs_ceiling() {
    let required = [
        "مرورگر مدل",
        "صفحه وظیفه",
        "کنسول",
        "شروع سریع",
        "روش‌های حل",
        "گزارش‌ها",
    ];
    let mut all = Vec::new();
    all.extend(outline_raw_fa_labels());
    all.extend(task_page_raw_fa_labels());
    all.extend(console_dock_raw_fa_labels());
    all.extend(welcome_raw_fa_labels());

    for req in required {
        assert!(all.contains(&req), "missing Persian label '{req}'");
    }
    for raw in all {
        let once = fa_bidi::shape_rtl(raw);
        let twice = fa_bidi::shape_rtl(&once);
        assert!(!once.is_empty());
        assert_ne!(once, raw, "label was not shaped: {raw}");
        assert_ne!(once, twice, "double-shaping indistinguishable for '{raw}'");
        assert!(!once.contains('\u{200C}'), "ZWNJ leaked in '{raw}'");
        assert!(!once.contains('\u{0654}'), "hamza leaked in '{raw}'");
        assert!(!once.contains('\u{FFFD}'), "replacement char in '{raw}'");
    }

    let app_bytes = std::fs::metadata(repo_root().join("crates/ok-gui/src/app.rs"))
        .expect("stat app.rs")
        .len();
    println!("PHASE23_APP_RS_BYTES={app_bytes} (ceiling=94828)");
    assert!(
        app_bytes <= 94_828,
        "app.rs exceeded Phase 23 ceiling of 94,828 bytes (got {app_bytes})"
    );
}
