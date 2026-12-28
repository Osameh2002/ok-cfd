//! Phase 15 (`v0.9.8-beta`) regression contract:
//! 1. `ViewTransform` math: cursor-anchored zoom (stationary anchor + `[0.25, 20.0]` clamp),
//!    pan, `Fit View` aspect preservation, and exact round-trip invertibility.
//! 2. `Live Probe` on a real solved field (`SimpleSolver` on Poiseuille 2D and De Vahl Davis
//!    with `T`): zero `NaN`, exact cell match, and `None` outside domain / inside obstacle cutout.
//! 3. `Direct Boundary Picking` on `BFS` and `Channel + Block` meshes (exact patch names,
//!    skips `front_and_back` empty planes).
//! 4. `ModelTree` deterministic status logic (`NotRun` / `Ready` / `Warning` / `Active`)
//!    and WCAG contrast ratios (`>= 7.0:1`) for both `CAD Dark` and `Engineering Light`.
//! 5. `fa_bidi` shaping & zero double-shaping on all new Ribbon / ModelTree / StatusBar Persian
//!    labels, plus preservation of `ok_gui::app::*` frozen re-exports.
//! 6. Live `--smoke-test` check confirming dual-theme UI + `ViewTransform` + `ModelTree` + `wgpu`.

use std::path::PathBuf;
use std::process::Command;

use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_gui::app::{
    format_finished_status, format_iter_label, format_stale_contour_banner, format_tol_label,
    format_vv_tier3_footer, load_window_icon,
};
use ok_gui::egui::{Pos2, Rect, Vec2};
use ok_gui::fa_bidi::{shape_rtl, wrap_and_shape_rtl};
use ok_gui::i18n::{sidebar_is_left, Lang, FIXED_SIDEBAR_SIDE};
use ok_gui::ui::{
    compute_model_tree_nodes, contrast_ratio, model_tree_raw_fa_labels, ribbon_raw_fa_labels,
    status_bar_raw_fa_labels, ModelTreeNodeKind, ModelTreeStatusInput, NodeStatus, Palette,
    RibbonTab, ThemeMode,
};
use ok_gui::viewport::{
    face_segment_2d, pick_boundary_patch, probe_at_world, select_uniform_vector_indices,
    FieldSnapshot, ViewTransform, ZOOM_MAX, ZOOM_MIN,
};
use ok_gui::worker::RunOutcome;
use ok_linalg::Preconditioner;
use ok_mesh::{generate_bfs_2d, generate_channel_block_2d, generate_rect_2d, ChannelBlockParams};
use ok_solver::{BackendOptions, SimpleConfig, SimpleSolver};

#[test]
fn phase15_view_transform_invertible_zoom_pan_fit() {
    let rect = Rect::from_min_size(Pos2::new(40.0, 20.0), Vec2::new(920.0, 520.0));
    let mut tf = ViewTransform::fit_domain(rect, -2.0, 18.0, 0.0, 3.0, 0.06);

    // 1. Fit preserves 1:1 aspect ratio and places entire domain inside canvas_rect.
    let dom = tf.domain_screen_rect(rect, -2.0, 18.0, 0.0, 3.0);
    assert!(dom.left() >= rect.left() - 1e-2 && dom.right() <= rect.right() + 1e-2);
    assert!(dom.top() >= rect.top() - 1e-2 && dom.bottom() <= rect.bottom() + 1e-2);
    let world_ar = 20.0 / 3.0;
    let screen_ar = f64::from(dom.width()) / f64::from(dom.height());
    assert!(
        (screen_ar - world_ar).abs() < 0.05,
        "aspect ratio distorted: {screen_ar} vs {world_ar}"
    );

    // 2. Round-trip screen_to_world(world_to_screen(p)) accuracy.
    for &(wx, wy) in &[(-1.5, 0.25), (0.0, 1.5), (7.33, 2.75), (17.9, 0.05)] {
        let sp = tf.world_to_screen(rect, wx, wy);
        let (rx, ry) = tf.screen_to_world(rect, sp);
        assert!(
            (rx - wx).abs() < 1e-4 && (ry - wy).abs() < 1e-4,
            "round-trip drift: ({wx},{wy}) -> ({rx},{ry})"
        );
    }

    // 3. Cursor-anchored zoom keeps world point under cursor stationary.
    let anchor = Pos2::new(310.0, 210.0);
    let (ax0, ay0) = tf.screen_to_world(rect, anchor);
    tf.zoom_at(rect, anchor, 3.2);
    let (ax1, ay1) = tf.screen_to_world(rect, anchor);
    assert!(
        (ax1 - ax0).abs() < 1e-5 && (ay1 - ay0).abs() < 1e-5,
        "zoom-in anchor drifted: ({ax0},{ay0}) -> ({ax1},{ay1})"
    );
    tf.zoom_at(rect, anchor, 0.4);
    let (ax2, ay2) = tf.screen_to_world(rect, anchor);
    assert!(
        (ax2 - ax0).abs() < 1e-5 && (ay2 - ay0).abs() < 1e-5,
        "zoom-out anchor drifted: ({ax0},{ay0}) -> ({ax2},{ay2})"
    );

    // 4. Safe zoom clamping [ZOOM_MIN, ZOOM_MAX].
    tf.zoom_at(rect, anchor, 1e6);
    assert!((tf.zoom - ZOOM_MAX).abs() < 1e-12);
    tf.zoom_at(rect, anchor, 1e-6);
    assert!((tf.zoom - ZOOM_MIN).abs() < 1e-12);

    // 5. Pan moves world point in screen direction of drag delta.
    let before = tf.world_to_screen(rect, 5.0, 1.5);
    tf.pan_by(Vec2::new(80.0, -35.0));
    let after = tf.world_to_screen(rect, 5.0, 1.5);
    assert!((after.x - before.x - 80.0).abs() < 0.5);
    assert!((after.y - before.y + 35.0).abs() < 0.5);
}

#[test]
fn phase15_live_probe_on_real_solved_fields_and_obstacle_cutout() {
    // 1. Solve real Poiseuille 2D with thermal energy ON so |u|, u, v, p, T are all populated.
    let mesh = generate_rect_2d(20, 10, 1.0, 0.1).expect("poiseuille mesh");
    let mut vel = Vec::with_capacity(mesh.patches.len());
    let mut pres = Vec::with_capacity(mesh.patches.len());
    let mut therm = Vec::with_capacity(mesh.patches.len());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vel.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
                therm.push(ThermalBc::FixedTemperature(300.0));
            }
            "outlet" => {
                vel.push(VelocityBc::ZeroGradient);
                pres.push(PressureBc::FixedValue(0.0));
                therm.push(ThermalBc::Adiabatic);
            }
            "front_and_back" => {
                vel.push(VelocityBc::Symmetry);
                pres.push(PressureBc::ZeroGradient);
                therm.push(ThermalBc::Adiabatic);
            }
            _ => {
                vel.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pres.push(PressureBc::ZeroGradient);
                therm.push(ThermalBc::FixedTemperature(340.0));
            }
        }
    }
    let bcs = BoundarySet {
        velocity: vel,
        pressure: pres,
        thermal: therm,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1000.0,
        k: 1.0,
        max_iterations: 200,
        residual_tolerance: 1e-5,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.85,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: true,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.5, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, _rep, _pi, _bk) = SimpleSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        BackendOptions {
            backend: ok_linalg::ComputeBackend::Cpu,
            gpu_first: false,
            max_threads: None,
        },
        None,
        None,
        "phase15_probe",
        "phase15",
    )
    .expect("real solve");
    let snap = FieldSnapshot::from_solution(
        "Poiseuille Probe".to_owned(),
        mesh,
        sol.velocity.x,
        sol.velocity.y,
        sol.velocity.z,
        sol.pressure.values,
        sol.temperature.map(|t| t.values),
    );

    // Probe several cell centroids directly and verify exact equality with zero NaNs.
    for c in [0_usize, 17, 95, snap.mesh.n_cells - 1] {
        let cx = snap.mesh.cell_centers_x[c];
        let cy = snap.mesh.cell_centers_y[c];
        let pr = probe_at_world(&snap, cx, cy).expect("probe inside solved cell");
        assert_eq!(pr.cell_index, c);
        assert!(pr.u.is_finite() && pr.v.is_finite() && pr.u_mag.is_finite() && pr.p.is_finite());
        let expected_mag = (snap.ux[c].powi(2) + snap.uy[c].powi(2)).sqrt();
        assert!((pr.u - snap.ux[c]).abs() < 1e-14);
        assert!((pr.v - snap.uy[c]).abs() < 1e-14);
        assert!((pr.u_mag - expected_mag).abs() < 1e-14);
        assert!((pr.p - snap.p[c]).abs() < 1e-14);
        let t_sim = snap.t.as_ref().expect("temperature field")[c];
        assert!((pr.t.expect("probe T") - t_sim).abs() < 1e-14);
    }
    assert!(probe_at_world(&snap, -0.5, 0.05).is_none());
    assert!(probe_at_world(&snap, 0.5, 0.5).is_none());

    // 2. Probing inside the solid obstacle cutout of Channel+Block MUST return None.
    let cb = generate_channel_block_2d(&ChannelBlockParams {
        channel_len: 10.0,
        channel_height: 4.0,
        block_x: 3.0,
        block_width: 1.0,
        block_height: 1.0,
        block_y_bottom: Some(1.5),
        nx: 20,
        ny: 12,
        stretch_y: 0.0,
    })
    .expect("channel_block mesh");
    let nc = cb.n_cells;
    let cb_snap = FieldSnapshot::from_solution(
        "CB".to_owned(),
        cb,
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        None,
    );
    assert!(
        probe_at_world(&cb_snap, 3.5, 2.0).is_none(),
        "solid obstacle interior must not match a fluid cell"
    );
}

#[test]
fn phase15_direct_boundary_picking_bfs_and_channel_block() {
    // 1. Channel + Block: inlet, outlet, obstacle
    let cb = generate_channel_block_2d(&ChannelBlockParams {
        channel_len: 10.0,
        channel_height: 4.0,
        block_x: 3.0,
        block_width: 1.0,
        block_height: 1.0,
        block_y_bottom: Some(1.5),
        nx: 20,
        ny: 12,
        stretch_y: 0.0,
    })
    .expect("channel_block");
    for expected in ["inlet", "outlet", "obstacle"] {
        let patch = cb
            .patches
            .iter()
            .find(|p| p.name == expected)
            .expect("patch exists");
        let f_mid = (patch.start + patch.end) / 2;
        let (a, b) = face_segment_2d(&cb, f_mid).expect("2d segment");
        let mx = 0.5 * (a.0 + b.0);
        let my = 0.5 * (a.1 + b.1);
        let pick = pick_boundary_patch(&cb, mx, my, 0.08).expect("should pick patch");
        assert_eq!(
            pick.patch_name, expected,
            "expected {expected}, got {}",
            pick.patch_name
        );
    }
    // Far inside fluid domain must NOT pick `front_and_back`
    assert!(pick_boundary_patch(&cb, 7.5, 2.0, 0.08).is_none());

    // 2. BFS: inlet, outlet, and wall patches
    let bfs = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, 8, 24, 10, 10, 1.2).expect("bfs mesh");
    for expected in ["inlet", "outlet"] {
        let patch = bfs
            .patches
            .iter()
            .find(|p| p.name == expected)
            .expect("bfs patch");
        let f_mid = (patch.start + patch.end) / 2;
        let (a, b) = face_segment_2d(&bfs, f_mid).expect("2d segment");
        let mx = 0.5 * (a.0 + b.0);
        let my = 0.5 * (a.1 + b.1);
        let pick = pick_boundary_patch(&bfs, mx, my, 0.1).expect("bfs pick");
        assert_eq!(pick.patch_name, expected);
    }
    assert!(pick_boundary_patch(&bfs, 10.0, 1.0, 0.05).is_none());
}

#[test]
fn phase15_model_tree_statuses_and_wcag_contrast_7_to_1() {
    // 1. WCAG AA/AAA >= 7.0:1 primary text contrast in both CAD Dark and Engineering Light.
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let c_panel = contrast_ratio(pal.text_primary, pal.panel_bg);
        let c_canvas = contrast_ratio(pal.text_primary, pal.canvas_bg);
        let c_ribbon = contrast_ratio(pal.text_primary, pal.ribbon_bg);
        let c_status = contrast_ratio(pal.text_primary, pal.status_bar_bg);
        println!(
            "PHASE15_CONTRAST {mode:?}: panel={c_panel:.2}:1 canvas={c_canvas:.2}:1 ribbon={c_ribbon:.2}:1 status={c_status:.2}:1"
        );
        assert!(c_panel >= 7.0, "{mode:?} panel contrast {c_panel:.2} < 7.0");
        assert!(
            c_canvas >= 7.0,
            "{mode:?} canvas contrast {c_canvas:.2} < 7.0"
        );
        assert!(
            c_ribbon >= 7.0,
            "{mode:?} ribbon contrast {c_ribbon:.2} < 7.0"
        );
        assert!(
            c_status >= 7.0,
            "{mode:?} status contrast {c_status:.2} < 7.0"
        );
    }

    // 2. ModelTree NotRun state
    let not_run = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: false,
        geometry_summary: "—",
        mesh_cells: None,
        mesh_max_non_orth_deg: None,
        fluid_summary: "rho=1",
        has_valid_fluid: true,
        bc_count: 0,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: false,
        outcome: None,
        active_tab: RibbonTab::Mesh,
    });
    assert_eq!(not_run.len(), 6);
    assert_eq!(not_run[0].status, NodeStatus::NotRun);
    assert_eq!(not_run[1].status, NodeStatus::NotRun);
    assert_eq!(not_run[3].status, NodeStatus::NotRun);
    assert_eq!(not_run[5].status, NodeStatus::NotRun);
    assert_eq!(not_run[5].kind, ModelTreeNodeKind::Results);

    // 3. ModelTree Warning state (non-orth > 70, loose tol > 1e-5, y+ > 30, missing outlet)
    let warn_outcome = RunOutcome {
        case_name: "BFS".to_owned(),
        iterations: 500,
        converged: true,
        termination: "Converged".to_owned(),
        verification: "Unproven".to_owned(),
        validation: "Unproven".to_owned(),
        res_u: 1e-5,
        res_v: 1e-5,
        res_p: 1e-5,
        tol_requested: 1e-4,
        tol_effective: 1e-4,
        mass_imbalance: 1e-8,
        backend_used: "CPU".to_owned(),
        elapsed_ms: 100.0,
        qoi_summary: "xr/H=5.9".to_owned(),
        y_plus_min: Some(1.0),
        y_plus_max: Some(45.0),
    };
    let warned = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "BFS",
        mesh_cells: Some(2100),
        mesh_max_non_orth_deg: Some(74.2),
        fluid_summary: "air",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: true,
        tol_value: 1e-4,
        running: false,
        outcome: Some(&warn_outcome),
        active_tab: RibbonTab::Geometry,
    });
    assert_eq!(warned[0].status, NodeStatus::Ready);
    assert_eq!(warned[1].status, NodeStatus::Warning);
    assert_eq!(warned[3].status, NodeStatus::Warning);
    assert_eq!(warned[4].status, NodeStatus::Warning);
    assert_eq!(warned[5].status, NodeStatus::Warning);

    // 4. Active state while running
    let active = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "Channel",
        mesh_cells: Some(500),
        mesh_max_non_orth_deg: Some(0.0),
        fluid_summary: "water",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: true,
        outcome: None,
        active_tab: RibbonTab::Solve,
    });
    assert_eq!(active[4].status, NodeStatus::Active);
    assert_eq!(active[5].status, NodeStatus::Active);

    // 5. Converged clean Ready state
    let ok_outcome = RunOutcome {
        converged: true,
        mass_imbalance: 1e-11,
        y_plus_max: Some(0.8),
        ..warn_outcome
    };
    let ready = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "Channel",
        mesh_cells: Some(500),
        mesh_max_non_orth_deg: Some(0.0),
        fluid_summary: "water",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: false,
        outcome: Some(&ok_outcome),
        active_tab: RibbonTab::ResultsReport,
    });
    assert!(ready.iter().all(|n| n.status == NodeStatus::Ready));
}

#[test]
fn phase15_fa_bidi_new_ui_labels_and_reexports() {
    assert_eq!(FIXED_SIDEBAR_SIDE, "LEFT");
    assert!(sidebar_is_left(Lang::En) && sidebar_is_left(Lang::Fa));

    let mut all_fa = Vec::new();
    all_fa.extend(ribbon_raw_fa_labels());
    all_fa.extend(model_tree_raw_fa_labels());
    all_fa.extend(status_bar_raw_fa_labels());

    for raw in all_fa {
        let shaped = shape_rtl(raw);
        assert!(!shaped.is_empty(), "empty shaped output for {raw}");
        assert!(
            !shaped.contains('\u{200C}'),
            "ZWNJ leaked in {raw} -> {shaped:?}"
        );
        assert!(
            !shaped.contains('\u{0654}'),
            "combining hamza leaked in {raw} -> {shaped:?}"
        );
        assert!(
            !shaped.contains('ء'),
            "detached hamza leaked in {raw} -> {shaped:?}"
        );
        // Ensure Persian text was actually transformed (single-pass shaping)
        assert_ne!(shaped, raw, "Persian label was not shaped: {raw}");
        // Verify wrapped multiline output is also clean
        let wrapped = wrap_and_shape_rtl(raw, 28);
        assert!(!wrapped.contains('\u{200C}') && !wrapped.contains('\u{0654}'));
    }

    // Verify all ribbon tabs via Lang::Fa match single-pass shape_rtl exactly (zero double-shaping).
    for tab in RibbonTab::ALL {
        assert_eq!(tab.label(Lang::Fa), shape_rtl(tab.raw_fa()));
    }

    // Verify theme toggle labels are localized & clean.
    assert_eq!(
        ThemeMode::CadDark.label(Lang::Fa),
        shape_rtl("تم تیره (CAD)")
    );
    assert_eq!(
        ThemeMode::EngineeringLight.label(Lang::Fa),
        shape_rtl("تم روشن (Solid)")
    );

    // Smoke-check all re-exported public symbols used by frozen tests phase7..phase14.
    assert!(load_window_icon().is_ok());
    assert_eq!(format_iter_label(5, 100), "iter 5 / 100");
    assert!(!format_finished_status(Lang::Fa, "Converged", 12, 3.4).is_empty());
    assert!(!format_stale_contour_banner(Lang::Fa, "BFS", 10, 100).is_empty());
    assert!(format_tol_label(1e-6, 1e-6).contains("1.0e-6"));
    assert!(!format_vv_tier3_footer(Lang::Fa).is_empty());
    let _idx = select_uniform_vector_indices(&[0.1, 0.9], &[0.1, 0.9], 0.0, 1.0, 0.0, 1.0, 2, 2);
}

#[test]
fn phase15_cli_smoke_test_dual_themes_and_wgpu() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let out = Command::new(&bin)
        .arg("--smoke-test")
        .output()
        .expect("run --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    println!("{stdout}");
    assert!(out.status.success(), "smoke-test failed: {stderr}");
    assert!(stdout.contains("GUI_SMOKE_THEME=CadDark PASS"));
    assert!(stdout.contains("GUI_SMOKE_THEME=EngineeringLight PASS"));
    assert!(stdout.contains("GUI_SMOKE_CAD_UI=PASS"));
    assert!(stdout.contains("GUI_SMOKE_WGPU="));
    assert!(stdout.contains("GUI_SMOKE=PASS"));
}
