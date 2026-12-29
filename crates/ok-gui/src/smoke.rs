//! Deterministic, non-blocking headless GUI/GPU/I18N/Theme/AI-Hub verification (`--smoke-test`).

use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::sync::Arc;

use ok_io::{extract_xy_profiles, HtmlReportData, ReportLang, ResidualPoint};

use crate::viewport::FieldSnapshot;
use crate::worker::CaseChoice;
use ok_mesh::{
    generate_bfs_2d, generate_pipe_axisymmetric_2d, generate_rect_2d, generate_rect_2d_stretched,
};

/// Build an instant wireframe preview snapshot for built-in presets.
pub(crate) fn build_preset_preview_snapshot(
    case: CaseChoice,
    grid_n: usize,
) -> Option<FieldSnapshot> {
    build_preset_preview_snapshot_stretched(case, grid_n, 0.0)
}

/// Same as [`build_preset_preview_snapshot`], applying optional wall stretching `stretch_beta`.
pub(crate) fn build_preset_preview_snapshot_stretched(
    case: CaseChoice,
    grid_n: usize,
    stretch_beta: f64,
) -> Option<FieldSnapshot> {
    let n = grid_n.clamp(6, 48);
    let beta = if stretch_beta.is_finite() && stretch_beta > 0.0 {
        stretch_beta.clamp(0.0, 2.5)
    } else {
        0.0
    };
    let (label, mut mesh) = match case {
        CaseChoice::Poiseuille2D => (
            "Poiseuille 2D".to_owned(),
            if beta > 0.0 {
                generate_rect_2d_stretched(2 * n, n, 1.0, 0.1, beta).ok()?
            } else {
                generate_rect_2d(2 * n, n, 1.0, 0.1).ok()?
            },
        ),
        CaseChoice::PipeAxisym => (
            "Circular Pipe (Axi)".to_owned(),
            generate_pipe_axisymmetric_2d(3.0, 0.05, (2 * n).max(24), n.max(8), beta).ok()?,
        ),
        CaseChoice::Cavity => (
            "Lid-Driven Cavity".to_owned(),
            if beta > 0.0 {
                generate_rect_2d_stretched(n, n, 1.0, 1.0, beta).ok()?
            } else {
                generate_rect_2d(n, n, 1.0, 1.0).ok()?
            },
        ),
        CaseChoice::DeVahlDavis => (
            "De Vahl Davis".to_owned(),
            if beta > 0.0 {
                generate_rect_2d_stretched(n, n, 1.0, 1.0, beta).ok()?
            } else {
                generate_rect_2d(n, n, 1.0, 1.0).ok()?
            },
        ),
        CaseChoice::Bfs => {
            let bfs_b = if beta > 0.0 { beta } else { 1.2 };
            (
                "BFS (ER=1.5)".to_owned(),
                generate_bfs_2d(1.0, 2.0, 2.0, 18.0, (n / 2).max(4), 3 * n, n, n, bfs_b).ok()?,
            )
        }
        CaseChoice::CustomFile => return None,
    };
    crate::worker::normalize_preset_mesh_patches(case, &mut mesh);
    let nc = mesh.n_cells;
    Some(FieldSnapshot::from_solution(
        label,
        mesh,
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        None,
    ))
}

use crate::ai_hub::{build_mcp_config_json, McpClientKind};
use crate::app::RELEASE_LABEL;

const ICON_RGBA_64: &[u8] = include_bytes!("../../../assets/ok-cfd-icon-64.rgba");
const ICON_DIM: u32 = 64;

/// Load the embedded Clean-Room 64x64 `OK` window/taskbar icon (zero external decoder deps).
pub fn load_window_icon() -> Result<egui::IconData, String> {
    let expected = (ICON_DIM * ICON_DIM * 4) as usize;
    if ICON_RGBA_64.len() != expected {
        return Err(format!(
            "embedded icon size mismatch: got {} bytes, expected {expected}",
            ICON_RGBA_64.len()
        ));
    }
    Ok(egui::IconData {
        rgba: ICON_RGBA_64.to_vec(),
        width: ICON_DIM,
        height: ICON_DIM,
    })
}

const FONT_CANDIDATES: &[&str] = &[
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
];

pub(crate) fn load_persian_font_bytes() -> Option<(String, Vec<u8>)> {
    for path in FONT_CANDIDATES {
        if let Ok(bytes) = std::fs::read(path) {
            return Some(((*path).to_owned(), bytes));
        }
    }
    None
}

pub(crate) fn install_fonts(ctx: &egui::Context) -> Option<String> {
    let mut fonts = egui::FontDefinitions::default();
    if let Some((path, bytes)) = load_persian_font_bytes() {
        fonts.font_data.insert(
            "ok_persian".to_owned(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
            fam.insert(0, "ok_persian".to_owned());
        }
        if let Some(fam) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            fam.push("ok_persian".to_owned());
        }
        ctx.set_fonts(fonts);
        return Some(path);
    }
    ctx.set_fonts(fonts);
    None
}
use crate::fa_bidi;
use crate::i18n::{sidebar_is_left, Lang, FIXED_SIDEBAR_SIDE};
use crate::ui::console_dock::{draw_console_dock, ConsoleDockTab, ConsoleLog};
use crate::ui::icons::{paint_icon_themed, IconFamily, IconKind};
use crate::ui::model_tree::{compute_model_tree_nodes, ModelTreeStatusInput};
use crate::ui::outline_tree::{draw_outline_tree, OutlineTreeState};
use crate::ui::ribbon::{draw_ribbon, RibbonState, RibbonTab};
use crate::ui::status_bar::{draw_status_bar, StatusBarInput};
use crate::ui::task_page::{draw_task_page, TaskPageState};
use crate::ui::theme::{apply_theme, contrast_ratio, Palette, ThemeMode};
use crate::ui::viewport_panel::{draw_interactive_viewport, ViewportState};
use crate::ui::welcome::{draw_welcome_overlay, WELCOME_CARDS};
use crate::viewport::{build_contour_image, FieldKind, ViewTransform};
use crate::worker::{
    export_offline_html_report_with_xy, export_snapshot_csv, export_snapshot_vtu_pvd,
    spawn_solver_job, BackendChoice, GuiGciSummary, PrecondChoice, RunParams, WorkerMsg,
};

/// Deterministic, non-blocking headless smoke verification (`--smoke-test`).
pub fn run_smoke_test() -> Result<(), String> {
    println!("GUI_SMOKE_START");

    // 1. Bilingual shaping, fixed-layout & localization check
    let pct = fa_bidi::shape_rtl("رندر ۱۰۰٪ GPU (wgpu)");
    let zwnj = fa_bidi::shape_rtl("پلهٔ پس‌رو رشته‌های CPU");
    let dvd = fa_bidi::shape_rtl("حفره حرارتی (De Vahl Davis)");
    if !pct.contains("100%")
        || pct.contains('٪')
        || zwnj.contains('\u{200C}')
        || zwnj.contains('\u{0654}')
        || zwnj.contains('ء')
        || !dvd.contains("De Vahl Davis")
    {
        return Err(format!(
            "Persian reshaper check failed: {pct} | {zwnj} | {dvd}"
        ));
    }
    if !sidebar_is_left(Lang::En) || !sidebar_is_left(Lang::Fa) || Lang::Fa.ready() == "Ready" {
        return Err("Fixed-layout or localization check failed".to_owned());
    }
    println!("GUI_SMOKE_I18N=PASS (fixed_sidebar={FIXED_SIDEBAR_SIDE})");

    // 1b. Dual CAD/Engineering theme WCAG contrast, ViewTransform, ModelTree, and headless egui
    //     layout pass in both themes (verifies Ribbon + ModelTree + Viewport + StatusBar render).
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let c_panel = contrast_ratio(pal.text_primary, pal.panel_bg);
        let c_canvas = contrast_ratio(pal.text_primary, pal.canvas_bg);
        let c_ribbon = contrast_ratio(pal.text_primary, pal.ribbon_bg);
        if c_panel < 7.0 || c_canvas < 7.0 || c_ribbon < 7.0 {
            return Err(format!(
                "Theme {mode:?} contrast below 7.0: panel={c_panel:.2}, canvas={c_canvas:.2}, ribbon={c_ribbon:.2}"
            ));
        }
        let egui_ctx = egui::Context::default();
        let _ = install_fonts(&egui_ctx);
        apply_theme(&egui_ctx, mode);
        let preview = build_preset_preview_snapshot(CaseChoice::Poiseuille2D, 10);
        let mut tab = RibbonTab::Geometry;
        let mut case = CaseChoice::Poiseuille2D;
        let mut coord_sys = ok_mesh::CoordinateSystem::Planar2D;
        let mut geo_open = false;
        let mut grid_n = 10_usize;
        let mut param = 100.0_f64;
        let mut backend = BackendChoice::GpuFirst;
        let mut precond = PrecondChoice::Amg;
        let mut max_thr = 2_usize;
        let mut max_it = 400_usize;
        let mut tol_exp = -6.0_f64;
        let mut adv_open = false;
        let mut vp = ViewportState::default();
        let mut v_re = 100.0_f64;
        let mut v_dt = 0.15_f64;
        let mut v_steps = 100_usize;
        let mut outline_state = OutlineTreeState::default();
        let mut dock_tab = ConsoleDockTab::Residuals;
        let mut console_log = ConsoleLog::default();
        let mut welcome_open = true;
        let mut geo_state = crate::worker::ParametricBuilderState::default();
        let mut custom_fluid = crate::worker::CustomFluidConfig::default();
        let mut custom_bcs: Vec<crate::worker::CustomPatchBc> = Vec::new();
        let mut selected_xy = String::new();
        let mut raw_in = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1380.0, 860.0),
            )),
            ..Default::default()
        };
        raw_in.events.clear();
        let nodes = compute_model_tree_nodes(&ModelTreeStatusInput {
            has_geometry: preview.is_some(),
            geometry_summary: "Poiseuille 2D",
            mesh_cells: preview.as_ref().map(|s| s.mesh.n_cells),
            mesh_max_non_orth_deg: Some(0.0),
            fluid_summary: "rho=1 mu=0.01",
            has_valid_fluid: true,
            bc_count: 4,
            has_outlet_warning: false,
            tol_value: 1e-6,
            running: false,
            outcome: None,
            active_tab: tab,
        });
        let out = egui_ctx.run(raw_in, |ctx| {
            let _ = draw_ribbon(
                ctx,
                &mut RibbonState {
                    lang: Lang::En,
                    theme: mode,
                    release_label: RELEASE_LABEL,
                    active_tab: &mut tab,
                    case_choice: &mut case,
                    coord_system: &mut coord_sys,
                    geo_builder_open: &mut geo_open,
                    grid_n: &mut grid_n,
                    param_val: &mut param,
                    backend_choice: &mut backend,
                    precond_choice: &mut precond,
                    max_threads: &mut max_thr,
                    logical_cpus: 4,
                    max_iterations: &mut max_it,
                    residual_tol_exp: &mut tol_exp,
                    advanced_open: &mut adv_open,
                    running: false,
                    gci_running: false,
                    has_snapshot: preview.is_some(),
                    has_temperature: false,
                    field_kind: &mut vp.field_kind,
                    show_vectors: &mut vp.show_vectors,
                    show_wireframe: &mut vp.show_wireframe,
                    smooth_contour: &mut vp.smooth_contour,
                    convergence_tab_active: true,
                    vv_open: false,
                    labs_open: false,
                    sweep_open: false,
                    airfoil_open: false,
                    ai_open: false,
                    is_dirty: false,
                    transient_selected: false,
                    selected_patch: None,
                    mesh_cells: preview.as_ref().map(|s| s.mesh.n_cells),
                    mesh_quality: Some("PASS"),
                    mesh_non_orth_deg: Some(0.0),
                    mesh_skewness: Some(0.0),
                    mesh_quality_summary: Some("max_ar=1.0"),
                    use_wall_stretch: &mut false,
                    mesh_stretch_beta: &mut 1.0_f64,
                    vortex_re: &mut v_re,
                    vortex_dt: &mut v_dt,
                    vortex_steps: &mut v_steps,
                    live_iter_label: "iter 0 / 400",
                },
            );
            draw_status_bar(
                ctx,
                Lang::En,
                &pal,
                &StatusBarInput {
                    status_text: "Ready",
                    running: false,
                    progress_frac: 0.0,
                    probe: None,
                    cursor_world: None,
                    n_cells: preview.as_ref().map(|s| s.mesh.n_cells),
                    backend_label: "CPU (f64, AMG)",
                    verification: "Unproven",
                    validation: "Unproven",
                    is_preview_only: true,
                },
            );
            egui::SidePanel::left("smoke_tree")
                .exact_width(304.0)
                .show(ctx, |ui| {
                    let _ = draw_outline_tree(
                        ui,
                        Lang::En,
                        &pal,
                        &mut outline_state,
                        &nodes,
                        &[],
                        None,
                    );
                    let mut smoke_gov = ok_linalg::ComputeGovernor::init(
                        None,
                        ok_linalg::PowerProfile::Balanced,
                        false,
                    );
                    let _ = draw_task_page(
                        ui,
                        &mut TaskPageState {
                            lang: Lang::En,
                            pal: &pal,
                            active_node: outline_state.selected,
                            case_choice: &mut case,
                            coord_system: &mut coord_sys,
                            geo_builder_open: &mut geo_open,
                            geo_state: &mut geo_state,
                            loaded_mesh_info: None,
                            custom_fluid: &mut custom_fluid,
                            custom_patch_bcs: &mut custom_bcs,
                            selected_patch: &mut vp.selected_patch,
                            grid_n: &mut grid_n,
                            use_wall_stretch: &mut false,
                            mesh_stretch_beta: &mut 1.0_f64,
                            param_val: &mut param,
                            backend_choice: &mut backend,
                            precond_choice: &mut precond,
                            max_threads: &mut max_thr,
                            logical_cpus: 4,
                            max_iterations: &mut max_it,
                            residual_tol_exp: &mut tol_exp,
                            advanced_open: &mut adv_open,
                            running: false,
                            gci_running: false,
                            transient_selected: false,
                            has_snapshot: preview.is_some(),
                            has_temperature: false,
                            field_kind: &mut vp.field_kind,
                            show_vectors: &mut vp.show_vectors,
                            show_streamlines: &mut vp.show_streamlines,
                            show_wireframe: &mut vp.show_wireframe,
                            smooth_contour: &mut vp.smooth_contour,
                            cut_line_open: vp.cut_line_open,
                            mesh_cells: preview.as_ref().map(|s| s.mesh.n_cells),
                            mesh_quality: Some("PASS"),
                            mesh_non_orth_deg: Some(0.0),
                            mesh_skewness: Some("0.000"),
                            mesh_quality_summary: Some("max_ar=1.0"),
                            vortex_re: &mut v_re,
                            vortex_dt: &mut v_dt,
                            vortex_steps: &mut v_steps,
                            live_iter_label: "iter 0 / 400",
                            outcome: None,
                            workbench_error: None,
                            advisor_expanded: true,
                            gpu_label: "Smoke GPU",
                            governor: &mut smoke_gov,
                            live_telemetry: None,
                        },
                    );
                });
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = draw_interactive_viewport(
                    ctx,
                    ui,
                    Lang::En,
                    &pal,
                    &mut vp,
                    preview.as_ref(),
                    false,
                    0,
                    400,
                );
                draw_console_dock(
                    ctx,
                    ui,
                    Lang::En,
                    &pal,
                    &mut dock_tab,
                    &[],
                    &[],
                    &mut selected_xy,
                    &mut console_log,
                );
                // Render all 36 semantic color vector icons headlessly in this theme.
                ui.horizontal_wrapped(|ui| {
                    for kind in IconKind::ALL {
                        let r = ui
                            .allocate_exact_size(egui::Vec2::splat(20.0), egui::Sense::hover())
                            .0;
                        paint_icon_themed(ui.painter(), r, kind, &pal, true);
                    }
                });
            });
            let _ = draw_welcome_overlay(ctx, Lang::En, &pal, &mut welcome_open);
        });
        if out.shapes.is_empty() {
            return Err(format!("Headless UI render for {mode:?} produced 0 shapes"));
        }
        println!(
            "GUI_SMOKE_THEME={mode:?} PASS (panel={c_panel:.2}:1 canvas={c_canvas:.2}:1 ribbon={c_ribbon:.2}:1 shapes={})",
            out.shapes.len()
        );
    }
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(800.0, 400.0));
    let mut tf = ViewTransform::fit_domain(rect, 0.0, 2.0, 0.0, 1.0, 0.05);
    let anchor = egui::Pos2::new(260.0, 180.0);
    let (wx0, wy0) = tf.screen_to_world(rect, anchor);
    tf.zoom_at(rect, anchor, 2.5);
    let (wx1, wy1) = tf.screen_to_world(rect, anchor);
    if (wx1 - wx0).abs() > 1e-6 || (wy1 - wy0).abs() > 1e-6 {
        return Err("ViewTransform zoom anchor drift".to_owned());
    }
    let tree_nodes = compute_model_tree_nodes(&ModelTreeStatusInput {
        has_geometry: true,
        geometry_summary: "Poiseuille 2D",
        mesh_cells: Some(200),
        mesh_max_non_orth_deg: Some(0.0),
        fluid_summary: "rho=1 mu=0.01",
        has_valid_fluid: true,
        bc_count: 4,
        has_outlet_warning: false,
        tol_value: 1e-6,
        running: false,
        outcome: None,
        active_tab: RibbonTab::Geometry,
    });
    if tree_nodes.len() != 6 {
        return Err(format!(
            "Expected 6 ModelTree nodes, got {}",
            tree_nodes.len()
        ));
    }
    println!(
        "GUI_SMOKE_CAD_UI=PASS (themes=2, view_transform=OK, model_tree=6, icons={}, families={}, welcome_cards={})",
        IconKind::ALL.len(),
        IconFamily::ALL.len(),
        WELCOME_CARDS.len()
    );

    // 1c. Embedded OK window icon check
    let icon = load_window_icon()?;
    println!(
        "GUI_SMOKE_ICON=PASS ({}x{} RGBA, {} bytes)",
        icon.width,
        icon.height,
        icon.rgba.len()
    );

    // 2. Runtime Persian TTF availability check
    match load_persian_font_bytes() {
        Some((p, bytes)) => println!("GUI_SMOKE_FONT=FOUND ({p}, {} bytes)", bytes.len()),
        None => println!("GUI_SMOKE_FONT=FALLBACK (no system Persian TTF)"),
    }

    // 3. Real wgpu offscreen render-pipeline check
    match crate::viewport::verify_wgpu_offscreen_render() {
        Ok(msg) => println!("GUI_SMOKE_WGPU={msg}"),
        Err(err) => println!("GUI_SMOKE_WGPU=FALLBACK ({err})"),
    }

    // 4. Headless solver worker + contour image + temp-dir VTU/PVD/CSV/HTML export
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    spawn_solver_job(
        RunParams {
            case_choice: CaseChoice::Poiseuille2D,
            custom_path: None,
            grid_n: 10,
            param: 100.0,
            backend_choice: BackendChoice::GpuFirst,
            max_threads: 2,
            precond_choice: PrecondChoice::Amg,
            max_iterations: 400,
            residual_tol: 1e-5,
        },
        cancel,
        tx,
    );
    let mut progress_msgs = 0_usize;
    let mut finished_ok = false;
    let temp_dir = std::env::temp_dir().join("ok_cfd_gui_smoke");
    let _ = std::fs::create_dir_all(&temp_dir);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while std::time::Instant::now() < deadline {
        match rx.recv_timeout(std::time::Duration::from_millis(500)) {
            Ok(WorkerMsg::Progress(_)) => progress_msgs += 1,
            Ok(WorkerMsg::Finished { snapshot, outcome }) => {
                let (img, vmin, vmax, lbl) =
                    build_contour_image(&snapshot, FieldKind::VelocityMag, 128, 64);
                println!(
                    "GUI_SMOKE_SOLVE=PASS case=\"{}\" iters={} conv={} mass={:.3e} backend=\"{}\" progress_msgs={progress_msgs} tex={}x{} range=[{vmin:.3},{vmax:.3}] {lbl}",
                    outcome.case_name,
                    outcome.iterations,
                    outcome.converged,
                    outcome.mass_imbalance,
                    outcome.backend_used,
                    img.width(),
                    img.height()
                );
                let out_vtu = temp_dir.join("smoke.vtu");
                let pvd = export_snapshot_vtu_pvd(&snapshot, &out_vtu, true)?;
                let out_csv = temp_dir.join("smoke.csv");
                let (csv_main, csv_prof) = export_snapshot_csv(&snapshot, &out_csv)?;
                let out_html = temp_dir.join("smoke_report_fa.html");
                let q = snapshot.mesh.inspect_quality();
                let max_u = snapshot
                    .ux
                    .iter()
                    .zip(snapshot.uy.iter())
                    .map(|(&u, &v)| (u * u + v * v).sqrt())
                    .fold(0.0_f64, f64::max);
                let sample_report = HtmlReportData {
                    lang: ReportLang::Fa,
                    release_label: RELEASE_LABEL.to_owned(),
                    internal_version: ok_core::OK_VERSION.to_owned(),
                    title: format!("گزارش تست دود: {}", outcome.case_name),
                    case_name: outcome.case_name.clone(),
                    case_source: "smoke_test_poiseuille_2d".to_owned(),
                    case_sha256: ok_core::sha256_hex(b"smoke_test_poiseuille_2d"),
                    backend_used: outcome.backend_used.clone(),
                    fluid_summary: "rho=1 kg/m^3, mu=0.01 Pa.s".to_owned(),
                    bc_lines: vec![
                        "inlet -> Inlet (u=1, v=0)".to_owned(),
                        "outlet -> Outlet (p=0 Pa)".to_owned(),
                    ],
                    mesh_n_cells: snapshot.mesh.n_cells,
                    mesh_n_nodes: snapshot.mesh.n_nodes(),
                    mesh_n_internal_faces: snapshot.mesh.n_internal_faces,
                    mesh_n_boundary_faces: snapshot.mesh.n_boundary_faces,
                    mesh_quality_status: q.status.as_str().to_owned(),
                    mesh_max_non_orth_deg: q.max_non_orthogonality_deg,
                    mesh_max_skewness: q.max_skewness,
                    mesh_max_aspect_ratio: q.max_aspect_ratio,
                    mesh_gauss_closure_err: q.max_gauss_closure_error,
                    iterations: outcome.iterations,
                    elapsed_ms: outcome.elapsed_ms,
                    termination: outcome.termination.clone(),
                    verification: outcome.verification.clone(),
                    validation: outcome.validation.clone(),
                    res_u: outcome.res_u,
                    res_v: outcome.res_v,
                    res_p: outcome.res_p,
                    res_t: None,
                    tol_requested: outcome.tol_requested,
                    tol_effective: outcome.tol_effective,
                    mass_imbalance: outcome.mass_imbalance,
                    max_u,
                    qoi_summary: outcome.qoi_summary.clone(),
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
                            mass_imbalance: 1e-1,
                        },
                        ResidualPoint {
                            iter: outcome.iterations.max(2),
                            res_u: outcome.res_u,
                            res_v: outcome.res_v,
                            res_p: outcome.res_p,
                            res_t: 0.0,
                            mass_imbalance: outcome.mass_imbalance,
                        },
                    ],
                    gci: None,
                };
                let xy_curves = extract_xy_profiles(
                    &snapshot.mesh,
                    &snapshot.ux,
                    &snapshot.uy,
                    &snapshot.p,
                    snapshot.t.as_deref(),
                    None,
                );
                export_offline_html_report_with_xy(&sample_report, &xy_curves, &out_html)?;
                let html_txt = std::fs::read_to_string(&out_html)
                    .map_err(|e| format!("read smoke html failed: {e}"))?;
                if html_txt.contains("http://")
                    || html_txt.contains("https://")
                    || !html_txt.contains("dir=\"rtl\"")
                    || !html_txt.contains("<svg")
                    || !html_txt.contains("data-xy-id=\"u_y\"")
                    || !html_txt.contains("SHA256")
                {
                    return Err("Offline HTML report smoke verification failed".to_owned());
                }
                println!(
                    "GUI_SMOKE_EXPORT=PASS vtu={} pvd={} csv={} profile={} html={}",
                    out_vtu.display(),
                    pvd.display(),
                    csv_main.display(),
                    csv_prof.display(),
                    out_html.display()
                );
                let _ = std::fs::remove_file(&out_vtu);
                let _ = std::fs::remove_file(&pvd);
                let _ = std::fs::remove_file(&csv_main);
                let _ = std::fs::remove_file(&csv_prof);
                let _ = std::fs::remove_file(&out_html);
                finished_ok = true;
                break;
            }
            Ok(WorkerMsg::Error(e)) => return Err(format!("worker error: {e}")),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if !finished_ok {
        return Err("GUI smoke solver timed out".to_owned());
    }

    // 5. Clean GCI formatter check
    let gci_sample = GuiGciSummary {
        case_name: "Cavity".to_owned(),
        param_label: "Re=100".to_owned(),
        grids: [54, 36, 24],
        observed_order_p: Some(1.94),
        gci_fine_percent: Some(0.80),
        json_path: temp_dir.join("gci.json"),
        md_path: temp_dir.join("gci.md"),
    };
    let gci_txt_en = gci_sample.format_clean(false);
    let gci_txt_fa = gci_sample.format_clean(true);
    if gci_txt_en.contains("Some(") || gci_txt_fa.contains("Some(") || !gci_txt_fa.contains("0.80%")
    {
        return Err(format!(
            "GCI clean format check failed: {gci_txt_en} | {gci_txt_fa}"
        ));
    }
    println!("GUI_SMOKE_GCI_FORMAT=PASS ({gci_txt_en})");

    // 6. MCP Connect JSON generator check
    let exe_s = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "ok-cfd.exe".to_owned());
    let ws_s = temp_dir.display().to_string();
    let cfg_json = build_mcp_config_json(McpClientKind::ClaudeCode, &exe_s, &ws_s)?;
    if !cfg_json.contains("mcpServers") {
        return Err("MCP Connect JSON missing mcpServers".to_owned());
    }
    println!("GUI_SMOKE_MCP_CFG=PASS");
    let _ = std::fs::remove_dir_all(&temp_dir);

    println!("GUI_SMOKE=PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::load_window_icon;

    #[test]
    fn embedded_window_icon_has_expected_rgba_geometry() {
        let icon = load_window_icon().expect("icon loads");
        assert_eq!(icon.width, 64);
        assert_eq!(icon.height, 64);
        assert_eq!(icon.rgba.len(), 64 * 64 * 4);
        assert_eq!(
            icon.rgba[3], 0,
            "top-left corner pixel should be transparent"
        );
        let mid_idx = (32 * 64 + 32) * 4;
        assert!(
            icon.rgba[mid_idx + 3] > 200,
            "center pixel should be opaque"
        );
    }
}
