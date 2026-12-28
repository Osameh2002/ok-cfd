//! Thin `eframe`/`egui` + `wgpu` application coordinator (`OkGuiApp`) hosting the
//! SolidWorks / AutoCAD-style Ribbon, fixed-`LEFT` FeatureManager Model Tree,
//! interactive CAD/CFD Viewport, dual themes (`CAD Dark` / `Engineering Light`),
//! Status Bar, `Smart Advisor`, and `AI & Agents Hub`.
//!
//! All public symbols previously exported from `ok_gui::app` are re-exported here
//! so frozen regression tests (`phase7..phase14`) remain 100% source-compatible.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use egui::{CornerRadius, Margin, RichText, Stroke};
use ok_core::sha256_file;
use ok_io::{
    extract_xy_profiles, load_okproj, save_okproj, HtmlReportData, ProfileExtractContext,
    ReportGciInfo, ReportLang, ResidualPoint, XyCurve, XyPlotKind,
};
use ok_mesh::{
    generate_bfs_2d, generate_pipe_axisymmetric_2d, generate_rect_2d, generate_rect_2d_stretched,
    CoordinateSystem,
};
use ok_solver::{SolveProgress, VortexMetrics};
use serde_json::{json, Value};

use crate::advisor::{backend_explanation, post_solve_warnings};
use crate::ai_hub::{
    default_workspace_root, spawn_approved_tool, spawn_byok_turn, spawn_ollama_check, AiWorkerMsg,
    ByokProvider, ByokRequest, McpClientKind, OllamaCheckResult, PendingToolCall, SecretKey,
};
use crate::fa_bidi;
use crate::i18n::{sidebar_is_left, Lang, FIXED_SIDEBAR_SIDE};
use crate::project_bridge::{
    build_okproj_from_gui, lab_okproj_path, preset_id_to_case_choice, project_bcs_to_custom,
    str_to_backend, str_to_precond, BUILTIN_LABS,
};
use crate::ui::charts::{draw_charts_panel, BottomChartTab};
use crate::ui::drawers::{
    draw_ai_hub_drawer, draw_custom_bc_card, draw_geometry_builder_card, draw_lab_manual_drawer,
    draw_vv_drawer, load_vv_matrix, AiHubAction, AiHubView, AiTab, VvDatasetRow,
};
use crate::ui::model_tree::{
    compute_model_tree_nodes_with_skew, draw_model_tree, ModelTreeEvent, ModelTreeNodeKind,
    ModelTreeStatusInput,
};
use crate::ui::ribbon::{draw_ribbon, RibbonAction, RibbonState, RibbonTab};
use crate::ui::status_bar::{draw_status_bar, StatusBarInput};
use crate::ui::theme::{apply_theme, Palette, ThemeMode};
use crate::ui::viewport_panel::{draw_interactive_viewport, ViewportAction, ViewportState};
use crate::viewport::FieldSnapshot;
use crate::worker::{
    build_case_spec_from_params, build_parametric_mesh_for_gui_with_coord,
    build_simple_from_custom_msh, default_custom_bcs_for_patches, export_forces_csv_companion,
    export_offline_html_report_with_xy, export_snapshot_csv, export_snapshot_vtu_pvd,
    inspect_gmsh_for_gui, load_case_spec_json, run_gui_gci_study, save_case_spec_json,
    spawn_custom_msh_solver_job_with_coord, spawn_in_memory_mesh_solver_job_with_coord,
    spawn_solver_job_with_stretch, spawn_vortex_shedding_job, BackendChoice, CaseChoice,
    CustomBcKind, CustomFluidConfig, CustomMshSetup, CustomPatchBc, GuiGciSummary, LoadedMeshInfo,
    ParametricBuilderState, PrecondChoice, RunOutcome, RunParams, VortexLiveMsg, WorkerMsg,
};

// Re-exports preserving frozen test contracts (`phase9..phase14`).
pub use crate::smoke::run_smoke_test;
pub use crate::ui::drawers::format_vv_tier3_footer;
pub use crate::ui::viewport_panel::format_stale_contour_banner;

/// Official release label displayed in UI chrome and exported offline HTML reports.
pub const RELEASE_LABEL: &str = "v1.0.0-rc1";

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

#[derive(Debug, Clone)]
enum StatusState {
    Ready,
    Running,
    Stopping,
    Finished {
        termination: String,
        iterations: usize,
        elapsed_ms: f64,
    },
    Bilingual {
        en: String,
        fa: String,
    },
    /// Always unshaped logical text — `status_text()` calls `shape_rtl` at most once.
    Message(String),
}

/// Format the live iteration counter shown in the top bar, status line, and stale-contour banner.
#[must_use]
pub fn format_iter_label(cur_iter: usize, max_iters: usize) -> String {
    format!("iter {cur_iter} / {max_iters}")
}

/// Format the completed solve status line (shapes Persian **exactly once**, preventing double-shaping).
#[must_use]
pub fn format_finished_status(
    lang: Lang,
    termination_raw: &str,
    iterations: usize,
    elapsed_ms: f64,
) -> String {
    let en = format!(
        "{} | {} iters | {:.1} ms",
        Lang::termination_raw_en(termination_raw),
        iterations,
        elapsed_ms
    );
    let fa = format!(
        "{} | {} تکرار | {:.1} ms",
        Lang::termination_raw_fa(termination_raw),
        iterations,
        elapsed_ms
    );
    lang.t(&en, &fa)
}

/// Format requested vs effective tolerance so `Converged` never contradicts the slider value.
#[must_use]
pub fn format_tol_label(tol_req: f64, tol_eff: f64) -> String {
    if (tol_req - tol_eff).abs() <= 1e-12 * tol_req.abs().max(1.0) {
        format!("tol={tol_eff:.1e}")
    } else {
        format!("tol_req={tol_req:.1e} tol_eff={tol_eff:.1e}")
    }
}

/// Build an instant wireframe preview snapshot for built-in presets (enabling CAD inspection
/// and direct boundary picking before running the solver).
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
    let (label, mesh) = match case {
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

/// Complete GUI application state coordinated across modular `ui::*` views.
pub struct OkGuiApp {
    lang: Lang,
    theme: ThemeMode,
    active_tab: RibbonTab,
    tree_expanded: [bool; 6],
    advanced_open: bool,

    font_source: String,
    adapter_label: String,
    logical_cpus: usize,
    exe_path: String,

    // Setup state
    case_choice: CaseChoice,
    coord_system: CoordinateSystem,
    custom_path: String,
    loaded_case_summary: Option<String>,
    loaded_mesh_info: Option<LoadedMeshInfo>,
    geo_builder_open: bool,
    geo_state: ParametricBuilderState,
    parametric_mesh: Option<ok_mesh::Mesh>,
    parametric_label: Option<String>,
    custom_fluid: CustomFluidConfig,
    custom_patch_bcs: Vec<CustomPatchBc>,
    last_case_sha256: Option<String>,
    last_case_source: Option<String>,
    last_fluid_summary: Option<String>,
    last_bc_lines: Vec<String>,
    last_gci_summary: Option<GuiGciSummary>,

    // Charts & transient wake
    bottom_tab: BottomChartTab,
    cached_xy_curves: Vec<XyCurve>,
    selected_xy_id: String,
    vortex_re: f64,
    vortex_dt: f64,
    vortex_steps: usize,
    vortex_rx: Option<Receiver<VortexLiveMsg>>,
    vortex_samples: Vec<(f64, f64, f64)>,
    vortex_metrics: Option<VortexMetrics>,
    vortex_live_label: String,
    workbench_error: Option<String>,

    // Solver settings
    grid_n: usize,
    use_wall_stretch: bool,
    mesh_stretch_beta: f64,
    transient_selected: bool,
    param_val: f64,
    backend_choice: BackendChoice,
    max_threads: usize,
    precond_choice: PrecondChoice,
    max_iterations: usize,
    residual_tol_exp: f64,

    // Project persistence & dirty indicator
    project_path: Option<PathBuf>,
    project_dirty: bool,
    last_window_title: String,

    // Live run state
    running: bool,
    latest_iter: Option<usize>,
    cancel_flag: Option<Arc<AtomicBool>>,
    rx: Option<Receiver<WorkerMsg>>,
    history: Vec<SolveProgress>,
    outcome: Option<RunOutcome>,
    status_state: StatusState,
    gci_running: bool,
    gci_rx: Option<Receiver<Result<GuiGciSummary, String>>>,

    // Interactive viewport state
    snapshot: Option<FieldSnapshot>,
    viewport: ViewportState,

    // Drawers
    vv_drawer_open: bool,
    vv_entries: Vec<VvDatasetRow>,
    labs_drawer_open: bool,
    ai_hub_open: bool,
    ai_tab: AiTab,
    mcp_workspace_root: String,
    mcp_client: McpClientKind,
    mcp_status: String,
    byok_provider: ByokProvider,
    byok_base_url: String,
    byok_model: String,
    byok_key: SecretKey, // RAM-only, never persisted or logged
    byok_prompt: String,
    byok_chat: Vec<(String, String)>,
    byok_history: Vec<Value>,
    byok_busy: bool,
    byok_rx: Option<Receiver<AiWorkerMsg>>,
    pending_tool: Option<PendingToolCall>,
    ollama_status: String,
    ollama_checking: bool,
    ollama_rx: Option<Receiver<OllamaCheckResult>>,
}

impl OkGuiApp {
    #[must_use]
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let font_source = install_fonts(&cc.egui_ctx)
            .unwrap_or_else(|| "default_fonts (no system Persian TTF found)".to_owned());

        let theme = ThemeMode::CadDark;
        apply_theme(&cc.egui_ctx, theme);

        let adapter_label = ok_linalg::gpu::GpuContext::try_init()
            .map(|c| {
                format!(
                    "{} ({}, cap {} MiB)",
                    c.info.name,
                    c.info.backend,
                    c.info.safe_vram_budget_bytes / (1024 * 1024)
                )
            })
            .unwrap_or_else(|e| format!("CPU fallback ({e})"));

        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let exe_path = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "ok-cfd.exe".to_owned());
        let default_ws = default_workspace_root();
        let initial_preview = build_preset_preview_snapshot(CaseChoice::Poiseuille2D, 16);

        Self {
            lang: Lang::En,
            theme,
            active_tab: RibbonTab::Geometry,
            tree_expanded: [true, true, false, true, false, true],
            advanced_open: false,
            font_source,
            adapter_label,
            logical_cpus,
            exe_path,
            case_choice: CaseChoice::Poiseuille2D,
            coord_system: CoordinateSystem::Planar2D,
            custom_path: String::new(),
            loaded_case_summary: None,
            loaded_mesh_info: None,
            geo_builder_open: false,
            geo_state: ParametricBuilderState::default(),
            parametric_mesh: None,
            parametric_label: None,
            custom_fluid: CustomFluidConfig::default(),
            custom_patch_bcs: Vec::new(),
            last_case_sha256: None,
            last_case_source: None,
            last_fluid_summary: None,
            last_bc_lines: Vec::new(),
            last_gci_summary: None,
            bottom_tab: BottomChartTab::Convergence,
            cached_xy_curves: Vec::new(),
            selected_xy_id: "u_y".to_owned(),
            vortex_re: 100.0,
            vortex_dt: 0.08,
            vortex_steps: 1000,
            vortex_rx: None,
            vortex_samples: Vec::new(),
            vortex_metrics: None,
            vortex_live_label: String::new(),
            workbench_error: None,
            grid_n: 16,
            use_wall_stretch: false,
            mesh_stretch_beta: 1.0,
            transient_selected: false,
            param_val: 100.0,
            backend_choice: BackendChoice::GpuFirst,
            max_threads: 2,
            precond_choice: PrecondChoice::Amg,
            max_iterations: 2000,
            residual_tol_exp: -6.0,
            project_path: None,
            project_dirty: false,
            last_window_title: String::new(),
            running: false,
            latest_iter: None,
            cancel_flag: None,
            rx: None,
            history: Vec::new(),
            outcome: None,
            status_state: StatusState::Ready,
            gci_running: false,
            gci_rx: None,
            snapshot: initial_preview,
            viewport: ViewportState::default(),
            vv_drawer_open: false,
            vv_entries: Vec::new(),
            labs_drawer_open: false,
            ai_hub_open: false,
            ai_tab: AiTab::McpConnect,
            mcp_workspace_root: default_ws,
            mcp_client: McpClientKind::ClaudeCode,
            mcp_status: String::new(),
            byok_provider: ByokProvider::OllamaLocal,
            byok_base_url: ByokProvider::OllamaLocal.default_base_url().to_owned(),
            byok_model: ByokProvider::OllamaLocal.default_model().to_owned(),
            byok_key: SecretKey::default(),
            byok_prompt: String::new(),
            byok_chat: Vec::new(),
            byok_history: Vec::new(),
            byok_busy: false,
            byok_rx: None,
            pending_tool: None,
            ollama_status: String::new(),
            ollama_checking: false,
            ollama_rx: None,
        }
    }

    fn effective_stretch_beta(&self) -> f64 {
        if self.use_wall_stretch {
            self.mesh_stretch_beta.clamp(1.0, 2.5)
        } else {
            0.0
        }
    }

    fn refresh_preset_preview(&mut self) {
        if matches!(self.case_choice, CaseChoice::CustomFile) {
            return;
        }
        if let Some(prev) = build_preset_preview_snapshot_stretched(
            self.case_choice,
            self.grid_n,
            self.effective_stretch_beta(),
        ) {
            self.snapshot = Some(prev);
            self.viewport.is_preview_only = true;
            self.viewport.selected_patch = None;
            self.viewport.hovered_patch = None;
            self.viewport.invalidate_texture();
            self.viewport.request_fit();
            self.outcome = None;
        }
    }

    fn sync_window_title(&mut self, ctx: &egui::Context) {
        let name = self
            .project_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(str::to_owned)
            .or_else(|| self.snapshot.as_ref().map(|s| s.case_label.clone()))
            .unwrap_or_else(|| "Untitled".to_owned());
        let star = if self.project_dirty { " *" } else { "" };
        let title = format!("OK (ok-cfd {RELEASE_LABEL}) — {name}{star}");
        if title != self.last_window_title {
            self.last_window_title = title.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }
    }

    fn live_iter_label(&self) -> String {
        if self.vortex_rx.is_some() && !self.vortex_live_label.is_empty() {
            return self.vortex_live_label.clone();
        }
        format_iter_label(self.latest_iter.unwrap_or(0), self.max_iterations)
    }

    fn progress_fraction(&self) -> f32 {
        if self.vortex_rx.is_some() {
            return self.vortex_samples.len() as f32 / self.vortex_steps.max(1) as f32;
        }
        self.latest_iter.unwrap_or(0) as f32 / self.max_iterations.max(1) as f32
    }

    fn status_text(&self) -> String {
        match &self.status_state {
            StatusState::Ready => self.lang.ready(),
            StatusState::Running => {
                let it = self.live_iter_label();
                self.lang
                    .t(&format!("Running — {it}"), &format!("در حال اجرا — {it}"))
            }
            StatusState::Stopping => {
                let it = self.live_iter_label();
                self.lang
                    .t(&format!("Stopping — {it}"), &format!("در حال توقف — {it}"))
            }
            StatusState::Finished {
                termination,
                iterations,
                elapsed_ms,
            } => format_finished_status(self.lang, termination, *iterations, *elapsed_ms),
            StatusState::Bilingual { en, fa } => self.lang.t(en, fa),
            StatusState::Message(s) => match self.lang {
                Lang::En => s.clone(),
                Lang::Fa => fa_bidi::shape_rtl(s),
            },
        }
    }

    fn live_snapshot_json(&self) -> Value {
        let case_id = match self.case_choice {
            CaseChoice::Poiseuille2D => "poiseuille_2d",
            CaseChoice::PipeAxisym => "pipe_axisym",
            CaseChoice::Cavity => "cavity",
            CaseChoice::DeVahlDavis => "de_vahl_davis",
            CaseChoice::Bfs => "bfs",
            CaseChoice::CustomFile => "custom_file",
        };
        match &self.outcome {
            Some(o) => json!({
                "case": o.case_name,
                "case_id": case_id,
                "grid_n": self.grid_n,
                "param": self.param_val,
                "tolerance": o.tol_effective,
                "tol_requested": o.tol_requested,
                "tol_effective": o.tol_effective,
                "iterations": o.iterations,
                "converged": o.converged,
                "termination": o.termination,
                "verification": o.verification,
                "validation": o.validation,
                "res_u": o.res_u,
                "res_v": o.res_v,
                "res_p": o.res_p,
                "mass_imbalance": o.mass_imbalance,
                "qoi_summary": o.qoi_summary,
                "y_plus_min": o.y_plus_min,
                "y_plus_max": o.y_plus_max,
                "backend_used": o.backend_used,
                "elapsed_ms": o.elapsed_ms
            }),
            None => json!({
                "case_id": case_id,
                "grid_n": self.grid_n,
                "param": self.param_val,
                "max_iterations": self.max_iterations,
                "tolerance": 10.0_f64.powf(self.residual_tol_exp),
                "status": "NotRun",
                "verification": "Unproven",
                "validation": "Unproven"
            }),
        }
    }

    fn poll_workers(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    WorkerMsg::Progress(p) => {
                        self.latest_iter = Some(p.iter);
                        self.history.push(p);
                        if self.history.len() > 4000 {
                            self.history.drain(0..500);
                        }
                    }
                    WorkerMsg::Finished { snapshot, outcome } => {
                        self.status_state = StatusState::Finished {
                            termination: outcome.termination.clone(),
                            iterations: outcome.iterations,
                            elapsed_ms: outcome.elapsed_ms,
                        };
                        let snap = *snapshot;
                        let u_ref = snap
                            .ux
                            .iter()
                            .zip(snap.uy.iter())
                            .map(|(&u, &v)| (u * u + v * v).sqrt())
                            .fold(0.0_f64, f64::max)
                            .max(1e-6);
                        let (rho, mu, k_cond) =
                            if matches!(self.case_choice, CaseChoice::CustomFile) {
                                (
                                    self.custom_fluid.rho,
                                    self.custom_fluid.mu,
                                    self.custom_fluid.k,
                                )
                            } else if matches!(self.case_choice, CaseChoice::DeVahlDavis) {
                                let ra = self.param_val.max(1e2);
                                let pr = 0.71_f64;
                                (1.0, (pr / ra).sqrt(), 1.0 / (ra * pr).sqrt())
                            } else {
                                (1.0, 0.01, 1.0)
                            };
                        let is_dvd = matches!(self.case_choice, CaseChoice::DeVahlDavis);
                        let prof_ctx = ProfileExtractContext {
                            rho,
                            mu,
                            u_ref,
                            k_cond,
                            wall_t_hot: is_dvd.then_some(1.0),
                            wall_t_cold: is_dvd.then_some(0.0),
                            cf_curve: None,
                            nu_curve: None,
                        };
                        self.cached_xy_curves = extract_xy_profiles(
                            &snap.mesh,
                            &snap.ux,
                            &snap.uy,
                            &snap.p,
                            snap.t.as_deref(),
                            Some(&prof_ctx),
                        );
                        if !self
                            .cached_xy_curves
                            .iter()
                            .any(|c| c.id == self.selected_xy_id)
                        {
                            if let Some(first) = self.cached_xy_curves.first() {
                                self.selected_xy_id = first.id.to_owned();
                            }
                        }
                        self.snapshot = Some(snap);
                        self.outcome = Some(outcome);
                        self.viewport.is_preview_only = false;
                        self.viewport.invalidate_texture();
                        self.viewport.request_fit();
                        finished = true;
                    }
                    WorkerMsg::Error(e) => {
                        self.status_state = StatusState::Message(format!("ERROR: {e}"));
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.running = false;
            self.rx = None;
            self.cancel_flag = None;
        }

        let mut gci_done = false;
        if let Some(rx) = &self.gci_rx {
            if let Ok(res) = rx.try_recv() {
                match res {
                    Ok(summary) => {
                        let clean = summary.format_clean(matches!(self.lang, Lang::Fa));
                        self.status_state = StatusState::Message(format!(
                            "{clean} ({})",
                            summary.json_path.display()
                        ));
                        self.last_gci_summary = Some(summary);
                    }
                    Err(e) => {
                        self.status_state = StatusState::Message(format!("GCI error: {e}"));
                    }
                }
                gci_done = true;
            }
        }
        if gci_done {
            self.gci_running = false;
            self.gci_rx = None;
        }

        let mut vortex_done = false;
        let mut vortex_updated = false;
        if let Some(rx) = &self.vortex_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    VortexLiveMsg::Sample {
                        step,
                        total_steps,
                        t,
                        cd,
                        cl,
                        snap,
                    } => {
                        self.vortex_samples.push((t, cd, cl));
                        self.vortex_live_label =
                            format!("step {step}/{total_steps} t={t:.2}s Cd={cd:.3} Cl={cl:.3}");
                        if let Some(s) = snap {
                            self.snapshot = Some(*s);
                            self.viewport.is_preview_only = false;
                            self.viewport.invalidate_texture();
                        }
                        vortex_updated = true;
                    }
                    VortexLiveMsg::Finished {
                        metrics,
                        steps,
                        final_time,
                        max_cfl,
                        mass_imbalance,
                        elapsed_ms,
                        snap,
                    } => {
                        let st_str = metrics
                            .strouhal
                            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.4}"));
                        self.status_state = StatusState::Message(format!(
                            "Vortex finished: steps={steps} t={final_time:.2}s Cd_mean={:.4} Cl_amp={:.4} St={st_str} | {} (Secondary literature range)",
                            metrics.cd_mean, metrics.cl_amp, metrics.status_note
                        ));
                        self.outcome = Some(RunOutcome {
                            case_name: format!("Vortex Shedding (Re={:.0})", self.vortex_re),
                            iterations: steps,
                            converged: metrics.strouhal.is_some(),
                            termination: "TransientCompleted".to_owned(),
                            verification: "Unproven".to_owned(),
                            validation: "SecondaryLitRange".to_owned(),
                            res_u: 0.0,
                            res_v: 0.0,
                            res_p: 0.0,
                            tol_requested: 1e-4,
                            tol_effective: 1e-4,
                            mass_imbalance,
                            backend_used: "CPU-PIMPLE-BDF2".to_owned(),
                            elapsed_ms,
                            qoi_summary: format!(
                                "Cd_mean={:.4} Cl_amp={:.4} St={st_str} max_cfl={max_cfl:.3}",
                                metrics.cd_mean, metrics.cl_amp
                            ),
                            y_plus_min: None,
                            y_plus_max: None,
                        });
                        self.vortex_metrics = Some(metrics);
                        self.snapshot = Some(*snap);
                        self.viewport.is_preview_only = false;
                        self.viewport.invalidate_texture();
                        self.viewport.request_fit();
                        vortex_updated = true;
                        vortex_done = true;
                    }
                    VortexLiveMsg::Error(e) => {
                        self.status_state = StatusState::Message(format!("Vortex ERROR: {e}"));
                        vortex_done = true;
                    }
                }
            }
        }
        if vortex_updated && self.vortex_samples.len() >= 2 {
            self.cached_xy_curves
                .retain(|c| c.id != "cd_t" && c.id != "cl_t");
            self.cached_xy_curves.push(XyCurve {
                kind: XyPlotKind::DragCdT,
                id: "cd_t",
                title_en: "Drag Coefficient Cd(t) on obstacle",
                title_fa: "ضریب درگ Cd(t) روی مانع",
                x_label: "t [s]",
                y_label: "Cd",
                points: self
                    .vortex_samples
                    .iter()
                    .map(|&(t, cd, _)| [t, cd])
                    .collect(),
            });
            self.cached_xy_curves.push(XyCurve {
                kind: XyPlotKind::LiftClT,
                id: "cl_t",
                title_en: "Lift Coefficient Cl(t) on obstacle",
                title_fa: "ضریب لیفت Cl(t) روی مانع",
                x_label: "t [s]",
                y_label: "Cl",
                points: self
                    .vortex_samples
                    .iter()
                    .map(|&(t, _, cl)| [t, cl])
                    .collect(),
            });
            if self.selected_xy_id != "cd_t" && self.selected_xy_id != "cl_t" {
                self.selected_xy_id = "cl_t".to_owned();
            }
            self.bottom_tab = BottomChartTab::XyPlots;
            ctx.request_repaint();
        }
        if vortex_done {
            self.running = false;
            self.vortex_rx = None;
            self.cancel_flag = None;
            self.vortex_live_label.clear();
        }

        let mut ai_done = false;
        if let Some(rx) = &self.byok_rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    AiWorkerMsg::ToolNote(note) => {
                        self.byok_chat.push(("Tool".to_owned(), note));
                    }
                    AiWorkerMsg::AssistantReply(text) => {
                        self.byok_history
                            .push(json!({ "role": "assistant", "content": text }));
                        self.byok_chat.push(("AI".to_owned(), text));
                        ai_done = true;
                    }
                    AiWorkerMsg::NeedsApproval(pending) => {
                        self.pending_tool = Some(pending);
                        ai_done = true;
                    }
                    AiWorkerMsg::Error(e) => {
                        self.byok_chat.push(("Error".to_owned(), e));
                        ai_done = true;
                    }
                }
            }
        }
        if ai_done {
            self.byok_busy = false;
            self.byok_rx = None;
        }

        let mut ollama_done = false;
        if let Some(rx) = &self.ollama_rx {
            if let Ok(res) = rx.try_recv() {
                self.ollama_status = self.lang.t(&res.message_en, &res.message_fa);
                ollama_done = true;
            }
        }
        if ollama_done {
            self.ollama_checking = false;
            self.ollama_rx = None;
        }

        if self.running || self.gci_running || self.byok_busy || self.ollama_checking {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    fn start_vortex_run(&mut self) {
        if self.running {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.history.clear();
        self.vortex_samples.clear();
        self.vortex_metrics = None;
        self.cached_xy_curves.clear();
        self.outcome = None;
        self.vortex_live_label = "step 0".to_owned();
        self.last_case_source = Some(format!(
            "Transient Channel+Block (Re={:.0}, dt={:.3}, steps={})",
            self.vortex_re, self.vortex_dt, self.vortex_steps
        ));
        self.last_case_sha256 = Some(ok_core::sha256_hex(
            format!(
                "vortex:{:.1}:{:.3}:{}",
                self.vortex_re, self.vortex_dt, self.vortex_steps
            )
            .as_bytes(),
        ));
        self.last_fluid_summary = Some(format!(
            "rho=1 kg/m^3, mu={:.5} Pa.s (Re={:.0}, PIMPLE/BDF2)",
            1.0 / self.vortex_re.max(1.0),
            self.vortex_re
        ));
        self.last_bc_lines = vec![
            "inlet -> VelocityInlet (u=1.0, v=0.0)".to_owned(),
            "outlet -> PressureOutlet (p=0 Pa)".to_owned(),
            "obstacle -> NoSlipWall (force-integrated)".to_owned(),
            "wall_bottom/top -> Symmetry".to_owned(),
        ];
        self.running = true;
        self.status_state = StatusState::Running;
        self.cancel_flag = Some(Arc::clone(&cancel));
        self.vortex_rx = Some(rx);
        self.bottom_tab = BottomChartTab::XyPlots;
        self.selected_xy_id = "cl_t".to_owned();
        spawn_vortex_shedding_job(
            self.vortex_re,
            self.vortex_dt,
            self.vortex_steps,
            cancel,
            tx,
        );
    }

    fn start_run(&mut self) {
        if self.running {
            return;
        }
        self.vortex_samples.clear();
        self.vortex_metrics = None;
        self.vortex_live_label.clear();
        let tol = 10.0_f64.powf(self.residual_tol_exp);
        let custom_path_trim = self.custom_path.trim().to_owned();

        if matches!(self.case_choice, CaseChoice::CustomFile) {
            if let (Some(mesh), Some(label)) =
                (self.parametric_mesh.clone(), self.parametric_label.clone())
            {
                let pseudo = PathBuf::from(format!("{label}.parametric"));
                match build_simple_from_custom_msh(
                    &mesh,
                    &pseudo,
                    &self.custom_fluid,
                    &self.custom_patch_bcs,
                    self.max_iterations,
                    tol,
                    &label,
                ) {
                    Ok((_cfg, _bcs, _spec, bc_lines)) => {
                        self.workbench_error = None;
                        self.last_case_source = Some(format!("Parametric Builder: {label}"));
                        self.last_case_sha256 = Some(ok_core::sha256_hex(
                            format!("{label}:{}:{}", mesh.n_cells, self.custom_fluid.mu).as_bytes(),
                        ));
                        self.last_fluid_summary = Some(format!(
                            "rho={} kg/m^3, mu={} Pa.s (energy={})",
                            self.custom_fluid.rho,
                            self.custom_fluid.mu,
                            if self.custom_fluid.solve_energy {
                                "ON"
                            } else {
                                "OFF"
                            }
                        ));
                        self.last_bc_lines = bc_lines;
                    }
                    Err(e) => {
                        self.workbench_error = Some(e.clone());
                        self.status_state = StatusState::Message(e);
                        return;
                    }
                }
                let cancel = Arc::new(AtomicBool::new(false));
                let (tx, rx) = mpsc::channel();
                self.history.clear();
                self.outcome = None;
                self.latest_iter = Some(0);
                self.running = true;
                self.status_state = StatusState::Running;
                self.cancel_flag = Some(Arc::clone(&cancel));
                self.rx = Some(rx);
                let params = self.current_run_params(None, tol);
                spawn_in_memory_mesh_solver_job_with_coord(
                    mesh,
                    label,
                    params,
                    self.custom_fluid.clone(),
                    self.custom_patch_bcs.clone(),
                    self.coord_system,
                    cancel,
                    tx,
                );
                return;
            }
        }

        let is_msh_custom = matches!(self.case_choice, CaseChoice::CustomFile)
            && custom_path_trim.to_ascii_lowercase().ends_with(".msh");
        if is_msh_custom {
            let msh_path = PathBuf::from(&custom_path_trim);
            if self.loaded_mesh_info.is_none() {
                match inspect_gmsh_for_gui(&msh_path) {
                    Ok((snap, info)) => {
                        self.custom_patch_bcs = default_custom_bcs_for_patches(&info.patches);
                        self.last_case_sha256 = sha256_file(&msh_path).ok();
                        self.snapshot = Some(snap);
                        self.viewport.is_preview_only = true;
                        self.viewport.request_fit();
                        self.loaded_mesh_info = Some(info);
                        self.workbench_error = None;
                    }
                    Err(e) => {
                        self.workbench_error = Some(e);
                        return;
                    }
                }
            }
            let Some(info) = &self.loaded_mesh_info else {
                return;
            };
            let mesh = match ok_mesh::gmsh::parse_gmsh_v41_file(&info.path) {
                Ok(m) => m,
                Err(e) => {
                    self.workbench_error = Some(e.to_string());
                    return;
                }
            };
            let case_name = info
                .path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom_msh")
                .to_owned();
            match build_simple_from_custom_msh(
                &mesh,
                &info.path,
                &self.custom_fluid,
                &self.custom_patch_bcs,
                self.max_iterations,
                tol,
                &case_name,
            ) {
                Ok((_cfg, _bcs, _spec, bc_lines)) => {
                    self.workbench_error = None;
                    self.last_case_source = Some(info.path.display().to_string());
                    self.last_case_sha256 = sha256_file(&info.path).ok();
                    self.last_fluid_summary = Some(if self.custom_fluid.solve_energy {
                        format!(
                            "rho={} kg/m^3, mu={} Pa.s, cp={} J/(kg.K), k={} W/(m.K) (energy=ON)",
                            self.custom_fluid.rho,
                            self.custom_fluid.mu,
                            self.custom_fluid.cp,
                            self.custom_fluid.k
                        )
                    } else {
                        format!(
                            "rho={} kg/m^3, mu={} Pa.s (energy=OFF)",
                            self.custom_fluid.rho, self.custom_fluid.mu
                        )
                    });
                    self.last_bc_lines = bc_lines;
                }
                Err(e) => {
                    self.workbench_error = Some(e.clone());
                    self.status_state = StatusState::Message(e);
                    return;
                }
            }
            let cancel = Arc::new(AtomicBool::new(false));
            let (tx, rx) = mpsc::channel();
            self.history.clear();
            self.outcome = None;
            self.latest_iter = Some(0);
            self.running = true;
            self.status_state = StatusState::Running;
            self.cancel_flag = Some(Arc::clone(&cancel));
            self.rx = Some(rx);
            let params = self.current_run_params(Some(info.path.clone()), tol);
            let setup = CustomMshSetup {
                mesh_path: info.path.clone(),
                fluid: self.custom_fluid.clone(),
                patch_bcs: self.custom_patch_bcs.clone(),
            };
            spawn_custom_msh_solver_job_with_coord(params, setup, self.coord_system, cancel, tx);
            return;
        }

        if !matches!(self.case_choice, CaseChoice::CustomFile) {
            let params_tmp = self.current_run_params(None, tol);
            let spec = build_case_spec_from_params(&params_tmp, "generated_structured");
            self.last_case_source = Some(format!(
                "built-in preset {:?} (N={}, param={})",
                self.case_choice, self.grid_n, self.param_val
            ));
            self.last_case_sha256 = Some(ok_core::sha256_hex(
                format!("{:?}:{}:{}", self.case_choice, self.grid_n, self.param_val).as_bytes(),
            ));
            self.last_fluid_summary = Some(format!(
                "rho={} kg/m^3, mu={} Pa.s, cp={} J/(kg.K), k={} W/(m.K)",
                spec.fluid.density_kg_m3,
                spec.fluid.dynamic_viscosity_pa_s,
                spec.fluid.specific_heat_j_kg_k,
                spec.fluid.thermal_conductivity_w_m_k
            ));
            self.last_bc_lines = spec
                .boundaries
                .iter()
                .map(|b| format!("{} -> {:?}", b.patch_name, b.kind))
                .collect();
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.history.clear();
        self.outcome = None;
        self.latest_iter = Some(0);
        self.running = true;
        self.status_state = StatusState::Running;
        self.cancel_flag = Some(Arc::clone(&cancel));
        self.rx = Some(rx);
        let custom_opt = if custom_path_trim.is_empty() {
            None
        } else {
            Some(PathBuf::from(custom_path_trim))
        };
        spawn_solver_job_with_stretch(
            self.current_run_params(custom_opt, tol),
            self.effective_stretch_beta(),
            cancel,
            tx,
        );
    }

    fn current_run_params(&self, custom_path: Option<PathBuf>, residual_tol: f64) -> RunParams {
        RunParams {
            case_choice: self.case_choice,
            custom_path,
            grid_n: self.grid_n,
            param: self.param_val,
            backend_choice: self.backend_choice,
            max_threads: self.max_threads,
            precond_choice: self.precond_choice,
            max_iterations: self.max_iterations,
            residual_tol,
        }
    }

    fn stop_run(&mut self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
            self.status_state = StatusState::Stopping;
        }
    }

    fn build_and_load_parametric_mesh(&mut self) {
        match build_parametric_mesh_for_gui_with_coord(&self.geo_state, self.coord_system) {
            Ok((snap, info, label, fluid, inlet_u)) => {
                let mesh_clone = snap.mesh.clone();
                let mut bcs = default_custom_bcs_for_patches(&info.patches);
                for b in &mut bcs {
                    if b.kind == CustomBcKind::Inlet {
                        b.u = inlet_u;
                        b.v = 0.0;
                    }
                }
                self.case_choice = CaseChoice::CustomFile;
                self.custom_path = format!("<parametric:{}>", self.geo_state.shape.slug());
                self.parametric_mesh = Some(mesh_clone);
                self.parametric_label = Some(label.clone());
                self.custom_fluid = fluid;
                self.custom_patch_bcs = bcs;
                self.loaded_mesh_info = Some(info);
                self.loaded_case_summary = Some(label);
                self.workbench_error = None;
                self.outcome = None;
                self.snapshot = Some(snap);
                self.viewport.is_preview_only = true;
                self.viewport.show_wireframe = true;
                self.viewport.selected_patch = None;
                self.viewport.invalidate_texture();
                self.viewport.request_fit();
                self.status_state = StatusState::Bilingual {
                    en: "Parametric mesh ready — click Start Solve.".to_owned(),
                    fa: "مش پارامتریک ساخته شد — برای حل روی شروع حل بزنید.".to_owned(),
                };
            }
            Err(e) => {
                self.workbench_error = Some(e);
            }
        }
    }

    fn trigger_gci_dialog(&mut self) {
        if self.gci_running {
            return;
        }
        let slug = match self.case_choice {
            CaseChoice::Cavity => "cavity",
            CaseChoice::DeVahlDavis => "de_vahl_davis",
            CaseChoice::Bfs => "bfs",
            _ => "poiseuille_2d",
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(format!("gci_report_{slug}.json"))
            .add_filter("JSON Report", &["json"])
            .save_file()
        {
            let case = self.case_choice;
            let param = self.param_val;
            let base_n = self.grid_n;
            let (tx, rx) = mpsc::channel();
            self.gci_running = true;
            self.gci_rx = Some(rx);
            self.status_state = StatusState::Bilingual {
                en: "Running 3-grid GCI study...".to_owned(),
                fa: "در حال اجرای مطالعه سه-مش GCI...".to_owned(),
            };
            std::thread::spawn(move || {
                let _ = tx.send(run_gui_gci_study(case, param, base_n, &path));
            });
        }
    }

    fn trigger_export_vtu(&mut self, also_pvd: bool) {
        let Some(snap) = self.snapshot.clone() else {
            return;
        };
        let default_name = if also_pvd {
            "ok_cfd_solution.vtu"
        } else {
            "ok_cfd_field.vtu"
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(default_name)
            .add_filter("ParaView VTU", &["vtu"])
            .save_file()
        {
            let msg = match export_snapshot_vtu_pvd(&snap, &path, also_pvd) {
                Ok(p) => format!("Exported {}", p.display()),
                Err(e) => format!("Export failed: {e}"),
            };
            self.status_state = StatusState::Message(msg);
        }
    }

    fn trigger_export_csv(&mut self) {
        let Some(snap) = self.snapshot.clone() else {
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("ok_cfd_results.csv")
            .add_filter("CSV Table", &["csv"])
            .save_file()
        {
            let msg = match export_snapshot_csv(&snap, &path) {
                Ok((main_p, prof_p)) => {
                    if !self.vortex_samples.is_empty() {
                        match export_forces_csv_companion(&self.vortex_samples, &path) {
                            Ok(fp) => format!(
                                "CSV exported: {} + {} + {}",
                                main_p.display(),
                                prof_p.display(),
                                fp.display()
                            ),
                            Err(e) => format!(
                                "CSV exported ({} + {}), forces CSV failed: {e}",
                                main_p.display(),
                                prof_p.display()
                            ),
                        }
                    } else {
                        format!("CSV exported: {} + {}", main_p.display(), prof_p.display())
                    }
                }
                Err(e) => format!("CSV export failed: {e}"),
            };
            self.status_state = StatusState::Message(msg);
        }
    }

    fn trigger_export_html_report(&mut self) {
        let Some(snap) = self.snapshot.clone() else {
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("ok_cfd_report.html")
            .add_filter("Offline HTML Report", &["html"])
            .save_file()
        {
            let q = snap.mesh.inspect_quality();
            let max_u = snap
                .ux
                .iter()
                .zip(snap.uy.iter())
                .map(|(&u, &v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            let hist: Vec<ResidualPoint> = self
                .history
                .iter()
                .map(|p| ResidualPoint {
                    iter: p.iter,
                    res_u: p.res_u,
                    res_v: p.res_v,
                    res_p: p.res_p,
                    res_t: p.res_t,
                    mass_imbalance: p.mass_imbalance,
                })
                .collect();
            let gci_info = self.last_gci_summary.as_ref().map(|g| ReportGciInfo {
                case_name: g.case_name.clone(),
                param_label: g.param_label.clone(),
                grids: g.grids,
                observed_order_p: g.observed_order_p,
                gci_fine_percent: g.gci_fine_percent,
                json_path: g.json_path.display().to_string(),
            });
            let (nu_val, xr_val) = if let Some(o) = &self.outcome {
                let nu = o
                    .qoi_summary
                    .split_whitespace()
                    .find_map(|tok| tok.strip_prefix("Nu_hot="))
                    .and_then(|s| s.parse::<f64>().ok());
                let xr = o
                    .qoi_summary
                    .split_whitespace()
                    .find_map(|tok| tok.strip_prefix("xr/H="))
                    .and_then(|s| s.parse::<f64>().ok());
                (nu, xr)
            } else {
                (None, None)
            };
            let data = match &self.outcome {
                Some(o) => HtmlReportData {
                    lang: match self.lang {
                        Lang::En => ReportLang::En,
                        Lang::Fa => ReportLang::Fa,
                    },
                    release_label: RELEASE_LABEL.to_owned(),
                    internal_version: ok_core::OK_VERSION.to_owned(),
                    title: format!("OK (ok-cfd) — {}", o.case_name),
                    case_name: o.case_name.clone(),
                    case_source: self
                        .last_case_source
                        .clone()
                        .unwrap_or_else(|| snap.case_label.clone()),
                    case_sha256: self
                        .last_case_sha256
                        .clone()
                        .unwrap_or_else(|| "N/A".to_owned()),
                    backend_used: o.backend_used.clone(),
                    fluid_summary: self
                        .last_fluid_summary
                        .clone()
                        .unwrap_or_else(|| "See case configuration".to_owned()),
                    bc_lines: self.last_bc_lines.clone(),
                    mesh_n_cells: snap.mesh.n_cells,
                    mesh_n_nodes: snap.mesh.n_nodes(),
                    mesh_n_internal_faces: snap.mesh.n_internal_faces,
                    mesh_n_boundary_faces: snap.mesh.n_boundary_faces,
                    mesh_quality_status: q.status.as_str().to_owned(),
                    mesh_max_non_orth_deg: q.max_non_orthogonality_deg,
                    mesh_max_skewness: q.max_skewness,
                    mesh_max_aspect_ratio: q.max_aspect_ratio,
                    mesh_gauss_closure_err: q.max_gauss_closure_error,
                    iterations: o.iterations,
                    elapsed_ms: o.elapsed_ms,
                    termination: o.termination.clone(),
                    verification: o.verification.clone(),
                    validation: o.validation.clone(),
                    res_u: o.res_u,
                    res_v: o.res_v,
                    res_p: o.res_p,
                    res_t: self.history.last().map(|p| p.res_t).filter(|&v| v > 0.0),
                    tol_requested: o.tol_requested,
                    tol_effective: o.tol_effective,
                    mass_imbalance: o.mass_imbalance,
                    max_u,
                    qoi_summary: o.qoi_summary.clone(),
                    y_plus_min: o.y_plus_min,
                    y_plus_max: o.y_plus_max,
                    nu_value: nu_val,
                    xr_over_h: xr_val,
                    history: hist,
                    gci: gci_info,
                },
                None => HtmlReportData {
                    lang: match self.lang {
                        Lang::En => ReportLang::En,
                        Lang::Fa => ReportLang::Fa,
                    },
                    release_label: RELEASE_LABEL.to_owned(),
                    internal_version: ok_core::OK_VERSION.to_owned(),
                    title: format!("OK (ok-cfd) — {} (Preview)", snap.case_label),
                    case_name: snap.case_label.clone(),
                    case_source: self
                        .last_case_source
                        .clone()
                        .unwrap_or_else(|| snap.case_label.clone()),
                    case_sha256: self
                        .last_case_sha256
                        .clone()
                        .unwrap_or_else(|| "N/A".to_owned()),
                    backend_used: "Mesh Inspector (Not Run)".to_owned(),
                    fluid_summary: self
                        .last_fluid_summary
                        .clone()
                        .unwrap_or_else(|| "Not solved yet".to_owned()),
                    bc_lines: self.last_bc_lines.clone(),
                    mesh_n_cells: snap.mesh.n_cells,
                    mesh_n_nodes: snap.mesh.n_nodes(),
                    mesh_n_internal_faces: snap.mesh.n_internal_faces,
                    mesh_n_boundary_faces: snap.mesh.n_boundary_faces,
                    mesh_quality_status: q.status.as_str().to_owned(),
                    mesh_max_non_orth_deg: q.max_non_orthogonality_deg,
                    mesh_max_skewness: q.max_skewness,
                    mesh_max_aspect_ratio: q.max_aspect_ratio,
                    mesh_gauss_closure_err: q.max_gauss_closure_error,
                    iterations: 0,
                    elapsed_ms: 0.0,
                    termination: "NotRun".to_owned(),
                    verification: "Unproven".to_owned(),
                    validation: "Unproven".to_owned(),
                    res_u: 0.0,
                    res_v: 0.0,
                    res_p: 0.0,
                    res_t: None,
                    tol_requested: 10.0_f64.powf(self.residual_tol_exp),
                    tol_effective: 10.0_f64.powf(self.residual_tol_exp),
                    mass_imbalance: 0.0,
                    max_u,
                    qoi_summary: format!("cells={}", snap.mesh.n_cells),
                    y_plus_min: None,
                    y_plus_max: None,
                    nu_value: None,
                    xr_over_h: None,
                    history: hist,
                    gci: gci_info,
                },
            };
            let msg = match export_offline_html_report_with_xy(&data, &self.cached_xy_curves, &path)
            {
                Ok(p) => format!("HTML report saved: {}", p.display()),
                Err(e) => format!("HTML report failed: {e}"),
            };
            self.status_state = StatusState::Message(msg);
        }
    }

    fn trigger_open_case(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("OK-CFD Project / Case / Mesh", &["okproj", "json", "msh"])
            .add_filter("OK-CFD Project (.okproj)", &["okproj"])
            .add_filter("OK-CFD Case JSON (.json)", &["json"])
            .add_filter("Gmsh v4.1 Mesh (.msh)", &["msh"])
            .pick_file()
        {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "okproj" {
                self.load_project_from_path(&path);
                return;
            }
            if ext == "msh" {
                self.load_msh_from_path(&path);
                return;
            }
            match load_case_spec_json(&path) {
                Ok((spec, sha)) => {
                    self.case_choice = CaseChoice::CustomFile;
                    self.transient_selected = false;
                    self.custom_path = path.display().to_string();
                    self.max_iterations = (spec.solver.max_iterations as usize).clamp(50, 10000);
                    self.residual_tol_exp =
                        spec.solver.residual_tolerance.log10().clamp(-9.0, -3.0);
                    self.workbench_error = None;
                    self.loaded_mesh_info = None;
                    self.parametric_mesh = None;
                    self.parametric_label = None;
                    self.custom_patch_bcs.clear();
                    self.project_path = None;
                    self.project_dirty = false;
                    self.last_case_sha256 = Some(sha.clone());
                    self.last_case_source = Some(path.display().to_string());
                    self.last_fluid_summary = Some(format!(
                        "rho={} kg/m^3, mu={} Pa.s, cp={} J/(kg.K), k={} W/(m.K)",
                        spec.fluid.density_kg_m3,
                        spec.fluid.dynamic_viscosity_pa_s,
                        spec.fluid.specific_heat_j_kg_k,
                        spec.fluid.thermal_conductivity_w_m_k
                    ));
                    self.last_bc_lines = spec
                        .boundaries
                        .iter()
                        .map(|b| format!("{} -> {:?}", b.patch_name, b.kind))
                        .collect();
                    let short_sha = &sha[..sha.len().min(12)];
                    self.loaded_case_summary = Some(format!(
                        "{} | {:?} | {} BCs | sha={short_sha}",
                        spec.case_name,
                        spec.flow_regime,
                        spec.boundaries.len()
                    ));
                    self.status_state =
                        StatusState::Message(format!("Case loaded: {}", spec.case_name));
                }
                Err(e) => {
                    self.workbench_error = Some(e);
                }
            }
        }
    }

    fn load_project_from_path(&mut self, path: &std::path::Path) {
        match load_okproj(path) {
            Ok(proj) => {
                let c = &proj.case;
                self.coord_system = c.coord_system;
                self.grid_n = c.grid_n.clamp(6, 64);
                self.use_wall_stretch = c.use_wall_stretch;
                if c.stretch_beta >= 1.0 {
                    self.mesh_stretch_beta = c.stretch_beta.clamp(1.0, 2.5);
                }
                self.custom_fluid = CustomFluidConfig {
                    rho: c.fluid.rho,
                    mu: c.fluid.mu,
                    cp: c.fluid.cp,
                    k: c.fluid.k,
                    solve_energy: c.fluid.solve_energy,
                };
                self.custom_patch_bcs = project_bcs_to_custom(&c.patch_bcs);
                self.backend_choice = str_to_backend(&c.solver.backend);
                self.precond_choice = str_to_precond(&c.solver.preconditioner);
                self.max_iterations = c.solver.max_iters.clamp(50, 10000);
                self.residual_tol_exp = c.solver.tol_requested.log10().clamp(-9.0, -3.0);
                self.max_threads = c.solver.max_threads.clamp(1, self.logical_cpus);
                self.transient_selected = c.mode == "transient_vortex";
                if self.transient_selected {
                    self.vortex_re = c.param.clamp(10.0, 2000.0);
                    if let Some(dt) = c.solver.dt {
                        self.vortex_dt = dt.clamp(0.01, 0.5);
                    }
                    if let Some(st) = c.solver.steps {
                        self.vortex_steps = st.clamp(20, 2000);
                    }
                } else {
                    self.param_val = c.param;
                }
                self.loaded_mesh_info = None;
                self.parametric_mesh = None;
                self.parametric_label = None;
                if let Some(pid) = &c.preset_id {
                    if let Some(cc) = preset_id_to_case_choice(pid) {
                        self.case_choice = cc;
                        self.refresh_preset_preview();
                    }
                }
                if let Some(shape_slug) = &c.parametric_shape {
                    if let Some(sh) = crate::worker::ParametricShape::ALL
                        .iter()
                        .copied()
                        .find(|s| s.slug() == shape_slug.as_str())
                    {
                        self.geo_state.shape = sh;
                        if sh == crate::worker::ParametricShape::Bfs {
                            self.geo_state.bfs = ok_mesh::ParametricBfsParams::compact_er1125(12);
                        }
                        self.build_and_load_parametric_mesh();
                    }
                } else if let Some(mp) = &c.mesh_path {
                    let p = PathBuf::from(mp);
                    if p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("msh"))
                        && p.is_file()
                    {
                        self.load_msh_from_path(&p);
                    }
                }
                if let Some(r) = &proj.results {
                    self.outcome = Some(RunOutcome {
                        case_name: r.case_name.clone(),
                        iterations: r.iterations,
                        converged: r.converged,
                        termination: r.termination.clone(),
                        verification: r.verification.clone(),
                        validation: r.validation.clone(),
                        res_u: r.res_u,
                        res_v: r.res_v,
                        res_p: r.res_p,
                        tol_requested: c.solver.tol_requested,
                        tol_effective: r.tol_effective,
                        mass_imbalance: r.mass_imbalance,
                        backend_used: r.backend_used.clone(),
                        elapsed_ms: r.elapsed_ms,
                        qoi_summary: r.qoi_summary.clone(),
                        y_plus_min: r.y_plus_min,
                        y_plus_max: r.y_plus_max,
                    });
                    self.history = r
                        .residuals
                        .iter()
                        .map(|pt| SolveProgress {
                            iter: pt.iter,
                            res_u: pt.res_u,
                            res_v: pt.res_v,
                            res_w: 0.0,
                            res_p: pt.res_p,
                            res_t: pt.res_t,
                            mass_imbalance: pt.mass_imbalance,
                        })
                        .collect();
                    self.vortex_samples = r
                        .force_series
                        .iter()
                        .map(|&[t, cd, cl]| (t, cd, cl))
                        .collect();
                }
                self.workbench_error = None;
                self.project_path = Some(path.to_path_buf());
                self.project_dirty = false;
                self.status_state = StatusState::Bilingual {
                    en: format!("Project loaded: {}", c.case_name),
                    fa: format!("پروژه بارگذاری شد: {}", c.case_name),
                };
            }
            Err(e) => {
                let msg = e.to_string();
                self.workbench_error = Some(msg.clone());
                self.status_state = StatusState::Message(msg);
            }
        }
    }

    fn save_project_to_path(&mut self, path: &std::path::Path) {
        let tol = 10.0_f64.powf(self.residual_tol_exp);
        let case_name = self
            .snapshot
            .as_ref()
            .map_or_else(|| "ok_cfd_project".to_owned(), |s| s.case_label.clone());
        let proj = build_okproj_from_gui(
            self.case_choice,
            self.transient_selected,
            self.coord_system,
            case_name,
            self.grid_n,
            self.param_val,
            self.mesh_stretch_beta,
            self.use_wall_stretch,
            &self.custom_path,
            &self.geo_state,
            self.parametric_mesh.is_some(),
            &self.custom_fluid,
            &self.custom_patch_bcs,
            self.backend_choice,
            self.precond_choice,
            self.max_iterations,
            tol,
            self.max_threads,
            self.vortex_re,
            self.vortex_dt,
            self.vortex_steps,
            self.outcome.as_ref(),
            &self.history,
            &self.vortex_samples,
            &self.cached_xy_curves,
            self.last_gci_summary.as_ref(),
        );
        match save_okproj(&proj, path) {
            Ok(()) => {
                self.workbench_error = None;
                self.project_path = Some(path.to_path_buf());
                self.project_dirty = false;
                self.status_state = StatusState::Bilingual {
                    en: format!("Project saved: {}", path.display()),
                    fa: format!("پروژه ذخیره شد: {}", path.display()),
                };
            }
            Err(e) => {
                self.workbench_error = Some(e.to_string());
                self.status_state = StatusState::Message(e.to_string());
            }
        }
    }

    fn trigger_save_case(&mut self, quick_if_known: bool) {
        if quick_if_known {
            if let Some(existing) = self.project_path.clone() {
                self.save_project_to_path(&existing);
                return;
            }
        }
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("ok_cfd_project.okproj")
            .add_filter("OK-CFD Project (.okproj)", &["okproj"])
            .add_filter("OK-CFD Case JSON (.json)", &["json"])
            .save_file()
        {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "json" {
                let tol = 10.0_f64.powf(self.residual_tol_exp);
                let params = self.current_run_params(None, tol);
                let spec_res = if let Some(info) = &self.loaded_mesh_info {
                    ok_mesh::gmsh::parse_gmsh_v41_file(&info.path)
                        .map_err(|e| e.to_string())
                        .and_then(|m| {
                            let cname = info
                                .path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("custom_msh");
                            build_simple_from_custom_msh(
                                &m,
                                &info.path,
                                &self.custom_fluid,
                                &self.custom_patch_bcs,
                                self.max_iterations,
                                tol,
                                cname,
                            )
                            .map(|(_, _, s, _)| s)
                        })
                } else {
                    let mesh_ref = if self.custom_path.to_ascii_lowercase().ends_with(".msh") {
                        self.custom_path.clone()
                    } else {
                        "meshes/poiseuille_2d_medium.msh".to_owned()
                    };
                    Ok(build_case_spec_from_params(&params, &mesh_ref))
                };
                match spec_res.and_then(|spec| save_case_spec_json(&spec, &path)) {
                    Ok(()) => {
                        self.workbench_error = None;
                        self.loaded_case_summary = Some(format!("Saved: {}", path.display()));
                        self.status_state =
                            StatusState::Message(format!("Case saved: {}", path.display()));
                    }
                    Err(e) => {
                        self.workbench_error = Some(e);
                    }
                }
            } else {
                let target = if ext == "okproj" {
                    path
                } else {
                    path.with_extension("okproj")
                };
                self.save_project_to_path(&target);
            }
        }
    }

    fn load_lab_by_index(&mut self, idx: usize) {
        let Some(lab) = BUILTIN_LABS.get(idx).copied() else {
            return;
        };
        if let Some(p) = lab_okproj_path(&lab) {
            self.load_project_from_path(&p);
            self.labs_drawer_open = false;
            return;
        }
        self.transient_selected = lab.transient_vortex;
        self.coord_system = lab.coord_system;
        self.grid_n = lab.grid_n;
        self.param_val = lab.param;
        if let Some(dt) = lab.dt {
            self.vortex_dt = dt;
        }
        if let Some(st) = lab.steps {
            self.vortex_steps = st;
        }
        if let Some(shape) = lab.parametric_shape {
            self.geo_state.shape = shape;
            if shape == crate::worker::ParametricShape::Bfs {
                self.geo_state.bfs = ok_mesh::ParametricBfsParams::compact_er1125(12);
            }
            self.build_and_load_parametric_mesh();
        } else {
            self.case_choice = lab.case_choice;
            self.loaded_mesh_info = None;
            self.parametric_mesh = None;
            self.parametric_label = None;
            self.refresh_preset_preview();
        }
        self.project_path = None;
        self.project_dirty = false;
        self.labs_drawer_open = false;
        self.status_state = StatusState::Bilingual {
            en: format!("Loaded {}", lab.title_en),
            fa: format!("بارگذاری شد: {}", lab.title_fa),
        };
    }

    fn load_msh_from_path(&mut self, path: &std::path::Path) {
        match inspect_gmsh_for_gui(path) {
            Ok((snap, info)) => {
                self.case_choice = CaseChoice::CustomFile;
                self.transient_selected = false;
                self.custom_path = path.display().to_string();
                self.status_state = StatusState::Message(format!(
                    "MeshLoaded | {} cells | quality={}",
                    info.n_cells, info.quality_status
                ));
                self.snapshot = Some(snap);
                self.viewport.is_preview_only = true;
                self.viewport.show_wireframe = true;
                self.viewport.selected_patch = None;
                self.viewport.invalidate_texture();
                self.viewport.request_fit();
                self.workbench_error = None;
                self.loaded_case_summary = None;
                self.outcome = None;
                self.custom_patch_bcs = default_custom_bcs_for_patches(&info.patches);
                self.parametric_mesh = None;
                self.parametric_label = None;
                self.project_dirty = true;
                self.last_case_sha256 = sha256_file(path).ok();
                self.last_case_source = Some(path.display().to_string());
                self.loaded_mesh_info = Some(info);
                self.active_tab = RibbonTab::PhysicsBcs;
            }
            Err(e) => {
                self.workbench_error = Some(e);
            }
        }
    }

    fn trigger_load_msh(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Gmsh v4.1 Mesh", &["msh"])
            .pick_file()
        {
            self.load_msh_from_path(&path);
        }
    }

    fn send_byok_message(&mut self, user_text: String) {
        let trimmed = user_text.trim().to_owned();
        if trimmed.is_empty() || self.byok_busy {
            return;
        }
        if self.byok_provider.requires_key() && self.byok_key.is_empty() {
            self.byok_chat.push((
                "Error".to_owned(),
                self.lang.t(
                    "Enter an API key (RAM-only) or switch to Ollama (Local).",
                    "کلید API را وارد کنید (فقط در RAM) یا Ollama محلی را انتخاب کنید.",
                ),
            ));
            return;
        }
        self.byok_history
            .push(json!({ "role": "user", "content": trimmed }));
        self.byok_chat.push(("You".to_owned(), trimmed));
        self.byok_prompt.clear();
        self.pending_tool = None;
        self.byok_busy = true;
        let (tx, rx) = mpsc::channel();
        self.byok_rx = Some(rx);
        spawn_byok_turn(
            ByokRequest {
                base_url: self.byok_base_url.clone(),
                model: self.byok_model.clone(),
                api_key: self.byok_key.clone(),
                requires_key: self.byok_provider.requires_key(),
                workspace_root: self.mcp_workspace_root.clone(),
                snapshot_json: self.live_snapshot_json(),
                messages: self.byok_history.clone(),
            },
            tx,
        );
    }

    fn approve_pending_tool(&mut self) {
        let Some(pending) = self.pending_tool.take() else {
            return;
        };
        self.byok_busy = true;
        let (tx, rx) = mpsc::channel();
        self.byok_rx = Some(rx);
        spawn_approved_tool(
            ByokRequest {
                base_url: self.byok_base_url.clone(),
                model: self.byok_model.clone(),
                api_key: self.byok_key.clone(),
                requires_key: self.byok_provider.requires_key(),
                workspace_root: self.mcp_workspace_root.clone(),
                snapshot_json: self.live_snapshot_json(),
                messages: self.byok_history.clone(),
            },
            pending,
            tx,
        );
    }

    fn handle_ribbon_action(&mut self, ctx: &egui::Context, act: RibbonAction) {
        match act {
            RibbonAction::None => {}
            RibbonAction::OpenCase => self.trigger_open_case(),
            RibbonAction::SaveCase => self.trigger_save_case(false),
            RibbonAction::LoadMsh => self.trigger_load_msh(),
            RibbonAction::FitView => self.viewport.request_fit(),
            RibbonAction::ToggleVvDrawer => {
                self.vv_drawer_open = !self.vv_drawer_open;
                if self.vv_drawer_open && self.vv_entries.is_empty() {
                    self.vv_entries = load_vv_matrix();
                }
            }
            RibbonAction::ToggleLabsDrawer => {
                self.labs_drawer_open = !self.labs_drawer_open;
            }
            RibbonAction::ToggleAiHub => self.ai_hub_open = !self.ai_hub_open,
            RibbonAction::ToggleTheme => {
                self.theme.toggle();
                apply_theme(ctx, self.theme);
                self.viewport.invalidate_texture();
            }
            RibbonAction::ToggleLang => self.lang.toggle(),
            RibbonAction::ToggleGeoBuilder => self.geo_builder_open = !self.geo_builder_open,
            RibbonAction::BuildParametricMesh => {
                self.transient_selected = false;
                self.build_and_load_parametric_mesh();
                self.project_dirty = true;
            }
            RibbonAction::StartSolve => {
                if self.transient_selected {
                    self.start_vortex_run();
                } else {
                    self.start_run();
                }
                self.project_dirty = true;
            }
            RibbonAction::StopSolve => self.stop_run(),
            RibbonAction::SelectVortexTransient => {
                self.transient_selected = true;
                self.geo_state.shape = crate::worker::ParametricShape::ChannelBlock;
                self.geo_state.block = ok_mesh::ChannelBlockParams {
                    channel_len: 18.0,
                    channel_height: 8.0,
                    block_x: 4.0,
                    block_width: 1.0,
                    block_height: 1.0,
                    block_y_bottom: Some(3.5),
                    nx: 88,
                    ny: 48,
                    stretch_y: 0.0,
                };
                self.build_and_load_parametric_mesh();
                self.project_dirty = true;
            }
            RibbonAction::StartVortex => {
                self.transient_selected = true;
                self.start_vortex_run();
                self.project_dirty = true;
            }
            RibbonAction::RunGci => self.trigger_gci_dialog(),
            RibbonAction::ExportCsv => self.trigger_export_csv(),
            RibbonAction::ExportHtml => self.trigger_export_html_report(),
            RibbonAction::ExportVtu => self.trigger_export_vtu(false),
            RibbonAction::ExportPvd => self.trigger_export_vtu(true),
            RibbonAction::SelectConvergenceTab => self.bottom_tab = BottomChartTab::Convergence,
            RibbonAction::SelectXyTab => self.bottom_tab = BottomChartTab::XyPlots,
            RibbonAction::CaseChanged => {
                self.transient_selected = false;
                self.loaded_mesh_info = None;
                self.parametric_mesh = None;
                self.parametric_label = None;
                if matches!(self.case_choice, CaseChoice::PipeAxisym) {
                    self.coord_system = CoordinateSystem::Axisymmetric2D;
                } else if !matches!(self.case_choice, CaseChoice::CustomFile) {
                    self.coord_system = CoordinateSystem::Planar2D;
                }
                self.project_dirty = true;
                self.refresh_preset_preview();
            }
            RibbonAction::PresetApplied | RibbonAction::StretchChanged => {
                self.project_dirty = true;
                self.refresh_preset_preview();
            }
            RibbonAction::FieldChanged | RibbonAction::MeshQualityChanged => {
                self.viewport.invalidate_texture();
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let (ctrl_s, ctrl_o, ctrl_r) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            (
                ctrl && i.key_pressed(egui::Key::S),
                ctrl && i.key_pressed(egui::Key::O),
                ctrl && i.key_pressed(egui::Key::R),
            )
        });
        if ctrl_s {
            self.trigger_save_case(true);
        } else if ctrl_o {
            self.trigger_open_case();
        } else if ctrl_r && !self.running {
            if self.transient_selected {
                self.start_vortex_run();
            } else {
                self.start_run();
            }
        }
    }
}

impl eframe::App for OkGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_workers(ctx);
        self.handle_shortcuts(ctx);
        self.sync_window_title(ctx);
        let l = self.lang;
        let pal = Palette::for_mode(self.theme);
        let iter_lbl = self.live_iter_label();

        // Real mesh quality metrics for BOTH structured presets and imported/parametric meshes
        let live_mesh_q = self.snapshot.as_ref().map(|s| s.mesh.inspect_quality());
        let live_q_map = self.snapshot.as_ref().map(|s| s.mesh.cell_quality_map());
        let mesh_q_status = live_mesh_q.map(|q| q.status.as_str());
        let mesh_no_deg = live_mesh_q.map(|q| q.max_non_orthogonality_deg);
        let mesh_skew = live_mesh_q.map(|q| q.max_skewness);
        let mesh_q_summary = live_q_map.as_ref().map(|qm| {
            format!(
                "AR_max={:.1} mean_no={:.1}° poor(no>45°:{}, sk>0.7:{})",
                qm.max_aspect_ratio,
                qm.mean_non_orth_deg,
                qm.poor_non_orth_count,
                qm.poor_skew_count
            )
        });

        // 1. Top Quick Access Toolbar + 5-tab CommandManager Ribbon
        let ribbon_act = draw_ribbon(
            ctx,
            &mut RibbonState {
                lang: l,
                theme: self.theme,
                release_label: RELEASE_LABEL,
                active_tab: &mut self.active_tab,
                case_choice: &mut self.case_choice,
                coord_system: &mut self.coord_system,
                geo_builder_open: &mut self.geo_builder_open,
                grid_n: &mut self.grid_n,
                param_val: &mut self.param_val,
                backend_choice: &mut self.backend_choice,
                precond_choice: &mut self.precond_choice,
                max_threads: &mut self.max_threads,
                logical_cpus: self.logical_cpus,
                max_iterations: &mut self.max_iterations,
                residual_tol_exp: &mut self.residual_tol_exp,
                advanced_open: &mut self.advanced_open,
                running: self.running,
                gci_running: self.gci_running,
                has_snapshot: self.snapshot.is_some(),
                has_temperature: self.snapshot.as_ref().and_then(|s| s.t.as_ref()).is_some(),
                field_kind: &mut self.viewport.field_kind,
                show_vectors: &mut self.viewport.show_vectors,
                show_wireframe: &mut self.viewport.show_wireframe,
                smooth_contour: &mut self.viewport.smooth_contour,
                convergence_tab_active: self.bottom_tab == BottomChartTab::Convergence,
                vv_open: self.vv_drawer_open,
                labs_open: self.labs_drawer_open,
                ai_open: self.ai_hub_open,
                is_dirty: self.project_dirty,
                transient_selected: self.transient_selected,
                selected_patch: self.viewport.selected_patch.as_deref(),
                mesh_cells: self.snapshot.as_ref().map(|s| s.mesh.n_cells),
                mesh_quality: mesh_q_status,
                mesh_non_orth_deg: mesh_no_deg,
                mesh_skewness: mesh_skew,
                mesh_quality_summary: mesh_q_summary.as_deref(),
                use_wall_stretch: &mut self.use_wall_stretch,
                mesh_stretch_beta: &mut self.mesh_stretch_beta,
                vortex_re: &mut self.vortex_re,
                vortex_dt: &mut self.vortex_dt,
                vortex_steps: &mut self.vortex_steps,
                live_iter_label: &iter_lbl,
            },
        );
        self.handle_ribbon_action(ctx, ribbon_act);

        // 2. Bottom Status Bar (live probe, progress bar, cells, CPU/GPU, SI units, V/V badges)
        let (verif_raw, valid_raw, backend_short) = match &self.outcome {
            Some(o) => (
                o.verification.as_str(),
                o.validation.as_str(),
                o.backend_used.as_str(),
            ),
            None => (
                "Unproven",
                "Unproven",
                match self.backend_choice {
                    BackendChoice::GpuFirst => "GPU-First",
                    BackendChoice::Auto => "Auto (CPU/GPU)",
                    BackendChoice::Cpu => "CPU (f64, AMG)",
                },
            ),
        };
        let status_str = self.status_text();
        draw_status_bar(
            ctx,
            l,
            &pal,
            &StatusBarInput {
                status_text: &status_str,
                running: self.running,
                progress_frac: self.progress_fraction(),
                probe: self.viewport.last_probe,
                cursor_world: self.viewport.last_cursor_world,
                n_cells: self.snapshot.as_ref().map(|s| s.mesh.n_cells),
                backend_label: backend_short,
                verification: verif_raw,
                validation: valid_raw,
                is_preview_only: self.viewport.is_preview_only,
            },
        );

        // 3. FIXED LEFT FeatureManager Model Tree + Contextual PropertyManager
        debug_assert!(sidebar_is_left(l) && FIXED_SIDEBAR_SIDE == "LEFT");
        let patch_names: Vec<String> = self
            .snapshot
            .as_ref()
            .map(|s| {
                s.mesh
                    .patches
                    .iter()
                    .filter(|p| !crate::worker::is_empty_2d_patch(&p.name))
                    .map(|p| p.name.clone())
                    .collect()
            })
            .unwrap_or_default();
        let has_outlet_warn = !self.custom_patch_bcs.is_empty()
            && !self
                .custom_patch_bcs
                .iter()
                .any(|b| b.kind == CustomBcKind::Outlet);
        let geo_summary = self
            .snapshot
            .as_ref()
            .map_or_else(|| "—".to_owned(), |s| s.case_label.clone());
        let fluid_summary = self.last_fluid_summary.clone().unwrap_or_else(|| {
            format!("rho={} mu={}", self.custom_fluid.rho, self.custom_fluid.mu)
        });
        let tol_val = 10.0_f64.powf(self.residual_tol_exp);
        let tree_nodes = compute_model_tree_nodes_with_skew(
            &ModelTreeStatusInput {
                has_geometry: self.snapshot.is_some(),
                geometry_summary: &geo_summary,
                mesh_cells: self.snapshot.as_ref().map(|s| s.mesh.n_cells),
                mesh_max_non_orth_deg: mesh_no_deg,
                fluid_summary: &fluid_summary,
                has_valid_fluid: self.custom_fluid.rho > 0.0 && self.custom_fluid.mu > 0.0,
                bc_count: patch_names.len(),
                has_outlet_warning: has_outlet_warn,
                tol_value: tol_val,
                running: self.running,
                outcome: self.outcome.as_ref(),
                active_tab: self.active_tab,
            },
            mesh_skew,
        );

        let side_frame = egui::Frame::new()
            .fill(pal.panel_bg)
            .stroke(Stroke::new(1.0_f32, pal.border))
            .inner_margin(Margin::symmetric(8, 6));
        egui::SidePanel::left("ok_model_tree")
            .frame(side_frame)
            .resizable(false)
            .exact_width(304.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let evt = draw_model_tree(
                        ui,
                        l,
                        &pal,
                        &tree_nodes,
                        &mut self.tree_expanded,
                        &patch_names,
                        self.viewport.selected_patch.as_deref(),
                    );
                    match evt {
                        ModelTreeEvent::None => {}
                        ModelTreeEvent::SelectNode(kind) => {
                            self.active_tab = kind.target_tab();
                            if kind == ModelTreeNodeKind::Geometry
                                && self.loaded_mesh_info.is_some()
                            {
                                self.geo_builder_open = true;
                            }
                        }
                        ModelTreeEvent::SelectPatch(pname) => {
                            self.viewport.selected_patch = Some(pname);
                            self.active_tab = RibbonTab::PhysicsBcs;
                        }
                    }

                    if let Some(err) = &self.workbench_error {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(l.t_wrap(
                                &format!("Workbench Error: {err}"),
                                &format!("خطای فایل کیس/مش: {err}"),
                                34,
                            ))
                            .small()
                            .color(pal.danger),
                        );
                    }

                    if self.geo_builder_open {
                        ui.add_space(6.0);
                        if draw_geometry_builder_card(ui, l, &pal, &mut self.geo_state) {
                            self.build_and_load_parametric_mesh();
                        }
                    }

                    if let Some(info) = &self.loaded_mesh_info {
                        ui.add_space(6.0);
                        draw_custom_bc_card(
                            ui,
                            l,
                            &pal,
                            info,
                            &mut self.custom_fluid,
                            &mut self.custom_patch_bcs,
                            &mut self.viewport.selected_patch,
                        );
                    }

                    // Compact Smart Advisor card
                    ui.add_space(8.0);
                    let force_gpu = matches!(self.precond_choice, PrecondChoice::GpuPcg)
                        && !matches!(self.backend_choice, BackendChoice::Cpu);
                    egui::Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(1.0_f32, pal.border))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::same(6))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(l.t("Smart Advisor", "مشاور هوشمند"))
                                    .small()
                                    .strong()
                                    .color(pal.accent_text),
                            );
                            ui.label(
                                RichText::new(backend_explanation(
                                    l,
                                    self.case_choice,
                                    self.grid_n,
                                    self.backend_choice,
                                    force_gpu,
                                ))
                                .small()
                                .color(pal.text_primary),
                            );
                            if let Some(o) = &self.outcome {
                                for w in post_solve_warnings(l, o, tol_val) {
                                    ui.label(RichText::new(w).small().color(pal.warning));
                                }
                            }
                        });

                    if let Some(m) = &self.vortex_metrics {
                        ui.add_space(6.0);
                        let st = m
                            .strouhal
                            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.4}"));
                        let dr = m
                            .decay_ratio
                            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.3}"));
                        ui.label(
                            RichText::new(format!(
                                "Cd={:.4} Cl_amp={:.4} St={st} dr={dr} (cycles={})",
                                m.cd_mean, m.cl_amp, m.n_cycles
                            ))
                            .monospace()
                            .small()
                            .color(pal.success),
                        );
                    }

                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!("GPU: {}", self.adapter_label))
                            .small()
                            .color(pal.success),
                    );
                    ui.label(
                        RichText::new(format!("Font: {}", self.font_source))
                            .small()
                            .color(pal.text_secondary),
                    );
                });
            });

        // 4. Central Interactive CAD/CFD Viewport + Bottom Convergence/XY Plot Tabs
        let central_frame = egui::Frame::new()
            .fill(pal.canvas_bg)
            .inner_margin(Margin::symmetric(8, 6));
        egui::CentralPanel::default()
            .frame(central_frame)
            .show(ctx, |ui| {
                let vp_act = draw_interactive_viewport(
                    ctx,
                    ui,
                    l,
                    &pal,
                    &mut self.viewport,
                    self.snapshot.as_ref(),
                    self.running,
                    self.latest_iter.unwrap_or(0),
                    self.max_iterations,
                );
                if let ViewportAction::PickedPatch(pname) = vp_act {
                    self.active_tab = RibbonTab::PhysicsBcs;
                    self.tree_expanded[3] = true;
                    self.status_state = StatusState::Bilingual {
                        en: format!("Selected boundary: {pname}"),
                        fa: format!("مرز انتخاب شد: {pname}"),
                    };
                }
                ui.add_space(6.0);
                draw_charts_panel(
                    ui,
                    l,
                    &pal,
                    &mut self.bottom_tab,
                    &self.history,
                    &self.cached_xy_curves,
                    &mut self.selected_xy_id,
                );
            });

        // 5. Optional modal drawers
        if self.vv_drawer_open {
            draw_vv_drawer(ctx, l, &pal, &mut self.vv_drawer_open, &mut self.vv_entries);
        }
        if self.labs_drawer_open {
            if let Some(lab_idx) = draw_lab_manual_drawer(ctx, l, &pal, &mut self.labs_drawer_open)
            {
                self.load_lab_by_index(lab_idx);
            }
        }
        if self.ai_hub_open {
            let ai_act = draw_ai_hub_drawer(
                ctx,
                l,
                &pal,
                &mut AiHubView {
                    open: &mut self.ai_hub_open,
                    tab: &mut self.ai_tab,
                    exe_path: &self.exe_path,
                    mcp_workspace_root: &mut self.mcp_workspace_root,
                    mcp_client: &mut self.mcp_client,
                    mcp_status: &mut self.mcp_status,
                    byok_provider: &mut self.byok_provider,
                    byok_base_url: &mut self.byok_base_url,
                    byok_model: &mut self.byok_model,
                    byok_key: &mut self.byok_key,
                    byok_prompt: &mut self.byok_prompt,
                    byok_chat: &self.byok_chat,
                    byok_busy: self.byok_busy,
                    pending_tool: &mut self.pending_tool,
                    ollama_status: &self.ollama_status,
                    ollama_checking: self.ollama_checking,
                },
            );
            match ai_act {
                AiHubAction::None => {}
                AiHubAction::SendMessage(msg) => self.send_byok_message(msg),
                AiHubAction::ApprovePending => self.approve_pending_tool(),
                AiHubAction::CheckOllama => {
                    if !self.ollama_checking {
                        self.ollama_checking = true;
                        let (tx, rx) = mpsc::channel();
                        self.ollama_rx = Some(rx);
                        spawn_ollama_check(self.byok_base_url.clone(), tx);
                    }
                }
            }
        }
    }
}

/// Launch the interactive desktop GUI (`eframe` + `wgpu`).
pub fn run_gui() -> Result<(), String> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title(format!(
            "OK (ok-cfd {RELEASE_LABEL}) — CAD/CFD Student Workbench"
        ))
        .with_inner_size([1380.0, 860.0])
        .with_min_inner_size([980.0, 650.0]);
    if let Ok(icon) = load_window_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "ok-cfd",
        options,
        Box::new(|cc| Ok(Box::new(OkGuiApp::new(cc)))),
    )
    .map_err(|e| format!("GUI failed: {e}"))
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
