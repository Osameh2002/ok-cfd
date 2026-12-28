//! Main `eframe`/`egui` + `wgpu` UI (`OkGuiApp`) with **fixed left sidebar**, natural bilingual
//! copy (`EN` / `FA`), `Smart Advisor`, `Smooth`/`Cell` contour toggle, `rfd` Save dialogs for
//! `GCI`/`.vtu`/`.pvd`, and the collapsible `AI & Agent Hub` (`MCP Connect` + RAM-only `BYOK`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use egui::{Color32, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2};
use ok_solver::SolveProgress;
use serde_json::{json, Value};

use crate::advisor::{backend_explanation, post_solve_warnings, preset_values, SolverPreset};
use crate::ai_hub::{
    build_mcp_config_json, default_workspace_root, is_broad_workspace_root, run_mcp_self_test,
    spawn_approved_tool, spawn_byok_turn, AiWorkerMsg, ByokProvider, ByokRequest, McpClientKind,
    PendingToolCall, SecretKey,
};
use crate::fa_bidi;
use crate::i18n::{sidebar_is_left, Lang, FIXED_SIDEBAR_SIDE};
use crate::viewport::{
    build_contour_image, paint_colorbar, paint_mesh_wireframe, paint_velocity_vectors, FieldKind,
    FieldSnapshot,
};
use crate::worker::{
    build_case_spec_from_params, build_parametric_mesh_for_gui, build_simple_from_custom_msh,
    default_custom_bcs_for_patches, export_offline_html_report_with_xy, export_snapshot_csv,
    export_snapshot_vtu_pvd, inspect_gmsh_for_gui, is_empty_2d_patch, load_case_spec_json,
    run_gui_gci_study, save_case_spec_json, spawn_custom_msh_solver_job,
    spawn_in_memory_mesh_solver_job, spawn_solver_job, BackendChoice, CaseChoice, CustomBcKind,
    CustomFluidConfig, CustomMshSetup, CustomPatchBc, GuiGciSummary, LoadedMeshInfo,
    ParametricBuilderState, ParametricShape, PrecondChoice, RunOutcome, RunParams, WorkerMsg,
};
use ok_core::{sha256_file, verify_dataset_source_hash, SourceStatus, ValidationDataset};
use ok_io::{
    extract_xy_profiles, HtmlReportData, ProfileExtractContext, ReportGciInfo, ReportLang,
    ResidualPoint, XyCurve,
};

const ICON_RGBA_64: &[u8] = include_bytes!("../../../assets/ok-cfd-icon-64.rgba");
const ICON_DIM: u32 = 64;

/// Load the embedded Clean-Room 64×64 `OK` window/taskbar icon (zero external decoder deps).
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

fn load_persian_font_bytes() -> Option<(String, Vec<u8>)> {
    for path in FONT_CANDIDATES {
        if let Ok(bytes) = std::fs::read(path) {
            return Some(((*path).to_owned(), bytes));
        }
    }
    None
}

fn install_fonts(ctx: &egui::Context) -> Option<String> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AiTab {
    McpConnect,
    ByokCopilot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomChartTab {
    Convergence,
    XyPlots,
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

#[derive(Debug, Clone)]
struct VvDatasetRow {
    name: String,
    source_status: String,
    sha_state: String,
    doi_or_url: String,
}

fn find_validation_root() -> Option<PathBuf> {
    let mut candidates = vec![PathBuf::from("validation")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("validation"));
            candidates.push(dir.join("../../validation"));
        }
    }
    candidates.push(PathBuf::from(r"E:\ok-cfd\validation"));
    candidates.into_iter().find(|p| p.join("datasets").is_dir())
}

fn load_vv_matrix() -> Vec<VvDatasetRow> {
    let Some(val_root) = find_validation_root() else {
        return Vec::new();
    };
    let repo_root = val_root
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut paths: Vec<PathBuf> = std::fs::read_dir(val_root.join("datasets"))
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    let mut rows = Vec::new();
    for p in paths {
        if let Ok(ds) = ValidationDataset::from_json_file(&p) {
            let actual = verify_dataset_source_hash(&ds, &repo_root);
            let sha_state = match (&ds.sha256, &actual) {
                (Some(exp), Some(act)) if exp.eq_ignore_ascii_case(act) => "MATCH",
                (Some(_), Some(_)) => "MISMATCH",
                (Some(_), None) => "FILE_MISSING",
                (None, _) => "NOT_LOCKED",
            };
            let status_label = match ds.source_status {
                SourceStatus::LockedPrimary if sha_state == "MATCH" => "LOCKED_PRIMARY",
                SourceStatus::LockedPrimary => "LOCKED_PRIMARY (SHA MISMATCH)",
                SourceStatus::SecondaryBenchmark => "Unproven (SECONDARY_BENCHMARK)",
                SourceStatus::PendingPrimarySource => "Unproven (PENDING_PRIMARY_SOURCE)",
            };
            rows.push(VvDatasetRow {
                name: ds.name,
                source_status: status_label.to_owned(),
                sha_state: sha_state.to_owned(),
                doi_or_url: ds.doi_or_url,
            });
        }
    }
    rows
}

/// Complete GUI application state.
pub struct OkGuiApp {
    lang: Lang,
    font_source: String,
    adapter_label: String,
    logical_cpus: usize,
    exe_path: String,

    // Setup state
    case_choice: CaseChoice,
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
    bottom_tab: BottomChartTab,
    cached_xy_curves: Vec<XyCurve>,
    selected_xy_id: String,
    workbench_error: Option<String>,
    grid_n: usize,
    param_val: f64,
    backend_choice: BackendChoice,
    max_threads: usize,
    precond_choice: PrecondChoice,
    max_iterations: usize,
    residual_tol_exp: f64,

    // Live run state
    running: bool,
    latest_iter: Option<usize>,
    cancel_flag: Option<Arc<AtomicBool>>,
    rx: Option<Receiver<WorkerMsg>>,
    history: Vec<SolveProgress>,
    outcome: Option<RunOutcome>,
    status_state: StatusState,
    gci_running: bool,
    gci_rx: Option<Receiver<Result<crate::worker::GuiGciSummary, String>>>,

    // GPU visualization state
    snapshot: Option<FieldSnapshot>,
    field_kind: FieldKind,
    show_vectors: bool,
    show_wireframe: bool,
    smooth_contour: bool,
    contour_tex: Option<TextureHandle>,
    contour_dirty: bool,
    contour_vmin: f64,
    contour_vmax: f64,
    contour_label: &'static str,

    // V&V Matrix drawer state
    vv_drawer_open: bool,
    vv_entries: Vec<VvDatasetRow>,

    // AI & Agent Hub drawer state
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
    byok_chat: Vec<(String, String)>, // (role_label, display_text)
    byok_history: Vec<Value>,
    byok_busy: bool,
    byok_rx: Option<Receiver<AiWorkerMsg>>,
    pending_tool: Option<PendingToolCall>,
}

/// Format the live iteration counter shown in the top bar, status line, and stale-contour banner.
#[must_use]
pub fn format_iter_label(cur_iter: usize, max_iters: usize) -> String {
    format!("iter {cur_iter} / {max_iters}")
}

/// Format the stale-contour banner displayed over a previous snapshot while solving a new case.
#[must_use]
pub fn format_stale_contour_banner(
    lang: Lang,
    prev_case: &str,
    cur_iter: usize,
    max_iters: usize,
) -> String {
    let it_lbl = format_iter_label(cur_iter, max_iters);
    lang.t(
        &format!("Previous view ({prev_case}) — solving new case...  {it_lbl}"),
        &format!("نمای قبلی — در حال حل کیس جدید... ({prev_case})  {it_lbl}"),
    )
}

/// Format the completed solve status line (shapes Persian **exactly once**, preventing `هدش ارگمه`).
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

/// Format the Tier 3 footer inside the `V&V Matrix` window with proper Persian wrapping/BiDi.
#[must_use]
pub fn format_vv_tier3_footer(lang: Lang) -> String {
    lang.t_wrap(
        "Tier 3 (OpenFOAM): run `ok-cfd validate-tier2` to probe PATH/WSL (BLOCKED when absent).",
        "لایه Tier 3 (OpenFOAM): برای بررسی PATH و WSL از دستور ok-cfd validate-tier2 استفاده کنید (در صورت نبودن: BLOCKED).",
        60,
    )
}

impl OkGuiApp {
    #[must_use]
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let font_source = install_fonts(&cc.egui_ctx)
            .unwrap_or_else(|| "default_fonts (no system Persian TTF found)".to_owned());

        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = Color32::from_rgb(20, 23, 30);
        visuals.panel_fill = Color32::from_rgb(25, 29, 38);
        cc.egui_ctx.set_visuals(visuals);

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

        Self {
            lang: Lang::En,
            font_source,
            adapter_label,
            logical_cpus,
            exe_path,
            case_choice: CaseChoice::Poiseuille2D,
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
            workbench_error: None,
            grid_n: 16,
            param_val: 100.0,
            backend_choice: BackendChoice::GpuFirst,
            max_threads: 2,
            precond_choice: PrecondChoice::Amg,
            max_iterations: 2000,
            residual_tol_exp: -6.0,
            running: false,
            latest_iter: None,
            cancel_flag: None,
            rx: None,
            history: Vec::new(),
            outcome: None,
            status_state: StatusState::Ready,
            gci_running: false,
            gci_rx: None,
            snapshot: None,
            field_kind: FieldKind::VelocityMag,
            show_vectors: true,
            show_wireframe: false,
            smooth_contour: true,
            contour_tex: None,
            contour_dirty: false,
            contour_vmin: 0.0,
            contour_vmax: 1.0,
            contour_label: "|u| [m/s]",
            vv_drawer_open: false,
            vv_entries: Vec::new(),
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
        }
    }

    fn live_iter_label(&self) -> String {
        format_iter_label(self.latest_iter.unwrap_or(0), self.max_iterations)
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
                        // Store raw unshaped status fields so switching EN/FA never double-shapes.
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
                        self.contour_dirty = true;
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

        if self.running || self.gci_running || self.byok_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    fn start_run(&mut self) {
        if self.running {
            return;
        }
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
                let params = RunParams {
                    case_choice: self.case_choice,
                    custom_path: None,
                    grid_n: self.grid_n,
                    param: self.param_val,
                    backend_choice: self.backend_choice,
                    max_threads: self.max_threads,
                    precond_choice: self.precond_choice,
                    max_iterations: self.max_iterations,
                    residual_tol: tol,
                };
                spawn_in_memory_mesh_solver_job(
                    mesh,
                    label,
                    params,
                    self.custom_fluid.clone(),
                    self.custom_patch_bcs.clone(),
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
            // Pre-validate patch BCs and fluid properties before spawning worker.
            let mesh_check = ok_mesh::gmsh::parse_gmsh_v41_file(&info.path);
            let mesh = match mesh_check {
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

            let params = RunParams {
                case_choice: self.case_choice,
                custom_path: Some(info.path.clone()),
                grid_n: self.grid_n,
                param: self.param_val,
                backend_choice: self.backend_choice,
                max_threads: self.max_threads,
                precond_choice: self.precond_choice,
                max_iterations: self.max_iterations,
                residual_tol: tol,
            };
            let setup = CustomMshSetup {
                mesh_path: info.path.clone(),
                fluid: self.custom_fluid.clone(),
                patch_bcs: self.custom_patch_bcs.clone(),
            };
            spawn_custom_msh_solver_job(params, setup, cancel, tx);
            return;
        }

        // Capture provenance metadata for preset / .json solves for offline HTML report.
        if !matches!(self.case_choice, CaseChoice::CustomFile) {
            let params_tmp = RunParams {
                case_choice: self.case_choice,
                custom_path: None,
                grid_n: self.grid_n,
                param: self.param_val,
                backend_choice: self.backend_choice,
                max_threads: self.max_threads,
                precond_choice: self.precond_choice,
                max_iterations: self.max_iterations,
                residual_tol: tol,
            };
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

        let params = RunParams {
            case_choice: self.case_choice,
            custom_path: if custom_path_trim.is_empty() {
                None
            } else {
                Some(PathBuf::from(custom_path_trim))
            },
            grid_n: self.grid_n,
            param: self.param_val,
            backend_choice: self.backend_choice,
            max_threads: self.max_threads,
            precond_choice: self.precond_choice,
            max_iterations: self.max_iterations,
            residual_tol: tol,
        };
        spawn_solver_job(params, cancel, tx);
    }

    fn stop_run(&mut self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
            self.status_state = StatusState::Stopping;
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
                let res = run_gui_gci_study(case, param, base_n, &path);
                let _ = tx.send(res);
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
                    format!("CSV exported: {} + {}", main_p.display(), prof_p.display())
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
            let gci_info = self.last_gci_summary.as_ref().map(|g| ReportGciInfo {
                case_name: g.case_name.clone(),
                param_label: g.param_label.clone(),
                grids: g.grids,
                observed_order_p: g.observed_order_p,
                gci_fine_percent: g.gci_fine_percent,
                json_path: g.json_path.display().to_string(),
            });
            let data = match &self.outcome {
                Some(o) => HtmlReportData {
                    lang: match self.lang {
                        Lang::En => ReportLang::En,
                        Lang::Fa => ReportLang::Fa,
                    },
                    release_label: "v0.9.6-beta".to_owned(),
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
                    release_label: "v0.9.6-beta".to_owned(),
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
        let req = ByokRequest {
            base_url: self.byok_base_url.clone(),
            model: self.byok_model.clone(),
            api_key: self.byok_key.clone(),
            requires_key: self.byok_provider.requires_key(),
            workspace_root: self.mcp_workspace_root.clone(),
            snapshot_json: self.live_snapshot_json(),
            messages: self.byok_history.clone(),
        };
        spawn_byok_turn(req, tx);
    }

    fn approve_pending_tool(&mut self) {
        let Some(pending) = self.pending_tool.take() else {
            return;
        };
        self.byok_busy = true;
        let (tx, rx) = mpsc::channel();
        self.byok_rx = Some(rx);
        let req = ByokRequest {
            base_url: self.byok_base_url.clone(),
            model: self.byok_model.clone(),
            api_key: self.byok_key.clone(),
            requires_key: self.byok_provider.requires_key(),
            workspace_root: self.mcp_workspace_root.clone(),
            snapshot_json: self.live_snapshot_json(),
            messages: self.byok_history.clone(),
        };
        spawn_approved_tool(req, pending, tx);
    }

    fn trigger_open_case(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("OK-CFD Case JSON", &["json"])
            .pick_file()
        {
            match load_case_spec_json(&path) {
                Ok((spec, sha)) => {
                    self.case_choice = CaseChoice::CustomFile;
                    self.custom_path = path.display().to_string();
                    self.max_iterations = (spec.solver.max_iterations as usize).clamp(50, 10000);
                    self.residual_tol_exp =
                        spec.solver.residual_tolerance.log10().clamp(-9.0, -3.0);
                    self.workbench_error = None;
                    self.loaded_mesh_info = None;
                    self.parametric_mesh = None;
                    self.parametric_label = None;
                    self.custom_patch_bcs.clear();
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
                        "{} | {:?} | {} BCs | sha={short_sha} | mesh={}",
                        spec.case_name,
                        spec.flow_regime,
                        spec.boundaries.len(),
                        spec.mesh_path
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

    fn trigger_save_case(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("ok_cfd_case.json")
            .add_filter("OK-CFD Case JSON", &["json"])
            .save_file()
        {
            let params = RunParams {
                case_choice: self.case_choice,
                custom_path: None,
                grid_n: self.grid_n,
                param: self.param_val,
                backend_choice: self.backend_choice,
                max_threads: self.max_threads,
                precond_choice: self.precond_choice,
                max_iterations: self.max_iterations,
                residual_tol: 10.0_f64.powf(self.residual_tol_exp),
            };
            let spec_res = if let Some(info) = &self.loaded_mesh_info {
                let mesh =
                    ok_mesh::gmsh::parse_gmsh_v41_file(&info.path).map_err(|e| e.to_string());
                mesh.and_then(|m| {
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
                        10.0_f64.powf(self.residual_tol_exp),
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
        }
    }

    fn trigger_load_msh(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Gmsh v4.1 Mesh", &["msh"])
            .pick_file()
        {
            match inspect_gmsh_for_gui(&path) {
                Ok((snap, info)) => {
                    self.case_choice = CaseChoice::CustomFile;
                    self.custom_path = path.display().to_string();
                    self.status_state = StatusState::Message(format!(
                        "MeshLoaded | {} cells | quality={}",
                        info.n_cells, info.quality_status
                    ));
                    self.snapshot = Some(snap);
                    self.contour_dirty = true;
                    self.show_wireframe = true;
                    self.workbench_error = None;
                    self.loaded_case_summary = None;
                    self.custom_patch_bcs = default_custom_bcs_for_patches(&info.patches);
                    self.parametric_mesh = None;
                    self.parametric_label = None;
                    self.last_case_sha256 = sha256_file(&path).ok();
                    self.last_case_source = Some(path.display().to_string());
                    self.loaded_mesh_info = Some(info);
                }
                Err(e) => {
                    self.workbench_error = Some(e);
                }
            }
        }
    }

    fn draw_vv_drawer(&mut self, ctx: &egui::Context) {
        let l = self.lang;
        let mut open = self.vv_drawer_open;
        egui::Window::new(l.t(
            "V&V Matrix (Tier 2 / Tier 3)",
            "ماتریس راستی‌آزمایی و اعتبارسنجی V&V",
        ))
        .open(&mut open)
        .default_width(620.0)
        .default_height(470.0)
        .min_width(480.0)
        .min_height(340.0)
        .show(ctx, |ui| {
            if ui.small_button(l.t("Refresh", "بروزرسانی")).clicked() {
                self.vv_entries = load_vv_matrix();
            }
            ui.separator();
            if self.vv_entries.is_empty() {
                ui.label(l.t(
                    "No validation/datasets/*.json found relative to working directory.",
                    "فایل‌های validation/datasets/*.json یافت نشد.",
                ));
            } else {
                egui::ScrollArea::vertical()
                    .id_salt("vv_matrix_scroll")
                    .auto_shrink([false, false])
                    .max_height(310.0)
                    .show(ui, |ui| {
                        for (idx, row) in self.vv_entries.iter().enumerate() {
                            ui.push_id(idx, |ui| {
                                ui.label(RichText::new(&row.name).strong().small());
                                let status_color = if row.source_status == "LOCKED_PRIMARY" {
                                    Color32::from_rgb(110, 225, 145)
                                } else {
                                    Color32::from_rgb(245, 200, 110)
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "status={} | sha256={}",
                                        row.source_status, row.sha_state
                                    ))
                                    .monospace()
                                    .small()
                                    .color(status_color),
                                );
                                ui.label(RichText::new(&row.doi_or_url).small().weak());
                                ui.add_space(4.0);
                                ui.separator();
                            });
                        }
                    });
            }
            ui.add_space(6.0);
            ui.separator();
            ui.label(
                RichText::new(format_vv_tier3_footer(l))
                    .small()
                    .color(Color32::from_rgb(200, 210, 225)),
            );
        });
        self.vv_drawer_open = open;
    }

    fn draw_sidebar(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.heading(l.t("Simulation Setup", "تنظیمات شبیه‌سازی"));
        ui.separator();

        ui.label(RichText::new(l.t("Case / Mesh", "کیس / مش")).strong());
        ui.horizontal_wrapped(|ui| {
            if ui.small_button(l.t("Open Case", "باز کردن کیس")).clicked() {
                self.trigger_open_case();
            }
            if ui.small_button(l.t("Save Case", "ذخیره کیس")).clicked() {
                self.trigger_save_case();
            }
            if ui
                .small_button(l.t("Load .msh", "بارگذاری فایل .msh"))
                .clicked()
            {
                self.trigger_load_msh();
            }
            if ui
                .selectable_label(
                    self.geo_builder_open,
                    l.t("Geometry Builder", "سازنده هندسه"),
                )
                .clicked()
            {
                self.geo_builder_open = !self.geo_builder_open;
            }
        });
        if self.geo_builder_open {
            self.draw_geometry_builder(ui);
        }
        if let Some(err) = &self.workbench_error {
            let msg = l.t_wrap(
                &format!("Workbench Error: {err}"),
                &format!("خطای فایل کیس/مش: {err}"),
                34,
            );
            ui.label(
                RichText::new(msg)
                    .small()
                    .color(Color32::from_rgb(255, 115, 115)),
            );
        }
        if let Some(summary) = &self.loaded_case_summary {
            ui.label(
                RichText::new(summary)
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(130, 220, 165)),
            );
        }
        if let Some(info) = &self.loaded_mesh_info {
            let patches_s = info.patches.join(", ");
            let stats = format!(
                "cells={} | nodes={} | faces={}i/{}b | q={} | non_orth={:.1} deg | skew={:.2e} | gauss={:.2e} | patches=[{patches_s}]",
                info.n_cells,
                info.n_nodes,
                info.n_internal_faces,
                info.n_boundary_faces,
                info.quality_status,
                info.max_non_orth_deg,
                info.max_skewness,
                info.gauss_closure_err
            );
            ui.label(
                RichText::new(stats)
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(155, 210, 255)),
            );
            let empty_patches: Vec<&str> = info
                .patches
                .iter()
                .map(String::as_str)
                .filter(|p| is_empty_2d_patch(p))
                .collect();
            egui::Frame::new()
                .fill(Color32::from_rgb(22, 30, 42))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(l.t("Custom BC Editor (.msh)", "ویرایشگر شرایط مرزی (.msh)"))
                            .small()
                            .strong()
                            .color(Color32::from_rgb(130, 215, 255)),
                    );
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("rho:").small());
                        ui.add(
                            egui::DragValue::new(&mut self.custom_fluid.rho)
                                .speed(1.0)
                                .range(-1.0..=1e6),
                        );
                        ui.label(RichText::new("mu:").small());
                        ui.add(
                            egui::DragValue::new(&mut self.custom_fluid.mu)
                                .speed(1e-4)
                                .range(-1.0..=1e4)
                                .max_decimals(6),
                        );
                    });
                    ui.checkbox(
                        &mut self.custom_fluid.solve_energy,
                        l.t("Solve Energy (T)", "حل انرژی (T)"),
                    );
                    if self.custom_fluid.solve_energy {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("cp:").small());
                            ui.add(
                                egui::DragValue::new(&mut self.custom_fluid.cp)
                                    .speed(10.0)
                                    .range(-1.0..=1e6),
                            );
                            ui.label(RichText::new("k:").small());
                            ui.add(
                                egui::DragValue::new(&mut self.custom_fluid.k)
                                    .speed(0.05)
                                    .range(-1.0..=1e4),
                            );
                        });
                    }
                    ui.separator();
                    let solve_energy = self.custom_fluid.solve_energy;
                    for (idx, bc) in self.custom_patch_bcs.iter_mut().enumerate() {
                        ui.push_id(("custom_bc_row", idx), |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(&bc.patch_name).monospace().small().strong(),
                                );
                                egui::ComboBox::from_id_salt(("bc_kind", idx))
                                    .width(86.0)
                                    .selected_text(bc.kind.label())
                                    .show_ui(ui, |ui| {
                                        for k in CustomBcKind::ALL {
                                            ui.selectable_value(&mut bc.kind, k, k.label());
                                        }
                                    });
                            });
                            match bc.kind {
                                CustomBcKind::Inlet => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("u:").small());
                                        ui.add(egui::DragValue::new(&mut bc.u).speed(0.01));
                                        ui.label(RichText::new("v:").small());
                                        ui.add(egui::DragValue::new(&mut bc.v).speed(0.01));
                                        if solve_energy {
                                            let tv = bc.temp_k.get_or_insert(293.15);
                                            ui.label(RichText::new("T[K]:").small());
                                            ui.add(egui::DragValue::new(tv).speed(1.0));
                                        }
                                    });
                                }
                                CustomBcKind::Outlet => {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("p [Pa]:").small());
                                        ui.add(
                                            egui::DragValue::new(&mut bc.gauge_pressure).speed(0.1),
                                        );
                                    });
                                }
                                CustomBcKind::Wall => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("u_w:").small());
                                        ui.add(egui::DragValue::new(&mut bc.wall_u).speed(0.01));
                                        if solve_energy {
                                            ui.checkbox(
                                                &mut bc.wall_is_fixed_temp,
                                                l.t("T_w", "دمای ثابت"),
                                            );
                                            if bc.wall_is_fixed_temp {
                                                let tv = bc.temp_k.get_or_insert(300.0);
                                                ui.add(egui::DragValue::new(tv).speed(1.0));
                                            }
                                        }
                                    });
                                }
                                CustomBcKind::Symmetry => {
                                    ui.label(RichText::new("zero-flux symmetry").small().weak());
                                }
                            }
                        });
                        ui.separator();
                    }
                    if !empty_patches.is_empty() {
                        ui.label(
                            RichText::new(l.t(
                                &format!("Auto 2D empty (Symmetry): {}", empty_patches.join(", ")),
                                &format!(
                                    "صفحات جانبی 2D (خودکار Symmetry): {}",
                                    empty_patches.join(", ")
                                ),
                            ))
                            .small()
                            .weak(),
                        );
                    }
                });
        }
        egui::ComboBox::from_id_salt("case_combo")
            .selected_text(match self.case_choice {
                CaseChoice::Poiseuille2D => l.case_label("poiseuille"),
                CaseChoice::Cavity => l.case_label("cavity"),
                CaseChoice::DeVahlDavis => l.case_label("de_vahl_davis"),
                CaseChoice::Bfs => l.case_label("bfs"),
                CaseChoice::CustomFile => l.case_label("custom"),
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::Poiseuille2D,
                    l.case_label("poiseuille"),
                );
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::Cavity,
                    l.case_label("cavity"),
                );
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::DeVahlDavis,
                    l.case_label("de_vahl_davis"),
                );
                ui.selectable_value(&mut self.case_choice, CaseChoice::Bfs, l.case_label("bfs"));
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::CustomFile,
                    l.case_label("custom"),
                );
            });

        // One-click Smart Advisor presets
        if !matches!(self.case_choice, CaseChoice::CustomFile) {
            ui.horizontal(|ui| {
                if ui.small_button(l.t("Fast", "سریع")).clicked() {
                    let (n, it, tol) = preset_values(self.case_choice, SolverPreset::Fast);
                    self.grid_n = n;
                    self.max_iterations = it;
                    self.residual_tol_exp = tol;
                }
                if ui.small_button(l.t("Balanced", "متعادل")).clicked() {
                    let (n, it, tol) = preset_values(self.case_choice, SolverPreset::Balanced);
                    self.grid_n = n;
                    self.max_iterations = it;
                    self.residual_tol_exp = tol;
                }
                if ui.small_button(l.t("Accurate", "دقیق")).clicked() {
                    let (n, it, tol) = preset_values(self.case_choice, SolverPreset::Accurate);
                    self.grid_n = n;
                    self.max_iterations = it;
                    self.residual_tol_exp = tol;
                }
            });
        }

        if matches!(self.case_choice, CaseChoice::CustomFile) {
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut self.custom_path);
                if ui.button(l.t("Browse", "انتخاب")).clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("CFD Case / Mesh", &["json", "msh"])
                        .pick_file()
                    {
                        self.custom_path = p.display().to_string();
                        if p.extension()
                            .and_then(|s| s.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("msh"))
                        {
                            if let Ok((snap, info)) = inspect_gmsh_for_gui(&p) {
                                self.custom_patch_bcs =
                                    default_custom_bcs_for_patches(&info.patches);
                                self.last_case_sha256 = sha256_file(&p).ok();
                                self.last_case_source = Some(p.display().to_string());
                                self.snapshot = Some(snap);
                                self.contour_dirty = true;
                                self.show_wireframe = true;
                                self.workbench_error = None;
                                self.loaded_mesh_info = Some(info);
                            }
                        }
                    }
                }
            });
        } else {
            ui.add(egui::Slider::new(&mut self.grid_n, 8..=64).text(l.t("Grid N", "ابعاد مش (N)")));
            if matches!(self.case_choice, CaseChoice::Cavity) {
                ui.add(
                    egui::DragValue::new(&mut self.param_val)
                        .prefix("Re=")
                        .range(10.0..=10000.0),
                );
            } else if matches!(self.case_choice, CaseChoice::DeVahlDavis) {
                if self.param_val < 500.0 {
                    self.param_val = 1e4;
                }
                ui.add(
                    egui::DragValue::new(&mut self.param_val)
                        .prefix("Ra=")
                        .range(1e3..=1e6),
                );
            } else if matches!(self.case_choice, CaseChoice::Bfs) {
                if self.param_val < 1000.0 {
                    self.param_val = 36000.0;
                }
                ui.add(
                    egui::DragValue::new(&mut self.param_val)
                        .prefix("Re=")
                        .range(1000.0..=1e5),
                );
            }
        }

        ui.add_space(8.0);
        ui.label(RichText::new(l.t("Backend & Resources", "موتور حل و منابع")).strong());
        let prev_backend = self.backend_choice;
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.backend_choice,
                BackendChoice::GpuFirst,
                "GPU-First",
            );
            ui.selectable_value(&mut self.backend_choice, BackendChoice::Auto, "Auto");
            ui.selectable_value(&mut self.backend_choice, BackendChoice::Cpu, "CPU");
        });
        if self.backend_choice == BackendChoice::GpuFirst && prev_backend != BackendChoice::GpuFirst
        {
            self.max_threads = 2;
        }
        ui.add(
            egui::Slider::new(&mut self.max_threads, 1..=self.logical_cpus)
                .text(l.t("Max CPU Threads", "حداکثر ترد CPU")),
        );

        ui.label(l.t("Preconditioner", "پیش‌شرط‌ساز"));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.precond_choice, PrecondChoice::Amg, "AMG");
            ui.selectable_value(&mut self.precond_choice, PrecondChoice::GpuPcg, "GPU-PCG");
            ui.selectable_value(&mut self.precond_choice, PrecondChoice::Sgs, "SGS");
        });

        ui.add(
            egui::Slider::new(&mut self.max_iterations, 50..=10000)
                .text(l.t("Max Iters", "حداکثر تکرار")),
        );
        ui.add(
            egui::Slider::new(&mut self.residual_tol_exp, -9.0..=-3.0)
                .text(l.t("log10(Tol)", "توان تلرانس")),
        );
        ui.label(
            RichText::new(format!(
                "tol = {:.1e}",
                10.0_f64.powf(self.residual_tol_exp)
            ))
            .monospace()
            .small(),
        );

        // Smart Advisor card
        let force_gpu = matches!(self.precond_choice, PrecondChoice::GpuPcg)
            && !matches!(self.backend_choice, BackendChoice::Cpu);
        egui::Frame::new()
            .fill(Color32::from_rgb(28, 36, 48))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(l.t("Smart Advisor", "مشاور هوشمند"))
                        .small()
                        .strong()
                        .color(Color32::from_rgb(130, 200, 255)),
                );
                ui.label(
                    RichText::new(backend_explanation(
                        l,
                        self.case_choice,
                        self.grid_n,
                        self.backend_choice,
                        force_gpu,
                    ))
                    .small(),
                );
                if let Some(o) = &self.outcome {
                    let warns = post_solve_warnings(l, o, 10.0_f64.powf(self.residual_tol_exp));
                    for w in warns {
                        ui.label(
                            RichText::new(w)
                                .small()
                                .color(Color32::from_rgb(255, 200, 110)),
                        );
                    }
                }
            });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let start_btn = ui.add_enabled(
                !self.running,
                egui::Button::new(RichText::new(l.t("Start", "شروع حل")).strong())
                    .fill(Color32::from_rgb(0, 120, 212)),
            );
            if start_btn.clicked() {
                self.start_run();
            }
            let stop_btn = ui.add_enabled(
                self.running,
                egui::Button::new(l.t("Stop", "توقف")).fill(Color32::from_rgb(176, 48, 48)),
            );
            if stop_btn.clicked() {
                self.stop_run();
            }
        });

        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new(l.t("Export", "خروجی‌گیری")).strong());
        let has_snap = self.snapshot.is_some();
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(has_snap, egui::Button::new(".vtu"))
                .clicked()
            {
                self.trigger_export_vtu(false);
            }
            if ui
                .add_enabled(has_snap, egui::Button::new(".pvd"))
                .clicked()
            {
                self.trigger_export_vtu(true);
            }
            if ui
                .add_enabled(!self.gci_running, egui::Button::new("GCI"))
                .clicked()
            {
                self.trigger_gci_dialog();
            }
            if ui
                .add_enabled(has_snap, egui::Button::new(l.t("Export CSV", "خروجی CSV")))
                .clicked()
            {
                self.trigger_export_csv();
            }
            if ui
                .add_enabled(
                    has_snap,
                    egui::Button::new(l.t("HTML Report", "گزارش HTML")),
                )
                .clicked()
            {
                self.trigger_export_html_report();
            }
        });

        ui.add_space(8.0);
        ui.separator();
        ui.label(
            RichText::new(l.t("GPU Adapter", "کارت گرافیک"))
                .small()
                .strong(),
        );
        ui.label(
            RichText::new(&self.adapter_label)
                .small()
                .color(Color32::from_rgb(120, 210, 170)),
        );
        ui.label(
            RichText::new(format!("Font: {}", self.font_source))
                .small()
                .weak(),
        );
        ui.label(
            RichText::new(self.status_text())
                .small()
                .color(Color32::LIGHT_GRAY),
        );
    }

    fn draw_verdict_strip(&self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.horizontal_wrapped(|ui| {
            let (term_raw, verif_raw, valid_raw, backend, res_str, tol_str, mass_str, qoi) =
                match &self.outcome {
                    Some(o) => (
                        o.termination.as_str(),
                        o.verification.as_str(),
                        o.validation.as_str(),
                        o.backend_used.as_str(),
                        format!("u={:.1e} v={:.1e} p={:.1e}", o.res_u, o.res_v, o.res_p),
                        format_tol_label(o.tol_requested, o.tol_effective),
                        format!("{:.2e}", o.mass_imbalance),
                        o.qoi_summary.as_str(),
                    ),
                    None => (
                        if self.running { "Running" } else { "NotRun" },
                        "Unproven",
                        "Unproven",
                        self.adapter_label.as_str(),
                        "-".to_owned(),
                        format!("tol={:.1e}", 10.0_f64.powf(self.residual_tol_exp)),
                        "-".to_owned(),
                        "-",
                    ),
                };
            badge(
                ui,
                &l.t("Term", "وضعیت حل"),
                &l.termination_label(term_raw),
                if term_raw == "Converged" {
                    Color32::from_rgb(35, 130, 80)
                } else {
                    Color32::from_rgb(60, 75, 95)
                },
            );
            badge(
                ui,
                &l.t("Verified", "تأیید عددی"),
                &l.vv_status_label(verif_raw),
                if verif_raw == "Verified" {
                    Color32::from_rgb(20, 110, 165)
                } else {
                    Color32::from_rgb(80, 80, 90)
                },
            )
            .on_hover_text(l.t(
                "Numerical code/analytical/mesh verification (distinct from experimental data).",
                "بررسی صحت عددی/تحلیلی/همگرایی مش (متفاوت از داده تجربی).",
            ));
            badge(
                ui,
                &l.t("Validation", "اعتبارسنجی تجربی"),
                &l.vv_status_label(valid_raw),
                Color32::from_rgb(130, 95, 35),
            )
            .on_hover_text(l.t(
                "Comparison against locked primary experimental benchmarks (Unproven until locked).",
                "مقایسه با جداول تجربی اولیه قفل‌شده (تا پیش از قفل شدن: اثبات‌نشده).",
            ));
            ui.label(
                RichText::new(format!("{res_str} | {tol_str} | mass={mass_str} | {qoi}"))
                    .monospace()
                    .small(),
            );
            ui.label(
                RichText::new(format!("[backend] {backend}"))
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(150, 210, 255)),
            );
        });
    }

    fn draw_contour_viewport(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(l.t("GPU Contour Viewport (wgpu)", "کانتور GPU (wgpu)")).strong(),
            );
            if ui
                .selectable_label(self.field_kind == FieldKind::VelocityMag, "|u|")
                .clicked()
            {
                self.field_kind = FieldKind::VelocityMag;
                self.contour_dirty = true;
            }
            if ui
                .selectable_label(self.field_kind == FieldKind::Pressure, "p")
                .clicked()
            {
                self.field_kind = FieldKind::Pressure;
                self.contour_dirty = true;
            }
            let has_t = self.snapshot.as_ref().and_then(|s| s.t.as_ref()).is_some();
            if ui
                .add_enabled(
                    has_t,
                    egui::SelectableLabel::new(self.field_kind == FieldKind::Temperature, "T"),
                )
                .clicked()
            {
                self.field_kind = FieldKind::Temperature;
                self.contour_dirty = true;
            }
            ui.checkbox(&mut self.show_vectors, l.t("Vectors", "بردارهای سرعت"));
            ui.checkbox(&mut self.show_wireframe, l.t("Mesh", "شبکه مش"));
            if ui
                .checkbox(&mut self.smooth_contour, l.t("Smooth", "نرم‌سازی کانتور"))
                .changed()
            {
                self.contour_dirty = true;
            }
        });

        let avail = Vec2::new(
            ui.available_width(),
            (ui.available_height() * 0.62).max(200.0),
        );
        let (outer_rect, _resp) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let painter = ui.painter_at(outer_rect);
        painter.rect_filled(outer_rect, 4.0, Color32::from_rgb(16, 19, 25));

        if let Some(snap) = &self.snapshot {
            if self.contour_dirty || self.contour_tex.is_none() {
                let (img, vmin, vmax, lbl) = build_contour_image(snap, self.field_kind, 512, 256);
                self.contour_vmin = vmin;
                self.contour_vmax = vmax;
                self.contour_label = lbl;
                let opts = if self.smooth_contour {
                    TextureOptions::LINEAR
                } else {
                    TextureOptions::NEAREST
                };
                let tex = ctx.load_texture("contour_gpu", img, opts);
                self.contour_tex = Some(tex);
                self.contour_dirty = false;
            }
            let bar_w = 18.0;
            let bar_pad = 92.0;
            let plot_max_w = (outer_rect.width() - bar_pad - 24.0).max(60.0);
            let plot_max_h = (outer_rect.height() - 28.0).max(60.0);
            let dom_ar = ((snap.x_max - snap.x_min) / (snap.y_max - snap.y_min).max(1e-9))
                .clamp(0.4, 8.0) as f32;
            let (pw, ph) = if plot_max_w / plot_max_h > dom_ar {
                (plot_max_h * dom_ar, plot_max_h)
            } else {
                (plot_max_w, plot_max_w / dom_ar)
            };
            let plot_rect = Rect::from_center_size(
                Pos2::new(
                    outer_rect.left() + 12.0 + plot_max_w * 0.5,
                    outer_rect.center().y,
                ),
                Vec2::new(pw, ph),
            );
            if let Some(tex) = &self.contour_tex {
                painter.image(
                    tex.id(),
                    plot_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            painter.rect_stroke(
                plot_rect,
                0.0,
                Stroke::new(1.0_f32, Color32::from_gray(110)),
                egui::StrokeKind::Outside,
            );
            if self.show_wireframe {
                paint_mesh_wireframe(&painter, plot_rect, snap);
            }
            if self.show_vectors {
                paint_velocity_vectors(&painter, plot_rect, snap);
            }
            let bar_rect = Rect::from_min_size(
                Pos2::new(outer_rect.right() - bar_pad, outer_rect.top() + 26.0),
                Vec2::new(bar_w, (outer_rect.height() - 42.0).max(60.0)),
            );
            paint_colorbar(
                &painter,
                bar_rect,
                self.contour_vmin,
                self.contour_vmax,
                self.contour_label,
            );

            if self.running {
                let prev_case = snap.case_label.as_str();
                let banner_text = format_stale_contour_banner(
                    l,
                    prev_case,
                    self.latest_iter.unwrap_or(0),
                    self.max_iterations,
                );
                let font_id = egui::FontId::proportional(13.0);
                let galley =
                    painter.layout_no_wrap(banner_text, font_id, Color32::from_rgb(255, 224, 150));
                let pad = Vec2::new(14.0, 6.0);
                let banner_size = galley.size() + pad * 2.0;
                let banner_rect = Rect::from_center_size(
                    Pos2::new(
                        outer_rect.left() + 12.0 + plot_max_w * 0.5,
                        outer_rect.top() + 8.0 + banner_size.y * 0.5,
                    ),
                    banner_size,
                );
                painter.rect_filled(
                    banner_rect,
                    4.0,
                    Color32::from_rgba_unmultiplied(15, 22, 34, 215),
                );
                painter.rect_stroke(
                    banner_rect,
                    4.0,
                    Stroke::new(1.0_f32, Color32::from_rgb(235, 175, 70)),
                    egui::StrokeKind::Inside,
                );
                painter.galley(
                    banner_rect.min + pad,
                    galley,
                    Color32::from_rgb(255, 224, 150),
                );
            }
        } else {
            painter.text(
                outer_rect.center(),
                egui::Align2::CENTER_CENTER,
                l.t(
                    "Click Start to solve and render field contours on GPU",
                    "برای حل و رسم کانتور روی GPU دکمه شروع حل را بزنید",
                ),
                egui::FontId::proportional(15.0),
                Color32::from_gray(160),
            );
        }
    }

    fn draw_geometry_builder(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        egui::Frame::new()
            .fill(Color32::from_rgb(20, 32, 44))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(l.t(
                        "Parametric 2D Builder (No Gmsh Needed)",
                        "سازنده هندسه 2D داخلی (بدون نیاز به Gmsh)",
                    ))
                    .small()
                    .strong()
                    .color(Color32::from_rgb(130, 220, 255)),
                );
                ui.horizontal_wrapped(|ui| {
                    let presets = [
                        (ParametricShape::NozzleDiffuser, l.t("Diffuser", "دیفیوزر")),
                        (ParametricShape::Elbow90, l.t("90° Elbow", "زانویی 90°")),
                        (ParametricShape::ChannelBlock, l.t("Block", "مانع")),
                        (ParametricShape::Bfs, l.t("BFS ER=1.125", "پله ER=1.125")),
                    ];
                    for (shape, lbl) in presets {
                        if ui
                            .selectable_label(self.geo_state.shape == shape, lbl)
                            .clicked()
                        {
                            self.geo_state.shape = shape;
                            if shape == ParametricShape::Bfs {
                                self.geo_state.bfs =
                                    ok_mesh::ParametricBfsParams::compact_er1125(12);
                            }
                            self.build_and_load_parametric_mesh();
                        }
                    }
                });
                ui.separator();
                match self.geo_state.shape {
                    ParametricShape::NozzleDiffuser => {
                        let p = &mut self.geo_state.nozzle;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("L:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.length)
                                    .speed(0.05)
                                    .range(0.05..=20.0),
                            );
                            ui.label(RichText::new("H_in:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.inlet_height)
                                    .speed(0.02)
                                    .range(0.01..=10.0),
                            );
                            ui.label(RichText::new("H_out:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.outlet_height)
                                    .speed(0.02)
                                    .range(0.01..=10.0),
                            );
                        });
                        let mut cd = p.throat_height.is_some();
                        ui.checkbox(
                            &mut cd,
                            l.t("Converging-Diverging Throat", "گلوگاه نازل-دیفیوزر"),
                        );
                        if cd {
                            let ht = p
                                .throat_height
                                .get_or_insert(0.5 * p.inlet_height.min(p.outlet_height));
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("H_throat:").small());
                                ui.add(egui::DragValue::new(ht).speed(0.01).range(0.01..=10.0));
                            });
                        } else {
                            p.throat_height = None;
                        }
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Nx:").small());
                            ui.add(egui::DragValue::new(&mut p.nx).range(4..=120));
                            ui.label(RichText::new("Ny:").small());
                            ui.add(egui::DragValue::new(&mut p.ny).range(4..=80));
                            ui.label(RichText::new("beta:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.stretch_y)
                                    .speed(0.1)
                                    .range(0.0..=4.0),
                            );
                        });
                    }
                    ParametricShape::Elbow90 => {
                        let p = &mut self.geo_state.elbow;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("R_in:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.inner_radius)
                                    .speed(0.02)
                                    .range(0.02..=10.0),
                            );
                            ui.label(RichText::new("W:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.channel_width)
                                    .speed(0.02)
                                    .range(0.02..=10.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("L_in:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.inlet_len)
                                    .speed(0.02)
                                    .range(0.02..=10.0),
                            );
                            ui.label(RichText::new("L_out:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.outlet_len)
                                    .speed(0.02)
                                    .range(0.02..=10.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("n_b:").small());
                            ui.add(egui::DragValue::new(&mut p.n_bend).range(4..=64));
                            ui.label(RichText::new("n_w:").small());
                            ui.add(egui::DragValue::new(&mut p.n_width).range(4..=48));
                        });
                    }
                    ParametricShape::ChannelBlock => {
                        let p = &mut self.geo_state.block;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("L:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.channel_len)
                                    .speed(0.05)
                                    .range(0.1..=20.0),
                            );
                            ui.label(RichText::new("H:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.channel_height)
                                    .speed(0.02)
                                    .range(0.05..=10.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("x_b:").small());
                            ui.add(egui::DragValue::new(&mut p.block_x).speed(0.02));
                            ui.label(RichText::new("w_b:").small());
                            ui.add(egui::DragValue::new(&mut p.block_width).speed(0.01));
                            ui.label(RichText::new("h_b:").small());
                            ui.add(egui::DragValue::new(&mut p.block_height).speed(0.01));
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Nx:").small());
                            ui.add(egui::DragValue::new(&mut p.nx).range(8..=120));
                            ui.label(RichText::new("Ny:").small());
                            ui.add(egui::DragValue::new(&mut p.ny).range(8..=80));
                        });
                    }
                    ParametricShape::Bfs => {
                        let p = &mut self.geo_state.bfs;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("H:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.step_height)
                                    .speed(0.1)
                                    .range(0.05..=10.0),
                            );
                            ui.label(RichText::new("H_in:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.inlet_height)
                                    .speed(0.2)
                                    .range(0.1..=20.0),
                            );
                        });
                        ui.label(
                            RichText::new(format!("ER = {:.4}", p.expansion_ratio()))
                                .monospace()
                                .small()
                                .color(Color32::from_rgb(160, 230, 170)),
                        );
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("L_up:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.upstream_len)
                                    .speed(0.5)
                                    .range(0.5..=20.0),
                            );
                            ui.label(RichText::new("L_dn:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.downstream_len)
                                    .speed(1.0)
                                    .range(2.0..=60.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("ny_s:").small());
                            ui.add(egui::DragValue::new(&mut p.ny_step).range(4..=48));
                            ui.label(RichText::new("beta:").small());
                            ui.add(
                                egui::DragValue::new(&mut p.stretch_y)
                                    .speed(0.1)
                                    .range(0.0..=4.0),
                            );
                        });
                    }
                }
                if ui
                    .button(RichText::new(l.t("Build Mesh", "ساخت مش")).strong())
                    .clicked()
                {
                    self.build_and_load_parametric_mesh();
                }
            });
    }

    fn build_and_load_parametric_mesh(&mut self) {
        match build_parametric_mesh_for_gui(&self.geo_state) {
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
                self.snapshot = Some(snap);
                self.contour_dirty = true;
                self.show_wireframe = true;
                self.status_state = StatusState::Bilingual {
                    en: "Parametric mesh ready — click Start to solve.".to_owned(),
                    fa: "مش پارامتریک ساخته شد — برای حل روی شروع حل بزنید.".to_owned(),
                };
            }
            Err(e) => {
                self.workbench_error = Some(e);
            }
        }
    }

    fn draw_residual_plot(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.horizontal(|ui| {
            ui.selectable_value(
                &mut self.bottom_tab,
                BottomChartTab::Convergence,
                l.t("Live Convergence (log10)", "نمودار همگرایی زنده (log10)"),
            );
            ui.selectable_value(
                &mut self.bottom_tab,
                BottomChartTab::XyPlots,
                l.t("XY Plots", "نمودارهای تحلیلی XY"),
            );
            if self.bottom_tab == BottomChartTab::XyPlots {
                for c in &self.cached_xy_curves {
                    if ui
                        .selectable_label(self.selected_xy_id == c.id, c.id)
                        .clicked()
                    {
                        self.selected_xy_id = c.id.to_owned();
                    }
                }
            }
        });
        if self.bottom_tab == BottomChartTab::XyPlots {
            self.draw_xy_plot_canvas(ui);
            return;
        }
        let avail = Vec2::new(ui.available_width(), ui.available_height().max(110.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 4.0, Color32::from_rgb(16, 19, 25));
        p.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0_f32, Color32::from_gray(55)),
            egui::StrokeKind::Inside,
        );

        let inner = rect.shrink2(Vec2::new(42.0, 18.0));
        let (y_min, y_max) = (-10.0_f64, 1.0_f64);
        for g in [-10, -8, -6, -4, -2, 0] {
            let fy = 1.0 - ((f64::from(g) - y_min) / (y_max - y_min)) as f32;
            let y = inner.top() + fy * inner.height();
            p.line_segment(
                [Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)],
                Stroke::new(0.5_f32, Color32::from_gray(45)),
            );
            p.text(
                Pos2::new(rect.left() + 6.0, y),
                egui::Align2::LEFT_CENTER,
                format!("1e{g}"),
                egui::FontId::monospace(10.0),
                Color32::from_gray(150),
            );
        }

        if self.history.len() >= 2 {
            type ResidualSeries = (&'static str, Color32, fn(&SolveProgress) -> f64);
            let n_max = self.history.last().map_or(1, |s| s.iter).max(2) as f32;
            let series: [ResidualSeries; 4] = [
                ("res_u", Color32::from_rgb(80, 180, 255), |s| s.res_u),
                ("res_v", Color32::from_rgb(120, 230, 140), |s| s.res_v),
                ("res_p", Color32::from_rgb(255, 190, 80), |s| s.res_p),
                ("mass", Color32::from_rgb(255, 100, 120), |s| {
                    s.mass_imbalance
                }),
            ];
            let mut lx = inner.left();
            for (name, color, f) in series {
                let pts: Vec<Pos2> = self
                    .history
                    .iter()
                    .map(|s| {
                        let x = inner.left() + (s.iter as f32 / n_max) * inner.width();
                        let lv = f(s).abs().max(1e-12).log10().clamp(y_min, y_max);
                        let fy = 1.0 - ((lv - y_min) / (y_max - y_min)) as f32;
                        Pos2::new(x, inner.top() + fy * inner.height())
                    })
                    .collect();
                p.add(egui::Shape::line(pts, Stroke::new(1.5_f32, color)));
                p.text(
                    Pos2::new(lx, rect.top() + 3.0),
                    egui::Align2::LEFT_TOP,
                    name,
                    egui::FontId::monospace(10.0),
                    color,
                );
                lx += 52.0;
            }
        }
    }

    fn draw_xy_plot_canvas(&self, ui: &mut egui::Ui) {
        let l = self.lang;
        let avail = Vec2::new(ui.available_width(), ui.available_height().max(110.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 4.0, Color32::from_rgb(16, 19, 25));
        p.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0_f32, Color32::from_gray(55)),
            egui::StrokeKind::Inside,
        );
        let Some(curve) = self
            .cached_xy_curves
            .iter()
            .find(|c| c.id == self.selected_xy_id)
            .or_else(|| self.cached_xy_curves.first())
        else {
            p.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                l.t(
                    "Solve a case to inspect single-source XY profiles",
                    "برای مشاهده نمودارهای تحلیلی XY ابتدا یک کیس را حل کنید",
                ),
                egui::FontId::proportional(13.0),
                Color32::from_gray(160),
            );
            return;
        };

        let inner = rect.shrink2(Vec2::new(56.0, 22.0));
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for &[x, y] in &curve.points {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
        let dx = (x_max - x_min).max(1e-12);
        let dy_raw = (y_max - y_min).abs();
        let y_lo = if dy_raw < 1e-12 {
            y_min - 0.5
        } else {
            y_min - 0.05 * dy_raw
        };
        let y_hi = if dy_raw < 1e-12 {
            y_max + 0.5
        } else {
            y_max + 0.05 * dy_raw
        };
        let y_span = (y_hi - y_lo).max(1e-12);

        for t in 0..=4 {
            let f = t as f32 / 4.0;
            let gy = inner.top() + (1.0 - f) * inner.height();
            p.line_segment(
                [Pos2::new(inner.left(), gy), Pos2::new(inner.right(), gy)],
                Stroke::new(0.5_f32, Color32::from_gray(45)),
            );
            let yv = y_lo + f64::from(f) * y_span;
            p.text(
                Pos2::new(rect.left() + 4.0, gy),
                egui::Align2::LEFT_CENTER,
                format!("{yv:.2e}"),
                egui::FontId::monospace(9.5),
                Color32::from_gray(155),
            );
            let gx = inner.left() + f * inner.width();
            p.line_segment(
                [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
                Stroke::new(0.4_f32, Color32::from_gray(35)),
            );
            if t == 0 || t == 2 || t == 4 {
                let xv = x_min + f64::from(f) * dx;
                p.text(
                    Pos2::new(gx, inner.bottom() + 4.0),
                    egui::Align2::CENTER_TOP,
                    format!("{xv:.3}"),
                    egui::FontId::monospace(9.5),
                    Color32::from_gray(155),
                );
            }
        }
        let pts: Vec<Pos2> = curve
            .points
            .iter()
            .map(|&[x, y]| {
                let fx = ((x - x_min) / dx).clamp(0.0, 1.0) as f32;
                let fy = (1.0 - ((y - y_lo) / y_span).clamp(0.0, 1.0)) as f32;
                Pos2::new(
                    inner.left() + fx * inner.width(),
                    inner.top() + fy * inner.height(),
                )
            })
            .collect();
        p.add(egui::Shape::line(
            pts,
            Stroke::new(2.0_f32, Color32::from_rgb(56, 189, 248)),
        ));
        p.text(
            Pos2::new(inner.left() + 4.0, rect.top() + 3.0),
            egui::Align2::LEFT_TOP,
            format!(
                "{}  [{}] (n={})",
                l.t(curve.title_en, curve.title_fa),
                curve.y_label,
                curve.points.len()
            ),
            egui::FontId::proportional(11.0),
            Color32::from_rgb(130, 215, 255),
        );
        p.text(
            Pos2::new(inner.right() - 4.0, rect.bottom() - 3.0),
            egui::Align2::RIGHT_BOTTOM,
            curve.x_label,
            egui::FontId::monospace(9.5),
            Color32::from_gray(165),
        );
    }

    fn draw_ai_hub(&mut self, ctx: &egui::Context) {
        let l = self.lang;
        let mut open = self.ai_hub_open;
        egui::Window::new(l.t("AI & Agents Hub", "دستیار AI و اتصال ایجنت"))
            .open(&mut open)
            .default_width(500.0)
            .default_height(460.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.ai_tab,
                        AiTab::McpConnect,
                        l.t("MCP Connect (Offline)", "اتصال ایجنت (MCP آفلاین)"),
                    );
                    ui.selectable_value(
                        &mut self.ai_tab,
                        AiTab::ByokCopilot,
                        l.t("BYOK Copilot (RAM Key)", "دستیار داخلی AI (کلید در RAM)"),
                    );
                });
                ui.separator();

                match self.ai_tab {
                    AiTab::McpConnect => self.draw_mcp_tab(ctx, ui),
                    AiTab::ByokCopilot => self.draw_byok_tab(ui),
                }
            });
        self.ai_hub_open = open;
    }

    fn draw_mcp_tab(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.label(l.t(
            "Authorized Workspace Root (Sandbox):",
            "پوشه کاری مجاز (Sandbox):",
        ));
        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut self.mcp_workspace_root);
            if ui.button(l.t("Browse", "انتخاب")).clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.mcp_workspace_root = dir.display().to_string();
                }
            }
        });
        if is_broad_workspace_root(&self.mcp_workspace_root) {
            ui.label(
                RichText::new(l.t_wrap(
                    "Warning: Broad folder selected (drive/user profile root). Prefer a dedicated ok-cfd-workspace subfolder.",
                    "هشدار: ریشه درایو یا پروفایل کاربر انتخاب شده است؛ یک زیرپوشه اختصاصی مثل ok-cfd-workspace توصیه می‌شود.",
                    58,
                ))
                .small()
                .color(Color32::from_rgb(255, 190, 90)),
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(l.t("Binary:", "مسیر فایل اجرایی:"))
                    .small()
                    .color(Color32::from_rgb(210, 218, 230)),
            );
            ui.label(
                RichText::new(&self.exe_path)
                    .monospace()
                    .small()
                    .color(Color32::from_rgb(210, 218, 230)),
            );
        });
        ui.add_space(4.0);
        ui.label(l.t("Client Config Preset:", "قالب تنظیمات ایجنت:"));
        ui.horizontal_wrapped(|ui| {
            for c in McpClientKind::ALL {
                ui.selectable_value(&mut self.mcp_client, c, c.label());
            }
        });

        match build_mcp_config_json(self.mcp_client, &self.exe_path, &self.mcp_workspace_root) {
            Ok(mut snippet) => {
                ui.add(
                    egui::TextEdit::multiline(&mut snippet)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(9)
                        .desired_width(f32::INFINITY)
                        .interactive(false),
                );
                ui.horizontal(|ui| {
                    if ui.button(l.t("Copy JSON", "کپی JSON")).clicked() {
                        ctx.copy_text(snippet);
                        self.mcp_status = l.t("JSON copied to clipboard.", "تنظیمات JSON کپی شد.");
                    }
                    if ui
                        .button(l.t("Test Local MCP Server", "تست سریع سرور MCP"))
                        .clicked()
                    {
                        self.mcp_status = match run_mcp_self_test(
                            &PathBuf::from(&self.exe_path),
                            &PathBuf::from(&self.mcp_workspace_root),
                        ) {
                            Ok(n) => format!("PASS: initialize + tools/list = {n} tools"),
                            Err(e) => format!("FAIL: {e}"),
                        };
                    }
                });
            }
            Err(e) => {
                ui.colored_label(Color32::from_rgb(255, 110, 110), e);
            }
        }
        if !self.mcp_status.is_empty() {
            ui.label(
                RichText::new(&self.mcp_status)
                    .small()
                    .color(Color32::LIGHT_GREEN),
            );
        }
    }

    fn draw_byok_tab(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.label(
            RichText::new(l.t(
                "RAM-only key storage (never saved to disk, logs, exports, or git).",
                "کلید API فقط در حافظه موقت RAM نگهداری می‌شود و هیچ‌جا ذخیره نمی‌شود.",
            ))
            .small()
            .color(Color32::from_rgb(255, 205, 120)),
        );

        let prev = self.byok_provider;
        egui::ComboBox::from_id_salt("byok_provider")
            .selected_text(self.byok_provider.label())
            .show_ui(ui, |ui| {
                for p in ByokProvider::ALL {
                    ui.selectable_value(&mut self.byok_provider, p, p.label());
                }
            });
        if self.byok_provider != prev {
            self.byok_base_url = self.byok_provider.default_base_url().to_owned();
            self.byok_model = self.byok_provider.default_model().to_owned();
        }

        ui.horizontal(|ui| {
            ui.label("Base URL:");
            ui.text_edit_singleline(&mut self.byok_base_url);
        });
        ui.horizontal(|ui| {
            ui.label("Model:");
            ui.text_edit_singleline(&mut self.byok_model);
        });
        ui.horizontal(|ui| {
            ui.label("API Key:");
            ui.add(
                egui::TextEdit::singleline(self.byok_key.as_mut_string())
                    .password(true)
                    .hint_text(if self.byok_provider.requires_key() {
                        "RAM only"
                    } else {
                        "Optional for local Ollama"
                    }),
            );
            if ui.small_button(l.t("Clear", "پاک‌سازی")).clicked() {
                self.byok_key.clear();
            }
        });

        ui.horizontal_wrapped(|ui| {
            let prompts = [
                (
                    l.t("Analyze convergence", "تحلیل همگرایی فعلی"),
                    "Analyze the current simulation snapshot residuals, mass_imbalance, and validation status strictly without inventing numbers.",
                ),
                (
                    l.t("Tighter settings", "پیشنهاد تنظیمات دقیق‌تر"),
                    "Suggest appropriate grid/iteration/tolerance adjustments for the current case.",
                ),
                (
                    l.t("Ref & caveats", "مقایسه با مرجع و محدودیت‌ها"),
                    "Summarize reference comparisons and clearly note what remains Unproven.",
                ),
                (
                    l.t("Run GCI study", "اجرای مطالعه GCI"),
                    "Run a 3-grid GCI study for the current case using run_gci_study.",
                ),
            ];
            for (lbl, txt) in prompts {
                if ui.small_button(lbl).clicked() {
                    self.send_byok_message(txt.to_owned());
                }
            }
        });

        if let Some(pending) = &self.pending_tool {
            let tool_name = pending.name.clone();
            let args_preview = pending.arguments.to_string();
            egui::Frame::new()
                .fill(Color32::from_rgb(58, 42, 24))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(l.t(
                            &format!("Approval required before running heavy tool `{tool_name}`:"),
                            &format!("پیش از اجرای ابزار سنگین `{tool_name}` تأیید کنید:"),
                        ))
                        .small()
                        .strong(),
                    );
                    ui.label(RichText::new(args_preview).monospace().small());
                    ui.horizontal(|ui| {
                        if ui.button(l.t("Approve & Run", "تأیید و اجرا")).clicked() {
                            self.approve_pending_tool();
                        }
                        if ui.button(l.t("Cancel", "انصراف")).clicked() {
                            self.pending_tool = None;
                        }
                    });
                });
        }

        egui::ScrollArea::vertical()
            .max_height(180.0)
            .show(ui, |ui| {
                for (role, text) in &self.byok_chat {
                    let rendered = match self.lang {
                        Lang::En => text.clone(),
                        Lang::Fa => fa_bidi::wrap_and_shape_rtl(text, 56),
                    };
                    ui.label(RichText::new(format!("[{role}]")).strong().small());
                    ui.label(rendered);
                    ui.separator();
                }
                if self.byok_busy {
                    ui.label(l.t("Contacting provider...", "در حال ارتباط با سرویس..."));
                }
            });

        ui.horizontal(|ui| {
            ui.text_edit_singleline(&mut self.byok_prompt);
            let send_ok = !self.byok_busy && !self.byok_prompt.trim().is_empty();
            if ui
                .add_enabled(send_ok, egui::Button::new(l.t("Send", "ارسال")))
                .clicked()
            {
                let p = self.byok_prompt.clone();
                self.send_byok_message(p);
            }
        });
    }
}

impl eframe::App for OkGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_workers(ctx);
        let l = self.lang;

        // Top bar — toggle buttons stay pinned on the right in both EN and FA (no mirroring).
        egui::TopBottomPanel::top("ok_top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading(
                    RichText::new("OK · ok-cfd v0.9.6-beta")
                        .color(Color32::from_rgb(120, 195, 255)),
                );
                ui.label(RichText::new("|").weak());
                ui.label(
                    RichText::new(l.t("100% GPU-Rendered (wgpu)", "رندر GPU با wgpu (100%)"))
                        .small(),
                );
                if self.running {
                    ui.label(RichText::new("|").weak());
                    ui.label(
                        RichText::new(self.live_iter_label())
                            .monospace()
                            .small()
                            .color(Color32::from_rgb(255, 210, 110)),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let toggle_lbl = match self.lang {
                        Lang::En => fa_bidi::shape_rtl("فارسی (FA)"),
                        Lang::Fa => "English (EN)".to_owned(),
                    };
                    if ui.button(toggle_lbl).clicked() {
                        self.lang.toggle();
                    }
                    let ai_btn = ui.selectable_label(
                        self.ai_hub_open,
                        l.t("AI & Agents", "دستیار AI و اتصال ایجنت"),
                    );
                    if ai_btn.clicked() {
                        self.ai_hub_open = !self.ai_hub_open;
                    }
                    let vv_btn =
                        ui.selectable_label(self.vv_drawer_open, l.t("V&V Matrix", "ماتریس V&V"));
                    if vv_btn.clicked() {
                        self.vv_drawer_open = !self.vv_drawer_open;
                        if self.vv_drawer_open && self.vv_entries.is_empty() {
                            self.vv_entries = load_vv_matrix();
                        }
                    }
                });
            });
        });

        // FIXED layout: sidebar is ALWAYS on the left in both EN and FA.
        debug_assert!(sidebar_is_left(l) && FIXED_SIDEBAR_SIDE == "LEFT");
        egui::SidePanel::left("ok_side")
            .resizable(false)
            .exact_width(328.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.draw_sidebar(ui);
                });
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            self.draw_verdict_strip(ui);
            ui.separator();
            self.draw_contour_viewport(ctx, ui);
            ui.add_space(6.0);
            self.draw_residual_plot(ui);
        });

        if self.ai_hub_open {
            self.draw_ai_hub(ctx);
        }
        if self.vv_drawer_open {
            self.draw_vv_drawer(ctx);
        }
    }
}

fn badge(ui: &mut egui::Ui, key: &str, val: &str, bg: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!("{key}: {val}"))
                    .small()
                    .color(Color32::WHITE),
            );
        })
        .response
}

/// Launch the interactive desktop GUI (`eframe` + `wgpu`).
pub fn run_gui() -> Result<(), String> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("OK (ok-cfd v0.9.6-beta) — Offline Student CFD Workbench")
        .with_inner_size([1340.0, 840.0])
        .with_min_inner_size([960.0, 640.0]);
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

/// Deterministic, non-blocking headless smoke verification (no user clicks, no hardcoded paths).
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

    // 1b. Embedded OK window icon check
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

    // 4. Headless solver worker + contour image + temp-dir VTU/PVD export (no hardcoded E:\ok-cfd\tmp)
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
                    release_label: "v0.9.6-beta".to_owned(),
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

    // 5. Clean GCI formatter check (no raw `Some(...)`)
    let gci_sample = crate::worker::GuiGciSummary {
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
        // Center area contains bright vortex/K glyph pixels, corners remain transparent.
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
