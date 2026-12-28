//! OK (`ok-cfd-gui`) — Bilingual (`FA/RTL` & `EN/LTR`) 100% GPU-rendered desktop GUI (`egui` + `wgpu`).
//!
//! Separate binary from `ok-cfd.exe` so the headless CLI/MCP binary remains ultra-light.
//! Pass `--smoke-test` for a deterministic, non-blocking headless verification (no user clicks).

mod fa_bidi;
mod i18n;
mod viewport;
mod worker;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

use egui::{Color32, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions, Vec2};
use i18n::Lang;
use ok_solver::SolveProgress;
use viewport::{
    build_contour_image, paint_colorbar, paint_velocity_vectors, FieldKind, FieldSnapshot,
};
use worker::{
    export_quick_gci, export_snapshot_vtu_pvd, spawn_solver_job, BackendChoice, CaseChoice,
    PrecondChoice, RunOutcome, RunParams, WorkerMsg,
};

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
    let loaded = load_persian_font_bytes();
    if let Some((path, bytes)) = loaded {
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

struct OkGuiApp {
    lang: Lang,
    font_source: String,
    adapter_label: String,
    logical_cpus: usize,

    // Setup state
    case_choice: CaseChoice,
    custom_path: String,
    grid_n: usize,
    param_val: f64,
    backend_choice: BackendChoice,
    max_threads: usize,
    precond_choice: PrecondChoice,
    max_iterations: usize,
    residual_tol_exp: f64,

    // Live run state
    running: bool,
    cancel_flag: Option<Arc<AtomicBool>>,
    rx: Option<Receiver<WorkerMsg>>,
    history: Vec<SolveProgress>,
    outcome: Option<RunOutcome>,
    status_note: String,

    // GPU visualization state
    snapshot: Option<FieldSnapshot>,
    field_kind: FieldKind,
    show_vectors: bool,
    contour_tex: Option<TextureHandle>,
    contour_dirty: bool,
    contour_vmin: f64,
    contour_vmax: f64,
    contour_label: &'static str,
}

impl OkGuiApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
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

        Self {
            lang: Lang::En,
            font_source,
            adapter_label,
            logical_cpus,
            case_choice: CaseChoice::Poiseuille2D,
            custom_path: String::new(),
            grid_n: 16,
            param_val: 100.0,
            backend_choice: BackendChoice::GpuFirst,
            max_threads: 2,
            precond_choice: PrecondChoice::Amg,
            max_iterations: 2000,
            residual_tol_exp: -6.0,
            running: false,
            cancel_flag: None,
            rx: None,
            history: Vec::new(),
            outcome: None,
            status_note: "Ready".to_owned(),
            snapshot: None,
            field_kind: FieldKind::VelocityMag,
            show_vectors: true,
            contour_tex: None,
            contour_dirty: false,
            contour_vmin: 0.0,
            contour_vmax: 1.0,
            contour_label: "|u| [m/s]",
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let mut finished = false;
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    WorkerMsg::Progress(p) => {
                        self.history.push(p);
                        if self.history.len() > 4000 {
                            self.history.drain(0..500);
                        }
                    }
                    WorkerMsg::Finished { snapshot, outcome } => {
                        self.status_note = format!(
                            "{} | {} iters | {:.1} ms",
                            outcome.termination, outcome.iterations, outcome.elapsed_ms
                        );
                        self.snapshot = Some(*snapshot);
                        self.outcome = Some(outcome);
                        self.contour_dirty = true;
                        finished = true;
                    }
                    WorkerMsg::Error(e) => {
                        self.status_note = format!("ERROR: {e}");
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
        if self.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    fn start_run(&mut self) {
        if self.running {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        self.history.clear();
        self.outcome = None;
        self.running = true;
        self.status_note = self.lang.t("Running...", "در حال اجرا...");
        self.cancel_flag = Some(Arc::clone(&cancel));
        self.rx = Some(rx);

        let params = RunParams {
            case_choice: self.case_choice,
            custom_path: if self.custom_path.trim().is_empty() {
                None
            } else {
                Some(PathBuf::from(self.custom_path.trim()))
            },
            grid_n: self.grid_n,
            param: self.param_val,
            backend_choice: self.backend_choice,
            max_threads: self.max_threads,
            precond_choice: self.precond_choice,
            max_iterations: self.max_iterations,
            residual_tol: 10.0_f64.powf(self.residual_tol_exp),
        };
        spawn_solver_job(params, cancel, tx);
    }

    fn stop_run(&mut self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
            self.status_note = self.lang.t("Stopping...", "در حال توقف...");
        }
    }

    fn draw_sidebar(&mut self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.heading(l.t("Simulation Setup", "تنظیمات شبیه‌سازی"));
        ui.separator();

        ui.label(RichText::new(l.t("Case / Mesh", "کیس / مش")).strong());
        egui::ComboBox::from_id_salt("case_combo")
            .selected_text(match self.case_choice {
                CaseChoice::Poiseuille2D => l.t("Poiseuille 2D", "پوازی ۲بعدی"),
                CaseChoice::Cavity => l.t("Lid-Driven Cavity", "حفرهٔ درپوش‌متحرک"),
                CaseChoice::DeVahlDavis => l.t("De Vahl Davis", "دو وال دیویس"),
                CaseChoice::Bfs => l.t("Backward-Facing Step", "پلهٔ رو به عقب"),
                CaseChoice::CustomFile => l.t("Local .json / .msh", "فایل محلی .json/.msh"),
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::Poiseuille2D,
                    "Poiseuille 2D",
                );
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::Cavity,
                    "Lid-Driven Cavity",
                );
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::DeVahlDavis,
                    "De Vahl Davis",
                );
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::Bfs,
                    "Backward-Facing Step",
                );
                ui.selectable_value(
                    &mut self.case_choice,
                    CaseChoice::CustomFile,
                    "Custom .json / .msh",
                );
            });

        if matches!(self.case_choice, CaseChoice::CustomFile) {
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut self.custom_path);
                if ui.button(l.t("Browse", "انتخاب")).clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("CFD Case / Mesh", &["json", "msh"])
                        .pick_file()
                    {
                        self.custom_path = p.display().to_string();
                    }
                }
            });
        } else {
            ui.add(egui::Slider::new(&mut self.grid_n, 8..=64).text(l.t("Grid N", "ابعاد شبکه N")));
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

        ui.add_space(10.0);
        ui.label(RichText::new(l.t("Backend & Resources", "موتور محاسباتی و منابع")).strong());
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
                .text(l.t("Max CPU Threads", "حداکثر رشتهٔ CPU")),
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

        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let start_btn = ui.add_enabled(
                !self.running,
                egui::Button::new(RichText::new(l.t("Start", "شروع")).strong())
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

        ui.add_space(10.0);
        ui.separator();
        ui.label(RichText::new(l.t("Export", "خروجی")).strong());
        let has_snap = self.snapshot.is_some();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(has_snap, egui::Button::new(".vtu"))
                .clicked()
            {
                if let Some(snap) = &self.snapshot {
                    let path = PathBuf::from("E:/ok-cfd/tmp/gui_export.vtu");
                    self.status_note = match export_snapshot_vtu_pvd(snap, &path, false) {
                        Ok(p) => format!("Exported {}", p.display()),
                        Err(e) => format!("Export failed: {e}"),
                    };
                }
            }
            if ui
                .add_enabled(has_snap, egui::Button::new(".pvd"))
                .clicked()
            {
                if let Some(snap) = &self.snapshot {
                    let path = PathBuf::from("E:/ok-cfd/tmp/gui_export.vtu");
                    self.status_note = match export_snapshot_vtu_pvd(snap, &path, true) {
                        Ok(p) => format!("Exported {}", p.display()),
                        Err(e) => format!("Export failed: {e}"),
                    };
                }
            }
            if ui.button("GCI").clicked() {
                let path = PathBuf::from("E:/ok-cfd/tmp/gui_gci_report.json");
                self.status_note = match export_quick_gci(&path) {
                    Ok(msg) => msg,
                    Err(e) => format!("GCI failed: {e}"),
                };
            }
        });

        ui.add_space(10.0);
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
            RichText::new(&self.status_note)
                .small()
                .color(Color32::LIGHT_GRAY),
        );
    }

    fn draw_verdict_strip(&self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.horizontal_wrapped(|ui| {
            let (term, verif, valid, backend, res_str, mass_str, qoi) = match &self.outcome {
                Some(o) => (
                    o.termination.as_str(),
                    o.verification.as_str(),
                    o.validation.as_str(),
                    o.backend_used.as_str(),
                    format!("u={:.1e} v={:.1e} p={:.1e}", o.res_u, o.res_v, o.res_p),
                    format!("{:.2e}", o.mass_imbalance),
                    o.qoi_summary.as_str(),
                ),
                None => (
                    if self.running { "Running" } else { "NotRun" },
                    "Unproven",
                    "Unproven",
                    self.adapter_label.as_str(),
                    "-".to_owned(),
                    "-".to_owned(),
                    "-",
                ),
            };
            badge(
                ui,
                &l.t("Term", "وضعیت"),
                term,
                if term == "Converged" {
                    Color32::from_rgb(35, 130, 80)
                } else {
                    Color32::from_rgb(60, 75, 95)
                },
            );
            badge(
                ui,
                &l.t("Verified", "راستی‌آزمایی"),
                verif,
                if verif == "Verified" {
                    Color32::from_rgb(20, 110, 165)
                } else {
                    Color32::from_rgb(80, 80, 90)
                },
            );
            badge(
                ui,
                &l.t("Validation", "اعتبارسنجی"),
                valid,
                Color32::from_rgb(130, 95, 35),
            );
            ui.label(
                RichText::new(format!("{res_str} | mass={mass_str} | {qoi}"))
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
            ui.checkbox(&mut self.show_vectors, l.t("Vectors", "بردارها"));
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
                let tex = ctx.load_texture("contour_gpu", img, TextureOptions::LINEAR);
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
        } else {
            painter.text(
                outer_rect.center(),
                egui::Align2::CENTER_CENTER,
                l.t(
                    "Click Start to solve and render field contours on GPU",
                    "برای حل و رسم کانتور روی GPU دکمه شروع را بزنید",
                ),
                egui::FontId::proportional(15.0),
                Color32::from_gray(160),
            );
        }
    }

    fn draw_residual_plot(&self, ui: &mut egui::Ui) {
        let l = self.lang;
        ui.label(
            RichText::new(l.t("Live Convergence (log10)", "نمودار همگرایی زنده (log10)")).strong(),
        );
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
}

impl eframe::App for OkGuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker(ctx);
        let l = self.lang;

        egui::TopBottomPanel::top("ok_top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading(
                    RichText::new("OK · ok-cfd v0.9.0-rc1").color(Color32::from_rgb(120, 195, 255)),
                );
                ui.label(RichText::new("|").weak());
                ui.label(
                    RichText::new(l.t("100% GPU-Rendered (wgpu)", "رندر ۱۰۰٪ GPU (wgpu)")).small(),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let toggle_lbl = match self.lang {
                        Lang::En => "فارسی (RTL)",
                        Lang::Fa => "English (LTR)",
                    };
                    if ui.button(fa_bidi::shape_rtl(toggle_lbl)).clicked() {
                        self.lang.toggle();
                    }
                });
            });
        });

        let panel = if l.is_rtl() {
            egui::SidePanel::right("ok_side")
        } else {
            egui::SidePanel::left("ok_side")
        };
        panel.resizable(false).exact_width(290.0).show(ctx, |ui| {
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
    }
}

fn badge(ui: &mut egui::Ui, key: &str, val: &str, bg: Color32) {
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
        });
}

fn run_smoke_test() -> Result<(), String> {
    println!("GUI_SMOKE_START");
    // 1. Bilingual shaping check
    let fa_sample = fa_bidi::shape_rtl("موتور CFD با رندر GPU");
    if fa_sample.is_empty() || !fa_sample.contains("GPU") || !fa_sample.contains("CFD") {
        return Err("Persian reshaper check failed".to_owned());
    }
    println!("GUI_SMOKE_I18N=PASS");

    // 2. Runtime Persian TTF availability check
    match load_persian_font_bytes() {
        Some((p, bytes)) => println!("GUI_SMOKE_FONT=FOUND ({p}, {} bytes)", bytes.len()),
        None => println!("GUI_SMOKE_FONT=FALLBACK (no system Persian TTF)"),
    }

    // 3. Real wgpu offscreen render-pipeline check
    match viewport::verify_wgpu_offscreen_render() {
        Ok(msg) => println!("GUI_SMOKE_WGPU={msg}"),
        Err(err) => println!("GUI_SMOKE_WGPU=FALLBACK ({err})"),
    }

    // 4. Headless solver worker + contour image + VTU/PVD export check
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
                let out_vtu = PathBuf::from("E:/ok-cfd/tmp/gui_smoke_test.vtu");
                let pvd = export_snapshot_vtu_pvd(&snapshot, &out_vtu, true)?;
                println!(
                    "GUI_SMOKE_EXPORT=PASS vtu={} pvd={}",
                    out_vtu.display(),
                    pvd.display()
                );
                let _ = std::fs::remove_file(&out_vtu);
                let _ = std::fs::remove_file(&pvd);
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
    println!("GUI_SMOKE=PASS");
    Ok(())
}

fn main() -> eframe::Result<()> {
    if std::env::args().any(|a| a == "--smoke-test") {
        if let Err(err) = run_smoke_test() {
            eprintln!("GUI_SMOKE=FAIL: {err}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("OK (ok-cfd v0.9.0-rc1) — GPU CFD Studio")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([920.0, 620.0]),
        ..Default::default()
    };
    eframe::run_native(
        "ok-cfd-gui",
        options,
        Box::new(|cc| Ok(Box::new(OkGuiApp::new(cc)))),
    )
}
