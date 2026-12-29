//! GPU-Native LBM (`D3Q19 Esoteric-Pull FP16S`) & Method of Snapshots `POD/ROM`
//! Fluent-style GUI Drawer (`ok-gui::ui::lbm_panel`), keeping `app.rs <= 84,479` bytes.

use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Stroke, Vec2};
use ok_solver::{
    run_lbm_simulation, run_pod_study, LbmConfig, LbmPreset, LbmRunReport, PodCaseKind,
    PodStudyConfig, PodStudyReport,
};

use crate::fa_bidi;
use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside the LBM + POD/ROM drawer (single-pass `fa_bidi` checked).
#[must_use]
pub fn lbm_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "شتاب‌دهنده LBM و POD",
        "حفره سه‌بعدی LBM",
        "جابه‌جایی طبیعی سه‌بعدی D3Q7",
        "استوانه Re=100",
        "کانتور دما (T)",
        "اجرای LBM روی GPU",
        "اجرای مدل کاهیده POD",
        "انرژی تجمعی مودها",
        "پروفیل مقایسه ROM و FVM",
        "رانش جرم و پهنای باند",
    ]
}

fn txt(lang: Lang, en: &str, fa: &str) -> String {
    match lang {
        Lang::En => en.to_owned(),
        Lang::Fa => fa_bidi::shape_rtl(fa),
    }
}

/// Active mode tab inside the LBM / POD accelerator drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LbmDrawerTab {
    #[default]
    LbmGpu,
    PodRom,
}

/// Self-contained GUI drawer state for GPU-Native LBM (`D3Q19`) and `POD/ROM`.
pub struct LbmDrawerState {
    pub open: bool,
    pub tab: LbmDrawerTab,
    // LBM controls
    pub lbm_preset: LbmPreset,
    pub lbm_n: usize,
    pub lbm_re: f64,
    pub lbm_ra: f64,
    pub lbm_steps: usize,
    pub lbm_smagorinsky: bool,
    pub lbm_show_temp: bool,
    pub lbm_running: bool,
    pub lbm_report: Option<LbmRunReport>,
    pub lbm_status: String,
    lbm_rx: Option<Receiver<Result<LbmRunReport, String>>>,
    // POD controls
    pub pod_case: PodCaseKind,
    pub pod_n: usize,
    pub pod_eval: f64,
    pub pod_running: bool,
    pub pod_report: Option<PodStudyReport>,
    pub pod_status: String,
    pod_rx: Option<Receiver<Result<PodStudyReport, String>>>,
}

impl Default for LbmDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            tab: LbmDrawerTab::LbmGpu,
            lbm_preset: LbmPreset::Cavity3D,
            lbm_n: 32,
            lbm_re: 100.0,
            lbm_ra: 1.0e5,
            lbm_steps: 200,
            lbm_smagorinsky: false,
            lbm_show_temp: true,
            lbm_running: false,
            lbm_report: None,
            lbm_status: String::new(),
            lbm_rx: None,
            pod_case: PodCaseKind::Cavity,
            pod_n: 20,
            pod_eval: 200.0,
            pod_running: false,
            pod_report: None,
            pod_status: String::new(),
            pod_rx: None,
        }
    }
}

fn color_turbo(t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    const S: [(f32, u8, u8, u8); 5] = [
        (0.00, 30, 58, 138),
        (0.25, 14, 116, 144),
        (0.50, 34, 197, 94),
        (0.75, 234, 179, 8),
        (1.00, 220, 38, 38),
    ];
    for w in S.windows(2) {
        if t >= w[0].0 && t <= w[1].0 {
            let f = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
            return Color32::from_rgb(
                (w[0].1 as f32 + f * (w[1].1 as f32 - w[0].1 as f32)).round() as u8,
                (w[0].2 as f32 + f * (w[1].2 as f32 - w[0].2 as f32)).round() as u8,
                (w[0].3 as f32 + f * (w[1].3 as f32 - w[0].3 as f32)).round() as u8,
            );
        }
    }
    Color32::from_rgb(220, 38, 38)
}

impl LbmDrawerState {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear_lbm = false;
        if let Some(rx) = &self.lbm_rx {
            if let Ok(res) = rx.try_recv() {
                self.lbm_running = false;
                clear_lbm = true;
                match res {
                    Ok(r) => {
                        self.lbm_status = format!(
                            "{} | {:.1} MLUPs/s | {:.1} GB/s | {:.1} MiB ({:.1} B/cell) | drift={:.2e}",
                            if r.used_gpu { "GPU" } else { "CPU" },
                            r.mlups_per_s,
                            r.effective_gb_per_s,
                            r.vram_mib,
                            r.bytes_per_cell,
                            r.mass_drift
                        );
                        self.lbm_report = Some(r);
                    }
                    Err(e) => self.lbm_status = format!("Error: {e}"),
                }
            }
        }
        if clear_lbm {
            self.lbm_rx = None;
        }

        let mut clear_pod = false;
        if let Some(rx) = &self.pod_rx {
            if let Ok(res) = rx.try_recv() {
                self.pod_running = false;
                clear_pod = true;
                match res {
                    Ok(r) => {
                        self.pod_status = format!(
                            "E(r=3)={:.2}% | held-out L2={:.3}% | ROM={:.3}ms ({:.0}x) | op_res={:.2e}",
                            r.energy_r3_pct,
                            r.held_out.velocity_l2_rel * 100.0,
                            r.held_out.rom_ms,
                            r.held_out.speedup_ratio,
                            r.held_out.rom_operator_residual_rel
                        );
                        self.pod_report = Some(r);
                    }
                    Err(e) => self.pod_status = format!("Error: {e}"),
                }
            }
        }
        if clear_pod {
            self.pod_rx = None;
        }
        if self.lbm_running || self.pod_running {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        }
    }

    fn start_lbm(&mut self) {
        let mut cfg = match self.lbm_preset {
            LbmPreset::Cavity3D => LbmConfig::cavity_3d(self.lbm_n, self.lbm_re, self.lbm_steps),
            LbmPreset::Cylinder => LbmConfig::cylinder(self.lbm_n, self.lbm_re, self.lbm_steps),
            LbmPreset::DeVahlDavis3D => LbmConfig::dvd_3d(self.lbm_n, self.lbm_ra, self.lbm_steps),
        };
        cfg.smagorinsky = self.lbm_smagorinsky;
        self.lbm_running = true;
        self.lbm_status = format!(
            "Running LBM {} {}x{}x{} ({} steps)...",
            cfg.preset.as_str(),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            cfg.steps
        );
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(run_lbm_simulation(&cfg));
        });
        self.lbm_rx = Some(rx);
    }

    fn start_pod(&mut self) {
        let cfg = PodStudyConfig {
            case: self.pod_case,
            grid_n: self.pod_n.clamp(12, 48),
            snapshot_params: vec![50.0, 100.0, 150.0, 250.0],
            eval_param: self.pod_eval,
            extrap_param: Some(300.0),
            max_modes: None,
            max_iters: 1000,
            tol: 1e-6,
        };
        self.pod_running = true;
        self.pod_status = format!(
            "Training POD/ROM ({}, N={}, eval={:.0})...",
            cfg.case.as_str(),
            cfg.grid_n,
            cfg.eval_param
        );
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(run_pod_study(&cfg));
        });
        self.pod_rx = Some(rx);
    }
}

/// Render the floating GPU-Native LBM + Method of Snapshots POD/ROM drawer window.
pub fn draw_lbm_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    state: &mut LbmDrawerState,
    _ws_root: &str,
    _release_label: &str,
) {
    if !state.open {
        return;
    }
    let title = txt(
        lang,
        "GPU-Native LBM (D3Q19 FP16S) & POD/ROM Accelerator",
        "شتاب‌دهنده LBM و POD",
    );
    let mut open = state.open;
    egui::Window::new(title)
        .id(egui::Id::new("ok_lbm_pod_drawer"))
        .open(&mut open)
        .default_width(540.0)
        .default_height(460.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let icon_r = ui
                    .allocate_exact_size(Vec2::splat(18.0), egui::Sense::hover())
                    .0;
                paint_icon_themed(ui.painter(), icon_r, IconKind::Benchmark, pal, true);
                ui.selectable_value(
                    &mut state.tab,
                    LbmDrawerTab::LbmGpu,
                    txt(lang, "GPU-Native LBM (D3Q19)", "حفره سه‌بعدی LBM"),
                );
                ui.selectable_value(
                    &mut state.tab,
                    LbmDrawerTab::PodRom,
                    txt(lang, "Method of Snapshots POD/ROM", "اجرای مدل کاهیده POD"),
                );
            });
            ui.separator();

            match state.tab {
                LbmDrawerTab::LbmGpu => draw_lbm_tab(ui, lang, pal, state),
                LbmDrawerTab::PodRom => draw_pod_tab(ui, lang, pal, state),
            }
        });
    state.open = open;
}

fn draw_lbm_tab(ui: &mut egui::Ui, lang: Lang, pal: &Palette, state: &mut LbmDrawerState) {
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut state.lbm_preset,
            LbmPreset::Cavity3D,
            txt(lang, "Cavity 3D", "حفره سه‌بعدی LBM"),
        );
        ui.selectable_value(
            &mut state.lbm_preset,
            LbmPreset::Cylinder,
            txt(lang, "Cylinder Re=100", "استوانه Re=100"),
        );
        ui.selectable_value(
            &mut state.lbm_preset,
            LbmPreset::DeVahlDavis3D,
            txt(
                lang,
                "De Vahl Davis 3D (D3Q7)",
                "جابه‌جایی طبیعی سه‌بعدی D3Q7",
            ),
        );
        ui.label("N:");
        ui.add(
            egui::DragValue::new(&mut state.lbm_n)
                .range(16..=128)
                .speed(4),
        );
        if state.lbm_preset == LbmPreset::DeVahlDavis3D {
            ui.label("Ra:");
            ui.add(
                egui::DragValue::new(&mut state.lbm_ra)
                    .range(1e3..=1e6)
                    .speed(1e3),
            );
            ui.checkbox(
                &mut state.lbm_show_temp,
                txt(lang, "Show T", "کانتور دما (T)"),
            );
        } else {
            ui.label("Re:");
            ui.add(
                egui::DragValue::new(&mut state.lbm_re)
                    .range(20.0..=1000.0)
                    .speed(10.0),
            );
            ui.checkbox(&mut state.lbm_smagorinsky, "Smagorinsky (Cs=0.173)");
        }
        ui.label("Steps:");
        ui.add(
            egui::DragValue::new(&mut state.lbm_steps)
                .range(50..=10000)
                .speed(50),
        );
    });

    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                !state.lbm_running,
                egui::Button::new(txt(lang, "Run GPU LBM", "اجرای LBM روی GPU")),
            )
            .clicked()
        {
            state.start_lbm();
        }
        if !state.lbm_status.is_empty() {
            ui.label(
                RichText::new(&state.lbm_status)
                    .small()
                    .color(pal.text_secondary),
            );
        }
    });

    if let Some(rep) = &state.lbm_report {
        ui.separator();
        ui.label(
            RichText::new(format!(
                "{} | {}x{}x{} ({} cells) | {:.2} MLUPs/s | {:.2} GB/s | {:.2} MiB ({:.1} B/cell) | mass_drift={:.2e}",
                rep.backend,
                rep.nx,
                rep.ny,
                rep.nz,
                rep.n_cells,
                rep.mlups_per_s,
                rep.effective_gb_per_s,
                rep.vram_mib,
                rep.bytes_per_cell,
                rep.mass_drift
            ))
            .monospace()
            .small(),
        );
        if let Some(tm) = &rep.thermal_metrics {
            ui.label(
                RichText::new(format!(
                    "De Vahl Davis 3D (Ra={:.1e}, Pr={:.2}) | Nu_hot={:.3} (ref={:.3}, err={:.2}%) | Nu_cold={:.3} | energy_drift={:.2e}",
                    tm.rayleigh,
                    tm.prandtl,
                    tm.nu_hot,
                    tm.nu_ref_3d,
                    tm.nu_err_pct,
                    tm.nu_cold,
                    tm.energy_drift
                ))
                .monospace()
                .small(),
            );
        }
        let (rect, _) = ui.allocate_exact_size(Vec2::new(500.0, 210.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), pal.canvas_bg);
        let use_temp = state.lbm_show_temp && rep.midplane_temp.is_some();
        let slice_vals: &[f32] = if use_temp {
            rep.midplane_temp.as_deref().unwrap_or(&rep.midplane_umag)
        } else {
            &rep.midplane_umag
        };
        let (vmin, vmax) = if use_temp {
            (-0.5_f32, 0.5_f32)
        } else {
            (0.0_f32, slice_vals.iter().copied().fold(1e-6_f32, f32::max))
        };
        let vspan = (vmax - vmin).max(1e-6);
        let step_x = (rep.nx / 64).max(1);
        let step_y = (rep.ny / 48).max(1);
        let cw = rect.width() / (rep.nx as f32 / step_x as f32);
        let ch = rect.height() / (rep.ny as f32 / step_y as f32);
        for (jy, y) in (0..rep.ny).step_by(step_y).enumerate() {
            for (ix, x) in (0..rep.nx).step_by(step_x).enumerate() {
                let v = slice_vals[x + rep.nx * y];
                let col = color_turbo((v - vmin) / vspan);
                let cell_r = Rect::from_min_size(
                    Pos2::new(
                        rect.left() + ix as f32 * cw,
                        rect.bottom() - (jy as f32 + 1.0) * ch,
                    ),
                    Vec2::new(cw + 0.5, ch + 0.5),
                );
                painter.rect_filled(cell_r, CornerRadius::ZERO, col);
            }
        }
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, pal.border),
            egui::StrokeKind::Inside,
        );
    }
}

fn draw_pod_tab(ui: &mut egui::Ui, lang: Lang, pal: &Palette, state: &mut LbmDrawerState) {
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut state.pod_case, PodCaseKind::Cavity, "Cavity");
        ui.selectable_value(&mut state.pod_case, PodCaseKind::Poiseuille, "Poiseuille");
        ui.label("N:");
        ui.add(
            egui::DragValue::new(&mut state.pod_n)
                .range(12..=40)
                .speed(2),
        );
        ui.label("Eval Re:");
        ui.add(
            egui::DragValue::new(&mut state.pod_eval)
                .range(60.0..=240.0)
                .speed(5.0),
        );
    });

    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                !state.pod_running,
                egui::Button::new(txt(lang, "Run POD/ROM Study", "اجرای مدل کاهیده POD")),
            )
            .clicked()
        {
            state.start_pod();
        }
        if !state.pod_status.is_empty() {
            ui.label(
                RichText::new(&state.pod_status)
                    .small()
                    .color(pal.text_secondary),
            );
        }
    });

    if let Some(rep) = &state.pod_report {
        ui.separator();
        ui.label(
            RichText::new(format!(
                "Energy r=1:{:.2}% r=2:{:.2}% r=3:{:.2}% | Held-out L2={:.3}% | ROM={:.3}ms vs FVM={:.1}ms ({:.0}x) | ||Au-b||/||b||={:.2e}",
                rep.energy_r1_pct,
                rep.energy_r2_pct,
                rep.energy_r3_pct,
                rep.held_out.velocity_l2_rel * 100.0,
                rep.held_out.rom_ms,
                rep.held_out.fvm_ms,
                rep.held_out.speedup_ratio,
                rep.held_out.rom_operator_residual_rel
            ))
            .monospace()
            .small(),
        );
        // Simple vector bar chart of POD cumulative energy
        let (rect, _) = ui.allocate_exact_size(Vec2::new(500.0, 140.0), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), pal.canvas_bg);
        let m = rep.cumulative_energy_pct.len().max(1);
        let bw = (rect.width() - 24.0) / m as f32;
        for (k, &pct) in rep.cumulative_energy_pct.iter().enumerate() {
            let frac = (pct / 100.0).clamp(0.0, 1.0) as f32;
            let h = frac * (rect.height() - 24.0);
            let r = Rect::from_min_size(
                Pos2::new(
                    rect.left() + 12.0 + k as f32 * bw + 4.0,
                    rect.bottom() - 12.0 - h,
                ),
                Vec2::new((bw - 8.0).max(8.0), h.max(2.0)),
            );
            painter.rect_filled(r, CornerRadius::same(3), pal.accent);
        }
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, pal.border),
            egui::StrokeKind::Inside,
        );
    }
}
