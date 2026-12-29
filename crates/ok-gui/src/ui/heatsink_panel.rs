//! Finned Heat Sink 2D CHT & Pareto Front GUI Drawer (`ok-gui::ui::heatsink_panel`).
//!
//! Runs monolithic harmonic-mean 2D CHT on a parametric finned channel (`1..=10` fins),
//! executes Copper vs Aluminum Pareto sweeps (`R_th` vs `W_pump`), paints a live interactive
//! Pareto front / base temperature preview, and exports offline CSV/HTML reports.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{Color32, CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};
use ok_solver::{
    run_heatsink_pareto_sweep, solve_finned_heatsink_cht, BaseThermalBc, HeatSinkParams,
    HeatSinkParetoReport, HeatSinkResult, ParetoDesignPoint,
};

use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside the Finned Heat Sink drawer (single-pass `fa_bidi` tested).
#[must_use]
pub fn heatsink_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "هیت‌سینک پره‌دار",
        "مرز پارتو",
        "مقاومت حرارتی",
        "توان پمپاژ",
        "جاروب پارتو",
        "اجرای تک‌نقطه",
        "خروجی CSV/HTML",
    ]
}

enum HsJobOut {
    Single(HeatSinkResult),
    Pareto(HeatSinkParetoReport),
}

/// Self-contained GUI state for the Finned Heat Sink CHT + Pareto drawer.
pub struct HeatSinkDrawerState {
    pub open: bool,
    pub solid_idx: usize,
    pub fluid_idx: usize,
    pub n_fins: usize,
    pub h_fin_mm: f64,
    pub u_in: f64,
    pub q_base: f64,
    pub running: bool,
    pub single: Option<HeatSinkResult>,
    pub pareto: Option<HeatSinkParetoReport>,
    pub status: String,
    rx: Option<Receiver<Result<HsJobOut, String>>>,
}

const SOLIDS: [&str; 4] = [
    "aluminum_6061",
    "copper_pure",
    "carbon_steel",
    "stainless_304",
];
const FLUIDS: [&str; 3] = ["water_20c", "air_300k", "ethylene_glycol_20c"];

impl Default for HeatSinkDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            solid_idx: 0,
            fluid_idx: 0,
            n_fins: 4,
            h_fin_mm: 12.0,
            u_in: 0.04,
            q_base: 25_000.0,
            running: false,
            single: None,
            pareto: None,
            status: String::new(),
            rx: None,
        }
    }
}

impl HeatSinkDrawerState {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear = false;
        if let Some(rx) = &self.rx {
            if let Ok(res) = rx.try_recv() {
                self.running = false;
                clear = true;
                match res {
                    Ok(HsJobOut::Single(r)) => {
                        self.status = format!(
                            "R_th={:.5} K/W | W_pump={:.2e} W | T_max={:.1} K | e_imb={:.1e} | jump={:.1e}",
                            r.r_th_k_per_w,
                            r.w_pump_w,
                            r.t_base_max_k,
                            r.energy_imbalance,
                            r.flux_jump_rel
                        );
                        self.single = Some(r);
                    }
                    Ok(HsJobOut::Pareto(rep)) => {
                        self.status = format!(
                            "Pareto done: {} designs, {} optimal | best R_th={:.5} K/W ({})",
                            rep.points.len(),
                            rep.pareto_indices.len(),
                            rep.representative_result.r_th_k_per_w,
                            rep.representative_result.params.solid_id
                        );
                        self.single = Some(rep.representative_result.clone());
                        self.pareto = Some(rep);
                    }
                    Err(e) => self.status = format!("Error: {e}"),
                }
            }
        }
        if clear {
            self.rx = None;
        }
        if self.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(60));
        }
    }

    fn current_params(&self) -> HeatSinkParams {
        HeatSinkParams {
            n_fins: self.n_fins.clamp(1, 10),
            h_fin: (self.h_fin_mm * 1e-3).clamp(0.002, 0.017),
            u_in: self.u_in.clamp(0.005, 0.5),
            base_bc: BaseThermalBc::FixedHeatFlux(self.q_base.clamp(500.0, 200_000.0)),
            solid_id: SOLIDS[self.solid_idx.min(SOLIDS.len() - 1)].to_owned(),
            fluid_id: FLUIDS[self.fluid_idx.min(FLUIDS.len() - 1)].to_owned(),
            ..HeatSinkParams::default()
        }
    }

    fn start_single(&mut self) {
        let params = self.current_params();
        self.running = true;
        self.status = format!("Solving {} finned CHT...", params.solid_id);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(
                solve_finned_heatsink_cht(&params)
                    .map(HsJobOut::Single)
                    .map_err(|e| e.to_string()),
            );
        });
        self.rx = Some(rx);
    }

    fn start_pareto(&mut self) {
        let params = self.current_params();
        self.running = true;
        self.status = "Running Al vs Cu Pareto sweep...".to_owned();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(
                run_heatsink_pareto_sweep(
                    &params,
                    &["aluminum_6061", "copper_pure"],
                    &[2, 4, 6],
                    &[0.40, 0.70],
                    &[0.025, 0.055],
                )
                .map(HsJobOut::Pareto)
                .map_err(|e| e.to_string()),
            );
        });
        self.rx = Some(rx);
    }

    fn export_outputs(&mut self, ws_root: &str, release_label: &str) {
        let Some(rep) = &self.single else { return };
        let dir = PathBuf::from(ws_root).join("heatsink");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = e.to_string();
            return;
        }
        let pts: Vec<ParetoDesignPoint> = if let Some(pr) = &self.pareto {
            pr.points.clone()
        } else {
            vec![ParetoDesignPoint {
                id: 1,
                solid_id: rep.params.solid_id.clone(),
                fluid_id: rep.params.fluid_id.clone(),
                n_fins: rep.params.n_fins,
                h_fin_m: rep.params.h_fin,
                t_fin_m: rep.params.t_fin,
                u_in: rep.params.u_in,
                r_th_k_per_w: rep.r_th_k_per_w,
                w_pump_w: rep.w_pump_w,
                t_base_max_k: rep.t_base_max_k,
                t_bulk_out_k: rep.t_bulk_out_k,
                delta_p_pa: rep.delta_p_pa,
                nu_avg: rep.nu_avg,
                energy_imbalance: rep.energy_imbalance,
                flux_jump_rel: rep.flux_jump_rel,
                mass_imbalance: rep.mass_imbalance,
                is_pareto: true,
            }]
        };
        let io_res = (|| -> std::io::Result<()> {
            let mut cw = BufWriter::new(File::create(dir.join("heatsink_pareto.csv"))?);
            writeln!(
                cw,
                "id,solid_id,n_fins,h_fin_m,u_in,r_th_k_per_w,w_pump_w,t_base_max_k,delta_p_pa,nu_avg,is_pareto"
            )?;
            for p in &pts {
                writeln!(
                    cw,
                    "{},{},{},{:.4},{:.4},{:.6e},{:.6e},{:.3},{:.3},{:.3},{}",
                    p.id,
                    p.solid_id,
                    p.n_fins,
                    p.h_fin_m,
                    p.u_in,
                    p.r_th_k_per_w,
                    p.w_pump_w,
                    p.t_base_max_k,
                    p.delta_p_pa,
                    p.nu_avg,
                    p.is_pareto
                )?;
            }
            cw.flush()?;
            let mut rows = String::new();
            for p in &pts {
                let _ = writeln!(
                    rows,
                    "<tr><td>{}</td><td>{}</td><td>{}</td><td>{:.5}</td><td>{:.2e}</td><td>{:.2}</td><td>{}</td></tr>",
                    p.id, p.solid_id, p.n_fins, p.r_th_k_per_w, p.w_pump_w, p.t_base_max_k, p.is_pareto
                );
            }
            for (fname, dir_attr, lang_attr, title) in [
                (
                    "heatsink_report_fa.html",
                    "rtl",
                    "fa",
                    format!("گزارش هیت‌سینک پره‌دار و مرز پارتو ({release_label})"),
                ),
                (
                    "heatsink_report_en.html",
                    "ltr",
                    "en",
                    format!("Finned Heat Sink CHT & Pareto Report ({release_label})"),
                ),
            ] {
                let html = format!(
                    r#"<!DOCTYPE html><html lang="{lang_attr}" dir="{dir_attr}"><head><meta charset="utf-8"/><title>{title}</title></head><body style="font-family:'Vazirmatn','Segoe UI','Tahoma',sans-serif;margin:20px"><h1>{title}</h1><table border="1" cellpadding="5" cellspacing="0"><tr><th>#</th><th>Solid</th><th>Fins</th><th>R_th [K/W]</th><th>W_pump [W]</th><th>T_max [K]</th><th>Pareto</th></tr>{rows}</table><footer style="margin-top:12px;font-size:11px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0)</footer></body></html>"#
                );
                std::fs::write(dir.join(fname), html)?;
            }
            Ok(())
        })();
        self.status = match io_res {
            Ok(()) => format!("Exported -> {}", dir.display()),
            Err(e) => format!("Export error: {e}"),
        };
    }
}

/// Draw the floating Finned Heat Sink CHT & Pareto Optimization window.
pub fn draw_heatsink_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut HeatSinkDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("Finned Heat Sink CHT & Pareto", "هیت‌سینک پره‌دار و مرز پارتو"))
        .open(&mut open)
        .resizable(true)
        .default_width(620.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let ic_r = ui
                    .allocate_exact_size(Vec2::splat(18.0), egui::Sense::hover())
                    .0;
                paint_icon_themed(ui.painter(), ic_r, IconKind::Cht, pal, true);
                ui.label(
                    RichText::new(lang.t(
                        "Monolithic Harmonic-Mean 2D CHT · R_th vs W_pump Pareto Front",
                        "انتقال حرارت مزدوج میانگین همساز · بهینه‌سازی مقاومت حرارتی در برابر توان پمپاژ",
                    ))
                    .small()
                    .color(pal.text_secondary),
                );
            });
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Solid:", "جامد:"));
                for (i, s) in SOLIDS.iter().enumerate() {
                    ui.selectable_value(&mut st.solid_idx, i, *s);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Fluid:", "سیال:"));
                for (i, f) in FLUIDS.iter().enumerate() {
                    ui.selectable_value(&mut st.fluid_idx, i, *f);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Fins:", "پره‌ها:"));
                ui.add(egui::DragValue::new(&mut st.n_fins).range(1..=10));
                ui.label("h_fin [mm]:");
                ui.add(
                    egui::DragValue::new(&mut st.h_fin_mm)
                        .range(3.0..=17.0)
                        .speed(0.5),
                );
                ui.label("U_in [m/s]:");
                ui.add(
                    egui::DragValue::new(&mut st.u_in)
                        .range(0.01..=0.25)
                        .speed(0.005),
                );
                ui.label("q'' [W/m²]:");
                ui.add(
                    egui::DragValue::new(&mut st.q_base)
                        .range(1000.0..=100_000.0)
                        .speed(500.0),
                );
            });
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Run Single CHT", "اجرای تک‌نقطه")),
                    )
                    .clicked()
                {
                    st.start_single();
                }
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Pareto Sweep (Al vs Cu)", "جاروب پارتو")),
                    )
                    .clicked()
                {
                    st.start_pareto();
                }
                if ui
                    .add_enabled(
                        st.single.is_some(),
                        egui::Button::new(lang.t("Export CSV/HTML", "خروجی CSV/HTML")),
                    )
                    .clicked()
                {
                    st.export_outputs(default_ws, release_label);
                }
            });
            if !st.status.is_empty() {
                ui.label(
                    RichText::new(&st.status)
                        .monospace()
                        .small()
                        .color(pal.accent_text),
                );
            }
            if let Some(pr) = &st.pareto {
                let (rect, _) =
                    ui.allocate_exact_size(Vec2::new(560.0, 195.0), egui::Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::same(4), pal.canvas_bg);
                painter.rect_stroke(
                    rect,
                    CornerRadius::same(4),
                    Stroke::new(1.0_f32, pal.border),
                    egui::StrokeKind::Inside,
                );
                let (mut xmin, mut xmax, mut ymin, mut ymax) = (
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                );
                for p in &pr.points {
                    xmin = xmin.min(p.w_pump_w);
                    xmax = xmax.max(p.w_pump_w);
                    ymin = ymin.min(p.r_th_k_per_w);
                    ymax = ymax.max(p.r_th_k_per_w);
                }
                let dx = (xmax - xmin).max(1e-9);
                let dy = (ymax - ymin).max(1e-9);
                let inner = rect.shrink2(Vec2::new(Margin::same(18).left as f32 + 12.0, 18.0));
                let to_pos = |wp: f64, rth: f64| {
                    Pos2::new(
                        inner.left() + ((wp - xmin) / dx) as f32 * inner.width(),
                        inner.top() + (1.0 - ((rth - ymin) / dy) as f32) * inner.height(),
                    )
                };
                let front: Vec<Pos2> = pr
                    .pareto_indices
                    .iter()
                    .map(|&i| to_pos(pr.points[i].w_pump_w, pr.points[i].r_th_k_per_w))
                    .collect();
                if front.len() >= 2 {
                    painter.add(egui::Shape::line(
                        front,
                        Stroke::new(2.0_f32, Color32::from_rgb(22, 163, 74)),
                    ));
                }
                for p in &pr.points {
                    let c = if p.solid_id.contains("copper") {
                        Color32::from_rgb(217, 119, 6)
                    } else {
                        pal.accent
                    };
                    let r = if p.is_pareto { 5.0 } else { 3.2 };
                    painter.circle_filled(to_pos(p.w_pump_w, p.r_th_k_per_w), r, c);
                }
            }
        });
    st.open = open;
}
