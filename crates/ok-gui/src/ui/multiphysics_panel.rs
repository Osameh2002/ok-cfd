//! Applied Multiphysics GUI Drawer (`ok-gui::ui::multiphysics_panel`):
//! Species Transport (`Pe=1, 20`, 2D plume), Porous Media (`Darcy-Forchheimer` & baffle),
//! and Rotating Flows (`Taylor-Couette O-grid` & `MRF Solid-Body`).

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{Color32, CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};
use ok_solver::{run_multiphysics_preset, MultiphysicsPreset, MultiphysicsResult};

use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside the Multiphysics drawer (`fa_bidi` single-pass tested).
#[must_use]
pub fn multiphysics_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "چندفیزیکی",
        "انتقال گونه",
        "محیط متخلخل",
        "تراوایی",
        "قاب چرخان",
        "دیواره دوار",
        "اجرای مدل",
        "خروجی CSV/HTML",
    ]
}

/// Self-contained GUI state for the Multiphysics tool drawer (keeps `app.rs` untouched in size).
#[derive(Default)]
pub struct MultiphysicsDrawerState {
    pub open: bool,
    pub preset: MultiphysicsPreset,
    pub running: bool,
    pub result: Option<MultiphysicsResult>,
    pub status: String,
    rx: Option<Receiver<Result<MultiphysicsResult, String>>>,
}

impl MultiphysicsDrawerState {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear = false;
        if let Some(rx) = &self.rx {
            if let Ok(res) = rx.try_recv() {
                self.running = false;
                clear = true;
                match res {
                    Ok(r) => {
                        self.status = r.summary_line.clone();
                        self.result = Some(r);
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

    fn start_solve(&mut self) {
        let preset = self.preset;
        self.running = true;
        self.status = format!("Running {}...", preset.as_str());
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(run_multiphysics_preset(preset).map_err(|e| e.to_string()));
        });
        self.rx = Some(rx);
    }

    fn export_reports(&mut self, ws_root: &str, release_label: &str) {
        let Some(res) = &self.result else { return };
        let dir = PathBuf::from(ws_root)
            .join("multiphysics")
            .join(res.preset.as_str());
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = e.to_string();
            return;
        }
        let io_res = (|| -> std::io::Result<()> {
            let mut cw = BufWriter::new(File::create(dir.join("multiphysics_profile.csv"))?);
            writeln!(cw, "s,numerical,exact")?;
            for s in &res.samples {
                writeln!(cw, "{:.8e},{:.8e},{:.8e}", s.s, s.numerical, s.exact)?;
            }
            cw.flush()?;
            let mut p_n = String::new();
            let mut p_e = String::new();
            let (mut xmin, mut xmax, mut ymin, mut ymax) = (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            );
            for s in &res.samples {
                xmin = xmin.min(s.s);
                xmax = xmax.max(s.s);
                ymin = ymin.min(s.numerical).min(s.exact);
                ymax = ymax.max(s.numerical).max(s.exact);
            }
            let dx = (xmax - xmin).max(1e-12);
            let dy = (ymax - ymin).max(1e-9);
            for (i, s) in res.samples.iter().enumerate() {
                let x = 50.0 + ((s.s - xmin) / dx) * 540.0;
                let yn = 170.0 - ((s.numerical - ymin) / dy) * 130.0;
                let ye = 170.0 - ((s.exact - ymin) / dy) * 130.0;
                if i > 0 {
                    p_n.push(' ');
                    p_e.push(' ');
                }
                let _ = write!(p_n, "{x:.1},{yn:.1}");
                let _ = write!(p_e, "{x:.1},{ye:.1}");
            }
            for (fname, dir_attr, lang_attr, title) in [
                (
                    "multiphysics_report_fa.html",
                    "rtl",
                    "fa",
                    format!("گزارش چندفیزیکی ({release_label})"),
                ),
                (
                    "multiphysics_report_en.html",
                    "ltr",
                    "en",
                    format!("Multiphysics Report ({release_label})"),
                ),
            ] {
                let html = format!(
                    r##"<!DOCTYPE html><html lang="{lang_attr}" dir="{dir_attr}"><head><meta charset="utf-8"/><title>{title}</title></head><body style="font-family:'Vazirmatn','Segoe UI','Tahoma',sans-serif;margin:20px"><h1>{title}</h1><p>{} | AnalyticalMultiphysics</p><div dir="ltr"><svg viewBox="0 0 640 200" width="100%" style="max-width:640px;background:#f8fafc;border:1px solid #cbd5e1"><polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{p_e}"/><polyline fill="none" stroke="#0b63ce" stroke-width="2" points="{p_n}"/></svg></div></body></html>"##,
                    res.summary_line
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

/// Draw the floating Applied Multiphysics tool window.
pub fn draw_multiphysics_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut MultiphysicsDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("Applied Multiphysics", "چندفیزیکی کاربردی"))
        .open(&mut open)
        .resizable(true)
        .default_width(600.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let ic_r = ui
                    .allocate_exact_size(Vec2::splat(18.0), egui::Sense::hover())
                    .0;
                paint_icon_themed(ui.painter(), ic_r, IconKind::Physics, pal, true);
                ui.label(
                    RichText::new(lang.t(
                        "Species Transport · Porous Darcy-Forchheimer · Taylor-Couette / MRF",
                        "انتقال گونه · محیط متخلخل (تراوایی) · دیواره دوار و قاب چرخان",
                    ))
                    .small()
                    .color(pal.text_secondary),
                );
            });
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                for p in MultiphysicsPreset::ALL {
                    ui.selectable_value(&mut st.preset, p, lang.t(p.label_en(), p.label_fa()));
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Run Model", "اجرای مدل")),
                    )
                    .clicked()
                {
                    st.start_solve();
                }
                if ui
                    .add_enabled(
                        st.result.is_some(),
                        egui::Button::new(lang.t("Export CSV/HTML", "خروجی CSV/HTML")),
                    )
                    .clicked()
                {
                    st.export_reports(default_ws, release_label);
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
            if let Some(res) = &st.result {
                if res.samples.len() >= 2 {
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(540.0, 185.0), egui::Sense::hover());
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
                    for s in &res.samples {
                        xmin = xmin.min(s.s);
                        xmax = xmax.max(s.s);
                        ymin = ymin.min(s.numerical).min(s.exact);
                        ymax = ymax.max(s.numerical).max(s.exact);
                    }
                    let dx = (xmax - xmin).max(1e-12);
                    let dy = (ymax - ymin).max(1e-9);
                    let pad = Margin::same(16);
                    let inner = rect.shrink2(Vec2::new(pad.left as f32 + 12.0, pad.top as f32));
                    let mut pn = Vec::with_capacity(res.samples.len());
                    let mut pe = Vec::with_capacity(res.samples.len());
                    for s in &res.samples {
                        let fx = ((s.s - xmin) / dx) as f32;
                        let yn = 1.0 - ((s.numerical - ymin) / dy) as f32;
                        let ye = 1.0 - ((s.exact - ymin) / dy) as f32;
                        pn.push(Pos2::new(
                            inner.left() + fx * inner.width(),
                            inner.top() + yn * inner.height(),
                        ));
                        pe.push(Pos2::new(
                            inner.left() + fx * inner.width(),
                            inner.top() + ye * inner.height(),
                        ));
                    }
                    painter.add(egui::Shape::line(
                        pe,
                        Stroke::new(1.5_f32, Color32::from_rgb(220, 38, 38)),
                    ));
                    painter.add(egui::Shape::line(pn, Stroke::new(2.0_f32, pal.accent)));
                }
            }
        });
    st.open = open;
}
