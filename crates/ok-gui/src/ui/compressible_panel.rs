//! Compressible Gas Dynamics GUI Drawer (`ok-gui::ui::compressible_panel`).
//!
//! Runs `Sod Shock Tube` (`HLLC`/`Rusanov`, `O1`/`MUSCL`) and Quasi-1D `De Laval` nozzle regimes
//! (`Subsonic`, `Supersonic`, `Normal Shock`) off the UI thread, overlays numerical vs exact
//! analytical Euler profiles inside the drawer, and exports offline CSV / HTML `<svg>` reports.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{Color32, CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};
use ok_solver::{
    solve_de_laval_nozzle, solve_sod_shock_tube, CompressiblePreset, CompressibleResult,
    FluxScheme, IdealGas, ReconScheme,
};

use crate::i18n::Lang;
use crate::ui::theme::Palette;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum PlotField {
    #[default]
    Mach,
    Density,
    Pressure,
    Velocity,
}

/// Self-contained GUI state for the Compressible Gas Dynamics drawer (keeps `app.rs` lean).
pub struct CompressibleDrawerState {
    pub open: bool,
    pub preset: CompressiblePreset,
    pub flux: FluxScheme,
    pub recon: ReconScheme,
    pub n_cells: usize,
    pub gamma: f64,
    pub pb_ratio: f64,
    plot_field: PlotField,
    pub running: bool,
    pub result: Option<CompressibleResult>,
    pub status: String,
    rx: Option<Receiver<Result<CompressibleResult, String>>>,
}

impl Default for CompressibleDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            preset: CompressiblePreset::Sod,
            flux: FluxScheme::Hllc,
            recon: ReconScheme::Muscl,
            n_cells: 200,
            gamma: 1.4,
            pb_ratio: 0.65,
            plot_field: PlotField::Density,
            running: false,
            result: None,
            status: String::new(),
            rx: None,
        }
    }
}

impl CompressibleDrawerState {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear = false;
        if let Some(rx) = &self.rx {
            if let Ok(res) = rx.try_recv() {
                self.running = false;
                clear = true;
                match res {
                    Ok(r) => {
                        self.status = format!(
                            "N={} steps={} | ρ L1={:.2}% | p L1={:.2}% | M L1={:.2}% | conv={}",
                            r.n_cells,
                            r.steps,
                            r.err_rho.l1_rel * 100.0,
                            r.err_p.l1_rel * 100.0,
                            r.err_mach.l1_rel * 100.0,
                            r.converged
                        );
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
        let flux = self.flux;
        let recon = self.recon;
        let n_cells = self.n_cells.clamp(20, 800);
        let gas = IdealGas {
            gamma: self.gamma,
            r_gas: 287.058,
        };
        let pb = (preset == CompressiblePreset::NozzleShock
            || preset == CompressiblePreset::NozzleSubsonic)
            .then_some(self.pb_ratio);
        self.running = true;
        self.status = "Solving compressible Euler...".to_owned();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let res = match preset {
                CompressiblePreset::Sod => {
                    solve_sod_shock_tube(gas, flux, recon, n_cells, 0.20, 0.45)
                }
                _ => solve_de_laval_nozzle(gas, preset, flux, recon, n_cells, pb),
            }
            .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        self.rx = Some(rx);
    }

    fn export_reports(&mut self, default_ws: &str, release_label: &str) {
        let Some(res) = &self.result else { return };
        let dir = PathBuf::from(default_ws)
            .join("compressible")
            .join(res.preset.as_str());
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = e.to_string();
            return;
        }
        let io_res = (|| -> std::io::Result<()> {
            let mut cw = BufWriter::new(File::create(dir.join("compressible_profile.csv"))?);
            writeln!(cw, "x,rho,u,p,mach,exact_rho,exact_u,exact_p,exact_mach")?;
            for s in &res.samples {
                writeln!(
                    cw,
                    "{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}",
                    s.x, s.rho, s.u, s.p, s.mach, s.exact_rho, s.exact_u, s.exact_p, s.exact_mach
                )?;
            }
            cw.flush()?;
            let xmin = res.samples.first().map_or(0.0, |s| s.x);
            let xmax = res.samples.last().map_or(1.0, |s| s.x);
            let dx = (xmax - xmin).max(1e-12);
            let mut ymin = f64::INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            for s in &res.samples {
                ymin = ymin.min(s.mach).min(s.exact_mach);
                ymax = ymax.max(s.mach).max(s.exact_mach);
            }
            let yspan = (ymax - ymin).max(1e-6);
            let mut p_num = String::new();
            let mut p_ex = String::new();
            for (i, s) in res.samples.iter().enumerate() {
                let x = 50.0 + ((s.x - xmin) / dx) * 540.0;
                let yn = 170.0 - ((s.mach - ymin) / yspan) * 130.0;
                let ye = 170.0 - ((s.exact_mach - ymin) / yspan) * 130.0;
                if i > 0 {
                    p_num.push(' ');
                    p_ex.push(' ');
                }
                let _ = write!(p_num, "{x:.1},{yn:.1}");
                let _ = write!(p_ex, "{x:.1},{ye:.1}");
            }
            for (fname, dir_attr, lang_attr, title) in [
                (
                    "compressible_report_fa.html",
                    "rtl",
                    "fa",
                    format!("گزارش جریان تراکم‌پذیر ({release_label})"),
                ),
                (
                    "compressible_report_en.html",
                    "ltr",
                    "en",
                    format!("Compressible Report ({release_label})"),
                ),
            ] {
                let html = format!(
                    r##"<!DOCTYPE html><html lang="{lang_attr}" dir="{dir_attr}"><head><meta charset="utf-8"/><title>{title}</title></head><body style="font-family:'Vazirmatn','Segoe UI','Tahoma',sans-serif;margin:20px"><h1>{title}</h1><p>{} | {} | {} | γ={:.3} | AnalyticalEuler</p><div dir="ltr"><svg viewBox="0 0 640 200" width="100%" style="max-width:640px;background:#f8fafc;border:1px solid #cbd5e1"><polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{p_ex}"/><polyline fill="none" stroke="#0b63ce" stroke-width="2" points="{p_num}"/></svg></div></body></html>"##,
                    res.preset.as_str(),
                    res.flux.as_str(),
                    res.recon.as_str(),
                    res.gamma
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

/// Draw the floating Compressible Gas Dynamics drawer.
pub fn draw_compressible_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut CompressibleDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("Compressible Gas Dynamics", "جریان تراکم‌پذیر و گاز دینامیک"))
        .open(&mut open)
        .resizable(true)
        .default_width(620.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Preset:", "رژیم:"));
                for p in CompressiblePreset::ALL {
                    if ui
                        .selectable_label(st.preset == p, lang.t(p.label_en(), p.label_fa()))
                        .clicked()
                    {
                        st.preset = p;
                        st.plot_field = if p == CompressiblePreset::Sod {
                            PlotField::Density
                        } else {
                            PlotField::Mach
                        };
                        if p == CompressiblePreset::NozzleSubsonic {
                            st.pb_ratio = 0.97;
                        } else if p == CompressiblePreset::NozzleShock {
                            st.pb_ratio = 0.65;
                        }
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Flux:", "شار:"));
                ui.selectable_value(&mut st.flux, FluxScheme::Hllc, "HLLC");
                ui.selectable_value(&mut st.flux, FluxScheme::Rusanov, "Rusanov");
                ui.separator();
                ui.label(lang.t("Order:", "مرتبه:"));
                ui.selectable_value(&mut st.recon, ReconScheme::Muscl, "MUSCL+RK2");
                ui.selectable_value(&mut st.recon, ReconScheme::FirstOrder, "O1");
                ui.separator();
                ui.add(
                    egui::DragValue::new(&mut st.n_cells)
                        .prefix("N=")
                        .range(40..=600),
                );
                ui.add(
                    egui::DragValue::new(&mut st.gamma)
                        .prefix("γ=")
                        .speed(0.01)
                        .range(1.1..=2.0),
                );
                if st.preset == CompressiblePreset::NozzleSubsonic
                    || st.preset == CompressiblePreset::NozzleShock
                {
                    ui.add(
                        egui::DragValue::new(&mut st.pb_ratio)
                            .prefix("pb/p0=")
                            .speed(0.01)
                            .range(0.49..=0.99),
                    );
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Solve Compressible", "حل تراکم‌پذیر")),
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
                ui.separator();
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut st.plot_field, PlotField::Density, "ρ");
                    ui.selectable_value(&mut st.plot_field, PlotField::Pressure, "p");
                    ui.selectable_value(&mut st.plot_field, PlotField::Velocity, "u");
                    ui.selectable_value(
                        &mut st.plot_field,
                        PlotField::Mach,
                        lang.t("Mach", "عدد ماخ"),
                    );
                });
                let (rect, _) =
                    ui.allocate_exact_size(Vec2::new(560.0, 190.0), egui::Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::same(4), pal.canvas_bg);
                painter.rect_stroke(
                    rect,
                    CornerRadius::same(4),
                    Stroke::new(1.0_f32, pal.border),
                    egui::StrokeKind::Inside,
                );

                let get_pair = |s: &ok_solver::CompressibleSample| match st.plot_field {
                    PlotField::Density => (s.rho, s.exact_rho),
                    PlotField::Pressure => (s.p, s.exact_p),
                    PlotField::Velocity => (s.u, s.exact_u),
                    PlotField::Mach => (s.mach, s.exact_mach),
                };
                let xmin = res.samples.first().map_or(0.0, |s| s.x);
                let xmax = res.samples.last().map_or(1.0, |s| s.x);
                let dx = (xmax - xmin).max(1e-12);
                let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
                for s in &res.samples {
                    let (a, b) = get_pair(s);
                    ymin = ymin.min(a).min(b);
                    ymax = ymax.max(a).max(b);
                }
                let yspan = (ymax - ymin).max(1e-6);
                let pad = Margin::same(16);
                let inner = rect.shrink2(Vec2::new(pad.left as f32 + 12.0, pad.top as f32));
                let mut pts_n = Vec::with_capacity(res.samples.len());
                let mut pts_e = Vec::with_capacity(res.samples.len());
                for s in &res.samples {
                    let (vn, ve) = get_pair(s);
                    let fx = ((s.x - xmin) / dx) as f32;
                    let fn_y = 1.0 - ((vn - ymin) / yspan) as f32;
                    let fe_y = 1.0 - ((ve - ymin) / yspan) as f32;
                    pts_n.push(Pos2::new(
                        inner.left() + fx * inner.width(),
                        inner.top() + fn_y * inner.height(),
                    ));
                    pts_e.push(Pos2::new(
                        inner.left() + fx * inner.width(),
                        inner.top() + fe_y * inner.height(),
                    ));
                }
                painter.add(egui::Shape::line(
                    pts_e,
                    Stroke::new(1.5_f32, Color32::from_rgb(220, 38, 38)),
                ));
                painter.add(egui::Shape::line(pts_n, Stroke::new(2.0_f32, pal.accent)));
            }
        });
    st.open = open;
}
