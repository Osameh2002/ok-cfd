//! Offline Engineering Materials DB & Monolithic CHT GUI Drawer
//! (`ok-gui::ui::materials_cht_panel`).
//!
//! Lets students pick any of 6 fluids / 6 solids (*Incropera / Çengel*, `SecondaryReference`),
//! inspect `Pr`, `ν`, `α`, apply fluid properties to the active case in 1 click, run all 3 CHT
//! presets off the UI thread, and save offline CSV / HTML `<svg>` reports.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{CornerRadius, Margin, RichText, Stroke};
use ok_core::{FLUID_MATERIALS, SOLID_MATERIALS};
use ok_solver::{
    solve_channel_slab_cht, solve_composite_wall_cht, solve_cylindrical_pipe_cht, ChtPreset,
    ChtResult,
};

use crate::i18n::Lang;
use crate::ui::theme::Palette;
use crate::worker::CustomFluidConfig;

/// Action emitted back to `OkGuiApp` when a student applies a fluid from the materials bank.
pub enum MaterialsChtAction {
    None,
    ApplyFluid(CustomFluidConfig, String),
}

/// Self-contained GUI state for the Materials & CHT drawer (keeps `app.rs` lean).
pub struct MaterialsChtState {
    pub open: bool,
    pub fluid_idx: usize,
    pub solid_idx: usize,
    pub ins_idx: usize,
    pub preset: ChtPreset,
    pub running: bool,
    pub result: Option<ChtResult>,
    pub status: String,
    rx: Option<Receiver<Result<ChtResult, String>>>,
}

impl Default for MaterialsChtState {
    fn default() -> Self {
        Self {
            open: false,
            fluid_idx: 0, // water_20c
            solid_idx: 0, // aluminum_6061
            ins_idx: 5,   // polyurethane_foam
            preset: ChtPreset::ChannelSlab,
            running: false,
            result: None,
            status: String::new(),
            rx: None,
        }
    }
}

impl MaterialsChtState {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear = false;
        if let Some(rx) = &self.rx {
            if let Ok(res) = rx.try_recv() {
                self.running = false;
                clear = true;
                match res {
                    Ok(r) => {
                        self.status = format!(
                            "Q_in={:.3} W | Q_out={:.3} W | imb={:.2e} | T_int={:.2} K",
                            r.q_in_w, r.q_out_w, r.energy_imbalance, r.t_interface_k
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

    fn start_cht(&mut self) {
        let fluid = FLUID_MATERIALS[self.fluid_idx.min(FLUID_MATERIALS.len() - 1)];
        let solid = SOLID_MATERIALS[self.solid_idx.min(SOLID_MATERIALS.len() - 1)];
        let ins = SOLID_MATERIALS[self.ins_idx.min(SOLID_MATERIALS.len() - 1)];
        let preset = self.preset;
        self.running = true;
        self.status = "Solving monolithic CHT...".to_owned();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let res = match preset {
                ChtPreset::CompositeWall => solve_composite_wall_cht(&solid, &ins),
                ChtPreset::CylindricalPipe => solve_cylindrical_pipe_cht(&solid, &ins),
                ChtPreset::ChannelSlab => solve_channel_slab_cht(&fluid, &solid),
            }
            .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        self.rx = Some(rx);
    }

    fn export_cht(&mut self, default_ws: &str, release_label: &str) {
        let Some(res) = &self.result else { return };
        let dir = PathBuf::from(default_ws)
            .join("cht")
            .join(res.preset.as_str());
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = e.to_string();
            return;
        }
        let io_res = (|| -> std::io::Result<()> {
            let mut cw = BufWriter::new(File::create(dir.join("cht_profile.csv"))?);
            writeln!(cw, "coord,temperature_k,region")?;
            for p in &res.profile {
                writeln!(
                    cw,
                    "{:.8e},{:.8e},{}",
                    p.coord,
                    p.temperature_k,
                    if p.is_solid { "solid" } else { "second_region" }
                )?;
            }
            cw.flush()?;
            let mut poly = String::new();
            let xmin = res.profile.first().map_or(0.0, |p| p.coord);
            let xmax = res.profile.last().map_or(1.0, |p| p.coord);
            let dx = (xmax - xmin).max(1e-12);
            let tmin = res.t_min_k;
            let tspan = (res.t_max_k - tmin).max(1e-6);
            for (i, p) in res.profile.iter().enumerate() {
                let x = 50.0 + ((p.coord - xmin) / dx) * 540.0;
                let y = 170.0 - ((p.temperature_k - tmin) / tspan) * 130.0;
                if i > 0 {
                    poly.push(' ');
                }
                let _ = write!(poly, "{x:.1},{y:.1}");
            }
            for (fname, dir_attr, lang_attr, title) in [
                (
                    "cht_report_fa.html",
                    "rtl",
                    "fa",
                    format!("گزارش انتقال حرارت مزدوج ({release_label})"),
                ),
                (
                    "cht_report_en.html",
                    "ltr",
                    "en",
                    format!("CHT Report ({release_label})"),
                ),
            ] {
                let html = format!(
                    r##"<!DOCTYPE html><html lang="{lang_attr}" dir="{dir_attr}"><head><meta charset="utf-8"/><title>{title}</title></head><body style="font-family:'Vazirmatn','Segoe UI','Tahoma',sans-serif;margin:20px"><h1>{title}</h1><p>{} | Q_in={:.4} W | Q_out={:.4} W | T_int={:.3} K | SecondaryReference</p><div dir="ltr"><svg viewBox="0 0 640 200" width="100%" style="max-width:640px;background:#f8fafc;border:1px solid #cbd5e1"><polyline fill="none" stroke="#0b63ce" stroke-width="2" points="{poly}"/></svg></div></body></html>"##,
                    res.preset.as_str(),
                    res.q_in_w,
                    res.q_out_w,
                    res.t_interface_k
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

/// Draw the floating Materials DB & CHT drawer.
pub fn draw_materials_cht_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut MaterialsChtState,
    default_ws: &str,
    release_label: &str,
) -> MaterialsChtAction {
    let mut act = MaterialsChtAction::None;
    if !st.open {
        return act;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("Materials & CHT", "بانک مواد و انتقال حرارت مزدوج"))
        .open(&mut open)
        .resizable(true)
        .default_width(600.0)
        .show(ctx, |ui| {
            let fl = &FLUID_MATERIALS[st.fluid_idx.min(FLUID_MATERIALS.len() - 1)];
            let so = &SOLID_MATERIALS[st.solid_idx.min(SOLID_MATERIALS.len() - 1)];
            let ins = &SOLID_MATERIALS[st.ins_idx.min(SOLID_MATERIALS.len() - 1)];

            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Fluid:", "سیال:"));
                egui::ComboBox::from_id_salt("mat_fluid_cb")
                    .selected_text(lang.t(fl.name_en, fl.name_fa))
                    .show_ui(ui, |ui| {
                        for (i, m) in FLUID_MATERIALS.iter().enumerate() {
                            ui.selectable_value(&mut st.fluid_idx, i, lang.t(m.name_en, m.name_fa));
                        }
                    });
                if ui
                    .button(lang.t("Apply Fluid to Case", "اعمال سیال روی کیس"))
                    .clicked()
                {
                    act = MaterialsChtAction::ApplyFluid(
                        CustomFluidConfig {
                            rho: fl.rho,
                            mu: fl.mu,
                            cp: fl.cp,
                            k: fl.k,
                            solve_energy: true,
                        },
                        fl.id.to_owned(),
                    );
                }
            });
            ui.label(
                RichText::new(format!(
                    "ρ={:.1} μ={:.3e} cp={:.0} k={:.4} | ν={:.3e} α={:.3e} Pr={:.2}  ({})",
                    fl.rho,
                    fl.mu,
                    fl.cp,
                    fl.k,
                    fl.nu(),
                    fl.alpha(),
                    fl.prandtl(),
                    fl.valid_range_c
                ))
                .monospace()
                .small()
                .color(pal.text_secondary),
            );
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Solid:", "جامد:"));
                egui::ComboBox::from_id_salt("mat_solid_cb")
                    .selected_text(lang.t(so.name_en, so.name_fa))
                    .show_ui(ui, |ui| {
                        for (i, m) in SOLID_MATERIALS.iter().enumerate() {
                            ui.selectable_value(&mut st.solid_idx, i, lang.t(m.name_en, m.name_fa));
                        }
                    });
                ui.label(lang.t("Insulation:", "عایق:"));
                egui::ComboBox::from_id_salt("mat_ins_cb")
                    .selected_text(lang.t(ins.name_en, ins.name_fa))
                    .show_ui(ui, |ui| {
                        for (i, m) in SOLID_MATERIALS.iter().enumerate() {
                            ui.selectable_value(&mut st.ins_idx, i, lang.t(m.name_en, m.name_fa));
                        }
                    });
            });
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                for p in ChtPreset::ALL {
                    ui.selectable_value(&mut st.preset, p, lang.t(p.label_en(), p.label_fa()));
                }
            });
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Run CHT", "اجرای انتقال حرارت مزدوج")),
                    )
                    .clicked()
                {
                    st.start_cht();
                }
                if ui
                    .add_enabled(
                        st.result.is_some(),
                        egui::Button::new(lang.t("Export HTML/CSV", "خروجی HTML/CSV")),
                    )
                    .clicked()
                {
                    st.export_cht(default_ws, release_label);
                }
            });
            if !st.status.is_empty() {
                ui.label(RichText::new(&st.status).small().color(pal.accent_text));
            }
            if let Some(r) = &st.result {
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(Stroke::new(1.0_f32, pal.border))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} | cells={} | iters={} | conv={} | flux_jump={:.2e}",
                                r.preset.as_str(),
                                r.n_cells,
                                r.iters,
                                r.converged,
                                r.flux_jump_rel
                            ))
                            .monospace()
                            .small(),
                        );
                        ui.label(
                            RichText::new(format!(
                                "T_int={:.3} K | dT_solid={:.3} K | R_err={} | Nu={}",
                                r.t_interface_k,
                                r.dt_solid_k,
                                r.resistance_err_pct
                                    .map_or("—".to_owned(), |v| format!("{v:.4}%")),
                                r.nu_avg.map_or("—".to_owned(), |v| format!("{v:.3}"))
                            ))
                            .monospace()
                            .small()
                            .color(pal.success),
                        );
                    });
            }
        });
    st.open = open;
    act
}
