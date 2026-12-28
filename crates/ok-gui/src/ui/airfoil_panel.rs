//! Clean-Room **NACA 4-Digit Airfoil** GUI drawer & background polar runner
//! (`ok-gui::ui::airfoil_panel`).
//!
//! Displays quick presets (`0012`, `2412`, `4412`), editable 4-digit code, `α` / polar sweep,
//! `Re`, `Laminar / k-ω SST`, live results table (`Cl, Cd, Cd_p, Cd_v, Cm,c/4, L/D`), inline
//! `-Cp(x/c)` preview plot, sends the solved snapshot straight onto the main interactive CAD
//! viewport, and exports `airfoil_polar.csv`, `airfoil_cp.csv`, and offline FA/EN HTML reports.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

use egui::{CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};
use ok_core::sha256_hex;
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_linalg::Preconditioner;
use ok_mesh::{generate_naca_cgrid_2d, AirfoilCGridParams, Mesh};
use ok_solver::{
    compute_airfoil_wind_axis_metrics, AirfoilAeroMetrics, SimpleConfig, SimpleSolver, SstConfig,
    SstSolver,
};

use crate::i18n::Lang;
use crate::ui::theme::Palette;
use crate::viewport::FieldSnapshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AirfoilModel {
    #[default]
    Laminar,
    Sst,
}

#[derive(Debug, Clone)]
pub struct AirfoilUiRow {
    pub aoa_deg: f64,
    pub cl: f64,
    pub cd: f64,
    pub cd_p: f64,
    pub cd_v: f64,
    pub cm_c4: f64,
    pub l_over_d: Option<f64>,
    pub iters: usize,
    pub converged: bool,
    pub mass_imbalance: f64,
    pub aero: AirfoilAeroMetrics,
}

enum AirfoilMsg {
    Row {
        row: AirfoilUiRow,
        snap: Box<FieldSnapshot>,
    },
    Done {
        cancelled: bool,
    },
    Failed(String),
}

/// Self-contained GUI state for the NACA 4-Digit Airfoil drawer (keeps `app.rs` lean).
pub struct AirfoilDrawerState {
    pub open: bool,
    pub naca_code: String,
    pub polar_text: String,
    pub re: f64,
    pub model: AirfoilModel,
    pub n_chord: usize,
    pub n_normal: usize,
    pub n_wake: usize,
    pub stretch_beta: f64,
    pub running: bool,
    pub rows: Vec<AirfoilUiRow>,
    pub last_n_cells: usize,
    pub status: String,
    cancel: Option<Arc<AtomicBool>>,
    rx: Option<Receiver<AirfoilMsg>>,
}

impl Default for AirfoilDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            naca_code: "0012".to_owned(),
            polar_text: "-4,0,2,4,6".to_owned(),
            re: 500.0,
            model: AirfoilModel::Laminar,
            n_chord: 36,
            n_normal: 20,
            n_wake: 14,
            stretch_beta: 4.5,
            running: false,
            rows: Vec::new(),
            last_n_cells: 0,
            status: String::new(),
            cancel: None,
            rx: None,
        }
    }
}

impl AirfoilDrawerState {
    /// Drain completed background airfoil solves; returns latest solved snapshot for viewport.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<FieldSnapshot> {
        let mut latest_snap = None;
        let mut clear = false;
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    AirfoilMsg::Row { row, snap } => {
                        self.last_n_cells = snap.mesh.n_cells;
                        self.rows.push(row);
                        latest_snap = Some(*snap);
                    }
                    AirfoilMsg::Done { cancelled } => {
                        self.running = false;
                        self.status = if cancelled {
                            "Stopped / متوقف شد".to_owned()
                        } else {
                            format!("Done ({} AoA points) — SecondaryTheory", self.rows.len())
                        };
                        clear = true;
                    }
                    AirfoilMsg::Failed(e) => {
                        self.running = false;
                        self.status = format!("Error: {e}");
                        clear = true;
                    }
                }
            }
        }
        if clear {
            self.rx = None;
            self.cancel = None;
        }
        if self.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
        latest_snap
    }

    fn start(&mut self) {
        let mut aoas = Vec::new();
        for tok in self.polar_text.split([',', ';', ' ']) {
            let s = tok.trim();
            if s.is_empty() {
                continue;
            }
            match s.parse::<f64>() {
                Ok(v) if v.is_finite() && (-30.0..=30.0).contains(&v) => aoas.push(v),
                _ => {
                    self.status = format!("Invalid AoA '{s}' (range -30..30 deg)");
                    return;
                }
            }
        }
        if aoas.is_empty() || aoas.len() > 12 {
            self.status = "Enter 1..=12 angles of attack".to_owned();
            return;
        }
        let params = AirfoilCGridParams {
            naca_code: self.naca_code.clone(),
            chord: 1.0,
            n_chord: self.n_chord.clamp(16, 120),
            n_normal: self.n_normal.clamp(10, 80),
            n_wake: self.n_wake.clamp(8, 60),
            farfield_radius: 10.0,
            wake_length: 12.0,
            stretch_beta: self.stretch_beta.clamp(0.0, 5.5),
        };
        let re = self.re.max(10.0);
        let model = self.model;
        self.rows.clear();
        self.running = true;
        self.status = "Building C-grid & solving polar...".to_owned();
        let cancel = Arc::new(AtomicBool::new(false));
        let cflag = cancel.clone();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let (mesh, naca) = match generate_naca_cgrid_2d(&params) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(AirfoilMsg::Failed(e.to_string()));
                    return;
                }
            };
            let mut cancelled = false;
            for a in aoas {
                if cflag.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                match solve_airfoil_gui(&mesh, naca.as_str(), re, model, a) {
                    Ok((row, snap)) => {
                        let _ = tx.send(AirfoilMsg::Row {
                            row,
                            snap: Box::new(snap),
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(AirfoilMsg::Failed(e));
                        return;
                    }
                }
            }
            let _ = tx.send(AirfoilMsg::Done { cancelled });
        });
        self.cancel = Some(cancel);
        self.rx = Some(rx);
    }

    fn export_outputs(&mut self, default_ws: &str, release_label: &str) {
        if self.rows.is_empty() {
            return;
        }
        let dir = PathBuf::from(default_ws)
            .join("airfoil")
            .join(format!("naca_{}", self.naca_code.trim()));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = e.to_string();
            return;
        }
        let res = (|| -> std::io::Result<()> {
            let mut pw = BufWriter::new(File::create(dir.join("airfoil_polar.csv"))?);
            writeln!(
                pw,
                "alpha_deg,cl,cd,cd_pressure,cd_viscous,cm_c4,l_over_d,iters,conv,mass_imbalance"
            )?;
            for r in &self.rows {
                let ld = r.l_over_d.map_or_else(String::new, |v| format!("{v:.6e}"));
                writeln!(
                    pw,
                    "{:.4},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{ld},{},{},{:.6e}",
                    r.aoa_deg,
                    r.cl,
                    r.cd,
                    r.cd_p,
                    r.cd_v,
                    r.cm_c4,
                    r.iters,
                    r.converged,
                    r.mass_imbalance
                )?;
            }
            pw.flush()?;
            let ref_r = self.rows.last().unwrap_or(&self.rows[0]);
            let mut cw = BufWriter::new(File::create(dir.join("airfoil_cp.csv"))?);
            writeln!(cw, "x_over_c,surface,cp,cf")?;
            for s in &ref_r.aero.surface_samples {
                let surf = if s.is_upper { "upper" } else { "lower" };
                writeln!(cw, "{:.6},{surf},{:.8e},{:.8e}", s.x_over_c, s.cp, s.cf)?;
            }
            cw.flush()?;
            for fa in [true, false] {
                let fname = if fa {
                    "airfoil_report_fa.html"
                } else {
                    "airfoil_report_en.html"
                };
                let html = build_gui_airfoil_html(
                    &self.naca_code,
                    self.re,
                    self.last_n_cells,
                    &self.rows,
                    ref_r,
                    release_label,
                    fa,
                );
                std::fs::write(dir.join(fname), html)?;
            }
            Ok(())
        })();
        self.status = match res {
            Ok(()) => format!("Exported -> {}", dir.display()),
            Err(e) => format!("Export error: {e}"),
        };
    }
}

/// Render the floating NACA 4-Digit Airfoil drawer.
pub fn draw_airfoil_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut AirfoilDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("NACA 4-Digit Airfoil", "ایرفویل NACA"))
        .open(&mut open)
        .resizable(true)
        .default_width(640.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("NACA:");
                ui.add(egui::TextEdit::singleline(&mut st.naca_code).desired_width(54.0));
                for code in ["0012", "2412", "4412"] {
                    if ui.small_button(code).clicked() {
                        st.naca_code = code.to_owned();
                    }
                }
                ui.label(lang.t("AoA / Polar:", "زاویه حمله:"));
                ui.add(egui::TextEdit::singleline(&mut st.polar_text).desired_width(110.0));
                ui.add(
                    egui::DragValue::new(&mut st.re)
                        .prefix("Re=")
                        .speed(100.0)
                        .range(50.0..=5_000_000.0),
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut st.model, AirfoilModel::Laminar, "Laminar");
                ui.selectable_value(&mut st.model, AirfoilModel::Sst, "k-ω SST");
                ui.add(
                    egui::DragValue::new(&mut st.n_chord)
                        .prefix("nc=")
                        .range(16..=96),
                );
                ui.add(
                    egui::DragValue::new(&mut st.n_normal)
                        .prefix("nn=")
                        .range(10..=64),
                );
                ui.add(
                    egui::DragValue::new(&mut st.n_wake)
                        .prefix("nw=")
                        .range(8..=48),
                );
                ui.add(
                    egui::DragValue::new(&mut st.stretch_beta)
                        .prefix("β=")
                        .speed(0.1)
                        .range(0.0..=5.5),
                );
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Run Polar", "اجرای منحنی پلار")),
                    )
                    .clicked()
                {
                    st.start();
                }
                if ui
                    .add_enabled(st.running, egui::Button::new(lang.t("Stop", "توقف")))
                    .clicked()
                {
                    if let Some(c) = &st.cancel {
                        c.store(true, Ordering::Relaxed);
                    }
                }
                if ui
                    .add_enabled(
                        !st.rows.is_empty(),
                        egui::Button::new(lang.t("Export HTML/CSV", "خروجی HTML/CSV")),
                    )
                    .clicked()
                {
                    st.export_outputs(default_ws, release_label);
                }
            });
            if !st.status.is_empty() {
                ui.label(RichText::new(&st.status).small().color(pal.accent_text));
            }
            if !st.rows.is_empty() {
                ui.add_space(4.0);
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(Stroke::new(1.0_f32, pal.border))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        egui::Grid::new("airfoil_polar_grid")
                            .striped(true)
                            .show(ui, |ui| {
                                ui.strong("α");
                                ui.strong(lang.t("Cl", "ضریب برآ"));
                                ui.strong(lang.t("Cd", "ضریب پسا"));
                                ui.strong("Cd_p");
                                ui.strong("Cd_v");
                                ui.strong(lang.t("Cm,c/4", "گشتاور ربع وتری"));
                                ui.strong("L/D");
                                ui.strong("conv");
                                ui.end_row();
                                for r in &st.rows {
                                    ui.monospace(format!("{:.1}°", r.aoa_deg));
                                    ui.monospace(format!("{:.4}", r.cl));
                                    ui.monospace(format!("{:.4}", r.cd));
                                    ui.monospace(format!("{:.4}", r.cd_p));
                                    ui.monospace(format!("{:.4}", r.cd_v));
                                    ui.monospace(format!("{:.4}", r.cm_c4));
                                    ui.monospace(
                                        r.l_over_d.map_or("—".to_owned(), |v| format!("{v:.2}")),
                                    );
                                    let col = if r.converged {
                                        pal.success
                                    } else {
                                        pal.warning
                                    };
                                    ui.colored_label(col, if r.converged { "OK" } else { "NO" });
                                    ui.end_row();
                                }
                            });
                    });
                if let Some(last) = st.rows.last() {
                    draw_cp_preview(ui, pal, &last.aero, last.aoa_deg);
                }
            }
        });
    st.open = open;
}

fn draw_cp_preview(ui: &mut egui::Ui, pal: &Palette, aero: &AirfoilAeroMetrics, aoa_deg: f64) {
    let avail = Vec2::new(ui.available_width(), 140.0);
    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 4.0, pal.plot_bg);
    p.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Inside,
    );
    let inner = rect.shrink2(Vec2::new(40.0, 20.0));
    let up: Vec<(f64, f64)> = aero
        .surface_samples
        .iter()
        .filter(|s| s.is_upper)
        .map(|s| (s.x_over_c, -s.cp))
        .collect();
    let lo: Vec<(f64, f64)> = aero
        .surface_samples
        .iter()
        .filter(|s| !s.is_upper)
        .map(|s| (s.x_over_c, -s.cp))
        .collect();
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for &(_, y) in up.iter().chain(lo.iter()) {
        if y.is_finite() {
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if !ymin.is_finite() {
        return;
    }
    let span = (ymax - ymin).max(1e-6);
    let map_pts = |arr: &[(f64, f64)]| -> Vec<Pos2> {
        arr.iter()
            .map(|&(x, y)| {
                let fx = x.clamp(0.0, 1.0) as f32;
                let fy = (1.0 - ((y - ymin) / span).clamp(0.0, 1.0)) as f32;
                Pos2::new(
                    inner.left() + fx * inner.width(),
                    inner.top() + fy * inner.height(),
                )
            })
            .collect()
    };
    p.add(egui::Shape::line(
        map_pts(&up),
        Stroke::new(1.8_f32, pal.danger),
    ));
    p.add(egui::Shape::line(
        map_pts(&lo),
        Stroke::new(1.8_f32, pal.accent),
    ));
    p.text(
        Pos2::new(inner.left(), rect.top() + 3.0),
        egui::Align2::LEFT_TOP,
        format!("-Cp(x/c) at α={aoa_deg:.1}° (upper=red, lower=blue)"),
        egui::FontId::monospace(10.0),
        pal.text_secondary,
    );
}

fn solve_airfoil_gui(
    mesh: &Mesh,
    naca_code: &str,
    re: f64,
    model: AirfoilModel,
    aoa_deg: f64,
) -> Result<(AirfoilUiRow, FieldSnapshot), String> {
    let rho = 1.0_f64;
    let u_inf = 1.0_f64;
    let mu = (rho * u_inf / re).max(1e-9);
    let alpha = aoa_deg.to_radians();
    let ux0 = u_inf * alpha.cos();
    let uy0 = u_inf * alpha.sin();
    let mut vb = Vec::with_capacity(mesh.patches.len());
    let mut pb = Vec::with_capacity(mesh.patches.len());
    let mut tb = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "airfoil" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                pb.push(PressureBc::ZeroGradient);
            }
            "farfield" => {
                vb.push(VelocityBc::Fixed([ux0, uy0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let sha = sha256_hex(format!("gui_airfoil_{naca_code}_{re}_{aoa_deg}").as_bytes());
    let (flow, iters, converged, mass_imbalance, mu_eff) = match model {
        AirfoilModel::Sst => {
            let cfg = SstConfig {
                rho,
                mu,
                k_inlet: 1.5 * (0.01 * u_inf).powi(2),
                omega_inlet: 5.0 * u_inf,
                max_iterations: 1000,
                residual_tolerance: 1e-5,
                urf_u: 0.45,
                urf_p: 0.2,
                urf_turb: 0.4,
                initial_velocity: [ux0, uy0, 0.0],
                wall_patches: vec!["airfoil".to_owned()],
                log_every: None,
            };
            let (sol, rep) = SstSolver::solve_with_options(
                mesh,
                &bcs,
                &cfg,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 }),
                ConvectionScheme::Upwind,
                Preconditioner::Amg,
                "gui_airfoil_sst",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let me: Vec<f64> = sol.mu_t.values.iter().map(|&mt| mu + mt.max(0.0)).collect();
            (
                sol.flow,
                rep.iterations,
                rep.converged,
                rep.mass_imbalance,
                Some(me),
            )
        }
        AirfoilModel::Laminar => {
            let cfg = SimpleConfig {
                rho,
                mu,
                cp: 1005.0,
                k: 0.026,
                max_iterations: 1000,
                residual_tolerance: 1e-5,
                urf_u: 0.55,
                urf_p: 0.25,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [ux0, uy0, 0.0],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gui_airfoil_lam",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            (sol, rep.iterations, rep.converged, rep.mass_imbalance, None)
        }
    };
    let aero = compute_airfoil_wind_axis_metrics(
        mesh,
        "airfoil",
        rho,
        mu,
        u_inf,
        1.0,
        aoa_deg,
        &flow,
        0.0,
        mu_eff.as_deref(),
    )
    .ok_or("airfoil patch missing")?;
    let snap = FieldSnapshot::from_solution(
        format!("NACA {naca_code} (α={aoa_deg:.1}°)"),
        mesh.clone(),
        flow.velocity.x,
        flow.velocity.y,
        flow.velocity.z,
        flow.pressure.values,
        None,
    );
    Ok((
        AirfoilUiRow {
            aoa_deg,
            cl: aero.cl,
            cd: aero.cd,
            cd_p: aero.cd_pressure,
            cd_v: aero.cd_viscous,
            cm_c4: aero.cm_c4,
            l_over_d: aero.l_over_d,
            iters,
            converged,
            mass_imbalance,
            aero,
        },
        snap,
    ))
}

fn build_gui_airfoil_html(
    naca_code: &str,
    re: f64,
    n_cells: usize,
    rows: &[AirfoilUiRow],
    ref_r: &AirfoilUiRow,
    release_label: &str,
    fa: bool,
) -> String {
    let (dir, hl, title) = if fa {
        (
            "rtl",
            "fa",
            format!("گزارش ایرفویل NACA {naca_code} ({release_label})"),
        )
    } else {
        (
            "ltr",
            "en",
            format!("NACA {naca_code} Airfoil Report ({release_label})"),
        )
    };
    let mut tb = String::new();
    for r in rows {
        let ld = r.l_over_d.map_or("—".to_owned(), |v| format!("{v:.3}"));
        let _ = writeln!(
            tb,
            r#"<tr><td>{:.2}</td><td>{:.5}</td><td>{:.5}</td><td>{:.5}</td><td>{:.5}</td><td>{:.5}</td><td>{ld}</td><td>{}</td><td>{}</td></tr>"#,
            r.aoa_deg, r.cl, r.cd, r.cd_p, r.cd_v, r.cm_c4, r.iters, r.converged
        );
    }
    let mut poly_u = String::new();
    let mut poly_l = String::new();
    for s in &ref_r.aero.surface_samples {
        let x = 50.0 + s.x_over_c.clamp(0.0, 1.0) * 540.0;
        let y = 120.0 - (-s.cp).clamp(-2.5, 4.0) * 20.0;
        let target = if s.is_upper { &mut poly_u } else { &mut poly_l };
        if !target.is_empty() {
            target.push(' ');
        }
        let _ = write!(target, "{x:.1},{y:.1}");
    }
    format!(
        r##"<!DOCTYPE html><html lang="{hl}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:20px;color:#1e293b}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:5px;text-align:center}}</style>
</head><body><h1>{title}</h1><p>Re={re:.2e} | C-grid cells={n_cells} | SecondaryTheory</p>
<div dir="ltr"><svg viewBox="0 0 640 200" width="100%" style="max-width:640px;background:#f8fafc;border:1px solid #cbd5e1"><polyline fill="none" stroke="#dc2626" stroke-width="2" points="{poly_u}"/><polyline fill="none" stroke="#0b63ce" stroke-width="2" stroke-dasharray="5,3" points="{poly_l}"/><text x="50" y="18" font-family="sans-serif" font-size="11">-Cp(x/c) at α={:.1}°</text></svg></div>
<table><tr><th>α</th><th>Cl</th><th>Cd</th><th>Cd_p</th><th>Cd_v</th><th>Cm,c/4</th><th>L/D</th><th>iters</th><th>conv</th></tr>{tb}</table></body></html>"##,
        ref_r.aoa_deg
    )
}
