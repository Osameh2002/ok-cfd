//! Parametric Sweep drawer & background runner (`ok-gui::ui::sweep_panel`).
//!
//! Runs sequential 1D sweeps (`2..=10` points) off the UI thread with `AtomicBool` Stop support,
//! previews a live color-coded table inside the drawer, and writes `sweep_summary.csv`,
//! `sweep_report_fa.html` (`dir="rtl"`), and `sweep_report_en.html` (`dir="ltr"`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use egui::{CornerRadius, Margin, RichText, Stroke};
use ok_core::sha256_hex;
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_io::{
    parse_sweep_values, write_sweep_outputs, SweepCaseKind, SweepParamKind, SweepRow, SweepSpec,
};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_bfs_2d, generate_channel_block_2d, generate_elbow_90_2d, generate_nozzle_diffuser_2d,
    generate_pipe_axisymmetric_2d, generate_rect_2d, generate_rect_2d_stretched,
    ChannelBlockParams, Elbow90Params, Mesh, NozzleDiffuserParams,
};
use ok_solver::{
    compute_pressure_drop_and_darcy_f, BoussinesqConfig, SimpleConfig, SimpleSolver, SstConfig,
    SstSolver,
};

use crate::i18n::Lang;
use crate::ui::theme::Palette;

enum SweepMsg {
    Row(SweepRow),
    Done {
        csv: PathBuf,
        html_fa: PathBuf,
        html_en: PathBuf,
        cancelled: bool,
    },
    Failed(String),
}

/// Self-contained GUI state for the Parametric Sweep drawer (keeps `app.rs` lean).
pub struct SweepDrawerState {
    pub open: bool,
    pub case: SweepCaseKind,
    pub param: SweepParamKind,
    pub values_text: String,
    pub base_n: usize,
    pub base_param: f64,
    pub running: bool,
    pub rows: Vec<SweepRow>,
    pub status: String,
    pub last_csv: Option<PathBuf>,
    pub last_html_fa: Option<PathBuf>,
    pub last_html_en: Option<PathBuf>,
    cancel: Option<Arc<AtomicBool>>,
    rx: Option<Receiver<SweepMsg>>,
}

impl Default for SweepDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            case: SweepCaseKind::DeVahlDavis,
            param: SweepParamKind::Ra,
            values_text: "1e3,1e4,1e5".to_owned(),
            base_n: 20,
            base_param: 100.0,
            running: false,
            rows: Vec::new(),
            status: String::new(),
            last_csv: None,
            last_html_fa: None,
            last_html_en: None,
            cancel: None,
            rx: None,
        }
    }
}

impl SweepDrawerState {
    /// Drain completed worker messages without blocking the UI thread.
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear_rx = false;
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    SweepMsg::Row(r) => self.rows.push(r),
                    SweepMsg::Done {
                        csv,
                        html_fa,
                        html_en,
                        cancelled,
                    } => {
                        self.running = false;
                        self.last_csv = Some(csv.clone());
                        self.last_html_fa = Some(html_fa);
                        self.last_html_en = Some(html_en);
                        self.status = if cancelled {
                            "Stopped by user / متوقف شد".to_owned()
                        } else {
                            format!("Done ({} rows) -> {}", self.rows.len(), csv.display())
                        };
                        clear_rx = true;
                    }
                    SweepMsg::Failed(e) => {
                        self.running = false;
                        self.status = format!("Error: {e}");
                        clear_rx = true;
                    }
                }
            }
        }
        if clear_rx {
            self.rx = None;
            self.cancel = None;
        }
        if self.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
    }

    pub fn stop(&self) {
        if let Some(c) = &self.cancel {
            c.store(true, Ordering::Relaxed);
        }
    }

    fn start(&mut self, release_label: &str, out_dir: PathBuf) {
        let values = match parse_sweep_values(&self.values_text) {
            Ok(v) => v,
            Err(e) => {
                self.status = e.to_string();
                return;
            }
        };
        let spec = SweepSpec {
            case: self.case,
            param: self.param,
            values,
            base_grid_n: self.base_n.clamp(4, 128),
            base_param: self.base_param.max(1.0),
            max_iters: 2000,
            tol: 1e-6,
        };
        if let Err(e) = spec.validate() {
            self.status = e.to_string();
            return;
        }
        self.rows.clear();
        self.last_csv = None;
        self.last_html_fa = None;
        self.last_html_en = None;
        self.running = true;
        self.status = "Running sweep... / در حال اجرای جاروب پارامتریک...".to_owned();

        let cancel = Arc::new(AtomicBool::new(false));
        let c_flag = cancel.clone();
        let (tx, rx) = mpsc::channel();
        let rel = release_label.to_owned();
        thread::spawn(move || {
            let mut done_rows = Vec::with_capacity(spec.values.len());
            let mut cancelled = false;
            for &val in &spec.values {
                if c_flag.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                match run_gui_sweep_point(&spec, val) {
                    Ok(row) => {
                        let _ = tx.send(SweepMsg::Row(row.clone()));
                        done_rows.push(row);
                    }
                    Err(e) => {
                        let _ = tx.send(SweepMsg::Failed(e));
                        return;
                    }
                }
            }
            if done_rows.is_empty() {
                let _ = tx.send(SweepMsg::Failed("Cancelled before first row".to_owned()));
                return;
            }
            match write_sweep_outputs(&spec, &done_rows, &out_dir, &rel) {
                Ok((csv, html_fa, html_en)) => {
                    let _ = tx.send(SweepMsg::Done {
                        csv,
                        html_fa,
                        html_en,
                        cancelled,
                    });
                }
                Err(e) => {
                    let _ = tx.send(SweepMsg::Failed(e.to_string()));
                }
            }
        });
        self.cancel = Some(cancel);
        self.rx = Some(rx);
    }
}

/// Render the floating Parametric Sweep drawer.
pub fn draw_sweep_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut SweepDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("Parametric Sweep", "جاروب پارامتریک"))
        .open(&mut open)
        .resizable(true)
        .default_width(640.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Case:", "کیس:"));
                egui::ComboBox::from_id_salt("sweep_case_cb")
                    .selected_text(lang.t(st.case.label_en(), st.case.label_fa()))
                    .show_ui(ui, |ui| {
                        for c in SweepCaseKind::ALL {
                            ui.selectable_value(
                                &mut st.case,
                                c,
                                lang.t(c.label_en(), c.label_fa()),
                            );
                        }
                    });
                ui.label(lang.t("Param:", "پارامتر:"));
                egui::ComboBox::from_id_salt("sweep_param_cb")
                    .selected_text(lang.t(st.param.label_en(), st.param.label_fa()))
                    .show_ui(ui, |ui| {
                        for p in SweepParamKind::ALL {
                            ui.selectable_value(
                                &mut st.param,
                                p,
                                lang.t(p.label_en(), p.label_fa()),
                            );
                        }
                    });
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.t("Values (2..=10):", "مقادیر (2 تا 10):"));
                ui.add(egui::TextEdit::singleline(&mut st.values_text).desired_width(180.0));
                ui.add(
                    egui::DragValue::new(&mut st.base_n)
                        .prefix("N=")
                        .range(8..=96),
                );
                if ui
                    .add_enabled(
                        !st.running,
                        egui::Button::new(lang.t("Run Sweep", "اجرای جاروب")),
                    )
                    .clicked()
                {
                    let out_dir = PathBuf::from(default_ws).join("sweeps").join(format!(
                        "{}_{}",
                        st.case.as_str(),
                        st.param.as_str()
                    ));
                    st.start(release_label, out_dir);
                }
                if ui
                    .add_enabled(st.running, egui::Button::new(lang.t("Stop", "توقف")))
                    .clicked()
                {
                    st.stop();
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
                        egui::Grid::new("sweep_table_grid")
                            .striped(true)
                            .show(ui, |ui| {
                                for h in [
                                    st.param.as_str(),
                                    "cells",
                                    "iters",
                                    "conv",
                                    "mass",
                                    "dP",
                                    "f",
                                    "Nu",
                                    "xr/H",
                                ] {
                                    ui.strong(h);
                                }
                                ui.end_row();
                                for r in &st.rows {
                                    ui.monospace(format!("{:.3e}", r.param_value));
                                    ui.monospace(r.n_cells.to_string());
                                    ui.monospace(r.iters.to_string());
                                    let col = if r.converged {
                                        pal.success
                                    } else {
                                        pal.warning
                                    };
                                    ui.colored_label(col, if r.converged { "OK" } else { "NO" });
                                    ui.monospace(format!("{:.2e}", r.mass_imbalance));
                                    ui.monospace(
                                        r.dp.map_or("—".to_owned(), |v| format!("{v:.3}")),
                                    );
                                    ui.monospace(
                                        r.friction_factor
                                            .map_or("—".to_owned(), |v| format!("{v:.3}")),
                                    );
                                    ui.monospace(
                                        r.nu_avg.map_or("—".to_owned(), |v| format!("{v:.3}")),
                                    );
                                    ui.monospace(
                                        r.xr_over_h.map_or("—".to_owned(), |v| format!("{v:.3}")),
                                    );
                                    ui.end_row();
                                }
                            });
                    });
            }
            if let (Some(fa), Some(en)) = (&st.last_html_fa, &st.last_html_en) {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(lang.t("Open HTML (FA)", "باز کردن گزارش فارسی"))
                        .clicked()
                    {
                        open_local_file(fa);
                    }
                    if ui
                        .button(lang.t("Open HTML (EN)", "باز کردن گزارش انگلیسی"))
                        .clicked()
                    {
                        open_local_file(en);
                    }
                });
            }
        });
    st.open = open;
}

fn open_local_file(path: &std::path::Path) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", &path.display().to_string()])
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

fn default_bcs(mesh: &Mesh, u_in: f64, q_flux: Option<f64>) -> BoundarySet {
    let mut vb = Vec::with_capacity(mesh.patches.len());
    let mut pb = Vec::with_capacity(mesh.patches.len());
    let mut tb = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        let low = patch.name.to_ascii_lowercase();
        if low.contains("inlet") {
            vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
            pb.push(PressureBc::ZeroGradient);
            tb.push(ThermalBc::FixedTemperature(300.0));
        } else if low.contains("outlet") {
            vb.push(VelocityBc::ZeroGradient);
            pb.push(PressureBc::FixedValue(0.0));
            tb.push(ThermalBc::Adiabatic);
        } else if low.contains("axis") || low.contains("symmetry") || low.contains("front") {
            vb.push(VelocityBc::Symmetry);
            pb.push(PressureBc::ZeroGradient);
            tb.push(ThermalBc::Adiabatic);
        } else {
            vb.push(VelocityBc::Fixed([0.0; 3]));
            pb.push(PressureBc::ZeroGradient);
            tb.push(q_flux.map_or(ThermalBc::Adiabatic, ThermalBc::FixedHeatFlux));
        }
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

fn run_gui_sweep_point(spec: &SweepSpec, value: f64) -> Result<SweepRow, String> {
    let t0 = Instant::now();
    let n = if spec.param == SweepParamKind::GridN {
        value.round() as usize
    } else {
        spec.base_grid_n
    };
    let u_in = if spec.param == SweepParamKind::UIn {
        value
    } else {
        1.0
    };
    let q_flux = if spec.param == SweepParamKind::QFlux {
        Some(value)
    } else {
        None
    };
    let sha = sha256_hex(
        format!(
            "gui_sweep_{}_{}_{value}",
            spec.case.as_str(),
            spec.param.as_str()
        )
        .as_bytes(),
    );

    match spec.case {
        SweepCaseKind::DeVahlDavis => {
            let ra = if spec.param == SweepParamKind::Ra {
                value
            } else {
                spec.base_param
            }
            .max(1.0);
            let pr = 0.71_f64;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            let mesh = if ra >= 1e5 && n >= 32 {
                generate_rect_2d_stretched(n, n, 1.0, 1.0, 1.6).map_err(|e| e.to_string())?
            } else {
                generate_rect_2d(n.max(12), n.max(12), 1.0, 1.0).map_err(|e| e.to_string())?
            };
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "inlet" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        tb.push(ThermalBc::FixedTemperature(1.0));
                    }
                    "outlet" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        tb.push(ThermalBc::FixedTemperature(0.0));
                    }
                    "wall_bottom" | "wall_top" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        tb.push(ThermalBc::Adiabatic);
                    }
                    _ => {
                        vb.push(VelocityBc::Symmetry);
                        tb.push(ThermalBc::Adiabatic);
                    }
                }
                pb.push(PressureBc::ZeroGradient);
            }
            let bcs = BoundarySet {
                velocity: vb,
                pressure: pb,
                thermal: tb,
            };
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1.0,
                k,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: if ra >= 1e5 { 0.4 } else { 0.55 },
                urf_p: if ra >= 1e5 { 0.15 } else { 0.25 },
                urf_t: if ra >= 1e5 { 0.75 } else { 0.85 },
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: true,
                boussinesq: Some(BoussinesqConfig {
                    gravity: [0.0, -1.0, 0.0],
                    beta: 1.0,
                    t_ref: 0.5,
                }),
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 0.5,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gui_sweep_dvd",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let nu = sol
                .temperature
                .as_ref()
                .and_then(|tf| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
                .map(|q| q / k);
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: None,
                friction_factor: None,
                max_u,
                nu_avg: nu,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::Poiseuille | SweepCaseKind::PipeAxisym => {
            let is_pipe = spec.case == SweepCaseKind::PipeAxisym;
            let dh = 0.1_f64 * if is_pipe { 1.0 } else { 2.0 };
            let lx = if is_pipe { 2.5 } else { 1.0 };
            let re = if spec.param == SweepParamKind::Re {
                value
            } else {
                20.0
            };
            let mu = (1.0 * u_in * dh / re.max(1.0)).max(1e-6);
            let mesh = if is_pipe {
                generate_pipe_axisymmetric_2d(lx, 0.05, (n * 5 / 2).max(20), n.max(8), 0.0)
            } else {
                generate_rect_2d((n * 5 / 2).max(16), n.max(8), lx, 0.1)
            }
            .map_err(|e| e.to_string())?;
            let bcs = default_bcs(&mesh, u_in, q_flux);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1005.0,
                k: 0.026,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: q_flux.is_some(),
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gui_sweep_ch",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let dm = compute_pressure_drop_and_darcy_f(&mesh, &sol, 1.0, mu, dh);
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: dm.map(|d| d.delta_p),
                friction_factor: dm.map(|d| d.f_darcy),
                max_u,
                nu_avg: None,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::Bfs => {
            let re = if spec.param == SweepParamKind::Re {
                value
            } else {
                36_000.0
            };
            let ny = n.max(12);
            let mesh = generate_bfs_2d(1.0, 2.0, 4.0, 18.0, ny / 2, ny * 2, ny / 2, ny, 0.0)
                .map_err(|e| e.to_string())?;
            let mu = (1.0 * u_in / re.max(100.0)).max(1e-7);
            let bcs = default_bcs(&mesh, u_in, None);
            let cfg = SstConfig {
                rho: 1.0,
                mu,
                k_inlet: 1.5 * (0.03 * u_in).powi(2),
                omega_inlet: 5.0 * u_in,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol.max(1e-5),
                urf_u: 0.45,
                urf_p: 0.2,
                urf_turb: 0.4,
                initial_velocity: [u_in, 0.0, 0.0],
                wall_patches: vec![
                    "wall_bottom".to_owned(),
                    "wall_step".to_owned(),
                    "wall_top".to_owned(),
                ],
                log_every: None,
            };
            let (sol, rep) = SstSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 }),
                ConvectionScheme::Upwind,
                Preconditioner::Amg,
                "gui_sweep_bfs",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let xr = SstSolver::bfs_reattachment_x(&mesh, &sol);
            let max_u = sol
                .flow
                .velocity
                .x
                .iter()
                .zip(sol.flow.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: None,
                friction_factor: None,
                max_u,
                nu_avg: None,
                xr_over_h: xr,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::Cavity
        | SweepCaseKind::Diffuser
        | SweepCaseKind::Elbow90
        | SweepCaseKind::CdNozzle
        | SweepCaseKind::ChannelBlock => {
            let mesh = match spec.case {
                SweepCaseKind::Cavity => {
                    generate_rect_2d(n.max(12), n.max(12), 1.0, 1.0).map_err(|e| e.to_string())?
                }
                SweepCaseKind::Diffuser => {
                    let p = NozzleDiffuserParams {
                        nx: (n * 2).max(16),
                        ny: n.max(8),
                        ..Default::default()
                    };
                    generate_nozzle_diffuser_2d(&p).map_err(|e| e.to_string())?
                }
                SweepCaseKind::CdNozzle => {
                    let p = NozzleDiffuserParams {
                        throat_height: Some(0.12),
                        outlet_height: 0.20,
                        nx: (n * 2).max(16),
                        ny: n.max(8),
                        ..Default::default()
                    };
                    generate_nozzle_diffuser_2d(&p).map_err(|e| e.to_string())?
                }
                SweepCaseKind::Elbow90 => {
                    let p = Elbow90Params {
                        n_bend: n.max(12),
                        ..Default::default()
                    };
                    generate_elbow_90_2d(&p).map_err(|e| e.to_string())?
                }
                _ => {
                    let p = ChannelBlockParams {
                        nx: (n * 2).max(24),
                        ny: n.max(12),
                        ..Default::default()
                    };
                    generate_channel_block_2d(&p).map_err(|e| e.to_string())?
                }
            };
            let re = if spec.param == SweepParamKind::Re {
                value
            } else {
                spec.base_param
            }
            .max(1.0);
            let mu = (1.0
                * u_in
                * if spec.case == SweepCaseKind::Cavity {
                    1.0
                } else {
                    0.2
                }
                / re)
                .max(1e-6);
            let bcs = if spec.case == SweepCaseKind::Cavity {
                let mut vb = Vec::new();
                let mut pb = Vec::new();
                let mut tb = Vec::new();
                for patch in &mesh.patches {
                    match patch.name.as_str() {
                        "wall_top" => vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0])),
                        "inlet" | "outlet" | "wall_bottom" => vb.push(VelocityBc::Fixed([0.0; 3])),
                        _ => vb.push(VelocityBc::Symmetry),
                    }
                    pb.push(PressureBc::ZeroGradient);
                    tb.push(ThermalBc::Adiabatic);
                }
                BoundarySet {
                    velocity: vb,
                    pressure: pb,
                    thermal: tb,
                }
            } else {
                default_bcs(&mesh, u_in, q_flux)
            };
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1005.0,
                k: 0.026,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: 0.65,
                urf_p: 0.25,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: q_flux.is_some(),
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gui_sweep_gen",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let dm = if spec.case == SweepCaseKind::Cavity {
                None
            } else {
                compute_pressure_drop_and_darcy_f(&mesh, &sol, 1.0, mu, 0.2)
            };
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: dm.map(|d| d.delta_p),
                friction_factor: None,
                max_u,
                nu_avg: None,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
    }
}
