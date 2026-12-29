//! 2D Compressible Euler GUI Drawer (`ok-gui::ui::euler2d_panel`):
//! Supersonic Compression Wedge (`θ-β-M` Oblique Shock) and 3-Region Regular Shock Reflection
//! with live 2D Mach / pressure contour canvas and exact theory comparison table.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Stroke, Vec2};
use ok_solver::{
    solve_euler2d, Euler2dConfig, Euler2dLimiter, Euler2dPreset, Euler2dResult, FluxScheme,
};

use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside the 2D Euler drawer (single-pass `fa_bidi` tested).
#[must_use]
pub fn euler2d_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "اویلر دوبعدی",
        "موج ضربه‌ای مایل",
        "بازتاب موج ضربه‌ای",
        "بادبزن انبساطی",
        "ایرفویل الماسی",
        "معادله θ-β-M",
        "کانتور ماخ",
        "اجرای اویلر",
        "خروجی CSV/HTML",
    ]
}

/// Self-contained GUI state for the 2D Compressible Euler drawer.
pub struct Euler2dDrawerState {
    pub open: bool,
    pub preset: Euler2dPreset,
    pub mach_inf: f64,
    pub theta_deg: f64,
    pub flux: FluxScheme,
    pub nx: usize,
    pub ny: usize,
    pub show_pressure: bool,
    pub running: bool,
    pub result: Option<Euler2dResult>,
    pub status: String,
    rx: Option<Receiver<Result<Euler2dResult, String>>>,
}

impl Default for Euler2dDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            preset: Euler2dPreset::Wedge,
            mach_inf: 2.0,
            theta_deg: 10.0,
            flux: FluxScheme::Hllc,
            nx: 80,
            ny: 40,
            show_pressure: false,
            running: false,
            result: None,
            status: String::new(),
            rx: None,
        }
    }
}

fn color_map(t: f64) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    const S: [(f64, u8, u8, u8); 5] = [
        (0.00, 30, 58, 138),
        (0.25, 14, 116, 144),
        (0.50, 34, 197, 94),
        (0.75, 234, 179, 8),
        (1.00, 220, 38, 38),
    ];
    for w in S.windows(2) {
        if t >= w[0].0 && t <= w[1].0 {
            let f = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-9);
            return Color32::from_rgb(
                (w[0].1 as f64 + f * (w[1].1 as f64 - w[0].1 as f64)).round() as u8,
                (w[0].2 as f64 + f * (w[1].2 as f64 - w[0].2 as f64)).round() as u8,
                (w[0].3 as f64 + f * (w[1].3 as f64 - w[0].3 as f64)).round() as u8,
            );
        }
    }
    Color32::from_rgb(220, 38, 38)
}

impl Euler2dDrawerState {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut clear = false;
        if let Some(rx) = &self.rx {
            if let Ok(res) = rx.try_recv() {
                self.running = false;
                clear = true;
                match res {
                    Ok(r) => {
                        let extra = r.beta_deg.map_or_else(
                            || {
                                r.x_imp.map_or_else(String::new, |xi| {
                                    format!("x_imp={:.3} ({:.2}%)", xi.sim, xi.err_pct)
                                })
                            },
                            |b| format!("β={:.2}° (ex {:.2}°, {:.2}%)", b.sim, b.exact, b.err_pct),
                        );
                        self.status = format!(
                            "{extra} | M={:.4} ({:.2}%) | p/p1={:.4} ({:.2}%) | steps={}",
                            r.mach_down.sim,
                            r.mach_down.err_pct,
                            r.p_ratio.sim,
                            r.p_ratio.err_pct,
                            r.steps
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
        let cfg = Euler2dConfig {
            preset: self.preset,
            mach_inf: self.mach_inf,
            theta_deg: self.theta_deg,
            thickness_ratio: 0.10,
            gamma: 1.4,
            nx: self.nx.clamp(32, 160),
            ny: self.ny.clamp(20, 80),
            flux: self.flux,
            limiter: Euler2dLimiter::Minmod,
            cfl: 0.40,
            max_steps: 2400,
        };
        self.running = true;
        self.status = format!(
            "Solving 2D Euler {} (M={:.2}, θ={:.1}°)...",
            cfg.preset.as_str(),
            cfg.mach_inf,
            cfg.theta_deg
        );
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(solve_euler2d(&cfg).map_err(|e| e.to_string()));
        });
        self.rx = Some(rx);
    }

    fn export_outputs(&mut self, ws_root: &str, release_label: &str) {
        let Some(res) = &self.result else { return };
        let dir = PathBuf::from(ws_root)
            .join("euler2d")
            .join(res.config.preset.as_str());
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status = e.to_string();
            return;
        }
        let io_res = (|| -> std::io::Result<()> {
            let mut cw = BufWriter::new(File::create(dir.join("euler2d_field.csv"))?);
            writeln!(cw, "x,y,rho,u,v,p,temp_k,mach,p_over_pinf")?;
            for c in &res.cells {
                writeln!(
                    cw,
                    "{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.4},{:.6},{:.6}",
                    c.x, c.y, c.rho, c.u, c.v, c.p, c.temp_k, c.mach, c.p_over_pinf
                )?;
            }
            cw.flush()?;
            for (fname, dir_attr, lang_attr, title) in [
                (
                    "euler2d_report_fa.html",
                    "rtl",
                    "fa",
                    format!("گزارش اویلر دوبعدی ({release_label})"),
                ),
                (
                    "euler2d_report_en.html",
                    "ltr",
                    "en",
                    format!("2D Compressible Euler Report ({release_label})"),
                ),
            ] {
                let html = format!(
                    r#"<!DOCTYPE html><html lang="{lang_attr}" dir="{dir_attr}"><head><meta charset="utf-8"/><title>{title}</title></head><body style="font-family:'Vazirmatn','Segoe UI','Tahoma',sans-serif;margin:20px"><h1>{title}</h1><p>Preset: {} | M_inf={:.2} | θ={:.2}° | AnalyticalEuler</p><table border="1" cellpadding="5" cellspacing="0"><tr><th>Metric</th><th>Sim</th><th>Exact</th><th>Err%</th></tr><tr><td>Mach</td><td>{:.4}</td><td>{:.4}</td><td>{:.3}%</td></tr><tr><td>p/p1</td><td>{:.4}</td><td>{:.4}</td><td>{:.3}%</td></tr><tr><td>T/T1</td><td>{:.4}</td><td>{:.4}</td><td>{:.3}%</td></tr></table><footer style="margin-top:12px;font-size:11px;color:#475569">Generated by OK CFD — Design by Osameh Karimi (MIT OR Apache-2.0)</footer></body></html>"#,
                    res.config.preset.as_str(),
                    res.config.mach_inf,
                    res.config.theta_deg,
                    res.mach_down.sim,
                    res.mach_down.exact,
                    res.mach_down.err_pct,
                    res.p_ratio.sim,
                    res.p_ratio.exact,
                    res.p_ratio.err_pct,
                    res.t_ratio.sim,
                    res.t_ratio.exact,
                    res.t_ratio.err_pct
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

/// Draw the floating 2D Compressible Euler (Oblique Shock & Reflection) window.
pub fn draw_euler2d_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut Euler2dDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t(
        "2D Compressible Euler (θ-β-M)",
        "اویلر دوبعدی (موج ضربه‌ای مایل)",
    ))
    .open(&mut open)
    .resizable(true)
    .default_width(640.0)
    .show(ctx, |ui| {
        ui.horizontal(|ui| {
            let ic_r = ui
                .allocate_exact_size(Vec2::splat(18.0), egui::Sense::hover())
                .0;
            paint_icon_themed(ui.painter(), ic_r, IconKind::Compressible, pal, true);
            ui.label(
                RichText::new(lang.t(
                    "2D Conservative HLLC/MUSCL · Oblique Shock Wedge & Regular Reflection",
                    "حجم محدود دوبعدی HLLC/MUSCL · معادله θ-β-M و بازتاب موج ضربه‌ای",
                ))
                .small()
                .color(pal.text_secondary),
            );
        });
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            for p in Euler2dPreset::ALL {
                if ui
                    .selectable_value(&mut st.preset, p, lang.t(p.label_en(), p.label_fa()))
                    .clicked()
                {
                    match p {
                        Euler2dPreset::Wedge => {
                            st.mach_inf = 2.0;
                            st.theta_deg = 10.0;
                            st.nx = 80;
                            st.ny = 40;
                        }
                        Euler2dPreset::ShockReflection => {
                            st.mach_inf = 2.9;
                            st.theta_deg = 10.94;
                            st.nx = 96;
                            st.ny = 40;
                        }
                        Euler2dPreset::ExpansionFan => {
                            st.mach_inf = 2.0;
                            st.theta_deg = 10.0;
                            st.nx = 96;
                            st.ny = 44;
                        }
                        Euler2dPreset::DiamondAirfoil => {
                            st.mach_inf = 2.0;
                            st.theta_deg = 4.0;
                            st.nx = 100;
                            st.ny = 50;
                        }
                    }
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("M_∞:");
            ui.add(
                egui::DragValue::new(&mut st.mach_inf)
                    .range(1.4..=5.0)
                    .speed(0.1),
            );
            ui.label("θ [deg]:");
            ui.add(
                egui::DragValue::new(&mut st.theta_deg)
                    .range(3.0..=20.0)
                    .speed(0.5),
            );
            ui.selectable_value(&mut st.flux, FluxScheme::Hllc, "HLLC");
            ui.selectable_value(&mut st.flux, FluxScheme::Rusanov, "Rusanov");
            ui.checkbox(&mut st.show_pressure, lang.t("Show p/p_∞", "نمایش p/p_∞"));
        });
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !st.running,
                    egui::Button::new(lang.t("Run 2D Euler", "اجرای اویلر")),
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
        if let Some(res) = &st.result {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(580.0, 210.0), egui::Sense::hover());
            let painter = ui.painter();
            painter.rect_filled(rect, CornerRadius::same(4), pal.canvas_bg);
            let nx = res.config.nx;
            let ny = res.config.ny;
            let (vmin, vmax) = if st.show_pressure {
                (res.p_ratio_min, res.p_ratio_max)
            } else {
                (res.mach_min, res.mach_max)
            };
            let span = (vmax - vmin).max(1e-9);
            let inner = rect.shrink(10.0);
            let sx = (nx / 80).max(1);
            let sy = (ny / 40).max(1);
            let cw = inner.width() * (sx as f32 / nx as f32) + 0.6;
            let y_min = res.domain_y_min;
            let y_span = (res.domain_ly - y_min).max(1e-9);
            for j in (0..ny).step_by(sy) {
                for i in (0..nx).step_by(sx) {
                    let c = &res.cells[j * nx + i];
                    let v = if st.show_pressure {
                        c.p_over_pinf
                    } else {
                        c.mach
                    };
                    let col = color_map((v - vmin) / span);
                    let px = inner.left() + (c.x / res.domain_lx) as f32 * inner.width();
                    let py = inner.top() + (1.0 - ((c.y - y_min) / y_span) as f32) * inner.height();
                    let ch = (inner.height() / (ny as f32 / sy as f32)) + 0.8;
                    painter.rect_filled(
                        Rect::from_center_size(Pos2::new(px, py), Vec2::new(cw, ch)),
                        CornerRadius::ZERO,
                        col,
                    );
                }
            }
            painter.rect_stroke(
                rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, pal.border),
                egui::StrokeKind::Inside,
            );
        }
    });
    st.open = open;
}
