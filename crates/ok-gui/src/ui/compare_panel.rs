//! Side-by-side **Case A vs Case B** comparison drawer wrapping [`ok_io::compare`].

use std::path::PathBuf;

use egui::{Color32, CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};
use ok_io::{compare_case_files, write_compare_outputs, CompareReport};

use crate::i18n::Lang;
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside the Compare drawer (`fa_bidi` single-pass tested).
#[must_use]
pub fn compare_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "مقایسه دو کیس",
        "بارگذاری کیس A",
        "بارگذاری کیس B",
        "گزارش مقایسه",
        "اجرای اسکریپت",
    ]
}

/// Self-contained GUI state for side-by-side case comparison.
#[derive(Default)]
pub struct CompareDrawerState {
    pub open: bool,
    pub path_a: String,
    pub path_b: String,
    pub report: Option<CompareReport>,
    pub status: String,
}

impl CompareDrawerState {
    fn run_compare(&mut self) {
        if self.path_a.trim().is_empty() || self.path_b.trim().is_empty() {
            self.status = "Select both Case A and Case B (.okproj or .json).".to_owned();
            return;
        }
        match compare_case_files(
            &PathBuf::from(self.path_a.trim()),
            &PathBuf::from(self.path_b.trim()),
        ) {
            Ok(rep) => {
                self.status = format!("Compared '{}' vs '{}'", rep.a.label, rep.b.label);
                self.report = Some(rep);
            }
            Err(e) => self.status = format!("Error: {e}"),
        }
    }

    fn export_html(&mut self, ws_root: &str, release_label: &str) {
        if self.path_a.trim().is_empty() || self.path_b.trim().is_empty() {
            return;
        }
        let out_dir = PathBuf::from(ws_root).join("compare");
        match write_compare_outputs(
            &PathBuf::from(self.path_a.trim()),
            &PathBuf::from(self.path_b.trim()),
            &out_dir,
            release_label,
        ) {
            Ok((_, fa, _)) => self.status = format!("Exported -> {}", fa.display()),
            Err(e) => self.status = format!("Export error: {e}"),
        }
    }
}

/// Draw the floating side-by-side comparison window.
pub fn draw_compare_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    st: &mut CompareDrawerState,
    default_ws: &str,
    release_label: &str,
) {
    if !st.open {
        return;
    }
    let mut open = st.open;
    egui::Window::new(lang.t("Compare Two Cases (A vs B)", "مقایسه دو کیس (A / B)"))
        .open(&mut open)
        .resizable(true)
        .default_width(580.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("A:");
                ui.add(
                    egui::TextEdit::singleline(&mut st.path_a)
                        .desired_width(380.0)
                        .hint_text("examples/lab_manual/01_poiseuille_channel.okproj"),
                );
                if ui
                    .small_button(lang.t("Browse A", "بارگذاری کیس A"))
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("OK Case", &["okproj", "json"])
                        .pick_file()
                    {
                        st.path_a = p.display().to_string();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("B:");
                ui.add(
                    egui::TextEdit::singleline(&mut st.path_b)
                        .desired_width(380.0)
                        .hint_text("examples/lab_manual/02_axisym_hagen_poiseuille.okproj"),
                );
                if ui
                    .small_button(lang.t("Browse B", "بارگذاری کیس B"))
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("OK Case", &["okproj", "json"])
                        .pick_file()
                    {
                        st.path_b = p.display().to_string();
                    }
                }
            });
            ui.horizontal(|ui| {
                if ui.button(lang.t("Compare", "مقایسه")).clicked() {
                    st.run_compare();
                }
                if ui
                    .add_enabled(
                        st.report.is_some(),
                        egui::Button::new(lang.t("Export HTML", "گزارش مقایسه")),
                    )
                    .clicked()
                {
                    st.export_html(default_ws, release_label);
                }
            });
            if !st.status.is_empty() {
                ui.label(RichText::new(&st.status).small().color(pal.accent_text));
            }
            if let Some(rep) = &st.report {
                ui.separator();
                egui::Grid::new("ok_compare_grid")
                    .num_columns(4)
                    .striped(true)
                    .spacing(Vec2::new(16.0, 4.0))
                    .show(ui, |ui| {
                        for h in ["Metric", "Case A", "Case B", "Δ%"] {
                            ui.label(RichText::new(h).strong().small());
                        }
                        ui.end_row();
                        for r in &rep.rows {
                            let fopt = |v: Option<f64>| {
                                v.map_or("—".to_owned(), |x| {
                                    if x.abs() >= 1e-2 && x.abs() < 1e5 {
                                        format!("{x:.4}")
                                    } else {
                                        format!("{x:.3e}")
                                    }
                                })
                            };
                            ui.label(RichText::new(r.metric).monospace().small());
                            ui.label(RichText::new(fopt(r.a)).monospace().small());
                            ui.label(RichText::new(fopt(r.b)).monospace().small());
                            let ds = r.delta_pct.map_or("—".to_owned(), |v| format!("{v:+.2}%"));
                            ui.label(RichText::new(ds).monospace().small().color(pal.accent_text));
                            ui.end_row();
                        }
                    });
                if rep.a.xy_points.len() >= 2 || rep.b.xy_points.len() >= 2 {
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(530.0, 150.0), egui::Sense::hover());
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
                    for p in rep.a.xy_points.iter().chain(rep.b.xy_points.iter()) {
                        xmin = xmin.min(p[0]);
                        xmax = xmax.max(p[0]);
                        ymin = ymin.min(p[1]);
                        ymax = ymax.max(p[1]);
                    }
                    let dx = (xmax - xmin).max(1e-12);
                    let dy = (ymax - ymin).max(1e-12);
                    let inner = rect.shrink2(Vec2::splat(Margin::same(14).left as f32));
                    let map = |pts: &[[f64; 2]]| -> Vec<Pos2> {
                        pts.iter()
                            .map(|p| {
                                Pos2::new(
                                    inner.left() + ((p[0] - xmin) / dx) as f32 * inner.width(),
                                    inner.bottom() - ((p[1] - ymin) / dy) as f32 * inner.height(),
                                )
                            })
                            .collect()
                    };
                    if rep.a.xy_points.len() >= 2 {
                        painter.add(egui::Shape::line(
                            map(&rep.a.xy_points),
                            Stroke::new(2.0_f32, Color32::from_rgb(14, 165, 233)),
                        ));
                    }
                    if rep.b.xy_points.len() >= 2 {
                        painter.add(egui::Shape::line(
                            map(&rep.b.xy_points),
                            Stroke::new(2.0_f32, Color32::from_rgb(248, 113, 113)),
                        ));
                    }
                }
            }
        });
    st.open = open;
}
