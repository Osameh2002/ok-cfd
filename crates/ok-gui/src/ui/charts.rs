//! Theme-aware live residual convergence plot and single-source analytical `XY` plot canvas.

use egui::{Pos2, Stroke, Vec2};
use ok_io::XyCurve;
use ok_solver::SolveProgress;

use crate::i18n::Lang;
use crate::ui::theme::Palette;
use crate::vv_overlay::{load_tmr_overlay_dataset, TmrOverlayKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomChartTab {
    Convergence,
    XyPlots,
}

/// Draw the bottom tabbed plot strip (`Convergence` or single-source `XY Plots`).
pub fn draw_charts_panel(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    bottom_tab: &mut BottomChartTab,
    history: &[SolveProgress],
    xy_curves: &[XyCurve],
    selected_xy_id: &mut String,
) {
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            bottom_tab,
            BottomChartTab::Convergence,
            lang.t("Live Convergence (log10)", "نمودار همگرایی زنده (log10)"),
        );
        ui.selectable_value(
            bottom_tab,
            BottomChartTab::XyPlots,
            lang.t("XY Plots", "نمودارهای تحلیلی XY"),
        );
        if *bottom_tab == BottomChartTab::XyPlots {
            for c in xy_curves {
                if ui.selectable_label(*selected_xy_id == c.id, c.id).clicked() {
                    *selected_xy_id = c.id.to_owned();
                }
            }
            let ov_id = egui::Id::new("ok_tmr_overlay_kind");
            let mut ov_kind = ui
                .ctx()
                .data(|d| d.get_temp::<TmrOverlayKind>(ov_id).unwrap_or_default());
            egui::ComboBox::from_id_salt("tmr_overlay_cb")
                .selected_text(lang.t(ov_kind.label_en(), ov_kind.label_fa()))
                .width(145.0)
                .show_ui(ui, |ui| {
                    for k in TmrOverlayKind::ALL {
                        ui.selectable_value(&mut ov_kind, k, lang.t(k.label_en(), k.label_fa()));
                    }
                });
            ui.ctx().data_mut(|d| d.insert_temp(ov_id, ov_kind));
        }
    });

    match *bottom_tab {
        BottomChartTab::Convergence => draw_convergence_canvas(ui, pal, history),
        BottomChartTab::XyPlots => {
            draw_xy_plot_canvas(ui, lang, pal, xy_curves, selected_xy_id.as_str());
        }
    }
}

fn draw_convergence_canvas(ui: &mut egui::Ui, pal: &Palette, history: &[SolveProgress]) {
    let avail = Vec2::new(ui.available_width(), ui.available_height().max(110.0));
    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 4.0, pal.plot_bg);
    p.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Inside,
    );

    let inner = rect.shrink2(Vec2::new(44.0, 20.0));
    let (y_min, y_max) = (-10.0_f64, 1.0_f64);
    for g in [-10, -8, -6, -4, -2, 0] {
        let fy = 1.0 - ((f64::from(g) - y_min) / (y_max - y_min)) as f32;
        let y = inner.top() + fy * inner.height();
        p.line_segment(
            [Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)],
            Stroke::new(0.7_f32, pal.plot_grid),
        );
        p.text(
            Pos2::new(rect.left() + 6.0, y),
            egui::Align2::LEFT_CENTER,
            format!("1e{g}"),
            egui::FontId::monospace(10.0),
            pal.text_secondary,
        );
    }
    // Axes frame
    p.rect_stroke(
        inner,
        0.0,
        Stroke::new(1.0_f32, pal.plot_axis),
        egui::StrokeKind::Inside,
    );

    if history.len() >= 2 {
        type ResidualSeries = (&'static str, egui::Color32, fn(&SolveProgress) -> f64);
        let n_max = history.last().map_or(1, |s| s.iter).max(2) as f32;
        let series: [ResidualSeries; 4] = [
            ("res_u", pal.series_u, |s| s.res_u),
            ("res_v", pal.series_v, |s| s.res_v),
            ("res_p", pal.series_p, |s| s.res_p),
            ("mass", pal.series_mass, |s| s.mass_imbalance),
        ];
        let mut lx = inner.left();
        for (name, color, f) in series {
            let pts: Vec<Pos2> = history
                .iter()
                .map(|s| {
                    let x = inner.left() + (s.iter as f32 / n_max) * inner.width();
                    let lv = f(s).abs().max(1e-12).log10().clamp(y_min, y_max);
                    let fy = 1.0 - ((lv - y_min) / (y_max - y_min)) as f32;
                    Pos2::new(x, inner.top() + fy * inner.height())
                })
                .collect();
            p.add(egui::Shape::line(pts, Stroke::new(1.7_f32, color)));
            p.text(
                Pos2::new(lx, rect.top() + 3.0),
                egui::Align2::LEFT_TOP,
                name,
                egui::FontId::monospace(10.0),
                color,
            );
            lx += 54.0;
        }
    }
}

fn draw_xy_plot_canvas(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    xy_curves: &[XyCurve],
    selected_xy_id: &str,
) {
    let avail = Vec2::new(ui.available_width(), ui.available_height().max(110.0));
    let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 4.0, pal.plot_bg);
    p.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Inside,
    );
    let Some(curve) = xy_curves
        .iter()
        .find(|c| c.id == selected_xy_id)
        .or_else(|| xy_curves.first())
    else {
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            lang.t(
                "Solve a case to inspect single-source XY profiles",
                "برای مشاهده نمودارهای تحلیلی XY ابتدا یک کیس را حل کنید",
            ),
            egui::FontId::proportional(13.0),
            pal.text_secondary,
        );
        return;
    };

    let ov_id = egui::Id::new("ok_tmr_overlay_kind");
    let ov_kind = ui
        .ctx()
        .data(|d| d.get_temp::<TmrOverlayKind>(ov_id).unwrap_or_default());
    let overlay = load_tmr_overlay_dataset(ov_kind);

    let inner = rect.shrink2(Vec2::new(58.0, 22.0));
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for &[x, y] in &curve.points {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    if let Some(ov) = &overlay {
        for &[x, y] in &ov.points {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    let dx = (x_max - x_min).max(1e-12);
    let dy_raw = (y_max - y_min).abs();
    let y_lo = if dy_raw < 1e-12 {
        y_min - 0.5
    } else {
        y_min - 0.05 * dy_raw
    };
    let y_hi = if dy_raw < 1e-12 {
        y_max + 0.5
    } else {
        y_max + 0.05 * dy_raw
    };
    let y_span = (y_hi - y_lo).max(1e-12);

    for t in 0..=4 {
        let f = t as f32 / 4.0;
        let gy = inner.top() + (1.0 - f) * inner.height();
        p.line_segment(
            [Pos2::new(inner.left(), gy), Pos2::new(inner.right(), gy)],
            Stroke::new(0.7_f32, pal.plot_grid),
        );
        let yv = y_lo + f64::from(f) * y_span;
        p.text(
            Pos2::new(rect.left() + 4.0, gy),
            egui::Align2::LEFT_CENTER,
            format!("{yv:.2e}"),
            egui::FontId::monospace(9.5),
            pal.text_secondary,
        );
        let gx = inner.left() + f * inner.width();
        p.line_segment(
            [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
            Stroke::new(0.6_f32, pal.plot_grid),
        );
        if t == 0 || t == 2 || t == 4 {
            let xv = x_min + f64::from(f) * dx;
            p.text(
                Pos2::new(gx, inner.bottom() + 4.0),
                egui::Align2::CENTER_TOP,
                format!("{xv:.3}"),
                egui::FontId::monospace(9.5),
                pal.text_secondary,
            );
        }
    }
    p.rect_stroke(
        inner,
        0.0,
        Stroke::new(1.0_f32, pal.plot_axis),
        egui::StrokeKind::Inside,
    );

    let pts: Vec<Pos2> = curve
        .points
        .iter()
        .map(|&[x, y]| {
            let fx = ((x - x_min) / dx).clamp(0.0, 1.0) as f32;
            let fy = (1.0 - ((y - y_lo) / y_span).clamp(0.0, 1.0)) as f32;
            Pos2::new(
                inner.left() + fx * inner.width(),
                inner.top() + fy * inner.height(),
            )
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(2.0_f32, pal.series_xy)));
    if let Some(ov) = &overlay {
        let dot_col = egui::Color32::from_rgb(239, 68, 68);
        for &[x, y] in &ov.points {
            let fx = ((x - x_min) / dx).clamp(0.0, 1.0) as f32;
            let fy = (1.0 - ((y - y_lo) / y_span).clamp(0.0, 1.0)) as f32;
            let center = Pos2::new(
                inner.left() + fx * inner.width(),
                inner.top() + fy * inner.height(),
            );
            p.circle_stroke(center, 3.0, Stroke::new(1.3_f32, dot_col));
        }
        p.text(
            Pos2::new(inner.right() - 4.0, rect.top() + 3.0),
            egui::Align2::RIGHT_TOP,
            format!(
                "● NASA TMR Raw Data ({}, n={})",
                ov.source_file,
                ov.points.len()
            ),
            egui::FontId::monospace(9.5),
            dot_col,
        );
    }
    p.text(
        Pos2::new(inner.left() + 4.0, rect.top() + 3.0),
        egui::Align2::LEFT_TOP,
        format!(
            "{}  [{}] (n={})",
            lang.t(curve.title_en, curve.title_fa),
            curve.y_label,
            curve.points.len()
        ),
        egui::FontId::proportional(11.0),
        pal.accent_text,
    );
    p.text(
        Pos2::new(inner.right() - 4.0, rect.bottom() - 3.0),
        egui::Align2::RIGHT_BOTTOM,
        curve.x_label,
        egui::FontId::monospace(9.5),
        pal.text_secondary,
    );
}
