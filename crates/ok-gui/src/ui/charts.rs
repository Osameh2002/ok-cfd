//! Redesigned engineering charts (`Live Convergence`, `XY / Cut-Line / Cp / Cf / U+ / NASA TMR`,
//! `Pareto Front`, and `Case A vs B` comparison) with clean rounded axis ticks, interactive series
//! visibility toggles, and live hover crosshair + numeric value readout.

use egui::{Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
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

/// One series rendered on a general multi-series XY / Pareto / Compare chart.
#[derive(Debug, Clone)]
pub struct MultiChartSeries<'a> {
    pub id: &'a str,
    pub label: &'a str,
    pub color: Color32,
    pub points: &'a [[f64; 2]],
    pub scatter_only: bool,
}

/// Compute clean, rounded engineering axis tick values covering `[vmin, vmax]`.
#[must_use]
pub fn compute_nice_ticks(vmin: f64, vmax: f64, target_ticks: usize) -> Vec<f64> {
    let n = target_ticks.clamp(3, 8);
    if !vmin.is_finite() || !vmax.is_finite() {
        return vec![0.0, 1.0];
    }
    let span = (vmax - vmin).abs();
    if span < 1e-14 {
        return vec![vmin - 0.5, vmin, vmin + 0.5];
    }
    let raw_step = span / (n - 1) as f64;
    let mag = 10.0_f64.powf(raw_step.log10().floor());
    let norm = raw_step / mag;
    let nice_norm = if norm <= 1.5 {
        1.0
    } else if norm <= 3.0 {
        2.0
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    let step = nice_norm * mag;
    let start = (vmin / step).floor() * step;
    let end = (vmax / step).ceil() * step;
    let mut ticks = Vec::with_capacity(n + 3);
    let mut cur = start;
    for _ in 0..16 {
        if cur > end + 1e-9 * step {
            break;
        }
        ticks.push(if cur.abs() < 1e-12 * step { 0.0 } else { cur });
        cur += step;
    }
    if ticks.len() < 2 {
        vec![vmin, vmax]
    } else {
        ticks
    }
}

/// Format an axis tick concisely without ugly trailing noise.
#[must_use]
pub fn format_nice_tick(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if !(1e-3..1e4).contains(&a) {
        format!("{v:.1e}")
    } else if a >= 100.0 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else if a >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3}")
    }
}

fn series_visible(ctx: &egui::Context, key: &str) -> bool {
    let id = egui::Id::new(("ok_chart_vis", key));
    ctx.data(|d| d.get_temp::<bool>(id).unwrap_or(true))
}

fn toggle_series_visible(ctx: &egui::Context, key: &str) {
    let id = egui::Id::new(("ok_chart_vis", key));
    let cur = series_visible(ctx, key);
    ctx.data_mut(|d| d.insert_temp(id, !cur));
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
                .width(156.0)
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

/// Draw the live `log10` residual convergence plot with interactive series pill toggles and hover readout.
pub fn draw_convergence_canvas(ui: &mut egui::Ui, pal: &Palette, history: &[SolveProgress]) {
    let tok = pal.tokens();
    type ResidualSeries = (&'static str, Color32, fn(&SolveProgress) -> f64);
    let series: [ResidualSeries; 4] = [
        ("res_u", pal.series_u, |s| s.res_u),
        ("res_v", pal.series_v, |s| s.res_v),
        ("res_p", pal.series_p, |s| s.res_p),
        ("mass", pal.series_mass, |s| s.mass_imbalance),
    ];

    // Interactive pill chips allowing users to toggle individual residual curves
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        for (name, color, _) in series {
            let vis = series_visible(ui.ctx(), name);
            let txt_col = if vis { color } else { pal.muted };
            let prefix = if vis { "● " } else { "○ " };
            let fill = if vis {
                pal.card_bg
            } else {
                Color32::TRANSPARENT
            };
            let stroke_col = if vis {
                Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 120)
            } else {
                pal.border
            };
            let btn = egui::Button::new(
                egui::RichText::new(format!("{prefix}{name}"))
                    .monospace()
                    .size(tok.font_caption)
                    .color(txt_col),
            )
            .fill(fill)
            .stroke(Stroke::new(0.9_f32, stroke_col))
            .corner_radius(CornerRadius::same(10));
            if ui.add(btn).clicked() {
                toggle_series_visible(ui.ctx(), name);
            }
        }
    });

    let avail = Vec2::new(ui.available_width(), ui.available_height().max(118.0));
    let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(tok.radius_md), pal.plot_bg);
    p.rect_stroke(
        rect,
        CornerRadius::same(tok.radius_md),
        Stroke::new(tok.stroke_normal, pal.border),
        egui::StrokeKind::Inside,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + 48.0, rect.top() + 12.0),
        Pos2::new(rect.right() - 14.0, rect.bottom() - 24.0),
    );
    if inner.width() <= 16.0 || inner.height() <= 16.0 {
        return;
    }
    let (y_min, y_max) = (-10.0_f64, 1.0_f64);
    for g in [-10, -8, -6, -4, -2, 0] {
        let fy = 1.0 - ((f64::from(g) - y_min) / (y_max - y_min)) as f32;
        let y = inner.top() + fy * inner.height();
        p.line_segment(
            [Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)],
            Stroke::new(0.65_f32, pal.plot_grid),
        );
        p.text(
            Pos2::new(inner.left() - 6.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("1e{g}"),
            egui::FontId::monospace(9.5),
            pal.text_secondary,
        );
    }

    let n_max = history.last().map_or(10, |s| s.iter).max(2) as f64;
    let x_ticks = compute_nice_ticks(0.0, n_max, 5);
    for &xt in &x_ticks {
        if xt < -1e-6 || xt > n_max + 1e-6 {
            continue;
        }
        let fx = (xt / n_max).clamp(0.0, 1.0) as f32;
        let gx = inner.left() + fx * inner.width();
        p.line_segment(
            [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
            Stroke::new(0.55_f32, pal.plot_grid),
        );
        p.text(
            Pos2::new(gx, inner.bottom() + 4.0),
            egui::Align2::CENTER_TOP,
            format!("{xt:.0}"),
            egui::FontId::monospace(9.5),
            pal.text_secondary,
        );
    }

    p.rect_stroke(
        inner,
        0.0,
        Stroke::new(tok.stroke_normal, pal.plot_axis),
        egui::StrokeKind::Inside,
    );

    if history.len() >= 2 {
        for (name, color, f) in series {
            if !series_visible(ui.ctx(), name) {
                continue;
            }
            let pts: Vec<Pos2> = history
                .iter()
                .map(|s| {
                    let x = inner.left() + (s.iter as f64 / n_max) as f32 * inner.width();
                    let lv = f(s).abs().max(1e-12).log10().clamp(y_min, y_max);
                    let fy = 1.0 - ((lv - y_min) / (y_max - y_min)) as f32;
                    Pos2::new(x, inner.top() + fy * inner.height())
                })
                .collect();
            p.add(egui::Shape::line(pts, Stroke::new(1.85_f32, color)));
        }

        // Hover crosshair + exact iteration & residual readout
        if let Some(pos) = resp.hover_pos() {
            if inner.contains(pos) {
                let frac = ((pos.x - inner.left()) / inner.width()).clamp(0.0, 1.0) as f64;
                let target_iter = (frac * n_max).round() as usize;
                if let Some(sample) = history.iter().min_by_key(|s| s.iter.abs_diff(target_iter)) {
                    let sx = inner.left() + (sample.iter as f64 / n_max) as f32 * inner.width();
                    p.line_segment(
                        [Pos2::new(sx, inner.top()), Pos2::new(sx, inner.bottom())],
                        Stroke::new(1.0_f32, pal.accent_cyan),
                    );
                    for (name, color, f) in series {
                        if !series_visible(ui.ctx(), name) {
                            continue;
                        }
                        let lv = f(sample).abs().max(1e-12).log10().clamp(y_min, y_max);
                        let fy = 1.0 - ((lv - y_min) / (y_max - y_min)) as f32;
                        p.circle_filled(
                            Pos2::new(sx, inner.top() + fy * inner.height()),
                            3.4,
                            color,
                        );
                    }
                    let tip = format!(
                        "iter={}  u={:.1e}  v={:.1e}  p={:.1e}  mass={:.1e}",
                        sample.iter,
                        sample.res_u,
                        sample.res_v,
                        sample.res_p,
                        sample.mass_imbalance
                    );
                    let tip_rect = Rect::from_min_size(
                        Pos2::new(inner.left() + 6.0, inner.top() + 4.0),
                        Vec2::new(
                            (tip.len() as f32 * 5.8 + 12.0).min(inner.width() - 12.0),
                            17.0,
                        ),
                    );
                    p.rect_filled(tip_rect, CornerRadius::same(3), pal.tooltip_bg);
                    p.rect_stroke(
                        tip_rect,
                        CornerRadius::same(3),
                        Stroke::new(0.8_f32, pal.border),
                        egui::StrokeKind::Inside,
                    );
                    p.text(
                        Pos2::new(tip_rect.left() + 6.0, tip_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        tip,
                        egui::FontId::monospace(9.5),
                        pal.text_primary,
                    );
                }
            }
        }
    }
}

/// Reusable multi-series XY / Pareto / Compare canvas with rounded nice ticks, legend toggles,
/// and interactive hover readout.
pub fn draw_multi_xy_canvas(
    ui: &mut egui::Ui,
    pal: &Palette,
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[MultiChartSeries<'_>],
) {
    let tok = pal.tokens();
    if series.len() > 1 {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for s in series {
                let vis = series_visible(ui.ctx(), s.id);
                let col = if vis { s.color } else { pal.muted };
                let mark = if vis { "● " } else { "○ " };
                let fill = if vis {
                    pal.card_bg
                } else {
                    Color32::TRANSPARENT
                };
                let stroke_col = if vis {
                    Color32::from_rgba_unmultiplied(s.color.r(), s.color.g(), s.color.b(), 120)
                } else {
                    pal.border
                };
                let btn = egui::Button::new(
                    egui::RichText::new(format!("{mark}{}", s.label))
                        .monospace()
                        .size(tok.font_caption)
                        .color(col),
                )
                .fill(fill)
                .stroke(Stroke::new(0.9_f32, stroke_col))
                .corner_radius(CornerRadius::same(10));
                if ui.add(btn).clicked() {
                    toggle_series_visible(ui.ctx(), s.id);
                }
            }
        });
    }

    let avail = Vec2::new(ui.available_width(), ui.available_height().max(118.0));
    let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(tok.radius_md), pal.plot_bg);
    p.rect_stroke(
        rect,
        CornerRadius::same(tok.radius_md),
        Stroke::new(tok.stroke_normal, pal.border),
        egui::StrokeKind::Inside,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + 62.0, rect.top() + 20.0),
        Pos2::new(rect.right() - 16.0, rect.bottom() - 26.0),
    );
    if inner.width() <= 16.0 || inner.height() <= 16.0 {
        return;
    }

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for s in series {
        if !series_visible(ui.ctx(), s.id) {
            continue;
        }
        for &[x, y] in s.points {
            if x.is_finite() && y.is_finite() {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
        }
    }
    if !x_min.is_finite() || !y_min.is_finite() {
        return;
    }
    let x_ticks = compute_nice_ticks(x_min, x_max, 5);
    let y_ticks = compute_nice_ticks(y_min, y_max, 5);
    let x_lo = x_ticks.first().copied().unwrap_or(x_min).min(x_min);
    let x_hi = x_ticks.last().copied().unwrap_or(x_max).max(x_max);
    let y_lo = y_ticks.first().copied().unwrap_or(y_min).min(y_min);
    let y_hi = y_ticks.last().copied().unwrap_or(y_max).max(y_max);
    let dx = (x_hi - x_lo).max(1e-12);
    let dy = (y_hi - y_lo).max(1e-12);

    for &yv in &y_ticks {
        let f = ((yv - y_lo) / dy).clamp(0.0, 1.0) as f32;
        let gy = inner.top() + (1.0 - f) * inner.height();
        p.line_segment(
            [Pos2::new(inner.left(), gy), Pos2::new(inner.right(), gy)],
            Stroke::new(0.65_f32, pal.plot_grid),
        );
        p.text(
            Pos2::new(inner.left() - 6.0, gy),
            egui::Align2::RIGHT_CENTER,
            format_nice_tick(yv),
            egui::FontId::monospace(9.5),
            pal.text_secondary,
        );
    }
    for &xv in &x_ticks {
        let f = ((xv - x_lo) / dx).clamp(0.0, 1.0) as f32;
        let gx = inner.left() + f * inner.width();
        p.line_segment(
            [Pos2::new(gx, inner.top()), Pos2::new(gx, inner.bottom())],
            Stroke::new(0.55_f32, pal.plot_grid),
        );
        p.text(
            Pos2::new(gx, inner.bottom() + 4.0),
            egui::Align2::CENTER_TOP,
            format_nice_tick(xv),
            egui::FontId::monospace(9.5),
            pal.text_secondary,
        );
    }
    p.rect_stroke(
        inner,
        0.0,
        Stroke::new(tok.stroke_normal, pal.plot_axis),
        egui::StrokeKind::Inside,
    );

    let map_pt = |x: f64, y: f64| -> Pos2 {
        let fx = ((x - x_lo) / dx).clamp(0.0, 1.0) as f32;
        let fy = (1.0 - ((y - y_lo) / dy).clamp(0.0, 1.0)) as f32;
        Pos2::new(
            inner.left() + fx * inner.width(),
            inner.top() + fy * inner.height(),
        )
    };

    for s in series {
        if !series_visible(ui.ctx(), s.id) || s.points.is_empty() {
            continue;
        }
        if s.scatter_only {
            for &[x, y] in s.points {
                p.circle_stroke(map_pt(x, y), 3.2, Stroke::new(1.4_f32, s.color));
            }
        } else {
            let pts: Vec<Pos2> = s.points.iter().map(|&[x, y]| map_pt(x, y)).collect();
            p.add(egui::Shape::line(pts, Stroke::new(2.0_f32, s.color)));
        }
    }

    // Hover snap to closest visible data point with crosshair and value readout
    if let Some(hpos) = resp.hover_pos() {
        if inner.contains(hpos) {
            let mut best: Option<(&str, Color32, [f64; 2], Pos2, f32)> = None;
            for s in series {
                if !series_visible(ui.ctx(), s.id) {
                    continue;
                }
                for &pt in s.points {
                    let sp = map_pt(pt[0], pt[1]);
                    let d2 = (sp.x - hpos.x).powi(2) + (sp.y - hpos.y).powi(2);
                    if best.is_none_or(|b| d2 < b.4) {
                        best = Some((s.label, s.color, pt, sp, d2));
                    }
                }
            }
            if let Some((lbl, col, pt, sp, d2)) = best {
                if d2 < 2400.0 {
                    p.line_segment(
                        [
                            Pos2::new(sp.x, inner.top()),
                            Pos2::new(sp.x, inner.bottom()),
                        ],
                        Stroke::new(0.8_f32, pal.plot_axis),
                    );
                    p.line_segment(
                        [
                            Pos2::new(inner.left(), sp.y),
                            Pos2::new(inner.right(), sp.y),
                        ],
                        Stroke::new(0.8_f32, pal.plot_axis),
                    );
                    p.circle_filled(sp, 4.2, col);
                    p.circle_stroke(sp, 6.2, Stroke::new(1.1_f32, pal.text_primary));
                    let tip = format!(
                        "{lbl}: x={}  y={}",
                        format_nice_tick(pt[0]),
                        format_nice_tick(pt[1])
                    );
                    let tip_w = (tip.len() as f32 * 5.8 + 12.0).min(inner.width() - 12.0);
                    let tip_rect = Rect::from_min_size(
                        Pos2::new(inner.right() - tip_w - 6.0, inner.top() + 4.0),
                        Vec2::new(tip_w, 17.0),
                    );
                    p.rect_filled(tip_rect, CornerRadius::same(3), pal.tooltip_bg);
                    p.rect_stroke(
                        tip_rect,
                        CornerRadius::same(3),
                        Stroke::new(0.8_f32, pal.border),
                        egui::StrokeKind::Inside,
                    );
                    p.text(
                        Pos2::new(tip_rect.left() + 6.0, tip_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        tip,
                        egui::FontId::monospace(9.5),
                        pal.text_primary,
                    );
                }
            }
        }
    }

    p.text(
        Pos2::new(inner.left() + 4.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        format!("{title}  [{y_label}]"),
        egui::FontId::proportional(11.0),
        pal.accent_text,
    );
    p.text(
        Pos2::new(inner.right() - 4.0, rect.bottom() - 4.0),
        egui::Align2::RIGHT_BOTTOM,
        x_label,
        egui::FontId::monospace(9.5),
        pal.text_secondary,
    );
}

/// Draw the single-source analytical `XY / Cut-Line / Cp / Cf / U+` plot with live NASA TMR overlay.
pub fn draw_xy_plot_canvas(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    xy_curves: &[XyCurve],
    selected_xy_id: &str,
) {
    let Some(curve) = xy_curves
        .iter()
        .find(|c| c.id == selected_xy_id)
        .or_else(|| xy_curves.first())
    else {
        let avail = Vec2::new(ui.available_width(), ui.available_height().max(118.0));
        let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(
            rect,
            CornerRadius::same(pal.tokens().radius_md),
            pal.plot_bg,
        );
        p.rect_stroke(
            rect,
            CornerRadius::same(pal.tokens().radius_md),
            Stroke::new(pal.tokens().stroke_normal, pal.border),
            egui::StrokeKind::Inside,
        );
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            lang.t(
                "Solve a case to inspect single-source XY profiles",
                "برای مشاهده نمودارهای تحلیلی XY ابتدا یک کیس را حل کنید",
            ),
            egui::FontId::proportional(12.5),
            pal.text_secondary,
        );
        return;
    };

    let ov_id = egui::Id::new("ok_tmr_overlay_kind");
    let ov_kind = ui
        .ctx()
        .data(|d| d.get_temp::<TmrOverlayKind>(ov_id).unwrap_or_default());
    let overlay = load_tmr_overlay_dataset(ov_kind);

    let sim_lbl = format!("OK-CFD (n={})", curve.points.len());
    let mut series = vec![MultiChartSeries {
        id: curve.id,
        label: &sim_lbl,
        color: pal.series_xy,
        points: &curve.points,
        scatter_only: false,
    }];
    let ov_lbl;
    if let Some(ov) = &overlay {
        ov_lbl = format!("NASA TMR Raw ({}, n={})", ov.source_file, ov.points.len());
        series.push(MultiChartSeries {
            id: "tmr_raw_overlay",
            label: &ov_lbl,
            color: Color32::from_rgb(239, 68, 68),
            points: &ov.points,
            scatter_only: true,
        });
    }
    let title = lang.t(curve.title_en, curve.title_fa);
    draw_multi_xy_canvas(ui, pal, &title, curve.x_label, curve.y_label, &series);
}
