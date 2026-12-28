//! Interactive CAD/CFD viewport panel wrapping `ViewTransform`, mouse wheel cursor-anchored zoom,
//! middle/`Shift`/right-drag pan, `F`/double-click `Fit View`, live cell Probe tooltip, and
//! direct boundary picking with highlight.

use egui::{
    Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions,
    Vec2,
};

use crate::i18n::Lang;
use crate::ui::theme::{icon_label_button, IconKind, Palette};
use crate::viewport::{
    build_contour_image_with_bg, paint_boundary_patches, paint_cad_overlay,
    paint_colorbar_themed_ex, paint_mesh_wireframe_transformed, paint_velocity_vectors_transformed,
    pick_boundary_patch, probe_at_world, FieldKind, FieldSnapshot, ProbeSample, ViewTransform,
};

/// Action emitted by the interactive CAD viewport back to `OkGuiApp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewportAction {
    None,
    PickedPatch(String),
}

/// Persistent interactive viewport state stored inside `OkGuiApp`.
pub struct ViewportState {
    pub field_kind: FieldKind,
    pub show_vectors: bool,
    pub show_wireframe: bool,
    pub smooth_contour: bool,
    pub contour_tex: Option<TextureHandle>,
    pub contour_dirty: bool,
    pub contour_vmin: f64,
    pub contour_vmax: f64,
    pub contour_label: &'static str,
    pub transform: ViewTransform,
    pub needs_fit: bool,
    pub last_canvas_size: Vec2,
    pub last_probe: Option<ProbeSample>,
    pub last_cursor_world: Option<(f64, f64)>,
    pub hovered_patch: Option<String>,
    pub selected_patch: Option<String>,
    pub is_preview_only: bool,
    pub last_bg: [u8; 4],
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            field_kind: FieldKind::VelocityMag,
            show_vectors: true,
            show_wireframe: false,
            smooth_contour: true,
            contour_tex: None,
            contour_dirty: false,
            contour_vmin: 0.0,
            contour_vmax: 1.0,
            contour_label: "|u| [m/s]",
            transform: ViewTransform::default(),
            needs_fit: true,
            last_canvas_size: Vec2::ZERO,
            last_probe: None,
            last_cursor_world: None,
            hovered_patch: None,
            selected_patch: None,
            is_preview_only: true,
            last_bg: [0x1F, 0x23, 0x29, 0xFF],
        }
    }
}

impl ViewportState {
    pub fn request_fit(&mut self) {
        self.needs_fit = true;
    }

    pub fn invalidate_texture(&mut self) {
        self.contour_dirty = true;
    }
}

/// Update live cursor world coordinates and cell probe, clearing BOTH whenever the cursor leaves
/// the canvas or physical mesh domain (fixes stuck `x=-0.046` / `y=-2.051` in Status Bar).
pub fn update_cursor_probe(
    vp: &mut ViewportState,
    snap: &FieldSnapshot,
    canvas_rect: Rect,
    dom_rect: Rect,
    hover_pos: Option<Pos2>,
) {
    let Some(pos) = hover_pos else {
        vp.hovered_patch = None;
        vp.last_probe = None;
        vp.last_cursor_world = None;
        return;
    };
    if !canvas_rect.contains(pos) || !dom_rect.contains(pos) {
        vp.hovered_patch = None;
        vp.last_probe = None;
        vp.last_cursor_world = None;
        return;
    }
    let (wx, wy) = vp.transform.screen_to_world(canvas_rect, pos);
    let hover_tol = 8.0 / vp.transform.scale();
    vp.hovered_patch = pick_boundary_patch(&snap.mesh, wx, wy, hover_tol).map(|pk| pk.patch_name);
    match probe_at_world(snap, wx, wy) {
        Some(sample) => {
            vp.last_cursor_world = Some((wx, wy));
            vp.last_probe = Some(sample);
        }
        None => {
            vp.last_cursor_world = None;
            vp.last_probe = None;
        }
    }
}

/// Format the stale-contour banner displayed over a previous snapshot while solving a new case.
#[must_use]
pub fn format_stale_contour_banner(
    lang: Lang,
    prev_case: &str,
    cur_iter: usize,
    max_iters: usize,
) -> String {
    let it_lbl = format!("iter {cur_iter} / {max_iters}");
    lang.t(
        &format!("Previous view ({prev_case}) — solving new case...  {it_lbl}"),
        &format!("نمای قبلی — در حال حل کیس جدید... ({prev_case})  {it_lbl}"),
    )
}

/// Render the interactive CAD/CFD viewport with toolbar, colorbar, live probe, and boundary pick.
#[allow(clippy::too_many_arguments)]
pub fn draw_interactive_viewport(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    vp: &mut ViewportState,
    snapshot: Option<&FieldSnapshot>,
    running: bool,
    cur_iter: usize,
    max_iters: usize,
) -> ViewportAction {
    let mut action = ViewportAction::None;

    // Compact viewport overlay toolbar (field switch, toggles, Fit/Reset, zoom readout)
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(lang.t("CAD/CFD Viewport (wgpu)", "بوم CAD/CFD (wgpu)"))
                .small()
                .strong()
                .color(pal.text_primary),
        );
        if ui
            .selectable_label(vp.field_kind == FieldKind::VelocityMag, "|u|")
            .clicked()
        {
            vp.field_kind = FieldKind::VelocityMag;
            vp.contour_dirty = true;
        }
        if ui
            .selectable_label(vp.field_kind == FieldKind::Pressure, "p")
            .clicked()
        {
            vp.field_kind = FieldKind::Pressure;
            vp.contour_dirty = true;
        }
        let has_t = snapshot.and_then(|s| s.t.as_ref()).is_some();
        if ui
            .add_enabled(
                has_t,
                egui::SelectableLabel::new(vp.field_kind == FieldKind::Temperature, "T"),
            )
            .clicked()
        {
            vp.field_kind = FieldKind::Temperature;
            vp.contour_dirty = true;
        }
        ui.checkbox(&mut vp.show_vectors, lang.t("Vectors", "بردارهای سرعت"));
        ui.checkbox(&mut vp.show_wireframe, lang.t("Mesh", "شبکه مش"));
        if ui
            .checkbox(&mut vp.smooth_contour, lang.t("Smooth", "نرم‌سازی کانتور"))
            .changed()
        {
            vp.contour_dirty = true;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icon_label_button(
                ui,
                IconKind::FitView,
                &lang.t("Reset View", "بازنشانی نما"),
                false,
                snapshot.is_some(),
                pal,
                None,
            )
            .clicked()
            {
                vp.needs_fit = true;
            }
            ui.label(
                RichText::new(format!("{:.0}%", vp.transform.zoom * 100.0))
                    .monospace()
                    .small()
                    .color(pal.text_secondary),
            );
            if vp.is_preview_only && snapshot.is_some() {
                egui::Frame::new()
                    .fill(pal.accent_soft)
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::symmetric(5, 1))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(lang.t("Mesh Preview", "پیش‌نمایش مش"))
                                .small()
                                .color(pal.accent_text),
                        );
                    });
            }
        });
    });

    // Reserve canvas area leaving space for bottom plot panel (show colorbar for quality maps too).
    let show_quality_map = vp.field_kind.is_mesh_quality() && snapshot.is_some();
    let show_contour = snapshot.is_some() && (!vp.is_preview_only || show_quality_map);
    let bar_reserve = if show_contour { 104.0 } else { 16.0 };
    let avail = Vec2::new(
        ui.available_width(),
        (ui.available_height() * 0.65).max(220.0),
    );
    let (outer_rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
    let canvas_rect = Rect::from_min_max(
        outer_rect.min,
        Pos2::new(
            (outer_rect.right() - bar_reserve).max(outer_rect.left() + 80.0),
            outer_rect.bottom(),
        ),
    );

    let bg_arr = [pal.canvas_bg.r(), pal.canvas_bg.g(), pal.canvas_bg.b(), 255];
    let outer_painter = ui.painter_at(outer_rect);
    outer_painter.rect_filled(outer_rect, 4.0, pal.canvas_bg);
    outer_painter.rect_stroke(
        outer_rect,
        4.0,
        Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Inside,
    );

    // Subtle CAD drafting grid behind geometry in light & dark modes.
    paint_subtle_canvas_grid(&outer_painter, canvas_rect, pal);

    let Some(snap) = snapshot else {
        vp.last_probe = None;
        vp.last_cursor_world = None;
        vp.hovered_patch = None;
        outer_painter.text(
            outer_rect.center(),
            egui::Align2::CENTER_CENTER,
            lang.t(
                "Select a preset or Geometry Builder, then click Start Solve",
                "یک پریست یا سازنده هندسه انتخاب کرده و شروع حل را بزنید",
            ),
            egui::FontId::proportional(14.0),
            pal.text_secondary,
        );
        return action;
    };

    // Fit domain automatically on new snapshot or explicit Reset / F / double-click.
    let fit_shortcut = !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::F));
    if vp.needs_fit || resp.double_clicked() || fit_shortcut {
        vp.transform = ViewTransform::fit_domain(
            canvas_rect,
            snap.x_min,
            snap.x_max,
            snap.y_min,
            snap.y_max,
            0.06,
        );
        vp.needs_fit = false;
        vp.last_canvas_size = canvas_rect.size();
    } else if (canvas_rect.size() - vp.last_canvas_size).length() > 1.0 {
        vp.transform.refit_base_preserve_zoom(
            canvas_rect,
            snap.x_min,
            snap.x_max,
            snap.y_min,
            snap.y_max,
            0.06,
        );
        vp.last_canvas_size = canvas_rect.size();
    }

    // Handle cursor-anchored scroll zoom & pan (`Middle`, `Secondary`, or `Shift+Primary` drag).
    if resp.hovered() {
        let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            if let Some(pos) = resp.hover_pos() {
                let factor = (f64::from(scroll_y) * 0.0025).exp().clamp(0.5, 2.0);
                vp.transform.zoom_at(canvas_rect, pos, factor);
            }
        }
    }
    let shift_held = ctx.input(|i| i.modifiers.shift);
    let mid_drag = resp.dragged_by(egui::PointerButton::Middle);
    let right_drag = resp.dragged_by(egui::PointerButton::Secondary);
    let shift_left_drag = shift_held && resp.dragged_by(egui::PointerButton::Primary);
    if mid_drag || right_drag || shift_left_drag {
        vp.transform.pan_by(resp.drag_delta());
    }

    let dom_rect = vp.transform.domain_screen_rect(
        canvas_rect,
        snap.x_min,
        snap.x_max,
        snap.y_min,
        snap.y_max,
    );

    // Hover probe & boundary hover highlight (clears coordinates when leaving domain)
    update_cursor_probe(vp, snap, canvas_rect, dom_rect, resp.hover_pos());

    // Direct boundary picking on primary click (ignoring Shift-drag pan gestures)
    if resp.clicked_by(egui::PointerButton::Primary) && !shift_held {
        if let Some(pos) = resp.interact_pointer_pos() {
            if canvas_rect.contains(pos) {
                let (wx, wy) = vp.transform.screen_to_world(canvas_rect, pos);
                let pick_tol = 10.0 / vp.transform.scale();
                if let Some(pick) = pick_boundary_patch(&snap.mesh, wx, wy, pick_tol) {
                    vp.selected_patch = Some(pick.patch_name.clone());
                    action = ViewportAction::PickedPatch(pick.patch_name);
                }
            }
        }
    }

    // Clipped CAD canvas painter
    let painter = ui.painter_at(canvas_rect);

    // Draw GPU contour texture for solved fields OR mesh-quality heatmaps (even in preview mode).
    if show_contour {
        if vp.contour_dirty || vp.contour_tex.is_none() || vp.last_bg != bg_arr {
            let (img, vmin, vmax, lbl) =
                build_contour_image_with_bg(snap, vp.field_kind, 512, 256, bg_arr);
            vp.contour_vmin = vmin;
            vp.contour_vmax = vmax;
            vp.contour_label = lbl;
            vp.last_bg = bg_arr;
            let opts = if vp.smooth_contour {
                TextureOptions::LINEAR
            } else {
                TextureOptions::NEAREST
            };
            vp.contour_tex = Some(ctx.load_texture("contour_gpu", img, opts));
            vp.contour_dirty = false;
        }
        if let Some(tex) = &vp.contour_tex {
            painter.image(
                tex.id(),
                dom_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    if vp.show_wireframe || vp.is_preview_only {
        paint_mesh_wireframe_transformed(&painter, canvas_rect, &vp.transform, snap, pal.wireframe);
    }

    paint_boundary_patches(
        &painter,
        canvas_rect,
        &vp.transform,
        &snap.mesh,
        vp.selected_patch.as_deref(),
        vp.hovered_patch.as_deref(),
        vp.is_preview_only || vp.show_wireframe,
        pal,
    );

    if !vp.is_preview_only && vp.show_vectors {
        paint_velocity_vectors_transformed(
            &painter,
            canvas_rect,
            &vp.transform,
            snap,
            pal.vector_arrow,
        );
    }

    // Corner CAD triad (X/Y) & scale ruler
    paint_cad_overlay(&painter, canvas_rect, &vp.transform, pal);

    // Compact live Probe tooltip next to cursor (only when hovering solved cell)
    if !vp.is_preview_only {
        if let (Some(pos), Some(pr)) = (resp.hover_pos(), vp.last_probe) {
            if canvas_rect.contains(pos) {
                let t_line = pr.t.map_or_else(String::new, |t| format!("\nT = {t:.2} K"));
                let tip = format!(
                    "x={:.3}, y={:.3} m\n|u|={:.3}  (u={:.3}, v={:.3})\np={:.3e} Pa{t_line}",
                    pr.cell_x, pr.cell_y, pr.u_mag, pr.u, pr.v, pr.p
                );
                let font = egui::FontId::monospace(10.0);
                let galley = painter.layout_no_wrap(tip, font, pal.text_primary);
                let pad = Vec2::new(6.0, 4.0);
                let tsz = galley.size() + pad * 2.0;
                let mut tx = pos.x + 14.0;
                let mut ty = pos.y + 14.0;
                if tx + tsz.x > canvas_rect.right() - 4.0 {
                    tx = pos.x - tsz.x - 10.0;
                }
                if ty + tsz.y > canvas_rect.bottom() - 4.0 {
                    ty = pos.y - tsz.y - 10.0;
                }
                let tr = Rect::from_min_size(Pos2::new(tx, ty), tsz);
                painter.rect_filled(tr, 3.0, pal.tooltip_bg);
                painter.rect_stroke(
                    tr,
                    3.0,
                    Stroke::new(1.0_f32, pal.border),
                    egui::StrokeKind::Inside,
                );
                painter.galley(tr.min + pad, galley, pal.text_primary);
            }
        }
    }

    // Colorbar on right margin when displaying solved contour fields or mesh quality heatmap
    if show_contour {
        let bar_rect = Rect::from_min_size(
            Pos2::new(outer_rect.right() - 94.0, outer_rect.top() + 26.0),
            Vec2::new(16.0, (outer_rect.height() - 42.0).max(60.0)),
        );
        paint_colorbar_themed_ex(
            &outer_painter,
            bar_rect,
            vp.contour_vmin,
            vp.contour_vmax,
            vp.contour_label,
            pal,
            show_quality_map,
        );
    }

    // Stale-contour progress banner while solving a new run
    if running {
        let banner_text =
            format_stale_contour_banner(lang, snap.case_label.as_str(), cur_iter, max_iters);
        let galley =
            painter.layout_no_wrap(banner_text, egui::FontId::proportional(12.5), pal.warning);
        let pad = Vec2::new(12.0, 5.0);
        let bsize = galley.size() + pad * 2.0;
        let brect = Rect::from_center_size(
            Pos2::new(
                canvas_rect.center().x,
                canvas_rect.top() + 8.0 + bsize.y * 0.5,
            ),
            bsize,
        );
        painter.rect_filled(brect, 4.0, pal.tooltip_bg);
        painter.rect_stroke(
            brect,
            4.0,
            Stroke::new(1.0_f32, pal.warning),
            egui::StrokeKind::Inside,
        );
        painter.galley(brect.min + pad, galley, pal.warning);
    }

    action
}

fn paint_subtle_canvas_grid(painter: &egui::Painter, rect: Rect, pal: &Palette) {
    let col = if pal.mode.is_dark() {
        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 9)
    } else {
        egui::Color32::from_rgba_unmultiplied(30, 41, 59, 14)
    };
    let step = 36.0_f32;
    let stroke = Stroke::new(0.6_f32, col);
    let mut x = rect.left() + step;
    while x < rect.right() {
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
            stroke,
        );
        x += step;
    }
    let mut y = rect.top() + step;
    while y < rect.bottom() {
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            stroke,
        );
        y += step;
    }
}
