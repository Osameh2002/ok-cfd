//! Interactive CAD/CFD viewport panel wrapping `ViewTransform`, mouse wheel cursor-anchored zoom,
//! middle/`Shift`/right-drag pan, `F`/double-click `Fit View`, live cell Probe tooltip, and
//! direct boundary picking with highlight.

use egui::{
    Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, TextureHandle, TextureOptions,
    Vec2,
};

use crate::colormaps::{ColormapKind, ScalarRangeLock};
use crate::i18n::Lang;
use crate::postproc::{
    cutline_to_xy_curves, paint_cut_line, paint_streamlines, sample_cut_line, trace_streamlines,
    write_cutline_csv, write_cutline_html, ContourStyle, CutLinePreset, CutLineResult, CutLineSpec,
};
use crate::smooth_contour::{
    build_smooth_contour_image, paint_isoline_labels, paint_velocity_vectors_styled, IsolineLevel,
    VectorScaleMode,
};
use crate::ui::theme::{icon_label_button, IconKind, Palette};
use crate::viewport::{
    paint_boundary_patches, paint_cad_overlay, paint_colorbar_with_cmap,
    paint_mesh_wireframe_transformed, pick_boundary_patch, probe_at_world, FieldKind,
    FieldSnapshot, ProbeSample, ViewTransform,
};
use ok_io::{write_png_rgba, ReportLang, XyCurve};

/// Logical Persian labels rendered in the interactive viewport toolbar (single-pass tested).
#[must_use]
pub fn viewport_panel_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "ذخیره تصویر PNG",
        "پالت رنگی",
        "ایزوکانتور",
        "قفل بازه",
        "مقیاس بردار",
    ]
}

/// Action emitted by the interactive CAD viewport back to `OkGuiApp`.
#[derive(Debug, Clone, PartialEq)]
pub enum ViewportAction {
    None,
    PickedPatch(String),
    CutLineCurves(Vec<XyCurve>),
}

/// Persistent interactive viewport state stored inside `OkGuiApp`.
pub struct ViewportState {
    pub field_kind: FieldKind,
    pub show_vectors: bool,
    pub show_streamlines: bool,
    pub show_wireframe: bool,
    pub smooth_contour: bool,
    pub contour_style: ContourStyle,
    pub colormap: ColormapKind,
    pub vector_mode: VectorScaleMode,
    pub range_lock: ScalarRangeLock,
    pub show_isolines: bool,
    pub cached_isolines: Vec<IsolineLevel>,
    pub png_export_status: String,
    pub contour_tex: Option<TextureHandle>,
    pub contour_dirty: bool,
    pub streamlines_dirty: bool,
    pub cached_streamlines: Vec<Vec<(f64, f64)>>,
    pub cut_line_open: bool,
    pub cut_line: CutLineSpec,
    pub cut_line_result: Option<CutLineResult>,
    pub cut_line_status: String,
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
            show_streamlines: false,
            show_wireframe: false,
            smooth_contour: true,
            contour_style: ContourStyle::Smooth,
            colormap: ColormapKind::Turbo,
            vector_mode: VectorScaleMode::Scaled,
            range_lock: ScalarRangeLock::default(),
            show_isolines: false,
            cached_isolines: Vec::new(),
            png_export_status: String::new(),
            contour_tex: None,
            contour_dirty: false,
            streamlines_dirty: true,
            cached_streamlines: Vec::new(),
            cut_line_open: false,
            cut_line: CutLineSpec::default(),
            cut_line_result: None,
            cut_line_status: String::new(),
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
        self.streamlines_dirty = true;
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
    let tok = pal.tokens();
    let mut action = ViewportAction::None;

    // Record the exact central workspace bounds so the full-canvas Landing Page covers it seamlessly
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("ok_central_canvas_rect"), ui.max_rect()));

    // Structured 2-row framed viewport toolbar (eliminates `Mesh Preview` vs `100%` overlap!)
    egui::Frame::new()
        .fill(tok.panel_header_bg)
        .stroke(Stroke::new(tok.stroke_hairline, tok.divider))
        .corner_radius(CornerRadius::same(tok.radius_md))
        .inner_margin(Margin::symmetric(8, 5))
        .show(ui, |ui| {
            // Row 1 (single non-wrapping horizontal row): Left = Field selector & PNG export | Right = Reset + Zoom% + Mesh Preview badge
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.label(
                    RichText::new(lang.t("Field:", "میدان:"))
                        .size(tok.font_caption)
                        .strong()
                        .color(pal.text_secondary),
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
                if ui
                    .selectable_label(vp.field_kind == FieldKind::VorticityZ, "ω_z")
                    .on_hover_text(lang.t("Vorticity ω_z [1/s]", "چرخندگی ω_z [1/s]"))
                    .clicked()
                {
                    vp.field_kind = FieldKind::VorticityZ;
                    vp.contour_dirty = true;
                }
                if ui
                    .selectable_label(vp.field_kind == FieldKind::DynamicPressure, "q")
                    .on_hover_text(lang.t("Dynamic Pressure q [Pa]", "فشار دینامیکی q [Pa]"))
                    .clicked()
                {
                    vp.field_kind = FieldKind::DynamicPressure;
                    vp.contour_dirty = true;
                }

                ui.separator();

                if ui
                    .add_enabled(
                        snapshot.is_some() && !vp.is_preview_only,
                        egui::Button::new(
                            RichText::new(lang.t("Save PNG", "ذخیره تصویر PNG"))
                                .size(tok.font_caption),
                        ),
                    )
                    .clicked()
                {
                    if let Some(snap) = snapshot {
                        let bg = [pal.canvas_bg.r(), pal.canvas_bg.g(), pal.canvas_bg.b(), 255];
                        let (img, _, _, _, _) = build_smooth_contour_image(
                            snap,
                            vp.field_kind,
                            1280,
                            720,
                            bg,
                            vp.contour_style,
                            vp.colormap,
                            vp.range_lock,
                        );
                        let mut raw_rgba = Vec::with_capacity(img.pixels.len() * 4);
                        for px in &img.pixels {
                            raw_rgba.extend_from_slice(&px.to_array());
                        }
                        let out_p =
                            std::path::PathBuf::from("ok-cfd-workspace/viewport_export.png");
                        vp.png_export_status = match write_png_rgba(1280, 720, &raw_rgba, &out_p) {
                            Ok(()) => format!("PNG: {}", out_p.display()),
                            Err(e) => format!("PNG err: {e}"),
                        };
                    }
                }
                if !vp.png_export_status.is_empty() {
                    ui.label(
                        RichText::new(&vp.png_export_status)
                            .size(tok.font_caption)
                            .color(pal.accent_text),
                    );
                }

                // Right-aligned status cluster inside non-wrapping row (guaranteed ZERO overlap!)
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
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
                    let zoom_resp = ui.label(
                        RichText::new(format!("{:.0}%", vp.transform.zoom * 100.0))
                            .monospace()
                            .size(tok.font_mono)
                            .color(pal.text_secondary),
                    );
                    ctx.data_mut(|d| {
                        d.insert_temp(egui::Id::new("ok_vp_rect_zoom_pct"), zoom_resp.rect);
                    });
                    if vp.is_preview_only && snapshot.is_some() {
                        let preview_resp = egui::Frame::new()
                            .fill(pal.accent_soft)
                            .stroke(Stroke::new(tok.stroke_hairline, pal.accent))
                            .corner_radius(CornerRadius::same(tok.radius_sm))
                            .inner_margin(Margin::symmetric(7, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(lang.t("Mesh Preview", "پیش‌نمایش مش"))
                                        .size(tok.font_caption)
                                        .strong()
                                        .color(pal.accent_text),
                                );
                            })
                            .response;
                        ctx.data_mut(|d| {
                            d.insert_temp(
                                egui::Id::new("ok_vp_rect_mesh_preview"),
                                preview_resp.rect,
                            );
                        });
                    }
                });
            });

            ui.add_space(3.0);

            // Row 2 (strictly left-to-right wrapping display options — no right-to-left collision!)
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 3.0);
                ui.checkbox(&mut vp.show_vectors, lang.t("Vectors", "بردارهای سرعت"));
                if vp.show_vectors {
                    egui::ComboBox::from_id_salt("vec_mode_cb")
                        .selected_text(lang.t(vp.vector_mode.label_en(), vp.vector_mode.label_fa()))
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            for vm in VectorScaleMode::ALL {
                                ui.selectable_value(
                                    &mut vp.vector_mode,
                                    vm,
                                    lang.t(vm.label_en(), vm.label_fa()),
                                );
                            }
                        });
                }
                if ui
                    .checkbox(
                        &mut vp.show_streamlines,
                        lang.t("Streamlines", "خطوط جریان"),
                    )
                    .changed()
                    && vp.show_streamlines
                {
                    vp.streamlines_dirty = true;
                }
                ui.checkbox(&mut vp.show_wireframe, lang.t("Mesh", "شبکه مش"));
                let band_lbl = match vp.contour_style {
                    ContourStyle::Smooth => lang.t("Smooth", "پیوسته"),
                    ContourStyle::Bands(n) => format!("{n} {}", lang.t("Bands", "باند")),
                };
                egui::ComboBox::from_id_salt("contour_style_cb")
                    .selected_text(band_lbl)
                    .width(82.0)
                    .show_ui(ui, |ui| {
                        for (st, lbl) in [
                            (ContourStyle::Smooth, lang.t("Smooth", "پیوسته")),
                            (ContourStyle::Bands(8), "8 Bands".to_owned()),
                            (ContourStyle::Bands(12), "12 Bands".to_owned()),
                            (ContourStyle::Bands(16), "16 Bands".to_owned()),
                        ] {
                            if ui
                                .selectable_value(&mut vp.contour_style, st, lbl)
                                .changed()
                            {
                                vp.smooth_contour = st.is_smooth();
                                vp.contour_dirty = true;
                            }
                        }
                    });
                egui::ComboBox::from_id_salt("colormap_cb")
                    .selected_text(lang.t(vp.colormap.label_en(), vp.colormap.label_fa()))
                    .width(86.0)
                    .show_ui(ui, |ui| {
                        for cm in ColormapKind::ALL {
                            if ui
                                .selectable_value(
                                    &mut vp.colormap,
                                    cm,
                                    lang.t(cm.label_en(), cm.label_fa()),
                                )
                                .changed()
                            {
                                vp.contour_dirty = true;
                            }
                        }
                    });
                ui.checkbox(&mut vp.show_isolines, lang.t("Isolines", "ایزوکانتور"));
                if ui
                    .checkbox(&mut vp.range_lock.enabled, lang.t("Lock Range", "قفل بازه"))
                    .changed()
                {
                    if vp.range_lock.enabled && vp.range_lock.max_val <= vp.range_lock.min_val {
                        vp.range_lock.min_val = vp.contour_vmin;
                        vp.range_lock.max_val = vp.contour_vmax;
                    }
                    vp.contour_dirty = true;
                }
                if vp.range_lock.enabled {
                    let mut ch = false;
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut vp.range_lock.min_val)
                                .prefix("min=")
                                .speed(0.01),
                        )
                        .changed();
                    ch |= ui
                        .add(
                            egui::DragValue::new(&mut vp.range_lock.max_val)
                                .prefix("max=")
                                .speed(0.01),
                        )
                        .changed();
                    if ch {
                        vp.contour_dirty = true;
                    }
                }
                ui.toggle_value(&mut vp.cut_line_open, lang.t("Cut-Line", "برش خطی"));
            });
        });

    // Optional compact Cut-Line / Rake bar directly below viewport toolbar.
    if vp.cut_line_open {
        if let Some(snap) = snapshot {
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button(lang.t("H-Center", "خط مرکزی افقی"))
                    .clicked()
                {
                    vp.cut_line
                        .apply_preset(CutLinePreset::HorizontalCenter, snap);
                }
                if ui
                    .small_button(lang.t("V-Center", "خط مرکزی عمودی"))
                    .clicked()
                {
                    vp.cut_line
                        .apply_preset(CutLinePreset::VerticalCenter, snap);
                }
                if ui.small_button(lang.t("x/H=3", "پشت پله x/H=3")).clicked() {
                    vp.cut_line.apply_preset(CutLinePreset::BehindStepXH3, snap);
                }
                ui.add(
                    egui::DragValue::new(&mut vp.cut_line.x1)
                        .prefix("x1=")
                        .speed(0.01),
                );
                ui.add(
                    egui::DragValue::new(&mut vp.cut_line.y1)
                        .prefix("y1=")
                        .speed(0.01),
                );
                ui.add(
                    egui::DragValue::new(&mut vp.cut_line.x2)
                        .prefix("x2=")
                        .speed(0.01),
                );
                ui.add(
                    egui::DragValue::new(&mut vp.cut_line.y2)
                        .prefix("y2=")
                        .speed(0.01),
                );
                ui.add(
                    egui::DragValue::new(&mut vp.cut_line.n_samples)
                        .prefix("N=")
                        .range(10..=200),
                );
                if ui.button(lang.t("Sample", "نمونه‌برداری")).clicked() && !vp.is_preview_only
                {
                    vp.cut_line.active = true;
                    let res = sample_cut_line(snap, &vp.cut_line, snap.rho);
                    let curves = cutline_to_xy_curves(&res);
                    vp.cut_line_status = format!("{} pts", res.samples.len());
                    vp.cut_line_result = Some(res);
                    if !curves.is_empty() {
                        action = ViewportAction::CutLineCurves(curves);
                    }
                }
                if ui
                    .button(lang.t("Cut-Line CSV", "خروجی Cut-Line CSV"))
                    .clicked()
                {
                    if let Some(res) = &vp.cut_line_result {
                        let out = std::path::PathBuf::from("ok-cfd-workspace/cutline_profile.csv");
                        vp.cut_line_status = match write_cutline_csv(res, &out) {
                            Ok(p) => format!("CSV: {}", p.display()),
                            Err(e) => e.to_string(),
                        };
                    }
                }
                if ui
                    .button(lang.t("Cut-Line HTML", "گزارش HTML برش"))
                    .clicked()
                {
                    if let Some(res) = &vp.cut_line_result {
                        let rlang = match lang {
                            Lang::En => ReportLang::En,
                            Lang::Fa => ReportLang::Fa,
                        };
                        let out = std::path::PathBuf::from("ok-cfd-workspace/cutline_report.html");
                        vp.cut_line_status = match write_cutline_html(res, rlang, &out) {
                            Ok(p) => format!("HTML: {}", p.display()),
                            Err(e) => e.to_string(),
                        };
                    }
                }
                if !vp.cut_line_status.is_empty() {
                    ui.label(
                        RichText::new(&vp.cut_line_status)
                            .small()
                            .color(pal.accent_text),
                    );
                }
            });
        }
    }

    // Reserve canvas area leaving generous margin for floating Colorbar card on the right
    let show_quality_map = vp.field_kind.is_mesh_quality() && snapshot.is_some();
    let show_contour = snapshot.is_some() && (!vp.is_preview_only || show_quality_map);
    let bar_reserve = if show_contour { 122.0 } else { 16.0 };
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
            let (img, vmin, vmax, lbl, isolines) = build_smooth_contour_image(
                snap,
                vp.field_kind,
                512,
                256,
                bg_arr,
                vp.contour_style,
                vp.colormap,
                vp.range_lock,
            );
            vp.contour_vmin = vmin;
            vp.contour_vmax = vmax;
            vp.contour_label = lbl;
            vp.cached_isolines = isolines;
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
        if vp.show_isolines && !vp.cached_isolines.is_empty() {
            paint_isoline_labels(
                &painter,
                canvas_rect,
                &vp.transform,
                &vp.cached_isolines,
                pal.mode.is_dark(),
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
        paint_velocity_vectors_styled(
            &painter,
            canvas_rect,
            &vp.transform,
            snap,
            pal.vector_arrow,
            vp.vector_mode,
            vp.colormap,
        );
    }

    if !vp.is_preview_only && vp.show_streamlines {
        if vp.streamlines_dirty || vp.cached_streamlines.is_empty() {
            vp.cached_streamlines = trace_streamlines(snap, 32);
            vp.streamlines_dirty = false;
        }
        paint_streamlines(
            &painter,
            canvas_rect,
            &vp.transform,
            &vp.cached_streamlines,
            pal,
        );
    }

    paint_cut_line(&painter, canvas_rect, &vp.transform, &vp.cut_line, pal);

    // Corner CAD triad (X/Y) & scale ruler
    paint_cad_overlay(&painter, canvas_rect, &vp.transform, pal);

    // Compact live Probe tooltip next to cursor (only when hovering solved cell)
    if !vp.is_preview_only {
        if let (Some(pos), Some(pr)) = (resp.hover_pos(), vp.last_probe) {
            if canvas_rect.contains(pos) {
                let t_line = pr.t.map_or_else(String::new, |t| format!("\nT = {t:.2} K"));
                let tip = format!(
                    "x={:.3}, y={:.3} m\n|u|={:.3}  (u={:.3}, v={:.3})\np={:.3e} Pa  q={:.3e} Pa\nω_z={:.3e} 1/s{t_line}",
                    pr.cell_x, pr.cell_y, pr.u_mag, pr.u, pr.v, pr.p, pr.q_dyn, pr.omega_z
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

    // Floating Colorbar card on right margin with comfortable padding from right edge
    if show_contour {
        let bar_rect = Rect::from_min_size(
            Pos2::new(outer_rect.right() - 108.0, outer_rect.top() + 34.0),
            Vec2::new(14.0, (outer_rect.height() - 56.0).max(64.0)),
        );
        paint_colorbar_with_cmap(
            &outer_painter,
            bar_rect,
            vp.contour_vmin,
            vp.contour_vmax,
            vp.contour_label,
            pal,
            show_quality_map,
            vp.colormap,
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
