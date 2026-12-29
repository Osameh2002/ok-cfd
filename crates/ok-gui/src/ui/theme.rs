//! Dual engineering color themes (`CAD Dark` / `Engineering Light`), WCAG contrast utilities,
//! and button/status-glyph helpers. Vector icons live in [`crate::ui::icons`] and are re-exported
//! here for 100% compatibility with existing callers.

use egui::{Color32, CornerRadius, Margin, Painter, Pos2, Rect, Stroke, Vec2};

use crate::i18n::Lang;

pub use crate::ui::icons::{
    paint_icon, paint_icon_mono, paint_icon_themed, paint_ok_brand_logo, IconFamily, IconKind,
};

/// Active UI theme inspired by AutoCAD (`CadDark`) and SolidWorks (`EngineeringLight`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeMode {
    #[default]
    CadDark,
    EngineeringLight,
}

impl ThemeMode {
    pub fn toggle(&mut self) {
        *self = match self {
            Self::CadDark => Self::EngineeringLight,
            Self::EngineeringLight => Self::CadDark,
        };
    }

    #[must_use]
    pub const fn is_dark(self) -> bool {
        matches!(self, Self::CadDark)
    }

    #[must_use]
    pub fn label(self, lang: Lang) -> String {
        match self {
            Self::CadDark => lang.t("CAD Dark", "تم تیره (CAD)"),
            Self::EngineeringLight => lang.t("Light", "تم روشن (Solid)"),
        }
    }

    /// Tooltip/button copy indicating the theme you will switch to on click.
    #[must_use]
    pub fn toggle_tooltip(self, lang: Lang) -> String {
        match self {
            Self::CadDark => lang.t(
                "Switch to Engineering Light theme",
                "تغییر به تم روشن مهندسی",
            ),
            Self::EngineeringLight => lang.t("Switch to CAD Dark theme", "تغییر به تم تیره مهندسی"),
        }
    }
}

/// Unified Design System tokens shared across ribbons, trees, task pages, charts, and modals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DesignTokens {
    pub radius_sm: u8,
    pub radius_md: u8,
    pub radius_lg: u8,
    pub stroke_hairline: f32,
    pub stroke_normal: f32,
    pub stroke_emphasis: f32,
    pub space_xs: f32,
    pub space_sm: f32,
    pub space_md: f32,
    pub space_lg: f32,
    pub font_title: f32,
    pub font_section: f32,
    pub font_body: f32,
    pub font_mono: f32,
    pub font_caption: f32,
    pub surface_elevated: Color32,
    pub panel_header_bg: Color32,
    pub shadow_soft: Color32,
    pub divider: Color32,
}

/// Complete semantic palette for one engineering theme.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub mode: ThemeMode,
    pub canvas_bg: Color32,
    pub panel_bg: Color32,
    pub ribbon_bg: Color32,
    pub card_bg: Color32,
    pub status_bar_bg: Color32,
    pub border: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub accent: Color32,
    pub accent_cyan: Color32,
    pub accent_soft: Color32,
    pub accent_text: Color32,
    pub success: Color32,
    pub warning: Color32,
    pub danger: Color32,
    pub muted: Color32,
    pub plot_bg: Color32,
    pub plot_grid: Color32,
    pub plot_axis: Color32,
    pub series_u: Color32,
    pub series_v: Color32,
    pub series_p: Color32,
    pub series_mass: Color32,
    pub series_xy: Color32,
    pub wireframe: Color32,
    pub vector_arrow: Color32,
    pub colorbar_text: Color32,
    pub tooltip_bg: Color32,
    pub badge_ok_bg: Color32,
    pub badge_verif_bg: Color32,
    pub badge_warn_bg: Color32,
    pub badge_neutral_bg: Color32,
    pub badge_danger_bg: Color32,
}

impl Palette {
    /// Unified structural & typography tokens harmonized with this theme's contrast hierarchy.
    #[must_use]
    pub const fn tokens(&self) -> DesignTokens {
        match self.mode {
            ThemeMode::CadDark => DesignTokens {
                radius_sm: 4,
                radius_md: 7,
                radius_lg: 12,
                stroke_hairline: 0.85,
                stroke_normal: 1.0,
                stroke_emphasis: 1.5,
                space_xs: 4.0,
                space_sm: 8.0,
                space_md: 12.0,
                space_lg: 18.0,
                font_title: 15.5,
                font_section: 12.5,
                font_body: 11.8,
                font_mono: 10.5,
                font_caption: 10.0,
                surface_elevated: Color32::from_rgb(0x1E, 0x26, 0x36),
                panel_header_bg: Color32::from_rgb(0x1A, 0x21, 0x30),
                shadow_soft: Color32::from_rgba_premultiplied(0x05, 0x08, 0x10, 0xA8),
                divider: Color32::from_rgb(0x28, 0x32, 0x45),
            },
            ThemeMode::EngineeringLight => DesignTokens {
                radius_sm: 4,
                radius_md: 7,
                radius_lg: 12,
                stroke_hairline: 0.85,
                stroke_normal: 1.0,
                stroke_emphasis: 1.5,
                space_xs: 4.0,
                space_sm: 8.0,
                space_md: 12.0,
                space_lg: 18.0,
                font_title: 15.5,
                font_section: 12.5,
                font_body: 11.8,
                font_mono: 10.5,
                font_caption: 10.0,
                surface_elevated: Color32::from_rgb(0xFF, 0xFF, 0xFF),
                panel_header_bg: Color32::from_rgb(0xE2, 0xE9, 0xF3),
                shadow_soft: Color32::from_rgba_premultiplied(0x0F, 0x17, 0x2A, 0x20),
                divider: Color32::from_rgb(0xCC, 0xD6, 0xE3),
            },
        }
    }

    #[must_use]
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::CadDark => Self {
                mode,
                canvas_bg: Color32::from_rgb(0x0F, 0x14, 0x1E), // Deep calm slate-navy viewport
                panel_bg: Color32::from_rgb(0x16, 0x1C, 0x28),  // Layered charcoal-navy sidebar
                ribbon_bg: Color32::from_rgb(0x13, 0x19, 0x24), // Sleek header surface
                card_bg: Color32::from_rgb(0x1B, 0x22, 0x31),   // Distinct elevated card
                status_bar_bg: Color32::from_rgb(0x0D, 0x12, 0x1B),
                border: Color32::from_rgb(0x2B, 0x35, 0x48), // Subtle 1px engineering hairlines
                text_primary: Color32::from_rgb(0xF0, 0xF4, 0xFA), // > 13:1 WCAG contrast
                text_secondary: Color32::from_rgb(0x9E, 0xAE, 0xC4),
                accent: Color32::from_rgb(0x38, 0x98, 0xFF),
                accent_cyan: Color32::from_rgb(0x22, 0xD3, 0xEE),
                accent_soft: Color32::from_rgba_premultiplied(0x12, 0x2A, 0x4A, 0xFF),
                accent_text: Color32::from_rgb(0x7D, 0xD3, 0xFC),
                success: Color32::from_rgb(0x34, 0xD3, 0x99),
                warning: Color32::from_rgb(0xFB, 0xBF, 0x24),
                danger: Color32::from_rgb(0xF8, 0x71, 0x71),
                muted: Color32::from_rgb(0x7A, 0x89, 0x9F),
                plot_bg: Color32::from_rgb(0x0D, 0x12, 0x1C),
                plot_grid: Color32::from_rgb(0x20, 0x29, 0x3A),
                plot_axis: Color32::from_rgb(0x52, 0x62, 0x7A),
                series_u: Color32::from_rgb(0x60, 0xA5, 0xFA),
                series_v: Color32::from_rgb(0x4A, 0xDE, 0x80),
                series_p: Color32::from_rgb(0xFB, 0xBF, 0x24),
                series_mass: Color32::from_rgb(0xFB, 0x71, 0x85),
                series_xy: Color32::from_rgb(0x22, 0xD3, 0xEE),
                wireframe: Color32::from_rgba_unmultiplied(214, 226, 242, 108),
                vector_arrow: Color32::from_rgba_unmultiplied(245, 249, 255, 225),
                colorbar_text: Color32::from_rgb(0xE8, 0xEE, 0xF7),
                tooltip_bg: Color32::from_rgba_unmultiplied(13, 18, 28, 244),
                badge_ok_bg: Color32::from_rgb(0x14, 0x6C, 0x43),
                badge_verif_bg: Color32::from_rgb(0x0E, 0x5B, 0x96),
                badge_warn_bg: Color32::from_rgb(0x8A, 0x58, 0x12),
                badge_neutral_bg: Color32::from_rgb(0x36, 0x41, 0x54),
                badge_danger_bg: Color32::from_rgb(0x99, 0x26, 0x26),
            },
            ThemeMode::EngineeringLight => Self {
                mode,
                canvas_bg: Color32::from_rgb(0xF3, 0xF6, 0xFA), // Soft blueprint-paper backdrop
                panel_bg: Color32::from_rgb(0xE9, 0xEF, 0xF7),  // Calm light slate sidebar
                ribbon_bg: Color32::from_rgb(0xFB, 0xFD, 0xFF), // Clean airy header
                card_bg: Color32::from_rgb(0xFF, 0xFF, 0xFF),   // Crisp pure elevated card
                status_bar_bg: Color32::from_rgb(0xDF, 0xE7, 0xF1),
                border: Color32::from_rgb(0xC5, 0xD0, 0xDF),
                text_primary: Color32::from_rgb(0x11, 0x18, 0x27), // > 14:1 WCAG contrast
                text_secondary: Color32::from_rgb(0x47, 0x55, 0x69),
                accent: Color32::from_rgb(0x0B, 0x63, 0xCE),
                accent_cyan: Color32::from_rgb(0x02, 0x84, 0xC7),
                accent_soft: Color32::from_rgb(0xDB, 0xEA, 0xFE),
                accent_text: Color32::from_rgb(0x0A, 0x4A, 0x9E),
                success: Color32::from_rgb(0x15, 0x80, 0x3D),
                warning: Color32::from_rgb(0xB4, 0x53, 0x09),
                danger: Color32::from_rgb(0xB9, 0x1C, 0x1C),
                muted: Color32::from_rgb(0x64, 0x74, 0x8B),
                plot_bg: Color32::from_rgb(0xFF, 0xFF, 0xFF),
                plot_grid: Color32::from_rgb(0xE4, 0xEA, 0xF2),
                plot_axis: Color32::from_rgb(0x64, 0x74, 0x8B),
                series_u: Color32::from_rgb(0x0B, 0x63, 0xCE),
                series_v: Color32::from_rgb(0x15, 0x80, 0x3D),
                series_p: Color32::from_rgb(0xB4, 0x53, 0x09),
                series_mass: Color32::from_rgb(0xBE, 0x12, 0x3C),
                series_xy: Color32::from_rgb(0x03, 0x69, 0xA1),
                wireframe: Color32::from_rgba_unmultiplied(17, 24, 39, 105),
                vector_arrow: Color32::from_rgba_unmultiplied(15, 23, 42, 224),
                colorbar_text: Color32::from_rgb(0x11, 0x18, 0x27),
                tooltip_bg: Color32::from_rgba_unmultiplied(255, 255, 255, 248),
                badge_ok_bg: Color32::from_rgb(0x15, 0x80, 0x3D),
                badge_verif_bg: Color32::from_rgb(0x0B, 0x63, 0xCE),
                badge_warn_bg: Color32::from_rgb(0xB4, 0x53, 0x09),
                badge_neutral_bg: Color32::from_rgb(0x47, 0x55, 0x69),
                badge_danger_bg: Color32::from_rgb(0xB9, 0x1C, 0x1C),
            },
        }
    }
}

/// sRGB channel linearizer per WCAG 2.1.
fn srgb_to_linear(ch: u8) -> f64 {
    let c = f64::from(ch) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// WCAG 2.1 relative luminance in `[0, 1]`.
#[must_use]
pub fn relative_luminance(c: Color32) -> f64 {
    0.2126 * srgb_to_linear(c.r()) + 0.7152 * srgb_to_linear(c.g()) + 0.0722 * srgb_to_linear(c.b())
}

/// WCAG 2.1 contrast ratio between two opaque colors (always `>= 1.0`).
#[must_use]
pub fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Apply the dual engineering theme cleanly across `egui::Visuals` and widget spacing.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    let pal = Palette::for_mode(mode);
    let mut visuals = if mode.is_dark() {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    visuals.override_text_color = Some(pal.text_primary);
    visuals.window_fill = pal.panel_bg;
    visuals.panel_fill = pal.panel_bg;
    visuals.faint_bg_color = pal.card_bg;
    visuals.extreme_bg_color = pal.plot_bg;
    let tok = pal.tokens();
    visuals.window_stroke = Stroke::new(tok.stroke_normal, pal.border);
    visuals.window_corner_radius = CornerRadius::same(tok.radius_md);
    visuals.menu_corner_radius = CornerRadius::same(tok.radius_sm);

    visuals.selection.bg_fill = pal.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0_f32, pal.accent);

    let w_inactive_fill = if mode.is_dark() {
        Color32::from_rgb(0x1F, 0x27, 0x37)
    } else {
        Color32::from_rgb(0xFF, 0xFF, 0xFF)
    };
    let w_hover_fill = if mode.is_dark() {
        Color32::from_rgb(0x27, 0x32, 0x46)
    } else {
        Color32::from_rgb(0xE6, 0xEE, 0xF8)
    };
    let w_active_fill = pal.accent_soft;

    visuals.widgets.noninteractive.bg_fill = pal.panel_bg;
    visuals.widgets.noninteractive.weak_bg_fill = pal.panel_bg;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, pal.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, pal.text_primary);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(3);

    visuals.widgets.inactive.bg_fill = w_inactive_fill;
    visuals.widgets.inactive.weak_bg_fill = w_inactive_fill;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, pal.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, pal.text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(3);

    visuals.widgets.hovered.bg_fill = w_hover_fill;
    visuals.widgets.hovered.weak_bg_fill = w_hover_fill;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, pal.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2_f32, pal.text_primary);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(3);

    visuals.widgets.active.bg_fill = w_active_fill;
    visuals.widgets.active.weak_bg_fill = w_active_fill;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, pal.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.3_f32, pal.text_primary);
    visuals.widgets.active.corner_radius = CornerRadius::same(3);

    visuals.widgets.open.bg_fill = w_hover_fill;
    visuals.widgets.open.weak_bg_fill = w_hover_fill;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, pal.accent);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, pal.text_primary);
    visuals.widgets.open.corner_radius = CornerRadius::same(3);

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(7.0, 5.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(10);
    ctx.set_style(style);
}

/// Visual status dot drawn in the Outline / Model Tree (no missing Unicode glyphs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusGlyph {
    Converged,
    Warning,
    NotRun,
    Active,
}

/// Draw a vector status glyph (`✓`, `⚠`, `○`, `●`) without relying on OS Unicode emoji fonts.
pub fn paint_status_glyph(
    painter: &Painter,
    center: Pos2,
    size: f32,
    status: StatusGlyph,
    pal: &Palette,
) {
    let r = size * 0.42;
    let sw = (size * 0.14).clamp(1.2, 2.0);
    match status {
        StatusGlyph::Converged => {
            painter.circle_filled(center, r, pal.success);
            let chk = Stroke::new(sw, Color32::WHITE);
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.45, center.y + r * 0.05),
                    Pos2::new(center.x - r * 0.12, center.y + r * 0.42),
                ],
                chk,
            );
            painter.line_segment(
                [
                    Pos2::new(center.x - r * 0.12, center.y + r * 0.42),
                    Pos2::new(center.x + r * 0.48, center.y - r * 0.35),
                ],
                chk,
            );
        }
        StatusGlyph::Warning => {
            let tri = vec![
                Pos2::new(center.x, center.y - r * 1.0),
                Pos2::new(center.x + r * 1.0, center.y + r * 0.85),
                Pos2::new(center.x - r * 1.0, center.y + r * 0.85),
            ];
            painter.add(egui::Shape::convex_polygon(tri, pal.warning, Stroke::NONE));
            let ex_col = Color32::from_rgb(20, 20, 20);
            painter.line_segment(
                [
                    Pos2::new(center.x, center.y - r * 0.38),
                    Pos2::new(center.x, center.y + r * 0.25),
                ],
                Stroke::new(sw, ex_col),
            );
            painter.circle_filled(Pos2::new(center.x, center.y + r * 0.56), sw * 0.55, ex_col);
        }
        StatusGlyph::NotRun => {
            painter.circle_stroke(center, r * 0.72, Stroke::new(sw, pal.muted));
        }
        StatusGlyph::Active => {
            painter.circle_filled(center, r * 0.78, pal.accent);
            painter.circle_stroke(center, r * 1.0, Stroke::new(1.0_f32, pal.accent_cyan));
        }
    }
}

/// Draw a compact icon + label toolbar button featuring layered semantic multi-color icons
/// (or crisp monochrome white icons when rendered over solid colored Start/Stop pills).
pub fn icon_label_button(
    ui: &mut egui::Ui,
    icon: IconKind,
    label: &str,
    selected: bool,
    enabled: bool,
    pal: &Palette,
    fill_override: Option<Color32>,
) -> egui::Response {
    let text_col = if !enabled {
        pal.muted
    } else if fill_override.is_some() {
        Color32::WHITE
    } else if selected {
        pal.accent_text
    } else {
        pal.text_primary
    };
    let font = egui::FontId::proportional(11.8);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, text_col);
    let icon_sz = if fill_override.is_some() {
        14.0_f32
    } else {
        18.0_f32
    };
    let gap = if label.is_empty() { 0.0 } else { 5.0 };
    let pad = Vec2::new(7.0, 4.0);
    let size = Vec2::new(
        pad.x * 2.0 + icon_sz + gap + galley.size().x,
        (galley.size().y.max(icon_sz) + pad.y * 2.0).max(26.0),
    );
    let (rect, resp) = ui.allocate_exact_size(
        size,
        if enabled {
            egui::Sense::click()
        } else {
            egui::Sense::hover()
        },
    );
    if ui.is_rect_visible(rect) {
        let fill = if let Some(ov) = fill_override {
            if !enabled {
                pal.card_bg
            } else if resp.hovered() {
                Color32::from_rgb(
                    ov.r().saturating_add(16),
                    ov.g().saturating_add(16),
                    ov.b().saturating_add(16),
                )
            } else {
                ov
            }
        } else if selected {
            pal.accent_soft
        } else if enabled && resp.hovered() {
            if pal.mode.is_dark() {
                Color32::from_rgb(0x36, 0x3C, 0x47)
            } else {
                Color32::from_rgb(0xE2, 0xE8, 0xF0)
            }
        } else {
            Color32::TRANSPARENT
        };
        let border_col = if selected {
            pal.accent
        } else if enabled && resp.hovered() && fill_override.is_none() {
            pal.border
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().rect_filled(rect, 4.0, fill);
        if border_col != Color32::TRANSPARENT {
            ui.painter().rect_stroke(
                rect,
                4.0,
                Stroke::new(1.0_f32, border_col),
                egui::StrokeKind::Inside,
            );
        }
        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + pad.x + icon_sz * 0.5, rect.center().y),
            Vec2::splat(icon_sz),
        );
        if fill_override.is_some() {
            paint_icon_mono(ui.painter(), icon_rect, icon, text_col);
        } else if !enabled {
            paint_icon_mono(ui.painter(), icon_rect, icon, pal.muted);
        } else {
            paint_icon_themed(ui.painter(), icon_rect, icon, pal, true);
        }
        if !label.is_empty() {
            ui.painter().galley(
                Pos2::new(
                    icon_rect.right() + gap,
                    rect.center().y - galley.size().y * 0.5,
                ),
                galley,
                text_col,
            );
        }
    }
    resp
}
