//! Dual engineering color themes (`CAD Dark` / `Engineering Light`), WCAG contrast utilities,
//! and Clean-Room vector icons drawn strictly with `egui::Painter` (zero image deps / zero tofu).

use egui::{Color32, CornerRadius, Margin, Painter, Pos2, Rect, Stroke, Vec2};

use crate::i18n::Lang;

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
    #[must_use]
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::CadDark => Self {
                mode,
                canvas_bg: Color32::from_rgb(0x1F, 0x23, 0x29), // #1F2329
                panel_bg: Color32::from_rgb(0x2A, 0x2E, 0x35),  // #2A2E35
                ribbon_bg: Color32::from_rgb(0x24, 0x28, 0x2F), // #24282F
                card_bg: Color32::from_rgb(0x22, 0x26, 0x2C),   // #22262C
                status_bar_bg: Color32::from_rgb(0x1A, 0x1E, 0x24),
                border: Color32::from_rgb(0x3E, 0x44, 0x4E), // #3E444E
                text_primary: Color32::from_rgb(0xE6, 0xEA, 0xF0), // #E6EAF0
                text_secondary: Color32::from_rgb(0xA9, 0xB3, 0xC2),
                accent: Color32::from_rgb(0x3B, 0x82, 0xF6), // #3B82F6
                accent_cyan: Color32::from_rgb(0x22, 0xD3, 0xEE), // #22D3EE
                accent_soft: Color32::from_rgba_premultiplied(0x16, 0x32, 0x5A, 0xFF),
                accent_text: Color32::from_rgb(0x93, 0xC5, 0xFD),
                success: Color32::from_rgb(0x34, 0xD3, 0x99),
                warning: Color32::from_rgb(0xFB, 0xBF, 0x24),
                danger: Color32::from_rgb(0xF8, 0x71, 0x71),
                muted: Color32::from_rgb(0x8B, 0x95, 0xA5),
                plot_bg: Color32::from_rgb(0x18, 0x1C, 0x22),
                plot_grid: Color32::from_rgb(0x32, 0x38, 0x42),
                plot_axis: Color32::from_rgb(0x64, 0x6E, 0x7E),
                series_u: Color32::from_rgb(0x60, 0xA5, 0xFA),
                series_v: Color32::from_rgb(0x4A, 0xDE, 0x80),
                series_p: Color32::from_rgb(0xFB, 0xBF, 0x24),
                series_mass: Color32::from_rgb(0xFB, 0x71, 0x85),
                series_xy: Color32::from_rgb(0x22, 0xD3, 0xEE),
                wireframe: Color32::from_rgba_unmultiplied(226, 232, 240, 118),
                vector_arrow: Color32::from_rgba_unmultiplied(245, 248, 255, 215),
                colorbar_text: Color32::from_rgb(0xE6, 0xEA, 0xF0),
                tooltip_bg: Color32::from_rgba_unmultiplied(20, 24, 30, 235),
                badge_ok_bg: Color32::from_rgb(0x14, 0x6C, 0x43),
                badge_verif_bg: Color32::from_rgb(0x0F, 0x5F, 0x96),
                badge_warn_bg: Color32::from_rgb(0x8A, 0x5A, 0x12),
                badge_neutral_bg: Color32::from_rgb(0x44, 0x4C, 0x5A),
                badge_danger_bg: Color32::from_rgb(0x99, 0x26, 0x26),
            },
            ThemeMode::EngineeringLight => Self {
                mode,
                canvas_bg: Color32::from_rgb(0xF3, 0xF5, 0xF8), // #F3F5F8
                panel_bg: Color32::from_rgb(0xE8, 0xEC, 0xF1),  // #E8ECF1
                ribbon_bg: Color32::from_rgb(0xFF, 0xFF, 0xFF), // #FFFFFF
                card_bg: Color32::from_rgb(0xF8, 0xFA, 0xFC),   // #F8FAFC
                status_bar_bg: Color32::from_rgb(0xDC, 0xE2, 0xEA),
                border: Color32::from_rgb(0xC5, 0xCC, 0xD6), // #C5CCD6
                text_primary: Color32::from_rgb(0x1E, 0x24, 0x2C), // #1E242C
                text_secondary: Color32::from_rgb(0x47, 0x55, 0x69),
                accent: Color32::from_rgb(0x0B, 0x63, 0xCE), // #0B63CE
                accent_cyan: Color32::from_rgb(0x02, 0x84, 0xC7),
                accent_soft: Color32::from_rgb(0xDB, 0xEA, 0xFE),
                accent_text: Color32::from_rgb(0x0B, 0x4F, 0xA8),
                success: Color32::from_rgb(0x15, 0x80, 0x3D),
                warning: Color32::from_rgb(0xB4, 0x53, 0x09),
                danger: Color32::from_rgb(0xB9, 0x1C, 0x1C),
                muted: Color32::from_rgb(0x64, 0x74, 0x8B),
                plot_bg: Color32::from_rgb(0xFF, 0xFF, 0xFF),
                plot_grid: Color32::from_rgb(0xDC, 0xE2, 0xEA),
                plot_axis: Color32::from_rgb(0x64, 0x74, 0x8B),
                series_u: Color32::from_rgb(0x0B, 0x63, 0xCE),
                series_v: Color32::from_rgb(0x15, 0x80, 0x3D),
                series_p: Color32::from_rgb(0xB4, 0x53, 0x09),
                series_mass: Color32::from_rgb(0xBE, 0x12, 0x3C),
                series_xy: Color32::from_rgb(0x03, 0x69, 0xA1),
                wireframe: Color32::from_rgba_unmultiplied(30, 36, 44, 110),
                vector_arrow: Color32::from_rgba_unmultiplied(15, 23, 42, 220),
                colorbar_text: Color32::from_rgb(0x1E, 0x24, 0x2C),
                tooltip_bg: Color32::from_rgba_unmultiplied(255, 255, 255, 242),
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
    visuals.window_stroke = Stroke::new(1.0_f32, pal.border);
    visuals.window_corner_radius = CornerRadius::same(4);
    visuals.menu_corner_radius = CornerRadius::same(3);

    visuals.selection.bg_fill = pal.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0_f32, pal.accent);

    let w_inactive_fill = if mode.is_dark() {
        Color32::from_rgb(0x32, 0x37, 0x40)
    } else {
        Color32::from_rgb(0xFF, 0xFF, 0xFF)
    };
    let w_hover_fill = if mode.is_dark() {
        Color32::from_rgb(0x3B, 0x42, 0x4D)
    } else {
        Color32::from_rgb(0xE2, 0xE8, 0xF0)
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
    style.spacing.item_spacing = Vec2::new(6.0, 4.0);
    style.spacing.button_padding = Vec2::new(7.0, 3.5);
    style.spacing.window_margin = Margin::same(8);
    ctx.set_style(style);
}

/// Clean-Room vector icon identifiers drawn strictly via `egui::Painter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    OkLogo,
    Open,
    Save,
    FitView,
    VvMatrix,
    AiSpark,
    Moon,
    Sun,
    Globe,
    Geometry,
    Mesh,
    Physics,
    Boundary,
    Play,
    Stop,
    Results,
    Vectors,
    Export,
    Report,
    Settings,
    Probe,
    Vortex,
    ChevronRight,
    ChevronDown,
    Book,
}

/// Visual status dot drawn in the FeatureManager-style model tree (no missing Unicode glyphs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusGlyph {
    Converged,
    Warning,
    NotRun,
    Active,
}

/// Draw one of the 24 crisp linear vector icons inside `rect`.
pub fn paint_icon(painter: &Painter, rect: Rect, kind: IconKind, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height()).max(8.0);
    let r = s * 0.42;
    let sw = (s * 0.095).clamp(1.1, 2.0);
    let stroke = Stroke::new(sw, color);

    match kind {
        IconKind::OkLogo => {
            let bg = Rect::from_center_size(c, Vec2::splat(s));
            painter.rect_filled(bg, 4.0, Color32::from_rgb(0x0B, 0x63, 0xCE));
            painter.circle_stroke(
                Pos2::new(c.x - s * 0.16, c.y),
                s * 0.18,
                Stroke::new(sw * 1.15, Color32::WHITE),
            );
            let kx = c.x + s * 0.09;
            painter.line_segment(
                [Pos2::new(kx, c.y - s * 0.22), Pos2::new(kx, c.y + s * 0.22)],
                Stroke::new(sw * 1.15, Color32::from_rgb(0x22, 0xD3, 0xEE)),
            );
            painter.line_segment(
                [Pos2::new(kx, c.y), Pos2::new(kx + s * 0.18, c.y - s * 0.20)],
                Stroke::new(sw * 1.1, Color32::from_rgb(0x22, 0xD3, 0xEE)),
            );
            painter.line_segment(
                [Pos2::new(kx, c.y), Pos2::new(kx + s * 0.18, c.y + s * 0.20)],
                Stroke::new(sw * 1.1, Color32::from_rgb(0x22, 0xD3, 0xEE)),
            );
        }
        IconKind::Open => {
            let pts = vec![
                Pos2::new(c.x - r, c.y + r * 0.7),
                Pos2::new(c.x - r, c.y - r * 0.55),
                Pos2::new(c.x - r * 0.25, c.y - r * 0.55),
                Pos2::new(c.x - r * 0.05, c.y - r * 0.25),
                Pos2::new(c.x + r * 0.9, c.y - r * 0.25),
                Pos2::new(c.x + r * 0.9, c.y + r * 0.7),
            ];
            painter.add(egui::Shape::closed_line(pts, stroke));
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.85, c.y + r * 0.15),
                    Pos2::new(c.x + r * 0.9, c.y + r * 0.15),
                ],
                stroke,
            );
        }
        IconKind::Save => {
            let box_r = Rect::from_center_size(c, Vec2::splat(r * 1.75));
            painter.rect_stroke(box_r, 1.5, stroke, egui::StrokeKind::Inside);
            let slot = Rect::from_min_max(
                Pos2::new(box_r.left() + r * 0.35, box_r.top()),
                Pos2::new(box_r.right() - r * 0.35, box_r.top() + r * 0.65),
            );
            painter.rect_stroke(slot, 0.5, stroke, egui::StrokeKind::Inside);
            let label_r = Rect::from_min_max(
                Pos2::new(box_r.left() + r * 0.28, box_r.bottom() - r * 0.72),
                Pos2::new(box_r.right() - r * 0.28, box_r.bottom()),
            );
            painter.rect_stroke(label_r, 0.5, stroke, egui::StrokeKind::Inside);
        }
        IconKind::FitView => {
            let k = r * 0.45;
            let corners = [
                (Pos2::new(c.x - r, c.y - r), 1.0_f32, 1.0_f32),
                (Pos2::new(c.x + r, c.y - r), -1.0, 1.0),
                (Pos2::new(c.x - r, c.y + r), 1.0, -1.0),
                (Pos2::new(c.x + r, c.y + r), -1.0, -1.0),
            ];
            for (pt, dx, dy) in corners {
                painter.line_segment([pt, Pos2::new(pt.x + dx * k, pt.y)], stroke);
                painter.line_segment([pt, Pos2::new(pt.x, pt.y + dy * k)], stroke);
            }
            painter.circle_filled(c, sw * 1.2, color);
        }
        IconKind::VvMatrix => {
            let box_r = Rect::from_center_size(c, Vec2::splat(r * 1.8));
            painter.rect_stroke(box_r, 1.5, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    Pos2::new(box_r.left(), c.y - r * 0.25),
                    Pos2::new(box_r.right(), c.y - r * 0.25),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.1, box_r.top()),
                    Pos2::new(c.x - r * 0.1, box_r.bottom()),
                ],
                stroke,
            );
            // Tiny check in bottom-right cell
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.15, c.y + r * 0.3),
                    Pos2::new(c.x + r * 0.38, c.y + r * 0.55),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.38, c.y + r * 0.55),
                    Pos2::new(c.x + r * 0.72, c.y + r * 0.08),
                ],
                stroke,
            );
        }
        IconKind::AiSpark => {
            let star = vec![
                Pos2::new(c.x, c.y - r),
                Pos2::new(c.x + r * 0.26, c.y - r * 0.26),
                Pos2::new(c.x + r, c.y),
                Pos2::new(c.x + r * 0.26, c.y + r * 0.26),
                Pos2::new(c.x, c.y + r),
                Pos2::new(c.x - r * 0.26, c.y + r * 0.26),
                Pos2::new(c.x - r, c.y),
                Pos2::new(c.x - r * 0.26, c.y - r * 0.26),
            ];
            painter.add(egui::Shape::closed_line(star, stroke));
            painter.circle_filled(c, sw * 0.9, color);
        }
        IconKind::Moon => {
            let n = 12;
            let mut arc = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let a = std::f32::consts::FRAC_PI_2 * 0.8
                    + (i as f32 / n as f32) * std::f32::consts::PI * 1.35;
                arc.push(Pos2::new(
                    c.x + r * 0.85 * a.cos(),
                    c.y + r * 0.85 * a.sin(),
                ));
            }
            painter.add(egui::Shape::line(arc.clone(), stroke));
            if let (Some(&first), Some(&last)) = (arc.first(), arc.last()) {
                let mid = Pos2::new(c.x + r * 0.15, c.y - r * 0.12);
                painter.add(egui::Shape::line(vec![last, mid, first], stroke));
            }
        }
        IconKind::Sun => {
            painter.circle_stroke(c, r * 0.44, stroke);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::FRAC_PI_4;
                let dir = Vec2::new(a.cos(), a.sin());
                painter.line_segment([c + dir * (r * 0.66), c + dir * r], stroke);
            }
        }
        IconKind::Globe => {
            painter.circle_stroke(c, r * 0.9, stroke);
            painter.line_segment(
                [Pos2::new(c.x - r * 0.9, c.y), Pos2::new(c.x + r * 0.9, c.y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(c.x, c.y - r * 0.9), Pos2::new(c.x, c.y + r * 0.9)],
                stroke,
            );
        }
        IconKind::Geometry => {
            let top = Pos2::new(c.x, c.y - r * 0.9);
            let tr = Pos2::new(c.x + r * 0.82, c.y - r * 0.42);
            let br = Pos2::new(c.x + r * 0.82, c.y + r * 0.42);
            let bot = Pos2::new(c.x, c.y + r * 0.9);
            let bl = Pos2::new(c.x - r * 0.82, c.y + r * 0.42);
            let tl = Pos2::new(c.x - r * 0.82, c.y - r * 0.42);
            painter.add(egui::Shape::closed_line(
                vec![top, tr, br, bot, bl, tl],
                stroke,
            ));
            painter.line_segment([tl, c], stroke);
            painter.line_segment([tr, c], stroke);
            painter.line_segment([c, bot], stroke);
        }
        IconKind::Mesh => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.8));
            painter.rect_stroke(b, 1.0, stroke, egui::StrokeKind::Inside);
            for t in [1.0_f32 / 3.0, 2.0 / 3.0] {
                let x = b.left() + b.width() * t;
                let y = b.top() + b.height() * t;
                painter.line_segment([Pos2::new(x, b.top()), Pos2::new(x, b.bottom())], stroke);
                painter.line_segment([Pos2::new(b.left(), y), Pos2::new(b.right(), y)], stroke);
            }
        }
        IconKind::Physics => {
            for dy in [-r * 0.55, 0.0, r * 0.55] {
                let pts: Vec<Pos2> = (0..=8)
                    .map(|i| {
                        let t = i as f32 / 8.0;
                        let x = c.x - r + 2.0 * r * t;
                        let y = c.y + dy + (t * std::f32::consts::TAU).sin() * r * 0.18;
                        Pos2::new(x, y)
                    })
                    .collect();
                painter.add(egui::Shape::line(pts, stroke));
            }
        }
        IconKind::Boundary => {
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.75, c.y - r * 0.85),
                    Pos2::new(c.x - r * 0.75, c.y + r * 0.85),
                ],
                Stroke::new(sw * 1.4, color),
            );
            for dy in [-r * 0.45, 0.0, r * 0.45] {
                let p0 = Pos2::new(c.x - r * 0.75, c.y + dy);
                let p1 = Pos2::new(c.x + r * 0.72, c.y + dy);
                painter.line_segment([p0, p1], stroke);
                painter.line_segment([p1, Pos2::new(p1.x - r * 0.28, p1.y - r * 0.2)], stroke);
                painter.line_segment([p1, Pos2::new(p1.x - r * 0.28, p1.y + r * 0.2)], stroke);
            }
        }
        IconKind::Play => {
            let tri = vec![
                Pos2::new(c.x - r * 0.55, c.y - r * 0.8),
                Pos2::new(c.x + r * 0.85, c.y),
                Pos2::new(c.x - r * 0.55, c.y + r * 0.8),
            ];
            painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        IconKind::Stop => {
            let sq = Rect::from_center_size(c, Vec2::splat(r * 1.35));
            painter.rect_filled(sq, 2.0, color);
        }
        IconKind::Results => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.8));
            painter.line_segment([b.left_top(), b.left_bottom()], stroke);
            painter.line_segment([b.left_bottom(), b.right_bottom()], stroke);
            let heights = [0.42_f32, 0.82, 0.62];
            for (i, h) in heights.iter().enumerate() {
                let x = b.left() + r * (0.38 + i as f32 * 0.52);
                let bar = Rect::from_min_max(
                    Pos2::new(x - r * 0.16, b.bottom() - b.height() * h),
                    Pos2::new(x + r * 0.16, b.bottom() - sw),
                );
                painter.rect_filled(bar, 1.0, color);
            }
        }
        IconKind::Vectors => {
            let arrows = [
                (
                    Pos2::new(c.x - r * 0.85, c.y + r * 0.45),
                    Pos2::new(c.x - r * 0.1, c.y - r * 0.1),
                ),
                (
                    Pos2::new(c.x - r * 0.1, c.y + r * 0.5),
                    Pos2::new(c.x + r * 0.85, c.y - r * 0.45),
                ),
            ];
            for (p0, p1) in arrows {
                painter.line_segment([p0, p1], stroke);
                let d = (p1 - p0).normalized();
                let perp = Vec2::new(-d.y, d.x);
                painter.line_segment([p1, p1 - d * (r * 0.38) + perp * (r * 0.22)], stroke);
                painter.line_segment([p1, p1 - d * (r * 0.38) - perp * (r * 0.22)], stroke);
            }
        }
        IconKind::Export => {
            let tray = vec![
                Pos2::new(c.x - r * 0.85, c.y + r * 0.25),
                Pos2::new(c.x - r * 0.85, c.y + r * 0.8),
                Pos2::new(c.x + r * 0.85, c.y + r * 0.8),
                Pos2::new(c.x + r * 0.85, c.y + r * 0.25),
            ];
            painter.add(egui::Shape::line(tray, stroke));
            let p0 = Pos2::new(c.x, c.y + r * 0.35);
            let p1 = Pos2::new(c.x, c.y - r * 0.85);
            painter.line_segment([p0, p1], stroke);
            painter.line_segment([p1, Pos2::new(c.x - r * 0.4, c.y - r * 0.42)], stroke);
            painter.line_segment([p1, Pos2::new(c.x + r * 0.4, c.y - r * 0.42)], stroke);
        }
        IconKind::Report => {
            let doc = Rect::from_center_size(c, Vec2::new(r * 1.45, r * 1.8));
            painter.rect_stroke(doc, 1.5, stroke, egui::StrokeKind::Inside);
            for fy in [0.28_f32, 0.52, 0.74] {
                let y = doc.top() + doc.height() * fy;
                painter.line_segment(
                    [
                        Pos2::new(doc.left() + r * 0.26, y),
                        Pos2::new(doc.right() - r * 0.26, y),
                    ],
                    stroke,
                );
            }
        }
        IconKind::Settings => {
            painter.circle_stroke(c, r * 0.4, stroke);
            for i in 0..6 {
                let a = i as f32 * std::f32::consts::TAU / 6.0;
                let dir = Vec2::new(a.cos(), a.sin());
                painter.line_segment([c + dir * (r * 0.5), c + dir * (r * 0.9)], stroke);
            }
        }
        IconKind::Probe => {
            painter.circle_stroke(c, r * 0.55, stroke);
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.95, c.y),
                    Pos2::new(c.x - r * 0.25, c.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.25, c.y),
                    Pos2::new(c.x + r * 0.95, c.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x, c.y - r * 0.95),
                    Pos2::new(c.x, c.y - r * 0.25),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x, c.y + r * 0.25),
                    Pos2::new(c.x, c.y + r * 0.95),
                ],
                stroke,
            );
        }
        IconKind::Vortex => {
            let pts: Vec<Pos2> = (0..=18)
                .map(|i| {
                    let t = i as f32 / 18.0;
                    let a = t * std::f32::consts::TAU * 1.45;
                    let rad = r * (0.15 + 0.78 * t);
                    Pos2::new(c.x + rad * a.cos(), c.y + rad * a.sin())
                })
                .collect();
            painter.add(egui::Shape::line(pts, stroke));
        }
        IconKind::ChevronRight => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.3, c.y - r * 0.55),
                    Pos2::new(c.x + r * 0.35, c.y),
                    Pos2::new(c.x - r * 0.3, c.y + r * 0.55),
                ],
                stroke,
            ));
        }
        IconKind::ChevronDown => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.55, c.y - r * 0.3),
                    Pos2::new(c.x, c.y + r * 0.35),
                    Pos2::new(c.x + r * 0.55, c.y - r * 0.3),
                ],
                stroke,
            ));
        }
        IconKind::Book => {
            let cover = Rect::from_center_size(c, Vec2::new(r * 1.6, r * 1.85));
            painter.rect_stroke(cover, 1.5, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    Pos2::new(c.x, cover.top() + 1.0),
                    Pos2::new(c.x, cover.bottom() - 1.0),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(cover.left() + r * 0.28, c.y - r * 0.3),
                    Pos2::new(c.x - r * 0.16, c.y - r * 0.3),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.16, c.y - r * 0.3),
                    Pos2::new(cover.right() - r * 0.28, c.y - r * 0.3),
                ],
                stroke,
            );
        }
    }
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

/// Draw a compact icon + label toolbar button (used in Quick Access Toolbar and Ribbon).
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
    let font = egui::FontId::proportional(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, text_col);
    let icon_sz = 14.0_f32;
    let gap = if label.is_empty() { 0.0 } else { 5.0 };
    let pad = Vec2::new(8.0, 4.0);
    let size = Vec2::new(
        pad.x * 2.0 + icon_sz + gap + galley.size().x,
        (galley.size().y.max(icon_sz) + pad.y * 2.0).max(24.0),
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
        ui.painter().rect_filled(rect, 3.0, fill);
        if border_col != Color32::TRANSPARENT {
            ui.painter().rect_stroke(
                rect,
                3.0,
                Stroke::new(1.0_f32, border_col),
                egui::StrokeKind::Inside,
            );
        }
        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + pad.x + icon_sz * 0.5, rect.center().y),
            Vec2::splat(icon_sz),
        );
        paint_icon(ui.painter(), icon_rect, icon, text_col);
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
