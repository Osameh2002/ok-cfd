//! Vibrant, layered, multi-color Clean-Room vector icon library drawn strictly via
//! `egui::Painter` (zero external PNG/SVG assets, zero new dependencies).
//!
//! Covers 36 original icons across 7 semantic engineering color families, tuned for crisp
//! readability in both `CAD Dark` and `Engineering Light` themes.

use egui::{Color32, CornerRadius, Painter, Pos2, Rect, Stroke, Vec2};

use crate::ui::theme::{Palette, ThemeMode};

/// Semantic color family assigned to each vector icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IconFamily {
    /// Geometry, Mesh, Pipe, Cut-Line, File/View controls.
    EngineeringBlue,
    /// Flow, Vectors, Streamlines, Airfoil, Physics, Vortex.
    FlowTeal,
    /// Thermal, Energy, Materials, CHT, Light theme sun.
    ThermalAmber,
    /// Turbulence SST, Compressible, Shock, Sweep, AI, Dark theme moon.
    AeroPurple,
    /// Run, Converged, Ready, Verified.
    ReadyEmerald,
    /// Stop, Error, OutOfTolerance / Warning.
    AlertCoral,
    /// Lab Manual, Reports, Export, V&V Matrix, Language, Brand emblem.
    ArchiveGold,
}

impl IconFamily {
    pub const ALL: [Self; 7] = [
        Self::EngineeringBlue,
        Self::FlowTeal,
        Self::ThermalAmber,
        Self::AeroPurple,
        Self::ReadyEmerald,
        Self::AlertCoral,
        Self::ArchiveGold,
    ];

    /// Primary, secondary highlight, and soft badge tint colors tuned per theme.
    #[must_use]
    pub const fn colors(self, mode: ThemeMode) -> (Color32, Color32, Color32) {
        match (self, mode) {
            // (primary stroke/fill, secondary accent, soft rounded-rect badge tint)
            (Self::EngineeringBlue, ThemeMode::CadDark) => (
                Color32::from_rgb(0x60, 0xA5, 0xFA),
                Color32::from_rgb(0x93, 0xC5, 0xFD),
                Color32::from_rgba_premultiplied(0x13, 0x26, 0x42, 0xE0),
            ),
            (Self::EngineeringBlue, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0x1D, 0x4E, 0xD8),
                Color32::from_rgb(0x3B, 0x82, 0xF6),
                Color32::from_rgb(0xE0, 0xEC, 0xFF),
            ),
            (Self::FlowTeal, ThemeMode::CadDark) => (
                Color32::from_rgb(0x22, 0xD3, 0xEE),
                Color32::from_rgb(0x5E, 0xEA, 0xD4),
                Color32::from_rgba_premultiplied(0x0D, 0x2B, 0x33, 0xE0),
            ),
            (Self::FlowTeal, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0x0E, 0x74, 0x90),
                Color32::from_rgb(0x08, 0x91, 0xB2),
                Color32::from_rgb(0xCF, 0xFA, 0xFE),
            ),
            (Self::ThermalAmber, ThemeMode::CadDark) => (
                Color32::from_rgb(0xFB, 0x92, 0x3C),
                Color32::from_rgb(0xFD, 0xBA, 0x74),
                Color32::from_rgba_premultiplied(0x38, 0x20, 0x0C, 0xE0),
            ),
            (Self::ThermalAmber, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0xC2, 0x41, 0x0C),
                Color32::from_rgb(0xEA, 0x58, 0x0C),
                Color32::from_rgb(0xFF, 0xED, 0xD5),
            ),
            (Self::AeroPurple, ThemeMode::CadDark) => (
                Color32::from_rgb(0xA7, 0x8B, 0xFA),
                Color32::from_rgb(0xD8, 0xB4, 0xFE),
                Color32::from_rgba_premultiplied(0x27, 0x1A, 0x45, 0xE0),
            ),
            (Self::AeroPurple, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0x6D, 0x28, 0xD9),
                Color32::from_rgb(0x7C, 0x3A, 0xED),
                Color32::from_rgb(0xED, 0xE9, 0xFE),
            ),
            (Self::ReadyEmerald, ThemeMode::CadDark) => (
                Color32::from_rgb(0x34, 0xD3, 0x99),
                Color32::from_rgb(0x6E, 0xE7, 0xB7),
                Color32::from_rgba_premultiplied(0x0C, 0x30, 0x24, 0xE0),
            ),
            (Self::ReadyEmerald, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0x04, 0x78, 0x57),
                Color32::from_rgb(0x10, 0xB9, 0x81),
                Color32::from_rgb(0xD1, 0xFA, 0xE5),
            ),
            (Self::AlertCoral, ThemeMode::CadDark) => (
                Color32::from_rgb(0xF8, 0x71, 0x71),
                Color32::from_rgb(0xFC, 0xA5, 0xA5),
                Color32::from_rgba_premultiplied(0x3B, 0x14, 0x18, 0xE0),
            ),
            (Self::AlertCoral, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0xB9, 0x1C, 0x1C),
                Color32::from_rgb(0xEF, 0x44, 0x44),
                Color32::from_rgb(0xFE, 0xE2, 0xE2),
            ),
            (Self::ArchiveGold, ThemeMode::CadDark) => (
                Color32::from_rgb(0xFB, 0xBF, 0x24),
                Color32::from_rgb(0xFC, 0xD3, 0x4D),
                Color32::from_rgba_premultiplied(0x36, 0x29, 0x0C, 0xE0),
            ),
            (Self::ArchiveGold, ThemeMode::EngineeringLight) => (
                Color32::from_rgb(0xA1, 0x62, 0x07),
                Color32::from_rgb(0xD9, 0x77, 0x06),
                Color32::from_rgb(0xFE, 0xF3, 0xC7),
            ),
        }
    }
}

/// Clean-Room vector icon identifiers drawn strictly via `egui::Painter` (36 icons).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
    // Phase 23 semantic icons
    Materials,
    Streamlines,
    Airfoil,
    Thermal,
    Compressible,
    Sweep,
    Console,
    CutLine,
    Pipe,
    Cht,
    CheckOk,
    // Phase 28 unified visual identity additions
    Cube3d,
    Benchmark,
}

impl IconKind {
    /// Complete list of all 38 Clean-Room vector icons.
    pub const ALL: [Self; 38] = [
        Self::OkLogo,
        Self::Open,
        Self::Save,
        Self::FitView,
        Self::VvMatrix,
        Self::AiSpark,
        Self::Moon,
        Self::Sun,
        Self::Globe,
        Self::Geometry,
        Self::Mesh,
        Self::Physics,
        Self::Boundary,
        Self::Play,
        Self::Stop,
        Self::Results,
        Self::Vectors,
        Self::Export,
        Self::Report,
        Self::Settings,
        Self::Probe,
        Self::Vortex,
        Self::ChevronRight,
        Self::ChevronDown,
        Self::Book,
        Self::Materials,
        Self::Streamlines,
        Self::Airfoil,
        Self::Thermal,
        Self::Compressible,
        Self::Sweep,
        Self::Console,
        Self::CutLine,
        Self::Pipe,
        Self::Cht,
        Self::CheckOk,
        Self::Cube3d,
        Self::Benchmark,
    ];

    /// Semantic color family for this icon.
    #[must_use]
    pub const fn family(self) -> IconFamily {
        match self {
            Self::Geometry
            | Self::Mesh
            | Self::Open
            | Self::Save
            | Self::FitView
            | Self::Settings
            | Self::Probe
            | Self::ChevronRight
            | Self::ChevronDown
            | Self::Console
            | Self::CutLine
            | Self::Pipe
            | Self::Cube3d => IconFamily::EngineeringBlue,

            Self::Physics
            | Self::Boundary
            | Self::Vectors
            | Self::Streamlines
            | Self::Airfoil
            | Self::Vortex
            | Self::OkLogo => IconFamily::FlowTeal,

            Self::Thermal | Self::Materials | Self::Cht | Self::Sun => IconFamily::ThermalAmber,

            Self::Compressible | Self::Sweep | Self::AiSpark | Self::Moon | Self::Benchmark => {
                IconFamily::AeroPurple
            }

            Self::Play | Self::CheckOk | Self::Results => IconFamily::ReadyEmerald,

            Self::Stop => IconFamily::AlertCoral,

            Self::Book | Self::Report | Self::Export | Self::VvMatrix | Self::Globe => {
                IconFamily::ArchiveGold
            }
        }
    }
}

/// Draw the pixel-faithful vector twin of `assets/ok-cfd-icon.svg` / `ok-cfd-icon.ico`:
/// deep slate-navy squircle (`#0B1220 -> #132342`), subtle cyan rim & glow, open cyan-to-blue
/// vortex `"O"` ring + inner swirl, warm amber-to-red upper `"K"` arm, cool cyan lower `"K"` arm,
/// and crisp rounded white-slate `"K"` stem. Scales sharply from `16px` to `72px`.
pub fn paint_ok_brand_logo(painter: &Painter, rect: Rect, mode: ThemeMode) {
    let s = rect.width().min(rect.height()).max(12.0);
    let sq = Rect::from_center_size(rect.center(), Vec2::splat(s));
    let map = |vx: f32, vy: f32| -> Pos2 {
        Pos2::new(sq.left() + (vx / 512.0) * s, sq.top() + (vy / 512.0) * s)
    };
    let lerp_col = |a: [u8; 3], b: [u8; 3], t: f32| -> Color32 {
        let u = t.clamp(0.0, 1.0);
        Color32::from_rgb(
            (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * u).round() as u8,
            (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * u).round() as u8,
            (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * u).round() as u8,
        )
    };

    // 1. Rounded dark navy-charcoal tile (#0B1220 -> #132342) + subtle top-left cyan glow + rim
    let tile = Rect::from_min_max(map(16.0, 16.0), map(496.0, 496.0));
    let cr = CornerRadius::same(((112.0 / 512.0) * s).round().clamp(3.0, 20.0) as u8);
    let base_navy = match mode {
        ThemeMode::CadDark => Color32::from_rgb(0x0B, 0x12, 0x20),
        ThemeMode::EngineeringLight => Color32::from_rgb(0x0D, 0x17, 0x2B),
    };
    painter.rect_filled(tile, cr, base_navy);
    // Subtle lower-right royal-navy depth wash & upper-left cyan radial glow
    painter.circle_filled(
        map(174.0, 154.0),
        s * 0.34,
        Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 24),
    );
    painter.rect_stroke(
        tile,
        cr,
        Stroke::new(
            ((6.0 / 512.0) * s).clamp(0.9, 2.2),
            Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 68),
        ),
        egui::StrokeKind::Inside,
    );

    // 2. Left "O": open vortex ring (center 160, 256, r = 86, stroke = 44) leaving dynamic right gap
    let o_ctr = map(162.0, 256.0);
    let o_rad = (86.0 / 512.0) * s;
    let o_sw = ((44.0 / 512.0) * s).clamp(1.6, 8.0);
    let n_arc = 28_usize;
    let a_start = 13.0_f32.to_radians(); // just below horizontal gap (screen y-down)
    let a_end = 347.0_f32.to_radians();
    for i in 0..n_arc {
        let t0 = i as f32 / n_arc as f32;
        let t1 = (i + 1) as f32 / n_arc as f32;
        let ang0 = a_start + (a_end - a_start) * t0;
        let ang1 = a_start + (a_end - a_start) * t1;
        let p0 = Pos2::new(o_ctr.x + o_rad * ang0.cos(), o_ctr.y + o_rad * ang0.sin());
        let p1 = Pos2::new(o_ctr.x + o_rad * ang1.cos(), o_ctr.y + o_rad * ang1.sin());
        // Gradient #22D3EE (top-left) -> #3B82F6 (bottom-right)
        let gx = ((p0.x - sq.left()) / s + (p0.y - sq.top()) / s) * 0.55;
        let col = lerp_col([0x22, 0xD3, 0xEE], [0x3B, 0x82, 0xF6], gx);
        painter.line_segment([p0, p1], Stroke::new(o_sw, col));
    }

    // Inner faint vortex swirl arc (visible cleanly at >= 20px)
    if s >= 20.0 {
        let sw_in = ((9.5 / 512.0) * s).clamp(0.8, 2.2);
        let r_in = (50.0 / 512.0) * s;
        let swirl_col = Color32::from_rgba_unmultiplied(0x67, 0xE8, 0xF9, 96);
        let pts_in: Vec<Pos2> = (0..=18)
            .map(|i| {
                let a = (118.0 + 250.0 * (i as f32 / 18.0)).to_radians();
                Pos2::new(o_ctr.x + r_in * a.cos(), o_ctr.y + r_in * a.sin())
            })
            .collect();
        painter.add(egui::Shape::line(pts_in, Stroke::new(sw_in, swirl_col)));
    }

    // Helper to evaluate cubic Bezier in 512x512 icon space
    let cubic = |p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), p3: (f32, f32), t: f32| -> Pos2 {
        let mt = 1.0 - t;
        let x = mt.powi(3) * p0.0
            + 3.0 * mt.powi(2) * t * p1.0
            + 3.0 * mt * t.powi(2) * p2.0
            + t.powi(3) * p3.0;
        let y = mt.powi(3) * p0.1
            + 3.0 * mt.powi(2) * t * p1.1
            + 3.0 * mt * t.powi(2) * p2.1
            + t.powi(3) * p3.1;
        map(x, y)
    };

    // 3. Right "K": warm amber-to-coral upper streamline arm (drawn behind vertical stem)
    let arm_sw = ((42.0 / 512.0) * s).clamp(1.5, 7.6);
    let n_arm = 10_usize;
    for i in 0..n_arm {
        let t0 = i as f32 / n_arm as f32;
        let t1 = (i + 1) as f32 / n_arm as f32;
        let p0 = cubic(
            (320.0, 250.0),
            (350.0, 242.0),
            (378.0, 212.0),
            (424.0, 166.0),
            t0,
        );
        let p1 = cubic(
            (320.0, 250.0),
            (350.0, 242.0),
            (378.0, 212.0),
            (424.0, 166.0),
            t1,
        );
        let col = lerp_col([0xF5, 0x9E, 0x0B], [0xEF, 0x44, 0x44], 0.5 * (t0 + t1));
        painter.line_segment([p0, p1], Stroke::new(arm_sw, col));
    }
    painter.circle_filled(
        map(424.0, 166.0),
        arm_sw * 0.49,
        Color32::from_rgb(0xEF, 0x44, 0x44),
    );

    // 4. Right "K": cool cyan lower streamline arm
    for i in 0..n_arm {
        let t0 = i as f32 / n_arm as f32;
        let t1 = (i + 1) as f32 / n_arm as f32;
        let p0 = cubic(
            (320.0, 262.0),
            (350.0, 270.0),
            (378.0, 300.0),
            (424.0, 346.0),
            t0,
        );
        let p1 = cubic(
            (320.0, 262.0),
            (350.0, 270.0),
            (378.0, 300.0),
            (424.0, 346.0),
            t1,
        );
        let col = lerp_col([0x22, 0xD3, 0xEE], [0x06, 0xB6, 0xD4], 0.5 * (t0 + t1));
        painter.line_segment([p0, p1], Stroke::new(arm_sw, col));
    }
    painter.circle_filled(
        map(424.0, 346.0),
        arm_sw * 0.49,
        Color32::from_rgb(0x06, 0xB6, 0xD4),
    );

    // 5. Right "K": crisp white-slate vertical stem with smooth rounded endcaps on top
    let stem_sw = ((44.0 / 512.0) * s).clamp(1.6, 8.0);
    let stem_col = Color32::from_rgb(0xE6, 0xED, 0xF6);
    let st_top = map(314.0, 164.0);
    let st_bot = map(314.0, 348.0);
    painter.line_segment([st_top, st_bot], Stroke::new(stem_sw, stem_col));
    painter.circle_filled(st_top, stem_sw * 0.49, stem_col);
    painter.circle_filled(st_bot, stem_sw * 0.49, stem_col);
}

/// Paint a vibrant semantic multi-color icon inside `rect`, optionally framed in a soft
/// rounded-rect button badge harmonized with `pal.mode`.
pub fn paint_icon_themed(
    painter: &Painter,
    rect: Rect,
    kind: IconKind,
    pal: &Palette,
    with_badge: bool,
) {
    if kind == IconKind::OkLogo {
        paint_ok_brand_logo(painter, rect, pal.mode);
        return;
    }
    let (primary, secondary, badge_bg) = kind.family().colors(pal.mode);
    let inner = if with_badge {
        let cr = CornerRadius::same((rect.width().min(rect.height()) * 0.24).clamp(3.0, 8.0) as u8);
        painter.rect_filled(rect, cr, badge_bg);
        let border_col = Color32::from_rgba_unmultiplied(
            primary.r(),
            primary.g(),
            primary.b(),
            if pal.mode.is_dark() { 95 } else { 78 },
        );
        painter.rect_stroke(
            rect,
            cr,
            Stroke::new(0.9_f32, border_col),
            egui::StrokeKind::Inside,
        );
        rect.shrink(rect.width().min(rect.height()) * 0.16)
    } else {
        rect
    };
    draw_layered_glyph(painter, inner, kind, primary, secondary, pal.mode);
}

/// Paint a monochrome icon (used on solid colored buttons such as primary Start/Stop pills).
pub fn paint_icon_mono(painter: &Painter, rect: Rect, kind: IconKind, color: Color32) {
    if kind == IconKind::OkLogo {
        paint_ok_brand_logo(painter, rect, ThemeMode::CadDark);
        return;
    }
    draw_layered_glyph(painter, rect, kind, color, color, ThemeMode::CadDark);
}

/// Backwards-compatible icon entry point used by existing modules. Automatically uses vibrant
/// semantic colors unless `color` is near-white (indicating a solid pill button overlay).
pub fn paint_icon(painter: &Painter, rect: Rect, kind: IconKind, color: Color32) {
    if kind == IconKind::OkLogo {
        paint_ok_brand_logo(painter, rect, ThemeMode::CadDark);
        return;
    }
    // Keep pure white monochrome glyphs sharp on solid Start/Stop pill buttons.
    if color == Color32::WHITE {
        paint_icon_mono(painter, rect, kind, color);
        return;
    }
    let lum = 0.2126 * f32::from(color.r())
        + 0.7152 * f32::from(color.g())
        + 0.0722 * f32::from(color.b());
    let mode = if lum >= 120.0 {
        ThemeMode::CadDark
    } else {
        ThemeMode::EngineeringLight
    };
    let (primary, secondary, _) = kind.family().colors(mode);
    draw_layered_glyph(painter, rect, kind, primary, secondary, mode);
}

#[allow(clippy::too_many_lines)]
fn draw_layered_glyph(
    painter: &Painter,
    rect: Rect,
    kind: IconKind,
    primary: Color32,
    secondary: Color32,
    mode: ThemeMode,
) {
    let s = rect.width().min(rect.height()).max(8.0);
    let sq = Rect::from_center_size(rect.center(), Vec2::splat(s));
    let c = sq.center();
    let r = s * 0.42;
    let sw = (s * 0.088).clamp(1.2, 2.1);
    let stroke = Stroke::new(sw, primary);
    let stroke2 = Stroke::new((sw * 0.85).max(0.95), secondary);
    let soft_fill = Color32::from_rgba_unmultiplied(
        primary.r(),
        primary.g(),
        primary.b(),
        if mode.is_dark() { 64 } else { 44 },
    );
    let accent_alt = match mode {
        ThemeMode::CadDark => Color32::from_rgb(0x22, 0xD3, 0xEE),
        ThemeMode::EngineeringLight => Color32::from_rgb(0x02, 0x84, 0xC7),
    };
    let amber = match mode {
        ThemeMode::CadDark => Color32::from_rgb(0xFB, 0x92, 0x3C),
        ThemeMode::EngineeringLight => Color32::from_rgb(0xC2, 0x41, 0x0C),
    };

    match kind {
        IconKind::OkLogo => paint_ok_brand_logo(painter, rect, mode),
        IconKind::Open => {
            let pts = vec![
                Pos2::new(c.x - r, c.y + r * 0.72),
                Pos2::new(c.x - r, c.y - r * 0.56),
                Pos2::new(c.x - r * 0.25, c.y - r * 0.56),
                Pos2::new(c.x - r * 0.02, c.y - r * 0.24),
                Pos2::new(c.x + r * 0.92, c.y - r * 0.24),
                Pos2::new(c.x + r * 0.92, c.y + r * 0.72),
            ];
            painter.add(egui::Shape::convex_polygon(
                pts.clone(),
                soft_fill,
                Stroke::NONE,
            ));
            painter.add(egui::Shape::closed_line(pts, stroke));
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.84, c.y + r * 0.14),
                    Pos2::new(c.x + r * 0.88, c.y + r * 0.14),
                ],
                stroke2,
            );
        }
        IconKind::Save => {
            let box_r = Rect::from_center_size(c, Vec2::splat(r * 1.78));
            painter.rect_filled(box_r, 2.0, soft_fill);
            painter.rect_stroke(box_r, 2.0, stroke, egui::StrokeKind::Inside);
            let slot = Rect::from_min_max(
                Pos2::new(box_r.left() + r * 0.34, box_r.top() + 0.5),
                Pos2::new(box_r.right() - r * 0.34, box_r.top() + r * 0.62),
            );
            painter.rect_filled(slot, 1.0, secondary);
            let label_r = Rect::from_min_max(
                Pos2::new(box_r.left() + r * 0.28, box_r.bottom() - r * 0.72),
                Pos2::new(box_r.right() - r * 0.28, box_r.bottom() - 0.5),
            );
            painter.rect_stroke(label_r, 1.0, stroke2, egui::StrokeKind::Inside);
        }
        IconKind::FitView => {
            let k = r * 0.46;
            for (pt, dx, dy) in [
                (Pos2::new(c.x - r, c.y - r), 1.0_f32, 1.0_f32),
                (Pos2::new(c.x + r, c.y - r), -1.0, 1.0),
                (Pos2::new(c.x - r, c.y + r), 1.0, -1.0),
                (Pos2::new(c.x + r, c.y + r), -1.0, -1.0),
            ] {
                painter.line_segment([pt, Pos2::new(pt.x + dx * k, pt.y)], stroke);
                painter.line_segment([pt, Pos2::new(pt.x, pt.y + dy * k)], stroke);
            }
            painter.circle_filled(c, r * 0.32, soft_fill);
            painter.circle_filled(c, sw * 1.15, accent_alt);
        }
        IconKind::VvMatrix => {
            let box_r = Rect::from_center_size(c, Vec2::splat(r * 1.82));
            painter.rect_filled(box_r, 2.0, soft_fill);
            painter.rect_stroke(box_r, 2.0, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    Pos2::new(box_r.left(), c.y - r * 0.22),
                    Pos2::new(box_r.right(), c.y - r * 0.22),
                ],
                stroke2,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.12, box_r.top()),
                    Pos2::new(c.x - r * 0.12, box_r.bottom()),
                ],
                stroke2,
            );
            let ok_col = Color32::from_rgb(0x34, 0xD3, 0x99);
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.12, c.y + r * 0.28),
                    Pos2::new(c.x + r * 0.36, c.y + r * 0.56),
                ],
                Stroke::new(sw * 1.1, ok_col),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.36, c.y + r * 0.56),
                    Pos2::new(c.x + r * 0.72, c.y + r * 0.04),
                ],
                Stroke::new(sw * 1.1, ok_col),
            );
        }
        IconKind::AiSpark => {
            let star = vec![
                Pos2::new(c.x, c.y - r),
                Pos2::new(c.x + r * 0.27, c.y - r * 0.27),
                Pos2::new(c.x + r, c.y),
                Pos2::new(c.x + r * 0.27, c.y + r * 0.27),
                Pos2::new(c.x, c.y + r),
                Pos2::new(c.x - r * 0.27, c.y + r * 0.27),
                Pos2::new(c.x - r, c.y),
                Pos2::new(c.x - r * 0.27, c.y - r * 0.27),
            ];
            painter.add(egui::Shape::closed_line(star, stroke));
            painter.circle_filled(c, r * 0.24, secondary);
            painter.circle_filled(Pos2::new(c.x + r * 0.65, c.y - r * 0.65), sw * 0.9, amber);
        }
        IconKind::Moon => {
            let n = 12;
            let mut arc = Vec::with_capacity(n + 1);
            for i in 0..=n {
                let a = std::f32::consts::FRAC_PI_2 * 0.78
                    + (i as f32 / n as f32) * std::f32::consts::PI * 1.38;
                arc.push(Pos2::new(
                    c.x + r * 0.85 * a.cos(),
                    c.y + r * 0.85 * a.sin(),
                ));
            }
            painter.add(egui::Shape::line(arc.clone(), stroke));
            if let (Some(&first), Some(&last)) = (arc.first(), arc.last()) {
                let mid = Pos2::new(c.x + r * 0.16, c.y - r * 0.10);
                painter.add(egui::Shape::line(vec![last, mid, first], stroke));
            }
            painter.circle_filled(
                Pos2::new(c.x + r * 0.45, c.y - r * 0.48),
                sw * 0.85,
                secondary,
            );
        }
        IconKind::Sun => {
            painter.circle_filled(c, r * 0.42, soft_fill);
            painter.circle_stroke(c, r * 0.42, stroke);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::FRAC_PI_4;
                let dir = Vec2::new(a.cos(), a.sin());
                painter.line_segment(
                    [c + dir * (r * 0.65), c + dir * r],
                    if i % 2 == 0 { stroke } else { stroke2 },
                );
            }
        }
        IconKind::Globe => {
            painter.circle_filled(c, r * 0.88, soft_fill);
            painter.circle_stroke(c, r * 0.88, stroke);
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.88, c.y),
                    Pos2::new(c.x + r * 0.88, c.y),
                ],
                stroke2,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x, c.y - r * 0.88),
                    Pos2::new(c.x, c.y + r * 0.88),
                ],
                stroke2,
            );
            painter.add(egui::Shape::ellipse_stroke(
                c,
                Vec2::new(r * 0.44, r * 0.88),
                stroke2,
            ));
        }
        IconKind::Geometry => {
            let top = Pos2::new(c.x, c.y - r * 0.90);
            let tr = Pos2::new(c.x + r * 0.82, c.y - r * 0.42);
            let br = Pos2::new(c.x + r * 0.82, c.y + r * 0.42);
            let bot = Pos2::new(c.x, c.y + r * 0.90);
            let bl = Pos2::new(c.x - r * 0.82, c.y + r * 0.42);
            let tl = Pos2::new(c.x - r * 0.82, c.y - r * 0.42);
            // 3D isometric cube with top face highlight
            painter.add(egui::Shape::convex_polygon(
                vec![top, tr, c, tl],
                Color32::from_rgba_unmultiplied(secondary.r(), secondary.g(), secondary.b(), 110),
                Stroke::NONE,
            ));
            painter.add(egui::Shape::convex_polygon(
                vec![tl, c, bot, bl],
                soft_fill,
                Stroke::NONE,
            ));
            painter.add(egui::Shape::closed_line(
                vec![top, tr, br, bot, bl, tl],
                stroke,
            ));
            painter.line_segment([tl, c], stroke2);
            painter.line_segment([tr, c], stroke2);
            painter.line_segment([c, bot], stroke2);
        }
        IconKind::Mesh => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.80));
            painter.rect_filled(b, 1.5, soft_fill);
            painter.rect_stroke(b, 1.5, stroke, egui::StrokeKind::Inside);
            for t in [1.0_f32 / 3.0, 2.0 / 3.0] {
                let x = b.left() + b.width() * t;
                let y = b.top() + b.height() * t;
                painter.line_segment([Pos2::new(x, b.top()), Pos2::new(x, b.bottom())], stroke2);
                painter.line_segment([Pos2::new(b.left(), y), Pos2::new(b.right(), y)], stroke2);
            }
            painter.line_segment(
                [b.left_top(), b.right_bottom()],
                Stroke::new(sw * 0.65, accent_alt),
            );
        }
        IconKind::Physics => {
            for (k, dy) in [-r * 0.56, 0.0, r * 0.56].iter().enumerate() {
                let pts: Vec<Pos2> = (0..=10)
                    .map(|i| {
                        let t = i as f32 / 10.0;
                        let x = c.x - r + 2.0 * r * t;
                        let y = c.y + dy + (t * std::f32::consts::TAU).sin() * r * 0.20;
                        Pos2::new(x, y)
                    })
                    .collect();
                painter.add(egui::Shape::line(
                    pts,
                    if k == 1 { stroke } else { stroke2 },
                ));
            }
        }
        IconKind::Boundary => {
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.74, c.y - r * 0.85),
                    Pos2::new(c.x - r * 0.74, c.y + r * 0.85),
                ],
                Stroke::new(sw * 1.65, amber),
            );
            for dy in [-r * 0.48, 0.0, r * 0.48] {
                let p0 = Pos2::new(c.x - r * 0.64, c.y + dy);
                let p1 = Pos2::new(c.x + r * 0.76, c.y + dy);
                painter.line_segment([p0, p1], stroke);
                painter.line_segment([p1, Pos2::new(p1.x - r * 0.30, p1.y - r * 0.20)], stroke);
                painter.line_segment([p1, Pos2::new(p1.x - r * 0.30, p1.y + r * 0.20)], stroke);
            }
        }
        IconKind::Play => {
            let tri = vec![
                Pos2::new(c.x - r * 0.55, c.y - r * 0.82),
                Pos2::new(c.x + r * 0.88, c.y),
                Pos2::new(c.x - r * 0.55, c.y + r * 0.82),
            ];
            painter.add(egui::Shape::convex_polygon(tri, primary, Stroke::NONE));
        }
        IconKind::Stop => {
            let sq = Rect::from_center_size(c, Vec2::splat(r * 1.38));
            painter.rect_filled(sq, 2.5, primary);
            painter.rect_stroke(sq, 2.5, stroke2, egui::StrokeKind::Inside);
        }
        IconKind::Results => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.82));
            let cols = [accent_alt, primary, amber];
            let heights = [0.45_f32, 0.84, 0.64];
            for (i, (&h, &col)) in heights.iter().zip(cols.iter()).enumerate() {
                let x = b.left() + r * (0.40 + i as f32 * 0.52);
                let bar = Rect::from_min_max(
                    Pos2::new(x - r * 0.17, b.bottom() - b.height() * h),
                    Pos2::new(x + r * 0.17, b.bottom() - sw * 0.7),
                );
                painter.rect_filled(bar, 1.5, col);
            }
            painter.line_segment([b.left_top(), b.left_bottom()], stroke);
            painter.line_segment([b.left_bottom(), b.right_bottom()], stroke);
        }
        IconKind::Vectors => {
            let arrows = [
                (
                    Pos2::new(c.x - r * 0.85, c.y + r * 0.45),
                    Pos2::new(c.x - r * 0.08, c.y - r * 0.15),
                    stroke2,
                ),
                (
                    Pos2::new(c.x - r * 0.15, c.y + r * 0.55),
                    Pos2::new(c.x + r * 0.86, c.y - r * 0.46),
                    stroke,
                ),
            ];
            for (p0, p1, st) in arrows {
                painter.line_segment([p0, p1], st);
                let d = (p1 - p0).normalized();
                let perp = Vec2::new(-d.y, d.x);
                painter.line_segment([p1, p1 - d * (r * 0.40) + perp * (r * 0.22)], st);
                painter.line_segment([p1, p1 - d * (r * 0.40) - perp * (r * 0.22)], st);
            }
        }
        IconKind::Export => {
            let tray = vec![
                Pos2::new(c.x - r * 0.85, c.y + r * 0.24),
                Pos2::new(c.x - r * 0.85, c.y + r * 0.80),
                Pos2::new(c.x + r * 0.85, c.y + r * 0.80),
                Pos2::new(c.x + r * 0.85, c.y + r * 0.24),
            ];
            painter.add(egui::Shape::line(tray, stroke));
            let p0 = Pos2::new(c.x, c.y + r * 0.36);
            let p1 = Pos2::new(c.x, c.y - r * 0.86);
            let up = Stroke::new(sw * 1.05, accent_alt);
            painter.line_segment([p0, p1], up);
            painter.line_segment([p1, Pos2::new(c.x - r * 0.42, c.y - r * 0.42)], up);
            painter.line_segment([p1, Pos2::new(c.x + r * 0.42, c.y - r * 0.42)], up);
        }
        IconKind::Report => {
            let doc = Rect::from_center_size(c, Vec2::new(r * 1.48, r * 1.82));
            painter.rect_filled(doc, 2.0, soft_fill);
            painter.rect_stroke(doc, 2.0, stroke, egui::StrokeKind::Inside);
            for (i, fy) in [0.28_f32, 0.52, 0.74].iter().enumerate() {
                let y = doc.top() + doc.height() * fy;
                let end_f = if i == 2 { 0.55 } else { 0.26 };
                painter.line_segment(
                    [
                        Pos2::new(doc.left() + r * 0.26, y),
                        Pos2::new(doc.right() - r * end_f, y),
                    ],
                    stroke2,
                );
            }
        }
        IconKind::Settings => {
            painter.circle_filled(c, r * 0.42, soft_fill);
            painter.circle_stroke(c, r * 0.42, stroke);
            for i in 0..6 {
                let a = i as f32 * std::f32::consts::TAU / 6.0;
                let dir = Vec2::new(a.cos(), a.sin());
                painter.line_segment([c + dir * (r * 0.52), c + dir * (r * 0.92)], stroke);
            }
            painter.circle_filled(c, sw * 0.85, secondary);
        }
        IconKind::Probe => {
            painter.circle_stroke(c, r * 0.56, stroke);
            painter.circle_filled(c, sw * 0.95, accent_alt);
            for (p0, p1) in [
                (
                    Pos2::new(c.x - r * 0.95, c.y),
                    Pos2::new(c.x - r * 0.28, c.y),
                ),
                (
                    Pos2::new(c.x + r * 0.28, c.y),
                    Pos2::new(c.x + r * 0.95, c.y),
                ),
                (
                    Pos2::new(c.x, c.y - r * 0.95),
                    Pos2::new(c.x, c.y - r * 0.28),
                ),
                (
                    Pos2::new(c.x, c.y + r * 0.28),
                    Pos2::new(c.x, c.y + r * 0.95),
                ),
            ] {
                painter.line_segment([p0, p1], stroke2);
            }
        }
        IconKind::Vortex => {
            let pts: Vec<Pos2> = (0..=20)
                .map(|i| {
                    let t = i as f32 / 20.0;
                    let a = t * std::f32::consts::TAU * 1.45;
                    let rad = r * (0.14 + 0.80 * t);
                    Pos2::new(c.x + rad * a.cos(), c.y + rad * a.sin())
                })
                .collect();
            painter.add(egui::Shape::line(pts, stroke));
            painter.circle_filled(c, sw * 0.9, secondary);
        }
        IconKind::ChevronRight => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.30, c.y - r * 0.55),
                    Pos2::new(c.x + r * 0.35, c.y),
                    Pos2::new(c.x - r * 0.30, c.y + r * 0.55),
                ],
                stroke,
            ));
        }
        IconKind::ChevronDown => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.55, c.y - r * 0.30),
                    Pos2::new(c.x, c.y + r * 0.35),
                    Pos2::new(c.x + r * 0.55, c.y - r * 0.30),
                ],
                stroke,
            ));
        }
        IconKind::Book => {
            let cover = Rect::from_center_size(c, Vec2::new(r * 1.66, r * 1.84));
            painter.rect_filled(cover, 2.0, soft_fill);
            painter.rect_stroke(cover, 2.0, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    Pos2::new(c.x, cover.top() + 1.0),
                    Pos2::new(c.x, cover.bottom() - 1.0),
                ],
                stroke,
            );
            for dy in [-r * 0.32, r * 0.08] {
                painter.line_segment(
                    [
                        Pos2::new(cover.left() + r * 0.25, c.y + dy),
                        Pos2::new(c.x - r * 0.16, c.y + dy),
                    ],
                    stroke2,
                );
                painter.line_segment(
                    [
                        Pos2::new(c.x + r * 0.16, c.y + dy),
                        Pos2::new(cover.right() - r * 0.25, c.y + dy),
                    ],
                    stroke2,
                );
            }
        }
        IconKind::Materials => {
            // Layered metallic/fluid cube swatches (amber + blue)
            let b1 = Rect::from_center_size(
                Pos2::new(c.x - r * 0.28, c.y + r * 0.20),
                Vec2::splat(r * 0.96),
            );
            let b2 = Rect::from_center_size(
                Pos2::new(c.x + r * 0.28, c.y - r * 0.22),
                Vec2::splat(r * 0.96),
            );
            painter.rect_filled(
                b2,
                2.0,
                Color32::from_rgba_unmultiplied(0x3B, 0x82, 0xF6, 120),
            );
            painter.rect_stroke(
                b2,
                2.0,
                Stroke::new(sw, accent_alt),
                egui::StrokeKind::Inside,
            );
            painter.rect_filled(b1, 2.0, soft_fill);
            painter.rect_stroke(b1, 2.0, stroke, egui::StrokeKind::Inside);
        }
        IconKind::Streamlines => {
            for (k, dy) in [-r * 0.54, 0.0, r * 0.54].iter().enumerate() {
                let pts: Vec<Pos2> = (0..=10)
                    .map(|i| {
                        let t = i as f32 / 10.0;
                        let x = c.x - r * 0.92 + 1.84 * r * t;
                        let bump = (-((t - 0.5) * 4.2).powi(2)).exp() * r * 0.36;
                        Pos2::new(x, c.y + dy - bump * if *dy < 0.0 { 1.0 } else { 0.65 })
                    })
                    .collect();
                painter.add(egui::Shape::line(
                    pts,
                    if k == 1 { stroke } else { stroke2 },
                ));
            }
            painter.circle_filled(Pos2::new(c.x + r * 0.72, c.y), sw * 0.9, secondary);
        }
        IconKind::Airfoil => {
            let pts: Vec<Pos2> = vec![
                Pos2::new(c.x - r * 0.90, c.y + r * 0.14),
                Pos2::new(c.x - r * 0.56, c.y - r * 0.34),
                Pos2::new(c.x + r * 0.10, c.y - r * 0.28),
                Pos2::new(c.x + r * 0.92, c.y + r * 0.12),
                Pos2::new(c.x + r * 0.10, c.y + r * 0.26),
                Pos2::new(c.x - r * 0.60, c.y + r * 0.36),
            ];
            painter.add(egui::Shape::convex_polygon(
                pts.clone(),
                soft_fill,
                Stroke::NONE,
            ));
            painter.add(egui::Shape::closed_line(pts, stroke));
            // Lift arrow above quarter chord
            let lx = c.x - r * 0.24;
            painter.line_segment(
                [Pos2::new(lx, c.y - r * 0.32), Pos2::new(lx, c.y - r * 0.88)],
                Stroke::new(sw, Color32::from_rgb(0x34, 0xD3, 0x99)),
            );
            painter.line_segment(
                [
                    Pos2::new(lx, c.y - r * 0.88),
                    Pos2::new(lx - r * 0.20, c.y - r * 0.62),
                ],
                Stroke::new(sw, Color32::from_rgb(0x34, 0xD3, 0x99)),
            );
            painter.line_segment(
                [
                    Pos2::new(lx, c.y - r * 0.88),
                    Pos2::new(lx + r * 0.20, c.y - r * 0.62),
                ],
                Stroke::new(sw, Color32::from_rgb(0x34, 0xD3, 0x99)),
            );
        }
        IconKind::Thermal => {
            // Thermometer bulb + stem + rising wave
            let stem = Rect::from_min_max(
                Pos2::new(c.x - r * 0.34, c.y - r * 0.86),
                Pos2::new(c.x - r * 0.02, c.y + r * 0.42),
            );
            painter.rect_filled(stem, 2.0, soft_fill);
            painter.rect_stroke(stem, 2.0, stroke, egui::StrokeKind::Inside);
            let bulb = Pos2::new(c.x - r * 0.18, c.y + r * 0.56);
            painter.circle_filled(bulb, r * 0.34, primary);
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.18, c.y - r * 0.32),
                    Pos2::new(c.x - r * 0.18, c.y + r * 0.42),
                ],
                Stroke::new(sw * 1.1, secondary),
            );
            for dx in [r * 0.36, r * 0.68] {
                let pts: Vec<Pos2> = (0..=6)
                    .map(|i| {
                        let t = i as f32 / 6.0;
                        Pos2::new(
                            c.x + dx + (t * std::f32::consts::TAU).sin() * r * 0.10,
                            c.y + r * 0.45 - t * r * 1.05,
                        )
                    })
                    .collect();
                painter.add(egui::Shape::line(pts, stroke2));
            }
        }
        IconKind::Compressible => {
            // Converging-diverging De Laval nozzle + coral normal shock line
            let top = vec![
                Pos2::new(c.x - r * 0.90, c.y - r * 0.68),
                Pos2::new(c.x - r * 0.15, c.y - r * 0.28),
                Pos2::new(c.x + r * 0.90, c.y - r * 0.72),
            ];
            let bot = vec![
                Pos2::new(c.x - r * 0.90, c.y + r * 0.68),
                Pos2::new(c.x - r * 0.15, c.y + r * 0.28),
                Pos2::new(c.x + r * 0.90, c.y + r * 0.72),
            ];
            painter.add(egui::Shape::line(top, stroke));
            painter.add(egui::Shape::line(bot, stroke));
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.34, c.y - r * 0.50),
                    Pos2::new(c.x + r * 0.34, c.y + r * 0.50),
                ],
                Stroke::new(sw * 1.3, Color32::from_rgb(0xF8, 0x71, 0x71)),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.66, c.y),
                    Pos2::new(c.x + r * 0.20, c.y),
                ],
                stroke2,
            );
        }
        IconKind::Sweep => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.80));
            for (k, amp) in [0.22_f32, 0.50, 0.78].iter().enumerate() {
                let pts: Vec<Pos2> = (0..=8)
                    .map(|i| {
                        let t = i as f32 / 8.0;
                        let x = b.left() + t * b.width();
                        let y = b.bottom() - b.height() * (0.14 + amp * t.powf(0.85));
                        Pos2::new(x, y)
                    })
                    .collect();
                let st = if k == 2 {
                    stroke
                } else if k == 1 {
                    stroke2
                } else {
                    Stroke::new(sw * 0.8, accent_alt)
                };
                painter.add(egui::Shape::line(pts, st));
            }
        }
        IconKind::Console => {
            let win = Rect::from_center_size(c, Vec2::new(r * 1.84, r * 1.52));
            painter.rect_filled(win, 2.5, soft_fill);
            painter.rect_stroke(win, 2.5, stroke, egui::StrokeKind::Inside);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(win.left() + r * 0.34, c.y - r * 0.26),
                    Pos2::new(win.left() + r * 0.72, c.y),
                    Pos2::new(win.left() + r * 0.34, c.y + r * 0.26),
                ],
                Stroke::new(sw * 1.1, Color32::from_rgb(0x34, 0xD3, 0x99)),
            ));
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.02, c.y + r * 0.26),
                    Pos2::new(win.right() - r * 0.32, c.y + r * 0.26),
                ],
                stroke2,
            );
        }
        IconKind::CutLine => {
            let box_r = Rect::from_center_size(c, Vec2::splat(r * 1.72));
            painter.rect_stroke(box_r, 1.5, stroke2, egui::StrokeKind::Inside);
            let p0 = Pos2::new(box_r.left() + r * 0.12, box_r.bottom() - r * 0.20);
            let p1 = Pos2::new(box_r.right() - r * 0.12, box_r.top() + r * 0.20);
            painter.line_segment([p0, p1], Stroke::new(sw * 1.2, amber));
            painter.circle_filled(p0, sw * 1.05, primary);
            painter.circle_filled(p1, sw * 1.05, primary);
        }
        IconKind::Pipe => {
            let outer_top = Pos2::new(c.x - r * 0.88, c.y - r * 0.42);
            let outer_bot = Pos2::new(c.x - r * 0.88, c.y + r * 0.42);
            let body = Rect::from_min_max(outer_top, Pos2::new(c.x + r * 0.88, outer_bot.y));
            painter.rect_filled(body, 2.0, soft_fill);
            painter.line_segment([outer_top, Pos2::new(c.x + r * 0.88, outer_top.y)], stroke);
            painter.line_segment([outer_bot, Pos2::new(c.x + r * 0.88, outer_bot.y)], stroke);
            // Parabolic velocity profile inside pipe
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.56, c.y),
                    Pos2::new(c.x + r * 0.62, c.y),
                ],
                Stroke::new(sw, accent_alt),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.62, c.y),
                    Pos2::new(c.x + r * 0.34, c.y - r * 0.20),
                ],
                Stroke::new(sw, accent_alt),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.62, c.y),
                    Pos2::new(c.x + r * 0.34, c.y + r * 0.20),
                ],
                Stroke::new(sw, accent_alt),
            );
        }
        IconKind::Cht => {
            // Split fluid (blue) + solid (amber) with interface bar
            let left = Rect::from_min_max(
                Pos2::new(c.x - r * 0.88, c.y - r * 0.72),
                Pos2::new(c.x - r * 0.04, c.y + r * 0.72),
            );
            let right = Rect::from_min_max(
                Pos2::new(c.x + r * 0.04, c.y - r * 0.72),
                Pos2::new(c.x + r * 0.88, c.y + r * 0.72),
            );
            painter.rect_filled(
                left,
                1.5,
                Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 90),
            );
            painter.rect_filled(right, 1.5, soft_fill);
            painter.rect_stroke(
                left,
                1.5,
                Stroke::new(sw, accent_alt),
                egui::StrokeKind::Inside,
            );
            painter.rect_stroke(right, 1.5, stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [
                    Pos2::new(c.x, c.y - r * 0.86),
                    Pos2::new(c.x, c.y + r * 0.86),
                ],
                Stroke::new(sw * 1.25, secondary),
            );
        }
        IconKind::CheckOk => {
            painter.circle_filled(c, r * 0.86, soft_fill);
            painter.circle_stroke(c, r * 0.86, stroke);
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.42, c.y + r * 0.04),
                    Pos2::new(c.x - r * 0.12, c.y + r * 0.36),
                ],
                Stroke::new(sw * 1.2, primary),
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.12, c.y + r * 0.36),
                    Pos2::new(c.x + r * 0.45, c.y - r * 0.32),
                ],
                Stroke::new(sw * 1.2, primary),
            );
        }
        IconKind::Cube3d => {
            // Isometric 3D wireframe cube with subtle top face fill
            let top = vec![
                Pos2::new(c.x, c.y - r * 0.88),
                Pos2::new(c.x + r * 0.78, c.y - r * 0.42),
                Pos2::new(c.x, c.y + r * 0.02),
                Pos2::new(c.x - r * 0.78, c.y - r * 0.42),
            ];
            painter.add(egui::Shape::convex_polygon(top, soft_fill, Stroke::NONE));
            let hex = vec![
                Pos2::new(c.x, c.y - r * 0.88),
                Pos2::new(c.x + r * 0.78, c.y - r * 0.42),
                Pos2::new(c.x + r * 0.78, c.y + r * 0.46),
                Pos2::new(c.x, c.y + r * 0.90),
                Pos2::new(c.x - r * 0.78, c.y + r * 0.46),
                Pos2::new(c.x - r * 0.78, c.y - r * 0.42),
            ];
            painter.add(egui::Shape::closed_line(hex, stroke));
            painter.line_segment(
                [
                    Pos2::new(c.x, c.y + r * 0.02),
                    Pos2::new(c.x, c.y + r * 0.90),
                ],
                stroke2,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.78, c.y - r * 0.42),
                    Pos2::new(c.x, c.y + r * 0.02),
                ],
                stroke2,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x + r * 0.78, c.y - r * 0.42),
                    Pos2::new(c.x, c.y + r * 0.02),
                ],
                stroke2,
            );
        }
        IconKind::Benchmark => {
            // Precision speedometer / throughput bar chart glyph
            let base_y = c.y + r * 0.72;
            painter.line_segment(
                [
                    Pos2::new(c.x - r * 0.82, base_y),
                    Pos2::new(c.x + r * 0.84, base_y),
                ],
                stroke,
            );
            let bars = [
                (-0.56_f32, 0.36_f32, secondary),
                (-0.14_f32, 0.62_f32, primary),
                (0.28_f32, 0.88_f32, accent_alt),
            ];
            for (bx, bh, col) in bars {
                let rect_b = Rect::from_min_max(
                    Pos2::new(c.x + r * bx, base_y - r * bh * 1.45),
                    Pos2::new(c.x + r * (bx + 0.28), base_y),
                );
                painter.rect_filled(rect_b, 1.5, col);
            }
            painter.circle_filled(Pos2::new(c.x + r * 0.42, c.y - r * 0.72), sw, amber);
        }
    }
}
