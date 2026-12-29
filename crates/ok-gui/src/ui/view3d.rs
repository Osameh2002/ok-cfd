//! Clean-Room lightweight **3D Orbit / Slice View** rendered purely with `egui::Painter`
//! (zero new crates — keeps `Cargo.lock` diff at 0 bytes!).
//!
//! Supports:
//! - Mathematical [`OrbitCamera`] (`yaw`, clamped `pitch` in `[-89°, +89°]`, `distance`, `target`)
//! - Standard view presets (`Iso`, `XY`, `XZ`, `YZ`, `Reset`) + left-drag orbit, right/middle pan,
//!   and scroll-wheel zoom
//! - Painter's-algorithm depth-sorted bounding wireframe & extruded 2D preview or native 3D cells
//! - Interactive **Slice Plane** (`X` / `Y` / `Z` axis + relative slider `0.0..=1.0`) colored by the
//!   live simulation scalar field, plus a rotating corner `XYZ` axis triad.

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::theme::Palette;
use crate::viewport::{colormap_turbo, FieldSnapshot};

/// Principal axis for the movable 3D slice plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SliceAxis {
    X,
    Y,
    #[default]
    Z,
}

impl SliceAxis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
}

/// Mathematical perspective orbit camera with `pitch` strictly clamped to `[-89°, +89°]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    pub yaw_rad: f64,
    pub pitch_rad: f64,
    pub distance: f64,
    pub target: [f64; 3],
    pub pan_px: [f32; 2],
    pub fov_rad: f64,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw_rad: 0.65,
            pitch_rad: 0.48,
            distance: 2.6,
            target: [0.5, 0.5, 0.15],
            pan_px: [0.0, 0.0],
            fov_rad: 42.0_f64.to_radians(),
        }
    }
}

const PITCH_LIMIT_DEG: f64 = 89.0;

impl OrbitCamera {
    /// Apply drag orbit deltas (`radians`), strictly clamping `pitch` within `[-89°, +89°]`.
    pub fn orbit(&mut self, dyaw: f64, dpitch: f64) {
        let lim = PITCH_LIMIT_DEG.to_radians();
        if dyaw.is_finite() {
            self.yaw_rad += dyaw;
        }
        if dpitch.is_finite() {
            self.pitch_rad = (self.pitch_rad + dpitch).clamp(-lim, lim);
        }
    }

    /// Zoom multiplicatively while preventing degenerate zero/infinite camera distance.
    pub fn zoom(&mut self, factor: f64) {
        if factor.is_finite() && factor > 0.0 {
            self.distance = (self.distance * factor).clamp(0.05, 500.0);
        }
    }

    /// Fit camera target and distance to an axis-aligned 3D bounding box.
    pub fn fit_bounds(&mut self, min_b: [f64; 3], max_b: [f64; 3]) {
        self.target = [
            0.5 * (min_b[0] + max_b[0]),
            0.5 * (min_b[1] + max_b[1]),
            0.5 * (min_b[2] + max_b[2]),
        ];
        let dx = (max_b[0] - min_b[0]).max(1e-6);
        let dy = (max_b[1] - min_b[1]).max(1e-6);
        let dz = (max_b[2] - min_b[2]).max(1e-6);
        let radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
        self.distance = (radius / (0.5 * self.fov_rad).tan() * 1.18).clamp(0.08, 500.0);
        self.pan_px = [0.0, 0.0];
    }

    /// Snap to a standard orthographic-style engineering viewpoint.
    pub fn set_preset_iso(&mut self) {
        self.yaw_rad = 0.65;
        self.pitch_rad = 0.48;
        self.pan_px = [0.0, 0.0];
    }
    pub fn set_preset_xy(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = 0.0;
        self.pan_px = [0.0, 0.0];
    }
    pub fn set_preset_xz(&mut self) {
        self.yaw_rad = 0.0;
        self.pitch_rad = -89.0_f64.to_radians();
        self.pan_px = [0.0, 0.0];
    }
    pub fn set_preset_yz(&mut self) {
        self.yaw_rad = 90.0_f64.to_radians();
        self.pitch_rad = 0.0;
        self.pan_px = [0.0, 0.0];
    }

    /// Compute camera basis `(eye, right, up, forward)` in right-handed world space.
    #[must_use]
    pub fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let cy = self.yaw_rad.cos();
        let sy = self.yaw_rad.sin();
        let cp = self.pitch_rad.cos();
        let sp = self.pitch_rad.sin();
        let eye = [
            self.target[0] + self.distance * cp * sy,
            self.target[1] + self.distance * sp,
            self.target[2] + self.distance * cp * cy,
        ];
        let fx = self.target[0] - eye[0];
        let fy = self.target[1] - eye[1];
        let fz = self.target[2] - eye[2];
        let fl = (fx * fx + fy * fy + fz * fz).sqrt().max(1e-12);
        let fwd = [fx / fl, fy / fl, fz / fl];
        let world_up = if fwd[1].abs() > 0.99 {
            [0.0, 0.0, -1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let rx = fwd[1] * world_up[2] - fwd[2] * world_up[1];
        let ry = fwd[2] * world_up[0] - fwd[0] * world_up[2];
        let rz = fwd[0] * world_up[1] - fwd[1] * world_up[0];
        let rl = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-12);
        let right = [rx / rl, ry / rl, rz / rl];
        let up = [
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ];
        (eye, right, up, fwd)
    }

    /// Project a 3D world point onto 2D viewport pixel coordinates + positive camera depth.
    #[must_use]
    pub fn project(&self, p: [f64; 3], rect: Rect) -> Option<(Pos2, f64)> {
        let (eye, right, up, fwd) = self.basis();
        let vx = p[0] - eye[0];
        let vy = p[1] - eye[1];
        let vz = p[2] - eye[2];
        let z_cam = vx * fwd[0] + vy * fwd[1] + vz * fwd[2];
        if !z_cam.is_finite() || z_cam <= 1e-4 {
            return None;
        }
        let x_cam = vx * right[0] + vy * right[1] + vz * right[2];
        let y_cam = vx * up[0] + vy * up[1] + vz * up[2];
        let f = 0.5 * f64::from(rect.height().min(rect.width()).max(1.0))
            / (0.5 * self.fov_rad).tan().max(1e-6);
        let sx = rect.center().x + self.pan_px[0] + (x_cam / z_cam * f) as f32;
        let sy = rect.center().y + self.pan_px[1] - (y_cam / z_cam * f) as f32;
        (sx.is_finite() && sy.is_finite()).then_some((Pos2::new(sx, sy), z_cam))
    }
}

/// One colored quad on a 3D slice plane (also used directly in unit/regression tests).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceSample {
    pub center: [f64; 3],
    pub value: f64,
    pub norm_t: f64,
}

/// Persistent GUI state for the 3D Orbit / Slice viewer.
#[derive(Debug, Clone)]
pub struct View3dState {
    pub enabled: bool,
    pub camera: OrbitCamera,
    pub slice_axis: SliceAxis,
    pub slice_pos: f32,
    pub show_box: bool,
    fitted_key: Option<String>,
}

impl Default for View3dState {
    fn default() -> Self {
        Self {
            enabled: false,
            camera: OrbitCamera::default(),
            slice_axis: SliceAxis::Z,
            slice_pos: 0.5,
            show_box: true,
            fitted_key: None,
        }
    }
}

/// Extract world bounding box `(min, max)` from a [`FieldSnapshot`], extruding thin 2D slabs
/// along `Z` by `0.25 * max(Lx, Ly)` for intuitive 3D visualization.
#[must_use]
pub fn snapshot_bounds_3d(snap: &FieldSnapshot) -> ([f64; 3], [f64; 3], bool) {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for i in 0..snap.mesh.n_nodes() {
        mn[0] = mn[0].min(snap.mesh.nodes_x[i]);
        mn[1] = mn[1].min(snap.mesh.nodes_y[i]);
        mn[2] = mn[2].min(snap.mesh.nodes_z[i]);
        mx[0] = mx[0].max(snap.mesh.nodes_x[i]);
        mx[1] = mx[1].max(snap.mesh.nodes_y[i]);
        mx[2] = mx[2].max(snap.mesh.nodes_z[i]);
    }
    if !mn[0].is_finite() {
        return ([0.0, 0.0, 0.0], [1.0, 1.0, 0.25], false);
    }
    let lx = (mx[0] - mn[0]).max(1e-6);
    let ly = (mx[1] - mn[1]).max(1e-6);
    let lz = mx[2] - mn[2];
    let is_extruded_2d = lz < 0.02 * lx.max(ly);
    if is_extruded_2d {
        let mid_z = 0.5 * (mn[2] + mx[2]);
        let half = 0.15 * lx.max(ly);
        mn[2] = mid_z - half;
        mx[2] = mid_z + half;
    }
    (mn, mx, is_extruded_2d)
}

/// Extract slice-plane samples along `axis` at relative position `pos in [0, 1]` from a snapshot.
#[must_use]
pub fn extract_slice_samples(
    snap: &FieldSnapshot,
    axis: SliceAxis,
    pos: f64,
    values: &[f64],
) -> Vec<SliceSample> {
    let (mn, mx, is_2d) = snapshot_bounds_3d(snap);
    let ai = match axis {
        SliceAxis::X => 0,
        SliceAxis::Y => 1,
        SliceAxis::Z => 2,
    };
    let p = pos.clamp(0.0, 1.0);
    let coord = mn[ai] + p * (mx[ai] - mn[ai]);
    let n = snap.mesh.n_cells.min(values.len());
    let mut best_dist = f64::INFINITY;
    for c in 0..n {
        if values[c].is_finite() {
            let v = match axis {
                SliceAxis::X => snap.mesh.cell_centers_x[c],
                SliceAxis::Y => snap.mesh.cell_centers_y[c],
                SliceAxis::Z => snap.mesh.cell_centers_z[c],
            };
            best_dist = best_dist.min((v - coord).abs());
        }
    }
    let tol = (0.08 * (mx[ai] - mn[ai]).max(1e-9)).max(best_dist + 1e-6);
    let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut picked = Vec::new();
    for c in 0..n {
        let cc = [
            snap.mesh.cell_centers_x[c],
            snap.mesh.cell_centers_y[c],
            snap.mesh.cell_centers_z[c],
        ];
        let match_slice = if is_2d && axis == SliceAxis::Z {
            true
        } else {
            (cc[ai] - coord).abs() <= tol
        };
        if match_slice && values[c].is_finite() {
            vmin = vmin.min(values[c]);
            vmax = vmax.max(values[c]);
            let mut center = cc;
            if is_2d && axis == SliceAxis::Z {
                center[2] = coord;
            }
            picked.push((center, values[c]));
        }
    }
    if picked.is_empty() {
        return Vec::new();
    }
    let span = (vmax - vmin).max(1e-12);
    picked
        .into_iter()
        .map(|(center, value)| SliceSample {
            center,
            value,
            norm_t: ((value - vmin) / span).clamp(0.0, 1.0),
        })
        .collect()
}

/// Logical Persian labels rendered inside the 3D view (`fa_bidi` single-pass tested).
#[must_use]
pub fn view3d_raw_fa_labels() -> Vec<&'static str> {
    vec!["نمای سه‌بعدی", "صفحه برش", "بازنشانی نما"]
}

/// Render the interactive 3D Orbit / Slice canvas inside `ui` using pure `egui::Painter`.
pub fn draw_view3d_canvas(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    st: &mut View3dState,
    snap: Option<&FieldSnapshot>,
) {
    let Some(snap) = snap else {
        ui.label(lang.t(
            "Load or run a case to inspect in 3D.",
            "برای نمایش سه‌بعدی یک کیس را بارگذاری یا حل کنید.",
        ));
        return;
    };
    let (mn, mx, is_extruded_2d) = snapshot_bounds_3d(snap);
    if st.fitted_key.as_deref() != Some(snap.case_label.as_str()) {
        st.camera.fit_bounds(mn, mx);
        st.fitted_key = Some(snap.case_label.clone());
    }

    // Compact 3D control toolbar
    ui.horizontal_wrapped(|ui| {
        for (lbl, mode) in [
            ("Iso", 0),
            ("XY", 1),
            ("XZ", 2),
            ("YZ", 3),
            (&lang.t("Reset", "بازنشانی نما"), 4),
        ] {
            if ui.small_button(lbl).clicked() {
                match mode {
                    0 => st.camera.set_preset_iso(),
                    1 => st.camera.set_preset_xy(),
                    2 => st.camera.set_preset_xz(),
                    3 => st.camera.set_preset_yz(),
                    _ => {
                        st.camera.fit_bounds(mn, mx);
                        st.camera.set_preset_iso();
                    }
                }
            }
        }
        ui.separator();
        ui.label(
            RichText::new(lang.t("Slice:", "صفحه برش:"))
                .small()
                .color(pal.text_secondary),
        );
        for ax in SliceAxis::ALL {
            ui.selectable_value(&mut st.slice_axis, ax, ax.label());
        }
        ui.add(egui::Slider::new(&mut st.slice_pos, 0.0..=1.0).text("pos"));
        ui.checkbox(&mut st.show_box, "Box");
        if is_extruded_2d {
            ui.label(
                RichText::new(lang.t("(2D extruded preview)", "(پیش‌نمایش اکسترودشده دوبعدی)"))
                    .small()
                    .color(pal.accent_text),
            );
        }
    });

    let avail = Vec2::new(ui.available_width().max(260.0), 340.0);
    let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
    if resp.dragged_by(egui::PointerButton::Primary) {
        let d = resp.drag_delta();
        st.camera
            .orbit(f64::from(-d.x) * 0.008, f64::from(d.y) * 0.008);
    } else if resp.dragged_by(egui::PointerButton::Secondary)
        || resp.dragged_by(egui::PointerButton::Middle)
    {
        let d = resp.drag_delta();
        st.camera.pan_px[0] += d.x;
        st.camera.pan_px[1] += d.y;
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.raw_scroll_delta.y);
        if scroll.abs() > 0.1 {
            let factor = if scroll > 0.0 { 0.90 } else { 1.11 };
            st.camera.zoom(factor);
        }
    }

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(6), pal.canvas_bg);
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Inside,
    );

    // Build scalar values (|u|) and extract slice samples
    let umag: Vec<f64> = (0..snap.mesh.n_cells)
        .map(|c| (snap.ux[c] * snap.ux[c] + snap.uy[c] * snap.uy[c]).sqrt())
        .collect();
    let mut samples = extract_slice_samples(snap, st.slice_axis, f64::from(st.slice_pos), &umag);
    // Painter's algorithm: draw farthest points first
    samples.sort_by(|a, b| {
        let za = st.camera.project(a.center, rect).map_or(0.0, |v| v.1);
        let zb = st.camera.project(b.center, rect).map_or(0.0, |v| v.1);
        zb.total_cmp(&za)
    });

    // Translucent slice plane quad outline
    let sp = f64::from(st.slice_pos.clamp(0.0, 1.0));
    let plane_corners = match st.slice_axis {
        SliceAxis::X => {
            let x = mn[0] + sp * (mx[0] - mn[0]);
            [
                [x, mn[1], mn[2]],
                [x, mx[1], mn[2]],
                [x, mx[1], mx[2]],
                [x, mn[1], mx[2]],
            ]
        }
        SliceAxis::Y => {
            let y = mn[1] + sp * (mx[1] - mn[1]);
            [
                [mn[0], y, mn[2]],
                [mx[0], y, mn[2]],
                [mx[0], y, mx[2]],
                [mn[0], y, mx[2]],
            ]
        }
        SliceAxis::Z => {
            let z = mn[2] + sp * (mx[2] - mn[2]);
            [
                [mn[0], mn[1], z],
                [mx[0], mn[1], z],
                [mx[0], mx[1], z],
                [mn[0], mx[1], z],
            ]
        }
    };
    let projected_plane: Vec<Pos2> = plane_corners
        .iter()
        .filter_map(|&p| st.camera.project(p, rect).map(|v| v.0))
        .collect();
    if projected_plane.len() == 4 {
        painter.add(egui::Shape::convex_polygon(
            projected_plane.clone(),
            Color32::from_rgba_unmultiplied(14, 165, 233, 28),
            Stroke::new(1.3_f32, Color32::from_rgb(56, 189, 248)),
        ));
    }

    // Draw depth-sorted scalar field glyphs on slice
    let pt_r = if samples.len() > 2000 {
        2.8_f32
    } else {
        4.2_f32
    };
    for s in &samples {
        if let Some((pos, _)) = st.camera.project(s.center, rect) {
            if rect.contains(pos) {
                let rgb = colormap_turbo(s.norm_t);
                painter.circle_filled(pos, pt_r, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
            }
        }
    }

    // Bounding wireframe box
    if st.show_box {
        let c = [
            [mn[0], mn[1], mn[2]],
            [mx[0], mn[1], mn[2]],
            [mx[0], mx[1], mn[2]],
            [mn[0], mx[1], mn[2]],
            [mn[0], mn[1], mx[2]],
            [mx[0], mn[1], mx[2]],
            [mx[0], mx[1], mx[2]],
            [mn[0], mx[1], mx[2]],
        ];
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let st_line = Stroke::new(1.1_f32, pal.text_secondary);
        for (a, b) in edges {
            if let (Some((pa, _)), Some((pb, _))) =
                (st.camera.project(c[a], rect), st.camera.project(c[b], rect))
            {
                painter.line_segment([pa, pb], st_line);
            }
        }
    }

    // Rotating corner XYZ axis triad inside a sleek glassmorphic badge
    let triad_c = Pos2::new(rect.left() + 44.0, rect.bottom() - 44.0);
    painter.circle_filled(triad_c, 34.0, pal.tooltip_bg);
    painter.circle_stroke(triad_c, 34.0, Stroke::new(0.85_f32, pal.border));
    let (_, right, up, _) = st.camera.basis();
    for (dir, col, name) in [
        ([1.0_f64, 0.0, 0.0], Color32::from_rgb(248, 113, 113), "X"),
        ([0.0, 1.0, 0.0], Color32::from_rgb(52, 211, 153), "Y"),
        ([0.0, 0.0, 1.0], Color32::from_rgb(56, 189, 248), "Z"),
    ] {
        let sx = (dir[0] * right[0] + dir[1] * right[1] + dir[2] * right[2]) as f32 * 22.0;
        let sy = -(dir[0] * up[0] + dir[1] * up[1] + dir[2] * up[2]) as f32 * 22.0;
        let tip = Pos2::new(triad_c.x + sx, triad_c.y + sy);
        painter.line_segment([triad_c, tip], Stroke::new(2.0_f32, col));
        painter.circle_filled(tip, 2.2, col);
        painter.text(
            tip + Vec2::new(sx.signum() * 5.0, sy.signum() * 5.0),
            egui::Align2::CENTER_CENTER,
            name,
            egui::FontId::monospace(9.5),
            col,
        );
    }
    painter.circle_filled(triad_c, 2.4, pal.text_primary);

    let hud = format!(
        "yaw={:.0}°  pitch={:.0}°  dist={:.2}  |  slice {} @ {:.2} ({} pts)",
        st.camera.yaw_rad.to_degrees(),
        st.camera.pitch_rad.to_degrees(),
        st.camera.distance,
        st.slice_axis.label(),
        st.slice_pos,
        samples.len()
    );
    let hud_w = (hud.len() as f32 * 6.0 + 16.0).min(rect.width() - 20.0);
    let hud_r = Rect::from_min_size(
        Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
        Vec2::new(hud_w, 20.0),
    );
    painter.rect_filled(hud_r, CornerRadius::same(5), pal.tooltip_bg);
    painter.rect_stroke(
        hud_r,
        CornerRadius::same(5),
        Stroke::new(0.8_f32, pal.border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(hud_r.left() + 8.0, hud_r.center().y),
        egui::Align2::LEFT_CENTER,
        hud,
        egui::FontId::monospace(10.0),
        pal.text_secondary,
    );
}
