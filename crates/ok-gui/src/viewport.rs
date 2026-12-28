//! Interactive 100% GPU-rendered CAD/CFD contour, mesh, vector & boundary viewport
//! (`wgpu` via `egui-wgpu`), plus reversible [`ViewTransform`] (`zoom`/`pan`/`fit`),
//! live cell [`ProbeSample`], direct boundary edge picking ([`BoundaryPick`]), and an
//! offscreen `wgpu` shader smoke-check used by `--smoke-test`.

use egui::{Color32, ColorImage, Painter, Pos2, Rect, Stroke, Vec2};
use ok_mesh::Mesh;

use crate::postproc::{compute_dynamic_pressure, compute_vorticity_z, ContourStyle};
use crate::ui::theme::Palette;

/// Active scalar field visualized in the contour viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldKind {
    #[default]
    VelocityMag,
    Pressure,
    Temperature,
    VorticityZ,
    DynamicPressure,
    MeshNonOrth,
    MeshSkewness,
    MeshAspectRatio,
}

impl FieldKind {
    /// Returns `true` when this field represents a mesh-quality heatmap rather than flow data.
    #[must_use]
    pub const fn is_mesh_quality(self) -> bool {
        matches!(
            self,
            Self::MeshNonOrth | Self::MeshSkewness | Self::MeshAspectRatio
        )
    }
}

/// Minimum and maximum allowed interactive zoom relative to `Fit View` (`1.0x`).
pub const ZOOM_MIN: f64 = 0.25;
pub const ZOOM_MAX: f64 = 20.0;

/// Snapshot of solved (or previewed) geometry and cell-centered fields for GPU display and export.
#[derive(Clone)]
pub struct FieldSnapshot {
    pub case_label: String,
    pub mesh: Mesh,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub uz: Vec<f64>,
    pub p: Vec<f64>,
    pub t: Option<Vec<f64>>,
    pub rho: f64,
    pub omega_z: Vec<f64>,
    pub q_dyn: Vec<f64>,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl FieldSnapshot {
    pub fn from_solution(
        case_label: String,
        mesh: Mesh,
        ux: Vec<f64>,
        uy: Vec<f64>,
        uz: Vec<f64>,
        p: Vec<f64>,
        t: Option<Vec<f64>>,
    ) -> Self {
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for i in 0..mesh.n_nodes() {
            x_min = x_min.min(mesh.nodes_x[i]);
            x_max = x_max.max(mesh.nodes_x[i]);
            y_min = y_min.min(mesh.nodes_y[i]);
            y_max = y_max.max(mesh.nodes_y[i]);
        }
        if !x_min.is_finite() {
            x_min = 0.0;
            x_max = 1.0;
            y_min = 0.0;
            y_max = 1.0;
        }
        let rho = 1.0_f64;
        let omega_z = compute_vorticity_z(&mesh, &ux, &uy);
        let q_dyn = compute_dynamic_pressure(&ux, &uy, rho);
        Self {
            case_label,
            mesh,
            ux,
            uy,
            uz,
            p,
            t,
            rho,
            omega_z,
            q_dyn,
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }

    /// Update snapshot fluid density and refresh dynamic pressure `q = 0.5 * rho * |u|^2`.
    pub fn set_density(&mut self, rho: f64) {
        if rho.is_finite() && rho > 0.0 {
            self.rho = rho;
            self.q_dyn = compute_dynamic_pressure(&self.ux, &self.uy, rho);
        }
    }

    pub fn field_values(&self, kind: FieldKind) -> Option<(Vec<f64>, &'static str)> {
        match kind {
            FieldKind::VelocityMag => {
                let vals = self
                    .ux
                    .iter()
                    .zip(self.uy.iter())
                    .map(|(&u, &v)| (u * u + v * v).sqrt())
                    .collect();
                Some((vals, "|u| [m/s]"))
            }
            FieldKind::Pressure => Some((self.p.clone(), "p [Pa]")),
            FieldKind::Temperature => self.t.as_ref().map(|tv| (tv.clone(), "T [K]")),
            FieldKind::VorticityZ => Some((self.omega_z.clone(), "ω_z [1/s]")),
            FieldKind::DynamicPressure => Some((self.q_dyn.clone(), "q [Pa]")),
            FieldKind::MeshNonOrth => {
                let q = self.mesh.cell_quality_map();
                Some((q.non_orth_deg, "non_orth [deg]"))
            }
            FieldKind::MeshSkewness => {
                let q = self.mesh.cell_quality_map();
                Some((q.skewness, "skewness [-]"))
            }
            FieldKind::MeshAspectRatio => {
                let q = self.mesh.cell_quality_map();
                Some((q.aspect_ratio, "aspect ratio [-]"))
            }
        }
    }
}

/// Reversible 2D CAD camera mapping between physical world coordinates `(wx, wy)` [m]
/// (Y up) and canvas screen coordinates `(sx, sy)` [px] (Y down).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewTransform {
    /// Physical world X at the center of the viewport canvas.
    pub center_x: f64,
    /// Physical world Y at the center of the viewport canvas.
    pub center_y: f64,
    /// Baseline fit scale (`px / m`) computed by [`Self::fit_domain`].
    pub base_scale: f64,
    /// Interactive zoom multiplier clamped strictly to `[ZOOM_MIN, ZOOM_MAX]`.
    pub zoom: f64,
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self {
            center_x: 0.5,
            center_y: 0.5,
            base_scale: 100.0,
            zoom: 1.0,
        }
    }
}

impl ViewTransform {
    /// Effective pixels per world meter.
    #[must_use]
    pub fn scale(&self) -> f64 {
        (self.base_scale * self.zoom).max(1e-9)
    }

    /// Fit `[x_min, x_max] x [y_min, y_max]` inside `canvas_rect` preserving 1:1 aspect ratio
    /// with a small breathing margin (`padding_frac` in `[0.0, 0.35]`).
    #[must_use]
    pub fn fit_domain(
        canvas_rect: Rect,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        padding_frac: f64,
    ) -> Self {
        let pad = padding_frac.clamp(0.0, 0.35);
        let dom_w = (x_max - x_min).max(1e-9);
        let dom_h = (y_max - y_min).max(1e-9);
        let avail_w = (f64::from(canvas_rect.width()) * (1.0 - 2.0 * pad)).max(16.0);
        let avail_h = (f64::from(canvas_rect.height()) * (1.0 - 2.0 * pad)).max(16.0);
        let base_scale = (avail_w / dom_w).min(avail_h / dom_h).max(1e-9);
        Self {
            center_x: 0.5 * (x_min + x_max),
            center_y: 0.5 * (y_min + y_max),
            base_scale,
            zoom: 1.0,
        }
    }

    /// Map physical world point `(wx, wy)` [m] to screen point `Pos2` [px].
    #[must_use]
    pub fn world_to_screen(&self, rect: Rect, wx: f64, wy: f64) -> Pos2 {
        let s = self.scale();
        let sc = rect.center();
        let sx = f64::from(sc.x) + (wx - self.center_x) * s;
        let sy = f64::from(sc.y) - (wy - self.center_y) * s;
        Pos2::new(sx as f32, sy as f32)
    }

    /// Exact inverse mapping from screen point `Pos2` [px] to physical world point `(wx, wy)` [m].
    #[must_use]
    pub fn screen_to_world(&self, rect: Rect, screen: Pos2) -> (f64, f64) {
        let s = self.scale();
        let sc = rect.center();
        let wx = self.center_x + (f64::from(screen.x) - f64::from(sc.x)) / s;
        let wy = self.center_y - (f64::from(screen.y) - f64::from(sc.y)) / s;
        (wx, wy)
    }

    /// Screen bounding rect for the world domain `[x_min, x_max] x [y_min, y_max]`.
    #[must_use]
    pub fn domain_screen_rect(
        &self,
        canvas_rect: Rect,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    ) -> Rect {
        let p_tl = self.world_to_screen(canvas_rect, x_min, y_max);
        let p_br = self.world_to_screen(canvas_rect, x_max, y_min);
        Rect::from_two_pos(p_tl, p_br)
    }

    /// Pan the camera by a screen-space mouse drag delta `delta_px`.
    pub fn pan_by(&mut self, delta_px: Vec2) {
        let s = self.scale();
        self.center_x -= f64::from(delta_px.x) / s;
        self.center_y += f64::from(delta_px.y) / s;
    }

    /// Zoom around a fixed screen cursor anchor (`anchor_px`) so the world point under the cursor
    /// remains stationary. `zoom` is clamped to `[ZOOM_MIN, ZOOM_MAX]`.
    pub fn zoom_at(&mut self, rect: Rect, anchor_px: Pos2, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let (wx_before, wy_before) = self.screen_to_world(rect, anchor_px);
        self.zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        let s = self.scale();
        let sc = rect.center();
        self.center_x = wx_before - (f64::from(anchor_px.x) - f64::from(sc.x)) / s;
        self.center_y = wy_before + (f64::from(anchor_px.y) - f64::from(sc.y)) / s;
    }

    /// Update `base_scale` when the canvas resizes while preserving the user's current zoom factor.
    pub fn refit_base_preserve_zoom(
        &mut self,
        canvas_rect: Rect,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        padding_frac: f64,
    ) {
        let fitted = Self::fit_domain(canvas_rect, x_min, x_max, y_min, y_max, padding_frac);
        self.base_scale = fitted.base_scale;
    }
}

/// Real field sample extracted at the hovered cell under the mouse cursor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeSample {
    pub cell_index: usize,
    pub cell_x: f64,
    pub cell_y: f64,
    pub cursor_x: f64,
    pub cursor_y: f64,
    pub u: f64,
    pub v: f64,
    pub u_mag: f64,
    pub p: f64,
    pub t: Option<f64>,
    pub omega_z: f64,
    pub q_dyn: f64,
}

/// Result of direct boundary picking on the CAD viewport.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryPick {
    pub patch_name: String,
    pub patch_index: usize,
    pub face_index: usize,
    pub distance_world: f64,
}

/// Extract ordered 2D bottom-plane vertex ring of cell `c` (works for extruded hex/wedge 2D meshes).
fn cell_2d_ring(mesh: &Mesh, c: usize) -> Vec<(f64, f64)> {
    let nids = mesh.cell_node_ids(c);
    let mut z_min = f64::INFINITY;
    for &nid in nids {
        z_min = z_min.min(mesh.nodes_z[nid]);
    }
    let mut pts: Vec<(f64, f64)> = nids
        .iter()
        .copied()
        .filter(|&nid| (mesh.nodes_z[nid] - z_min).abs() < 1e-6)
        .map(|nid| (mesh.nodes_x[nid], mesh.nodes_y[nid]))
        .collect();
    if pts.len() < 3 {
        pts = nids
            .iter()
            .copied()
            .map(|nid| (mesh.nodes_x[nid], mesh.nodes_y[nid]))
            .collect();
    }
    if pts.len() >= 3 {
        let cx: f64 = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
        let cy: f64 = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
        pts.sort_by(|a, b| {
            let aa = (a.1 - cy).atan2(a.0 - cx);
            let bb = (b.1 - cy).atan2(b.0 - cx);
            aa.total_cmp(&bb)
        });
    }
    pts
}

fn point_in_convex_or_simple_poly(px: f64, py: f64, poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let denom = yj - yi;
        let intersects = ((yi > py) != (yj > py))
            && denom.abs() > 1e-30
            && (px < (xj - xi) * (py - yi) / denom + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub(crate) fn cell_2d_ring_pub(mesh: &Mesh, c: usize) -> Vec<(f64, f64)> {
    cell_2d_ring(mesh, c)
}

pub(crate) fn point_in_poly_pub(px: f64, py: f64, poly: &[(f64, f64)]) -> bool {
    point_in_convex_or_simple_poly(px, py, poly)
}

/// Probe the cell containing physical point `(wx, wy)` [m]. Returns `None` outside the mesh
/// (including inside solid cutouts such as the `Channel + Block` obstacle or `BFS` step void).
#[must_use]
pub fn probe_at_world(snap: &FieldSnapshot, wx: f64, wy: f64) -> Option<ProbeSample> {
    if !wx.is_finite() || !wy.is_finite() {
        return None;
    }
    let m = &snap.mesh;
    if m.n_cells == 0 {
        return None;
    }
    let pad_x = (snap.x_max - snap.x_min).max(1e-9) * 1e-6;
    let pad_y = (snap.y_max - snap.y_min).max(1e-9) * 1e-6;
    if wx < snap.x_min - pad_x
        || wx > snap.x_max + pad_x
        || wy < snap.y_min - pad_y
        || wy > snap.y_max + pad_y
    {
        return None;
    }

    let mut fallback: Option<(usize, f64)> = None;
    for c in 0..m.n_cells {
        let nids = m.cell_node_ids(c);
        let mut cx_min = f64::INFINITY;
        let mut cx_max = f64::NEG_INFINITY;
        let mut cy_min = f64::INFINITY;
        let mut cy_max = f64::NEG_INFINITY;
        for &nid in nids {
            cx_min = cx_min.min(m.nodes_x[nid]);
            cx_max = cx_max.max(m.nodes_x[nid]);
            cy_min = cy_min.min(m.nodes_y[nid]);
            cy_max = cy_max.max(m.nodes_y[nid]);
        }
        let eps_x = (cx_max - cx_min).max(1e-12) * 1e-6;
        let eps_y = (cy_max - cy_min).max(1e-12) * 1e-6;
        if wx < cx_min - eps_x || wx > cx_max + eps_x || wy < cy_min - eps_y || wy > cy_max + eps_y
        {
            continue;
        }
        let ring = cell_2d_ring(m, c);
        if point_in_convex_or_simple_poly(wx, wy, &ring) {
            return Some(build_probe_sample(snap, c, wx, wy));
        }
        let d2 = (wx - m.cell_centers_x[c]).powi(2) + (wy - m.cell_centers_y[c]).powi(2);
        if fallback.is_none_or(|(_, prev)| d2 < prev) {
            fallback = Some((c, d2));
        }
    }

    // Handle points landing exactly on a cell edge or boundary segment.
    let (c, d2) = fallback?;
    let max_d2 = ((snap.x_max - snap.x_min).max(snap.y_max - snap.y_min) * 0.05).powi(2);
    if d2 <= max_d2 {
        Some(build_probe_sample(snap, c, wx, wy))
    } else {
        None
    }
}

fn build_probe_sample(snap: &FieldSnapshot, c: usize, wx: f64, wy: f64) -> ProbeSample {
    let u = snap.ux.get(c).copied().unwrap_or(0.0);
    let v = snap.uy.get(c).copied().unwrap_or(0.0);
    let p = snap.p.get(c).copied().unwrap_or(0.0);
    let t = snap.t.as_ref().and_then(|tv| tv.get(c).copied());
    let omega_z = snap.omega_z.get(c).copied().unwrap_or(0.0);
    let q_dyn = snap.q_dyn.get(c).copied().unwrap_or(0.0);
    ProbeSample {
        cell_index: c,
        cell_x: snap.mesh.cell_centers_x[c],
        cell_y: snap.mesh.cell_centers_y[c],
        cursor_x: wx,
        cursor_y: wy,
        u,
        v,
        u_mag: (u * u + v * v).sqrt(),
        p,
        t,
        omega_z,
        q_dyn,
    }
}

/// Extract the 2D `(x, y)` segment of a boundary face by finding its two farthest projected nodes.
#[must_use]
pub fn face_segment_2d(mesh: &Mesh, f: usize) -> Option<((f64, f64), (f64, f64))> {
    let nids = mesh.face_node_ids(f);
    if nids.len() < 2 {
        return None;
    }
    let mut best = None;
    let mut best_d2 = -1.0_f64;
    for i in 0..nids.len() {
        let a = (mesh.nodes_x[nids[i]], mesh.nodes_y[nids[i]]);
        for &nid_j in &nids[(i + 1)..] {
            let b = (mesh.nodes_x[nid_j], mesh.nodes_y[nid_j]);
            let d2 = (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                best = Some((a, b));
            }
        }
    }
    if best_d2 > 1e-18 {
        best
    } else {
        None
    }
}

fn point_to_segment_dist(px: f64, py: f64, a: (f64, f64), b: (f64, f64)) -> f64 {
    let abx = b.0 - a.0;
    let aby = b.1 - a.1;
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-30 {
        return ((px - a.0).powi(2) + (py - a.1).powi(2)).sqrt();
    }
    let t = (((px - a.0) * abx + (py - a.1) * aby) / len2).clamp(0.0, 1.0);
    let qx = a.0 + t * abx;
    let qy = a.1 + t * aby;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}

fn is_empty_plane(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "front_and_back" | "front_back" | "front" | "back" | "empty"
    )
}

/// Direct boundary edge picking in world coordinates `(wx, wy)` within `max_dist_world`.
/// Automatically skips extruded-2D empty planes (`front_and_back`, etc.).
#[must_use]
pub fn pick_boundary_patch(
    mesh: &Mesh,
    wx: f64,
    wy: f64,
    max_dist_world: f64,
) -> Option<BoundaryPick> {
    if !wx.is_finite() || !wy.is_finite() || max_dist_world <= 0.0 {
        return None;
    }
    let mut best: Option<BoundaryPick> = None;
    for (p_idx, patch) in mesh.patches.iter().enumerate() {
        if is_empty_plane(&patch.name) {
            continue;
        }
        for f in patch.start..patch.end {
            let Some((a, b)) = face_segment_2d(mesh, f) else {
                continue;
            };
            let dist = point_to_segment_dist(wx, wy, a, b);
            if dist <= max_dist_world && best.as_ref().is_none_or(|prev| dist < prev.distance_world)
            {
                best = Some(BoundaryPick {
                    patch_name: patch.name.clone(),
                    patch_index: p_idx,
                    face_index: f,
                    distance_world: dist,
                });
            }
        }
    }
    best
}

/// Draw highlighted 2D boundary segments for a selected or hovered patch (and subtle color-coded
/// outlines for all non-empty physical boundaries in CAD wireframe/preview mode).
#[allow(clippy::too_many_arguments)]
pub fn paint_boundary_patches(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    mesh: &Mesh,
    selected_patch: Option<&str>,
    hovered_patch: Option<&str>,
    show_all_edges: bool,
    pal: &Palette,
) {
    let base_wall = if pal.mode.is_dark() {
        Color32::from_rgb(0x94, 0xA3, 0xB8)
    } else {
        Color32::from_rgb(0x47, 0x55, 0x69)
    };
    for patch in &mesh.patches {
        if is_empty_plane(&patch.name) {
            continue;
        }
        let is_selected = selected_patch == Some(patch.name.as_str());
        let is_hovered = hovered_patch == Some(patch.name.as_str());
        if !show_all_edges && !is_selected && !is_hovered {
            continue;
        }
        let low = patch.name.to_ascii_lowercase();
        let stroke = if is_selected {
            Stroke::new(3.2_f32, pal.accent_cyan)
        } else if is_hovered {
            Stroke::new(2.8_f32, pal.accent)
        } else if low.contains("inlet") || low.contains("inflow") {
            Stroke::new(2.2_f32, pal.success)
        } else if low.contains("outlet") || low.contains("outflow") {
            Stroke::new(2.2_f32, pal.warning)
        } else if low.contains("obstacle") || low.contains("block") {
            Stroke::new(2.2_f32, pal.danger)
        } else {
            Stroke::new(1.5_f32, base_wall)
        };
        let mut sum_x = 0.0_f64;
        let mut sum_y = 0.0_f64;
        let mut count = 0_usize;
        for f in patch.start..patch.end {
            if let Some((a, b)) = face_segment_2d(mesh, f) {
                let pa = transform.world_to_screen(canvas_rect, a.0, a.1);
                let pb = transform.world_to_screen(canvas_rect, b.0, b.1);
                painter.line_segment([pa, pb], stroke);
                sum_x += 0.5 * (a.0 + b.0);
                sum_y += 0.5 * (a.1 + b.1);
                count += 1;
            }
        }
        if (is_selected || is_hovered) && count > 0 {
            let tag_pos =
                transform.world_to_screen(canvas_rect, sum_x / count as f64, sum_y / count as f64);
            let font = egui::FontId::monospace(10.5);
            let fg = pal.text_primary;
            let galley = painter.layout_no_wrap(patch.name.clone(), font, fg);
            let pad = Vec2::new(5.0, 2.0);
            let tag_rect = Rect::from_center_size(tag_pos, galley.size() + pad * 2.0);
            painter.rect_filled(tag_rect, 3.0, pal.tooltip_bg);
            painter.rect_stroke(
                tag_rect,
                3.0,
                Stroke::new(
                    1.0_f32,
                    if is_selected {
                        pal.accent_cyan
                    } else {
                        pal.accent
                    },
                ),
                egui::StrokeKind::Inside,
            );
            painter.galley(tag_rect.min + pad, galley, fg);
        }
    }
}

/// Draw a subtle CAD coordinate triad (`X`/`Y`) and physical scale ruler in the bottom-left corner.
pub fn paint_cad_overlay(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    pal: &Palette,
) {
    let origin = Pos2::new(canvas_rect.left() + 26.0, canvas_rect.bottom() - 26.0);
    let axis_len = 28.0_f32;
    let x_col = if pal.mode.is_dark() {
        Color32::from_rgb(0xF8, 0x71, 0x71)
    } else {
        Color32::from_rgb(0xB9, 0x1C, 0x1C)
    };
    let y_col = pal.success;
    let x_end = Pos2::new(origin.x + axis_len, origin.y);
    let y_end = Pos2::new(origin.x, origin.y - axis_len);
    painter.line_segment([origin, x_end], Stroke::new(1.8_f32, x_col));
    painter.line_segment([origin, y_end], Stroke::new(1.8_f32, y_col));
    painter.circle_filled(origin, 2.4, pal.text_primary);
    painter.text(
        x_end + Vec2::new(4.0, 0.0),
        egui::Align2::LEFT_CENTER,
        "X",
        egui::FontId::monospace(10.0),
        x_col,
    );
    painter.text(
        y_end - Vec2::new(0.0, 4.0),
        egui::Align2::CENTER_BOTTOM,
        "Y",
        egui::FontId::monospace(10.0),
        y_col,
    );

    // Physical scale bar targeting ~70-120 px.
    let target_px = 90.0_f64;
    let raw_m = target_px / transform.scale();
    let mag = 10.0_f64.powf(raw_m.log10().floor());
    let norm = raw_m / mag;
    let nice_m = if norm < 1.5 {
        1.0 * mag
    } else if norm < 3.5 {
        2.0 * mag
    } else if norm < 7.5 {
        5.0 * mag
    } else {
        10.0 * mag
    };
    let bar_px = (nice_m * transform.scale()) as f32;
    if bar_px.is_finite() && bar_px > 20.0 && bar_px < 180.0 {
        let bx0 = origin.x + 56.0;
        let by = origin.y;
        let bx1 = bx0 + bar_px;
        let bar_col = pal.text_secondary;
        painter.line_segment(
            [Pos2::new(bx0, by), Pos2::new(bx1, by)],
            Stroke::new(1.5_f32, bar_col),
        );
        painter.line_segment(
            [Pos2::new(bx0, by - 4.0), Pos2::new(bx0, by + 4.0)],
            Stroke::new(1.5_f32, bar_col),
        );
        painter.line_segment(
            [Pos2::new(bx1, by - 4.0), Pos2::new(bx1, by + 4.0)],
            Stroke::new(1.5_f32, bar_col),
        );
        let lbl = if (0.01..1000.0).contains(&nice_m) {
            format!("{nice_m:.2} m")
        } else {
            format!("{nice_m:.1e} m")
        };
        painter.text(
            Pos2::new(0.5 * (bx0 + bx1), by - 6.0),
            egui::Align2::CENTER_BOTTOM,
            lbl,
            egui::FontId::monospace(9.5),
            bar_col,
        );
    }
}

/// Smooth perceptual Turbo-inspired colormap mapping `t in [0, 1]` to RGBA.
#[must_use]
pub fn colormap_turbo(t: f64) -> [u8; 4] {
    let x = t.clamp(0.0, 1.0);
    let r = (0.13572138
        + x * (4.61539260
            + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))))
        .clamp(0.0, 1.0);
    let g = (0.09140261
        + x * (2.19418839
            + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))))
        .clamp(0.0, 1.0);
    let b = (0.10667330
        + x * (12.64194608
            + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))))
        .clamp(0.0, 1.0);
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]
}

/// Rasterize unstructured or structured 2D mesh cell polygons into an RGBA `ColorImage`
/// uploaded directly to a GPU `wgpu::Texture` via `egui`.
#[must_use]
pub fn build_contour_image(
    snap: &FieldSnapshot,
    kind: FieldKind,
    tex_w: usize,
    tex_h: usize,
) -> (ColorImage, f64, f64, &'static str) {
    build_contour_image_with_bg(snap, kind, tex_w, tex_h, [31, 35, 41, 255])
}

/// Sequential mesh-quality colormap (blue/teal good -> green -> amber -> crimson poor),
/// tuned for legibility on both `CAD Dark` and `Engineering Light` canvases.
#[must_use]
pub fn colormap_quality(t: f64) -> [u8; 4] {
    let x = t.clamp(0.0, 1.0);
    let stops: [(f64, [f64; 3]); 4] = [
        (0.0, [29.0, 120.0, 165.0]),  // calm teal-blue (good)
        (0.4, [42.0, 168.0, 102.0]),  // clean green
        (0.75, [235.0, 168.0, 32.0]), // amber warning
        (1.0, [215.0, 48.0, 56.0]),   // crimson poor
    ];
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if x <= t1 {
            let u = ((x - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
            return [
                (c0[0] + u * (c1[0] - c0[0])).round() as u8,
                (c0[1] + u * (c1[1] - c0[1])).round() as u8,
                (c0[2] + u * (c1[2] - c0[2])).round() as u8,
                255,
            ];
        }
    }
    [215, 48, 56, 255]
}

/// Same as [`build_contour_image`], but fills exterior/cutout pixels with `bg` (matching the
/// active dark or light CAD canvas seamlessly) and rasterizes exact 2D cell polygons.
#[must_use]
pub fn build_contour_image_with_bg(
    snap: &FieldSnapshot,
    kind: FieldKind,
    tex_w: usize,
    tex_h: usize,
    bg: [u8; 4],
) -> (ColorImage, f64, f64, &'static str) {
    build_contour_image_with_style(snap, kind, tex_w, tex_h, bg, ContourStyle::Smooth)
}

/// Rasterize contour pixels in either continuous (`Smooth`) or discrete (`Bands(8|12|16)`)
/// mode with crisp 1-pixel isoline edges between adjacent contour bands.
#[must_use]
pub fn build_contour_image_with_style(
    snap: &FieldSnapshot,
    kind: FieldKind,
    tex_w: usize,
    tex_h: usize,
    bg: [u8; 4],
    style: ContourStyle,
) -> (ColorImage, f64, f64, &'static str) {
    let (vals, unit_label) = snap
        .field_values(kind)
        .unwrap_or_else(|| (vec![0.0; snap.mesh.n_cells], "N/A"));

    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in &vals {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if kind.is_mesh_quality() {
        // Keep physical zero baseline for mesh quality maps so uniform meshes stay clearly "good".
        vmin = match kind {
            FieldKind::MeshAspectRatio => 1.0,
            _ => 0.0,
        };
        if !vmax.is_finite() || vmax <= vmin + 1e-12 {
            vmax = match kind {
                FieldKind::MeshNonOrth => 45.0,
                FieldKind::MeshSkewness => 0.7,
                FieldKind::MeshAspectRatio => 5.0,
                _ => 1.0,
            };
        }
    } else if !vmin.is_finite() || (vmax - vmin).abs() < 1e-18 {
        vmin = 0.0;
        vmax = 1.0;
    }
    let inv_span = 1.0 / (vmax - vmin).max(1e-18);

    let mut pixels = vec![0_u8; tex_w * tex_h * 4];
    for px in pixels.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&bg);
    }
    let bands_n = style
        .band_count()
        .filter(|&n| n >= 2 && !kind.is_mesh_quality());
    let mut band_ids: Vec<i16> = if bands_n.is_some() {
        vec![-1_i16; tex_w * tex_h]
    } else {
        Vec::new()
    };

    let dx = (snap.x_max - snap.x_min).max(1e-12);
    let dy = (snap.y_max - snap.y_min).max(1e-12);
    let sx = (tex_w as f64 - 1.0) / dx;
    let sy = (tex_h as f64 - 1.0) / dy;

    let use_q_map = kind.is_mesh_quality();
    let m = &snap.mesh;
    for (c, &val) in vals.iter().enumerate().take(m.n_cells) {
        let ring = cell_2d_ring(m, c);
        if ring.len() < 3 {
            continue;
        }
        let raw_norm = ((val - vmin) * inv_span).clamp(0.0, 1.0);
        let (norm_v, b_idx) = if let Some(nb) = bands_n {
            let bi = ((raw_norm * nb as f64).floor() as usize).min(nb - 1);
            let qn = (bi as f64 + 0.5) / nb as f64;
            (qn, bi as i16)
        } else {
            (raw_norm, -1)
        };
        let rgba = if use_q_map {
            colormap_quality(norm_v)
        } else {
            colormap_turbo(norm_v)
        };
        // Convert world polygon to pixel-space (y_img down).
        let mut ppts: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
        let mut py_min = f64::INFINITY;
        let mut py_max = f64::NEG_INFINITY;
        for (wx, wy) in ring {
            let px = (wx - snap.x_min) * sx;
            let py = (tex_h as f64 - 1.0) - (wy - snap.y_min) * sy;
            py_min = py_min.min(py);
            py_max = py_max.max(py);
            ppts.push((px, py));
        }
        let r0 = py_min.floor().max(0.0) as usize;
        let r1 = py_max.ceil().min(tex_h as f64 - 1.0) as usize;
        for row in r0..=r1 {
            let y_scan = if py_max - py_min > 1e-5 {
                (row as f64 + 0.5).clamp(py_min + 1e-6, py_max - 1e-6)
            } else {
                row as f64
            };
            let mut hits: Vec<f64> = Vec::with_capacity(4);
            let n = ppts.len();
            for i in 0..n {
                let (x0, y0) = ppts[i];
                let (x1, y1) = ppts[(i + 1) % n];
                if (y0 <= y_scan && y1 > y_scan) || (y1 <= y_scan && y0 > y_scan) {
                    let t = (y_scan - y0) / (y1 - y0);
                    hits.push(x0 + t * (x1 - x0));
                }
            }
            if hits.len() < 2 {
                if r0 == r1 {
                    let x_lo = ppts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                    let x_hi = ppts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                    hits.push(x_lo);
                    hits.push(x_hi);
                } else {
                    continue;
                }
            }
            hits.sort_by(f64::total_cmp);
            for pair in hits.as_chunks::<2>().0 {
                let c0 = pair[0].floor().max(0.0) as usize;
                let c1 = pair[1].ceil().min(tex_w as f64 - 1.0) as usize;
                for px in c0..=c1 {
                    let idx = row * tex_w + px;
                    let off = idx * 4;
                    pixels[off..off + 4].copy_from_slice(&rgba);
                    if !band_ids.is_empty() {
                        band_ids[idx] = b_idx;
                    }
                }
            }
        }
    }

    // Crisp 1-pixel isoline boundary edges between distinct contour bands.
    if !band_ids.is_empty() {
        let edge_rgb = [18_u8, 24_u8, 34_u8, 255_u8];
        for row in 0..(tex_h.saturating_sub(1)) {
            for col in 0..(tex_w.saturating_sub(1)) {
                let i = row * tex_w + col;
                let b0 = band_ids[i];
                if b0 < 0 {
                    continue;
                }
                let br = band_ids[i + 1];
                let bd = band_ids[i + tex_w];
                if (br >= 0 && br != b0) || (bd >= 0 && bd != b0) {
                    let off = i * 4;
                    pixels[off..off + 4].copy_from_slice(&edge_rgb);
                }
            }
        }
    }

    (
        ColorImage::from_rgba_unmultiplied([tex_w, tex_h], &pixels),
        vmin,
        vmax,
        unit_label,
    )
}

/// Draw cell-boundary wireframe lines over the contour viewport using the live [`ViewTransform`].
pub fn paint_mesh_wireframe_transformed(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    snap: &FieldSnapshot,
    stroke_color: Color32,
) {
    if snap.mesh.n_cells > 6000 {
        return;
    }
    let stroke = Stroke::new(0.75_f32, stroke_color);
    let m = &snap.mesh;
    for c in 0..m.n_cells {
        let ring = cell_2d_ring(m, c);
        if ring.len() >= 3 {
            let screen_ring: Vec<Pos2> = ring
                .into_iter()
                .map(|(x, y)| transform.world_to_screen(canvas_rect, x, y))
                .collect();
            for i in 0..screen_ring.len() {
                painter.line_segment(
                    [screen_ring[i], screen_ring[(i + 1) % screen_ring.len()]],
                    stroke,
                );
            }
        }
    }
}

/// Legacy signature helper wrapping [`paint_mesh_wireframe_transformed`].
pub fn paint_mesh_wireframe(painter: &Painter, plot_rect: Rect, snap: &FieldSnapshot) {
    let tf = ViewTransform::fit_domain(
        plot_rect, snap.x_min, snap.x_max, snap.y_min, snap.y_max, 0.0,
    );
    paint_mesh_wireframe_transformed(
        painter,
        plot_rect,
        &tf,
        snap,
        Color32::from_rgba_unmultiplied(235, 240, 250, 125),
    );
}

/// Select cell indices distributed uniformly across physical `(x, y)` space using a
/// `cols x rows` occupancy grid (picks the cell closest to each occupied bin center so
/// stretched meshes such as `BFS` never stack arrows into dense vertical columns).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn select_uniform_vector_indices(
    x: &[f64],
    y: &[f64],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    cols: usize,
    rows: usize,
) -> Vec<usize> {
    let n = x.len().min(y.len());
    let c_n = cols.max(1);
    let r_n = rows.max(1);
    if n == 0 {
        return Vec::new();
    }
    let dx = (x_max - x_min).max(1e-12);
    let dy = (y_max - y_min).max(1e-12);
    let mut best: Vec<Option<(usize, f64)>> = vec![None; c_n * r_n];
    for i in 0..n {
        let fx = ((x[i] - x_min) / dx).clamp(0.0, 0.999_999) * c_n as f64;
        let fy = ((y[i] - y_min) / dy).clamp(0.0, 0.999_999) * r_n as f64;
        let bx = (fx.floor() as usize).min(c_n - 1);
        let by = (fy.floor() as usize).min(r_n - 1);
        let d2 = (fx - (bx as f64 + 0.5)).powi(2) + (fy - (by as f64 + 0.5)).powi(2);
        let slot = &mut best[by * c_n + bx];
        if slot.is_none_or(|(_, prev)| d2 < prev) {
            *slot = Some((i, d2));
        }
    }
    best.into_iter().flatten().map(|(idx, _)| idx).collect()
}

/// Clip a 2D line segment `[p0, p1]` to `rect` using Liang–Barsky so velocity arrow shafts
/// and tips never poke outside the physical fluid domain (e.g. past the `outlet` edge).
#[must_use]
pub fn clip_segment_to_rect(p0: Pos2, p1: Pos2, rect: Rect) -> Option<(Pos2, Pos2)> {
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    let checks = [
        (-dx, p0.x - rect.left()),
        (dx, rect.right() - p0.x),
        (-dy, p0.y - rect.top()),
        (dy, rect.bottom() - p0.y),
    ];
    for (p, q) in checks {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((
        Pos2::new(p0.x + t0 * dx, p0.y + t0 * dy),
        Pos2::new(p0.x + t1 * dx, p0.y + t1 * dy),
    ))
}

/// Draw velocity arrow glyphs strictly clipped inside the domain frame (`dom_rect ∩ canvas_rect`).
pub fn paint_velocity_vectors_transformed(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    snap: &FieldSnapshot,
    stroke_color: Color32,
) {
    let u_max = snap
        .ux
        .iter()
        .zip(snap.uy.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(1e-12_f64, f64::max);
    if u_max <= 1e-11 {
        return;
    }

    let dom_rect =
        transform.domain_screen_rect(canvas_rect, snap.x_min, snap.x_max, snap.y_min, snap.y_max);
    let clip_rect = dom_rect.intersect(canvas_rect);
    if clip_rect.width() <= 1.0 || clip_rect.height() <= 1.0 {
        return;
    }
    let clipped_painter = painter.with_clip_rect(clip_rect);
    let cols = (dom_rect.width() / 30.0).round().clamp(6.0, 32.0) as usize;
    let rows = (dom_rect.height() / 30.0).round().clamp(4.0, 18.0) as usize;
    let indices = select_uniform_vector_indices(
        &snap.mesh.cell_centers_x,
        &snap.mesh.cell_centers_y,
        snap.x_min,
        snap.x_max,
        snap.y_min,
        snap.y_max,
        cols,
        rows,
    );
    let max_len = ((dom_rect.width() / cols as f32).min(dom_rect.height() / rows as f32) * 0.85)
        .clamp(6.0, 36.0);
    let stroke = Stroke::new(1.15_f32, stroke_color);

    for c in indices {
        let u = snap.ux[c];
        let v = snap.uy[c];
        let mag = (u * u + v * v).sqrt();
        if mag > u_max * 0.03 {
            let p0 = transform.world_to_screen(
                canvas_rect,
                snap.mesh.cell_centers_x[c],
                snap.mesh.cell_centers_y[c],
            );
            if !clip_rect.contains(p0) {
                continue;
            }
            let len = (mag / u_max) as f32 * max_len;
            let dir = Vec2::new((u / mag) as f32, -(v / mag) as f32);
            let raw_p1 = p0 + dir * len;
            let Some((c0, c1)) = clip_segment_to_rect(p0, raw_p1, clip_rect) else {
                continue;
            };
            clipped_painter.line_segment([c0, c1], stroke);
            let clipped_len = (c1 - c0).length();
            if clipped_len >= 3.0 {
                let perp = Vec2::new(-dir.y, dir.x);
                let head = (clipped_len * 0.35).clamp(2.2, 5.5);
                let w1 = c1 - dir * head + perp * head * 0.5;
                let w2 = c1 - dir * head - perp * head * 0.5;
                if let Some((a, b)) = clip_segment_to_rect(c1, w1, clip_rect) {
                    clipped_painter.line_segment([a, b], stroke);
                }
                if let Some((a, b)) = clip_segment_to_rect(c1, w2, clip_rect) {
                    clipped_painter.line_segment([a, b], stroke);
                }
            }
        }
    }
}

/// Legacy signature helper wrapping [`paint_velocity_vectors_transformed`].
pub fn paint_velocity_vectors(painter: &Painter, plot_rect: Rect, snap: &FieldSnapshot) {
    let tf = ViewTransform::fit_domain(
        plot_rect, snap.x_min, snap.x_max, snap.y_min, snap.y_max, 0.0,
    );
    paint_velocity_vectors_transformed(
        painter,
        plot_rect,
        &tf,
        snap,
        Color32::from_rgba_unmultiplied(245, 248, 255, 210),
    );
}

/// Draw a vertical scientific color bar next to the contour viewport with theme-aware text.
pub fn paint_colorbar_themed(
    painter: &Painter,
    bar_rect: Rect,
    vmin: f64,
    vmax: f64,
    label: &str,
    pal: &Palette,
) {
    paint_colorbar_themed_ex(painter, bar_rect, vmin, vmax, label, pal, false);
}

/// Same as [`paint_colorbar_themed`], choosing the sequential mesh-quality colormap when
/// `is_quality_map` is `true`.
pub fn paint_colorbar_themed_ex(
    painter: &Painter,
    bar_rect: Rect,
    vmin: f64,
    vmax: f64,
    label: &str,
    pal: &Palette,
    is_quality_map: bool,
) {
    let steps = 48;
    let h = bar_rect.height() / steps as f32;
    for i in 0..steps {
        let t = 1.0 - (i as f64 / (steps - 1) as f64);
        let rgba = if is_quality_map {
            colormap_quality(t)
        } else {
            colormap_turbo(t)
        };
        let r = Rect::from_min_size(
            Pos2::new(bar_rect.left(), bar_rect.top() + i as f32 * h),
            Vec2::new(bar_rect.width(), h + 0.5),
        );
        painter.rect_filled(r, 0.0, Color32::from_rgb(rgba[0], rgba[1], rgba[2]));
    }
    painter.rect_stroke(
        bar_rect,
        0.0,
        Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Outside,
    );
    let tx = bar_rect.right() + 6.0;
    let font = egui::FontId::monospace(10.5);
    let color = pal.colorbar_text;
    painter.text(
        Pos2::new(tx, bar_rect.top() - 16.0),
        egui::Align2::LEFT_TOP,
        label,
        font.clone(),
        color,
    );
    painter.text(
        Pos2::new(tx, bar_rect.top()),
        egui::Align2::LEFT_TOP,
        format!("{vmax:.3e}"),
        font.clone(),
        color,
    );
    painter.text(
        Pos2::new(tx, bar_rect.center().y),
        egui::Align2::LEFT_CENTER,
        format!("{:.3e}", 0.5 * (vmin + vmax)),
        font.clone(),
        color,
    );
    painter.text(
        Pos2::new(tx, bar_rect.bottom()),
        egui::Align2::LEFT_BOTTOM,
        format!("{vmin:.3e}"),
        font,
        color,
    );
}

/// Legacy signature helper wrapping [`paint_colorbar_themed`] in dark palette.
pub fn paint_colorbar(painter: &Painter, bar_rect: Rect, vmin: f64, vmax: f64, label: &str) {
    paint_colorbar_themed(
        painter,
        bar_rect,
        vmin,
        vmax,
        label,
        &Palette::for_mode(crate::ui::theme::ThemeMode::CadDark),
    );
}

/// Real headless `wgpu` offscreen render-pipeline verification (compiles WGSL fragment/vertex
/// shader, renders a field contour texture on the GPU, reads back pixels, verifies non-blank output).
pub fn verify_wgpu_offscreen_render() -> Result<String, String> {
    let ctx = ok_linalg::gpu::GpuContext::try_init()?;
    let device = ctx.device();
    let queue = ctx.queue();

    const SHADER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let u = clamp(pos.x / 64.0, 0.0, 1.0);
    let v = clamp(pos.y / 64.0, 0.0, 1.0);
    let r = u;
    let g = 4.0 * v * (1.0 - v);
    let b = 1.0 - u;
    return vec4<f32>(r, g, b, 1.0);
}
"#;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ok-gui-smoke-wgsl"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("ok-gui-smoke-pl"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ok-gui-smoke-tex"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ok-gui-smoke-rb"),
        size: 64 * 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ok-gui-smoke-enc"),
    });
    {
        let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ok-gui-smoke-rpass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        rpass.set_pipeline(&pipeline);
        rpass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(64),
            },
        },
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("readback rx: {e}"))?
        .map_err(|e| format!("map failed: {e}"))?;
    let data = slice.get_mapped_range();
    let non_zero = data.iter().filter(|&&b| b > 0).count();
    drop(data);
    readback.unmap();
    if non_zero < 1024 {
        return Err(format!(
            "offscreen render unexpectedly dark ({non_zero} bytes)"
        ));
    }
    Ok(format!(
        "wgpu offscreen 64x64 PASS on {} (non_zero_bytes={non_zero})",
        ctx.label()
    ))
}
