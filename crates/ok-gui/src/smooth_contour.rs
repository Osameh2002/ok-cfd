//! Clean-Room **True Bilinear / Nodal-Averaged Smooth Contour Rasterizer**,
//! Isoline Extractor with Numeric Value Labels, and 3-Mode Velocity Vector Scaling
//! (`Scaled` with floor/cap, `Uniform + Color`, and `Log-Scaled`).
//!
//! Eliminates flat-cell blocky squares on coarse structured meshes (such as `Cavity 16×16`)
//! by reconstructing continuous 2D nodal values via inverse-distance cell averaging (preserving
//! physical wall values on stationary / moving-lid boundaries) and barycentric triangle
//! interpolation per pixel across every cell quad/polygon.

use std::collections::HashMap;

use egui::{Color32, ColorImage, Painter, Rect, Stroke, Vec2};
use ok_mesh::Mesh;

use crate::colormaps::{ColormapKind, ScalarRangeLock};
use crate::postproc::ContourStyle;
use crate::viewport::{
    cell_2d_ring, clip_segment_to_rect, colormap_quality, select_uniform_vector_indices, FieldKind,
    FieldSnapshot, ViewTransform,
};

/// Velocity arrow length & color scaling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorScaleMode {
    /// Proportional arrow length with safe minimum floor (`22%`) and cap so low-speed corner
    /// vortices remain clearly visible.
    #[default]
    Scaled,
    /// Uniform arrow length colored by normalized speed `|u| / u_max` on the active colormap.
    UniformColor,
    /// Logarithmic length scaling `ln(1 + 9*|u|/u_max) / ln(10)` showing jets and eddies together.
    LogScaled,
}

impl VectorScaleMode {
    pub const ALL: [Self; 3] = [Self::Scaled, Self::UniformColor, Self::LogScaled];

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Scaled => "Scaled (Floor/Cap)",
            Self::UniformColor => "Uniform + Color",
            Self::LogScaled => "Log-Scaled",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Scaled => "مقیاس‌شده",
            Self::UniformColor => "یکنواخت + رنگ",
            Self::LogScaled => "لگاریتمی",
        }
    }
}

/// Extracted isoline contour level (`value`, world-space segments, and one label anchor).
#[derive(Debug, Clone, PartialEq)]
pub struct IsolineLevel {
    pub value: f64,
    pub segments: Vec<((f64, f64), (f64, f64))>,
    pub label_anchor: Option<(f64, f64)>,
}

/// Quantized 2D vertex key so top/bottom extruded Z-plane nodes map to the exact same 2D vertex.
#[inline]
fn node_key_2d(x: f64, y: f64) -> (i64, i64) {
    ((x * 1.0e6).round() as i64, (y * 1.0e6).round() as i64)
}

/// Reconstruct continuous 2D nodal scalar values from cell-centered values via inverse-distance
/// weighted averaging across all incident cells, preserving physical wall boundary values where
/// unambiguous (e.g., no-slip `|u| = 0` on stationary walls and moving lid on `Cavity`).
#[must_use]
pub fn compute_nodal_field_2d(
    snap: &FieldSnapshot,
    kind: FieldKind,
    cell_vals: &[f64],
) -> HashMap<(i64, i64), f64> {
    let m = &snap.mesh;
    let mut sum_wv: HashMap<(i64, i64), (f64, f64)> = HashMap::with_capacity(m.n_nodes());

    for (c, &val) in cell_vals.iter().enumerate().take(m.n_cells) {
        if !val.is_finite() {
            continue;
        }
        let cx = m.cell_centers_x[c];
        let cy = m.cell_centers_y[c];
        let ring = cell_2d_ring(m, c);
        for (vx, vy) in ring {
            let d = ((vx - cx).powi(2) + (vy - cy).powi(2)).sqrt().max(1e-12);
            let w = 1.0 / d;
            let entry = sum_wv.entry(node_key_2d(vx, vy)).or_insert((0.0, 0.0));
            entry.0 += w * val;
            entry.1 += w;
        }
    }

    let mut nodal: HashMap<(i64, i64), f64> = HashMap::with_capacity(sum_wv.len());
    for (k, (swv, sw)) in sum_wv {
        nodal.insert(k, swv / sw.max(1e-30));
    }

    // Preserve exact physical no-slip wall zero velocity on stationary walls (and moving lid
    // continuity) when rendering `VelocityMag`, avoiding artificial boundary halo blurring.
    if kind == FieldKind::VelocityMag {
        let mut moving_nodes: HashMap<(i64, i64), f64> = HashMap::new();
        let mut stationary_wall_nodes: Vec<(i64, i64)> = Vec::new();
        for patch in &m.patches {
            let pname = patch.name.to_ascii_lowercase();
            let is_moving = pname.contains("moving");
            let is_stationary_wall = (pname.starts_with("wall") || pname == "obstacle")
                && !is_moving
                && !pname.contains("symmetry")
                && !pname.contains("axis");
            if !is_moving && !is_stationary_wall {
                continue;
            }
            for f in patch.start..patch.end {
                let s = m.face_node_offsets[f];
                let e = m.face_node_offsets[f + 1];
                let owner = m.owner[f];
                let adj_u = (snap.ux[owner].powi(2) + snap.uy[owner].powi(2)).sqrt();
                for &nid in &m.face_nodes[s..e] {
                    let key = node_key_2d(m.nodes_x[nid], m.nodes_y[nid]);
                    if is_moving {
                        // Moving lid speed is >= adjacent cell speed; keep upper bound smooth.
                        let cur = moving_nodes.entry(key).or_insert(adj_u);
                        *cur = cur.max(adj_u.max(1.0));
                    } else if is_stationary_wall {
                        stationary_wall_nodes.push(key);
                    }
                }
            }
        }
        for k in stationary_wall_nodes {
            if !moving_nodes.contains_key(&k) {
                if let Some(v) = nodal.get_mut(&k) {
                    *v = 0.0;
                }
            }
        }
        for (k, mv) in moving_nodes {
            nodal.insert(k, mv);
        }
    }

    nodal
}

/// Rasterize a single 2D triangle `(p0, p1, p2)` with per-vertex normalized values `(v0, v1, v2)`
/// into an RGBA pixel buffer via exact barycentric interpolation.
#[allow(clippy::too_many_arguments)]
fn rasterize_smooth_triangle(
    p0: (f64, f64, f64),
    p1: (f64, f64, f64),
    p2: (f64, f64, f64),
    tex_w: usize,
    tex_h: usize,
    cmap: ColormapKind,
    use_q_map: bool,
    bands_n: Option<usize>,
    pixels: &mut [u8],
    band_ids: &mut [i16],
) {
    let x_min = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as usize;
    let x_max = p0.0.max(p1.0).max(p2.0).ceil().min(tex_w as f64 - 1.0) as usize;
    let y_min = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as usize;
    let y_max = p0.1.max(p1.1).max(p2.1).ceil().min(tex_h as f64 - 1.0) as usize;

    let det = (p1.1 - p2.1) * (p0.0 - p2.0) + (p2.0 - p1.0) * (p0.1 - p2.1);
    if det.abs() < 1e-12 {
        return;
    }
    let inv_det = 1.0 / det;
    let eps = -1.5e-3;

    for row in y_min..=y_max {
        let py = row as f64 + 0.5;
        for col in x_min..=x_max {
            let px = col as f64 + 0.5;
            let l0 = ((p1.1 - p2.1) * (px - p2.0) + (p2.0 - p1.0) * (py - p2.1)) * inv_det;
            if l0 < eps {
                continue;
            }
            let l1 = ((p2.1 - p0.1) * (px - p2.0) + (p0.0 - p2.0) * (py - p2.1)) * inv_det;
            if l1 < eps {
                continue;
            }
            let l2 = 1.0 - l0 - l1;
            if l2 < eps {
                continue;
            }
            let raw_t = (l0 * p0.2 + l1 * p1.2 + l2 * p2.2).clamp(0.0, 1.0);
            let (norm_v, b_idx) = if let Some(nb) = bands_n {
                let bi = ((raw_t * nb as f64).floor() as usize).min(nb - 1);
                ((bi as f64 + 0.5) / nb as f64, bi as i16)
            } else {
                (raw_t, -1)
            };
            let rgba = if use_q_map {
                colormap_quality(norm_v)
            } else {
                cmap.sample_rgba(norm_v)
            };
            let idx = row * tex_w + col;
            let off = idx * 4;
            pixels[off..off + 4].copy_from_slice(&rgba);
            if !band_ids.is_empty() {
                band_ids[idx] = b_idx;
            }
        }
    }
}

/// Build a **true smooth bilinear/barycentric** contour image with selectable [`ColormapKind`],
/// optional manual [`ScalarRangeLock`], and smooth or banded isolines.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_smooth_contour_image(
    snap: &FieldSnapshot,
    kind: FieldKind,
    tex_w: usize,
    tex_h: usize,
    bg: [u8; 4],
    style: ContourStyle,
    cmap: ColormapKind,
    range_lock: ScalarRangeLock,
) -> (ColorImage, f64, f64, &'static str, Vec<IsolineLevel>) {
    let (vals, unit_label) = snap
        .field_values(kind)
        .unwrap_or_else(|| (vec![0.0; snap.mesh.n_cells], "N/A"));

    let mut auto_min = f64::INFINITY;
    let mut auto_max = f64::NEG_INFINITY;
    for &v in &vals {
        if v.is_finite() {
            auto_min = auto_min.min(v);
            auto_max = auto_max.max(v);
        }
    }
    if kind.is_mesh_quality() {
        auto_min = match kind {
            FieldKind::MeshAspectRatio => 1.0,
            _ => 0.0,
        };
        if !auto_max.is_finite() || auto_max <= auto_min + 1e-12 {
            auto_max = match kind {
                FieldKind::MeshNonOrth => 45.0,
                FieldKind::MeshSkewness => 0.7,
                FieldKind::MeshAspectRatio => 5.0,
                _ => 1.0,
            };
        }
    } else if !auto_min.is_finite() || (auto_max - auto_min).abs() < 1e-18 {
        auto_min = 0.0;
        auto_max = 1.0;
    }

    let nodal = if kind.is_mesh_quality() {
        HashMap::new()
    } else {
        compute_nodal_field_2d(snap, kind, &vals)
    };
    // Expand auto range slightly to include preserved wall nodal values (e.g., 0.0 on walls).
    if !kind.is_mesh_quality() {
        for &nv in nodal.values() {
            if nv.is_finite() {
                auto_min = auto_min.min(nv);
                auto_max = auto_max.max(nv);
            }
        }
    }

    let (vmin, vmax) = range_lock.resolve(auto_min, auto_max);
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

    for (c, &cell_val) in vals.iter().enumerate().take(m.n_cells) {
        let ring = cell_2d_ring(m, c);
        if ring.len() < 3 {
            continue;
        }
        // Convert ring vertices to pixel space with smooth nodal values (or flat cell value for quality maps).
        let mut vtx: Vec<(f64, f64, f64)> = Vec::with_capacity(ring.len());
        let mut c_val_sum = 0.0_f64;
        for &(wx, wy) in &ring {
            let px = (wx - snap.x_min) * sx;
            let py = (tex_h as f64 - 1.0) - (wy - snap.y_min) * sy;
            let v = if use_q_map {
                cell_val
            } else {
                nodal.get(&node_key_2d(wx, wy)).copied().unwrap_or(cell_val)
            };
            let t = ((v - vmin) * inv_span).clamp(0.0, 1.0);
            c_val_sum += t;
            vtx.push((px, py, t));
        }
        // Fan triangulation around the cell center (exact bilinear-equivalent symmetric decomposition
        // for quads: eliminates diagonal triangulation bias!).
        let cx_px = (m.cell_centers_x[c] - snap.x_min) * sx;
        let cy_px = (tex_h as f64 - 1.0) - (m.cell_centers_y[c] - snap.y_min) * sy;
        let ct = if use_q_map {
            ((cell_val - vmin) * inv_span).clamp(0.0, 1.0)
        } else {
            let avg_v = c_val_sum / vtx.len() as f64;
            let cell_t = ((cell_val - vmin) * inv_span).clamp(0.0, 1.0);
            0.5 * (avg_v + cell_t)
        };
        let center = (cx_px, cy_px, ct);
        let n = vtx.len();
        for i in 0..n {
            rasterize_smooth_triangle(
                center,
                vtx[i],
                vtx[(i + 1) % n],
                tex_w,
                tex_h,
                cmap,
                use_q_map,
                bands_n,
                &mut pixels,
                &mut band_ids,
            );
        }
    }

    // Crisp 1-pixel isoline edges between adjacent contour bands.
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

    // Extract 5 major smooth isolines + numeric label anchors via marching triangles.
    let isolines = if use_q_map || (vmax - vmin).abs() < 1e-15 {
        Vec::new()
    } else {
        extract_isolines_2d(m, &vals, &nodal, vmin, vmax, 5)
    };

    (
        ColorImage::from_rgba_unmultiplied([tex_w, tex_h], &pixels),
        vmin,
        vmax,
        unit_label,
        isolines,
    )
}

fn extract_isolines_2d(
    m: &Mesh,
    cell_vals: &[f64],
    nodal: &HashMap<(i64, i64), f64>,
    vmin: f64,
    vmax: f64,
    n_levels: usize,
) -> Vec<IsolineLevel> {
    let mut levels = Vec::with_capacity(n_levels);
    for k in 1..=n_levels {
        let frac = k as f64 / (n_levels + 1) as f64;
        levels.push(IsolineLevel {
            value: vmin + frac * (vmax - vmin),
            segments: Vec::new(),
            label_anchor: None,
        });
    }

    for (c, &cv) in cell_vals.iter().enumerate().take(m.n_cells) {
        let ring = cell_2d_ring(m, c);
        if ring.len() < 3 {
            continue;
        }
        let cx = m.cell_centers_x[c];
        let cy = m.cell_centers_y[c];
        let vpts: Vec<(f64, f64, f64)> = ring
            .iter()
            .map(|&(wx, wy)| {
                let v = nodal.get(&node_key_2d(wx, wy)).copied().unwrap_or(cv);
                (wx, wy, v)
            })
            .collect();
        let avg_n: f64 = vpts.iter().map(|p| p.2).sum::<f64>() / vpts.len() as f64;
        let center = (cx, cy, 0.5 * (avg_n + cv));
        let n = vpts.len();
        for i in 0..n {
            let tri = [center, vpts[i], vpts[(i + 1) % n]];
            let tmin = tri[0].2.min(tri[1].2).min(tri[2].2);
            let tmax = tri[0].2.max(tri[1].2).max(tri[2].2);
            for lvl in &mut levels {
                let iso = lvl.value;
                if iso <= tmin || iso >= tmax {
                    continue;
                }
                let mut crossings = [(0.0_f64, 0.0_f64); 3];
                let mut nc = 0_usize;
                for e in 0..3 {
                    let a = tri[e];
                    let b = tri[(e + 1) % 3];
                    if (a.2 <= iso && b.2 > iso) || (b.2 <= iso && a.2 > iso) {
                        let t = (iso - a.2) / (b.2 - a.2);
                        crossings[nc] = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
                        nc += 1;
                    }
                }
                if nc >= 2 {
                    lvl.segments.push((crossings[0], crossings[1]));
                }
            }
        }
    }

    for lvl in &mut levels {
        if !lvl.segments.is_empty() {
            let mid = lvl.segments[lvl.segments.len() / 2];
            lvl.label_anchor = Some((0.5 * (mid.0 .0 + mid.1 .0), 0.5 * (mid.0 .1 + mid.1 .1)));
        }
    }
    levels
}

/// Paint extracted isolines and crisp numeric value labels onto the CAD viewport.
pub fn paint_isoline_labels(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    isolines: &[IsolineLevel],
    is_dark: bool,
) {
    let line_col = if is_dark {
        Color32::from_rgba_unmultiplied(240, 246, 255, 115)
    } else {
        Color32::from_rgba_unmultiplied(20, 28, 42, 110)
    };
    let pill_bg = if is_dark {
        Color32::from_rgba_unmultiplied(15, 23, 42, 200)
    } else {
        Color32::from_rgba_unmultiplied(255, 255, 255, 215)
    };
    let text_col = if is_dark {
        Color32::from_rgb(241, 245, 249)
    } else {
        Color32::from_rgb(15, 23, 42)
    };
    let stroke = Stroke::new(0.85_f32, line_col);

    for lvl in isolines {
        for &(a, b) in &lvl.segments {
            let pa = transform.world_to_screen(canvas_rect, a.0, a.1);
            let pb = transform.world_to_screen(canvas_rect, b.0, b.1);
            painter.line_segment([pa, pb], stroke);
        }
        if let Some((lx, ly)) = lvl.label_anchor {
            let pos = transform.world_to_screen(canvas_rect, lx, ly);
            if canvas_rect.contains(pos) {
                let lbl = if lvl.value.abs() >= 100.0
                    || (lvl.value.abs() > 0.0 && lvl.value.abs() < 1e-2)
                {
                    format!("{:.2e}", lvl.value)
                } else {
                    format!("{:.3}", lvl.value)
                };
                let bg_rect = Rect::from_center_size(pos, Vec2::new(42.0, 14.0));
                painter.rect_filled(bg_rect, 2.0, pill_bg);
                painter.text(
                    pos,
                    egui::Align2::CENTER_CENTER,
                    lbl,
                    egui::FontId::monospace(9.0),
                    text_col,
                );
            }
        }
    }
}

/// Draw velocity arrow glyphs supporting all 3 [`VectorScaleMode`]s (`Scaled` with floor/cap,
/// `UniformColor`, and `LogScaled`), strictly clipped inside the physical fluid domain.
#[allow(clippy::too_many_arguments)]
pub fn paint_velocity_vectors_styled(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    snap: &FieldSnapshot,
    stroke_color: Color32,
    mode: VectorScaleMode,
    cmap: ColormapKind,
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
    let cols = (dom_rect.width() / 28.0).round().clamp(6.0, 32.0) as usize;
    let rows = (dom_rect.height() / 28.0).round().clamp(4.0, 20.0) as usize;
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
    let max_len = ((dom_rect.width() / cols as f32).min(dom_rect.height() / rows as f32) * 0.86)
        .clamp(7.0, 36.0);

    for c in indices {
        let u = snap.ux[c];
        let v = snap.uy[c];
        let mag = (u * u + v * v).sqrt();
        let ratio = (mag / u_max).clamp(0.0, 1.0);
        if ratio <= 1e-4 {
            continue;
        }
        let p0 = transform.world_to_screen(
            canvas_rect,
            snap.mesh.cell_centers_x[c],
            snap.mesh.cell_centers_y[c],
        );
        if !clip_rect.contains(p0) {
            continue;
        }
        let (len, col) = match mode {
            VectorScaleMode::Scaled => {
                // Safe floor (22%) and cap (100%) so low-speed recirculation corners remain readable!
                let frac = (0.22 + 0.78 * ratio) as f32;
                (frac * max_len, stroke_color)
            }
            VectorScaleMode::UniformColor => (0.76 * max_len, cmap.sample_color32(ratio)),
            VectorScaleMode::LogScaled => {
                let frac = ((1.0 + 9.0 * ratio).ln() / 10.0_f64.ln()).clamp(0.20, 1.0) as f32;
                (frac * max_len, stroke_color)
            }
        };
        let stroke = Stroke::new(1.25_f32, col);
        let dir = Vec2::new((u / mag) as f32, -(v / mag) as f32);
        let raw_p1 = p0 + dir * len;
        let Some((c0, c1)) = clip_segment_to_rect(p0, raw_p1, clip_rect) else {
            continue;
        };
        clipped_painter.line_segment([c0, c1], stroke);
        let clipped_len = (c1 - c0).length();
        if clipped_len >= 3.0 {
            let perp = Vec2::new(-dir.y, dir.x);
            let head = (clipped_len * 0.35).clamp(2.4, 5.8);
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
