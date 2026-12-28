//! Clean-Room `2D Axisymmetric` (`1-radian` wedge, axis of symmetry along `y == r = 0`) metric
//! conversion and analytical geometry builders (`Hagen-Poiseuille` circular pipe and
//! axisymmetric nozzle/diffuser).
//!
//! Governing identities per control volume `P` (1-radian sector):
//! - Exact Pappus wedge volume: `V_P = r_bar_P * A_2d_P` (computed from 2D polygon triangle fan)
//! - Active meridian face area vector: `S_f = r_f * (ds * n_2d)` (`r_f = 0.5 * (r_a + r_b)`)
//! - Axis faces (`r = 0`) and empty front/back wedge planes have `S_f = 0` (`|S_f| = 0`)
//! - Exact Gauss radial pressure identity for constant `p = p0`:
//!   `sum_f S_{f,x} == 0`, `sum_f S_{f,r} == A_2d_P`, so `-sum_f p_f S_{f,r} + p_P * A_2d_P == 0`
//!   to machine precision (exact hydrostatic/quiescent patch test!).

use ok_core::CoreError;

use crate::parametric::NozzleDiffuserParams;
use crate::structured::generate_rect_2d_stretched;
use crate::{BoundaryPatch, Mesh};

/// Spatial coordinate system interpretation for a 2D extruded mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoordinateSystem {
    /// Cartesian extruded 2D slab (`z` unit depth, default for all legacy meshes).
    #[default]
    Planar2D,
    /// Axisymmetric 1-radian wedge revolved around the `x`-axis (`y ≡ r >= 0`).
    Axisymmetric2D,
}

/// Precomputed axisymmetric wedge metadata attached to a [`Mesh`] when converted via
/// [`to_axisymmetric_1rad`]. `None` on all standard Cartesian meshes.
#[derive(Debug, Clone)]
pub struct AxisymMeta {
    /// Exact 2D meridian polygon area `A_2d_P` (`m^2`) per cell (for exact radial pressure force).
    pub cell_area_2d: Vec<f64>,
    /// Exact 2D polygon area-centroid radius `r_P` (`m`) per cell (for `+mu * V_P / r_P^2` hoop term).
    pub cell_r: Vec<f64>,
    /// Per-face flag marking symmetry-axis edges (`r == 0`, zero flux & zero area).
    pub is_axis_face: Vec<bool>,
    /// Per-face flag marking empty extruded front/back planes (zero flux & zero area).
    pub is_empty_face: Vec<bool>,
    /// Per-patch flag marking symmetry-axis patches (`u_r = 0`, `du_x/dr = 0`).
    pub is_axis_patch: Vec<bool>,
    /// Per-patch flag marking empty front/back planes.
    pub is_empty_patch: Vec<bool>,
}

/// Returns `true` when a patch name designates the `r = 0` symmetry axis.
#[must_use]
pub fn is_axis_patch_name(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "axis" | "symmetry_axis" | "axi_axis" | "centerline_axis" | "axi"
    )
}

/// Returns `true` for standard extruded-2D empty front/back planes.
#[must_use]
pub fn is_empty_2d_plane(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "front_and_back" | "front_back" | "front" | "back" | "empty"
    )
}

/// Extract ordered 2D bottom-plane vertex ring `(x, r)` for an extruded 2D cell.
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
        return Vec::new();
    }
    let cx = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
    let cy = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
    pts.sort_by(|a, b| {
        let aa = (a.1 - cy).atan2(a.0 - cx);
        let bb = (b.1 - cy).atan2(b.0 - cx);
        aa.total_cmp(&bb)
    });
    pts
}

/// Exact 2D polygon area and area centroid `(A_2d, x_bar, r_bar)` via CCW triangle fan.
fn polygon_area_and_centroid(ring: &[(f64, f64)]) -> Result<(f64, f64, f64), CoreError> {
    if ring.len() < 3 {
        return Err(CoreError::Validation(
            "axisymmetric cell has fewer than 3 unique 2D vertices".to_owned(),
        ));
    }
    let (x0, y0) = ring[0];
    let mut a_signed = 0.0_f64;
    let mut cx_acc = 0.0_f64;
    let mut cy_acc = 0.0_f64;
    for i in 1..(ring.len() - 1) {
        let (x1, y1) = ring[i];
        let (x2, y2) = ring[i + 1];
        let da = 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0));
        a_signed += da;
        cx_acc += da * (x0 + x1 + x2) / 3.0;
        cy_acc += da * (y0 + y1 + y2) / 3.0;
    }
    let area = a_signed.abs();
    if !area.is_finite() || area <= 1e-30 {
        return Err(CoreError::Validation(
            "axisymmetric cell has degenerate zero 2D area".to_owned(),
        ));
    }
    Ok((area, cx_acc / a_signed, cy_acc / a_signed))
}

/// Extract the 2D meridian edge segment `((x_a, r_a), (x_b, r_b))` of an active vertical face.
fn face_meridian_segment(mesh: &Mesh, f: usize) -> Option<((f64, f64), (f64, f64))> {
    let nids = mesh.face_node_ids(f);
    let mut best = None;
    let mut best_d2 = -1.0_f64;
    for i in 0..nids.len() {
        let a = (mesh.nodes_x[nids[i]], mesh.nodes_y[nids[i]]);
        for &nj in &nids[(i + 1)..] {
            let b = (mesh.nodes_x[nj], mesh.nodes_y[nj]);
            let d2 = (b.0 - a.0).powi(2) + (b.1 - a.1).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                best = Some((a, b));
            }
        }
    }
    if best_d2 > 1e-24 {
        best
    } else {
        None
    }
}

/// Convert any extruded 2D mesh with `y ≡ r >= 0` into an exact **1-radian axisymmetric wedge**
/// [`Mesh`] (preserving Owner–Neighbor topology and setting `mesh.axisym = Some(...)`).
pub fn to_axisymmetric_1rad(base: &Mesh) -> Result<Mesh, CoreError> {
    if base.n_cells == 0 {
        return Err(CoreError::Validation("mesh has zero cells".to_owned()));
    }
    let mut y_min = f64::INFINITY;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for i in 0..base.n_nodes() {
        y_min = y_min.min(base.nodes_y[i]);
        z_min = z_min.min(base.nodes_z[i]);
        z_max = z_max.max(base.nodes_z[i]);
    }
    if !y_min.is_finite() || y_min < -1e-9 {
        return Err(CoreError::Validation(format!(
            "Axisymmetric 2D requires y = r >= 0 (found min y = {y_min:.4e}) / متقارن‌محوری نیازمند شعاع نامنفی r >= 0 است."
        )));
    }
    if (z_max - z_min) <= 1e-12 {
        return Err(CoreError::Validation(
            "Axisymmetric conversion expects a single-layer extruded 2D mesh".to_owned(),
        ));
    }

    let mut mesh = base.clone();
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let nf = mesh.n_faces();
    let np = mesh.patches.len();

    let mut cell_area_2d = Vec::with_capacity(nc);
    let mut cell_r = Vec::with_capacity(nc);
    for c in 0..nc {
        let ring = cell_2d_ring(&mesh, c);
        let (a_2d, cx, cy) = polygon_area_and_centroid(&ring)?;
        let r_bar = cy.max(1e-12);
        let v_wedge = r_bar * a_2d;
        if !v_wedge.is_finite() || v_wedge <= 0.0 {
            return Err(CoreError::Validation(format!(
                "axisymmetric cell {c} computed non-positive wedge volume {v_wedge}"
            )));
        }
        cell_area_2d.push(a_2d);
        cell_r.push(r_bar);
        mesh.cell_centers_x[c] = cx;
        mesh.cell_centers_y[c] = cy.max(0.0);
        mesh.cell_volumes[c] = v_wedge;
    }

    // Recompute internal face 1-radian area vectors S_f = r_f * (ds * n_2d), d_PN, and weights.
    let mut is_axis_face = vec![false; nf];
    let mut is_empty_face = vec![false; nf];
    let mut is_axis_patch = vec![false; np];
    let mut is_empty_patch = vec![false; np];

    for f in 0..ni {
        let (a, b) = face_meridian_segment(&mesh, f).ok_or_else(|| {
            CoreError::Validation(format!(
                "internal face {f} is degenerate in 2D meridian plane"
            ))
        })?;
        let r_a = a.1.max(0.0);
        let r_b = b.1.max(0.0);
        let r_f = 0.5 * (r_a + r_b);
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let ds = (dx * dx + dy * dy).sqrt();
        // Unit normal in (x, r) oriented strictly owner -> neighbor.
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let dpx = mesh.cell_centers_x[n] - mesh.cell_centers_x[p];
        let dpy = mesh.cell_centers_y[n] - mesh.cell_centers_y[p];
        let mut nx = dy / ds;
        let mut ny = -dx / ds;
        if nx * dpx + ny * dpy < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        let area_1rad = r_f * ds;
        mesh.face_centers_x[f] = 0.5 * (a.0 + b.0);
        mesh.face_centers_y[f] = r_f;
        mesh.face_areas_x[f] = area_1rad * nx;
        mesh.face_areas_y[f] = area_1rad * ny;
        mesh.face_areas_z[f] = 0.0;
        mesh.face_area_mag[f] = area_1rad;

        mesh.d_pn_x[f] = dpx;
        mesh.d_pn_y[f] = dpy;
        mesh.d_pn_z[f] = 0.0;
        let d_pf = ((mesh.face_centers_x[f] - mesh.cell_centers_x[p]) * nx
            + (mesh.face_centers_y[f] - mesh.cell_centers_y[p]) * ny)
            .abs();
        let d_nf = ((mesh.cell_centers_x[n] - mesh.face_centers_x[f]) * nx
            + (mesh.cell_centers_y[n] - mesh.face_centers_y[f]) * ny)
            .abs();
        let d_sum = (d_pf + d_nf).max(1e-30);
        mesh.weights[f] = (d_nf / d_sum).clamp(1e-6, 1.0 - 1e-6);
    }

    // Recompute boundary faces; detect empty planes and symmetry-axis edges automatically.
    let mut r_scale = 0.0_f64;
    for &y in &mesh.nodes_y {
        r_scale = r_scale.max(y.abs());
    }
    let axis_eps = 1e-9 * r_scale.max(1.0);

    for (pid, patch) in mesh.patches.iter().enumerate() {
        if is_empty_2d_plane(&patch.name) {
            is_empty_patch[pid] = true;
            for f in patch.start..patch.end {
                is_empty_face[f] = true;
                mesh.face_areas_x[f] = 0.0;
                mesh.face_areas_y[f] = 0.0;
                mesh.face_areas_z[f] = 0.0;
                mesh.face_area_mag[f] = 0.0;
            }
            continue;
        }

        let mut all_on_axis = patch.start < patch.end;
        for f in patch.start..patch.end {
            let Some((a, b)) = face_meridian_segment(&mesh, f) else {
                is_empty_face[f] = true;
                mesh.face_areas_x[f] = 0.0;
                mesh.face_areas_y[f] = 0.0;
                mesh.face_areas_z[f] = 0.0;
                mesh.face_area_mag[f] = 0.0;
                all_on_axis = false;
                continue;
            };
            let r_a = a.1.max(0.0);
            let r_b = b.1.max(0.0);
            let on_axis = r_a <= axis_eps && r_b <= axis_eps;
            if !on_axis {
                all_on_axis = false;
            }
            let r_f = if on_axis { 0.0 } else { 0.5 * (r_a + r_b) };
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let ds = (dx * dx + dy * dy).sqrt();
            let p = mesh.owner[f];
            let fcx = 0.5 * (a.0 + b.0);
            let fcy = r_f;
            let mut nx = dy / ds;
            let mut ny = -dx / ds;
            if nx * (fcx - mesh.cell_centers_x[p]) + ny * (fcy - mesh.cell_centers_y[p]) < 0.0 {
                nx = -nx;
                ny = -ny;
            }
            let area_1rad = r_f * ds;
            mesh.face_centers_x[f] = fcx;
            mesh.face_centers_y[f] = fcy;
            mesh.face_areas_x[f] = area_1rad * nx;
            mesh.face_areas_y[f] = area_1rad * ny;
            mesh.face_areas_z[f] = 0.0;
            mesh.face_area_mag[f] = area_1rad;
            if on_axis {
                is_axis_face[f] = true;
            }
        }
        if is_axis_patch_name(&patch.name) || all_on_axis {
            is_axis_patch[pid] = true;
        }
    }

    mesh.axisym = Some(AxisymMeta {
        cell_area_2d,
        cell_r,
        is_axis_face,
        is_empty_face,
        is_axis_patch,
        is_empty_patch,
    });
    mesh.verify_topology_invariants()?;
    Ok(mesh)
}

/// Generate a circular pipe axisymmetric 1-radian wedge mesh `[0, length] x [0, radius]`.
/// Patches: `inlet` (`x = 0`), `outlet` (`x = length`), `axis` (`r = 0`), `wall_top` (`r = R`),
/// `front_and_back` (empty).
pub fn generate_pipe_axisymmetric_2d(
    length: f64,
    radius: f64,
    nx: usize,
    nr: usize,
    stretch_r: f64,
) -> Result<Mesh, CoreError> {
    if !length.is_finite() || length <= 0.0 || !radius.is_finite() || radius <= 0.0 {
        return Err(CoreError::Validation(
            "Axisymmetric pipe length and radius must be finite and > 0".to_owned(),
        ));
    }
    let mut base = generate_rect_2d_stretched(nx, nr, length, radius, stretch_r)?;
    for p in &mut base.patches {
        if p.name == "wall_bottom" {
            p.name = "axis".to_owned();
        }
    }
    to_axisymmetric_1rad(&base)
}

/// Generate an axisymmetric half-section Nozzle / Diffuser (`r = 0` at `axis`, `r(x) = H(x)/2`
/// at `wall_top`, optional converging-diverging throat).
pub fn generate_nozzle_axisymmetric_2d(p: &NozzleDiffuserParams) -> Result<Mesh, CoreError> {
    if p.nx < 2 || p.ny < 2 {
        return Err(CoreError::Validation(
            "Axisymmetric nozzle requires nx >= 2 and ny >= 2".to_owned(),
        ));
    }
    if !p.length.is_finite()
        || !p.inlet_height.is_finite()
        || !p.outlet_height.is_finite()
        || p.length <= 0.0
        || p.inlet_height <= 0.0
        || p.outlet_height <= 0.0
    {
        return Err(CoreError::Validation(
            "Axisymmetric nozzle dimensions must be finite and > 0".to_owned(),
        ));
    }
    let r_in = 0.5 * p.inlet_height;
    let r_out = 0.5 * p.outlet_height;
    let r_throat = p.throat_height.map(|h| 0.5 * h);
    let r_at = |xi: f64| -> f64 {
        match r_throat {
            None => {
                let s = 0.5 * (1.0 - (std::f64::consts::PI * xi).cos());
                r_in + (r_out - r_in) * s
            }
            Some(rt) => {
                if xi <= p.throat_frac {
                    let u = (xi / p.throat_frac).clamp(0.0, 1.0);
                    let s = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                    r_in + (rt - r_in) * s
                } else {
                    let u = ((xi - p.throat_frac) / (1.0 - p.throat_frac)).clamp(0.0, 1.0);
                    let s = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                    rt + (r_out - rt) * s
                }
            }
        }
    };

    let mut base = generate_rect_2d_stretched(p.nx, p.ny, p.length, 1.0, p.stretch_y)?;
    for i in 0..base.n_nodes() {
        let xi = (base.nodes_x[i] / p.length).clamp(0.0, 1.0);
        let eta = base.nodes_y[i].clamp(0.0, 1.0);
        base.nodes_y[i] = eta * r_at(xi);
    }
    // Re-finalize geometry after warping nodes before axisymmetric conversion.
    let geom = crate::geometry::finalize_mesh_geometry(
        &base.nodes_x,
        &base.nodes_y,
        &base.nodes_z,
        base.n_cells,
        base.n_internal_faces,
        &base.cell_node_offsets,
        &base.cell_nodes,
        &base.face_node_offsets,
        &mut base.face_nodes,
        &base.owner,
        &base.neighbor,
    )?;
    base.cell_centers_x = geom.cell_centers_x;
    base.cell_centers_y = geom.cell_centers_y;
    base.cell_centers_z = geom.cell_centers_z;
    base.cell_volumes = geom.cell_volumes;
    base.face_centers_x = geom.face_centers_x;
    base.face_centers_y = geom.face_centers_y;
    base.face_centers_z = geom.face_centers_z;
    base.face_areas_x = geom.face_areas_x;
    base.face_areas_y = geom.face_areas_y;
    base.face_areas_z = geom.face_areas_z;
    base.face_area_mag = geom.face_area_mag;
    base.d_pn_x = geom.d_pn_x;
    base.d_pn_y = geom.d_pn_y;
    base.d_pn_z = geom.d_pn_z;
    base.weights = geom.weights;
    for patch in &mut base.patches {
        if patch.name == "wall_bottom" {
            patch.name = "axis".to_owned();
        }
    }
    // Ensure BoundaryPatch slice stays referenced cleanly.
    let _: &[BoundaryPatch] = &base.patches;
    to_axisymmetric_1rad(&base)
}
