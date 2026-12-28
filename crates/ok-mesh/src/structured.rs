//! Zero-HashMap `O(N)` structured mesh generators (`2D` extruded slab, skewed `2D`,
//! wall-clustered stretched `2D`, and full `3D` box).
//!
//! Internal faces are emitted directly in ascending `(owner, neighbor)` order with
//! `owner[f] < neighbor[f]` and zero sorting overhead.

use ok_core::CoreError;

use crate::geometry::finalize_mesh_geometry;
use crate::{BoundaryPatch, CellKind, Mesh};

/// Generate a single-layer extruded 2D rectangular mesh (`z in [0, 1]`, unit thickness).
///
/// Standard patches: `inlet` (x=0), `outlet` (x=lx), `wall_bottom` (y=0), `wall_top` (y=ly),
/// and `front_and_back` (z=0 and z=1).
pub fn generate_rect_2d(nx: usize, ny: usize, lx: f64, ly: f64) -> Result<Mesh, CoreError> {
    if nx == 0 || ny == 0 {
        return Err(CoreError::Validation(
            "structured 2D mesh dimensions nx and ny must both be >= 1".to_owned(),
        ));
    }
    if !lx.is_finite() || !ly.is_finite() || lx <= 0.0 || ly <= 0.0 {
        return Err(CoreError::Validation(
            "structured 2D mesh lengths lx and ly must be finite and > 0".to_owned(),
        ));
    }
    let xs: Vec<f64> = (0..=nx).map(|i| lx * i as f64 / nx as f64).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| ly * j as f64 / ny as f64).collect();
    build_hex_grid(&xs, &ys, &[0.0, 1.0], 0.0, true)
}

/// Generate a parallelogram extruded 2D mesh sheared horizontally by `skew_angle_deg`.
///
/// Node coordinates satisfy `x' = x + y * tan(skew_angle)`, `y' = y`, preserving exact volume
/// `lx * ly * 1.0` and producing exact face non-orthogonality equal to `|skew_angle_deg|`.
pub fn generate_skewed_rect_2d(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    skew_angle_deg: f64,
) -> Result<Mesh, CoreError> {
    if nx == 0 || ny == 0 {
        return Err(CoreError::Validation(
            "skewed 2D mesh dimensions nx and ny must both be >= 1".to_owned(),
        ));
    }
    if !lx.is_finite() || !ly.is_finite() || lx <= 0.0 || ly <= 0.0 {
        return Err(CoreError::Validation(
            "skewed 2D mesh lengths lx and ly must be finite and > 0".to_owned(),
        ));
    }
    if !skew_angle_deg.is_finite() || skew_angle_deg.abs() >= 75.0 {
        return Err(CoreError::Validation(format!(
            "skew_angle_deg must lie strictly inside (-75, 75), got {skew_angle_deg}"
        )));
    }
    let shear = skew_angle_deg.to_radians().tan();
    let xs: Vec<f64> = (0..=nx).map(|i| lx * i as f64 / nx as f64).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| ly * j as f64 / ny as f64).collect();
    build_hex_grid(&xs, &ys, &[0.0, 1.0], shear, true)
}

/// Generate a wall-clustered extruded 2D mesh using symmetric hyperbolic-tangent stretching.
///
/// `stretch_beta == 0.0` yields a uniform mesh; larger positive values (e.g. `1.5`–`2.5`)
/// cluster cells smoothly toward all four boundaries (`x=0, lx`, `y=0, ly`).
pub fn generate_rect_2d_stretched(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    stretch_beta: f64,
) -> Result<Mesh, CoreError> {
    if nx == 0 || ny == 0 {
        return Err(CoreError::Validation(
            "stretched 2D mesh dimensions nx and ny must both be >= 1".to_owned(),
        ));
    }
    if !lx.is_finite() || !ly.is_finite() || lx <= 0.0 || ly <= 0.0 {
        return Err(CoreError::Validation(
            "stretched 2D mesh lengths lx and ly must be finite and > 0".to_owned(),
        ));
    }
    if !stretch_beta.is_finite() || stretch_beta < 0.0 || stretch_beta > 6.0 {
        return Err(CoreError::Validation(format!(
            "stretch_beta must lie in [0, 6], got {stretch_beta}"
        )));
    }
    let xs = tanh_coords(nx, lx, stretch_beta);
    let ys = tanh_coords(ny, ly, stretch_beta);
    build_hex_grid(&xs, &ys, &[0.0, 1.0], 0.0, true)
}

/// Generate a 3D structured hexahedral box mesh with 6 named boundary patches:
/// `inlet` (x=0), `outlet` (x=lx), `wall_bottom` (y=0), `wall_top` (y=ly),
/// `wall_back` (z=0), and `wall_front` (z=lz).
pub fn generate_box_3d(
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f64,
    ly: f64,
    lz: f64,
) -> Result<Mesh, CoreError> {
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(CoreError::Validation(
            "structured 3D mesh dimensions nx, ny, nz must all be >= 1".to_owned(),
        ));
    }
    if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() || lx <= 0.0 || ly <= 0.0 || lz <= 0.0
    {
        return Err(CoreError::Validation(
            "structured 3D mesh lengths lx, ly, lz must be finite and > 0".to_owned(),
        ));
    }
    let xs: Vec<f64> = (0..=nx).map(|i| lx * i as f64 / nx as f64).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| ly * j as f64 / ny as f64).collect();
    let zs: Vec<f64> = (0..=nz).map(|k| lz * k as f64 / nz as f64).collect();
    build_hex_grid(&xs, &ys, &zs, 0.0, false)
}

/// Generate a 2D extruded Backward-Facing Step (BFS) mesh with unit thickness in `z`.
///
/// Geometry:
/// - Upstream channel: `x in [-upstream_len, 0]`, `y in [step_height, step_height + inlet_height]`
/// - Downstream channel: `x in [0, downstream_len]`, `y in [0, step_height + inlet_height]`
///
/// Patches: `inlet`, `outlet`, `wall_bottom` (downstream `y=0` + upstream `y=step_height` floor),
/// `wall_step` (vertical step face `x=0, y in [0, step_height]`), `wall_top`, and `front_and_back`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn generate_bfs_2d(
    step_height: f64,
    inlet_height: f64,
    upstream_len: f64,
    downstream_len: f64,
    nx_up: usize,
    nx_down: usize,
    ny_step: usize,
    ny_inlet: usize,
    stretch_y: f64,
) -> Result<Mesh, CoreError> {
    if nx_up == 0 || nx_down == 0 || ny_step == 0 || ny_inlet == 0 {
        return Err(CoreError::Validation(
            "BFS grid counts must all be >= 1".to_owned(),
        ));
    }
    if step_height <= 0.0 || inlet_height <= 0.0 || upstream_len <= 0.0 || downstream_len <= 0.0 {
        return Err(CoreError::Validation(
            "BFS lengths must all be strictly positive".to_owned(),
        ));
    }

    let mut xs = Vec::with_capacity(nx_up + nx_down + 1);
    for i in 0..nx_up {
        xs.push(-upstream_len + upstream_len * i as f64 / nx_up as f64);
    }
    for i in 0..=nx_down {
        xs.push(downstream_len * i as f64 / nx_down as f64);
    }

    let mut ys = Vec::with_capacity(ny_step + ny_inlet + 1);
    let y_step_coords = tanh_coords(ny_step, step_height, stretch_y);
    let y_in_coords = tanh_coords(ny_inlet, inlet_height, stretch_y);
    for &y in &y_step_coords[..ny_step] {
        ys.push(y);
    }
    for &y in &y_in_coords {
        ys.push(step_height + y);
    }

    let nx_tot = nx_up + nx_down;
    let ny_tot = ny_step + ny_inlet;
    let nxp = nx_tot + 1;
    let nyp = ny_tot + 1;

    // Map active grid vertices and cells (skip strict lower-left cutout i < nx_up && j < ny_step).
    let mut node_map = vec![usize::MAX; nxp * nyp * 2];
    let mut nodes_x = Vec::new();
    let mut nodes_y = Vec::new();
    let mut nodes_z = Vec::new();
    let mut get_node = |i: usize, j: usize, k: usize| -> usize {
        let key = (k * nyp + j) * nxp + i;
        if node_map[key] == usize::MAX {
            let id = nodes_x.len();
            node_map[key] = id;
            nodes_x.push(xs[i]);
            nodes_y.push(ys[j]);
            nodes_z.push(k as f64);
        }
        node_map[key]
    };

    let mut cell_map = vec![usize::MAX; nx_tot * ny_tot];
    let mut n_cells = 0_usize;
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if i < nx_up && j < ny_step {
                continue;
            }
            cell_map[j * nx_tot + i] = n_cells;
            n_cells += 1;
        }
    }

    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(n_cells * 8);
    let cell_kinds = vec![CellKind::Hexahedron; n_cells];
    cell_node_offsets.push(0);

    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if cell_map[j * nx_tot + i] == usize::MAX {
                continue;
            }
            cell_nodes.push(get_node(i, j, 0));
            cell_nodes.push(get_node(i + 1, j, 0));
            cell_nodes.push(get_node(i + 1, j + 1, 0));
            cell_nodes.push(get_node(i, j + 1, 0));
            cell_nodes.push(get_node(i, j, 1));
            cell_nodes.push(get_node(i + 1, j, 1));
            cell_nodes.push(get_node(i + 1, j + 1, 1));
            cell_nodes.push(get_node(i, j + 1, 1));
            cell_node_offsets.push(cell_nodes.len());
        }
    }

    let mut face_node_offsets = Vec::new();
    let mut face_nodes = Vec::new();
    let mut owner = Vec::new();
    let mut neighbor = Vec::new();
    face_node_offsets.push(0);

    // Emit internal faces in strictly ascending (owner, neighbor) order!
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            let p = cell_map[j * nx_tot + i];
            if p == usize::MAX {
                continue;
            }
            if i + 1 < nx_tot {
                let n = cell_map[j * nx_tot + (i + 1)];
                if n != usize::MAX {
                    owner.push(p);
                    neighbor.push(n);
                    face_nodes.push(get_node(i + 1, j, 0));
                    face_nodes.push(get_node(i + 1, j + 1, 0));
                    face_nodes.push(get_node(i + 1, j + 1, 1));
                    face_nodes.push(get_node(i + 1, j, 1));
                    face_node_offsets.push(face_nodes.len());
                }
            }
            if j + 1 < ny_tot {
                let n = cell_map[(j + 1) * nx_tot + i];
                if n != usize::MAX {
                    owner.push(p);
                    neighbor.push(n);
                    face_nodes.push(get_node(i, j + 1, 0));
                    face_nodes.push(get_node(i, j + 1, 1));
                    face_nodes.push(get_node(i + 1, j + 1, 1));
                    face_nodes.push(get_node(i + 1, j + 1, 0));
                    face_node_offsets.push(face_nodes.len());
                }
            }
        }
    }
    let n_internal_faces = owner.len();
    let mut patches = Vec::with_capacity(6);

    // inlet (x = -upstream_len)
    let start = owner.len();
    for j in ny_step..ny_tot {
        owner.push(cell_map[j * nx_tot]);
        face_nodes.push(get_node(0, j, 0));
        face_nodes.push(get_node(0, j, 1));
        face_nodes.push(get_node(0, j + 1, 1));
        face_nodes.push(get_node(0, j + 1, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "inlet".to_owned(),
        start,
        end: owner.len(),
    });

    // outlet (x = downstream_len)
    let start = owner.len();
    for j in 0..ny_tot {
        owner.push(cell_map[j * nx_tot + (nx_tot - 1)]);
        face_nodes.push(get_node(nx_tot, j, 0));
        face_nodes.push(get_node(nx_tot, j + 1, 0));
        face_nodes.push(get_node(nx_tot, j + 1, 1));
        face_nodes.push(get_node(nx_tot, j, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "outlet".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_bottom (downstream y = 0 AND upstream inlet floor y = step_height)
    let start = owner.len();
    for (i, &c) in cell_map.iter().enumerate().take(nx_tot).skip(nx_up) {
        owner.push(c);
        face_nodes.push(get_node(i, 0, 0));
        face_nodes.push(get_node(i + 1, 0, 0));
        face_nodes.push(get_node(i + 1, 0, 1));
        face_nodes.push(get_node(i, 0, 1));
        face_node_offsets.push(face_nodes.len());
    }
    for i in 0..nx_up {
        owner.push(cell_map[ny_step * nx_tot + i]);
        face_nodes.push(get_node(i, ny_step, 0));
        face_nodes.push(get_node(i + 1, ny_step, 0));
        face_nodes.push(get_node(i + 1, ny_step, 1));
        face_nodes.push(get_node(i, ny_step, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "wall_bottom".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_step (vertical step face x = 0, y in [0, step_height])
    let start = owner.len();
    for j in 0..ny_step {
        owner.push(cell_map[j * nx_tot + nx_up]);
        face_nodes.push(get_node(nx_up, j, 0));
        face_nodes.push(get_node(nx_up, j, 1));
        face_nodes.push(get_node(nx_up, j + 1, 1));
        face_nodes.push(get_node(nx_up, j + 1, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "wall_step".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_top (y = step_height + inlet_height)
    let start = owner.len();
    for i in 0..nx_tot {
        owner.push(cell_map[(ny_tot - 1) * nx_tot + i]);
        face_nodes.push(get_node(i, ny_tot, 0));
        face_nodes.push(get_node(i, ny_tot, 1));
        face_nodes.push(get_node(i + 1, ny_tot, 1));
        face_nodes.push(get_node(i + 1, ny_tot, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "wall_top".to_owned(),
        start,
        end: owner.len(),
    });

    // front_and_back (z = 0 and z = 1)
    let start = owner.len();
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            let p = cell_map[j * nx_tot + i];
            if p == usize::MAX {
                continue;
            }
            owner.push(p);
            face_nodes.push(get_node(i, j, 0));
            face_nodes.push(get_node(i, j + 1, 0));
            face_nodes.push(get_node(i + 1, j + 1, 0));
            face_nodes.push(get_node(i + 1, j, 0));
            face_node_offsets.push(face_nodes.len());
        }
    }
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            let p = cell_map[j * nx_tot + i];
            if p == usize::MAX {
                continue;
            }
            owner.push(p);
            face_nodes.push(get_node(i, j, 1));
            face_nodes.push(get_node(i + 1, j, 1));
            face_nodes.push(get_node(i + 1, j + 1, 1));
            face_nodes.push(get_node(i, j + 1, 1));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "front_and_back".to_owned(),
        start,
        end: owner.len(),
    });

    let n_boundary_faces = owner.len() - n_internal_faces;
    let geom = finalize_mesh_geometry(
        &nodes_x,
        &nodes_y,
        &nodes_z,
        n_cells,
        n_internal_faces,
        &cell_node_offsets,
        &cell_nodes,
        &face_node_offsets,
        &mut face_nodes,
        &owner,
        &neighbor,
    )?;

    let mesh = Mesh {
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        n_internal_faces,
        n_boundary_faces,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_node_offsets,
        face_nodes,
        owner,
        neighbor,
        patches,
        cell_centers_x: geom.cell_centers_x,
        cell_centers_y: geom.cell_centers_y,
        cell_centers_z: geom.cell_centers_z,
        cell_volumes: geom.cell_volumes,
        face_centers_x: geom.face_centers_x,
        face_centers_y: geom.face_centers_y,
        face_centers_z: geom.face_centers_z,
        face_areas_x: geom.face_areas_x,
        face_areas_y: geom.face_areas_y,
        face_areas_z: geom.face_areas_z,
        face_area_mag: geom.face_area_mag,
        d_pn_x: geom.d_pn_x,
        d_pn_y: geom.d_pn_y,
        d_pn_z: geom.d_pn_z,
        weights: geom.weights,
        axisym: None,
    };
    mesh.verify_topology_invariants()?;
    Ok(mesh)
}

fn tanh_coords(n: usize, length: f64, beta: f64) -> Vec<f64> {
    if beta <= 1e-12 {
        return (0..=n).map(|i| length * i as f64 / n as f64).collect();
    }
    let denom = beta.tanh();
    (0..=n)
        .map(|i| {
            let xi = i as f64 / n as f64;
            0.5 * length * (1.0 + (beta * (2.0 * xi - 1.0)).tanh() / denom)
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
fn build_hex_grid(
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    shear_x_per_y: f64,
    merge_front_back: bool,
) -> Result<Mesh, CoreError> {
    let nxp = xs.len();
    let nyp = ys.len();
    let nzp = zs.len();
    let nx = nxp - 1;
    let ny = nyp - 1;
    let nz = nzp - 1;
    let n_nodes = nxp * nyp * nzp;
    let n_cells = nx * ny * nz;

    let mut nodes_x = Vec::with_capacity(n_nodes);
    let mut nodes_y = Vec::with_capacity(n_nodes);
    let mut nodes_z = Vec::with_capacity(n_nodes);

    for &z in zs {
        for &y in ys {
            let shift = shear_x_per_y * y;
            for &x in xs {
                nodes_x.push(x + shift);
                nodes_y.push(y);
                nodes_z.push(z);
            }
        }
    }

    let nid = |i: usize, j: usize, k: usize| -> usize { (k * nyp + j) * nxp + i };
    let cid = |i: usize, j: usize, k: usize| -> usize { (k * ny + j) * nx + i };

    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(n_cells * 8);
    let cell_kinds = vec![CellKind::Hexahedron; n_cells];
    cell_node_offsets.push(0);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                cell_nodes.push(nid(i, j, k));
                cell_nodes.push(nid(i + 1, j, k));
                cell_nodes.push(nid(i + 1, j + 1, k));
                cell_nodes.push(nid(i, j + 1, k));
                cell_nodes.push(nid(i, j, k + 1));
                cell_nodes.push(nid(i + 1, j, k + 1));
                cell_nodes.push(nid(i + 1, j + 1, k + 1));
                cell_nodes.push(nid(i, j + 1, k + 1));
                cell_node_offsets.push(cell_nodes.len());
            }
        }
    }

    let n_internal_faces = (nx - 1) * ny * nz + nx * (ny - 1) * nz + nx * ny * (nz - 1);
    let n_boundary_faces = 2 * (ny * nz + nx * nz + nx * ny);
    let n_faces = n_internal_faces + n_boundary_faces;

    let mut face_node_offsets = Vec::with_capacity(n_faces + 1);
    let mut face_nodes = Vec::with_capacity(n_faces * 4);
    let mut owner = Vec::with_capacity(n_faces);
    let mut neighbor = Vec::with_capacity(n_internal_faces);
    face_node_offsets.push(0);

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = cid(i, j, k);
                if i + 1 < nx {
                    owner.push(p);
                    neighbor.push(p + 1);
                    face_nodes.push(nid(i + 1, j, k));
                    face_nodes.push(nid(i + 1, j + 1, k));
                    face_nodes.push(nid(i + 1, j + 1, k + 1));
                    face_nodes.push(nid(i + 1, j, k + 1));
                    face_node_offsets.push(face_nodes.len());
                }
                if j + 1 < ny {
                    owner.push(p);
                    neighbor.push(p + nx);
                    face_nodes.push(nid(i, j + 1, k));
                    face_nodes.push(nid(i, j + 1, k + 1));
                    face_nodes.push(nid(i + 1, j + 1, k + 1));
                    face_nodes.push(nid(i + 1, j + 1, k));
                    face_node_offsets.push(face_nodes.len());
                }
                if k + 1 < nz {
                    owner.push(p);
                    neighbor.push(p + nx * ny);
                    face_nodes.push(nid(i, j, k + 1));
                    face_nodes.push(nid(i + 1, j, k + 1));
                    face_nodes.push(nid(i + 1, j + 1, k + 1));
                    face_nodes.push(nid(i, j + 1, k + 1));
                    face_node_offsets.push(face_nodes.len());
                }
            }
        }
    }

    let mut patches = Vec::with_capacity(if merge_front_back { 5 } else { 6 });

    // inlet (x = 0)
    let start = owner.len();
    for k in 0..nz {
        for j in 0..ny {
            owner.push(cid(0, j, k));
            face_nodes.push(nid(0, j, k));
            face_nodes.push(nid(0, j, k + 1));
            face_nodes.push(nid(0, j + 1, k + 1));
            face_nodes.push(nid(0, j + 1, k));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "inlet".to_owned(),
        start,
        end: owner.len(),
    });

    // outlet (x = lx)
    let start = owner.len();
    for k in 0..nz {
        for j in 0..ny {
            owner.push(cid(nx - 1, j, k));
            face_nodes.push(nid(nx, j, k));
            face_nodes.push(nid(nx, j + 1, k));
            face_nodes.push(nid(nx, j + 1, k + 1));
            face_nodes.push(nid(nx, j, k + 1));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "outlet".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_bottom (y = 0)
    let start = owner.len();
    for k in 0..nz {
        for i in 0..nx {
            owner.push(cid(i, 0, k));
            face_nodes.push(nid(i, 0, k));
            face_nodes.push(nid(i + 1, 0, k));
            face_nodes.push(nid(i + 1, 0, k + 1));
            face_nodes.push(nid(i, 0, k + 1));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "wall_bottom".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_top (y = ly)
    let start = owner.len();
    for k in 0..nz {
        for i in 0..nx {
            owner.push(cid(i, ny - 1, k));
            face_nodes.push(nid(i, ny, k));
            face_nodes.push(nid(i, ny, k + 1));
            face_nodes.push(nid(i + 1, ny, k + 1));
            face_nodes.push(nid(i + 1, ny, k));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "wall_top".to_owned(),
        start,
        end: owner.len(),
    });

    if merge_front_back {
        let start = owner.len();
        for j in 0..ny {
            for i in 0..nx {
                owner.push(cid(i, j, 0));
                face_nodes.push(nid(i, j, 0));
                face_nodes.push(nid(i, j + 1, 0));
                face_nodes.push(nid(i + 1, j + 1, 0));
                face_nodes.push(nid(i + 1, j, 0));
                face_node_offsets.push(face_nodes.len());
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                owner.push(cid(i, j, nz - 1));
                face_nodes.push(nid(i, j, nz));
                face_nodes.push(nid(i + 1, j, nz));
                face_nodes.push(nid(i + 1, j + 1, nz));
                face_nodes.push(nid(i, j + 1, nz));
                face_node_offsets.push(face_nodes.len());
            }
        }
        patches.push(BoundaryPatch {
            name: "front_and_back".to_owned(),
            start,
            end: owner.len(),
        });
    } else {
        let start = owner.len();
        for j in 0..ny {
            for i in 0..nx {
                owner.push(cid(i, j, 0));
                face_nodes.push(nid(i, j, 0));
                face_nodes.push(nid(i, j + 1, 0));
                face_nodes.push(nid(i + 1, j + 1, 0));
                face_nodes.push(nid(i + 1, j, 0));
                face_node_offsets.push(face_nodes.len());
            }
        }
        patches.push(BoundaryPatch {
            name: "wall_back".to_owned(),
            start,
            end: owner.len(),
        });

        let start = owner.len();
        for j in 0..ny {
            for i in 0..nx {
                owner.push(cid(i, j, nz - 1));
                face_nodes.push(nid(i, j, nz));
                face_nodes.push(nid(i + 1, j, nz));
                face_nodes.push(nid(i + 1, j + 1, nz));
                face_nodes.push(nid(i, j + 1, nz));
                face_node_offsets.push(face_nodes.len());
            }
        }
        patches.push(BoundaryPatch {
            name: "wall_front".to_owned(),
            start,
            end: owner.len(),
        });
    }

    let geom = finalize_mesh_geometry(
        &nodes_x,
        &nodes_y,
        &nodes_z,
        n_cells,
        n_internal_faces,
        &cell_node_offsets,
        &cell_nodes,
        &face_node_offsets,
        &mut face_nodes,
        &owner,
        &neighbor,
    )?;

    Ok(Mesh {
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        n_internal_faces,
        n_boundary_faces,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_node_offsets,
        face_nodes,
        owner,
        neighbor,
        patches,
        cell_centers_x: geom.cell_centers_x,
        cell_centers_y: geom.cell_centers_y,
        cell_centers_z: geom.cell_centers_z,
        cell_volumes: geom.cell_volumes,
        face_centers_x: geom.face_centers_x,
        face_centers_y: geom.face_centers_y,
        face_centers_z: geom.face_centers_z,
        face_areas_x: geom.face_areas_x,
        face_areas_y: geom.face_areas_y,
        face_areas_z: geom.face_areas_z,
        face_area_mag: geom.face_area_mag,
        d_pn_x: geom.d_pn_x,
        d_pn_y: geom.d_pn_y,
        d_pn_z: geom.d_pn_z,
        weights: geom.weights,
        axisym: None,
    })
}
