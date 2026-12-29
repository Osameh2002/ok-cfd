//! Seamless 360° concentric annular `O-grid` generator for rotating-wall (`Taylor-Couette`)
//! and rotating-frame (`MRF Solid-Body`) simulations — shared periodic seam vertices so all
//! azimuthal connections are ordinary internal FVM faces (zero cyclic BCs required).

use ok_core::CoreError;

use crate::geometry::finalize_mesh_geometry;
use crate::{BoundaryPatch, CellKind, Mesh};

/// Generate a seamless 360° concentric annular `O-grid` mesh (`inner_wall`, `outer_wall`,
/// `front_and_back`) with `nr * ntheta` hexahedral cells extruded to unit depth `z ∈ [0, 1]`.
pub fn generate_annular_ogrid_2d(
    r_in: f64,
    r_out: f64,
    nr: usize,
    ntheta: usize,
) -> Result<Mesh, CoreError> {
    if !r_in.is_finite()
        || !r_out.is_finite()
        || r_in <= 0.0
        || r_out <= r_in
        || nr < 4
        || ntheta < 12
    {
        return Err(CoreError::Validation(
            "Annular O-grid requires 0 < r_in < r_out, nr >= 4, ntheta >= 12".to_owned(),
        ));
    }

    let n_ring = nr + 1;
    let nid = |ir: usize, it: usize, iz: usize| -> usize {
        iz * (n_ring * ntheta) + ir * ntheta + (it % ntheta)
    };
    let n_nodes = 2 * n_ring * ntheta;
    let mut nodes_x = vec![0.0_f64; n_nodes];
    let mut nodes_y = vec![0.0_f64; n_nodes];
    let mut nodes_z = vec![0.0_f64; n_nodes];
    for ir in 0..n_ring {
        let r = r_in + (ir as f64 / nr as f64) * (r_out - r_in);
        for it in 0..ntheta {
            let th = (it as f64 / ntheta as f64) * std::f64::consts::TAU;
            let (x, y) = (r * th.cos(), r * th.sin());
            let i0 = nid(ir, it, 0);
            let i1 = nid(ir, it, 1);
            nodes_x[i0] = x;
            nodes_y[i0] = y;
            nodes_z[i0] = 0.0;
            nodes_x[i1] = x;
            nodes_y[i1] = y;
            nodes_z[i1] = 1.0;
        }
    }

    let n_cells = nr * ntheta;
    let cid = |ir: usize, it: usize| ir * ntheta + (it % ntheta);
    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(n_cells * 8);
    let cell_kinds = vec![CellKind::Hexahedron; n_cells];
    cell_node_offsets.push(0);
    for ir in 0..nr {
        for it in 0..ntheta {
            // CCW bottom face in (r, theta) order: (ir,it) -> (ir+1,it) -> (ir+1,it+1) -> (ir,it+1)
            cell_nodes.push(nid(ir, it, 0));
            cell_nodes.push(nid(ir + 1, it, 0));
            cell_nodes.push(nid(ir + 1, it + 1, 0));
            cell_nodes.push(nid(ir, it + 1, 0));
            cell_nodes.push(nid(ir, it, 1));
            cell_nodes.push(nid(ir + 1, it, 1));
            cell_nodes.push(nid(ir + 1, it + 1, 1));
            cell_nodes.push(nid(ir, it + 1, 1));
            cell_node_offsets.push(cell_nodes.len());
        }
    }

    // Internal faces strictly oriented with owner < neighbor and sorted ascending by (owner, neighbor).
    let mut internal: Vec<(usize, usize, [usize; 4])> =
        Vec::with_capacity((nr - 1) * ntheta + nr * ntheta);
    for ir in 1..nr {
        for it in 0..ntheta {
            let p_id = cid(ir - 1, it);
            let n_id = cid(ir, it);
            let quad = [
                nid(ir, it, 0),
                nid(ir, it + 1, 0),
                nid(ir, it + 1, 1),
                nid(ir, it, 1),
            ];
            internal.push((p_id, n_id, quad));
        }
    }
    for ir in 0..nr {
        for it in 0..ntheta {
            let a = cid(ir, it);
            let b = cid(ir, it + 1);
            let (p_id, n_id, quad) = if a < b {
                (
                    a,
                    b,
                    [
                        nid(ir, it + 1, 0),
                        nid(ir + 1, it + 1, 0),
                        nid(ir + 1, it + 1, 1),
                        nid(ir, it + 1, 1),
                    ],
                )
            } else {
                // Periodic seam: flip orientation so owner < neighbor and normal points owner -> neighbor
                (
                    b,
                    a,
                    [
                        nid(ir, it + 1, 0),
                        nid(ir, it + 1, 1),
                        nid(ir + 1, it + 1, 1),
                        nid(ir + 1, it + 1, 0),
                    ],
                )
            };
            internal.push((p_id, n_id, quad));
        }
    }
    internal.sort_by_key(|t| (t.0, t.1));

    let mut face_node_offsets = Vec::with_capacity(internal.len() + 2 * ntheta + 2 * n_cells + 1);
    let mut face_nodes = Vec::with_capacity((internal.len() + 2 * ntheta + 2 * n_cells) * 4);
    let mut owner = Vec::with_capacity(internal.len() + 2 * ntheta + 2 * n_cells);
    let mut neighbor = Vec::with_capacity(internal.len());
    face_node_offsets.push(0);
    for (p_id, n_id, quad) in internal {
        owner.push(p_id);
        neighbor.push(n_id);
        face_nodes.extend_from_slice(&quad);
        face_node_offsets.push(face_nodes.len());
    }
    let n_internal_faces = owner.len();
    let mut patches = Vec::with_capacity(3);

    // 1. inner_wall (ir = 0)
    let start = owner.len();
    for it in 0..ntheta {
        owner.push(cid(0, it));
        face_nodes.extend_from_slice(&[
            nid(0, it + 1, 0),
            nid(0, it, 0),
            nid(0, it, 1),
            nid(0, it + 1, 1),
        ]);
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "inner_wall".to_owned(),
        start,
        end: owner.len(),
    });

    // 2. outer_wall (ir = nr)
    let start = owner.len();
    for it in 0..ntheta {
        owner.push(cid(nr - 1, it));
        face_nodes.extend_from_slice(&[
            nid(nr, it, 0),
            nid(nr, it + 1, 0),
            nid(nr, it + 1, 1),
            nid(nr, it, 1),
        ]);
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "outer_wall".to_owned(),
        start,
        end: owner.len(),
    });

    // 3. front_and_back (z = 0 and z = 1)
    let start = owner.len();
    for ir in 0..nr {
        for it in 0..ntheta {
            let c = cid(ir, it);
            owner.push(c);
            face_nodes.extend_from_slice(&[
                nid(ir, it, 0),
                nid(ir, it + 1, 0),
                nid(ir + 1, it + 1, 0),
                nid(ir + 1, it, 0),
            ]);
            face_node_offsets.push(face_nodes.len());
            owner.push(c);
            face_nodes.extend_from_slice(&[
                nid(ir, it, 1),
                nid(ir + 1, it, 1),
                nid(ir + 1, it + 1, 1),
                nid(ir, it + 1, 1),
            ]);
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
