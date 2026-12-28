//! Exact `f64` polyhedral face and cell geometry kernels.

use ok_core::CoreError;

#[inline]
pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Compute area-weighted centroid and vector area `S_f` of a polygon face via fan triangulation.
pub(crate) fn compute_face_geometry(
    nodes_x: &[f64],
    nodes_y: &[f64],
    nodes_z: &[f64],
    face_nodes: &[usize],
) -> Result<([f64; 3], [f64; 3], f64), CoreError> {
    let k = face_nodes.len();
    if k < 3 {
        return Err(CoreError::Validation(format!(
            "face must have at least 3 nodes (got {k})"
        )));
    }
    let mut avg = [0.0_f64; 3];
    for &nid in face_nodes {
        avg[0] += nodes_x[nid];
        avg[1] += nodes_y[nid];
        avg[2] += nodes_z[nid];
    }
    let inv_k = 1.0 / k as f64;
    avg[0] *= inv_k;
    avg[1] *= inv_k;
    avg[2] *= inv_k;

    if k == 3 {
        let p0 = [
            nodes_x[face_nodes[0]],
            nodes_y[face_nodes[0]],
            nodes_z[face_nodes[0]],
        ];
        let p1 = [
            nodes_x[face_nodes[1]],
            nodes_y[face_nodes[1]],
            nodes_z[face_nodes[1]],
        ];
        let p2 = [
            nodes_x[face_nodes[2]],
            nodes_y[face_nodes[2]],
            nodes_z[face_nodes[2]],
        ];
        let c = cross(sub(p1, p0), sub(p2, p0));
        let sf = [0.5 * c[0], 0.5 * c[1], 0.5 * c[2]];
        let mag = norm(sf);
        if !mag.is_finite() || mag <= 0.0 {
            return Err(CoreError::Validation(
                "degenerate triangle face with zero area".to_owned(),
            ));
        }
        return Ok((avg, sf, mag));
    }

    let mut sf = [0.0_f64; 3];
    let mut weighted_c = [0.0_f64; 3];
    let mut area_sum = 0.0_f64;

    for i in 0..k {
        let a_id = face_nodes[i];
        let b_id = face_nodes[(i + 1) % k];
        let pa = [nodes_x[a_id], nodes_y[a_id], nodes_z[a_id]];
        let pb = [nodes_x[b_id], nodes_y[b_id], nodes_z[b_id]];
        let tri_c = cross(sub(pa, avg), sub(pb, avg));
        let tri_sf = [0.5 * tri_c[0], 0.5 * tri_c[1], 0.5 * tri_c[2]];
        let tri_mag = norm(tri_sf);
        let tri_center = [
            (avg[0] + pa[0] + pb[0]) / 3.0,
            (avg[1] + pa[1] + pb[1]) / 3.0,
            (avg[2] + pa[2] + pb[2]) / 3.0,
        ];
        sf[0] += tri_sf[0];
        sf[1] += tri_sf[1];
        sf[2] += tri_sf[2];
        weighted_c[0] += tri_mag * tri_center[0];
        weighted_c[1] += tri_mag * tri_center[1];
        weighted_c[2] += tri_mag * tri_center[2];
        area_sum += tri_mag;
    }

    let mag = norm(sf);
    if !mag.is_finite() || mag <= 0.0 || area_sum <= 0.0 {
        return Err(CoreError::Validation(
            "degenerate polygon face with zero area".to_owned(),
        ));
    }
    let inv_area = 1.0 / area_sum;
    let center = [
        weighted_c[0] * inv_area,
        weighted_c[1] * inv_area,
        weighted_c[2] * inv_area,
    ];
    Ok((center, sf, mag))
}

/// Compute polyhedral cell centroids and volumes using the pyramid decomposition theorem,
/// then orient internal faces (`owner -> neighbor`) and boundary faces (`outward`) and
/// compute `d_PN` and linear interpolation weights `g_f in (0, 1)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_mesh_geometry(
    nodes_x: &[f64],
    nodes_y: &[f64],
    nodes_z: &[f64],
    n_cells: usize,
    n_internal_faces: usize,
    cell_node_offsets: &[usize],
    cell_nodes: &[usize],
    face_node_offsets: &[usize],
    face_nodes: &mut [usize],
    owner: &[usize],
    neighbor: &[usize],
) -> Result<FinalizedGeometry, CoreError> {
    let n_faces = owner.len();
    let mut face_centers_x = vec![0.0_f64; n_faces];
    let mut face_centers_y = vec![0.0_f64; n_faces];
    let mut face_centers_z = vec![0.0_f64; n_faces];
    let mut face_areas_x = vec![0.0_f64; n_faces];
    let mut face_areas_y = vec![0.0_f64; n_faces];
    let mut face_areas_z = vec![0.0_f64; n_faces];
    let mut face_area_mag = vec![0.0_f64; n_faces];

    for f in 0..n_faces {
        let s = face_node_offsets[f];
        let e = face_node_offsets[f + 1];
        let (c, sf, mag) = compute_face_geometry(nodes_x, nodes_y, nodes_z, &face_nodes[s..e])?;
        face_centers_x[f] = c[0];
        face_centers_y[f] = c[1];
        face_centers_z[f] = c[2];
        face_areas_x[f] = sf[0];
        face_areas_y[f] = sf[1];
        face_areas_z[f] = sf[2];
        face_area_mag[f] = mag;
    }

    // Approximate cell apex as average of cell nodes (strictly interior for convex cells).
    let mut ref_x = vec![0.0_f64; n_cells];
    let mut ref_y = vec![0.0_f64; n_cells];
    let mut ref_z = vec![0.0_f64; n_cells];
    for c in 0..n_cells {
        let s = cell_node_offsets[c];
        let e = cell_node_offsets[c + 1];
        let count = e - s;
        if count < 4 {
            return Err(CoreError::Validation(format!(
                "cell {c} has fewer than 4 nodes ({count})"
            )));
        }
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sz = 0.0_f64;
        for &nid in &cell_nodes[s..e] {
            sx += nodes_x[nid];
            sy += nodes_y[nid];
            sz += nodes_z[nid];
        }
        let inv = 1.0 / count as f64;
        ref_x[c] = sx * inv;
        ref_y[c] = sy * inv;
        ref_z[c] = sz * inv;
    }

    // Accumulate exact volume and weighted centroid across all faces.
    let mut vol_acc = vec![0.0_f64; n_cells];
    let mut cx_acc = vec![0.0_f64; n_cells];
    let mut cy_acc = vec![0.0_f64; n_cells];
    let mut cz_acc = vec![0.0_f64; n_cells];

    let accumulate = |cell: usize,
                      fx: f64,
                      fy: f64,
                      fz: f64,
                      sfx: f64,
                      sfy: f64,
                      sfz: f64,
                      vol_acc: &mut [f64],
                      cx_acc: &mut [f64],
                      cy_acc: &mut [f64],
                      cz_acc: &mut [f64]| {
        let dx = fx - ref_x[cell];
        let dy = fy - ref_y[cell];
        let dz = fz - ref_z[cell];
        let mut dv = (sfx * dx + sfy * dy + sfz * dz) / 3.0;
        if dv < 0.0 {
            dv = -dv;
        }
        let px = 0.75 * fx + 0.25 * ref_x[cell];
        let py = 0.75 * fy + 0.25 * ref_y[cell];
        let pz = 0.75 * fz + 0.25 * ref_z[cell];
        vol_acc[cell] += dv;
        cx_acc[cell] += dv * px;
        cy_acc[cell] += dv * py;
        cz_acc[cell] += dv * pz;
    };

    for f in 0..n_faces {
        let p = owner[f];
        accumulate(
            p,
            face_centers_x[f],
            face_centers_y[f],
            face_centers_z[f],
            face_areas_x[f],
            face_areas_y[f],
            face_areas_z[f],
            &mut vol_acc,
            &mut cx_acc,
            &mut cy_acc,
            &mut cz_acc,
        );
        if f < n_internal_faces {
            let n = neighbor[f];
            accumulate(
                n,
                face_centers_x[f],
                face_centers_y[f],
                face_centers_z[f],
                face_areas_x[f],
                face_areas_y[f],
                face_areas_z[f],
                &mut vol_acc,
                &mut cx_acc,
                &mut cy_acc,
                &mut cz_acc,
            );
        }
    }

    let mut cell_centers_x = vec![0.0_f64; n_cells];
    let mut cell_centers_y = vec![0.0_f64; n_cells];
    let mut cell_centers_z = vec![0.0_f64; n_cells];
    for c in 0..n_cells {
        let v = vol_acc[c];
        if !v.is_finite() || v <= 0.0 {
            return Err(CoreError::Validation(format!(
                "cell {c} computed non-positive volume {v}"
            )));
        }
        let inv_v = 1.0 / v;
        cell_centers_x[c] = cx_acc[c] * inv_v;
        cell_centers_y[c] = cy_acc[c] * inv_v;
        cell_centers_z[c] = cz_acc[c] * inv_v;
    }

    // Orient face normal vectors and winding strictly:
    // - internal faces: owner -> neighbor (dot(S_f, d_PN) > 0)
    // - boundary faces: outward from owner (dot(S_f, C_f - C_P) > 0)
    let mut d_pn_x = Vec::with_capacity(n_internal_faces);
    let mut d_pn_y = Vec::with_capacity(n_internal_faces);
    let mut d_pn_z = Vec::with_capacity(n_internal_faces);
    let mut weights = Vec::with_capacity(n_internal_faces);

    for f in 0..n_internal_faces {
        let p = owner[f];
        let n = neighbor[f];
        let dpx = cell_centers_x[n] - cell_centers_x[p];
        let dpy = cell_centers_y[n] - cell_centers_y[p];
        let dpz = cell_centers_z[n] - cell_centers_z[p];

        let s_dot_d = face_areas_x[f] * dpx + face_areas_y[f] * dpy + face_areas_z[f] * dpz;
        if s_dot_d < 0.0 {
            face_areas_x[f] = -face_areas_x[f];
            face_areas_y[f] = -face_areas_y[f];
            face_areas_z[f] = -face_areas_z[f];
            let s = face_node_offsets[f];
            let e = face_node_offsets[f + 1];
            face_nodes[s..e].reverse();
        } else if s_dot_d == 0.0 {
            return Err(CoreError::Validation(format!(
                "internal face {f} has orthogonal zero dot(S_f, d_PN)"
            )));
        }

        let inv_mag = 1.0 / face_area_mag[f];
        let nx = face_areas_x[f] * inv_mag;
        let ny = face_areas_y[f] * inv_mag;
        let nz = face_areas_z[f] * inv_mag;

        let d_pf = ((face_centers_x[f] - cell_centers_x[p]) * nx
            + (face_centers_y[f] - cell_centers_y[p]) * ny
            + (face_centers_z[f] - cell_centers_z[p]) * nz)
            .abs();
        let d_nf = ((cell_centers_x[n] - face_centers_x[f]) * nx
            + (cell_centers_y[n] - face_centers_y[f]) * ny
            + (cell_centers_z[n] - face_centers_z[f]) * nz)
            .abs();
        let d_sum = d_pf + d_nf;
        let w = if d_sum > 0.0 && d_sum.is_finite() {
            d_nf / d_sum
        } else {
            return Err(CoreError::Validation(format!(
                "internal face {f} has degenerate normal distance sum {d_sum}"
            )));
        };
        if !(w > 0.0 && w < 1.0) {
            return Err(CoreError::Validation(format!(
                "internal face {f} interpolation weight {w} outside (0, 1)"
            )));
        }

        d_pn_x.push(dpx);
        d_pn_y.push(dpy);
        d_pn_z.push(dpz);
        weights.push(w);
    }

    for f in n_internal_faces..n_faces {
        let p = owner[f];
        let dx = face_centers_x[f] - cell_centers_x[p];
        let dy = face_centers_y[f] - cell_centers_y[p];
        let dz = face_centers_z[f] - cell_centers_z[p];
        let s_dot_d = face_areas_x[f] * dx + face_areas_y[f] * dy + face_areas_z[f] * dz;
        if s_dot_d < 0.0 {
            face_areas_x[f] = -face_areas_x[f];
            face_areas_y[f] = -face_areas_y[f];
            face_areas_z[f] = -face_areas_z[f];
            let s = face_node_offsets[f];
            let e = face_node_offsets[f + 1];
            face_nodes[s..e].reverse();
        }
    }

    Ok(FinalizedGeometry {
        cell_centers_x,
        cell_centers_y,
        cell_centers_z,
        cell_volumes: vol_acc,
        face_centers_x,
        face_centers_y,
        face_centers_z,
        face_areas_x,
        face_areas_y,
        face_areas_z,
        face_area_mag,
        d_pn_x,
        d_pn_y,
        d_pn_z,
        weights,
    })
}

pub(crate) struct FinalizedGeometry {
    pub cell_centers_x: Vec<f64>,
    pub cell_centers_y: Vec<f64>,
    pub cell_centers_z: Vec<f64>,
    pub cell_volumes: Vec<f64>,
    pub face_centers_x: Vec<f64>,
    pub face_centers_y: Vec<f64>,
    pub face_centers_z: Vec<f64>,
    pub face_areas_x: Vec<f64>,
    pub face_areas_y: Vec<f64>,
    pub face_areas_z: Vec<f64>,
    pub face_area_mag: Vec<f64>,
    pub d_pn_x: Vec<f64>,
    pub d_pn_y: Vec<f64>,
    pub d_pn_z: Vec<f64>,
    pub weights: Vec<f64>,
}
