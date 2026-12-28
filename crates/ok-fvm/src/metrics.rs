//! Precomputed over-relaxed non-orthogonal face metrics (`S_f = E_f + T_f`).

use ok_mesh::Mesh;

/// Precomputed SoA face geometry cached once per static mesh for zero-allocation sweeps.
#[derive(Debug, Clone)]
pub struct FaceMetrics {
    /// `|d_PN|` for internal faces.
    pub d_pn_mag: Vec<f64>,
    /// Unit vector along `d_PN` (`X`).
    pub d_pn_ux: Vec<f64>,
    /// Unit vector along `d_PN` (`Y`).
    pub d_pn_uy: Vec<f64>,
    /// Unit vector along `d_PN` (`Z`).
    pub d_pn_uz: Vec<f64>,
    /// Over-relaxed orthogonal face area magnitude `|E_f| = |S_f|^2 / (d_PN_hat . S_f)`.
    pub ef_mag: Vec<f64>,
    /// Non-orthogonal correction vector `T_f = S_f - E_f` (`X`).
    pub tf_x: Vec<f64>,
    /// Non-orthogonal correction vector `T_f` (`Y`).
    pub tf_y: Vec<f64>,
    /// Non-orthogonal correction vector `T_f` (`Z`).
    pub tf_z: Vec<f64>,
    /// Normal distance `| (C_f - C_P) . n_f |` for boundary faces (`len == n_boundary_faces`).
    pub b_dist_n: Vec<f64>,
}

impl FaceMetrics {
    /// Precompute over-relaxed non-orthogonal decomposition and boundary distances once.
    #[must_use]
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let ni = mesh.n_internal_faces;
        let nb = mesh.n_boundary_faces;

        let mut d_pn_mag = Vec::with_capacity(ni);
        let mut d_pn_ux = Vec::with_capacity(ni);
        let mut d_pn_uy = Vec::with_capacity(ni);
        let mut d_pn_uz = Vec::with_capacity(ni);
        let mut ef_mag = Vec::with_capacity(ni);
        let mut tf_x = Vec::with_capacity(ni);
        let mut tf_y = Vec::with_capacity(ni);
        let mut tf_z = Vec::with_capacity(ni);

        for f in 0..ni {
            let dx = mesh.d_pn_x[f];
            let dy = mesh.d_pn_y[f];
            let dz = mesh.d_pn_z[f];
            let dm = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-30);
            let ux = dx / dm;
            let uy = dy / dm;
            let uz = dz / dm;

            let sx = mesh.face_areas_x[f];
            let sy = mesh.face_areas_y[f];
            let sz = mesh.face_areas_z[f];
            let s_sq = sx * sx + sy * sy + sz * sz;
            let d_hat_dot_s = (ux * sx + uy * sy + uz * sz).max(1e-30);
            let em = s_sq / d_hat_dot_s;

            d_pn_mag.push(dm);
            d_pn_ux.push(ux);
            d_pn_uy.push(uy);
            d_pn_uz.push(uz);
            ef_mag.push(em);
            tf_x.push(sx - em * ux);
            tf_y.push(sy - em * uy);
            tf_z.push(sz - em * uz);
        }

        let mut b_dist_n = Vec::with_capacity(nb);
        for bf in 0..nb {
            let f = ni + bf;
            let s_mag = mesh.face_area_mag[f];
            if s_mag <= 1e-30 {
                // Axis symmetry edges and empty 2D planes carry zero flux; guard normal distance.
                b_dist_n.push(1.0);
                continue;
            }
            let p = mesh.owner[f];
            let nx = mesh.face_areas_x[f] / s_mag;
            let ny = mesh.face_areas_y[f] / s_mag;
            let nz = mesh.face_areas_z[f] / s_mag;
            let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[p]) * nx
                + (mesh.face_centers_y[f] - mesh.cell_centers_y[p]) * ny
                + (mesh.face_centers_z[f] - mesh.cell_centers_z[p]) * nz)
                .abs()
                .max(1e-30);
            b_dist_n.push(dn);
        }

        Self {
            d_pn_mag,
            d_pn_ux,
            d_pn_uy,
            d_pn_uz,
            ef_mag,
            tf_x,
            tf_y,
            tf_z,
            b_dist_n,
        }
    }
}
