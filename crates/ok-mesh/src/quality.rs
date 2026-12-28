//! Mesh quality auditing and Gauss divergence closure checks.

use crate::geometry::{dot, norm};
use crate::Mesh;

/// Overall quality classification of a mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshQualityStatus {
    /// All quality thresholds satisfied.
    Pass,
    /// Mesh is usable but contains elevated non-orthogonality, skewness, or aspect ratio.
    Warn,
    /// Mesh has non-positive volume, broken closure, or extreme non-orthogonality.
    Fail,
}

impl MeshQualityStatus {
    /// Uppercase status string suitable for CLI reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
        }
    }
}

/// Comprehensive quality and closure summary computed in `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshQualityReport {
    /// Minimum cell volume (`m^3`).
    pub min_cell_volume: f64,
    /// Maximum cell volume (`m^3`).
    pub max_cell_volume: f64,
    /// Sum of all cell volumes (`m^3`).
    pub total_volume: f64,
    /// Maximum angle (degrees) between `S_f` and `d_PN` over internal faces.
    pub max_non_orthogonality_deg: f64,
    /// Maximum geometric face skewness over internal faces.
    pub max_skewness: f64,
    /// Maximum cell aspect ratio (ratio of max to min face-normal span per cell).
    pub max_aspect_ratio: f64,
    /// Maximum cell Gauss divergence closure residual `max_C ||sum_{f in dC} S_f||`.
    pub max_gauss_closure_error: f64,
    /// Minimum `dot(S_f, d_PN)` across internal faces (must be `> 0`).
    pub min_s_dot_d: f64,
    /// Overall quality verdict.
    pub status: MeshQualityStatus,
}

/// Audit cell volumes, non-orthogonality, skewness, aspect ratio, and Gauss closure.
///
/// Allocates only three per-cell scratch arrays for Gauss closure and two for aspect ratio;
/// internal face sweeps perform zero heap allocations.
#[must_use]
pub fn inspect_quality(mesh: &Mesh) -> MeshQualityReport {
    let n_cells = mesh.n_cells;
    let mut min_vol = f64::INFINITY;
    let mut max_vol = f64::NEG_INFINITY;
    let mut total_vol = 0.0_f64;

    for &v in &mesh.cell_volumes {
        if v < min_vol {
            min_vol = v;
        }
        if v > max_vol {
            max_vol = v;
        }
        total_vol += v;
    }

    let mut sum_sx = vec![0.0_f64; n_cells];
    let mut sum_sy = vec![0.0_f64; n_cells];
    let mut sum_sz = vec![0.0_f64; n_cells];
    let mut min_span = vec![f64::INFINITY; n_cells];
    let mut max_span = vec![0.0_f64; n_cells];

    let mut max_non_ortho_deg = 0.0_f64;
    let mut max_skew = 0.0_f64;
    let mut min_s_dot_d = f64::INFINITY;

    let update_span = |cell: usize,
                       fx: f64,
                       fy: f64,
                       fz: f64,
                       nx: f64,
                       ny: f64,
                       nz: f64,
                       min_s: &mut [f64],
                       max_s: &mut [f64]| {
        let d = ((fx - mesh.cell_centers_x[cell]) * nx
            + (fy - mesh.cell_centers_y[cell]) * ny
            + (fz - mesh.cell_centers_z[cell]) * nz)
            .abs();
        if d < min_s[cell] {
            min_s[cell] = d;
        }
        if d > max_s[cell] {
            max_s[cell] = d;
        }
    };

    for f in 0..mesh.n_internal_faces {
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let sf = [
            mesh.face_areas_x[f],
            mesh.face_areas_y[f],
            mesh.face_areas_z[f],
        ];
        let s_mag = mesh.face_area_mag[f];
        let d = [mesh.d_pn_x[f], mesh.d_pn_y[f], mesh.d_pn_z[f]];
        let d_mag = norm(d);
        let s_dot_d = dot(sf, d);

        if s_dot_d < min_s_dot_d {
            min_s_dot_d = s_dot_d;
        }

        // Gauss closure: +S_f on owner, -S_f on neighbor.
        sum_sx[p] += sf[0];
        sum_sy[p] += sf[1];
        sum_sz[p] += sf[2];
        sum_sx[n] -= sf[0];
        sum_sy[n] -= sf[1];
        sum_sz[n] -= sf[2];

        let inv_s = 1.0 / s_mag;
        let nf = [sf[0] * inv_s, sf[1] * inv_s, sf[2] * inv_s];
        let fx = mesh.face_centers_x[f];
        let fy = mesh.face_centers_y[f];
        let fz = mesh.face_centers_z[f];

        update_span(
            p,
            fx,
            fy,
            fz,
            nf[0],
            nf[1],
            nf[2],
            &mut min_span,
            &mut max_span,
        );
        update_span(
            n,
            fx,
            fy,
            fz,
            nf[0],
            nf[1],
            nf[2],
            &mut min_span,
            &mut max_span,
        );

        if d_mag > 0.0 && s_mag > 0.0 {
            let cos_theta = (s_dot_d / (s_mag * d_mag)).clamp(-1.0, 1.0);
            let angle_deg = cos_theta.acos().to_degrees();
            if angle_deg > max_non_ortho_deg {
                max_non_ortho_deg = angle_deg;
            }

            // Geometric face skewness: distance between face centroid and line-plane intersection.
            let den = dot(d, nf);
            if den.abs() > 1e-30 {
                let cf_minus_cp = [
                    fx - mesh.cell_centers_x[p],
                    fy - mesh.cell_centers_y[p],
                    fz - mesh.cell_centers_z[p],
                ];
                let t = dot(cf_minus_cp, nf) / den;
                let ix = mesh.cell_centers_x[p] + t * d[0];
                let iy = mesh.cell_centers_y[p] + t * d[1];
                let iz = mesh.cell_centers_z[p] + t * d[2];
                let skew = norm([fx - ix, fy - iy, fz - iz]) / d_mag;
                if skew > max_skew {
                    max_skew = skew;
                }
            }
        }
    }

    for f in mesh.n_internal_faces..mesh.n_faces() {
        let p = mesh.owner[f];
        let sf = [
            mesh.face_areas_x[f],
            mesh.face_areas_y[f],
            mesh.face_areas_z[f],
        ];
        sum_sx[p] += sf[0];
        sum_sy[p] += sf[1];
        sum_sz[p] += sf[2];

        let inv_s = 1.0 / mesh.face_area_mag[f];
        update_span(
            p,
            mesh.face_centers_x[f],
            mesh.face_centers_y[f],
            mesh.face_centers_z[f],
            sf[0] * inv_s,
            sf[1] * inv_s,
            sf[2] * inv_s,
            &mut min_span,
            &mut max_span,
        );
    }

    let mut max_closure = 0.0_f64;
    let mut max_ar = 1.0_f64;
    for c in 0..n_cells {
        let err = norm([sum_sx[c], sum_sy[c], sum_sz[c]]);
        if err > max_closure {
            max_closure = err;
        }
        if min_span[c] > 0.0 && min_span[c].is_finite() {
            let ar = max_span[c] / min_span[c];
            if ar > max_ar {
                max_ar = ar;
            }
        }
    }

    if mesh.n_internal_faces == 0 {
        min_s_dot_d = 0.0;
    }

    let status = if !min_vol.is_finite()
        || min_vol <= 0.0
        || max_closure > 1e-10
        || (mesh.n_internal_faces > 0 && min_s_dot_d <= 0.0)
        || max_non_ortho_deg >= 85.0
    {
        MeshQualityStatus::Fail
    } else if max_non_ortho_deg > 70.0 || max_skew > 0.85 || max_ar > 1000.0 {
        MeshQualityStatus::Warn
    } else {
        MeshQualityStatus::Pass
    };

    MeshQualityReport {
        min_cell_volume: min_vol,
        max_cell_volume: max_vol,
        total_volume: total_vol,
        max_non_orthogonality_deg: max_non_ortho_deg,
        max_skewness: max_skew,
        max_aspect_ratio: max_ar,
        max_gauss_closure_error: max_closure,
        min_s_dot_d,
        status,
    }
}
