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

/// Returns `true` for standard extruded-2D empty front/back planes whose unit thickness (`dz = 1 m`)
/// must be excluded when computing physical in-plane 2D cell aspect ratios.
fn is_empty_extrusion_patch(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "front_and_back" | "front_back" | "front" | "back" | "empty"
    )
}

/// Audit cell volumes, non-orthogonality, skewness, aspect ratio, and Gauss closure.
///
/// Allocates only three per-cell scratch arrays for Gauss closure and two for aspect ratio;
/// internal face sweeps perform zero heap allocations. For extruded 2D meshes carrying an empty
/// `front_and_back` patch, `max_aspect_ratio` measures physical in-plane `(x, y)` spans rather
/// than the arbitrary unit extrusion depth `dz = 1.0 m`.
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

    for patch in &mesh.patches {
        let skip_ar_span = is_empty_extrusion_patch(&patch.name);
        for f in patch.start..patch.end {
            let p = mesh.owner[f];
            let sf = [
                mesh.face_areas_x[f],
                mesh.face_areas_y[f],
                mesh.face_areas_z[f],
            ];
            sum_sx[p] += sf[0];
            sum_sy[p] += sf[1];
            sum_sz[p] += sf[2];

            if !skip_ar_span && mesh.face_area_mag[f] > 1e-30 {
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
        }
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

/// Non-orthogonality warning threshold (degrees) for the CAD quality heatmap and Model Tree.
pub const MESH_NON_ORTH_WARN_DEG: f64 = 45.0;
/// Skewness warning threshold for the CAD quality heatmap and Model Tree.
pub const MESH_SKEW_WARN: f64 = 0.7;
/// Aspect-ratio warning threshold for poor cell counting in the quality heatmap.
pub const MESH_AR_WARN: f64 = 20.0;

/// Per-cell mesh quality distributions and summary statistics for CAD heatmap visualization.
#[derive(Debug, Clone, PartialEq)]
pub struct CellQualityMap {
    /// Worst internal face non-orthogonality angle (`deg`) touching each cell.
    pub non_orth_deg: Vec<f64>,
    /// Worst internal face skewness (`0..`) touching each cell.
    pub skewness: Vec<f64>,
    /// Cell aspect ratio (`max_span / min_span`, `>= 1.0`).
    pub aspect_ratio: Vec<f64>,
    /// Maximum / mean non-orthogonality (`deg`) and count of cells `> 45°`.
    pub max_non_orth_deg: f64,
    pub mean_non_orth_deg: f64,
    pub poor_non_orth_count: usize,
    /// Maximum / mean skewness and count of cells `> 0.7`.
    pub max_skewness: f64,
    pub mean_skewness: f64,
    pub poor_skew_count: usize,
    /// Maximum / mean aspect ratio and count of cells `> 20`.
    pub max_aspect_ratio: f64,
    pub mean_aspect_ratio: f64,
    pub poor_ar_count: usize,
}

/// Compute finite per-cell `non_orth_deg`, `skewness`, and `aspect_ratio` fields in `f64`.
///
/// Guarantees zero `NaN`/`Inf` values even on degenerate zero-area axis or empty wedge faces.
#[must_use]
pub fn compute_cell_quality_map(mesh: &Mesh) -> CellQualityMap {
    let n_cells = mesh.n_cells;
    let mut non_orth = vec![0.0_f64; n_cells];
    let mut skew = vec![0.0_f64; n_cells];
    let mut min_span = vec![f64::INFINITY; n_cells];
    let mut max_span = vec![0.0_f64; n_cells];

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
        if d.is_finite() && d > 1e-30 {
            if d < min_s[cell] {
                min_s[cell] = d;
            }
            if d > max_s[cell] {
                max_s[cell] = d;
            }
        }
    };

    for f in 0..mesh.n_internal_faces {
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let s_mag = mesh.face_area_mag[f];
        if !s_mag.is_finite() || s_mag <= 1e-30 {
            continue;
        }
        let sf = [
            mesh.face_areas_x[f],
            mesh.face_areas_y[f],
            mesh.face_areas_z[f],
        ];
        let d = [mesh.d_pn_x[f], mesh.d_pn_y[f], mesh.d_pn_z[f]];
        let d_mag = norm(d);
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

        if d_mag.is_finite() && d_mag > 1e-30 {
            let s_dot_d = dot(sf, d);
            let cos_theta = (s_dot_d / (s_mag * d_mag)).clamp(-1.0, 1.0);
            let angle_deg = cos_theta.acos().to_degrees();
            if angle_deg.is_finite() {
                if angle_deg > non_orth[p] {
                    non_orth[p] = angle_deg;
                }
                if angle_deg > non_orth[n] {
                    non_orth[n] = angle_deg;
                }
            }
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
                let sk = norm([fx - ix, fy - iy, fz - iz]) / d_mag;
                if sk.is_finite() {
                    if sk > skew[p] {
                        skew[p] = sk;
                    }
                    if sk > skew[n] {
                        skew[n] = sk;
                    }
                }
            }
        }
    }

    for patch in &mesh.patches {
        if is_empty_extrusion_patch(&patch.name) {
            continue;
        }
        for f in patch.start..patch.end {
            let s_mag = mesh.face_area_mag[f];
            if !s_mag.is_finite() || s_mag <= 1e-30 {
                continue;
            }
            let inv_s = 1.0 / s_mag;
            update_span(
                mesh.owner[f],
                mesh.face_centers_x[f],
                mesh.face_centers_y[f],
                mesh.face_centers_z[f],
                mesh.face_areas_x[f] * inv_s,
                mesh.face_areas_y[f] * inv_s,
                mesh.face_areas_z[f] * inv_s,
                &mut min_span,
                &mut max_span,
            );
        }
    }

    let mut ar = vec![1.0_f64; n_cells];
    let (mut max_no, mut sum_no, mut poor_no) = (0.0_f64, 0.0_f64, 0_usize);
    let (mut max_sk, mut sum_sk, mut poor_sk) = (0.0_f64, 0.0_f64, 0_usize);
    let (mut max_ar, mut sum_ar, mut poor_ar) = (1.0_f64, 0.0_f64, 0_usize);

    for c in 0..n_cells {
        let val_ar = if min_span[c] > 0.0 && min_span[c].is_finite() {
            let r = max_span[c] / min_span[c];
            if r.is_finite() && r >= 1.0 {
                r
            } else {
                1.0
            }
        } else {
            1.0
        };
        ar[c] = val_ar;

        let no = non_orth[c];
        let sk = skew[c];
        if no > max_no {
            max_no = no;
        }
        sum_no += no;
        if no > MESH_NON_ORTH_WARN_DEG {
            poor_no += 1;
        }
        if sk > max_sk {
            max_sk = sk;
        }
        sum_sk += sk;
        if sk > MESH_SKEW_WARN {
            poor_sk += 1;
        }
        if val_ar > max_ar {
            max_ar = val_ar;
        }
        sum_ar += val_ar;
        if val_ar > MESH_AR_WARN {
            poor_ar += 1;
        }
    }

    let inv_n = if n_cells > 0 {
        1.0 / n_cells as f64
    } else {
        0.0
    };
    if n_cells == 0 {
        max_ar = 0.0;
    }

    CellQualityMap {
        non_orth_deg: non_orth,
        skewness: skew,
        aspect_ratio: ar,
        max_non_orth_deg: max_no,
        mean_non_orth_deg: sum_no * inv_n,
        poor_non_orth_count: poor_no,
        max_skewness: max_sk,
        mean_skewness: sum_sk * inv_n,
        poor_skew_count: poor_sk,
        max_aspect_ratio: max_ar,
        mean_aspect_ratio: sum_ar * inv_n,
        poor_ar_count: poor_ar,
    }
}
