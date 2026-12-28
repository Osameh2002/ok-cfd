//! Rhie–Chow collocated face mass-flux interpolation and consistent SIMPLE flux correction.

use ok_mesh::Mesh;

use crate::fields::{PressureBc, VectorField, VelocityBc};
use crate::metrics::FaceMetrics;

/// Compute face mass fluxes `mass_flux` (`kg/s`) using Rhie–Chow interpolation on internal faces
/// and exact boundary flux conditions on boundary patches.
///
/// Performs **zero heap allocations**.
#[allow(clippy::too_many_arguments)]
pub fn compute_rhie_chow_flux(
    mesh: &Mesh,
    metrics: &FaceMetrics,
    rho: f64,
    u: &VectorField,
    p: &[f64],
    dp_dx: &[f64],
    dp_dy: &[f64],
    dp_dz: &[f64],
    d_cell: &[f64],
    vel_bcs: &[VelocityBc],
    mass_flux: &mut [f64],
) {
    let ni = mesh.n_internal_faces;

    for f in 0..ni {
        let p_id = mesh.owner[f];
        let n_id = mesh.neighbor[f];
        let w = mesh.weights[f];
        let omw = 1.0 - w;

        let uf = w * u.x[p_id] + omw * u.x[n_id];
        let vf = w * u.y[p_id] + omw * u.y[n_id];
        let wf = w * u.z[p_id] + omw * u.z[n_id];
        let u_dot_s =
            uf * mesh.face_areas_x[f] + vf * mesh.face_areas_y[f] + wf * mesh.face_areas_z[f];

        let d_f = w * d_cell[p_id] + omw * d_cell[n_id];
        let gpx = w * dp_dx[p_id] + omw * dp_dx[n_id];
        let gpy = w * dp_dy[p_id] + omw * dp_dy[n_id];
        let gpz = w * dp_dz[p_id] + omw * dp_dz[n_id];
        let grad_dot_dhat =
            gpx * metrics.d_pn_ux[f] + gpy * metrics.d_pn_uy[f] + gpz * metrics.d_pn_uz[f];

        let compact_grad = (p[n_id] - p[p_id]) / metrics.d_pn_mag[f];
        let rc_corr = d_f * metrics.ef_mag[f] * (compact_grad - grad_dot_dhat);
        mass_flux[f] = rho * (u_dot_s - rc_corr);
    }

    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = vel_bcs.get(pid).copied().unwrap_or(VelocityBc::Symmetry);
        for f in patch.start..patch.end {
            let p_id = mesh.owner[f];
            mass_flux[f] = match bc {
                VelocityBc::Fixed(vel) => {
                    rho * (vel[0] * mesh.face_areas_x[f]
                        + vel[1] * mesh.face_areas_y[f]
                        + vel[2] * mesh.face_areas_z[f])
                }
                VelocityBc::ZeroGradient => {
                    rho * (u.x[p_id] * mesh.face_areas_x[f]
                        + u.y[p_id] * mesh.face_areas_y[f]
                        + u.z[p_id] * mesh.face_areas_z[f])
                }
                VelocityBc::Symmetry => 0.0,
            };
        }
    }
}

/// Apply the consistent SIMPLE mass-flux correction from `p_prime` so local continuity matches
/// the solved pressure-correction equation.
pub fn correct_mass_flux(
    mesh: &Mesh,
    metrics: &FaceMetrics,
    rho: f64,
    d_cell: &[f64],
    p_prime: &[f64],
    pressure_bcs: &[PressureBc],
    mass_flux: &mut [f64],
) {
    let ni = mesh.n_internal_faces;
    for f in 0..ni {
        let p_id = mesh.owner[f];
        let n_id = mesh.neighbor[f];
        let w = mesh.weights[f];
        let d_f = w * d_cell[p_id] + (1.0 - w) * d_cell[n_id];
        let coeff = rho * d_f * metrics.ef_mag[f] / metrics.d_pn_mag[f];
        mass_flux[f] -= coeff * (p_prime[n_id] - p_prime[p_id]);
    }

    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = pressure_bcs
            .get(pid)
            .copied()
            .unwrap_or(PressureBc::ZeroGradient);
        if matches!(bc, PressureBc::FixedValue(_)) {
            for f in patch.start..patch.end {
                let p_id = mesh.owner[f];
                let area = mesh.face_area_mag[f];
                let dist_n = metrics.b_dist_n[f - ni];
                let coeff = rho * d_cell[p_id] * area / dist_n;
                mass_flux[f] += coeff * p_prime[p_id];
            }
        }
    }
}
