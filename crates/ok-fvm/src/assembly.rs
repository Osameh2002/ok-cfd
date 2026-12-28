//! Conservative FVM transport equation and pressure-correction assembly on Owner–Neighbor LDU.

use ok_linalg::LduMatrix;
use ok_mesh::Mesh;

use crate::fields::PressureBc;
use crate::limiters::SlopeLimiter;
use crate::metrics::FaceMetrics;

/// Convective face interpolation scheme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConvectionScheme {
    /// First-order upwind (unconditionally diagonally dominant).
    Upwind,
    /// Implicit first-order upwind + explicit central-differencing deferred correction.
    /// `blend = 1.0` yields full 2nd-order central accuracy at steady convergence.
    CentralDeferred(f64),
    /// Implicit first-order upwind + explicit slope-limited second-order upwind (SOU)
    /// deferred correction using cell gradients and limiter factors `psi[c] in [0, 1]`.
    LimitedLinearUpwind(SlopeLimiter),
}

/// Scalar boundary condition evaluated during transport assembly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarBoundaryCondition {
    /// Fixed Dirichlet value on boundary faces.
    FixedValue(f64),
    /// Zero normal gradient (outlet, adiabatic wall, symmetry).
    ZeroGradient,
    /// Prescribed inward diffusive flux (`W/m^2` for heat, `Pa/m`-equivalent for scalars).
    FixedInwardFlux(f64),
}

/// Assemble steady convection–diffusion transport equation into `mat` (zero heap allocations):
/// `div(m_dot * phi) - div(gamma * grad(phi)) = source_rhs`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_scalar_transport(
    mesh: &Mesh,
    metrics: &FaceMetrics,
    mass_flux: &[f64],
    gamma: f64,
    scheme: ConvectionScheme,
    phi_prev: &[f64],
    grad_x: &[f64],
    grad_y: &[f64],
    grad_z: &[f64],
    bcs: &[ScalarBoundaryCondition],
    source_rhs: Option<&[f64]>,
    mat: &mut LduMatrix,
) {
    assemble_scalar_transport_with_limiter(
        mesh, metrics, mass_flux, gamma, scheme, phi_prev, grad_x, grad_y, grad_z, None, bcs,
        source_rhs, mat,
    );
}

/// Same as [`assemble_scalar_transport`] with optional precomputed slope limiter slice `psi`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_scalar_transport_with_limiter(
    mesh: &Mesh,
    metrics: &FaceMetrics,
    mass_flux: &[f64],
    gamma: f64,
    scheme: ConvectionScheme,
    phi_prev: &[f64],
    grad_x: &[f64],
    grad_y: &[f64],
    grad_z: &[f64],
    psi: Option<&[f64]>,
    bcs: &[ScalarBoundaryCondition],
    source_rhs: Option<&[f64]>,
    mat: &mut LduMatrix,
) {
    mat.clear();

    if let Some(src) = source_rhs {
        for (rhs_i, (&s_i, &vol)) in mat
            .rhs
            .iter_mut()
            .zip(src.iter().zip(mesh.cell_volumes.iter()))
        {
            *rhs_i += s_i * vol;
        }
    }

    let blend = match scheme {
        ConvectionScheme::Upwind | ConvectionScheme::LimitedLinearUpwind(_) => 0.0,
        ConvectionScheme::CentralDeferred(b) => b.clamp(0.0, 1.0),
    };
    let use_limited_sou = matches!(scheme, ConvectionScheme::LimitedLinearUpwind(_));

    for f in 0..mesh.n_internal_faces {
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let w = mesh.weights[f];

        // Implicit over-relaxed orthogonal diffusion: gamma * |E_f| / |d_PN|
        let a_diff = gamma * metrics.ef_mag[f] / metrics.d_pn_mag[f];
        mat.diag[p] += a_diff;
        mat.diag[n] += a_diff;
        mat.upper[f] -= a_diff;
        mat.lower[f] -= a_diff;

        // Explicit non-orthogonal cross-diffusion deferred correction: gamma * (grad phi)_f . T_f
        let tx = metrics.tf_x[f];
        let ty = metrics.tf_y[f];
        let tz = metrics.tf_z[f];
        if tx != 0.0 || ty != 0.0 || tz != 0.0 {
            let omw = 1.0 - w;
            let gx = w * grad_x[p] + omw * grad_x[n];
            let gy = w * grad_y[p] + omw * grad_y[n];
            let gz = w * grad_z[p] + omw * grad_z[n];
            let f_non_ortho = gamma * (gx * tx + gy * ty + gz * tz);
            mat.rhs[p] += f_non_ortho;
            mat.rhs[n] -= f_non_ortho;
        }

        // Implicit First-Order Upwind convection
        let m_dot = mass_flux[f];
        let f_pos = m_dot.max(0.0);
        let f_neg = (-m_dot).max(0.0);
        mat.diag[p] += f_pos;
        mat.upper[f] -= f_neg;
        mat.diag[n] += f_neg;
        mat.lower[f] -= f_pos;

        // Explicit Deferred Correction (Central or Slope-Limited SOU)
        if blend > 0.0 {
            let phi_cd = w * phi_prev[p] + (1.0 - w) * phi_prev[n];
            let phi_upw = if m_dot >= 0.0 {
                phi_prev[p]
            } else {
                phi_prev[n]
            };
            let dc = blend * m_dot * (phi_cd - phi_upw);
            mat.rhs[p] -= dc;
            mat.rhs[n] += dc;
        } else if use_limited_sou {
            let fx = mesh.face_centers_x[f];
            let fy = mesh.face_centers_y[f];
            let fz = mesh.face_centers_z[f];
            let (u_id, lim) = if m_dot >= 0.0 {
                (p, psi.map_or(1.0, |s| s[p]))
            } else {
                (n, psi.map_or(1.0, |s| s[n]))
            };
            let delta = grad_x[u_id] * (fx - mesh.cell_centers_x[u_id])
                + grad_y[u_id] * (fy - mesh.cell_centers_y[u_id])
                + grad_z[u_id] * (fz - mesh.cell_centers_z[u_id]);
            let dc = m_dot * lim * delta;
            mat.rhs[p] -= dc;
            mat.rhs[n] += dc;
        }
    }

    let ni = mesh.n_internal_faces;
    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = bcs
            .get(pid)
            .copied()
            .unwrap_or(ScalarBoundaryCondition::ZeroGradient);
        for f in patch.start..patch.end {
            let p = mesh.owner[f];
            let area = mesh.face_area_mag[f];
            let dist_n = metrics.b_dist_n[f - ni];
            let m_dot = mass_flux[f];

            match bc {
                ScalarBoundaryCondition::FixedValue(phi_b) => {
                    let a_b = gamma * area / dist_n;
                    mat.diag[p] += a_b;
                    mat.rhs[p] += a_b * phi_b;
                    // Outward mass flux carries fixed boundary value if inflow, or fixed value cleanly
                    mat.rhs[p] -= m_dot * phi_b;
                }
                ScalarBoundaryCondition::ZeroGradient => {
                    if m_dot >= 0.0 {
                        mat.diag[p] += m_dot;
                    } else {
                        // Guarded explicit backflow preserves diagonal dominance.
                        mat.rhs[p] -= m_dot * phi_prev[p];
                    }
                }
                ScalarBoundaryCondition::FixedInwardFlux(q_in) => {
                    mat.rhs[p] += q_in * area;
                }
            }
        }
    }
}

/// Assemble steady convection–diffusion transport with spatially varying cell diffusivity
/// `gamma_cell[c]` and optional per-boundary-face diffusivity override `boundary_gamma_override`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_scalar_transport_var_gamma(
    mesh: &Mesh,
    metrics: &FaceMetrics,
    mass_flux: &[f64],
    gamma_cell: &[f64],
    boundary_gamma_override: Option<&[Option<f64>]>,
    scheme: ConvectionScheme,
    phi_prev: &[f64],
    grad_x: &[f64],
    grad_y: &[f64],
    grad_z: &[f64],
    psi: Option<&[f64]>,
    bcs: &[ScalarBoundaryCondition],
    source_rhs: Option<&[f64]>,
    mat: &mut LduMatrix,
) {
    mat.clear();

    if let Some(src) = source_rhs {
        for (rhs_i, (&s_i, &vol)) in mat
            .rhs
            .iter_mut()
            .zip(src.iter().zip(mesh.cell_volumes.iter()))
        {
            *rhs_i += s_i * vol;
        }
    }

    let blend = match scheme {
        ConvectionScheme::Upwind | ConvectionScheme::LimitedLinearUpwind(_) => 0.0,
        ConvectionScheme::CentralDeferred(b) => b.clamp(0.0, 1.0),
    };
    let use_limited_sou = matches!(scheme, ConvectionScheme::LimitedLinearUpwind(_));

    for f in 0..mesh.n_internal_faces {
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let w = mesh.weights[f];
        let omw = 1.0 - w;
        let gamma = w * gamma_cell[p] + omw * gamma_cell[n];

        let a_diff = gamma * metrics.ef_mag[f] / metrics.d_pn_mag[f];
        mat.diag[p] += a_diff;
        mat.diag[n] += a_diff;
        mat.upper[f] -= a_diff;
        mat.lower[f] -= a_diff;

        let tx = metrics.tf_x[f];
        let ty = metrics.tf_y[f];
        let tz = metrics.tf_z[f];
        if tx != 0.0 || ty != 0.0 || tz != 0.0 {
            let gx = w * grad_x[p] + omw * grad_x[n];
            let gy = w * grad_y[p] + omw * grad_y[n];
            let gz = w * grad_z[p] + omw * grad_z[n];
            let f_non_ortho = gamma * (gx * tx + gy * ty + gz * tz);
            mat.rhs[p] += f_non_ortho;
            mat.rhs[n] -= f_non_ortho;
        }

        let m_dot = mass_flux[f];
        let f_pos = m_dot.max(0.0);
        let f_neg = (-m_dot).max(0.0);
        mat.diag[p] += f_pos;
        mat.upper[f] -= f_neg;
        mat.diag[n] += f_neg;
        mat.lower[f] -= f_pos;

        if blend > 0.0 {
            let phi_cd = w * phi_prev[p] + omw * phi_prev[n];
            let phi_upw = if m_dot >= 0.0 {
                phi_prev[p]
            } else {
                phi_prev[n]
            };
            let dc = blend * m_dot * (phi_cd - phi_upw);
            mat.rhs[p] -= dc;
            mat.rhs[n] += dc;
        } else if use_limited_sou {
            let fx = mesh.face_centers_x[f];
            let fy = mesh.face_centers_y[f];
            let fz = mesh.face_centers_z[f];
            let (u_id, lim) = if m_dot >= 0.0 {
                (p, psi.map_or(1.0, |s| s[p]))
            } else {
                (n, psi.map_or(1.0, |s| s[n]))
            };
            let delta = grad_x[u_id] * (fx - mesh.cell_centers_x[u_id])
                + grad_y[u_id] * (fy - mesh.cell_centers_y[u_id])
                + grad_z[u_id] * (fz - mesh.cell_centers_z[u_id]);
            let dc = m_dot * lim * delta;
            mat.rhs[p] -= dc;
            mat.rhs[n] += dc;
        }
    }

    let ni = mesh.n_internal_faces;
    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = bcs
            .get(pid)
            .copied()
            .unwrap_or(ScalarBoundaryCondition::ZeroGradient);
        for f in patch.start..patch.end {
            let p = mesh.owner[f];
            let area = mesh.face_area_mag[f];
            let dist_n = metrics.b_dist_n[f - ni];
            let m_dot = mass_flux[f];
            let gamma = boundary_gamma_override
                .and_then(|arr| arr[f - ni])
                .unwrap_or(gamma_cell[p]);

            match bc {
                ScalarBoundaryCondition::FixedValue(phi_b) => {
                    let a_b = gamma * area / dist_n;
                    mat.diag[p] += a_b;
                    mat.rhs[p] += a_b * phi_b;
                    mat.rhs[p] -= m_dot * phi_b;
                }
                ScalarBoundaryCondition::ZeroGradient => {
                    if m_dot >= 0.0 {
                        mat.diag[p] += m_dot;
                    } else {
                        mat.rhs[p] -= m_dot * phi_prev[p];
                    }
                }
                ScalarBoundaryCondition::FixedInwardFlux(q_in) => {
                    mat.rhs[p] += q_in * area;
                }
            }
        }
    }
}

/// Assemble the symmetric positive definite (SPD) pressure-correction equation:
/// `div(rho * D * grad(p')) = div(m_dot*)`, pinned symmetrically at cell `0` if closed.
#[allow(clippy::too_many_arguments)]
pub fn assemble_pressure_correction(
    mesh: &Mesh,
    metrics: &FaceMetrics,
    rho: f64,
    d_cell: &[f64],
    mass_flux_star: &[f64],
    pressure_bcs: &[PressureBc],
    has_fixed_pressure: bool,
    mat: &mut LduMatrix,
) {
    mat.clear();

    for f in 0..mesh.n_internal_faces {
        let p = mesh.owner[f];
        let n = mesh.neighbor[f];
        let w = mesh.weights[f];
        let d_f = w * d_cell[p] + (1.0 - w) * d_cell[n];
        let coeff = rho * d_f * metrics.ef_mag[f] / metrics.d_pn_mag[f];
        mat.diag[p] += coeff;
        mat.diag[n] += coeff;
        mat.upper[f] -= coeff;
        mat.lower[f] -= coeff;

        let m_star = mass_flux_star[f];
        mat.rhs[p] -= m_star;
        mat.rhs[n] += m_star;
    }

    let ni = mesh.n_internal_faces;
    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = pressure_bcs
            .get(pid)
            .copied()
            .unwrap_or(PressureBc::ZeroGradient);
        for f in patch.start..patch.end {
            let p = mesh.owner[f];
            mat.rhs[p] -= mass_flux_star[f];
            if matches!(bc, PressureBc::FixedValue(_)) {
                let area = mesh.face_area_mag[f];
                let dist_n = metrics.b_dist_n[f - ni];
                let coeff = rho * d_cell[p] * area / dist_n;
                mat.diag[p] += coeff;
            }
        }
    }

    if !has_fixed_pressure {
        mat.pin_cell_symmetric(&mesh.owner[..ni], &mesh.neighbor, 0, 0.0);
    }
}
