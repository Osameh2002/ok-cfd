//! Slope / gradient limiters (Barth–Jespersen and Venkatakrishnan) with zero hot-loop allocation.

use ok_mesh::Mesh;

/// Slope limiter family applied to second-order linear-upwind face reconstruction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SlopeLimiter {
    /// Unbounded second-order reconstruction (`psi = 1`).
    None,
    /// Barth–Jespersen piecewise-linear monotonic limiter.
    BarthJespersen,
    /// Venkatakrishnan smooth differentiable limiter with threshold coefficient `k` (typically `1.0..=5.0`).
    Venkatakrishnan {
        /// Dimensional threshold coefficient `K` in `eps^2 = (K * h)^3`.
        k: f64,
    },
}

/// Preallocated scratch workspace for computing cell limiter factors `psi[c] in [0, 1]`.
#[derive(Debug, Clone)]
pub struct LimiterWorkspace {
    /// Local minimum neighbor+cell value per cell.
    pub phi_min: Vec<f64>,
    /// Local maximum neighbor+cell value per cell.
    pub phi_max: Vec<f64>,
    /// Final limiter factor per cell (`0.0 <= psi[c] <= 1.0`).
    pub psi: Vec<f64>,
    /// Characteristic cell length `h_P = V_P^(1/3)` precomputed once.
    h_cell: Vec<f64>,
}

impl LimiterWorkspace {
    /// Allocate limiter scratch buffers once for `mesh`.
    #[must_use]
    pub fn new(mesh: &Mesh) -> Self {
        let nc = mesh.n_cells;
        let h_cell: Vec<f64> = mesh.cell_volumes.iter().map(|v| v.cbrt()).collect();
        Self {
            phi_min: vec![0.0; nc],
            phi_max: vec![0.0; nc],
            psi: vec![1.0; nc],
            h_cell,
        }
    }

    /// Compute cell-centered slope limiter values `self.psi` with **zero heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn compute<F>(
        &mut self,
        mesh: &Mesh,
        limiter: SlopeLimiter,
        phi: &[f64],
        grad_x: &[f64],
        grad_y: &[f64],
        grad_z: &[f64],
        dirichlet_value: F,
    ) where
        F: Fn(usize) -> Option<f64>,
    {
        if matches!(limiter, SlopeLimiter::None) {
            self.psi.fill(1.0);
            return;
        }

        let nc = mesh.n_cells;
        for c in 0..nc {
            self.phi_min[c] = phi[c];
            self.phi_max[c] = phi[c];
            self.psi[c] = 1.0;
        }

        let ni = mesh.n_internal_faces;
        for f in 0..ni {
            let p = mesh.owner[f];
            let n = mesh.neighbor[f];
            let vp = phi[p];
            let vn = phi[n];
            if vn < self.phi_min[p] {
                self.phi_min[p] = vn;
            }
            if vn > self.phi_max[p] {
                self.phi_max[p] = vn;
            }
            if vp < self.phi_min[n] {
                self.phi_min[n] = vp;
            }
            if vp > self.phi_max[n] {
                self.phi_max[n] = vp;
            }
        }

        for (pid, patch) in mesh.patches.iter().enumerate() {
            let Some(phi_b) = dirichlet_value(pid) else {
                continue;
            };
            for &p in &mesh.owner[patch.start..patch.end] {
                if phi_b < self.phi_min[p] {
                    self.phi_min[p] = phi_b;
                }
                if phi_b > self.phi_max[p] {
                    self.phi_max[p] = phi_b;
                }
            }
        }

        for f in 0..ni {
            let p = mesh.owner[f];
            let n = mesh.neighbor[f];
            let fx = mesh.face_centers_x[f];
            let fy = mesh.face_centers_y[f];
            let fz = mesh.face_centers_z[f];

            let dp = grad_x[p] * (fx - mesh.cell_centers_x[p])
                + grad_y[p] * (fy - mesh.cell_centers_y[p])
                + grad_z[p] * (fz - mesh.cell_centers_z[p]);
            let lp = eval_limiter(
                limiter,
                dp,
                self.phi_max[p] - phi[p],
                self.phi_min[p] - phi[p],
                self.h_cell[p],
            );
            if lp < self.psi[p] {
                self.psi[p] = lp;
            }

            let dn = grad_x[n] * (fx - mesh.cell_centers_x[n])
                + grad_y[n] * (fy - mesh.cell_centers_y[n])
                + grad_z[n] * (fz - mesh.cell_centers_z[n]);
            let ln = eval_limiter(
                limiter,
                dn,
                self.phi_max[n] - phi[n],
                self.phi_min[n] - phi[n],
                self.h_cell[n],
            );
            if ln < self.psi[n] {
                self.psi[n] = ln;
            }
        }
    }
}

#[inline]
fn eval_limiter(limiter: SlopeLimiter, delta: f64, d_max: f64, d_min: f64, h: f64) -> f64 {
    if delta == 0.0 {
        return 1.0;
    }
    match limiter {
        SlopeLimiter::None => 1.0,
        SlopeLimiter::BarthJespersen => {
            if delta > 0.0 {
                (d_max / delta).clamp(0.0, 1.0)
            } else {
                (d_min / delta).clamp(0.0, 1.0)
            }
        }
        SlopeLimiter::Venkatakrishnan { k } => {
            let eps = k * h;
            let eps2 = eps * eps * eps;
            let d1 = if delta > 0.0 { d_max } else { d_min };
            let d2 = delta;
            let num = (d1 * d1 + eps2) * d2 + 2.0 * d2 * d2 * d1;
            let den = d1 * d1 + 2.0 * d2 * d2 + d1 * d2 + eps2;
            if den.abs() <= 1e-30 {
                1.0
            } else {
                (num / (d2 * den)).clamp(0.0, 1.0)
            }
        }
    }
}
