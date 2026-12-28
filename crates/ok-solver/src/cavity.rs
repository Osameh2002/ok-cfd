//! Lid-driven cavity post-processing helpers (streamfunction vortex center & centerline extrema).

use ok_fvm::VectorField;

/// Key quantitative flow features extracted from a 2D square cavity solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CavityMetrics {
    /// Primary vortex center X coordinate (`m`, minimum of streamfunction `psi`).
    pub vortex_x: f64,
    /// Primary vortex center Y coordinate (`m`, minimum of streamfunction `psi`).
    pub vortex_y: f64,
    /// Minimum streamfunction value `psi_min` (`m^2/s`).
    pub psi_min: f64,
    /// Minimum horizontal velocity `u_min` along vertical centerline `x = 0.5 * L`.
    pub u_center_min: f64,
    /// Minimum vertical velocity `v_min` along horizontal centerline `y = 0.5 * L`.
    pub v_center_min: f64,
    /// Maximum vertical velocity `v_max` along horizontal centerline `y = 0.5 * L`.
    pub v_center_max: f64,
}

/// Extract primary vortex center and centerline velocity extrema from a uniform `n x n` 2D cavity.
///
/// Streamfunction is computed by integrating `d(psi)/dy = u` upward from `y = 0` (`psi = 0`).
#[must_use]
pub fn extract_cavity_metrics(n: usize, length: f64, vel: &VectorField) -> CavityMetrics {
    let h = length / n as f64;
    let mut psi = vec![0.0_f64; n * n];
    for i in 0..n {
        let mut acc = 0.0_f64;
        for j in 0..n {
            let c = j * n + i;
            let u = vel.x[c];
            psi[c] = acc + 0.5 * h * u;
            acc += h * u;
        }
    }

    let mut psi_min = f64::INFINITY;
    let mut vortex_x = 0.0_f64;
    let mut vortex_y = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let val = psi[j * n + i];
            if val < psi_min {
                psi_min = val;
                vortex_x = (i as f64 + 0.5) * h;
                vortex_y = (j as f64 + 0.5) * h;
            }
        }
    }

    // Centerline extrema averaged across the two cells straddling x = L/2 or y = L/2 when n is even.
    let i_l = (n - 1) / 2;
    let i_r = n / 2;
    let mut u_min = f64::INFINITY;
    for j in 0..n {
        let u = 0.5 * (vel.x[j * n + i_l] + vel.x[j * n + i_r]);
        if u < u_min {
            u_min = u;
        }
    }

    let j_b = (n - 1) / 2;
    let j_t = n / 2;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for i in 0..n {
        let v = 0.5 * (vel.y[j_b * n + i] + vel.y[j_t * n + i]);
        if v < v_min {
            v_min = v;
        }
        if v > v_max {
            v_max = v;
        }
    }

    CavityMetrics {
        vortex_x,
        vortex_y,
        psi_min,
        u_center_min: u_min,
        v_center_min: v_min,
        v_center_max: v_max,
    }
}
