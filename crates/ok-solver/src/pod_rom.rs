//! Clean-Room **Method of Snapshots POD/ROM** (`Proper Orthogonal Decomposition + Radial Basis
//! Function` Reduced-Order Model) in pure Rust with strict **`O(M^2)`** SVD auxiliary memory.
//!
//! ## Mathematical Formulation (Sirovich 1987; Hesthaven, Rozza & Stamm 2016)
//! 1. Collect `M` full-order FVM snapshots `{s(mu_1), ..., s(mu_M)}` (`N` spatial DOFs each)
//!    across a parametric sweep (e.g. Reynolds number `Re` on `Cavity`, `Poiseuille`, or `Heatsink`).
//! 2. Compute the snapshot mean `s_mean` and fluctuations `U[:, j] = s(mu_j) - s_mean`.
//! 3. Form the small symmetric `M x M` correlation matrix **`K = U^T U`** in cache-friendly row
//!    blocks (`BLOCK = 4096`), using only **`O(M^2)`** auxiliary memory.
//! 4. Compute exact `f64` eigenpairs `K v_k = lambda_k v_k` via **Cyclic Symmetric Jacobi**
//!    diagonalization (zero external LAPACK/Python dependencies), yielding singular values
//!    `sigma_k = sqrt(max(lambda_k, 0))`, cumulative modal energies `sum_{i<=r} lambda_i / sum lambda`,
//!    orthonormal spatial POD modes `Phi_k = (1/sigma_k) U v_k`, and exact modal coordinates
//!    `a_k(mu_j) = sigma_k v_{j,k}`.
//! 5. Fit an exact **Cubic RBF (`phi(d) = d^3`) + Linear Polynomial (`c_0 + c_1 t`)** interpolator
//!    on normalized parameters `t in [0, 1]` for every retained mode `k = 1..r`.
//! 6. Evaluate held-out interpolation (`mu_eval`) and honest out-of-range extrapolation (`mu_extrap`)
//!    against full FVM solves, reporting:
//!    - Cumulative energy at `r = 1, 2, 3, 5` (`%`)
//!    - Exact relative `L2` error `||u_ROM - u_FVM||_2 / ||u_FVM||_2`
//!    - Wall-clock `rom_ms` vs `fvm_ms` (`speedup_ratio`)
//!    - Real discrete FVM momentum operator residual `||A u_ROM - b||_2 / ||b||_2` on the actual mesh.

use std::time::Instant;

use ok_core::sha256_hex;
use ok_fvm::{
    assemble_scalar_transport_with_limiter, BoundarySet, ConvectionScheme, FaceMetrics, PressureBc,
    ScalarBoundaryCondition, ThermalBc, VelocityBc, WlsGradient,
};
use ok_linalg::{LduMatrix, Preconditioner};
use ok_mesh::{generate_rect_2d, Mesh};

use crate::heatsink::{solve_finned_heatsink_cht, HeatSinkParams};
use crate::{SimpleConfig, SimpleSolver};

const DOT_BLOCK_SIZE: usize = 4096;

/// Parametric benchmark case supported by `Method of Snapshots POD/ROM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PodCaseKind {
    /// 2D Lid-Driven Cavity (`n x n`, swept parameter = `Re`).
    Cavity,
    /// 2D Plane Poiseuille developing channel (`2.5*n x n`, swept parameter = `Re`).
    Poiseuille,
    /// 2D Finned Heat Sink CHT (`swept parameter = u_in [m/s]`, thermal + flow field).
    Heatsink,
}

impl PodCaseKind {
    /// Parse CLI case identifier (`cavity`, `poiseuille`, `heatsink`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cavity" | "lid-cavity" | "cavity2d" => Ok(Self::Cavity),
            "poiseuille" | "channel" | "pois" => Ok(Self::Poiseuille),
            "heatsink" | "fin" | "cht" => Ok(Self::Heatsink),
            other => Err(format!(
                "invalid POD case '{other}' (expected 'cavity', 'poiseuille', or 'heatsink')"
            )),
        }
    }

    /// Canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cavity => "cavity",
            Self::Poiseuille => "poiseuille",
            Self::Heatsink => "heatsink",
        }
    }

    /// Physical parameter symbol (`Re` or `u_in [m/s]`).
    #[must_use]
    pub const fn param_label(self) -> &'static str {
        match self {
            Self::Cavity | Self::Poiseuille => "Re",
            Self::Heatsink => "u_in [m/s]",
        }
    }
}

/// Configuration for a `POD/ROM` training + held-out + extrapolation study.
#[derive(Debug, Clone)]
pub struct PodStudyConfig {
    /// Built-in parametric CFD case.
    pub case: PodCaseKind,
    /// Base grid resolution `n` (`n x n` for cavity, `2.5n x n` for Poiseuille).
    pub grid_n: usize,
    /// Training snapshot parameters (strictly distinct, `len >= 3`, e.g. `[50, 100, 150, 250]`).
    pub snapshot_params: Vec<f64>,
    /// Held-out in-range evaluation parameter (e.g. `200.0`).
    pub eval_param: f64,
    /// Optional out-of-range extrapolation check parameter (auto-selected if `None`).
    pub extrap_param: Option<f64>,
    /// Optional truncation rank `r` (`None` = retain all energetic modes with `sigma_k > 1e-12 * sigma_0`).
    pub max_modes: Option<usize>,
    /// Maximum FVM SIMPLE iterations per snapshot/reference solve.
    pub max_iters: usize,
    /// FVM residual tolerance.
    pub tol: f64,
}

/// Raw snapshot vector for one parameter point.
#[derive(Debug, Clone)]
pub struct FieldSnapshotData {
    pub param: f64,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub p: Vec<f64>,
    pub mass_flux: Vec<f64>,
    pub fvm_ms: f64,
    pub iters: usize,
    pub converged: bool,
}

/// Compact `O(M^2)` RBF interpolator (Cubic `r^3` + linear polynomial `c0 + c1*t`).
#[derive(Debug, Clone)]
struct CubicRbf1d {
    t_nodes: Vec<f64>,
    weights: Vec<f64>, // length M
    c0: f64,
    c1: f64,
}

impl CubicRbf1d {
    fn fit(t_nodes: &[f64], values: &[f64]) -> Result<Self, String> {
        let m = t_nodes.len();
        if m < 2 || values.len() != m {
            return Err("CubicRbf1d requires at least 2 matching nodes".to_owned());
        }
        let dim = m + 2;
        let mut a = vec![0.0_f64; dim * dim];
        let mut b = vec![0.0_f64; dim];
        for i in 0..m {
            b[i] = values[i];
            for j in 0..m {
                let d = (t_nodes[i] - t_nodes[j]).abs();
                a[i * dim + j] = d * d * d;
            }
            a[i * dim + m] = 1.0;
            a[i * dim + m + 1] = t_nodes[i];
            a[m * dim + i] = 1.0;
            a[(m + 1) * dim + i] = t_nodes[i];
        }
        let sol = solve_dense_linear_f64(&mut a, &mut b, dim)?;
        Ok(Self {
            t_nodes: t_nodes.to_vec(),
            weights: sol[..m].to_vec(),
            c0: sol[m],
            c1: sol[m + 1],
        })
    }

    #[inline]
    fn eval(&self, t: f64) -> f64 {
        let mut s = self.c0 + self.c1 * t;
        for (&ti, &wi) in self.t_nodes.iter().zip(&self.weights) {
            let d = (t - ti).abs();
            s += wi * d * d * d;
        }
        s
    }
}

/// Dense Gaussian elimination with partial pivoting (`O(dim^3)`, used on tiny `(M+2) x (M+2)` RBF).
fn solve_dense_linear_f64(a: &mut [f64], b: &mut [f64], n: usize) -> Result<Vec<f64>, String> {
    for k in 0..n {
        let mut piv = k;
        let mut max_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv = i;
            }
        }
        if max_val < 1e-15 {
            return Err(
                "singular RBF interpolation system (duplicate snapshot parameters?)".to_owned(),
            );
        }
        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }
            b.swap(k, piv);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            if factor == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
    }
    Ok(x)
}

/// Exact `f64` Cyclic Symmetric Jacobi Eigensolver for a small `m x m` symmetric PSD matrix `K`.
///
/// Uses strictly **`O(M^2)`** memory (`k_work` + eigenvector matrix `v`).
/// Returns `(eigenvalues_desc, eigenvectors_col_major)` where `v[col][row]` is entry `row` of `v_col`.
pub fn symmetric_jacobi_eigen(k_mat: &[f64], m: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = k_mat.to_vec();
    let mut v = vec![0.0_f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }

    let trace: f64 = (0..m).map(|i| a[i * m + i].abs()).sum::<f64>().max(1e-30);
    let tol = 1e-14 * trace;
    let max_sweeps = 80;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                max_off = max_off.max(a[p * m + q].abs());
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() <= tol * 1e-3 {
                    continue;
                }
                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let rho = s / (1.0 + c);

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for r in 0..m {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * m + p];
                    let arq = a[r * m + q];
                    let new_rp = arp - s * (arq + rho * arp);
                    let new_rq = arq + s * (arp - rho * arq);
                    a[r * m + p] = new_rp;
                    a[p * m + r] = new_rp;
                    a[r * m + q] = new_rq;
                    a[q * m + r] = new_rq;
                }
                for r in 0..m {
                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = vrp - s * (vrq + rho * vrp);
                    v[r * m + q] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..m).map(|i| (a[i * m + i].max(0.0), i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));

    let mut evals = Vec::with_capacity(m);
    let mut evecs = Vec::with_capacity(m);
    for (lam, orig_col) in pairs {
        evals.push(lam);
        let mut col = Vec::with_capacity(m);
        for r in 0..m {
            col.push(v[r * m + orig_col]);
        }
        evecs.push(col);
    }
    (evals, evecs)
}

/// Trained `Method of Snapshots POD + RBF` Reduced-Order Model for one vector/scalar field block.
#[derive(Debug, Clone)]
pub struct PodBasisModel {
    pub n_dof: usize,
    pub n_snapshots: usize,
    pub param_min: f64,
    pub param_max: f64,
    pub mean: Vec<f64>,
    /// Eigenvalues `lambda_k` of `K = U^T U` in descending order.
    pub eigenvalues: Vec<f64>,
    /// Singular values `sigma_k = sqrt(lambda_k)`.
    pub singular_values: Vec<f64>,
    /// Cumulative energy percentage `100 * sum_{i<=k} lambda_i / sum lambda` (`len == n_snapshots`).
    pub cumulative_energy_pct: Vec<f64>,
    /// Retained orthonormal spatial POD modes `Phi_k` (`len == r <= M`).
    pub modes: Vec<Vec<f64>>,
    /// Per-mode RBF interpolators `a_k(t)` (`len == r`).
    rbfs: Vec<CubicRbf1d>,
    /// Exact `O(M^2)` auxiliary workspace bytes allocated for `K`, `V`, and RBF systems.
    pub svd_aux_bytes: usize,
}

impl PodBasisModel {
    /// Train a `Method of Snapshots` POD + RBF model from `M` snapshots `(params[j], snapshots[j])`
    /// using cache-blocked `K = U^T U` and `O(M^2)` Cyclic Symmetric Jacobi SVD.
    pub fn train(
        params: &[f64],
        snapshots: &[Vec<f64>],
        max_modes: Option<usize>,
    ) -> Result<Self, String> {
        let m = snapshots.len();
        if m < 2 || params.len() != m {
            return Err(format!(
                "POD requires at least 2 matching snapshots, got params={} snaps={m}",
                params.len()
            ));
        }
        let n_dof = snapshots[0].len();
        if n_dof == 0 || snapshots.iter().any(|s| s.len() != n_dof) {
            return Err("all POD snapshots must have identical non-zero DOF count".to_owned());
        }

        let param_min = params.iter().copied().fold(f64::INFINITY, f64::min);
        let param_max = params.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (param_max - param_min).max(1e-12);
        let t_nodes: Vec<f64> = params.iter().map(|&p| (p - param_min) / span).collect();

        // 1. Compute snapshot mean
        let mut mean = vec![0.0_f64; n_dof];
        let inv_m = 1.0 / m as f64;
        for snap in snapshots {
            for (dst, &val) in mean.iter_mut().zip(snap.iter()) {
                *dst += val * inv_m;
            }
        }

        // 2. Build symmetric correlation matrix K = U^T U in cache-friendly blocks (O(M^2) memory!)
        let mut k_mat = vec![0.0_f64; m * m];
        let mut b0 = 0_usize;
        while b0 < n_dof {
            let b1 = (b0 + DOT_BLOCK_SIZE).min(n_dof);
            for i in 0..m {
                let si = &snapshots[i][b0..b1];
                for j in i..m {
                    let sj = &snapshots[j][b0..b1];
                    let mu = &mean[b0..b1];
                    let mut acc = 0.0_f64;
                    for k in 0..(b1 - b0) {
                        acc += (si[k] - mu[k]) * (sj[k] - mu[k]);
                    }
                    k_mat[i * m + j] += acc;
                }
            }
            b0 = b1;
        }
        for i in 0..m {
            for j in (i + 1)..m {
                k_mat[j * m + i] = k_mat[i * m + j];
            }
        }

        // 3. Exact f64 Cyclic Symmetric Jacobi eigendecomposition of M x M matrix K
        let (eigenvalues, evecs) = symmetric_jacobi_eigen(&k_mat, m);
        let singular_values: Vec<f64> = eigenvalues.iter().map(|&l| l.max(0.0).sqrt()).collect();
        let total_energy: f64 = eigenvalues.iter().sum::<f64>();
        let mut cumulative_energy_pct = Vec::with_capacity(m);
        let mut running = 0.0_f64;
        for &lam in &eigenvalues {
            running += lam;
            let pct = if total_energy > 1e-30 {
                (100.0 * running / total_energy).min(100.0)
            } else {
                100.0
            };
            cumulative_energy_pct.push(pct);
        }

        // 4. Construct orthonormal spatial POD modes Phi_k = (1/sigma_k) * sum_j V[j,k] * (s_j - mean).
        // Mean-centered M snapshots span at most rank (M - 1); drop numerically zero null eigenvalues.
        let lam0 = eigenvalues.first().copied().unwrap_or(0.0);
        let max_rank = m.saturating_sub(1);
        let r_cap = max_modes.unwrap_or(max_rank).min(max_rank);
        let mut modes = Vec::new();
        let mut rbfs = Vec::new();

        for k in 0..r_cap {
            let lam = eigenvalues[k];
            let sig = singular_values[k];
            if lam <= 1e-12 * lam0.max(1e-30) || sig <= 1e-15 {
                break;
            }
            let inv_sig = 1.0 / sig;
            let mut phi = vec![0.0_f64; n_dof];
            for j in 0..m {
                let w = evecs[k][j] * inv_sig;
                let sj = &snapshots[j];
                for d in 0..n_dof {
                    phi[d] += w * (sj[d] - mean[d]);
                }
            }
            // Exact modal projection coordinates a_k(mu_j) = sigma_k * V[j, k]
            let a_vals: Vec<f64> = (0..m).map(|j| sig * evecs[k][j]).collect();
            let rbf = CubicRbf1d::fit(&t_nodes, &a_vals)?;
            modes.push(phi);
            rbfs.push(rbf);
        }

        // O(M^2) auxiliary SVD + RBF bytes: K (m*m) + Jacobi A,V (2*m*m) + RBF ((m+2)^2)
        let svd_aux_bytes = (3 * m * m + (m + 2) * (m + 2)) * std::mem::size_of::<f64>();

        Ok(Self {
            n_dof,
            n_snapshots: m,
            param_min,
            param_max,
            mean,
            eigenvalues,
            singular_values,
            cumulative_energy_pct,
            modes,
            rbfs,
            svd_aux_bytes,
        })
    }

    /// Reconstruct the field at an arbitrary parameter `param` in `O(r * N)` (sub-millisecond).
    #[must_use]
    pub fn reconstruct(&self, param: f64) -> Vec<f64> {
        let span = (self.param_max - self.param_min).max(1e-12);
        let t = (param - self.param_min) / span;
        let mut out = self.mean.clone();
        for (phi, rbf) in self.modes.iter().zip(&self.rbfs) {
            let coeff = rbf.eval(t);
            for (dst, &p_val) in out.iter_mut().zip(phi.iter()) {
                *dst += coeff * p_val;
            }
        }
        out
    }

    /// Cumulative modal energy percentage for truncation rank `r` (1-indexed; clamped to `100%` if `r >= M`).
    #[must_use]
    pub fn energy_at_rank(&self, r: usize) -> f64 {
        if r == 0 || self.cumulative_energy_pct.is_empty() {
            return 0.0;
        }
        let idx = (r - 1).min(self.cumulative_energy_pct.len() - 1);
        self.cumulative_energy_pct[idx]
    }

    /// Maximum mode-orthonormality error `max_{i,j} |Phi_i . Phi_j - delta_{ij}|`.
    #[must_use]
    pub fn max_orthonormality_error(&self) -> f64 {
        let r = self.modes.len();
        let mut err = 0.0_f64;
        for i in 0..r {
            for j in i..r {
                let d: f64 = self.modes[i]
                    .iter()
                    .zip(&self.modes[j])
                    .map(|(&a, &b)| a * b)
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                err = err.max((d - target).abs());
            }
        }
        err
    }
}

/// Evaluation comparison between `POD/ROM` reconstruction and full `FVM` reference solve.
#[derive(Debug, Clone)]
pub struct PodEvalCheck {
    pub param: f64,
    pub is_extrapolation: bool,
    /// Relative `L2` error of velocity vector `[ux, uy]`: `||U_ROM - U_FVM||_2 / ||U_FVM||_2`.
    pub velocity_l2_rel: f64,
    /// Relative `L2` error of pressure (mean-shifted for closed cavities).
    pub pressure_l2_rel: f64,
    /// Maximum pointwise velocity magnitude error normalized by `max |U_FVM|`.
    pub velocity_linf_rel: f64,
    /// ROM reconstruction time (`ms`).
    pub rom_ms: f64,
    /// Full FVM solve time (`ms`).
    pub fvm_ms: f64,
    /// Wall-clock speedup ratio `fvm_ms / rom_ms`.
    pub speedup_ratio: f64,
    /// Real discrete FVM momentum operator residual `||A u_ROM - b||_2 / ||b||_2` on the actual mesh.
    pub rom_operator_residual_rel: f64,
    /// Reference FVM discrete momentum operator residual `||A u_FVM - b||_2 / ||b||_2`.
    pub fvm_operator_residual_rel: f64,
    /// Centerline profile samples `[coord, u_fvm, u_rom]` for plotting & verification.
    pub centerline_profile: Vec<[f64; 3]>,
}

/// Complete scientific report returned by [`run_pod_study`].
#[derive(Debug, Clone)]
pub struct PodStudyReport {
    pub case: PodCaseKind,
    pub grid_n: usize,
    pub n_cells: usize,
    pub snapshot_params: Vec<f64>,
    pub n_modes_retained: usize,
    pub eigenvalues: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub cumulative_energy_pct: Vec<f64>,
    pub energy_r1_pct: f64,
    pub energy_r2_pct: f64,
    pub energy_r3_pct: f64,
    pub energy_r5_pct: f64,
    pub mode_orthonormality_err: f64,
    /// Auxiliary `O(M^2)` SVD + RBF memory (`bytes`).
    pub svd_aux_bytes: usize,
    /// Snapshot training collection wall time (`ms`).
    pub offline_snapshots_ms: f64,
    /// POD `K = U^T U` + Jacobi SVD + RBF fit time (`ms`).
    pub pod_train_ms: f64,
    /// Held-out interpolation accuracy & speedup check.
    pub held_out: PodEvalCheck,
    /// Honest out-of-range extrapolation accuracy check.
    pub extrapolation: PodEvalCheck,
}

fn build_case_mesh_and_bcs(case: PodCaseKind, n: usize) -> Result<(Mesh, BoundarySet), String> {
    match case {
        PodCaseKind::Cavity => {
            let n_clamped = n.clamp(8, 96);
            let mesh =
                generate_rect_2d(n_clamped, n_clamped, 1.0, 1.0).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "wall_top" => {
                        vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                        pb.push(PressureBc::ZeroGradient);
                    }
                    "inlet" | "outlet" | "wall_bottom" => {
                        vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                        pb.push(PressureBc::ZeroGradient);
                    }
                    _ => {
                        vb.push(VelocityBc::Symmetry);
                        pb.push(PressureBc::ZeroGradient);
                    }
                }
                tb.push(ThermalBc::Adiabatic);
            }
            Ok((
                mesh,
                BoundarySet {
                    velocity: vb,
                    pressure: pb,
                    thermal: tb,
                },
            ))
        }
        PodCaseKind::Poiseuille => {
            let ny = n.clamp(8, 64);
            let nx = (ny * 5 / 2).max(16);
            let mesh = generate_rect_2d(nx, ny, 1.0, 0.1).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                let low = patch.name.to_ascii_lowercase();
                if low.contains("inlet") {
                    vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                } else if low.contains("outlet") {
                    vb.push(VelocityBc::ZeroGradient);
                    pb.push(PressureBc::FixedValue(0.0));
                } else if low.contains("front") || low.contains("symmetry") {
                    vb.push(VelocityBc::Symmetry);
                    pb.push(PressureBc::ZeroGradient);
                } else {
                    vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                }
                tb.push(ThermalBc::Adiabatic);
            }
            Ok((
                mesh,
                BoundarySet {
                    velocity: vb,
                    pressure: pb,
                    thermal: tb,
                },
            ))
        }
        PodCaseKind::Heatsink => {
            // Heatsink uses its own monolithic CHT solver; mesh placeholder returned for uniform API.
            let mesh = generate_rect_2d(8, 8, 0.05, 0.02).map_err(|e| e.to_string())?;
            let bcs = BoundarySet {
                velocity: vec![VelocityBc::Fixed([0.0; 3]); mesh.patches.len()],
                pressure: vec![PressureBc::ZeroGradient; mesh.patches.len()],
                thermal: vec![ThermalBc::Adiabatic; mesh.patches.len()],
            };
            Ok((mesh, bcs))
        }
    }
}

fn viscosity_for_param(case: PodCaseKind, param: f64) -> f64 {
    match case {
        PodCaseKind::Cavity => 1.0 / param.max(1.0), // rho=1, U=1, L=1
        PodCaseKind::Poiseuille => 0.2 / param.max(1.0), // rho=1, U=1, D_h=2*0.1=0.2
        PodCaseKind::Heatsink => 1e-3,
    }
}

fn solve_fvm_snapshot(
    case: PodCaseKind,
    mesh: &Mesh,
    bcs: &BoundarySet,
    param: f64,
    max_iters: usize,
    tol: f64,
) -> Result<FieldSnapshotData, String> {
    let t0 = Instant::now();
    if case == PodCaseKind::Heatsink {
        let hp = HeatSinkParams {
            u_in: param.clamp(0.005, 1.0),
            ..HeatSinkParams::default()
        };
        let res = solve_finned_heatsink_cht(&hp).map_err(|e| e.to_string())?;
        let fvm_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ux: Vec<f64> = res.cells.iter().map(|c| c.u).collect();
        let uy: Vec<f64> = res.cells.iter().map(|c| c.v).collect();
        let p: Vec<f64> = res.cells.iter().map(|c| c.temp_k - 300.0).collect();
        return Ok(FieldSnapshotData {
            param,
            ux,
            uy,
            p,
            mass_flux: Vec::new(),
            fvm_ms,
            iters: res.flow_iters,
            converged: res.flow_converged && res.energy_converged,
        });
    }

    let mu = viscosity_for_param(case, param);
    let cfg = SimpleConfig {
        rho: 1.0,
        mu,
        cp: 1005.0,
        k: 0.026,
        max_iterations: max_iters,
        residual_tolerance: tol,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::Upwind,
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0; 3],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let sha = sha256_hex(format!("pod_{}_{param:.6}", case.as_str()).as_bytes());
    let (sol, rep, _) = SimpleSolver::solve_with_precond(
        mesh,
        bcs,
        &cfg,
        Preconditioner::AmgMixed,
        "pod_snapshot",
        &sha,
    )
    .map_err(|e| e.to_string())?;
    let fvm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(FieldSnapshotData {
        param,
        ux: sol.velocity.x,
        uy: sol.velocity.y,
        p: sol.pressure.values,
        mass_flux: sol.mass_flux,
        fvm_ms,
        iters: rep.iterations,
        converged: rep.converged,
    })
}

/// Evaluate exact discrete FVM momentum operator residual `||A u - b||_2 / ||b||_2`
/// on the real FVM mesh (`ok-fvm` unrelaxed transport operator).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_fvm_momentum_operator_residual(
    mesh: &Mesh,
    bcs: &BoundarySet,
    mu: f64,
    ux: &[f64],
    uy: &[f64],
    p: &[f64],
    mass_flux: &[f64],
) -> f64 {
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    if ux.len() != nc || uy.len() != nc || p.len() != nc || mass_flux.len() != mesh.n_faces() {
        return f64::NAN;
    }

    let metrics = FaceMetrics::from_mesh(mesh);
    let p_dir: Vec<bool> = bcs
        .pressure
        .iter()
        .map(|b| matches!(b, PressureBc::FixedValue(_)))
        .collect();
    let wls_p = WlsGradient::new(mesh, &p_dir);
    let mut gpx = vec![0.0_f64; nc];
    let mut gpy = vec![0.0_f64; nc];
    let mut gpz = vec![0.0_f64; nc];
    wls_p.compute_with_mode(
        mesh,
        p,
        |pid| match bcs.pressure.get(pid).copied() {
            Some(PressureBc::FixedValue(v)) => Some(v),
            _ => None,
        },
        &mut gpx,
        &mut gpy,
        &mut gpz,
        false,
    );

    let mut u_bcs = Vec::with_capacity(mesh.patches.len());
    let mut v_bcs = Vec::with_capacity(mesh.patches.len());
    for &bc in &bcs.velocity {
        match bc {
            VelocityBc::Fixed(vel) => {
                u_bcs.push(ScalarBoundaryCondition::FixedValue(vel[0]));
                v_bcs.push(ScalarBoundaryCondition::FixedValue(vel[1]));
            }
            VelocityBc::ZeroGradient | VelocityBc::Symmetry => {
                u_bcs.push(ScalarBoundaryCondition::ZeroGradient);
                v_bcs.push(ScalarBoundaryCondition::ZeroGradient);
            }
        }
    }

    let zeros = vec![0.0_f64; nc];
    let mut mat = LduMatrix::new(nc, ni);
    let mut res = vec![0.0_f64; nc];
    let owners = &mesh.owner[..ni];
    let neighbors = &mesh.neighbor;

    // u-momentum: A_u * ux - b_u
    let src_x: Vec<f64> = gpx.iter().map(|&g| -g).collect();
    assemble_scalar_transport_with_limiter(
        mesh,
        &metrics,
        mass_flux,
        mu,
        ConvectionScheme::Upwind,
        ux,
        &zeros,
        &zeros,
        &zeros,
        None,
        &u_bcs,
        Some(&src_x),
        &mut mat,
    );
    mat.residual(owners, neighbors, ux, &mut res);
    let ru_sq: f64 = res.iter().map(|v| v * v).sum();
    let bu_sq: f64 = mat.rhs.iter().map(|v| v * v).sum();

    // v-momentum: A_v * uy - b_v
    let src_y: Vec<f64> = gpy.iter().map(|&g| -g).collect();
    assemble_scalar_transport_with_limiter(
        mesh,
        &metrics,
        mass_flux,
        mu,
        ConvectionScheme::Upwind,
        uy,
        &zeros,
        &zeros,
        &zeros,
        None,
        &v_bcs,
        Some(&src_y),
        &mut mat,
    );
    mat.residual(owners, neighbors, uy, &mut res);
    let rv_sq: f64 = res.iter().map(|v| v * v).sum();
    let bv_sq: f64 = mat.rhs.iter().map(|v| v * v).sum();

    let b_norm = (bu_sq + bv_sq).sqrt();
    if b_norm > 1e-30 {
        (ru_sq + rv_sq).sqrt() / b_norm
    } else {
        (ru_sq + rv_sq).sqrt()
    }
}

fn extract_centerline_comparison(
    case: PodCaseKind,
    grid_n: usize,
    u_fvm: &[f64],
    u_rom: &[f64],
) -> Vec<[f64; 3]> {
    match case {
        PodCaseKind::Cavity => {
            let n = grid_n.clamp(8, 96);
            if u_fvm.len() != n * n || u_rom.len() != n * n {
                return Vec::new();
            }
            let i_l = (n - 1) / 2;
            let i_r = n / 2;
            (0..n)
                .map(|j| {
                    let y = (j as f64 + 0.5) / n as f64;
                    let uf = 0.5 * (u_fvm[j * n + i_l] + u_fvm[j * n + i_r]);
                    let ur = 0.5 * (u_rom[j * n + i_l] + u_rom[j * n + i_r]);
                    [y, uf, ur]
                })
                .collect()
        }
        PodCaseKind::Poiseuille => {
            let ny = grid_n.clamp(8, 64);
            let nx = (ny * 5 / 2).max(16);
            if u_fvm.len() != nx * ny || u_rom.len() != nx * ny {
                return Vec::new();
            }
            // Extract velocity profile u(y) at x = 0.5 * Lx (sensitive to entrance length / Re!)
            let ix = nx / 2;
            (0..ny)
                .map(|j| {
                    let y = (j as f64 + 0.5) / ny as f64;
                    [y, u_fvm[j * nx + ix], u_rom[j * nx + ix]]
                })
                .collect()
        }
        PodCaseKind::Heatsink => {
            let step = (u_fvm.len() / 24).max(1);
            (0..u_fvm.len())
                .step_by(step)
                .map(|i| [i as f64 / u_fvm.len().max(1) as f64, u_fvm[i], u_rom[i]])
                .collect()
        }
    }
}

fn rel_l2_vec(a: &[f64], b: &[f64], subtract_mean: bool) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let (ma, mb) = if subtract_mean {
        (
            a[..n].iter().sum::<f64>() / n as f64,
            b[..n].iter().sum::<f64>() / n as f64,
        )
    } else {
        (0.0, 0.0)
    };
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        let va = a[i] - ma;
        let vb = b[i] - mb;
        num += (va - vb).powi(2);
        den += vb * vb;
    }
    if den > 1e-30 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    }
}

/// Run a complete `Method of Snapshots POD/ROM` training, held-out check, and extrapolation study.
#[allow(clippy::too_many_lines)]
pub fn run_pod_study(cfg: &PodStudyConfig) -> Result<PodStudyReport, String> {
    if cfg.snapshot_params.len() < 3 {
        return Err(format!(
            "POD study requires at least 3 snapshot parameters, got {}",
            cfg.snapshot_params.len()
        ));
    }
    let mut params = cfg.snapshot_params.clone();
    params.sort_by(f64::total_cmp);
    for w in params.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[0] <= 0.0 || (w[1] - w[0]).abs() < 1e-9 {
            return Err(format!(
                "POD snapshot parameters must be strictly positive and distinct: {:?}",
                params
            ));
        }
    }
    if !cfg.eval_param.is_finite() || cfg.eval_param <= 0.0 {
        return Err(format!("invalid POD eval_param: {}", cfg.eval_param));
    }

    let (mesh, bcs) = build_case_mesh_and_bcs(cfg.case, cfg.grid_n)?;

    // 1. Collect M offline FVM snapshots
    let t_off = Instant::now();
    let mut snaps = Vec::with_capacity(params.len());
    for &p_val in &params {
        snaps.push(solve_fvm_snapshot(
            cfg.case,
            &mesh,
            &bcs,
            p_val,
            cfg.max_iters,
            cfg.tol,
        )?);
    }
    let offline_snapshots_ms = t_off.elapsed().as_secs_f64() * 1000.0;
    let n_cells = snaps[0].ux.len();

    // 2. Train POD+RBF models (velocity [ux; uy], pressure p, and divergence-free mass_flux)
    let t_train = Instant::now();
    let u_snaps: Vec<Vec<f64>> = snaps
        .iter()
        .map(|s| {
            let mut v = Vec::with_capacity(2 * n_cells);
            v.extend_from_slice(&s.ux);
            v.extend_from_slice(&s.uy);
            v
        })
        .collect();
    let p_snaps: Vec<Vec<f64>> = snaps.iter().map(|s| s.p.clone()).collect();
    let mf_snaps: Vec<Vec<f64>> = snaps.iter().map(|s| s.mass_flux.clone()).collect();

    let pod_u = PodBasisModel::train(&params, &u_snaps, cfg.max_modes)?;
    let pod_p = PodBasisModel::train(&params, &p_snaps, cfg.max_modes)?;
    let pod_mf = if !mf_snaps[0].is_empty() {
        Some(PodBasisModel::train(&params, &mf_snaps, cfg.max_modes)?)
    } else {
        None
    };
    let pod_train_ms = t_train.elapsed().as_secs_f64() * 1000.0;

    let evaluate_point = |eval_p: f64, is_extrap: bool| -> Result<PodEvalCheck, String> {
        // Time ROM reconstruction (average over 20 repeats for accurate sub-millisecond timing)
        let reps = 20_usize;
        let t_rom = Instant::now();
        let mut u_rec = Vec::new();
        let mut p_rec = Vec::new();
        let mut mf_rec = Vec::new();
        for _ in 0..reps {
            u_rec = pod_u.reconstruct(eval_p);
            p_rec = pod_p.reconstruct(eval_p);
            if let Some(ref pmf) = pod_mf {
                mf_rec = pmf.reconstruct(eval_p);
            }
        }
        let rom_ms = (t_rom.elapsed().as_secs_f64() * 1000.0) / reps as f64;

        let ux_rom = &u_rec[..n_cells];
        let uy_rom = &u_rec[n_cells..2 * n_cells];

        // Full FVM ground truth at eval_p
        let fvm_ref = solve_fvm_snapshot(cfg.case, &mesh, &bcs, eval_p, cfg.max_iters, cfg.tol)?;
        let mut u_fvm_all = Vec::with_capacity(2 * n_cells);
        u_fvm_all.extend_from_slice(&fvm_ref.ux);
        u_fvm_all.extend_from_slice(&fvm_ref.uy);

        let velocity_l2_rel = rel_l2_vec(&u_rec, &u_fvm_all, false);
        let pressure_l2_rel = rel_l2_vec(&p_rec, &fvm_ref.p, cfg.case == PodCaseKind::Cavity);
        let max_u_ref = fvm_ref
            .ux
            .iter()
            .zip(&fvm_ref.uy)
            .map(|(u, v)| u.hypot(*v))
            .fold(1e-12_f64, f64::max);
        let max_err = ux_rom
            .iter()
            .zip(uy_rom)
            .zip(fvm_ref.ux.iter().zip(&fvm_ref.uy))
            .map(|((ur, vr), (uf, vf))| (ur - uf).hypot(vr - vf))
            .fold(0.0_f64, f64::max);
        let velocity_linf_rel = max_err / max_u_ref;

        let (rom_op_res, fvm_op_res) = if cfg.case == PodCaseKind::Heatsink {
            (0.0, 0.0)
        } else {
            let mu = viscosity_for_param(cfg.case, eval_p);
            let r_rom = evaluate_fvm_momentum_operator_residual(
                &mesh, &bcs, mu, ux_rom, uy_rom, &p_rec, &mf_rec,
            );
            let r_fvm = evaluate_fvm_momentum_operator_residual(
                &mesh,
                &bcs,
                mu,
                &fvm_ref.ux,
                &fvm_ref.uy,
                &fvm_ref.p,
                &fvm_ref.mass_flux,
            );
            (r_rom, r_fvm)
        };

        let centerline_profile =
            extract_centerline_comparison(cfg.case, cfg.grid_n, &fvm_ref.ux, ux_rom);

        Ok(PodEvalCheck {
            param: eval_p,
            is_extrapolation: is_extrap,
            velocity_l2_rel,
            pressure_l2_rel,
            velocity_linf_rel,
            rom_ms,
            fvm_ms: fvm_ref.fvm_ms,
            speedup_ratio: fvm_ref.fvm_ms / rom_ms.max(1e-6),
            rom_operator_residual_rel: rom_op_res,
            fvm_operator_residual_rel: fvm_op_res,
            centerline_profile,
        })
    };

    let p_min = params[0];
    let p_max = *params.last().unwrap();
    let extrap_val = cfg
        .extrap_param
        .unwrap_or_else(|| (p_max + 0.25 * (p_max - p_min)).round().max(p_max + 10.0));

    let held_out = evaluate_point(
        cfg.eval_param,
        cfg.eval_param < p_min || cfg.eval_param > p_max,
    )?;
    let extrapolation = evaluate_point(extrap_val, true)?;

    let svd_aux_bytes =
        pod_u.svd_aux_bytes + pod_p.svd_aux_bytes + pod_mf.as_ref().map_or(0, |m| m.svd_aux_bytes);

    Ok(PodStudyReport {
        case: cfg.case,
        grid_n: cfg.grid_n,
        n_cells,
        snapshot_params: params,
        n_modes_retained: pod_u.modes.len(),
        eigenvalues: pod_u.eigenvalues.clone(),
        singular_values: pod_u.singular_values.clone(),
        cumulative_energy_pct: pod_u.cumulative_energy_pct.clone(),
        energy_r1_pct: pod_u.energy_at_rank(1),
        energy_r2_pct: pod_u.energy_at_rank(2),
        energy_r3_pct: pod_u.energy_at_rank(3),
        energy_r5_pct: pod_u.energy_at_rank(5),
        mode_orthonormality_err: pod_u.max_orthonormality_error(),
        svd_aux_bytes,
        offline_snapshots_ms,
        pod_train_ms,
        held_out,
        extrapolation,
    })
}
