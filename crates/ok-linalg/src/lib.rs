//! Pure Rust Clean-Room `f64` Owner–Neighbor LDU sparse linear algebra.
//!
//! All solvers (`PCG` with Jacobi / Symmetric Gauss–Seidel / Aggregation AMG preconditioners,
//! and `BiCGSTAB` with Jacobi / SGS preconditioners) reuse a preallocated [`LinearSolverWorkspace`]
//! and perform **zero heap allocations** inside iteration loops.

pub mod amg;
pub mod governor;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod reorder;

#[cfg(feature = "gpu")]
pub use bytemuck;
#[cfg(feature = "gpu")]
pub use pollster;
pub use rayon;
#[cfg(feature = "gpu")]
pub use wgpu;

pub use amg::{AmgConfig, AmgMixedWorkspace, AmgWorkspace, CsrMatrix, PARALLEL_THRESHOLD};
pub use governor::{
    build_laplacian_2d, run_in_thread_pool, CalibrationProfile, ComputeGovernor, GovernorDecision,
    HardwareSnapshot, MemoryEstimate, PowerProfile, RuntimeTelemetry, SolverWorkloadKind,
};
pub use reorder::{
    compute_morton_permutation, compute_rcm_permutation, detect_host_dedicated_vram_bytes,
    matrix_bandwidth, permute_ldu, process_peak_rss_bytes, unpermute_solution, CellPermutation,
    ReorderStrategy,
};

/// Requested linear-solver execution backend (`--backend auto|cpu|gpu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputeBackend {
    /// Select GPU when available and appropriate (or when `gpu_first` is enabled), else CPU `f64`.
    #[default]
    Auto,
    /// Execute strictly on CPU `f64`.
    Cpu,
    /// Prefer GPU-resident `f32` VRAM solver with `f64` refinement, falling back safely to CPU `f64`.
    Gpu,
}

impl ComputeBackend {
    /// Parse a CLI/MCP backend string (`"auto"`, `"cpu"`, `"gpu"`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" | "gpu-first" => Ok(Self::Gpu),
            other => Err(format!(
                "invalid backend '{other}' (expected 'auto', 'cpu', or 'gpu')"
            )),
        }
    }

    /// Short canonical label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

/// Configure the global `rayon` thread pool once (if `max_threads` is `Some(n)`).
///
/// Returns the active `rayon` thread count and an informational status note.
pub fn configure_max_threads(max_threads: Option<usize>) -> (usize, String) {
    let Some(n) = max_threads else {
        let active = rayon::current_num_threads();
        return (active, format!("default ({active})"));
    };
    let clamped = n.max(1);
    match rayon::ThreadPoolBuilder::new()
        .num_threads(clamped)
        .build_global()
    {
        Ok(()) => (clamped, format!("capped to {clamped}")),
        Err(_) => {
            let active = rayon::current_num_threads();
            (
                active,
                format!("already initialized at {active} (requested {clamped})"),
            )
        }
    }
}

/// Owner–Neighbor LDU sparse linear system `A x = b`.
///
/// Storage convention:
/// - `diag[c]` stores diagonal entry `A[c, c]`.
/// - `upper[f]` stores `A[owner[f], neighbor[f]]` for internal face `f`.
/// - `lower[f]` stores `A[neighbor[f], owner[f]]` for internal face `f`.
/// - `rhs[c]` stores right-hand side `b[c]`.
#[derive(Debug, Clone)]
pub struct LduMatrix {
    /// Number of unknowns (`n_cells`).
    pub n_cells: usize,
    /// Diagonal entries (`len == n_cells`).
    pub diag: Vec<f64>,
    /// Lower off-diagonal entries (`len == n_internal_faces`, row `neighbor[f]`, col `owner[f]`).
    pub lower: Vec<f64>,
    /// Upper off-diagonal entries (`len == n_internal_faces`, row `owner[f]`, col `neighbor[f]`).
    pub upper: Vec<f64>,
    /// Right-hand side vector (`len == n_cells`).
    pub rhs: Vec<f64>,
}

impl LduMatrix {
    /// Preallocate an empty LDU matrix sized for `(n_cells, n_internal_faces)`.
    #[must_use]
    pub fn new(n_cells: usize, n_internal_faces: usize) -> Self {
        Self {
            n_cells,
            diag: vec![0.0; n_cells],
            lower: vec![0.0; n_internal_faces],
            upper: vec![0.0; n_internal_faces],
            rhs: vec![0.0; n_cells],
        }
    }

    /// Reset all coefficients and right-hand side entries to zero without reallocating.
    pub fn clear(&mut self) {
        self.diag.fill(0.0);
        self.lower.fill(0.0);
        self.upper.fill(0.0);
        self.rhs.fill(0.0);
    }

    /// Compute `y = A * x` in `O(n_cells + n_internal_faces)` with zero heap allocations.
    pub fn matvec(&self, owners: &[usize], neighbors: &[usize], x: &[f64], y: &mut [f64]) {
        for (yi, (&di, &xi)) in y.iter_mut().zip(self.diag.iter().zip(x.iter())) {
            *yi = di * xi;
        }
        for f in 0..self.lower.len() {
            let p = owners[f];
            let n = neighbors[f];
            y[p] += self.upper[f] * x[n];
            y[n] += self.lower[f] * x[p];
        }
    }

    /// Compute residual `r = b - A * x` with zero heap allocations.
    pub fn residual(&self, owners: &[usize], neighbors: &[usize], x: &[f64], r: &mut [f64]) {
        self.matvec(owners, neighbors, x, r);
        for (ri, &bi) in r.iter_mut().zip(self.rhs.iter()) {
            *ri = bi - *ri;
        }
    }

    /// Compute the standard FVM L1-scaled residual norm:
    /// `sum_i |r_i| / max(sum_i (|a_ii * x_i| + |b_i|), 1e-30)`.
    ///
    /// Also computes the residual `r = b - A * x` in `r_buf`.
    pub fn fvm_scaled_residual(
        &self,
        owners: &[usize],
        neighbors: &[usize],
        x: &[f64],
        r_buf: &mut [f64],
    ) -> f64 {
        self.residual(owners, neighbors, x, r_buf);
        let mut r_sum = 0.0_f64;
        let mut ref_sum = 0.0_f64;
        for i in 0..self.n_cells {
            r_sum += r_buf[i].abs();
            ref_sum += (self.diag[i] * x[i]).abs() + self.rhs[i].abs();
        }
        if ref_sum > 1e-30 {
            r_sum / ref_sum
        } else {
            r_sum
        }
    }

    /// Symmetrically pin unknown `cell` to `value` (preserves SPD structure for pressure Poisson).
    pub fn pin_cell_symmetric(
        &mut self,
        owners: &[usize],
        neighbors: &[usize],
        cell: usize,
        value: f64,
    ) {
        for f in 0..self.lower.len() {
            let p = owners[f];
            let n = neighbors[f];
            if p == cell {
                self.rhs[n] -= self.lower[f] * value;
                self.upper[f] = 0.0;
                self.lower[f] = 0.0;
            } else if n == cell {
                self.rhs[p] -= self.upper[f] * value;
                self.upper[f] = 0.0;
                self.lower[f] = 0.0;
            }
        }
        self.diag[cell] = 1.0;
        self.rhs[cell] = value;
    }

    /// Apply Patankar implicit under-relaxation using relaxation factor `urf in (0, 1]`.
    ///
    /// Saves the unrelaxed diagonal if `unrelaxed_diag` is provided so Rhie–Chow can inspect it.
    pub fn apply_implicit_relaxation(
        &mut self,
        x_prev: &[f64],
        urf: f64,
        unrelaxed_diag: Option<&mut [f64]>,
    ) {
        if let Some(dst) = unrelaxed_diag {
            dst.copy_from_slice(&self.diag);
        }
        let inv_urf = 1.0 / urf;
        let rhs_scale = (1.0 - urf) * inv_urf;
        for i in 0..self.n_cells {
            let a_p = self.diag[i];
            self.diag[i] = a_p * inv_urf;
            self.rhs[i] += rhs_scale * a_p * x_prev[i];
        }
    }
}

/// Preconditioner choice for iterative LDU solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preconditioner {
    /// Diagonal Jacobi preconditioner `M = diag(A)`.
    Jacobi,
    /// Symmetric Gauss–Seidel (for PCG on SPD matrices) or symmetric sweep.
    SymmetricGaussSeidel,
    /// Aggregation-based Algebraic Multigrid (V-cycle, SPD for PCG pressure Poisson).
    Amg,
    /// Mixed-precision `FP32` inner AMG V-cycle (`u32` indices) + strict `FP64` outer PCG.
    AmgMixed,
}

/// Alias matching Phase 5 API terminology.
pub type LinearPreconditioner = Preconditioner;

/// Stopping criteria and preconditioner configuration for iterative LDU solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveParams {
    /// Preconditioner strategy.
    pub precond: Preconditioner,
    /// Required reduction factor relative to initial residual `||r_0||_2` (e.g. `0.05` or `1e-2`).
    pub rel_tol: f64,
    /// Absolute residual stopping threshold `||r_k||_2 <= abs_tol`.
    pub abs_tol: f64,
    /// Maximum inner iterations.
    pub max_iters: usize,
}

/// Convergence summary for a single iterative linear solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearSolveSummary {
    /// Number of iterations performed.
    pub iterations: usize,
    /// Initial residual norm `||b - A x_0||_2`.
    pub initial_residual: f64,
    /// Final residual norm `||b - A x_k||_2`.
    pub final_residual: f64,
    /// `true` if relative or absolute tolerance was met cleanly.
    pub converged: bool,
}

/// Preallocated scratch buffers and row-indexed adjacency lists for zero-allocation solves.
#[derive(Debug, Clone)]
pub struct LinearSolverWorkspace {
    r: Vec<f64>,
    r_hat: Vec<f64>,
    p: Vec<f64>,
    p_hat: Vec<f64>,
    v: Vec<f64>,
    s: Vec<f64>,
    s_hat: Vec<f64>,
    t: Vec<f64>,
    z: Vec<f64>,
    inv_diag: Vec<f64>,

    // Precomputed row-wise lower (`col < row`) and upper (`col > row`) face lists
    // enabling exact O(nnz) forward/backward Symmetric Gauss–Seidel with zero allocation.
    l_row_ptr: Vec<usize>,
    l_col: Vec<usize>,
    l_face: Vec<usize>,
    u_row_ptr: Vec<usize>,
    u_col: Vec<usize>,
    u_face: Vec<usize>,

    /// Optional prebuilt Aggregation AMG hierarchy for zero-allocation PCG V-cycles.
    amg: Option<AmgWorkspace>,
    /// Optional compact mixed-precision `FP32+u32` AMG hierarchy (outer PCG remains `f64`).
    amg_mixed: Option<AmgMixedWorkspace>,
}

impl LinearSolverWorkspace {
    /// Allocate workspace buffers and row-wise adjacency once for a given mesh topology.
    #[must_use]
    pub fn new(n_cells: usize, owners: &[usize], neighbors: &[usize]) -> Self {
        let n_internal = owners.len();

        let mut l_counts = vec![0_usize; n_cells];
        let mut u_counts = vec![0_usize; n_cells];
        for f in 0..n_internal {
            u_counts[owners[f]] += 1;
            l_counts[neighbors[f]] += 1;
        }

        let mut l_row_ptr = Vec::with_capacity(n_cells + 1);
        let mut u_row_ptr = Vec::with_capacity(n_cells + 1);
        l_row_ptr.push(0);
        u_row_ptr.push(0);
        for c in 0..n_cells {
            let ln = l_row_ptr[c] + l_counts[c];
            let un = u_row_ptr[c] + u_counts[c];
            l_row_ptr.push(ln);
            u_row_ptr.push(un);
        }

        let mut l_pos = l_row_ptr[..n_cells].to_vec();
        let mut u_pos = u_row_ptr[..n_cells].to_vec();
        let mut l_col = vec![0_usize; n_internal];
        let mut l_face = vec![0_usize; n_internal];
        let mut u_col = vec![0_usize; n_internal];
        let mut u_face = vec![0_usize; n_internal];

        for f in 0..n_internal {
            let p = owners[f];
            let n = neighbors[f];
            let up = u_pos[p];
            u_col[up] = n;
            u_face[up] = f;
            u_pos[p] += 1;

            let lp = l_pos[n];
            l_col[lp] = p;
            l_face[lp] = f;
            l_pos[n] += 1;
        }

        Self {
            r: vec![0.0; n_cells],
            r_hat: vec![0.0; n_cells],
            p: vec![0.0; n_cells],
            p_hat: vec![0.0; n_cells],
            v: vec![0.0; n_cells],
            s: vec![0.0; n_cells],
            s_hat: vec![0.0; n_cells],
            t: vec![0.0; n_cells],
            z: vec![0.0; n_cells],
            inv_diag: vec![0.0; n_cells],
            l_row_ptr,
            l_col,
            l_face,
            u_row_ptr,
            u_col,
            u_face,
            amg: None,
            amg_mixed: None,
        }
    }

    /// Build or rebuild the internal [`AmgWorkspace`] hierarchy for `mat`.
    pub fn build_amg(&mut self, mat: &LduMatrix, owners: &[usize], neighbors: &[usize]) {
        self.amg = Some(AmgWorkspace::build(
            mat,
            owners,
            neighbors,
            AmgConfig::default(),
        ));
    }

    /// Build or rebuild the compact mixed-precision [`AmgMixedWorkspace`] (`FP32+u32` V-cycle).
    pub fn build_amg_mixed(&mut self, mat: &LduMatrix, owners: &[usize], neighbors: &[usize]) {
        self.amg_mixed = Some(AmgMixedWorkspace::build(
            mat,
            owners,
            neighbors,
            AmgConfig::default(),
        ));
    }

    /// Build or rebuild the internal [`AmgWorkspace`] with custom [`AmgConfig`].
    pub fn build_amg_with_config(
        &mut self,
        mat: &LduMatrix,
        owners: &[usize],
        neighbors: &[usize],
        cfg: AmgConfig,
    ) {
        self.amg = Some(AmgWorkspace::build(mat, owners, neighbors, cfg));
    }

    /// Access the current AMG hierarchy diagnostics (`None` if not yet built).
    #[must_use]
    pub fn amg(&self) -> Option<&AmgWorkspace> {
        self.amg.as_ref()
    }

    /// Access the current mixed-precision `FP32+u32` AMG diagnostics (`None` if not built).
    #[must_use]
    pub fn amg_mixed(&self) -> Option<&AmgMixedWorkspace> {
        self.amg_mixed.as_ref()
    }

    fn prepare_inv_diag(&mut self, mat: &LduMatrix) -> bool {
        for (inv, &d) in self.inv_diag.iter_mut().zip(mat.diag.iter()) {
            if !d.is_finite() || d.abs() < 1e-30 {
                return false;
            }
            *inv = 1.0 / d;
        }
        true
    }

    /// Solve a symmetric positive definite (SPD) LDU system via Preconditioned Conjugate Gradient.
    ///
    /// Performs **zero heap allocations**. Stops when `||r||_2 <= max(abs_tol, rel_tol * ||r_0||_2)`.
    pub fn solve_pcg(
        &mut self,
        mat: &LduMatrix,
        owners: &[usize],
        neighbors: &[usize],
        x: &mut [f64],
        params: SolveParams,
    ) -> LinearSolveSummary {
        let precond = params.precond;
        let abs_tol = params.abs_tol;
        let max_iters = params.max_iters;
        if !self.prepare_inv_diag(mat) {
            return LinearSolveSummary {
                iterations: 0,
                initial_residual: f64::NAN,
                final_residual: f64::NAN,
                converged: false,
            };
        }

        mat.residual(owners, neighbors, x, &mut self.r);
        let init_res = vec_norm2(&self.r);
        let target = abs_tol.max(params.rel_tol * init_res);

        if !init_res.is_finite() {
            return LinearSolveSummary {
                iterations: 0,
                initial_residual: init_res,
                final_residual: init_res,
                converged: false,
            };
        }
        if init_res <= abs_tol {
            return LinearSolveSummary {
                iterations: 0,
                initial_residual: init_res,
                final_residual: init_res,
                converged: true,
            };
        }

        // Borrow split: use `s` as destination? `self.apply_precond` borrows `self` immutably,
        // so pass a helper directly on fields without aliasing `self`.
        if matches!(precond, Preconditioner::Amg) && self.amg.is_none() {
            self.build_amg(mat, owners, neighbors);
        } else if matches!(precond, Preconditioner::AmgMixed) && self.amg_mixed.is_none() {
            self.build_amg_mixed(mat, owners, neighbors);
        }

        apply_precond_split(
            mat,
            precond,
            &self.inv_diag,
            &self.l_row_ptr,
            &self.l_col,
            &self.l_face,
            &self.u_row_ptr,
            &self.u_col,
            &self.u_face,
            self.amg.as_mut(),
            self.amg_mixed.as_mut(),
            &self.r,
            &mut self.z,
        );
        self.p.copy_from_slice(&self.z);
        let mut rho = vec_dot(&self.r, &self.z);
        let mut final_res = init_res;

        for iter in 1..=max_iters {
            mat.matvec(owners, neighbors, &self.p, &mut self.v);
            let p_dot_v = vec_dot(&self.p, &self.v);
            if !p_dot_v.is_finite() || p_dot_v.abs() < 1e-300 {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: final_res <= target,
                };
            }
            let alpha = rho / p_dot_v;
            if !alpha.is_finite() {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: false,
                };
            }
            for i in 0..mat.n_cells {
                x[i] += alpha * self.p[i];
                self.r[i] -= alpha * self.v[i];
            }
            final_res = vec_norm2(&self.r);
            if !final_res.is_finite() {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: false,
                };
            }
            if final_res <= target {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: true,
                };
            }

            apply_precond_split(
                mat,
                precond,
                &self.inv_diag,
                &self.l_row_ptr,
                &self.l_col,
                &self.l_face,
                &self.u_row_ptr,
                &self.u_col,
                &self.u_face,
                self.amg.as_mut(),
                self.amg_mixed.as_mut(),
                &self.r,
                &mut self.z,
            );
            let rho_new = vec_dot(&self.r, &self.z);
            if !rho_new.is_finite() || rho.abs() < 1e-300 {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: false,
                };
            }
            let beta = rho_new / rho;
            for i in 0..mat.n_cells {
                self.p[i] = self.z[i] + beta * self.p[i];
            }
            rho = rho_new;
        }

        LinearSolveSummary {
            iterations: max_iters,
            initial_residual: init_res,
            final_residual: final_res,
            converged: final_res <= target,
        }
    }

    /// Solve a general nonsymmetric LDU system via Preconditioned BiCGSTAB.
    ///
    /// Performs **zero heap allocations**. Stops when `||r||_2 <= max(abs_tol, rel_tol * ||r_0||_2)`.
    pub fn solve_bicgstab(
        &mut self,
        mat: &LduMatrix,
        owners: &[usize],
        neighbors: &[usize],
        x: &mut [f64],
        params: SolveParams,
    ) -> LinearSolveSummary {
        let precond = params.precond;
        let abs_tol = params.abs_tol;
        let max_iters = params.max_iters;
        if !self.prepare_inv_diag(mat) {
            return LinearSolveSummary {
                iterations: 0,
                initial_residual: f64::NAN,
                final_residual: f64::NAN,
                converged: false,
            };
        }

        mat.residual(owners, neighbors, x, &mut self.r);
        let init_res = vec_norm2(&self.r);
        let target = abs_tol.max(params.rel_tol * init_res);

        if !init_res.is_finite() {
            return LinearSolveSummary {
                iterations: 0,
                initial_residual: init_res,
                final_residual: init_res,
                converged: false,
            };
        }
        if init_res <= abs_tol {
            return LinearSolveSummary {
                iterations: 0,
                initial_residual: init_res,
                final_residual: init_res,
                converged: true,
            };
        }

        self.r_hat.copy_from_slice(&self.r);
        self.p.fill(0.0);
        self.v.fill(0.0);
        let mut rho_prev = 1.0_f64;
        let mut alpha = 1.0_f64;
        let mut omega = 1.0_f64;
        let mut final_res = init_res;

        for iter in 1..=max_iters {
            let rho = vec_dot(&self.r_hat, &self.r);
            if !rho.is_finite() || rho.abs() < 1e-300 {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: final_res <= target,
                };
            }
            let beta = (rho / rho_prev) * (alpha / omega);
            if !beta.is_finite() {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: false,
                };
            }
            for i in 0..mat.n_cells {
                self.p[i] = self.r[i] + beta * (self.p[i] - omega * self.v[i]);
            }

            apply_precond_split(
                mat,
                precond,
                &self.inv_diag,
                &self.l_row_ptr,
                &self.l_col,
                &self.l_face,
                &self.u_row_ptr,
                &self.u_col,
                &self.u_face,
                self.amg.as_mut(),
                self.amg_mixed.as_mut(),
                &self.p,
                &mut self.p_hat,
            );
            mat.matvec(owners, neighbors, &self.p_hat, &mut self.v);
            let r_hat_v = vec_dot(&self.r_hat, &self.v);
            if !r_hat_v.is_finite() || r_hat_v.abs() < 1e-300 {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: final_res <= target,
                };
            }
            alpha = rho / r_hat_v;
            for i in 0..mat.n_cells {
                self.s[i] = self.r[i] - alpha * self.v[i];
            }
            let s_norm = vec_norm2(&self.s);
            if s_norm <= target {
                for i in 0..mat.n_cells {
                    x[i] += alpha * self.p_hat[i];
                }
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: s_norm,
                    converged: true,
                };
            }

            apply_precond_split(
                mat,
                precond,
                &self.inv_diag,
                &self.l_row_ptr,
                &self.l_col,
                &self.l_face,
                &self.u_row_ptr,
                &self.u_col,
                &self.u_face,
                self.amg.as_mut(),
                self.amg_mixed.as_mut(),
                &self.s,
                &mut self.s_hat,
            );
            mat.matvec(owners, neighbors, &self.s_hat, &mut self.t);
            let tt = vec_dot(&self.t, &self.t);
            if !tt.is_finite() || tt.abs() < 1e-300 {
                for i in 0..mat.n_cells {
                    x[i] += alpha * self.p_hat[i];
                }
                final_res = s_norm;
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: final_res <= target,
                };
            }
            omega = vec_dot(&self.t, &self.s) / tt;
            if !omega.is_finite() || omega.abs() < 1e-300 {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: false,
                };
            }
            for i in 0..mat.n_cells {
                x[i] += alpha * self.p_hat[i] + omega * self.s_hat[i];
                self.r[i] = self.s[i] - omega * self.t[i];
            }
            final_res = vec_norm2(&self.r);
            if !final_res.is_finite() {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: false,
                };
            }
            if final_res <= target {
                return LinearSolveSummary {
                    iterations: iter,
                    initial_residual: init_res,
                    final_residual: final_res,
                    converged: true,
                };
            }
            rho_prev = rho;
        }

        LinearSolveSummary {
            iterations: max_iters,
            initial_residual: init_res,
            final_residual: final_res,
            converged: final_res <= target,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_precond_split(
    mat: &LduMatrix,
    precond: Preconditioner,
    inv_diag: &[f64],
    l_row_ptr: &[usize],
    l_col: &[usize],
    l_face: &[usize],
    u_row_ptr: &[usize],
    u_col: &[usize],
    u_face: &[usize],
    amg: Option<&mut AmgWorkspace>,
    amg_mixed: Option<&mut AmgMixedWorkspace>,
    src: &[f64],
    dst: &mut [f64],
) {
    match precond {
        Preconditioner::Jacobi => {
            for ((di, &si), &inv) in dst.iter_mut().zip(src.iter()).zip(inv_diag.iter()) {
                *di = si * inv;
            }
        }
        Preconditioner::Amg => {
            if let Some(ws) = amg {
                ws.apply(src, dst);
            } else {
                for ((di, &si), &inv) in dst.iter_mut().zip(src.iter()).zip(inv_diag.iter()) {
                    *di = si * inv;
                }
            }
        }
        Preconditioner::AmgMixed => {
            if let Some(ws) = amg_mixed {
                ws.apply(src, dst);
            } else {
                for ((di, &si), &inv) in dst.iter_mut().zip(src.iter()).zip(inv_diag.iter()) {
                    *di = si * inv;
                }
            }
        }
        Preconditioner::SymmetricGaussSeidel => {
            let n = mat.n_cells;
            for i in 0..n {
                let mut sum = src[i];
                let ls = l_row_ptr[i];
                let le = l_row_ptr[i + 1];
                for k in ls..le {
                    sum -= mat.lower[l_face[k]] * dst[l_col[k]];
                }
                dst[i] = sum * inv_diag[i];
            }
            for i in (0..n).rev() {
                let mut sum = mat.diag[i] * dst[i];
                let us = u_row_ptr[i];
                let ue = u_row_ptr[i + 1];
                for k in us..ue {
                    sum -= mat.upper[u_face[k]] * dst[u_col[k]];
                }
                dst[i] = sum * inv_diag[i];
            }
        }
    }
}

#[inline]
fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn vec_norm2(a: &[f64]) -> f64 {
    vec_dot(a, a).sqrt()
}
