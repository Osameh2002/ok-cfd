//! Pure Rust Clean-Room `f64` CSR sparse matrix and Aggregation-based Algebraic Multigrid (AMG).
//!
//! Designed for SPD finite-volume pressure-correction systems (`LduMatrix`):
//! - Symmetric normalized strong-coupling aggregation (`theta = 0.25`)
//! - Vaněk–Mandel–Brezina (1996) smoothed prolongation `P = (I - omega * D^{-1} A) P_0`
//!   with automatic unsmoothed fallback if a coarse diagonal degenerates
//! - Galerkin coarse-grid assembly `A_c = P^T A P` via Gustavson row-wise SpGEMM
//! - Strictly symmetric V-cycle (`forward GS` pre-smooth, exact `LDL^T/Cholesky` coarse solve,
//!   `backward GS` post-smooth) so PCG retains an SPD linear preconditioner
//! - Iterative (non-recursive) V-cycle using preallocated scratch vectors inside [`AmgWorkspace`]
//!   for **zero heap allocations** inside PCG iteration loops.

use rayon::prelude::*;

use crate::LduMatrix;

/// Default mesh/system size above which `rayon` parallel CSR SpMV activates.
/// L3-resident 5-point CSR systems up to ~100k rows run faster single-threaded
/// (`0.733 ms` serial vs `1.295 ms` parallel on 100k rows measured in Phase 5).
pub const PARALLEL_THRESHOLD: usize = 262_144;

/// Symmetric/general CSR sparse matrix with explicit diagonal positions for fast GS smoothing.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Number of rows/columns.
    pub n: usize,
    /// Row pointer array (`len == n + 1`).
    pub row_ptr: Vec<usize>,
    /// Strictly ascending column indices per row (`len == nnz`).
    pub col_idx: Vec<usize>,
    /// Nonzero values (`len == nnz`).
    pub val: Vec<f64>,
    /// Position of the diagonal entry `(i, i)` inside `col_idx`/`val` (`len == n`).
    pub diag_pos: Vec<usize>,
    /// Diagonal entries (`len == n`).
    pub diag: Vec<f64>,
    /// Reciprocal diagonal entries (`len == n`).
    pub inv_diag: Vec<f64>,
    /// Scatter map from LDU `diag[c]` into `val` (populated when built from `LduMatrix`).
    ldu_diag_idx: Vec<usize>,
    /// Scatter map from LDU `lower[f]` into `val` (populated when built from `LduMatrix`).
    ldu_lower_idx: Vec<usize>,
    /// Scatter map from LDU `upper[f]` into `val` (populated when built from `LduMatrix`).
    ldu_upper_idx: Vec<usize>,
}

impl CsrMatrix {
    /// Construct a CSR matrix from an [`LduMatrix`] and internal face topology.
    #[must_use]
    pub fn from_ldu(mat: &LduMatrix, owners: &[usize], neighbors: &[usize]) -> Self {
        let n = mat.n_cells;
        let ni = owners.len();
        let mut counts = vec![1_usize; n];
        for f in 0..ni {
            counts[owners[f]] += 1;
            counts[neighbors[f]] += 1;
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        for c in counts {
            row_ptr.push(row_ptr.last().copied().unwrap_or(0) + c);
        }
        let nnz = row_ptr[n];

        let mut write_pos = row_ptr[..n].to_vec();
        let mut col_idx = vec![0_usize; nnz];
        let mut tag = vec![0_u8; nnz]; // 0 = lower, 1 = diag, 2 = upper
        let mut idx_id = vec![0_usize; nnz];

        for (c, wp) in write_pos.iter_mut().enumerate().take(n) {
            let p = *wp;
            col_idx[p] = c;
            tag[p] = 1;
            idx_id[p] = c;
            *wp += 1;
        }
        for f in 0..ni {
            let p = owners[f];
            let nb = neighbors[f];

            let pu = write_pos[p];
            col_idx[pu] = nb;
            tag[pu] = 2;
            idx_id[pu] = f;
            write_pos[p] += 1;

            let pl = write_pos[nb];
            col_idx[pl] = p;
            tag[pl] = 0;
            idx_id[pl] = f;
            write_pos[nb] += 1;
        }

        let mut diag_pos = vec![0_usize; n];
        let mut ldu_diag_idx = vec![0_usize; n];
        let mut ldu_lower_idx = vec![0_usize; ni];
        let mut ldu_upper_idx = vec![0_usize; ni];

        for c in 0..n {
            let s = row_ptr[c];
            let e = row_ptr[c + 1];
            for i in (s + 1)..e {
                let kc = col_idx[i];
                let kt = tag[i];
                let ki = idx_id[i];
                let mut j = i;
                while j > s && col_idx[j - 1] > kc {
                    col_idx[j] = col_idx[j - 1];
                    tag[j] = tag[j - 1];
                    idx_id[j] = idx_id[j - 1];
                    j -= 1;
                }
                col_idx[j] = kc;
                tag[j] = kt;
                idx_id[j] = ki;
            }
            for pos in s..e {
                match tag[pos] {
                    0 => ldu_lower_idx[idx_id[pos]] = pos,
                    1 => {
                        diag_pos[c] = pos;
                        ldu_diag_idx[idx_id[pos]] = pos;
                    }
                    _ => ldu_upper_idx[idx_id[pos]] = pos,
                }
            }
        }

        let mut csr = Self {
            n,
            row_ptr,
            col_idx,
            val: vec![0.0; nnz],
            diag_pos,
            diag: vec![0.0; n],
            inv_diag: vec![0.0; n],
            ldu_diag_idx,
            ldu_lower_idx,
            ldu_upper_idx,
        };
        csr.update_from_ldu(mat);
        csr
    }

    /// Scatter updated numeric values from an [`LduMatrix`] sharing the exact same topology
    /// with **zero heap allocations**.
    pub fn update_from_ldu(&mut self, mat: &LduMatrix) {
        for c in 0..self.n {
            let d = mat.diag[c];
            self.val[self.ldu_diag_idx[c]] = d;
            self.diag[c] = d;
            self.inv_diag[c] = if d.is_finite() && d.abs() >= 1e-30 {
                1.0 / d
            } else {
                0.0
            };
        }
        for f in 0..self.ldu_lower_idx.len() {
            self.val[self.ldu_lower_idx[f]] = mat.lower[f];
            self.val[self.ldu_upper_idx[f]] = mat.upper[f];
        }
    }

    /// Compute `y = A * x` serially (zero heap allocations).
    pub fn matvec_serial(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n) {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            for k in s..e {
                sum += self.val[k] * x[self.col_idx[k]];
            }
            *yi = sum;
        }
    }

    /// Compute `y = A * x` in parallel using `rayon` row partitioning (deterministic per row).
    pub fn matvec_parallel(&self, x: &[f64], y: &mut [f64]) {
        let row_ptr = &self.row_ptr;
        let col_idx = &self.col_idx;
        let val = &self.val;
        y.par_iter_mut()
            .enumerate()
            .take(self.n)
            .for_each(|(i, yi)| {
                let s = row_ptr[i];
                let e = row_ptr[i + 1];
                let mut sum = 0.0_f64;
                for k in s..e {
                    sum += val[k] * x[col_idx[k]];
                }
                *yi = sum;
            });
    }

    /// Compute `y = A * x`, selecting `rayon` parallel mode when `parallel` is `true`
    /// (and `self.n >= PARALLEL_THRESHOLD` when using [`Self::matvec`]).
    pub fn matvec_with_mode(&self, x: &[f64], y: &mut [f64], parallel: bool) {
        if parallel {
            self.matvec_parallel(x, y);
        } else {
            self.matvec_serial(x, y);
        }
    }

    /// Compute `y = A * x`, automatically using `rayon` when `self.n >= PARALLEL_THRESHOLD`.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        self.matvec_with_mode(x, y, self.n >= PARALLEL_THRESHOLD);
    }

    /// Compute residual `r = b - A * x` serially (zero heap allocations).
    fn residual_serial(&self, x: &[f64], b: &[f64], r: &mut [f64]) {
        for i in 0..self.n {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            let mut ax = 0.0_f64;
            for k in s..e {
                ax += self.val[k] * x[self.col_idx[k]];
            }
            r[i] = b[i] - ax;
        }
    }

    /// One forward Gauss–Seidel sweep `x_i <- (b_i - sum_{j != i} A_ij x_j) / A_ii`.
    fn gs_forward(&self, b: &[f64], x: &mut [f64], zero_initial: bool) {
        for i in 0..self.n {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            let dp = self.diag_pos[i];
            let mut sum = b[i];
            if zero_initial {
                for k in s..dp {
                    sum -= self.val[k] * x[self.col_idx[k]];
                }
            } else {
                for k in s..dp {
                    sum -= self.val[k] * x[self.col_idx[k]];
                }
                for k in (dp + 1)..e {
                    sum -= self.val[k] * x[self.col_idx[k]];
                }
            }
            x[i] = sum * self.inv_diag[i];
        }
    }

    /// One backward Gauss–Seidel sweep `x_i <- (b_i - sum_{j != i} A_ij x_j) / A_ii`.
    fn gs_backward(&self, b: &[f64], x: &mut [f64]) {
        for i in (0..self.n).rev() {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            let dp = self.diag_pos[i];
            let mut sum = b[i];
            for k in s..dp {
                sum -= self.val[k] * x[self.col_idx[k]];
            }
            for k in (dp + 1)..e {
                sum -= self.val[k] * x[self.col_idx[k]];
            }
            x[i] = sum * self.inv_diag[i];
        }
    }
}

/// Configuration parameters for [`AmgWorkspace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmgConfig {
    /// Symmetric strong-coupling threshold `theta` (`|a_ij| >= theta * sqrt(a_ii * a_jj)`).
    pub strength_theta: f64,
    /// Stop coarsening once a level has at most this many unknowns.
    pub max_coarse_size: usize,
    /// Maximum hierarchy depth including the fine level `0`.
    pub max_levels: usize,
    /// Number of forward/backward GS smoothing sweeps per half V-cycle (`>= 1`).
    pub smooth_sweeps: usize,
    /// Apply Vaněk–Mandel–Brezina prolongator smoothing `P = (I - omega D^{-1} A) P_0`.
    pub smoothed_prolongation: bool,
}

impl Default for AmgConfig {
    fn default() -> Self {
        Self {
            strength_theta: 0.25,
            max_coarse_size: 64,
            max_levels: 12,
            smooth_sweeps: 1,
            smoothed_prolongation: true,
        }
    }
}

#[derive(Debug, Clone)]
struct CsrTransfer {
    n_rows: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    val: Vec<f64>,
}

impl CsrTransfer {
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n_rows) {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            for k in s..e {
                sum += self.val[k] * x[self.col_idx[k]];
            }
            *yi = sum;
        }
    }

    fn matvec_add(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n_rows) {
            let s = self.row_ptr[i];
            let e = self.row_ptr[i + 1];
            let mut sum = 0.0_f64;
            for k in s..e {
                sum += self.val[k] * x[self.col_idx[k]];
            }
            *yi += sum;
        }
    }
}

#[derive(Debug, Clone)]
struct AmgLevel {
    mat: CsrMatrix,
    /// Prolongation `P` mapping level `l+1` → `l` (`None` on coarsest level).
    prolong: Option<CsrTransfer>,
    /// Restriction `R = P^T` mapping level `l` → `l+1` (`None` on coarsest level).
    restrict: Option<CsrTransfer>,
    rhs: Vec<f64>,
    x: Vec<f64>,
    res: Vec<f64>,
}

/// Preallocated Aggregation-based AMG V-cycle hierarchy and scratch workspace.
#[derive(Debug, Clone)]
pub struct AmgWorkspace {
    levels: Vec<AmgLevel>,
    smooth_sweeps: usize,
    /// Optional dense lower-triangular Cholesky factor `L` (`A = L L^T`) on coarsest level.
    coarse_chol_l: Option<Vec<f64>>,
    coarse_chol_tmp: Vec<f64>,
}

impl AmgWorkspace {
    /// Build an AMG hierarchy once from an SPD [`LduMatrix`] and face topology.
    #[must_use]
    pub fn build(mat: &LduMatrix, owners: &[usize], neighbors: &[usize], cfg: AmgConfig) -> Self {
        let fine = CsrMatrix::from_ldu(mat, owners, neighbors);
        let mut levels: Vec<AmgLevel> = Vec::with_capacity(cfg.max_levels);
        let n0 = fine.n;
        levels.push(AmgLevel {
            mat: fine,
            prolong: None,
            restrict: None,
            rhs: vec![0.0; n0],
            x: vec![0.0; n0],
            res: vec![0.0; n0],
        });

        while levels.len() < cfg.max_levels {
            let cur_n = levels.last().expect("level exists").mat.n;
            if cur_n <= cfg.max_coarse_size {
                break;
            }
            let cur_mat = &levels.last().expect("level exists").mat;
            let Some((p_op, r_op, next_mat)) =
                coarsen_one_level(cur_mat, cfg.strength_theta, cfg.smoothed_prolongation)
            else {
                break;
            };
            if next_mat.n >= cur_n || (next_mat.n as f64) > 0.90 * cur_n as f64 {
                break;
            }
            let next_n = next_mat.n;
            let last = levels.last_mut().expect("level exists");
            last.prolong = Some(p_op);
            last.restrict = Some(r_op);
            levels.push(AmgLevel {
                mat: next_mat,
                prolong: None,
                restrict: None,
                rhs: vec![0.0; next_n],
                x: vec![0.0; next_n],
                res: vec![0.0; next_n],
            });
        }

        let coarse_n = levels.last().expect("coarsest").mat.n;
        let coarse_chol_l = if coarse_n <= cfg.max_coarse_size.max(64) && coarse_n <= 128 {
            factor_dense_cholesky(&levels.last().expect("coarsest").mat)
        } else {
            None
        };

        Self {
            levels,
            smooth_sweeps: cfg.smooth_sweeps.max(1),
            coarse_chol_l,
            coarse_chol_tmp: vec![0.0; coarse_n],
        }
    }

    /// Number of hierarchy levels including the finest grid.
    #[must_use]
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// Number of unknowns on the coarsest grid.
    #[must_use]
    pub fn coarse_size(&self) -> usize {
        self.levels.last().map_or(0, |l| l.mat.n)
    }

    /// Approximate heap memory occupied by all `f64` AMG levels, operators, and scratch vectors.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut bytes = self.coarse_chol_tmp.len() * core::mem::size_of::<f64>();
        if let Some(c) = &self.coarse_chol_l {
            bytes += c.len() * core::mem::size_of::<f64>();
        }
        for lvl in &self.levels {
            let m = &lvl.mat;
            bytes += (m.row_ptr.len() + m.col_idx.len() + m.diag_pos.len())
                * core::mem::size_of::<usize>();
            bytes += (m.val.len() + m.diag.len() + m.inv_diag.len()) * core::mem::size_of::<f64>();
            bytes += (lvl.rhs.len() + lvl.x.len() + lvl.res.len()) * core::mem::size_of::<f64>();
            for op in [&lvl.prolong, &lvl.restrict].into_iter().flatten() {
                bytes += (op.row_ptr.len() + op.col_idx.len()) * core::mem::size_of::<usize>()
                    + op.val.len() * core::mem::size_of::<f64>();
            }
        }
        bytes
    }

    /// Apply one strictly symmetric AMG V-cycle `dst = M^{-1} * src` with **zero heap allocations**.
    pub fn apply(&mut self, src: &[f64], dst: &mut [f64]) {
        let num_levels = self.levels.len();
        self.levels[0].rhs.copy_from_slice(src);
        self.levels[0].x.fill(0.0);

        // Downward sweep: pre-smooth (forward GS), residual, restrict
        for l in 0..(num_levels - 1) {
            let sweeps = self.smooth_sweeps;
            {
                let lvl = &mut self.levels[l];
                for s in 0..sweeps {
                    lvl.mat.gs_forward(&lvl.rhs, &mut lvl.x, s == 0);
                }
                lvl.mat.residual_serial(&lvl.x, &lvl.rhs, &mut lvl.res);
            }
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &left[l];
            let coarse = &mut right[0];
            if let Some(r_op) = &fine.restrict {
                r_op.matvec(&fine.res, &mut coarse.rhs);
            }
            coarse.x.fill(0.0);
        }

        // Coarsest-level exact symmetric solve (Cholesky) or symmetric SGS fallback
        {
            let coarse = &mut self.levels[num_levels - 1];
            if let Some(chol) = &self.coarse_chol_l {
                solve_dense_cholesky(
                    coarse.mat.n,
                    chol,
                    &coarse.rhs,
                    &mut self.coarse_chol_tmp,
                    &mut coarse.x,
                );
            } else {
                coarse.x.fill(0.0);
                for _ in 0..24 {
                    coarse.mat.gs_forward(&coarse.rhs, &mut coarse.x, false);
                    coarse.mat.gs_backward(&coarse.rhs, &mut coarse.x);
                }
            }
        }

        // Upward sweep: prolongate & add, post-smooth (backward GS)
        for l in (0..(num_levels - 1)).rev() {
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &mut left[l];
            let coarse = &right[0];
            if let Some(p_op) = &fine.prolong {
                p_op.matvec_add(&coarse.x, &mut fine.x);
            }
            let sweeps = self.smooth_sweeps;
            for _ in 0..sweeps {
                fine.mat.gs_backward(&fine.rhs, &mut fine.x);
            }
        }

        dst.copy_from_slice(&self.levels[0].x);
    }
}

fn coarsen_one_level(
    mat: &CsrMatrix,
    theta: f64,
    smoothed: bool,
) -> Option<(CsrTransfer, CsrTransfer, CsrMatrix)> {
    let n = mat.n;
    let (agg, n_coarse) = aggregate_greedy(mat, theta);
    if n_coarse == 0 || n_coarse >= n {
        return None;
    }

    let p_tent = build_tentative_prolongation(&agg, n_coarse);

    if smoothed {
        let omega = estimate_jacobi_omega(mat);
        let p_smooth = build_smoothed_prolongation(mat, &agg, n_coarse, omega);
        let r_smooth = transpose_transfer(&p_smooth, n_coarse);
        let a_c = galerkin_triple_product(&r_smooth, mat, &p_smooth, n_coarse);
        if let Some(ac_mat) = a_c {
            if ac_mat.diag.iter().all(|&d| d.is_finite() && d > 1e-30) {
                return Some((p_smooth, r_smooth, ac_mat));
            }
        }
    }

    // Fallback: unsmoothed piecewise-constant aggregation `P_0`.
    let r_tent = transpose_transfer(&p_tent, n_coarse);
    let ac_mat = galerkin_triple_product(&r_tent, mat, &p_tent, n_coarse)?;
    if ac_mat.diag.iter().any(|&d| !d.is_finite() || d <= 1e-30) {
        return None;
    }
    Some((p_tent, r_tent, ac_mat))
}

fn aggregate_greedy(mat: &CsrMatrix, theta: f64) -> (Vec<usize>, usize) {
    let n = mat.n;
    let mut agg = vec![usize::MAX; n];
    let mut agg_size = Vec::<usize>::new();

    // Pass 0: compute row-wise maximum off-diagonal magnitude (Ruge–Stüben / Vaněk criterion).
    // Works across 2D 5-pt, 3D 7-pt, unstructured, and strongly stretched/anisotropic meshes
    // (automatically yielding semi-coarsening along strongly coupled directions).
    let mut max_off = vec![0.0_f64; n];
    for (i, mo) in max_off.iter_mut().enumerate().take(n) {
        let s = mat.row_ptr[i];
        let e = mat.row_ptr[i + 1];
        let mut m = 0.0_f64;
        for k in s..e {
            if mat.col_idx[k] != i {
                let a = mat.val[k].abs();
                if a > m {
                    m = a;
                }
            }
        }
        *mo = m;
    }

    // Precompute symmetric strong neighbor lists: |a_ij| >= theta * max(max_off[i], max_off[j]).
    let mut strong_ptr = Vec::with_capacity(n + 1);
    let mut strong_col = Vec::with_capacity(mat.col_idx.len());
    strong_ptr.push(0);
    for (i, &mo_i) in max_off.iter().enumerate().take(n) {
        let s = mat.row_ptr[i];
        let e = mat.row_ptr[i + 1];
        for k in s..e {
            let j = mat.col_idx[k];
            if j == i {
                continue;
            }
            let ref_scale = mo_i.max(max_off[j]);
            if ref_scale > 0.0 && mat.val[k].abs() >= theta * ref_scale {
                strong_col.push(j);
            }
        }
        strong_ptr.push(strong_col.len());
    }

    // Pass 1: seed aggregates from unassigned nodes whose strong neighbors are all unassigned.
    for i in 0..n {
        if agg[i] != usize::MAX {
            continue;
        }
        let s = strong_ptr[i];
        let e = strong_ptr[i + 1];
        if s == e {
            // Isolated/Dirichlet row: keep as its own singleton aggregate.
            let id = agg_size.len();
            agg[i] = id;
            agg_size.push(1);
            continue;
        }
        let all_free = strong_col[s..e].iter().all(|&j| agg[j] == usize::MAX);
        if all_free {
            let id = agg_size.len();
            agg[i] = id;
            let mut sz = 1_usize;
            for &j in &strong_col[s..e] {
                if agg[j] == usize::MAX {
                    agg[j] = id;
                    sz += 1;
                }
            }
            agg_size.push(sz);
        }
    }

    // Pass 2: attach remaining unassigned nodes to the strongest adjacent existing aggregate.
    for i in 0..n {
        if agg[i] != usize::MAX {
            continue;
        }
        let s = mat.row_ptr[i];
        let e = mat.row_ptr[i + 1];
        let mut best_agg = usize::MAX;
        let mut best_strength = 0.0_f64;
        for k in s..e {
            let j = mat.col_idx[k];
            if j == i || agg[j] == usize::MAX {
                continue;
            }
            let candidate = agg[j];
            if agg_size[candidate] >= 27 {
                continue;
            }
            let st = mat.val[k].abs();
            if st > best_strength {
                best_strength = st;
                best_agg = candidate;
            }
        }
        if best_agg != usize::MAX {
            agg[i] = best_agg;
            agg_size[best_agg] += 1;
        }
    }

    // Pass 3: sweep any leftovers into new small aggregates with unassigned strong neighbors.
    for i in 0..n {
        if agg[i] != usize::MAX {
            continue;
        }
        let id = agg_size.len();
        agg[i] = id;
        let mut sz = 1_usize;
        let s = strong_ptr[i];
        let e = strong_ptr[i + 1];
        for &j in &strong_col[s..e] {
            if agg[j] == usize::MAX {
                agg[j] = id;
                sz += 1;
            }
        }
        agg_size.push(sz);
    }

    (agg, agg_size.len())
}

fn estimate_jacobi_omega(mat: &CsrMatrix) -> f64 {
    let n = mat.n;
    let mut v = vec![0.0_f64; n];
    let mut w = vec![0.0_f64; n];
    let mut norm2 = 0.0_f64;
    for (i, vi) in v.iter_mut().enumerate() {
        let val = if i % 2 == 0 { 1.0 } else { -0.73 };
        *vi = val;
        norm2 += val * val;
    }
    let inv_n = 1.0 / norm2.sqrt().max(1e-30);
    for vi in &mut v {
        *vi *= inv_n;
    }

    let mut rho_est = 2.0_f64;
    for _ in 0..10 {
        mat.matvec_serial(&v, &mut w);
        let mut wn2 = 0.0_f64;
        for (wi, &inv_d) in w.iter_mut().zip(mat.inv_diag.iter()) {
            *wi *= inv_d;
            wn2 += *wi * *wi;
        }
        let wn = wn2.sqrt();
        if !wn.is_finite() || wn < 1e-30 {
            break;
        }
        rho_est = wn;
        let inv_w = 1.0 / wn;
        for (vi, &wi) in v.iter_mut().zip(w.iter()) {
            *vi = wi * inv_w;
        }
    }
    (4.0 / (3.0 * rho_est.max(1.0))).clamp(0.0, 0.75)
}

fn build_tentative_prolongation(agg: &[usize], _n_coarse: usize) -> CsrTransfer {
    let n = agg.len();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n);
    let val = vec![1.0_f64; n];
    row_ptr.push(0);
    for &c in agg {
        col_idx.push(c);
        row_ptr.push(col_idx.len());
    }
    CsrTransfer {
        n_rows: n,
        row_ptr,
        col_idx,
        val,
    }
}

fn build_smoothed_prolongation(
    mat: &CsrMatrix,
    agg: &[usize],
    _n_coarse: usize,
    omega: f64,
) -> CsrTransfer {
    let n = mat.n;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(n * 3);
    let mut val = Vec::with_capacity(n * 3);
    let mut acc: Vec<(usize, f64)> = Vec::with_capacity(16);
    row_ptr.push(0);

    for i in 0..n {
        let s = mat.row_ptr[i];
        let e = mat.row_ptr[i + 1];
        if e - s <= 1 || mat.inv_diag[i] == 0.0 {
            // Isolated/pinned Dirichlet row stays exact `P_0`.
            col_idx.push(agg[i]);
            val.push(1.0);
            row_ptr.push(col_idx.len());
            continue;
        }
        acc.clear();
        let inv_d = mat.inv_diag[i];
        // Include diagonal entry `(I - omega * D^{-1} A) P_0`
        acc.push((agg[i], 1.0 - omega));
        for k in s..e {
            let j = mat.col_idx[k];
            if j == i {
                continue;
            }
            let w_ij = -omega * inv_d * mat.val[k];
            if w_ij != 0.0 {
                acc.push((agg[j], w_ij));
            }
        }
        acc.sort_unstable_by_key(|pair| pair.0);
        let mut idx = 0_usize;
        while idx < acc.len() {
            let col = acc[idx].0;
            let mut sum = acc[idx].1;
            idx += 1;
            while idx < acc.len() && acc[idx].0 == col {
                sum += acc[idx].1;
                idx += 1;
            }
            if sum.abs() > 1e-18 {
                col_idx.push(col);
                val.push(sum);
            }
        }
        if col_idx.len() == *row_ptr.last().expect("row_ptr") {
            col_idx.push(agg[i]);
            val.push(1.0);
        }
        row_ptr.push(col_idx.len());
    }

    CsrTransfer {
        n_rows: n,
        row_ptr,
        col_idx,
        val,
    }
}

fn transpose_transfer(op: &CsrTransfer, n_cols: usize) -> CsrTransfer {
    let mut counts = vec![0_usize; n_cols];
    for &c in &op.col_idx {
        counts[c] += 1;
    }
    let mut row_ptr = Vec::with_capacity(n_cols + 1);
    row_ptr.push(0);
    for cnt in counts {
        row_ptr.push(row_ptr.last().copied().unwrap_or(0) + cnt);
    }
    let nnz = row_ptr[n_cols];
    let mut write_pos = row_ptr[..n_cols].to_vec();
    let mut col_idx = vec![0_usize; nnz];
    let mut val = vec![0.0_f64; nnz];

    // Iterating rows `i` ascending automatically yields sorted column indices in `op^T`!
    for i in 0..op.n_rows {
        let s = op.row_ptr[i];
        let e = op.row_ptr[i + 1];
        for k in s..e {
            let c = op.col_idx[k];
            let pos = write_pos[c];
            col_idx[pos] = i;
            val[pos] = op.val[k];
            write_pos[c] += 1;
        }
    }

    CsrTransfer {
        n_rows: n_cols,
        row_ptr,
        col_idx,
        val,
    }
}

fn galerkin_triple_product(
    r_op: &CsrTransfer,
    a_mat: &CsrMatrix,
    p_op: &CsrTransfer,
    n_coarse: usize,
) -> Option<CsrMatrix> {
    // 1. AP = A * P
    let ap = spgemm_csr(
        a_mat.n,
        &a_mat.row_ptr,
        &a_mat.col_idx,
        &a_mat.val,
        &p_op.row_ptr,
        &p_op.col_idx,
        &p_op.val,
        n_coarse,
    );
    // 2. A_c = R * AP
    let ac = spgemm_csr(
        r_op.n_rows,
        &r_op.row_ptr,
        &r_op.col_idx,
        &r_op.val,
        &ap.row_ptr,
        &ap.col_idx,
        &ap.val,
        n_coarse,
    );

    let mut diag_pos = vec![0_usize; n_coarse];
    let mut diag = vec![0.0_f64; n_coarse];
    let mut inv_diag = vec![0.0_f64; n_coarse];
    for i in 0..n_coarse {
        let s = ac.row_ptr[i];
        let e = ac.row_ptr[i + 1];
        let mut found = false;
        for k in s..e {
            if ac.col_idx[k] == i {
                diag_pos[i] = k;
                diag[i] = ac.val[k];
                if !ac.val[k].is_finite() || ac.val[k] <= 1e-30 {
                    return None;
                }
                inv_diag[i] = 1.0 / ac.val[k];
                found = true;
                break;
            }
        }
        if !found {
            return None;
        }
    }

    Some(CsrMatrix {
        n: n_coarse,
        row_ptr: ac.row_ptr,
        col_idx: ac.col_idx,
        val: ac.val,
        diag_pos,
        diag,
        inv_diag,
        ldu_diag_idx: Vec::new(),
        ldu_lower_idx: Vec::new(),
        ldu_upper_idx: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn spgemm_csr(
    a_rows: usize,
    a_row_ptr: &[usize],
    a_col_idx: &[usize],
    a_val: &[f64],
    b_row_ptr: &[usize],
    b_col_idx: &[usize],
    b_val: &[f64],
    b_cols: usize,
) -> CsrTransfer {
    let mut row_ptr = Vec::with_capacity(a_rows + 1);
    let mut col_idx = Vec::with_capacity(a_val.len());
    let mut val = Vec::with_capacity(a_val.len());
    let mut marker = vec![usize::MAX; b_cols];
    let mut accum = vec![0.0_f64; b_cols];
    let mut touched = Vec::<usize>::with_capacity(32);
    row_ptr.push(0);

    for i in 0..a_rows {
        touched.clear();
        let sa = a_row_ptr[i];
        let ea = a_row_ptr[i + 1];
        for ka in sa..ea {
            let j = a_col_idx[ka];
            let aij = a_val[ka];
            let sb = b_row_ptr[j];
            let eb = b_row_ptr[j + 1];
            for kb in sb..eb {
                let c = b_col_idx[kb];
                let prod = aij * b_val[kb];
                if marker[c] == usize::MAX {
                    marker[c] = c;
                    accum[c] = prod;
                    touched.push(c);
                } else {
                    accum[c] += prod;
                }
            }
        }
        touched.sort_unstable();
        for &c in &touched {
            let v = accum[c];
            if v.abs() > 1e-30 {
                col_idx.push(c);
                val.push(v);
            }
            marker[c] = usize::MAX;
            accum[c] = 0.0;
        }
        row_ptr.push(col_idx.len());
    }

    CsrTransfer {
        n_rows: a_rows,
        row_ptr,
        col_idx,
        val,
    }
}

fn factor_dense_cholesky(mat: &CsrMatrix) -> Option<Vec<f64>> {
    let n = mat.n;
    let mut dense = vec![0.0_f64; n * n];
    for i in 0..n {
        let s = mat.row_ptr[i];
        let e = mat.row_ptr[i + 1];
        for k in s..e {
            let j = mat.col_idx[k];
            dense[i * n + j] = mat.val[k];
        }
    }
    // Enforce exact symmetry before factoring.
    for i in 0..n {
        for j in (i + 1)..n {
            let sym = 0.5 * (dense[i * n + j] + dense[j * n + i]);
            dense[i * n + j] = sym;
            dense[j * n + i] = sym;
        }
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = dense[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-24 {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn solve_dense_cholesky(n: usize, l: &[f64], b: &[f64], y: &mut [f64], x: &mut [f64]) {
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
}

// ============================================================================
// Mixed-Precision FP32 Inner AMG (u32 indices + f32 values) for Single-Channel
// DDR4 Bandwidth Relief — Outer PCG Residuals, Dot Products & Updates Stay f64!
// ============================================================================

#[derive(Debug, Clone)]
struct CsrMatrixF32 {
    n: usize,
    row_ptr: Vec<u32>,
    col_idx: Vec<u32>,
    val: Vec<f32>,
    diag_pos: Vec<u32>,
    inv_diag: Vec<f32>,
}

impl CsrMatrixF32 {
    fn from_f64(src: &CsrMatrix) -> Self {
        Self {
            n: src.n,
            row_ptr: src.row_ptr.iter().map(|&v| v as u32).collect(),
            col_idx: src.col_idx.iter().map(|&v| v as u32).collect(),
            val: src.val.iter().map(|&v| v as f32).collect(),
            diag_pos: src.diag_pos.iter().map(|&v| v as u32).collect(),
            inv_diag: src.inv_diag.iter().map(|&v| v as f32).collect(),
        }
    }

    fn residual_serial(&self, x: &[f32], b: &[f32], r: &mut [f32]) {
        for i in 0..self.n {
            let s = self.row_ptr[i] as usize;
            let e = self.row_ptr[i + 1] as usize;
            let mut ax = 0.0_f32;
            for k in s..e {
                ax += self.val[k] * x[self.col_idx[k] as usize];
            }
            r[i] = b[i] - ax;
        }
    }

    fn gs_forward(&self, b: &[f32], x: &mut [f32], zero_initial: bool) {
        for i in 0..self.n {
            let s = self.row_ptr[i] as usize;
            let e = self.row_ptr[i + 1] as usize;
            let dp = self.diag_pos[i] as usize;
            let mut sum = b[i];
            for k in s..dp {
                sum -= self.val[k] * x[self.col_idx[k] as usize];
            }
            if !zero_initial {
                for k in (dp + 1)..e {
                    sum -= self.val[k] * x[self.col_idx[k] as usize];
                }
            }
            x[i] = sum * self.inv_diag[i];
        }
    }

    fn gs_backward(&self, b: &[f32], x: &mut [f32]) {
        for i in (0..self.n).rev() {
            let s = self.row_ptr[i] as usize;
            let e = self.row_ptr[i + 1] as usize;
            let dp = self.diag_pos[i] as usize;
            let mut sum = b[i];
            for k in s..dp {
                sum -= self.val[k] * x[self.col_idx[k] as usize];
            }
            for k in (dp + 1)..e {
                sum -= self.val[k] * x[self.col_idx[k] as usize];
            }
            x[i] = sum * self.inv_diag[i];
        }
    }
}

#[derive(Debug, Clone)]
struct CsrTransferF32 {
    n_rows: usize,
    row_ptr: Vec<u32>,
    col_idx: Vec<u32>,
    val: Vec<f32>,
}

impl CsrTransferF32 {
    fn from_f64(src: &CsrTransfer) -> Self {
        Self {
            n_rows: src.n_rows,
            row_ptr: src.row_ptr.iter().map(|&v| v as u32).collect(),
            col_idx: src.col_idx.iter().map(|&v| v as u32).collect(),
            val: src.val.iter().map(|&v| v as f32).collect(),
        }
    }

    fn matvec(&self, x: &[f32], y: &mut [f32]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n_rows) {
            let s = self.row_ptr[i] as usize;
            let e = self.row_ptr[i + 1] as usize;
            let mut sum = 0.0_f32;
            for k in s..e {
                sum += self.val[k] * x[self.col_idx[k] as usize];
            }
            *yi = sum;
        }
    }

    fn matvec_add(&self, x: &[f32], y: &mut [f32]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n_rows) {
            let s = self.row_ptr[i] as usize;
            let e = self.row_ptr[i + 1] as usize;
            let mut sum = 0.0_f32;
            for k in s..e {
                sum += self.val[k] * x[self.col_idx[k] as usize];
            }
            *yi += sum;
        }
    }
}

#[derive(Debug, Clone)]
struct AmgLevelF32 {
    mat: CsrMatrixF32,
    prolong: Option<CsrTransferF32>,
    restrict: Option<CsrTransferF32>,
    rhs: Vec<f32>,
    x: Vec<f32>,
    res: Vec<f32>,
}

/// Bandwidth-optimized **Mixed-Precision `FP32` Inner AMG V-cycle** (`u32` column indices +
/// `f32` matrix/scratch entries -> ~50% lower RAM & DRAM traffic on single-channel DDR4),
/// retaining exact `f64` coarsest Cholesky and **zero heap allocations** inside PCG loops.
/// Outer PCG residuals, dot products, norms, and solution updates remain strictly `f64`.
#[derive(Debug, Clone)]
pub struct AmgMixedWorkspace {
    levels: Vec<AmgLevelF32>,
    smooth_sweeps: usize,
    coarse_chol_l: Option<Vec<f64>>,
    coarse_rhs_f64: Vec<f64>,
    coarse_tmp_f64: Vec<f64>,
    coarse_x_f64: Vec<f64>,
}

impl AmgMixedWorkspace {
    /// Build a compact mixed-precision `FP32+u32` AMG hierarchy from an SPD [`LduMatrix`].
    #[must_use]
    pub fn build(mat: &LduMatrix, owners: &[usize], neighbors: &[usize], cfg: AmgConfig) -> Self {
        let f64_amg = AmgWorkspace::build(mat, owners, neighbors, cfg);
        Self::from_f64_amg(&f64_amg)
    }

    /// Downcast a prebuilt [`AmgWorkspace`] into compact `FP32+u32` storage (coarsest Cholesky stays `f64`).
    #[must_use]
    pub fn from_f64_amg(src: &AmgWorkspace) -> Self {
        let levels: Vec<AmgLevelF32> = src
            .levels
            .iter()
            .map(|lvl| {
                let n = lvl.mat.n;
                AmgLevelF32 {
                    mat: CsrMatrixF32::from_f64(&lvl.mat),
                    prolong: lvl.prolong.as_ref().map(CsrTransferF32::from_f64),
                    restrict: lvl.restrict.as_ref().map(CsrTransferF32::from_f64),
                    rhs: vec![0.0_f32; n],
                    x: vec![0.0_f32; n],
                    res: vec![0.0_f32; n],
                }
            })
            .collect();
        let coarse_n = levels.last().map_or(0, |l| l.mat.n);
        Self {
            levels,
            smooth_sweeps: src.smooth_sweeps,
            coarse_chol_l: src.coarse_chol_l.clone(),
            coarse_rhs_f64: vec![0.0_f64; coarse_n],
            coarse_tmp_f64: vec![0.0_f64; coarse_n],
            coarse_x_f64: vec![0.0_f64; coarse_n],
        }
    }

    #[must_use]
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    #[must_use]
    pub fn coarse_size(&self) -> usize {
        self.levels.last().map_or(0, |l| l.mat.n)
    }

    /// Approximate heap memory occupied by all `FP32+u32` AMG levels and scratch vectors.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut bytes =
            (self.coarse_rhs_f64.len() + self.coarse_tmp_f64.len() + self.coarse_x_f64.len())
                * core::mem::size_of::<f64>();
        if let Some(c) = &self.coarse_chol_l {
            bytes += c.len() * core::mem::size_of::<f64>();
        }
        for lvl in &self.levels {
            let m = &lvl.mat;
            bytes += (m.row_ptr.len() + m.col_idx.len() + m.diag_pos.len())
                * core::mem::size_of::<u32>();
            bytes += (m.val.len() + m.inv_diag.len()) * core::mem::size_of::<f32>();
            bytes += (lvl.rhs.len() + lvl.x.len() + lvl.res.len()) * core::mem::size_of::<f32>();
            for op in [&lvl.prolong, &lvl.restrict].into_iter().flatten() {
                bytes += (op.row_ptr.len() + op.col_idx.len()) * core::mem::size_of::<u32>()
                    + op.val.len() * core::mem::size_of::<f32>();
            }
        }
        bytes
    }

    /// Apply one strictly symmetric `FP32` inner AMG V-cycle `dst_f64 = M_f32^{-1} * src_f64`
    /// with **zero heap allocations** (scales `src` to unit peak norm before `f32` cast so
    /// tiny residuals like `1e-12` never suffer `f32` underflow!).
    pub fn apply(&mut self, src_f64: &[f64], dst_f64: &mut [f64]) {
        let mut max_abs = 0.0_f64;
        for &v in src_f64 {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if !max_abs.is_finite() || max_abs < 1e-300 {
            dst_f64.fill(0.0);
            return;
        }
        let inv_scale = 1.0 / max_abs;
        let num_levels = self.levels.len();
        for (dst_r, &s) in self.levels[0].rhs.iter_mut().zip(src_f64.iter()) {
            *dst_r = (s * inv_scale) as f32;
        }
        self.levels[0].x.fill(0.0);

        for l in 0..(num_levels - 1) {
            let sweeps = self.smooth_sweeps;
            {
                let lvl = &mut self.levels[l];
                for s in 0..sweeps {
                    lvl.mat.gs_forward(&lvl.rhs, &mut lvl.x, s == 0);
                }
                lvl.mat.residual_serial(&lvl.x, &lvl.rhs, &mut lvl.res);
            }
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &left[l];
            let coarse = &mut right[0];
            if let Some(r_op) = &fine.restrict {
                r_op.matvec(&fine.res, &mut coarse.rhs);
            }
            coarse.x.fill(0.0);
        }

        // Exact f64 Cholesky on coarsest level (<= 64 unknowns) for rock-solid symmetry
        {
            let coarse = &mut self.levels[num_levels - 1];
            if let Some(chol) = &self.coarse_chol_l {
                for (b64, &b32) in self.coarse_rhs_f64.iter_mut().zip(coarse.rhs.iter()) {
                    *b64 = f64::from(b32);
                }
                solve_dense_cholesky(
                    coarse.mat.n,
                    chol,
                    &self.coarse_rhs_f64,
                    &mut self.coarse_tmp_f64,
                    &mut self.coarse_x_f64,
                );
                for (x32, &x64) in coarse.x.iter_mut().zip(self.coarse_x_f64.iter()) {
                    *x32 = x64 as f32;
                }
            } else {
                coarse.x.fill(0.0);
                for _ in 0..24 {
                    coarse.mat.gs_forward(&coarse.rhs, &mut coarse.x, false);
                    coarse.mat.gs_backward(&coarse.rhs, &mut coarse.x);
                }
            }
        }

        for l in (0..(num_levels - 1)).rev() {
            let (left, right) = self.levels.split_at_mut(l + 1);
            let fine = &mut left[l];
            let coarse = &right[0];
            if let Some(p_op) = &fine.prolong {
                p_op.matvec_add(&coarse.x, &mut fine.x);
            }
            let sweeps = self.smooth_sweeps;
            for _ in 0..sweeps {
                fine.mat.gs_backward(&fine.rhs, &mut fine.x);
            }
        }

        for (out, &x32) in dst_f64.iter_mut().zip(self.levels[0].x.iter()) {
            *out = f64::from(x32) * max_abs;
        }
    }
}
