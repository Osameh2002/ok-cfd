//! Precomputed Weighted Least-Squares (WLS) cell-centered gradient operator.
//!
//! Normal matrices `G_P = sum w^2 (d x d)` are inverted once per static mesh and field
//! Dirichlet mask, supporting both true 3D meshes and single-layer 2D extruded slabs
//! with automatic rank-aware `2x2` fallback.

use ok_mesh::Mesh;
use rayon::prelude::*;

/// Default cell count above which WLS gradient gather executes in parallel via `rayon`.
pub const WLS_PARALLEL_THRESHOLD: usize = 4096;

/// Precomputed WLS inverse normal matrices, row-wise gather adjacency, and scratch RHS buffers.
#[derive(Debug, Clone)]
pub struct WlsGradient {
    /// Symmetric inverse `3x3` (or embedded `2x2`) matrix `[xx, xy, xz, yy, yz, zz]` per cell.
    inv_g: Vec<[f64; 6]>,
    /// Precomputed row-wise internal neighbor list for race-free parallel gather.
    nbr_row_ptr: Vec<usize>,
    nbr_face: Vec<usize>,
    nbr_cell: Vec<usize>,
    nbr_sign: Vec<f64>,
    /// Precomputed row-wise Dirichlet boundary face list per cell.
    bnd_row_ptr: Vec<usize>,
    bnd_face: Vec<usize>,
    bnd_patch: Vec<usize>,
    /// Preallocated RHS buffers.
    bx: Vec<f64>,
    by: Vec<f64>,
    bz: Vec<f64>,
}

impl WlsGradient {
    /// Build WLS operator for a given mesh and per-patch Dirichlet participation flags.
    ///
    /// Patches marked `true` contribute their fixed boundary face values; pure Neumann /
    /// symmetry patches marked `false` are omitted to preserve unbiased linear wall gradients.
    #[must_use]
    pub fn new(mesh: &Mesh, dirichlet_patches: &[bool]) -> Self {
        let n_cells = mesh.n_cells;
        let mut g = vec![[0.0_f64; 6]; n_cells];

        let accum = |g_cell: &mut [f64; 6], dx: f64, dy: f64, dz: f64| {
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= 1e-30 {
                return;
            }
            let w2 = 1.0 / d2;
            g_cell[0] += w2 * dx * dx; // xx
            g_cell[1] += w2 * dx * dy; // xy
            g_cell[2] += w2 * dx * dz; // xz
            g_cell[3] += w2 * dy * dy; // yy
            g_cell[4] += w2 * dy * dz; // yz
            g_cell[5] += w2 * dz * dz; // zz
        };

        for f in 0..mesh.n_internal_faces {
            let p = mesh.owner[f];
            let n = mesh.neighbor[f];
            let dx = mesh.d_pn_x[f];
            let dy = mesh.d_pn_y[f];
            let dz = mesh.d_pn_z[f];
            accum(&mut g[p], dx, dy, dz);
            accum(&mut g[n], -dx, -dy, -dz);
        }

        for (pid, patch) in mesh.patches.iter().enumerate() {
            if !dirichlet_patches.get(pid).copied().unwrap_or(false) {
                continue;
            }
            for f in patch.start..patch.end {
                let p = mesh.owner[f];
                let dx = mesh.face_centers_x[f] - mesh.cell_centers_x[p];
                let dy = mesh.face_centers_y[f] - mesh.cell_centers_y[p];
                let dz = mesh.face_centers_z[f] - mesh.cell_centers_z[p];
                accum(&mut g[p], dx, dy, dz);
            }
        }

        let mut inv_g = vec![[0.0_f64; 6]; n_cells];
        for (c, m) in g.iter().enumerate() {
            inv_g[c] = invert_sym_3x3_or_2x2(*m);
        }

        // Build row-wise internal neighbor adjacency for lock-free / race-free parallel gather.
        let mut nbr_counts = vec![0_usize; n_cells];
        for f in 0..mesh.n_internal_faces {
            nbr_counts[mesh.owner[f]] += 1;
            nbr_counts[mesh.neighbor[f]] += 1;
        }
        let mut nbr_row_ptr = Vec::with_capacity(n_cells + 1);
        nbr_row_ptr.push(0);
        for cnt in nbr_counts {
            nbr_row_ptr.push(nbr_row_ptr.last().copied().unwrap_or(0) + cnt);
        }
        let tot_nbr = nbr_row_ptr[n_cells];
        let mut nbr_pos = nbr_row_ptr[..n_cells].to_vec();
        let mut nbr_face = vec![0_usize; tot_nbr];
        let mut nbr_cell = vec![0_usize; tot_nbr];
        let mut nbr_sign = vec![0.0_f64; tot_nbr];
        for f in 0..mesh.n_internal_faces {
            let p = mesh.owner[f];
            let n = mesh.neighbor[f];
            let pp = nbr_pos[p];
            nbr_face[pp] = f;
            nbr_cell[pp] = n;
            nbr_sign[pp] = 1.0;
            nbr_pos[p] += 1;

            let pn = nbr_pos[n];
            nbr_face[pn] = f;
            nbr_cell[pn] = p;
            nbr_sign[pn] = -1.0;
            nbr_pos[n] += 1;
        }

        // Build row-wise Dirichlet boundary face adjacency.
        let mut bnd_counts = vec![0_usize; n_cells];
        for (pid, patch) in mesh.patches.iter().enumerate() {
            if !dirichlet_patches.get(pid).copied().unwrap_or(false) {
                continue;
            }
            for &p in &mesh.owner[patch.start..patch.end] {
                bnd_counts[p] += 1;
            }
        }
        let mut bnd_row_ptr = Vec::with_capacity(n_cells + 1);
        bnd_row_ptr.push(0);
        for cnt in bnd_counts {
            bnd_row_ptr.push(bnd_row_ptr.last().copied().unwrap_or(0) + cnt);
        }
        let tot_bnd = bnd_row_ptr[n_cells];
        let mut bnd_pos = bnd_row_ptr[..n_cells].to_vec();
        let mut bnd_face = vec![0_usize; tot_bnd];
        let mut bnd_patch = vec![0_usize; tot_bnd];
        for (pid, patch) in mesh.patches.iter().enumerate() {
            if !dirichlet_patches.get(pid).copied().unwrap_or(false) {
                continue;
            }
            for (f, &p) in mesh
                .owner
                .iter()
                .enumerate()
                .take(patch.end)
                .skip(patch.start)
            {
                let pos = bnd_pos[p];
                bnd_face[pos] = f;
                bnd_patch[pos] = pid;
                bnd_pos[p] += 1;
            }
        }

        Self {
            inv_g,
            nbr_row_ptr,
            nbr_face,
            nbr_cell,
            nbr_sign,
            bnd_row_ptr,
            bnd_face,
            bnd_patch,
            bx: vec![0.0; n_cells],
            by: vec![0.0; n_cells],
            bz: vec![0.0; n_cells],
        }
    }

    /// Compute cell-centered gradient of `phi` with explicit serial/parallel mode using
    /// race-free row-wise gather (exact bit-for-bit parity between serial and `rayon`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_mode<F>(
        &self,
        mesh: &Mesh,
        phi: &[f64],
        dirichlet_value: F,
        grad_x: &mut [f64],
        grad_y: &mut [f64],
        grad_z: &mut [f64],
        parallel: bool,
    ) where
        F: Fn(usize) -> Option<f64> + Sync,
    {
        let eval_cell = |c: usize| -> (f64, f64, f64) {
            let mut b0 = 0.0_f64;
            let mut b1 = 0.0_f64;
            let mut b2 = 0.0_f64;
            let phi_c = phi[c];

            let ns = self.nbr_row_ptr[c];
            let ne = self.nbr_row_ptr[c + 1];
            for k in ns..ne {
                let f = self.nbr_face[k];
                let nb = self.nbr_cell[k];
                let sgn = self.nbr_sign[k];
                let dx = sgn * mesh.d_pn_x[f];
                let dy = sgn * mesh.d_pn_y[f];
                let dz = sgn * mesh.d_pn_z[f];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= 1e-30 {
                    continue;
                }
                let s = (phi[nb] - phi_c) / d2;
                b0 += s * dx;
                b1 += s * dy;
                b2 += s * dz;
            }

            let bs = self.bnd_row_ptr[c];
            let be = self.bnd_row_ptr[c + 1];
            for k in bs..be {
                let pid = self.bnd_patch[k];
                let Some(phi_b) = dirichlet_value(pid) else {
                    continue;
                };
                let f = self.bnd_face[k];
                let dx = mesh.face_centers_x[f] - mesh.cell_centers_x[c];
                let dy = mesh.face_centers_y[f] - mesh.cell_centers_y[c];
                let dz = mesh.face_centers_z[f] - mesh.cell_centers_z[c];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= 1e-30 {
                    continue;
                }
                let s = (phi_b - phi_c) / d2;
                b0 += s * dx;
                b1 += s * dy;
                b2 += s * dz;
            }

            let ig = self.inv_g[c];
            (
                ig[0] * b0 + ig[1] * b1 + ig[2] * b2,
                ig[1] * b0 + ig[3] * b1 + ig[4] * b2,
                ig[2] * b0 + ig[4] * b1 + ig[5] * b2,
            )
        };

        if parallel {
            grad_x
                .par_iter_mut()
                .zip(grad_y.par_iter_mut().zip(grad_z.par_iter_mut()))
                .enumerate()
                .for_each(|(c, (gx, (gy, gz)))| {
                    let (vx, vy, vz) = eval_cell(c);
                    *gx = vx;
                    *gy = vy;
                    *gz = vz;
                });
        } else {
            for c in 0..mesh.n_cells {
                let (vx, vy, vz) = eval_cell(c);
                grad_x[c] = vx;
                grad_y[c] = vy;
                grad_z[c] = vz;
            }
        }
    }

    /// Compute cell-centered gradient of `phi` into caller-owned `[grad_x, grad_y, grad_z]` slices.
    ///
    /// `dirichlet_value(patch_id)` returns `Some(val)` for patches included in the mask.
    /// Performs **zero heap allocations**.
    pub fn compute<F>(
        &mut self,
        mesh: &Mesh,
        phi: &[f64],
        dirichlet_value: F,
        grad_x: &mut [f64],
        grad_y: &mut [f64],
        grad_z: &mut [f64],
    ) where
        F: Fn(usize) -> Option<f64>,
    {
        self.bx.fill(0.0);
        self.by.fill(0.0);
        self.bz.fill(0.0);

        for f in 0..mesh.n_internal_faces {
            let p = mesh.owner[f];
            let n = mesh.neighbor[f];
            let dx = mesh.d_pn_x[f];
            let dy = mesh.d_pn_y[f];
            let dz = mesh.d_pn_z[f];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= 1e-30 {
                continue;
            }
            let w2 = 1.0 / d2;
            let dphi = phi[n] - phi[p];
            let s = w2 * dphi;

            self.bx[p] += s * dx;
            self.by[p] += s * dy;
            self.bz[p] += s * dz;
            self.bx[n] += s * dx;
            self.by[n] += s * dy;
            self.bz[n] += s * dz;
        }

        for (pid, patch) in mesh.patches.iter().enumerate() {
            let Some(phi_b) = dirichlet_value(pid) else {
                continue;
            };
            for f in patch.start..patch.end {
                let p = mesh.owner[f];
                let dx = mesh.face_centers_x[f] - mesh.cell_centers_x[p];
                let dy = mesh.face_centers_y[f] - mesh.cell_centers_y[p];
                let dz = mesh.face_centers_z[f] - mesh.cell_centers_z[p];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= 1e-30 {
                    continue;
                }
                let s = (phi_b - phi[p]) / d2;
                self.bx[p] += s * dx;
                self.by[p] += s * dy;
                self.bz[p] += s * dz;
            }
        }

        for c in 0..mesh.n_cells {
            let ig = self.inv_g[c];
            let b0 = self.bx[c];
            let b1 = self.by[c];
            let b2 = self.bz[c];
            grad_x[c] = ig[0] * b0 + ig[1] * b1 + ig[2] * b2;
            grad_y[c] = ig[1] * b0 + ig[3] * b1 + ig[4] * b2;
            grad_z[c] = ig[2] * b0 + ig[4] * b1 + ig[5] * b2;
        }
    }
}

/// Invert symmetric `[xx, xy, xz, yy, yz, zz]`, falling back to `2x2 (x, y)` on extruded 2D meshes.
fn invert_sym_3x3_or_2x2(m: [f64; 6]) -> [f64; 6] {
    let [a, b, c, d, e, f] = m;
    let trace_xy = a + d;
    if f <= 1e-18 * trace_xy.max(1e-30) {
        let det2 = a * d - b * b;
        if det2.abs() <= 1e-24 * (a * d).max(1e-30) {
            return [0.0; 6];
        }
        let inv = 1.0 / det2;
        return [d * inv, -b * inv, 0.0, a * inv, 0.0, 0.0];
    }

    // Cofactors of symmetric 3x3 matrix.
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    let det = a * c00 + b * c01 + c * c02;
    if det.abs() <= 1e-24 * (a * d * f).max(1e-30) {
        let det2 = a * d - b * b;
        if det2.abs() <= 1e-24 * (a * d).max(1e-30) {
            return [0.0; 6];
        }
        let inv = 1.0 / det2;
        return [d * inv, -b * inv, 0.0, a * inv, 0.0, 0.0];
    }
    let inv = 1.0 / det;
    [
        c00 * inv,
        c01 * inv,
        c02 * inv,
        c11 * inv,
        c12 * inv,
        c22 * inv,
    ]
}
