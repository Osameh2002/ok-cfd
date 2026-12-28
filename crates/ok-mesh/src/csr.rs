//! One-time Owner–Neighbor LDU to symmetric CSR sparsity pattern mapping.
//!
//! Constructed once after mesh load so iterative sweeps and future GPU backends can scatter
//! updated matrix entries `(diag, lower, upper)` in `O(N)` with zero heap allocation.

/// Precomputed CSR sparsity pattern and direct LDU→CSR scatter indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrPattern {
    /// Number of matrix rows/columns (`n_cells`).
    pub n_rows: usize,
    /// Total number of stored nonzero slots (`n_cells + 2 * n_internal_faces`).
    pub nnz: usize,
    /// CSR row pointers (`len == n_rows + 1`).
    pub row_ptr: Vec<usize>,
    /// Strictly ascending column indices per row (`len == nnz`).
    pub col_idx: Vec<usize>,
    /// CSR value index for cell diagonal `diag[c]` (`len == n_rows`).
    pub diag_idx: Vec<usize>,
    /// CSR value index for lower entry `(neighbor[f], owner[f])` (`len == n_internal_faces`).
    pub lower_idx: Vec<usize>,
    /// CSR value index for upper entry `(owner[f], neighbor[f])` (`len == n_internal_faces`).
    pub upper_idx: Vec<usize>,
}

/// Build a symmetric CSR pattern with sorted column indices per row from LDU face lists.
///
/// Assumes `owner.len() == neighbor.len()` and `owner[f] < neighbor[f] < n_cells`.
#[must_use]
pub fn build_csr_pattern(n_cells: usize, owner: &[usize], neighbor: &[usize]) -> CsrPattern {
    let n_internal = owner.len();
    let mut row_counts = vec![1_usize; n_cells]; // diagonal slot per row
    for f in 0..n_internal {
        row_counts[owner[f]] += 1;
        row_counts[neighbor[f]] += 1;
    }

    let mut row_ptr = Vec::with_capacity(n_cells + 1);
    row_ptr.push(0);
    for count in row_counts {
        let next = row_ptr.last().copied().unwrap_or(0) + count;
        row_ptr.push(next);
    }
    let nnz = row_ptr[n_cells];

    // Scatter adjacency entries per row as (col, kind_tag, id):
    // kind_tag: 0 = lower (neighbor, owner), 1 = diag (c, c), 2 = upper (owner, neighbor).
    // Note: store directly into pre-sized vec using per-row cursor, then sort each row segment.
    let mut write_pos = row_ptr[..n_cells].to_vec();
    let mut col_idx = vec![0_usize; nnz];
    let mut entry_tag = vec![0_u8; nnz];
    let mut entry_id = vec![0_usize; nnz];

    for (c, wp) in write_pos.iter_mut().enumerate().take(n_cells) {
        let pos = *wp;
        col_idx[pos] = c;
        entry_tag[pos] = 1;
        entry_id[pos] = c;
        *wp += 1;
    }
    for f in 0..n_internal {
        let p = owner[f];
        let n = neighbor[f];

        let pos_u = write_pos[p];
        col_idx[pos_u] = n;
        entry_tag[pos_u] = 2;
        entry_id[pos_u] = f;
        write_pos[p] += 1;

        let pos_l = write_pos[n];
        col_idx[pos_l] = p;
        entry_tag[pos_l] = 0;
        entry_id[pos_l] = f;
        write_pos[n] += 1;
    }

    // Small insertion sort per row (typical CFD cell has 4–26 neighbors).
    let mut diag_idx = vec![0_usize; n_cells];
    let mut lower_idx = vec![0_usize; n_internal];
    let mut upper_idx = vec![0_usize; n_internal];

    for c in 0..n_cells {
        let start = row_ptr[c];
        let end = row_ptr[c + 1];
        for i in (start + 1)..end {
            let key_col = col_idx[i];
            let key_tag = entry_tag[i];
            let key_id = entry_id[i];
            let mut j = i;
            while j > start && col_idx[j - 1] > key_col {
                col_idx[j] = col_idx[j - 1];
                entry_tag[j] = entry_tag[j - 1];
                entry_id[j] = entry_id[j - 1];
                j -= 1;
            }
            col_idx[j] = key_col;
            entry_tag[j] = key_tag;
            entry_id[j] = key_id;
        }
        for pos in start..end {
            match entry_tag[pos] {
                0 => lower_idx[entry_id[pos]] = pos,
                1 => diag_idx[entry_id[pos]] = pos,
                _ => upper_idx[entry_id[pos]] = pos,
            }
        }
    }

    CsrPattern {
        n_rows: n_cells,
        nnz,
        row_ptr,
        col_idx,
        diag_idx,
        lower_idx,
        upper_idx,
    }
}
