//! Clean-Room Cell Reordering (`RCM` Reverse Cuthill–McKee vs `Morton Z-order`) for
//! cache-friendly LDU/CSR access on single-channel DDR4 systems, plus zero-dependency
//! host hardware diagnostics (`Peak RSS` and real dedicated GPU VRAM via Win32 DXGI).

use std::collections::VecDeque;

use crate::LduMatrix;

/// Mesh cell-reordering strategy for minimizing sparse matrix bandwidth & L2/L3 cache misses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReorderStrategy {
    /// Original mesh ordering (identity permutation).
    #[default]
    Natural,
    /// Reverse Cuthill–McKee (2-pass pseudo-peripheral BFS sorted by ascending vertex degree, reversed).
    Rcm,
    /// 2D spatial Morton Z-order curve (bit-interleaved normalized cell centroids).
    Morton,
}

impl ReorderStrategy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Rcm => "rcm",
            Self::Morton => "morton",
        }
    }
}

/// Bijective cell permutation mapping `old_idx <-> new_idx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellPermutation {
    pub strategy: ReorderStrategy,
    /// `old_to_new[old_cell] = new_cell`.
    pub old_to_new: Vec<usize>,
    /// `new_to_old[new_cell] = old_cell`.
    pub new_to_old: Vec<usize>,
}

impl CellPermutation {
    /// Identity permutation for `n_cells`.
    #[must_use]
    pub fn identity(n_cells: usize) -> Self {
        let id: Vec<usize> = (0..n_cells).collect();
        Self {
            strategy: ReorderStrategy::Natural,
            old_to_new: id.clone(),
            new_to_old: id,
        }
    }

    /// Verify bijectivity (`len == n_cells` and exact inverse).
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let n = self.old_to_new.len();
        if self.new_to_old.len() != n {
            return false;
        }
        for (old_i, &new_i) in self.old_to_new.iter().enumerate() {
            if new_i >= n || self.new_to_old[new_i] != old_i {
                return false;
            }
        }
        true
    }
}

/// Compute `(max_bandwidth, rms_bandwidth)` over all internal faces `|owner[f] - neighbor[f]|`.
#[must_use]
pub fn matrix_bandwidth(n_cells: usize, owners: &[usize], neighbors: &[usize]) -> (usize, f64) {
    if n_cells == 0 || owners.is_empty() {
        return (0, 0.0);
    }
    let mut max_bw = 0_usize;
    let mut sum_sq = 0.0_f64;
    for (&p, &n) in owners.iter().zip(neighbors.iter()) {
        let d = p.abs_diff(n);
        if d > max_bw {
            max_bw = d;
        }
        sum_sq += (d as f64) * (d as f64);
    }
    let rms = (sum_sq / owners.len() as f64).sqrt();
    (max_bw, rms)
}

/// Build symmetric CSR adjacency graph of cells from LDU internal faces.
fn build_cell_adjacency(
    n_cells: usize,
    owners: &[usize],
    neighbors: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut deg = vec![0_usize; n_cells];
    for (&p, &n) in owners.iter().zip(neighbors.iter()) {
        deg[p] += 1;
        deg[n] += 1;
    }
    let mut ptr = Vec::with_capacity(n_cells + 1);
    ptr.push(0);
    for &d in &deg {
        ptr.push(ptr.last().copied().unwrap_or(0) + d);
    }
    let mut pos = ptr[..n_cells].to_vec();
    let mut adj = vec![0_usize; ptr[n_cells]];
    for (&p, &n) in owners.iter().zip(neighbors.iter()) {
        adj[pos[p]] = n;
        pos[p] += 1;
        adj[pos[n]] = p;
        pos[n] += 1;
    }
    (ptr, adj)
}

/// Compute **Reverse Cuthill–McKee (`RCM`)** permutation minimizing matrix bandwidth & profile.
#[must_use]
pub fn compute_rcm_permutation(
    n_cells: usize,
    owners: &[usize],
    neighbors: &[usize],
) -> CellPermutation {
    if n_cells <= 1 {
        return CellPermutation::identity(n_cells);
    }
    let (ptr, adj) = build_cell_adjacency(n_cells, owners, neighbors);
    let deg = |u: usize| ptr[u + 1] - ptr[u];

    let mut visited = vec![false; n_cells];
    let mut order = Vec::with_capacity(n_cells);
    let mut queue = VecDeque::new();
    let mut scratch_nbrs = Vec::with_capacity(16);
    let mut dist = vec![u32::MAX; n_cells];
    let mut comp_nodes = Vec::new();

    for start_cand in 0..n_cells {
        if visited[start_cand] {
            continue;
        }
        // Find a pseudo-peripheral seed for this connected component via 2-pass BFS.
        let mut seed = start_cand;
        for _ in 0..2 {
            comp_nodes.clear();
            queue.clear();
            dist[seed] = 0;
            queue.push_back(seed);
            comp_nodes.push(seed);
            let mut farthest = seed;
            let mut max_d = 0_u32;
            while let Some(u) = queue.pop_front() {
                let du = dist[u];
                if du > max_d || (du == max_d && deg(u) < deg(farthest)) {
                    max_d = du;
                    farthest = u;
                }
                for &v in &adj[ptr[u]..ptr[u + 1]] {
                    if !visited[v] && dist[v] == u32::MAX {
                        dist[v] = du + 1;
                        queue.push_back(v);
                        comp_nodes.push(v);
                    }
                }
            }
            for &u in &comp_nodes {
                dist[u] = u32::MAX;
            }
            seed = farthest;
        }

        // Standard Cuthill–McKee BFS from `seed` pushing unvisited neighbors by ascending degree.
        let comp_start = order.len();
        visited[seed] = true;
        queue.clear();
        queue.push_back(seed);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            scratch_nbrs.clear();
            for &v in &adj[ptr[u]..ptr[u + 1]] {
                if !visited[v] {
                    visited[v] = true;
                    scratch_nbrs.push(v);
                }
            }
            scratch_nbrs.sort_unstable_by_key(|&v| (deg(v), v));
            for &v in &scratch_nbrs {
                queue.push_back(v);
            }
        }
        // Reverse component order -> Reverse Cuthill–McKee!
        order[comp_start..].reverse();
    }

    let mut old_to_new = vec![0_usize; n_cells];
    for (new_i, &old_i) in order.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }
    CellPermutation {
        strategy: ReorderStrategy::Rcm,
        old_to_new,
        new_to_old: order,
    }
}

#[inline]
fn part1by1(mut x: u32) -> u32 {
    x &= 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    x
}

#[inline]
fn morton_2d(qx: u16, qy: u16) -> u32 {
    part1by1(u32::from(qx)) | (part1by1(u32::from(qy)) << 1)
}

/// Compute **2D Morton Z-order** permutation preserving spatial locality in cache lines.
#[must_use]
pub fn compute_morton_permutation(xs: &[f64], ys: &[f64]) -> CellPermutation {
    let n = xs.len().min(ys.len());
    if n <= 1 {
        return CellPermutation::identity(n);
    }
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for (&x, &y) in xs.iter().zip(ys.iter()).take(n) {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    let inv_x = 65535.0 / (x_max - x_min).max(1e-12);
    let inv_y = 65535.0 / (y_max - y_min).max(1e-12);

    let mut keyed: Vec<(u32, usize)> = (0..n)
        .map(|i| {
            let qx = ((xs[i] - x_min) * inv_x).clamp(0.0, 65535.0) as u16;
            let qy = ((ys[i] - y_min) * inv_y).clamp(0.0, 65535.0) as u16;
            (morton_2d(qx, qy), i)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(code, idx)| (code, idx));

    let mut new_to_old = Vec::with_capacity(n);
    let mut old_to_new = vec![0_usize; n];
    for (new_i, &(_, old_i)) in keyed.iter().enumerate() {
        new_to_old.push(old_i);
        old_to_new[old_i] = new_i;
    }
    CellPermutation {
        strategy: ReorderStrategy::Morton,
        old_to_new,
        new_to_old,
    }
}

/// Apply `perm` symmetrically to `(mat, owners, neighbors)`, preserving the exact LDU invariant
/// `owner_new[f] < neighbor_new[f]` and mathematical equivalence `P A P^T (P x) = P b`.
#[must_use]
pub fn permute_ldu(
    mat: &LduMatrix,
    owners: &[usize],
    neighbors: &[usize],
    perm: &CellPermutation,
) -> (LduMatrix, Vec<usize>, Vec<usize>) {
    let n = mat.n_cells;
    let nf = owners.len();
    let mut pmat = LduMatrix::new(n, nf);
    for new_i in 0..n {
        let old_i = perm.new_to_old[new_i];
        pmat.diag[new_i] = mat.diag[old_i];
        pmat.rhs[new_i] = mat.rhs[old_i];
    }

    // Remap faces and sort by `(owner_new, neighbor_new)` for sequential memory streaming in SpMV/GS.
    let mut faces: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(nf);
    for f in 0..nf {
        let p_new = perm.old_to_new[owners[f]];
        let n_new = perm.old_to_new[neighbors[f]];
        if p_new < n_new {
            faces.push((p_new, n_new, mat.lower[f], mat.upper[f]));
        } else {
            // Swapping owner and neighbor swaps `upper` and `lower` entries identically.
            faces.push((n_new, p_new, mat.upper[f], mat.lower[f]));
        }
    }
    faces.sort_unstable_by_key(|&(p, nb, _, _)| (p, nb));

    let mut new_owners = Vec::with_capacity(nf);
    let mut new_neighbors = Vec::with_capacity(nf);
    for (f, (p, nb, lo, up)) in faces.into_iter().enumerate() {
        new_owners.push(p);
        new_neighbors.push(nb);
        pmat.lower[f] = lo;
        pmat.upper[f] = up;
    }
    (pmat, new_owners, new_neighbors)
}

/// Map a solution vector `x_perm` back to the original mesh cell order (`x_orig[old] = x_perm[new]`).
pub fn unpermute_solution(x_perm: &[f64], perm: &CellPermutation, x_orig: &mut [f64]) {
    for (new_i, &val) in x_perm.iter().enumerate() {
        x_orig[perm.new_to_old[new_i]] = val;
    }
}

/// Query exact process peak resident memory (`PeakWorkingSetSize` on Windows, zero external crates).
#[must_use]
pub fn process_peak_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = ProcessMemoryCounters {
            cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut pmc,
                core::mem::size_of::<ProcessMemoryCounters>() as u32,
            )
        };
        if ok != 0 && pmc.peak_working_set_size > 0 {
            Some(pmc.peak_working_set_size as u64)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

/// Query real dedicated physical GPU VRAM on Windows via `dxgi.dll` (`CreateDXGIFactory1` ->
/// `EnumAdapters1` -> `GetDesc1().DedicatedVideoMemory`), matching `(vendor_id, device_id)` or
/// selecting the largest discrete hardware adapter. Takes `< 2 ms` with zero new crates.
#[must_use]
pub fn detect_host_dedicated_vram_bytes(vendor_id: u32, device_id: u32) -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        use core::ffi::c_void;

        #[repr(C)]
        struct Guid {
            data1: u32,
            data2: u16,
            data3: u16,
            data4: [u8; 8],
        }
        #[repr(C)]
        struct DxgiAdapterDesc1 {
            description: [u16; 128],
            vendor_id: u32,
            device_id: u32,
            sub_sys_id: u32,
            revision: u32,
            dedicated_video_memory: usize,
            dedicated_system_memory: usize,
            shared_system_memory: usize,
            adapter_luid: [u32; 2],
            flags: u32,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
            fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        }

        type CreateFactoryFn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;

        const IID_IDXGIFACTORY1: Guid = Guid {
            data1: 0x770a_ae78,
            data2: 0xf26f,
            data3: 0x4dba,
            data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
        };

        unsafe {
            let hmod = LoadLibraryA(c"dxgi.dll".as_ptr().cast::<u8>());
            if hmod.is_null() {
                return None;
            }
            let sym = GetProcAddress(hmod, c"CreateDXGIFactory1".as_ptr().cast::<u8>());
            if sym.is_null() {
                FreeLibrary(hmod);
                return None;
            }
            let create_factory: CreateFactoryFn = core::mem::transmute(sym);
            let mut factory: *mut c_void = core::ptr::null_mut();
            let hr = create_factory(&IID_IDXGIFACTORY1, &mut factory);
            if hr < 0 || factory.is_null() {
                FreeLibrary(hmod);
                return None;
            }

            let fvtable = *(factory as *const *const *const c_void);
            let factory_release: ReleaseFn = core::mem::transmute(*fvtable.add(2));
            let enum_adapters1: EnumAdapters1Fn = core::mem::transmute(*fvtable.add(12));

            let mut exact_match: Option<u64> = None;
            let mut vendor_match: Option<u64> = None;
            let mut max_dedicated: u64 = 0;

            for idx in 0..16_u32 {
                let mut adapter: *mut c_void = core::ptr::null_mut();
                let ehr = enum_adapters1(factory, idx, &mut adapter);
                if ehr < 0 || adapter.is_null() {
                    break;
                }
                let avtable = *(adapter as *const *const *const c_void);
                let adapter_release: ReleaseFn = core::mem::transmute(*avtable.add(2));
                let get_desc1: GetDesc1Fn = core::mem::transmute(*avtable.add(10));

                let mut desc: DxgiAdapterDesc1 = core::mem::zeroed();
                if get_desc1(adapter, &mut desc) >= 0 {
                    let vram = desc.dedicated_video_memory as u64;
                    // Skip software adapters (DXGI_ADAPTER_FLAG_SOFTWARE = 2)
                    if (desc.flags & 2) == 0 && vram > 0 {
                        if vram > max_dedicated {
                            max_dedicated = vram;
                        }
                        if vendor_id != 0 && desc.vendor_id == vendor_id {
                            if device_id != 0 && desc.device_id == device_id {
                                exact_match = Some(vram);
                            } else if vendor_match.is_none_or(|cur| vram > cur) {
                                vendor_match = Some(vram);
                            }
                        }
                    }
                }
                adapter_release(adapter);
            }

            factory_release(factory);
            FreeLibrary(hmod);

            exact_match
                .or(vendor_match)
                .or((max_dedicated > 0).then_some(max_dedicated))
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (vendor_id, device_id);
        None
    }
}
