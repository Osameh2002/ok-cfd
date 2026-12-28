//! Standalone global-allocator test proving **0** heap allocations during warm-state
//! `PCG` solves with the Aggregation `AMG` V-cycle preconditioner.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
fn warm_state_amg_pcg_allocates_zero_heap() {
    let n = 32_usize;
    let nc = n * n;
    let mut owners = Vec::new();
    let mut neighbors = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let p = j * n + i;
            if i + 1 < n {
                owners.push(p);
                neighbors.push(p + 1);
            }
            if j + 1 < n {
                owners.push(p);
                neighbors.push(p + n);
            }
        }
    }
    let ni = owners.len();
    let mut mat = LduMatrix::new(nc, ni);
    for f in 0..ni {
        let p = owners[f];
        let nb = neighbors[f];
        mat.diag[p] += 1.0;
        mat.diag[nb] += 1.0;
        mat.upper[f] -= 1.0;
        mat.lower[f] -= 1.0;
    }
    for (c, rhs) in mat.rhs.iter_mut().enumerate().take(nc) {
        *rhs = 1.0 + 0.01 * c as f64;
    }
    mat.pin_cell_symmetric(&owners, &neighbors, 0, 0.0);

    let mut ws = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    ws.build_amg(&mat, &owners, &neighbors);
    let mut x = vec![0.0_f64; nc];
    let params = SolveParams {
        precond: Preconditioner::Amg,
        rel_tol: 1e-8,
        abs_tol: 1e-14,
        max_iters: 200,
    };

    // Warm-up solve
    let _ = ws.solve_pcg(&mat, &owners, &neighbors, &mut x, params);

    // Measure warm-state AMG-PCG
    x.fill(0.0);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let res = ws.solve_pcg(&mat, &owners, &neighbors, &mut x, params);
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    println!(
        "ZERO_ALLOC_AMG | AMG_PCG_ALLOCS={allocs} (levels={}, coarse={}, iters={}, conv={}, res={:.3e})",
        ws.amg().map_or(0, ok_linalg::AmgWorkspace::n_levels),
        ws.amg().map_or(0, ok_linalg::AmgWorkspace::coarse_size),
        res.iterations,
        res.converged,
        res.final_residual
    );
    assert!(res.converged);
    assert_eq!(allocs, 0, "AMG-PCG allocated {allocs} times");
}
