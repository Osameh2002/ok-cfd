//! Standalone global-allocator test proving **0** heap allocations in warm-state
//! `PCG`, `BiCGSTAB`, and `SimpleSolver::step`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::generate_rect_2d;
use ok_solver::{SimpleConfig, SimpleSolver, SimpleWorkspace};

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
fn warm_state_pcg_bicgstab_and_simple_step_allocate_zero_heap() {
    let mesh = generate_rect_2d(16, 16, 1.0, 1.0).expect("mesh");
    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let owners = &mesh.owner[..ni];
    let neighbors = &mesh.neighbor;

    // 1. SPD Poisson matrix for PCG & nonsymmetric matrix for BiCGSTAB.
    let mut mat = LduMatrix::new(nc, ni);
    for f in 0..ni {
        let p = owners[f];
        let n = neighbors[f];
        mat.diag[p] += 1.0;
        mat.diag[n] += 1.0;
        mat.upper[f] -= 1.0;
        mat.lower[f] -= 1.0;
    }
    for c in 0..nc {
        mat.diag[c] += 0.5;
        mat.rhs[c] = 1.0 + 0.01 * c as f64;
    }
    let mut lin_ws = LinearSolverWorkspace::new(nc, owners, neighbors);
    let mut x = vec![0.0_f64; nc];
    let params = SolveParams {
        precond: Preconditioner::SymmetricGaussSeidel,
        rel_tol: 1e-4,
        abs_tol: 1e-14,
        max_iters: 200,
    };

    // Warm-up calls
    let _ = lin_ws.solve_pcg(&mat, owners, neighbors, &mut x, params);
    x.fill(0.0);
    let _ = lin_ws.solve_bicgstab(&mat, owners, neighbors, &mut x, params);

    // Measure PCG
    x.fill(0.0);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let pcg_res = lin_ws.solve_pcg(&mat, owners, neighbors, &mut x, params);
    TRACKING.store(false, Ordering::SeqCst);
    let pcg_allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    // Measure BiCGSTAB
    x.fill(0.0);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let bicg_res = lin_ws.solve_bicgstab(&mat, owners, neighbors, &mut x, params);
    TRACKING.store(false, Ordering::SeqCst);
    let bicg_allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    // 2. Measure warm-state SimpleSolver::step
    let mut vel_bcs = Vec::with_capacity(mesh.patches.len());
    let mut p_bcs = Vec::with_capacity(mesh.patches.len());
    let mut t_bcs = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "wall_top" => {
                vel_bcs.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            "inlet" | "outlet" | "wall_bottom" => {
                vel_bcs.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
            }
            _ => {
                vel_bcs.push(VelocityBc::Symmetry);
                p_bcs.push(PressureBc::ZeroGradient);
            }
        }
        t_bcs.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vel_bcs,
        pressure: p_bcs,
        thermal: t_bcs,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1.0,
        k: 1.0,
        max_iterations: 100,
        residual_tolerance: 1e-6,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: true,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let mut ws = SimpleWorkspace::new(&mesh, &bcs);
    let (mut u, mut p, mut t, mut mass_flux) = SimpleSolver::init_fields(&mesh, &bcs, &cfg);

    // Warm-up 5 SIMPLE iterations
    for _ in 0..5 {
        let _ = SimpleSolver::step(
            &mesh,
            &bcs,
            &cfg,
            &mut ws,
            &mut u,
            &mut p,
            &mut t,
            &mut mass_flux,
        );
    }

    // Measure 1 warm-state SIMPLE step
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let step_metrics = SimpleSolver::step(
        &mesh,
        &bcs,
        &cfg,
        &mut ws,
        &mut u,
        &mut p,
        &mut t,
        &mut mass_flux,
    );
    TRACKING.store(false, Ordering::SeqCst);
    let simple_allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    println!(
        "ZERO_ALLOC | PCG_ALLOCS={pcg_allocs} (iters={}) | BICGSTAB_ALLOCS={bicg_allocs} (iters={}) | SIMPLE_STEP_ALLOCS={simple_allocs} (res_u={:.3e})",
        pcg_res.iterations, bicg_res.iterations, step_metrics.res_u
    );

    assert_eq!(pcg_allocs, 0, "PCG allocated {pcg_allocs} times");
    assert_eq!(bicg_allocs, 0, "BiCGSTAB allocated {bicg_allocs} times");
    assert_eq!(
        simple_allocs, 0,
        "SimpleSolver::step allocated {simple_allocs} times"
    );
}
