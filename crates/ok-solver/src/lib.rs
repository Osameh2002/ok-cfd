//! Clean-Room steady incompressible SIMPLE solver with optional Boussinesq thermal coupling,
//! plus transient `PISO`/`PIMPLE` solvers (`transient`) and cavity diagnostics (`cavity`).
//!
//! All linear algebra, gradient, limiter, transport, and Rhie–Chow workspace buffers are
//! preallocated once inside [`SimpleWorkspace::new`]; zero heap allocations occur inside
//! [`SimpleSolver::step`] or the outer loop of [`SimpleSolver::solve`].

pub mod aerodynamics;
pub mod cavity;
pub mod cht;
pub mod compressible;
pub mod euler2d;
pub mod fmg;
pub mod heat_exchanger;
pub mod heatsink;
pub mod lbm_gpu;
pub mod lbm_thermal;
pub mod multiphysics;
pub mod pod_rom;
pub mod transient;
pub mod turbulence_sst;

pub use aerodynamics::{
    compute_airfoil_wind_axis_metrics, compute_axisym_mass_flow_rates,
    compute_local_h_and_nu_heat_flux, compute_patch_forces, compute_pressure_drop_and_darcy_f,
    compute_strouhal_and_metrics, AirfoilAeroMetrics, AirfoilSurfaceSample, DarcyMetrics,
    ForceSample, LocalConvectionSample, ObstacleForces, VortexMetrics,
};
pub use cavity::{extract_cavity_metrics, CavityMetrics};
pub use cht::{
    harmonic_mean_k, solve_channel_slab_cht, solve_composite_wall_cht, solve_cylindrical_pipe_cht,
    ChtPreset, ChtProfilePoint, ChtResult,
};
pub use compressible::{
    exact_riemann_sample, exact_riemann_star, nozzle_area, riemann_flux,
    run_nozzle_quiescent_patch_test, solve_de_laval_nozzle, solve_sod_shock_tube,
    CompressiblePreset, CompressibleResult, CompressibleSample, FieldErrorPair, FluxScheme,
    IdealGas, ReconScheme,
};
pub use euler2d::{
    prandtl_meyer_mach_from_nu, prandtl_meyer_nu, solve_diamond_airfoil_exact, solve_euler2d,
    solve_oblique_shock_exact, solve_prandtl_meyer_exact, solve_shock_reflection_exact,
    theta_beta_m_tan, DiamondAeroComparison, DiamondAirfoilExact, Euler2dCell, Euler2dConfig,
    Euler2dLimiter, Euler2dMetricPair, Euler2dPreset, Euler2dResult, ObliqueShockExact,
    PrandtlMeyerComparison, PrandtlMeyerExact, ShockReflectionExact,
};
pub use fmg::{run_fmg_benchmark, FmgBenchmarkReport, FmgCaseKind, FmgConfig, FmgSingleRun};
pub use heat_exchanger::{
    compare_parallel_vs_counter_hx, compute_lmtd, solve_double_pipe_hx, solve_hx_exact_ntu,
    HeatExchangerComparison, HeatExchangerExact, HeatExchangerMode, HeatExchangerParams,
    HeatExchangerResult, HeatExchangerSample,
};
pub use heatsink::{
    extract_pareto_front, run_heatsink_pareto_sweep, solve_finned_heatsink_cht, BaseThermalBc,
    HeatSinkCell, HeatSinkParams, HeatSinkParetoReport, HeatSinkResult, ParetoDesignPoint,
};
#[cfg(feature = "gpu")]
pub use lbm_gpu::LbmGpuSession;
pub use lbm_gpu::{
    build_preset_flags, run_lbm_cpu_fallback, run_lbm_simulation, BBoxUpdateReport,
    LbmCavity3dMetrics, LbmConfig, LbmCylinderMetrics, LbmForceSample, LbmPreset, LbmRunReport,
    ObstacleBBox, D3Q19_C, D3Q19_W, FLAG_FLUID, FLAG_INLET, FLAG_LID, FLAG_OBSTACLE, FLAG_OUTLET,
    FLAG_WALL,
};
pub use lbm_thermal::{
    build_dvd3d_flags, compute_thermal_params, extract_dvd3d_metrics, reference_dvd3d_nu,
    run_thermal_lbm_cpu, run_thermal_lbm_simulation, LbmThermalMetrics, ThermalLatticeParams,
    D3Q7_W, FLAG_WALL_COLD, FLAG_WALL_HOT,
};
pub use multiphysics::{
    effective_species_gamma, exact_peclet_profile, exact_taylor_couette_vtheta,
    generate_annular_ogrid_2d, mrf_body_force, run_multiphysics_preset, solve_mrf_solid_body,
    solve_porous_channel_2d, solve_porous_darcy_verify, solve_species_1d, solve_species_2d,
    solve_taylor_couette_ogrid, step_species_1d_transient, MultiphysicsPreset, MultiphysicsResult,
    MultiphysicsSample, PorousParams, DEFAULT_SC_T,
};
pub use pod_rom::{
    evaluate_fvm_momentum_operator_residual, run_pod_study, symmetric_jacobi_eigen,
    FieldSnapshotData, PodBasisModel, PodCaseKind, PodEvalCheck, PodStudyConfig, PodStudyReport,
};
pub use transient::{
    PimpleSolver, PisoSolver, TimeScheme, TransientConfig, TransientKickConfig, TransientReport,
};
pub use turbulence_sst::{
    sst_blending_functions, sst_eddy_viscosity, sst_limited_production, sst_wall_effective_mu,
    sst_wall_omega, strain_rate_magnitude, DevelopedInletProfile, SstConfig, SstReport,
    SstSolution, SstSolver,
};

use std::sync::atomic::{AtomicBool, Ordering};

use ok_core::{
    CaseSpec, CoreError, FlowRegime, RunStatus, RunVerdict, TerminationReason, ValidationStatus,
    VerificationStatus,
};
use ok_fvm::{
    assemble_pressure_correction, assemble_scalar_transport_with_limiter, compute_rhie_chow_flux,
    correct_mass_flux, BoundarySet, ConvectionScheme, FaceMetrics, LimiterWorkspace, PressureBc,
    ScalarBoundaryCondition, ScalarField, SlopeLimiter, VectorField, VelocityBc, WlsGradient,
    WLS_PARALLEL_THRESHOLD,
};
#[cfg(feature = "gpu")]
use ok_linalg::CsrMatrix;
use ok_linalg::{ComputeBackend, LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::Mesh;

/// Execution backend and CPU thread-cap options for `ok-solver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendOptions {
    /// Requested compute backend (`Auto`, `Cpu`, or `Gpu`).
    pub backend: ComputeBackend,
    /// When `true`, aggressively prefer GPU even on smaller meshes and default `max_threads` to `2`.
    pub gpu_first: bool,
    /// Optional `rayon` thread cap (`None` = runtime default or `2` when `gpu_first`).
    pub max_threads: Option<usize>,
}

/// Live residual and conservation progress emitted after an outer iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveProgress {
    /// Current outer iteration index (1-based).
    pub iter: usize,
    /// Scaled `u`-momentum residual.
    pub res_u: f64,
    /// Scaled `v`-momentum residual.
    pub res_v: f64,
    /// Scaled `w`-momentum residual.
    pub res_w: f64,
    /// Relative continuity residual.
    pub res_p: f64,
    /// Scaled energy residual.
    pub res_t: f64,
    /// Global relative mass imbalance.
    pub mass_imbalance: f64,
}

#[cfg(feature = "gpu")]
struct GpuPressureState {
    ctx: ok_linalg::gpu::GpuContext,
    csr: Option<CsrMatrix>,
    resident: Option<ok_linalg::gpu::GpuResidentContext>,
    label: String,
    failed: bool,
}

#[cfg(not(feature = "gpu"))]
struct GpuPressureState;

use crate::transient::build_component_bcs;

/// Boussinesq buoyancy parameters: `f_b = -rho * beta * (T - t_ref) * gravity`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoussinesqConfig {
    /// Gravity vector `[gx, gy, gz]` (`m/s^2`).
    pub gravity: [f64; 3],
    /// Volumetric thermal expansion coefficient `beta` (`1/K`).
    pub beta: f64,
    /// Reference temperature `T_ref` (`K`).
    pub t_ref: f64,
}

/// Configuration for [`SimpleSolver`].
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleConfig {
    /// Fluid density `rho` (`kg/m^3`).
    pub rho: f64,
    /// Dynamic viscosity `mu` (`Pa·s`).
    pub mu: f64,
    /// Specific heat capacity `c_p` (`J/(kg·K)`).
    pub cp: f64,
    /// Thermal conductivity `k` (`W/(m·K)`).
    pub k: f64,
    /// Maximum outer SIMPLE iterations.
    pub max_iterations: usize,
    /// Outer residual convergence threshold for all active equations.
    pub residual_tolerance: f64,
    /// Velocity Patankar under-relaxation factor in `(0, 1]`.
    pub urf_u: f64,
    /// Pressure correction explicit under-relaxation factor in `(0, 1]`.
    pub urf_p: f64,
    /// Temperature Patankar under-relaxation factor in `(0, 1]`.
    pub urf_t: f64,
    /// Convective discretization scheme.
    pub convection_scheme: ConvectionScheme,
    /// Solve energy transport equation when `true`.
    pub solve_energy: bool,
    /// Optional Boussinesq buoyancy coupling (implies `solve_energy`).
    pub boussinesq: Option<BoussinesqConfig>,
    /// Solve `w`-momentum (set `false` on single-layer extruded 2D meshes).
    pub solve_z_momentum: bool,
    /// Uniform initial velocity `[u, v, w]` (`m/s`).
    pub initial_velocity: [f64; 3],
    /// Uniform initial gauge pressure (`Pa`).
    pub initial_pressure: f64,
    /// Uniform initial temperature (`K`).
    pub initial_temperature: f64,
    /// Optional outer-loop progress log interval (`None` = quiet).
    pub log_every: Option<usize>,
}

/// Solved fields returned alongside [`SolveReport`].
#[derive(Debug, Clone)]
pub struct FlowSolution {
    /// Cell-centered velocity vector field (`m/s`).
    pub velocity: VectorField,
    /// Cell-centered gauge pressure field (`Pa`).
    pub pressure: ScalarField,
    /// Cell-centered temperature field (`K`, `Some` if energy solved).
    pub temperature: Option<ScalarField>,
    /// Face mass fluxes (`kg/s`, length `mesh.n_faces()`).
    pub mass_flux: Vec<f64>,
}

/// Honest numerical convergence and conservation report from [`SimpleSolver`].
#[derive(Debug, Clone)]
pub struct SolveReport {
    /// Outer SIMPLE iterations executed.
    pub iterations: usize,
    /// Whether all active equations met `residual_tolerance`.
    pub converged: bool,
    /// Explicit termination reason.
    pub termination: TerminationReason,
    /// Final scaled `u`-momentum residual.
    pub res_u: f64,
    /// Final scaled `v`-momentum residual.
    pub res_v: f64,
    /// Final scaled `w`-momentum residual (`0.0` if disabled).
    pub res_w: f64,
    /// Final continuity/pressure-correction residual (relative to max initial continuity norm).
    pub res_p: f64,
    /// Final scaled energy residual (`0.0` if disabled).
    pub res_t: f64,
    /// Global relative mass imbalance (`|inflow - outflow| / inflow` on open domains,
    /// or `sum_c |div_c| / char_flux` on closed cavities).
    pub mass_imbalance: f64,
    /// Maximum absolute local cell mass residual `max_c |div_c(m_dot)|` (`kg/s`).
    pub max_cell_mass_residual: f64,
    /// Honest provenance verdict (`Verified` / `Validated` remain `Unproven` until benchmarked).
    pub verdict: RunVerdict,
}

/// Residual and conservation snapshot from one zero-allocation [`SimpleSolver::step`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimpleStepMetrics {
    /// Scaled `u`-momentum residual.
    pub res_u: f64,
    /// Scaled `v`-momentum residual.
    pub res_v: f64,
    /// Scaled `w`-momentum residual.
    pub res_w: f64,
    /// Relative continuity residual.
    pub res_p: f64,
    /// Scaled energy residual.
    pub res_t: f64,
    /// Global relative mass imbalance.
    pub mass_imbalance: f64,
    /// Maximum absolute local cell mass residual.
    pub max_cell_mass_residual: f64,
    /// `true` if a non-positive diagonal or non-finite value occurred.
    pub numerical_failure: bool,
}

/// Preallocated workspace buffers owned by [`SimpleSolver`].
pub struct SimpleWorkspace {
    metrics: FaceMetrics,
    u_mat: LduMatrix,
    p_mat: LduMatrix,
    t_mat: LduMatrix,
    lin_ws: LinearSolverWorkspace,
    lim_ws: LimiterWorkspace,
    wls_u: WlsGradient,
    wls_v: WlsGradient,
    wls_w: WlsGradient,
    wls_p: WlsGradient,
    wls_t: WlsGradient,
    unrelaxed_diag_u: Vec<f64>,
    d_cell: Vec<f64>,
    p_prime: Vec<f64>,
    u_prev: Vec<f64>,
    v_prev: Vec<f64>,
    w_prev: Vec<f64>,
    t_prev: Vec<f64>,
    grad_p_x: Vec<f64>,
    grad_p_y: Vec<f64>,
    grad_p_z: Vec<f64>,
    grad_pp_x: Vec<f64>,
    grad_pp_y: Vec<f64>,
    grad_pp_z: Vec<f64>,
    grad_u_x: Vec<f64>,
    grad_u_y: Vec<f64>,
    grad_u_z: Vec<f64>,
    grad_v_x: Vec<f64>,
    grad_v_y: Vec<f64>,
    grad_v_z: Vec<f64>,
    grad_t_x: Vec<f64>,
    grad_t_y: Vec<f64>,
    grad_t_z: Vec<f64>,
    src_buf: Vec<f64>,
    res_buf: Vec<f64>,
    cell_div: Vec<f64>,
    u_bcs: Vec<ScalarBoundaryCondition>,
    v_bcs: Vec<ScalarBoundaryCondition>,
    w_bcs: Vec<ScalarBoundaryCondition>,
    t_bcs: Vec<ScalarBoundaryCondition>,
    has_fixed_p: bool,
    has_non_ortho: bool,
    init_p_norm: Option<f64>,
    pressure_precond: Preconditioner,
    total_p_iters: usize,
    gpu_state: Option<GpuPressureState>,
    backend_label: String,
}

impl SimpleWorkspace {
    /// Preallocate all SIMPLE buffers once for `(mesh, bcs)`.
    #[must_use]
    pub fn new(mesh: &Mesh, bcs: &BoundarySet) -> Self {
        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let np = mesh.patches.len();

        let (vel_d_x, vel_d_y, vel_d_z, u_bcs, v_bcs, w_bcs) = build_component_bcs(mesh, bcs);
        let p_dirichlet: Vec<bool> = bcs
            .pressure
            .iter()
            .map(|b| matches!(b, PressureBc::FixedValue(_)))
            .collect();
        let t_dirichlet: Vec<bool> = bcs
            .thermal
            .iter()
            .map(|b| matches!(b, ok_fvm::ThermalBc::FixedTemperature(_)))
            .collect();

        let mut t_bcs = Vec::with_capacity(np);
        for &bc in &bcs.thermal {
            match bc {
                ok_fvm::ThermalBc::FixedTemperature(t_val) => {
                    t_bcs.push(ScalarBoundaryCondition::FixedValue(t_val));
                }
                ok_fvm::ThermalBc::Adiabatic => {
                    t_bcs.push(ScalarBoundaryCondition::ZeroGradient);
                }
                ok_fvm::ThermalBc::FixedHeatFlux(q_in) => {
                    t_bcs.push(ScalarBoundaryCondition::FixedInwardFlux(q_in));
                }
            }
        }
        while t_bcs.len() < np {
            t_bcs.push(ScalarBoundaryCondition::ZeroGradient);
        }

        let metrics = FaceMetrics::from_mesh(mesh);
        let has_non_ortho = metrics.tf_x.iter().any(|&v| v.abs() > 1e-18)
            || metrics.tf_y.iter().any(|&v| v.abs() > 1e-18)
            || metrics.tf_z.iter().any(|&v| v.abs() > 1e-18);

        Self {
            metrics,
            u_mat: LduMatrix::new(nc, ni),
            p_mat: LduMatrix::new(nc, ni),
            t_mat: LduMatrix::new(nc, ni),
            lin_ws: LinearSolverWorkspace::new(nc, &mesh.owner[..ni], &mesh.neighbor),
            lim_ws: LimiterWorkspace::new(mesh),
            wls_u: WlsGradient::new(mesh, &vel_d_x),
            wls_v: WlsGradient::new(mesh, &vel_d_y),
            wls_w: WlsGradient::new(mesh, &vel_d_z),
            wls_p: WlsGradient::new(mesh, &p_dirichlet),
            wls_t: WlsGradient::new(mesh, &t_dirichlet),
            unrelaxed_diag_u: vec![0.0; nc],
            d_cell: vec![0.0; nc],
            p_prime: vec![0.0; nc],
            u_prev: vec![0.0; nc],
            v_prev: vec![0.0; nc],
            w_prev: vec![0.0; nc],
            t_prev: vec![0.0; nc],
            grad_p_x: vec![0.0; nc],
            grad_p_y: vec![0.0; nc],
            grad_p_z: vec![0.0; nc],
            grad_pp_x: vec![0.0; nc],
            grad_pp_y: vec![0.0; nc],
            grad_pp_z: vec![0.0; nc],
            grad_u_x: vec![0.0; nc],
            grad_u_y: vec![0.0; nc],
            grad_u_z: vec![0.0; nc],
            grad_v_x: vec![0.0; nc],
            grad_v_y: vec![0.0; nc],
            grad_v_z: vec![0.0; nc],
            grad_t_x: vec![0.0; nc],
            grad_t_y: vec![0.0; nc],
            grad_t_z: vec![0.0; nc],
            src_buf: vec![0.0; nc],
            res_buf: vec![0.0; nc],
            cell_div: vec![0.0; nc],
            u_bcs,
            v_bcs,
            w_bcs,
            t_bcs,
            has_fixed_p: bcs.has_fixed_pressure(),
            has_non_ortho,
            init_p_norm: None,
            pressure_precond: Preconditioner::SymmetricGaussSeidel,
            total_p_iters: 0,
            gpu_state: None,
            backend_label: "CPU (f64)".to_owned(),
        }
    }

    /// Configure the pressure-correction execution backend honestly via [`ok_linalg::ComputeGovernor`]
    /// using calibrated hardware throughput, VRAM safety checks, and power profile (`Balanced` default).
    pub fn configure_backend(&mut self, opts: BackendOptions, n_cells: usize) {
        let profile = if opts.gpu_first {
            ok_linalg::PowerProfile::Performance
        } else {
            ok_linalg::PowerProfile::Balanced
        };
        self.configure_backend_with_profile(opts, profile, n_cells);
    }

    /// Configure the pressure-correction execution backend with an explicit [`ok_linalg::PowerProfile`].
    pub fn configure_backend_with_profile(
        &mut self,
        opts: BackendOptions,
        profile: ok_linalg::PowerProfile,
        n_cells: usize,
    ) {
        let cache_p = std::path::Path::new("ok-cfd-workspace").join("hw_profile.json");
        let gov = ok_linalg::ComputeGovernor::init(Some(&cache_p), profile, false);
        let decision = gov.decide(
            opts.backend,
            ok_linalg::SolverWorkloadKind::LaminarSimple,
            n_cells,
            n_cells.saturating_mul(2),
        );
        let want_gpu = matches!(decision.selected_backend, ComputeBackend::Gpu);
        if !want_gpu {
            self.gpu_state = None;
            if matches!(opts.backend, ComputeBackend::Auto) {
                self.pressure_precond = Preconditioner::Amg;
                self.backend_label = decision.reason_en;
            } else {
                self.backend_label = format!("CPU (f64, {:?})", self.pressure_precond);
            }
            return;
        }
        #[cfg(feature = "gpu")]
        {
            match ok_linalg::gpu::GpuContext::try_init() {
                Ok(ctx) => {
                    let lbl = format!(
                        "{} — resident Jacobi-PCG (f32 VRAM + f64 refinement, {})",
                        ctx.label(),
                        profile.label_en()
                    );
                    self.backend_label = lbl.clone();
                    self.gpu_state = Some(GpuPressureState {
                        ctx,
                        csr: None,
                        resident: None,
                        label: lbl,
                        failed: false,
                    });
                }
                Err(err) => {
                    self.gpu_state = None;
                    self.pressure_precond = Preconditioner::Amg;
                    self.backend_label = format!("CPU (f64, Amg) — adaptive fallback ({err})");
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            self.gpu_state = None;
            self.pressure_precond = Preconditioner::Amg;
            self.backend_label =
                "CPU (f64, Amg) — fallback (binary built without --features gpu)".to_owned();
        }
    }

    /// Switch deterministically from GPU to CPU `f64` AMG during an active solve,
    /// recording an auditable fallback reason for CLI/ConsoleDock telemetry.
    pub fn trigger_runtime_gpu_fallback(&mut self, reason: &str) -> String {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu_state.as_mut() {
            gpu.failed = true;
            gpu.resident = None;
        }
        self.pressure_precond = Preconditioner::Amg;
        let msg = format!("CPU (f64, Amg) — runtime adaptive fallback ({reason})");
        self.backend_label.clone_from(&msg);
        msg
    }

    /// Human-readable description of the linear-solver backend actually active.
    #[must_use]
    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    /// Select the linear preconditioner used for the SPD pressure-correction equation.
    pub fn set_pressure_precond(&mut self, precond: Preconditioner) {
        self.pressure_precond = precond;
    }

    /// Scale `FixedInwardFlux(q'')` boundary conditions by `1 / cp` to match the
    /// divided-by-`cp` energy transport equation (`gamma = k / cp`).
    pub fn scale_thermal_flux_by_cp(&mut self, bcs: &BoundarySet, cp: f64) {
        if !cp.is_finite() || cp <= 0.0 {
            return;
        }
        for (pid, &bc) in bcs.thermal.iter().enumerate() {
            if let ok_fvm::ThermalBc::FixedHeatFlux(q_in) = bc {
                if let Some(slot) = self.t_bcs.get_mut(pid) {
                    *slot = ScalarBoundaryCondition::FixedInwardFlux(q_in / cp);
                }
            }
        }
    }

    /// Build or refresh the pressure AMG hierarchy from the current `p_mat` matrix.
    pub fn refresh_pressure_amg(&mut self, mesh: &Mesh) {
        let ni = mesh.n_internal_faces;
        self.lin_ws
            .build_amg(&self.p_mat, &mesh.owner[..ni], &mesh.neighbor);
    }

    /// Total accumulated inner PCG iterations executed by this workspace.
    #[must_use]
    pub const fn total_p_iters(&self) -> usize {
        self.total_p_iters
    }
}

/// Steady collocated SIMPLE solver.
pub struct SimpleSolver;

impl SimpleSolver {
    /// Allocate initialized velocity/pressure/temperature fields and face mass fluxes once.
    #[must_use]
    pub fn init_fields(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SimpleConfig,
    ) -> (VectorField, ScalarField, ScalarField, Vec<f64>) {
        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let owners = &mesh.owner[..ni];
        let neighbors = &mesh.neighbor;

        let u = VectorField::new(nc, cfg.initial_velocity);
        let p = ScalarField::new(nc, cfg.initial_pressure);
        let t = ScalarField::new(nc, cfg.initial_temperature);
        let mut mass_flux = vec![0.0_f64; mesh.n_faces()];

        for f in 0..ni {
            let p_id = owners[f];
            let n_id = neighbors[f];
            let w = mesh.weights[f];
            let omw = 1.0 - w;
            let uf = w * u.x[p_id] + omw * u.x[n_id];
            let vf = w * u.y[p_id] + omw * u.y[n_id];
            let wf = w * u.z[p_id] + omw * u.z[n_id];
            mass_flux[f] = cfg.rho
                * (uf * mesh.face_areas_x[f]
                    + vf * mesh.face_areas_y[f]
                    + wf * mesh.face_areas_z[f]);
        }
        for (pid, patch) in mesh.patches.iter().enumerate() {
            let bc = bcs
                .velocity
                .get(pid)
                .copied()
                .unwrap_or(VelocityBc::Symmetry);
            for f in patch.start..patch.end {
                let p_id = mesh.owner[f];
                mass_flux[f] = match bc {
                    VelocityBc::Fixed(vel) => {
                        cfg.rho
                            * (vel[0] * mesh.face_areas_x[f]
                                + vel[1] * mesh.face_areas_y[f]
                                + vel[2] * mesh.face_areas_z[f])
                    }
                    VelocityBc::ZeroGradient => {
                        cfg.rho
                            * (u.x[p_id] * mesh.face_areas_x[f]
                                + u.y[p_id] * mesh.face_areas_y[f]
                                + u.z[p_id] * mesh.face_areas_z[f])
                    }
                    VelocityBc::Symmetry => 0.0,
                };
            }
        }
        (u, p, t, mass_flux)
    }

    /// Execute **one** complete SIMPLE iteration with **zero heap allocations**.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SimpleConfig,
        ws: &mut SimpleWorkspace,
        u: &mut VectorField,
        p: &mut ScalarField,
        t: &mut ScalarField,
        mass_flux: &mut [f64],
    ) -> SimpleStepMetrics {
        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let owners = &mesh.owner[..ni];
        let neighbors = &mesh.neighbor;
        let solve_energy = cfg.solve_energy || cfg.boussinesq.is_some();
        let alpha_thermal = cfg.k / cfg.cp;

        let use_par = nc >= WLS_PARALLEL_THRESHOLD;
        let limiter: Option<SlopeLimiter> = match cfg.convection_scheme {
            ConvectionScheme::LimitedLinearUpwind(lim) => Some(lim),
            _ => None,
        };
        let need_grad = ws.has_non_ortho || limiter.is_some();

        // 1. Pressure gradient (exact 1-radian wedge Gauss integral for axisymmetric meshes,
        //    preserving exact quiescent balance `-sum(p_f * S_{f,r}) + p_P * A_{2d} == 0`).
        if let Some(axi) = &mesh.axisym {
            compute_axisym_pressure_gradient(
                mesh,
                axi,
                &p.values,
                &bcs.pressure,
                false,
                &mut ws.grad_p_x,
                &mut ws.grad_p_y,
                &mut ws.grad_p_z,
            );
        } else {
            ws.wls_p.compute_with_mode(
                mesh,
                &p.values,
                |pid| match bcs.pressure.get(pid).copied() {
                    Some(PressureBc::FixedValue(v)) => Some(v),
                    _ => None,
                },
                &mut ws.grad_p_x,
                &mut ws.grad_p_y,
                &mut ws.grad_p_z,
                use_par,
            );
        }

        ws.u_prev.copy_from_slice(&u.x);
        ws.v_prev.copy_from_slice(&u.y);
        if cfg.solve_z_momentum {
            ws.w_prev.copy_from_slice(&u.z);
        }

        let u_solve_params = SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 0.05,
            abs_tol: 1e-14,
            max_iters: 200,
        };
        let p_solve_params = SolveParams {
            precond: ws.pressure_precond,
            rel_tol: 0.01,
            abs_tol: 1e-14,
            max_iters: 500,
        };
        let t_solve_params = SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 0.05,
            abs_tol: 1e-14,
            max_iters: 300,
        };

        // 2. Momentum predictor: u*
        if need_grad {
            ws.wls_u.compute_with_mode(
                mesh,
                &ws.u_prev,
                |pid| scalar_fixed(&ws.u_bcs, pid),
                &mut ws.grad_u_x,
                &mut ws.grad_u_y,
                &mut ws.grad_u_z,
                use_par,
            );
            if let Some(lim) = limiter {
                ws.lim_ws.compute(
                    mesh,
                    lim,
                    &ws.u_prev,
                    &ws.grad_u_x,
                    &ws.grad_u_y,
                    &ws.grad_u_z,
                    |pid| scalar_fixed(&ws.u_bcs, pid),
                );
            }
        }
        for c in 0..nc {
            let buoy_x = cfg.boussinesq.map_or(0.0, |b| {
                -cfg.rho * b.beta * (t.values[c] - b.t_ref) * b.gravity[0]
            });
            ws.src_buf[c] = -ws.grad_p_x[c] + buoy_x;
        }
        let psi_u = limiter.map(|_| ws.lim_ws.psi.as_slice());
        assemble_scalar_transport_with_limiter(
            mesh,
            &ws.metrics,
            mass_flux,
            cfg.mu,
            cfg.convection_scheme,
            &ws.u_prev,
            &ws.grad_u_x,
            &ws.grad_u_y,
            &ws.grad_u_z,
            psi_u,
            &ws.u_bcs,
            Some(&ws.src_buf),
            &mut ws.u_mat,
        );
        ws.u_mat
            .apply_implicit_relaxation(&ws.u_prev, cfg.urf_u, Some(&mut ws.unrelaxed_diag_u));
        let res_u = ws
            .u_mat
            .fvm_scaled_residual(owners, neighbors, &ws.u_prev, &mut ws.res_buf);
        let _ = ws
            .lin_ws
            .solve_bicgstab(&ws.u_mat, owners, neighbors, &mut u.x, u_solve_params);

        for c in 0..nc {
            let ap = ws.u_mat.diag[c];
            if !ap.is_finite() || ap <= 0.0 {
                return SimpleStepMetrics {
                    res_u,
                    res_v: f64::NAN,
                    res_w: 0.0,
                    res_p: f64::NAN,
                    res_t: 0.0,
                    mass_imbalance: f64::INFINITY,
                    max_cell_mass_residual: f64::INFINITY,
                    numerical_failure: true,
                };
            }
            ws.d_cell[c] = mesh.cell_volumes[c] / ap;
        }

        // 3. Momentum predictor: v*
        if need_grad {
            ws.wls_v.compute_with_mode(
                mesh,
                &ws.v_prev,
                |pid| scalar_fixed(&ws.v_bcs, pid),
                &mut ws.grad_v_x,
                &mut ws.grad_v_y,
                &mut ws.grad_v_z,
                use_par,
            );
            if let Some(lim) = limiter {
                ws.lim_ws.compute(
                    mesh,
                    lim,
                    &ws.v_prev,
                    &ws.grad_v_x,
                    &ws.grad_v_y,
                    &ws.grad_v_z,
                    |pid| scalar_fixed(&ws.v_bcs, pid),
                );
            }
        }
        for c in 0..nc {
            let buoy_y = cfg.boussinesq.map_or(0.0, |b| {
                -cfg.rho * b.beta * (t.values[c] - b.t_ref) * b.gravity[1]
            });
            ws.src_buf[c] = -ws.grad_p_y[c] + buoy_y;
        }
        let psi_v = limiter.map(|_| ws.lim_ws.psi.as_slice());
        assemble_scalar_transport_with_limiter(
            mesh,
            &ws.metrics,
            mass_flux,
            cfg.mu,
            cfg.convection_scheme,
            &ws.v_prev,
            &ws.grad_v_x,
            &ws.grad_v_y,
            &ws.grad_v_z,
            psi_v,
            &ws.v_bcs,
            Some(&ws.src_buf),
            &mut ws.u_mat,
        );
        // Cylindrical hoop stress term in radial momentum: +mu * V_P / r_P^2 (strictly positive).
        if let Some(axi) = &mesh.axisym {
            for c in 0..nc {
                let r_p = axi.cell_r[c].max(1e-12);
                ws.u_mat.diag[c] += cfg.mu * mesh.cell_volumes[c] / (r_p * r_p);
            }
        }
        ws.u_mat
            .apply_implicit_relaxation(&ws.v_prev, cfg.urf_u, None);
        let res_v = ws
            .u_mat
            .fvm_scaled_residual(owners, neighbors, &ws.v_prev, &mut ws.res_buf);
        let _ = ws
            .lin_ws
            .solve_bicgstab(&ws.u_mat, owners, neighbors, &mut u.y, u_solve_params);

        // Optional 3D w* momentum predictor
        let mut res_w = 0.0_f64;
        if cfg.solve_z_momentum {
            if need_grad {
                ws.wls_w.compute_with_mode(
                    mesh,
                    &ws.w_prev,
                    |pid| scalar_fixed(&ws.w_bcs, pid),
                    &mut ws.grad_v_x,
                    &mut ws.grad_v_y,
                    &mut ws.grad_v_z,
                    use_par,
                );
                if let Some(lim) = limiter {
                    ws.lim_ws.compute(
                        mesh,
                        lim,
                        &ws.w_prev,
                        &ws.grad_v_x,
                        &ws.grad_v_y,
                        &ws.grad_v_z,
                        |pid| scalar_fixed(&ws.w_bcs, pid),
                    );
                }
            }
            for c in 0..nc {
                let buoy_z = cfg.boussinesq.map_or(0.0, |b| {
                    -cfg.rho * b.beta * (t.values[c] - b.t_ref) * b.gravity[2]
                });
                ws.src_buf[c] = -ws.grad_p_z[c] + buoy_z;
            }
            let psi_w = limiter.map(|_| ws.lim_ws.psi.as_slice());
            assemble_scalar_transport_with_limiter(
                mesh,
                &ws.metrics,
                mass_flux,
                cfg.mu,
                cfg.convection_scheme,
                &ws.w_prev,
                &ws.grad_v_x,
                &ws.grad_v_y,
                &ws.grad_v_z,
                psi_w,
                &ws.w_bcs,
                Some(&ws.src_buf),
                &mut ws.u_mat,
            );
            ws.u_mat
                .apply_implicit_relaxation(&ws.w_prev, cfg.urf_u, None);
            res_w = ws
                .u_mat
                .fvm_scaled_residual(owners, neighbors, &ws.w_prev, &mut ws.res_buf);
            let _ =
                ws.lin_ws
                    .solve_bicgstab(&ws.u_mat, owners, neighbors, &mut u.z, u_solve_params);
        }

        // 4. Rhie–Chow face mass fluxes m_dot*
        compute_rhie_chow_flux(
            mesh,
            &ws.metrics,
            cfg.rho,
            u,
            &p.values,
            &ws.grad_p_x,
            &ws.grad_p_y,
            &ws.grad_p_z,
            &ws.d_cell,
            &bcs.velocity,
            mass_flux,
        );

        // 5. Pressure correction equation (SPD PCG + optional non-orthogonal deferred correction)
        assemble_pressure_correction(
            mesh,
            &ws.metrics,
            cfg.rho,
            &ws.d_cell,
            mass_flux,
            &bcs.pressure,
            ws.has_fixed_p,
            &mut ws.p_mat,
        );

        let mut cont_l1 = 0.0_f64;
        for &val in &ws.p_mat.rhs {
            cont_l1 += val.abs();
        }
        let base = *ws.init_p_norm.get_or_insert_with(|| cont_l1.max(1e-30));
        let res_p = if base > 1e-30 {
            cont_l1 / base
        } else {
            cont_l1
        };

        ws.p_prime.fill(0.0);
        let p_sum1_iters = solve_pressure_linear(ws, owners, neighbors, p_solve_params);
        ws.total_p_iters += p_sum1_iters;

        if ws.has_non_ortho {
            ws.wls_p.compute_with_mode(
                mesh,
                &ws.p_prime,
                |pid| match bcs.pressure.get(pid).copied() {
                    Some(PressureBc::FixedValue(_)) => Some(0.0),
                    _ => None,
                },
                &mut ws.grad_pp_x,
                &mut ws.grad_pp_y,
                &mut ws.grad_pp_z,
                use_par,
            );
            assemble_pressure_correction(
                mesh,
                &ws.metrics,
                cfg.rho,
                &ws.d_cell,
                mass_flux,
                &bcs.pressure,
                ws.has_fixed_p,
                &mut ws.p_mat,
            );
            for f in 0..ni {
                let p_id = owners[f];
                let n_id = neighbors[f];
                let w = mesh.weights[f];
                let omw = 1.0 - w;
                let df = w * ws.d_cell[p_id] + omw * ws.d_cell[n_id];
                let gpx = w * ws.grad_pp_x[p_id] + omw * ws.grad_pp_x[n_id];
                let gpy = w * ws.grad_pp_y[p_id] + omw * ws.grad_pp_y[n_id];
                let gpz = w * ws.grad_pp_z[p_id] + omw * ws.grad_pp_z[n_id];
                let non_ortho = cfg.rho
                    * df
                    * (gpx * ws.metrics.tf_x[f]
                        + gpy * ws.metrics.tf_y[f]
                        + gpz * ws.metrics.tf_z[f]);
                ws.p_mat.rhs[p_id] += non_ortho;
                ws.p_mat.rhs[n_id] -= non_ortho;
            }
            if !ws.has_fixed_p {
                ws.p_mat.pin_cell_symmetric(owners, neighbors, 0, 0.0);
            }
            let p_sum2_iters = solve_pressure_linear(ws, owners, neighbors, p_solve_params);
            ws.total_p_iters += p_sum2_iters;
        }

        // 6. Correct mass fluxes, pressure, and cell-center velocities
        correct_mass_flux(
            mesh,
            &ws.metrics,
            cfg.rho,
            &ws.d_cell,
            &ws.p_prime,
            &bcs.pressure,
            mass_flux,
        );

        if let Some(axi) = &mesh.axisym {
            compute_axisym_pressure_gradient(
                mesh,
                axi,
                &ws.p_prime,
                &bcs.pressure,
                true,
                &mut ws.grad_pp_x,
                &mut ws.grad_pp_y,
                &mut ws.grad_pp_z,
            );
        } else {
            ws.wls_p.compute_with_mode(
                mesh,
                &ws.p_prime,
                |pid| match bcs.pressure.get(pid).copied() {
                    Some(PressureBc::FixedValue(_)) => Some(0.0),
                    _ => None,
                },
                &mut ws.grad_pp_x,
                &mut ws.grad_pp_y,
                &mut ws.grad_pp_z,
                use_par,
            );
        }

        for c in 0..nc {
            u.x[c] -= ws.d_cell[c] * ws.grad_pp_x[c];
            u.y[c] -= ws.d_cell[c] * ws.grad_pp_y[c];
            if cfg.solve_z_momentum {
                u.z[c] -= ws.d_cell[c] * ws.grad_pp_z[c];
            }
            p.values[c] += cfg.urf_p * ws.p_prime[c];
        }
        if !ws.has_fixed_p {
            let p_ref = p.values[0];
            for val in &mut p.values {
                *val -= p_ref;
            }
        }

        // 7. Energy equation (if enabled)
        let mut res_t = 0.0_f64;
        if solve_energy {
            ws.t_prev.copy_from_slice(&t.values);
            if need_grad {
                ws.wls_t.compute_with_mode(
                    mesh,
                    &ws.t_prev,
                    |pid| scalar_fixed(&ws.t_bcs, pid),
                    &mut ws.grad_t_x,
                    &mut ws.grad_t_y,
                    &mut ws.grad_t_z,
                    use_par,
                );
                if let Some(lim) = limiter {
                    ws.lim_ws.compute(
                        mesh,
                        lim,
                        &ws.t_prev,
                        &ws.grad_t_x,
                        &ws.grad_t_y,
                        &ws.grad_t_z,
                        |pid| scalar_fixed(&ws.t_bcs, pid),
                    );
                }
            }
            let psi_t = limiter.map(|_| ws.lim_ws.psi.as_slice());
            assemble_scalar_transport_with_limiter(
                mesh,
                &ws.metrics,
                mass_flux,
                alpha_thermal,
                cfg.convection_scheme,
                &ws.t_prev,
                &ws.grad_t_x,
                &ws.grad_t_y,
                &ws.grad_t_z,
                psi_t,
                &ws.t_bcs,
                None,
                &mut ws.t_mat,
            );
            ws.t_mat
                .apply_implicit_relaxation(&ws.t_prev, cfg.urf_t, None);
            res_t = ws
                .t_mat
                .fvm_scaled_residual(owners, neighbors, &ws.t_prev, &mut ws.res_buf);
            let _ = ws.lin_ws.solve_bicgstab(
                &ws.t_mat,
                owners,
                neighbors,
                &mut t.values,
                t_solve_params,
            );
        }

        let (mass_imbalance, max_cell_mass_residual) =
            compute_mass_imbalance(mesh, mass_flux, &mut ws.cell_div, ws.has_fixed_p);

        SimpleStepMetrics {
            res_u,
            res_v,
            res_w,
            res_p,
            res_t,
            mass_imbalance,
            max_cell_mass_residual,
            numerical_failure: false,
        }
    }

    /// Solve the coupled steady Navier–Stokes (and optional Boussinesq energy) system on `mesh`.
    pub fn solve(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SimpleConfig,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(FlowSolution, SolveReport), CoreError> {
        let (sol, rep, _p_iters) = Self::solve_with_precond(
            mesh,
            bcs,
            cfg,
            Preconditioner::SymmetricGaussSeidel,
            case_name,
            case_sha256,
        )?;
        Ok((sol, rep))
    }

    /// Solve with an explicit pressure-correction preconditioner (`Jacobi`, `SGS`, or `Amg`),
    /// returning `(solution, report, total_inner_pcg_iters)`.
    pub fn solve_with_precond(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SimpleConfig,
        p_precond: Preconditioner,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(FlowSolution, SolveReport, usize), CoreError> {
        let (sol, rep, p_iters, _backend) = Self::solve_with_options(
            mesh,
            bcs,
            cfg,
            p_precond,
            BackendOptions {
                backend: ComputeBackend::Cpu,
                gpu_first: false,
                max_threads: None,
            },
            None,
            None,
            case_name,
            case_sha256,
        )?;
        Ok((sol, rep, p_iters))
    }

    /// Solve with explicit preconditioner, backend selection (`Auto`/`Cpu`/`Gpu`, `gpu_first`),
    /// optional cancellation flag, and optional live progress callback.
    ///
    /// Returns `(solution, report, total_inner_pcg_iters, backend_used_label)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_options(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SimpleConfig,
        p_precond: Preconditioner,
        backend_opts: BackendOptions,
        cancel: Option<&AtomicBool>,
        on_progress: Option<&mut dyn FnMut(SolveProgress)>,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(FlowSolution, SolveReport, usize, String), CoreError> {
        let profile = if backend_opts.gpu_first {
            ok_linalg::PowerProfile::Performance
        } else {
            ok_linalg::PowerProfile::Balanced
        };
        Self::solve_with_profile(
            mesh,
            bcs,
            cfg,
            p_precond,
            backend_opts,
            profile,
            cancel,
            on_progress,
            case_name,
            case_sha256,
        )
    }

    /// Solve with an explicit [`ok_linalg::PowerProfile`] routed via [`ok_linalg::ComputeGovernor`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_profile(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SimpleConfig,
        p_precond: Preconditioner,
        backend_opts: BackendOptions,
        profile: ok_linalg::PowerProfile,
        cancel: Option<&AtomicBool>,
        mut on_progress: Option<&mut dyn FnMut(SolveProgress)>,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(FlowSolution, SolveReport, usize, String), CoreError> {
        if cfg.rho <= 0.0 || cfg.mu <= 0.0 || cfg.cp <= 0.0 || cfg.k <= 0.0 {
            return Err(CoreError::Validation(
                "SimpleConfig fluid properties must be strictly positive".to_owned(),
            ));
        }
        if cfg.urf_u <= 0.0 || cfg.urf_u > 1.0 || cfg.urf_p <= 0.0 || cfg.urf_p > 1.0 {
            return Err(CoreError::Validation(
                "SimpleConfig urf_u and urf_p must lie in (0, 1]".to_owned(),
            ));
        }

        let solve_energy = cfg.solve_energy || cfg.boussinesq.is_some();
        let mut ws = SimpleWorkspace::new(mesh, bcs);
        ws.scale_thermal_flux_by_cp(bcs, cfg.cp);
        ws.set_pressure_precond(p_precond);
        ws.configure_backend_with_profile(backend_opts, profile, mesh.n_cells);
        let (mut u, mut p, mut t, mut mass_flux) = Self::init_fields(mesh, bcs, cfg);

        let mut last = SimpleStepMetrics {
            res_u: 1.0,
            res_v: 1.0,
            res_w: 0.0,
            res_p: 1.0,
            res_t: 0.0,
            mass_imbalance: f64::INFINITY,
            max_cell_mass_residual: f64::INFINITY,
            numerical_failure: false,
        };
        let mut converged = false;
        let mut iters_done = 0_usize;
        let mut termination = TerminationReason::MaxIterationsReached;

        // --- OUTER SIMPLE LOOP (ZERO HEAP ALLOCATIONS FOR CPU SGS; GPU-RESIDENT REUSE) ---
        for iter in 1..=cfg.max_iterations {
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    termination = TerminationReason::MaxIterationsReached;
                    break;
                }
            }
            iters_done = iter;
            if ws.gpu_state.is_none()
                && matches!(ws.pressure_precond, Preconditioner::Amg)
                && iter > 1
                && iter % 25 == 0
            {
                ws.refresh_pressure_amg(mesh);
            }
            last = Self::step(
                mesh,
                bcs,
                cfg,
                &mut ws,
                &mut u,
                &mut p,
                &mut t,
                &mut mass_flux,
            );

            if last.numerical_failure {
                termination = TerminationReason::NumericalFailure;
                break;
            }

            let max_res = last
                .res_u
                .max(last.res_v)
                .max(last.res_w)
                .max(last.res_p)
                .max(last.res_t);
            if !max_res.is_finite()
                || u.x.iter().any(|v| !v.is_finite())
                || u.y.iter().any(|v| !v.is_finite())
                || p.values.iter().any(|v| !v.is_finite())
                || (solve_energy && t.values.iter().any(|v| !v.is_finite()))
            {
                termination = TerminationReason::NumericalFailure;
                break;
            }
            if max_res > 1e8 {
                termination = TerminationReason::Diverged;
                break;
            }

            if let Some(cb) = on_progress.as_deref_mut() {
                cb(SolveProgress {
                    iter,
                    res_u: last.res_u,
                    res_v: last.res_v,
                    res_w: last.res_w,
                    res_p: last.res_p,
                    res_t: last.res_t,
                    mass_imbalance: last.mass_imbalance,
                });
            }

            if let Some(every) = cfg.log_every {
                if iter == 1 || iter % every == 0 {
                    println!(
                        "iter={iter:5} res_u={:.3e} res_v={:.3e} res_p={:.3e} res_t={:.3e} mass_imb={:.3e}",
                        last.res_u, last.res_v, last.res_p, last.res_t, last.mass_imbalance
                    );
                }
            }

            if iter >= 10
                && max_res <= cfg.residual_tolerance
                && last.mass_imbalance <= cfg.residual_tolerance.max(1e-6)
            {
                converged = true;
                termination = TerminationReason::Converged;
                break;
            }
        }

        let overall_status = match termination {
            TerminationReason::Converged => RunStatus::Pass,
            TerminationReason::MaxIterationsReached => RunStatus::Partial,
            _ => RunStatus::Failed,
        };

        let backend_used = ws.backend_label().to_owned();
        let verdict = RunVerdict {
            case_name: case_name.to_owned(),
            case_sha256: case_sha256.to_owned(),
            schema_version: ok_core::SCHEMA_VERSION.to_owned(),
            overall_status,
            termination,
            verification: VerificationStatus::Unproven,
            validation: ValidationStatus::Unproven,
            notes: vec![format!(
                "SIMPLE finished in {iters_done} iters [{backend_used}] (res_u={:.3e}, res_v={:.3e}, res_p={:.3e}, res_t={:.3e}, mass_imb={:.3e}).",
                last.res_u, last.res_v, last.res_p, last.res_t, last.mass_imbalance
            )],
        };

        Ok((
            FlowSolution {
                velocity: u,
                pressure: p,
                temperature: solve_energy.then_some(t),
                mass_flux,
            },
            SolveReport {
                iterations: iters_done,
                converged,
                termination,
                res_u: last.res_u,
                res_v: last.res_v,
                res_w: last.res_w,
                res_p: last.res_p,
                res_t: last.res_t,
                mass_imbalance: last.mass_imbalance,
                max_cell_mass_residual: last.max_cell_mass_residual,
                verdict,
            },
            ws.total_p_iters(),
            backend_used,
        ))
    }

    /// Compute exact conservative patch heat transfer `Q` (`W`, positive into fluid)
    /// for an isothermal boundary patch.
    #[must_use]
    pub fn patch_heat_flux(
        mesh: &Mesh,
        patch_name: &str,
        k_cond: f64,
        wall_temp: f64,
        temperature: &ScalarField,
    ) -> Option<f64> {
        let patch = mesh.patches.iter().find(|p| p.name == patch_name)?;
        let mut q_total = 0.0_f64;
        for f in patch.start..patch.end {
            let p_id = mesh.owner[f];
            let area = mesh.face_area_mag[f];
            let inv_a = 1.0 / area.max(1e-30);
            let nx = mesh.face_areas_x[f] * inv_a;
            let ny = mesh.face_areas_y[f] * inv_a;
            let nz = mesh.face_areas_z[f] * inv_a;
            let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[p_id]) * nx
                + (mesh.face_centers_y[f] - mesh.cell_centers_y[p_id]) * ny
                + (mesh.face_centers_z[f] - mesh.cell_centers_z[p_id]) * nz)
                .abs()
                .max(1e-30);
            q_total += k_cond * area * (wall_temp - temperature.values[p_id]) / dn;
        }
        Some(q_total)
    }

    /// Build [`SimpleConfig`] and [`BoundarySet`] from a validated [`CaseSpec`] and [`Mesh`].
    pub fn from_case_spec(
        spec: &CaseSpec,
        mesh: &Mesh,
    ) -> Result<(SimpleConfig, BoundarySet), CoreError> {
        let mut vel_bcs = Vec::with_capacity(mesh.patches.len());
        let mut p_bcs = Vec::with_capacity(mesh.patches.len());
        let mut t_bcs = Vec::with_capacity(mesh.patches.len());
        let mut t_init_sum = 0.0_f64;
        let mut t_init_cnt = 0_usize;
        let mut vel_init = [0.0_f64; 3];
        let mut has_inlet_vel = false;

        for patch in &mesh.patches {
            let matched = spec
                .boundaries
                .iter()
                .find(|bc| bc.patch_name == patch.name);
            if let Some(bc) = matched {
                match &bc.kind {
                    ok_core::BoundaryKind::VelocityInlet {
                        velocity_m_s,
                        temperature_k,
                    } => {
                        vel_bcs.push(VelocityBc::Fixed(*velocity_m_s));
                        p_bcs.push(PressureBc::ZeroGradient);
                        if !has_inlet_vel {
                            vel_init = *velocity_m_s;
                            has_inlet_vel = true;
                        }
                        if let Some(tv) = temperature_k {
                            t_bcs.push(ok_fvm::ThermalBc::FixedTemperature(*tv));
                            t_init_sum += *tv;
                            t_init_cnt += 1;
                        } else {
                            t_bcs.push(ok_fvm::ThermalBc::Adiabatic);
                        }
                    }
                    ok_core::BoundaryKind::PressureOutlet {
                        gauge_pressure_pa,
                        temperature_k,
                    } => {
                        vel_bcs.push(VelocityBc::ZeroGradient);
                        p_bcs.push(PressureBc::FixedValue(*gauge_pressure_pa));
                        if let Some(tv) = temperature_k {
                            t_bcs.push(ok_fvm::ThermalBc::FixedTemperature(*tv));
                        } else {
                            t_bcs.push(ok_fvm::ThermalBc::Adiabatic);
                        }
                    }
                    ok_core::BoundaryKind::NoSlipWall {
                        velocity_m_s,
                        temperature_k,
                        heat_flux_w_m2,
                    } => {
                        vel_bcs.push(VelocityBc::Fixed(velocity_m_s.unwrap_or([0.0, 0.0, 0.0])));
                        p_bcs.push(PressureBc::ZeroGradient);
                        if let Some(tv) = temperature_k {
                            t_bcs.push(ok_fvm::ThermalBc::FixedTemperature(*tv));
                            t_init_sum += *tv;
                            t_init_cnt += 1;
                        } else if let Some(q) = heat_flux_w_m2 {
                            t_bcs.push(ok_fvm::ThermalBc::FixedHeatFlux(*q));
                        } else {
                            t_bcs.push(ok_fvm::ThermalBc::Adiabatic);
                        }
                    }
                    ok_core::BoundaryKind::Symmetry => {
                        vel_bcs.push(VelocityBc::Symmetry);
                        p_bcs.push(PressureBc::ZeroGradient);
                        t_bcs.push(ok_fvm::ThermalBc::Adiabatic);
                    }
                }
            } else if patch.name == "front_and_back" || patch.name == "front_back" {
                vel_bcs.push(VelocityBc::Symmetry);
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(ok_fvm::ThermalBc::Adiabatic);
            } else {
                return Err(CoreError::Validation(format!(
                    "mesh patch '{}' has no boundary condition in case '{}'",
                    patch.name, spec.case_name
                )));
            }
        }

        let solve_energy = matches!(spec.flow_regime, FlowRegime::ThermalBoussinesq);
        let boussinesq = if solve_energy {
            Some(BoussinesqConfig {
                gravity: spec.solver.gravity_m_s2.unwrap_or([0.0, -9.81, 0.0]),
                beta: spec.solver.thermal_expansion_1_k.ok_or_else(|| {
                    CoreError::Validation(
                        "ThermalBoussinesq requires solver.thermal_expansion_1_k".to_owned(),
                    )
                })?,
                t_ref: spec.solver.reference_temperature_k.ok_or_else(|| {
                    CoreError::Validation(
                        "ThermalBoussinesq requires solver.reference_temperature_k".to_owned(),
                    )
                })?,
            })
        } else {
            None
        };

        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &zc in &mesh.cell_centers_z {
            z_min = z_min.min(zc);
            z_max = z_max.max(zc);
        }
        let solve_z = (z_max - z_min) > 1e-12;

        let t_init = if t_init_cnt > 0 {
            t_init_sum / t_init_cnt as f64
        } else {
            293.15
        };

        let cfg = SimpleConfig {
            rho: spec.fluid.density_kg_m3,
            mu: spec.fluid.dynamic_viscosity_pa_s,
            cp: spec.fluid.specific_heat_j_kg_k,
            k: spec.fluid.thermal_conductivity_w_m_k,
            max_iterations: spec.solver.max_iterations as usize,
            residual_tolerance: spec.solver.residual_tolerance,
            urf_u: spec.solver.velocity_urf,
            urf_p: spec.solver.pressure_urf,
            urf_t: spec.solver.energy_urf.unwrap_or(0.9),
            convection_scheme: ConvectionScheme::CentralDeferred(1.0),
            solve_energy,
            boussinesq,
            solve_z_momentum: solve_z,
            initial_velocity: vel_init,
            initial_pressure: 0.0,
            initial_temperature: t_init,
            log_every: None,
        };

        Ok((
            cfg,
            BoundarySet {
                velocity: vel_bcs,
                pressure: p_bcs,
                thermal: t_bcs,
            },
        ))
    }
}

fn scalar_fixed(bcs: &[ScalarBoundaryCondition], pid: usize) -> Option<f64> {
    match bcs.get(pid).copied() {
        Some(ScalarBoundaryCondition::FixedValue(v)) => Some(v),
        _ => None,
    }
}

fn solve_pressure_linear(
    ws: &mut SimpleWorkspace,
    owners: &[usize],
    neighbors: &[usize],
    params: SolveParams,
) -> usize {
    #[cfg(feature = "gpu")]
    if let Some(gpu) = ws.gpu_state.as_mut() {
        if !gpu.failed {
            if let Some(csr) = gpu.csr.as_mut() {
                csr.update_from_ldu(&ws.p_mat);
            } else {
                gpu.csr = Some(CsrMatrix::from_ldu(&ws.p_mat, owners, neighbors));
            }
            let csr_ref = gpu.csr.as_ref().expect("csr initialized");
            if gpu.resident.is_none() {
                match gpu.ctx.create_resident(
                    csr_ref,
                    ok_linalg::gpu::SAFE_VRAM_BUDGET_BYTES,
                    false,
                ) {
                    Ok(res) => {
                        gpu.resident = Some(res);
                    }
                    Err(err) => {
                        gpu.failed = true;
                        ws.pressure_precond = Preconditioner::Amg;
                        ws.backend_label = format!("CPU (f64, Amg) — fallback ({err})");
                    }
                }
            }
            if let Some(res) = gpu.resident.as_mut() {
                let res_cfg = ok_linalg::gpu::ResidentSolveConfig {
                    rel_tol: params.rel_tol,
                    max_outer: 4,
                    inner_rel_tol: (params.rel_tol * 0.5).max(1e-4) as f32,
                    max_inner_iters: params.max_iters.max(256),
                    chunk_size: ok_linalg::gpu::DEFAULT_CHUNK_SIZE,
                    vram_budget_bytes: ok_linalg::gpu::SAFE_VRAM_BUDGET_BYTES,
                };
                let fallback_reason = match res.update_values(csr_ref) {
                    Ok(_up_ms) => match res.solve_pcg_resident(
                        csr_ref,
                        &ws.p_mat.rhs,
                        &mut ws.p_prime,
                        res_cfg,
                    ) {
                        Ok(rep)
                            if rep.converged
                                && rep.final_rel_res_f64.is_finite()
                                && ws.p_prime.iter().all(|v| v.is_finite()) =>
                        {
                            ws.backend_label.clone_from(&gpu.label);
                            return rep.inner_iters_total;
                        }
                        Ok(rep) => format!(
                            "GPU PCG non-convergent/NaN (rel_res={:.3e})",
                            rep.final_rel_res_f64
                        ),
                        Err(e) => format!("GPU PCG dispatch error: {e}"),
                    },
                    Err(e) => format!("GPU VRAM upload error: {e}"),
                };
                // Runtime adaptive fallback: disable faulty GPU path and finish cleanly on CPU f64 AMG.
                gpu.failed = true;
                gpu.resident = None;
                ws.pressure_precond = Preconditioner::Amg;
                ws.backend_label =
                    format!("CPU (f64, Amg) — runtime adaptive fallback ({fallback_reason})");
                ws.p_prime.fill(0.0);
                let amg_params = SolveParams {
                    precond: Preconditioner::Amg,
                    ..params
                };
                let cpu_sum =
                    ws.lin_ws
                        .solve_pcg(&ws.p_mat, owners, neighbors, &mut ws.p_prime, amg_params);
                return cpu_sum.iterations;
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = &ws.gpu_state;

    let cpu_params = SolveParams {
        precond: ws.pressure_precond,
        ..params
    };
    ws.lin_ws
        .solve_pcg(&ws.p_mat, owners, neighbors, &mut ws.p_prime, cpu_params)
        .iterations
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_axisym_pressure_gradient(
    mesh: &Mesh,
    axi: &ok_mesh::AxisymMeta,
    p: &[f64],
    p_bcs: &[PressureBc],
    is_p_prime: bool,
    gx: &mut [f64],
    gr: &mut [f64],
    gz: &mut [f64],
) {
    // Exact gauge-shifted wedge Gauss integral:
    //   grad_x(p)_P = (sum_f (p_f - p_P) * S_{f,x}) / V_P
    //   grad_r(p)_P = (sum_f (p_f - p_P) * S_{f,r}) / V_P
    // Because `sum_f S_{f,x} == 0` and `sum_f S_{f,r} == A_2d_P`, subtracting `p_P` per face
    // cancels catastrophic floating-point error at large uniform pressures (e.g. 101325 Pa).
    gx.fill(0.0);
    gr.fill(0.0);
    gz.fill(0.0);
    let ni = mesh.n_internal_faces;
    for f in 0..ni {
        let p_id = mesh.owner[f];
        let n_id = mesh.neighbor[f];
        let w = mesh.weights[f];
        let pf = w * p[p_id] + (1.0 - w) * p[n_id];
        let sx = mesh.face_areas_x[f];
        let sr = mesh.face_areas_y[f];
        let dp_p = pf - p[p_id];
        let dp_n = pf - p[n_id];
        gx[p_id] += dp_p * sx;
        gr[p_id] += dp_p * sr;
        gx[n_id] -= dp_n * sx;
        gr[n_id] -= dp_n * sr;
    }
    for (pid, patch) in mesh.patches.iter().enumerate() {
        let fixed_val = match p_bcs.get(pid).copied() {
            Some(PressureBc::FixedValue(v)) => {
                if is_p_prime {
                    Some(0.0)
                } else {
                    Some(v)
                }
            }
            _ => None,
        };
        for f in patch.start..patch.end {
            if axi.is_empty_face[f] || axi.is_axis_face[f] {
                continue;
            }
            let p_id = mesh.owner[f];
            let pf = fixed_val.unwrap_or(p[p_id]);
            let dp = pf - p[p_id];
            gx[p_id] += dp * mesh.face_areas_x[f];
            gr[p_id] += dp * mesh.face_areas_y[f];
        }
    }
    for c in 0..mesh.n_cells {
        let inv_v = 1.0 / mesh.cell_volumes[c];
        gx[c] *= inv_v;
        gr[c] *= inv_v;
    }
}

pub(crate) fn compute_mass_imbalance(
    mesh: &Mesh,
    mass_flux: &[f64],
    cell_div: &mut [f64],
    has_fixed_p: bool,
) -> (f64, f64) {
    cell_div.fill(0.0);
    let ni = mesh.n_internal_faces;
    let mut internal_flux_sum = 0.0_f64;

    for f in 0..ni {
        let m = mass_flux[f];
        cell_div[mesh.owner[f]] += m;
        cell_div[mesh.neighbor[f]] -= m;
        internal_flux_sum += m.abs();
    }

    let mut inflow = 0.0_f64;
    let mut outflow = 0.0_f64;
    for f in ni..mesh.n_faces() {
        let m = mass_flux[f];
        cell_div[mesh.owner[f]] += m;
        if m < 0.0 {
            inflow -= m;
        } else {
            outflow += m;
        }
    }

    let mut max_cell = 0.0_f64;
    let mut sum_cell = 0.0_f64;
    for &d in cell_div.iter() {
        let a = d.abs();
        sum_cell += a;
        if a > max_cell {
            max_cell = a;
        }
    }

    let rel_imb = if has_fixed_p && inflow > 1e-30 {
        (inflow - outflow).abs() / inflow
    } else if internal_flux_sum > 1e-30 {
        sum_cell / internal_flux_sum
    } else {
        sum_cell
    };
    (rel_imb, max_cell)
}
