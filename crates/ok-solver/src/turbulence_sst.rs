//! Clean-Room Menter, Kuntz & Langtry (2003) `k-omega` SST turbulence model
//! with `y+`-insensitive (all-`y+`) wall treatment and SIMPLE coupling.

use std::sync::atomic::{AtomicBool, Ordering};

use ok_core::{
    CoreError, RunStatus, RunVerdict, TerminationReason, ValidationStatus, VerificationStatus,
};
use ok_fvm::{
    assemble_pressure_correction, assemble_scalar_transport_var_gamma, compute_rhie_chow_flux,
    correct_mass_flux, BoundarySet, ConvectionScheme, FaceMetrics, LimiterWorkspace, PressureBc,
    ScalarBoundaryCondition, ScalarField, SlopeLimiter, VectorField, VelocityBc, WlsGradient,
    WLS_PARALLEL_THRESHOLD,
};
use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::{compute_wall_distances_bvh, Mesh};

use crate::{compute_mass_imbalance, transient::build_component_bcs, FlowSolution};

// Standard Menter, Kuntz & Langtry (2003) SST constants.
pub const BETA_STAR: f64 = 0.09;
pub const ALPHA_1: f64 = 5.0 / 9.0;
pub const BETA_1: f64 = 0.075;
pub const SIGMA_K1: f64 = 0.85;
pub const SIGMA_W1: f64 = 0.5;
pub const ALPHA_2: f64 = 0.44;
pub const BETA_2: f64 = 0.0828;
pub const SIGMA_K2: f64 = 1.0;
pub const SIGMA_W2: f64 = 0.856;
pub const A1: f64 = 0.31;
pub const KAPPA: f64 = 0.41;
pub const E_WALL: f64 = 9.8;
pub const PROD_LIMIT_FACTOR: f64 = 10.0;
pub const K_MIN: f64 = 1e-15;
pub const OMEGA_MIN: f64 = 1e-15;
const NUT_RATIO_MAX: f64 = 1e5;

/// Compute strain-rate magnitude `S = sqrt(2 S_ij S_ij)` from velocity gradient components.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn strain_rate_magnitude(
    ux: f64,
    uy: f64,
    uz: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    wx: f64,
    wy: f64,
    wz: f64,
) -> f64 {
    let s2 = 2.0 * (ux * ux + vy * vy + wz * wz)
        + (uy + vx) * (uy + vx)
        + (uz + wx) * (uz + wx)
        + (vz + wy) * (vz + wy);
    s2.max(0.0).sqrt()
}

/// Evaluate Menter (2003) blending functions `(F1, F2)` at a single cell.
#[must_use]
pub fn sst_blending_functions(
    rho: f64,
    nu: f64,
    k: f64,
    omega: f64,
    y_wall: f64,
    grad_k_dot_grad_w: f64,
) -> (f64, f64, f64) {
    let k_s = k.max(K_MIN);
    let w_s = omega.max(OMEGA_MIN);
    let y_s = y_wall.max(1e-12);
    let sqrt_k = k_s.sqrt();

    let cd_kw = (2.0 * rho * SIGMA_W2 * grad_k_dot_grad_w / w_s).max(1e-10);
    let t1 = sqrt_k / (BETA_STAR * w_s * y_s);
    let t2 = 500.0 * nu / (y_s * y_s * w_s);
    let t3 = 4.0 * rho * SIGMA_W2 * k_s / (cd_kw * y_s * y_s);
    let arg1 = t1.max(t2).min(t3).min(10.0);
    let f1 = (arg1 * arg1 * arg1 * arg1).tanh();

    let arg2 = (2.0 * t1).max(t2).min(10.0);
    let f2 = (arg2 * arg2).tanh();
    (f1, f2, cd_kw)
}

/// Evaluate eddy viscosity `nu_t = a1 * k / max(a1 * omega, S * F2)`.
#[must_use]
pub fn sst_eddy_viscosity(nu: f64, k: f64, omega: f64, strain_s: f64, f2: f64) -> f64 {
    let k_s = k.max(K_MIN);
    let w_s = omega.max(OMEGA_MIN);
    let denom = (A1 * w_s).max(strain_s * f2).max(1e-30);
    (A1 * k_s / denom).clamp(0.0, NUT_RATIO_MAX * nu)
}

/// Evaluate limited turbulence production `P_k = min(mu_t * S^2, 10 * beta* * rho * k * omega)`.
#[must_use]
pub fn sst_limited_production(rho: f64, mu_t: f64, k: f64, omega: f64, strain_s: f64) -> f64 {
    let p_raw = mu_t * strain_s * strain_s;
    let p_lim = PROD_LIMIT_FACTOR * BETA_STAR * rho * k.max(K_MIN) * omega.max(OMEGA_MIN);
    p_raw.min(p_lim).max(0.0)
}

/// All-`y+` blended wall-adjacent `omega_w = sqrt(omega_vis^2 + omega_log^2)`.
#[must_use]
pub fn sst_wall_omega(nu: f64, k: f64, y_wall: f64) -> f64 {
    let y_s = y_wall.max(1e-12);
    let w_vis = 6.0 * nu / (BETA_1 * y_s * y_s);
    let w_log = k.max(K_MIN).sqrt() / (BETA_STAR.powf(0.25) * KAPPA * y_s);
    (w_vis * w_vis + w_log * w_log).sqrt().max(OMEGA_MIN)
}

/// All-`y+` effective wall dynamic viscosity `mu_w` for smooth sublayer-to-log-law shear stress.
#[must_use]
pub fn sst_wall_effective_mu(rho: f64, mu: f64, k: f64, y_wall: f64) -> f64 {
    let y_s = y_wall.max(1e-12);
    let y_star = rho * BETA_STAR.powf(0.25) * k.max(K_MIN).sqrt() * y_s / mu;
    if y_star > 11.225 {
        let log_term = (E_WALL * y_star).ln().max(1e-6);
        mu * (y_star * KAPPA / log_term).max(1.0)
    } else {
        mu
    }
}

/// Configuration for the coupled RANS `k-omega` SST steady solver.
#[derive(Debug, Clone, PartialEq)]
pub struct SstConfig {
    /// Fluid density `rho` (`kg/m^3`).
    pub rho: f64,
    /// Molecular dynamic viscosity `mu` (`Pa·s`).
    pub mu: f64,
    /// Inlet / initial turbulent kinetic energy `k` (`m^2/s^2`).
    pub k_inlet: f64,
    /// Inlet / initial specific dissipation rate `omega` (`1/s`).
    pub omega_inlet: f64,
    /// Maximum outer iterations.
    pub max_iterations: usize,
    /// Convergence tolerance for momentum, continuity, `k`, and `omega`.
    pub residual_tolerance: f64,
    /// Velocity Patankar under-relaxation factor.
    pub urf_u: f64,
    /// Pressure correction explicit under-relaxation factor.
    pub urf_p: f64,
    /// Turbulence (`k`, `omega`) Patankar under-relaxation factor.
    pub urf_turb: f64,
    /// Initial uniform velocity `[u, v, w]`.
    pub initial_velocity: [f64; 3],
    /// Names of solid wall patches used for BVH wall distance and all-`y+` treatment.
    pub wall_patches: Vec<String>,
    /// Optional progress logging interval.
    pub log_every: Option<usize>,
}

/// Developed turbulent channel inlet velocity & turbulence profile (1/7-power-law by default,
/// normalized so cross-section mean velocity equals `u_bulk` identically).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DevelopedInletProfile {
    pub u_bulk: f64,
    pub y_min: f64,
    pub y_max: f64,
    /// Power-law exponent `n` (`u ~ eta^(1/n)`; `7.0` = classic turbulent channel flow).
    pub power_n: f64,
    /// Free-stream/core turbulence intensity fraction (e.g. `0.045`).
    pub ti: f64,
}

impl DevelopedInletProfile {
    /// Evaluate streamwise velocity `u(y)` strictly preserving exact mean `u_bulk`.
    #[must_use]
    pub fn velocity_at(&self, y: f64) -> f64 {
        let half_h = (0.5 * (self.y_max - self.y_min)).max(1e-12);
        let d_wall = (y - self.y_min).min(self.y_max - y).max(0.0);
        let eta = (d_wall / half_h).clamp(0.01, 1.0);
        let n = self.power_n.max(1.0);
        self.u_bulk * ((n + 1.0) / n) * eta.powf(1.0 / n)
    }

    /// Evaluate developed turbulent kinetic energy `k(y)` consistent with `u(y)` and `ti`.
    #[must_use]
    pub fn k_at(&self, y: f64) -> f64 {
        let u = self.velocity_at(y).max(0.05 * self.u_bulk);
        (1.5 * (self.ti * u).powi(2)).max(K_MIN)
    }

    /// Evaluate developed specific dissipation `omega(y)` using mixing length `l_m = min(kappa*y, 0.09*delta)`.
    #[must_use]
    pub fn omega_at(&self, y: f64) -> f64 {
        let half_h = (0.5 * (self.y_max - self.y_min)).max(1e-12);
        let d_wall = (y - self.y_min).min(self.y_max - y).max(0.02 * half_h);
        let l_mix = (KAPPA * d_wall).min(0.09 * half_h).max(1e-6);
        let k_val = self.k_at(y);
        (k_val.sqrt() / (BETA_STAR.powf(0.25) * l_mix)).max(OMEGA_MIN)
    }
}

/// Complete RANS `k-omega` SST flow solution.
#[derive(Debug, Clone)]
pub struct SstSolution {
    /// Mean flow velocity, pressure, and face mass fluxes.
    pub flow: FlowSolution,
    /// Turbulent kinetic energy `k` (`m^2/s^2`).
    pub k: ScalarField,
    /// Specific dissipation rate `omega` (`1/s`).
    pub omega: ScalarField,
    /// Eddy viscosity `mu_t` (`Pa·s`).
    pub mu_t: ScalarField,
    /// Exact BVH distance to nearest wall face (`m`).
    pub wall_distance: Vec<f64>,
}

/// Convergence and wall `y+` diagnostics from [`SstSolver::solve`].
#[derive(Debug, Clone)]
pub struct SstReport {
    /// Iterations completed.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
    /// Termination classification.
    pub termination: TerminationReason,
    /// Final scaled residuals.
    pub res_u: f64,
    pub res_v: f64,
    pub res_p: f64,
    pub res_k: f64,
    pub res_omega: f64,
    /// Global relative mass imbalance.
    pub mass_imbalance: f64,
    /// Minimum and maximum `y+` along solid wall boundary faces.
    pub y_plus_min: f64,
    pub y_plus_max: f64,
    /// Minimum values verifying positivity (`k > 0`, `omega > 0`, `mu_t >= 0`).
    pub k_min: f64,
    pub omega_min: f64,
    /// Honest provenance verdict (`validation` remains `Unproven` unless primary data is locked).
    pub verdict: RunVerdict,
}

/// Steady incompressible RANS `k-omega` SST solver coupled with SIMPLE and BVH wall distance.
pub struct SstSolver;

impl SstSolver {
    /// Solve steady 2D/3D incompressible flow using Menter (2003) `k-omega` SST
    /// (first-order upwind + SGS pressure preconditioner; preserved for Phase 4 compatibility).
    pub fn solve(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SstConfig,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(SstSolution, SstReport), CoreError> {
        Self::solve_with_options(
            mesh,
            bcs,
            cfg,
            ConvectionScheme::Upwind,
            ConvectionScheme::Upwind,
            Preconditioner::SymmetricGaussSeidel,
            case_name,
            case_sha256,
        )
    }

    /// Solve steady 2D/3D incompressible flow using Menter (2003) `k-omega` SST with
    /// selectable momentum convection scheme, turbulence (`k`/`omega`) convection scheme,
    /// and pressure-correction preconditioner (`Jacobi`, `SGS`, or `Amg`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn solve_with_options(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SstConfig,
        momentum_scheme: ConvectionScheme,
        turb_scheme: ConvectionScheme,
        p_precond: Preconditioner,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(SstSolution, SstReport), CoreError> {
        Self::solve_with_hooks(
            mesh,
            bcs,
            cfg,
            momentum_scheme,
            turb_scheme,
            p_precond,
            None,
            None,
            case_name,
            case_sha256,
        )
    }

    /// Solve steady `k-omega` SST with optional cancellation flag and live progress callback.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_hooks(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SstConfig,
        momentum_scheme: ConvectionScheme,
        turb_scheme: ConvectionScheme,
        p_precond: Preconditioner,
        cancel: Option<&AtomicBool>,
        on_progress: Option<&mut dyn FnMut(crate::SolveProgress)>,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(SstSolution, SstReport), CoreError> {
        Self::solve_core(
            mesh,
            bcs,
            cfg,
            momentum_scheme,
            turb_scheme,
            p_precond,
            None,
            cancel,
            on_progress,
            case_name,
            case_sha256,
        )
    }

    /// Solve steady `k-omega` SST using a per-face developed turbulent channel inlet profile
    /// (`u(y)`, `k(y)`, `omega(y)` on patch `"inlet"`), keeping all legacy `solve*` methods untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_inlet_profile(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SstConfig,
        momentum_scheme: ConvectionScheme,
        turb_scheme: ConvectionScheme,
        p_precond: Preconditioner,
        inlet_profile: DevelopedInletProfile,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(SstSolution, SstReport), CoreError> {
        Self::solve_core(
            mesh,
            bcs,
            cfg,
            momentum_scheme,
            turb_scheme,
            p_precond,
            Some(&inlet_profile),
            None,
            None,
            case_name,
            case_sha256,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn solve_core(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &SstConfig,
        momentum_scheme: ConvectionScheme,
        turb_scheme: ConvectionScheme,
        p_precond: Preconditioner,
        inlet_profile: Option<&DevelopedInletProfile>,
        cancel: Option<&AtomicBool>,
        mut on_progress: Option<&mut dyn FnMut(crate::SolveProgress)>,
        case_name: &str,
        case_sha256: &str,
    ) -> Result<(SstSolution, SstReport), CoreError> {
        if cfg.rho <= 0.0 || cfg.mu <= 0.0 || cfg.k_inlet <= 0.0 || cfg.omega_inlet <= 0.0 {
            return Err(CoreError::Validation(
                "SstConfig fluid and inlet turbulence parameters must be > 0".to_owned(),
            ));
        }

        let wall_refs: Vec<&str> = cfg.wall_patches.iter().map(String::as_str).collect();
        let wall_dist = compute_wall_distances_bvh(mesh, &wall_refs)?;

        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let nb = mesh.n_boundary_faces;
        let np = mesh.patches.len();
        let owners = &mesh.owner[..ni];
        let neighbors = &mesh.neighbor;
        let nu = cfg.mu / cfg.rho;
        let has_fixed_p = bcs.has_fixed_pressure();

        let metrics = FaceMetrics::from_mesh(mesh);
        let mut u_mat = LduMatrix::new(nc, ni);
        let mut p_mat = LduMatrix::new(nc, ni);
        let mut k_mat = LduMatrix::new(nc, ni);
        let mut w_mat = LduMatrix::new(nc, ni);
        let mut lin_ws = LinearSolverWorkspace::new(nc, owners, neighbors);

        let (vel_dx, vel_dy, _vel_dz, u_bcs, v_bcs, _w_bcs) = build_component_bcs(mesh, bcs);
        let p_dir: Vec<bool> = bcs
            .pressure
            .iter()
            .map(|b| matches!(b, PressureBc::FixedValue(_)))
            .collect();

        let mut is_wall_patch = vec![false; np];
        let mut is_wall_cell = vec![false; nc];
        let mut wall_cell_dist = vec![f64::INFINITY; nc];
        let mut k_bcs = Vec::with_capacity(np);
        let mut w_bcs = Vec::with_capacity(np);
        let mut k_dir = vec![false; np];
        let mut w_dir = vec![false; np];

        for (pid, patch) in mesh.patches.iter().enumerate() {
            if wall_refs.contains(&patch.name.as_str()) {
                is_wall_patch[pid] = true;
                k_bcs.push(ScalarBoundaryCondition::FixedValue(K_MIN));
                w_bcs.push(ScalarBoundaryCondition::ZeroGradient);
                k_dir[pid] = true;
                for bf in patch.start..patch.end {
                    let c = mesh.owner[bf];
                    is_wall_cell[c] = true;
                    let d = metrics.b_dist_n[bf - ni];
                    if d < wall_cell_dist[c] {
                        wall_cell_dist[c] = d;
                    }
                }
            } else if matches!(bcs.velocity[pid], VelocityBc::Fixed(_)) {
                k_bcs.push(ScalarBoundaryCondition::FixedValue(cfg.k_inlet));
                w_bcs.push(ScalarBoundaryCondition::FixedValue(cfg.omega_inlet));
                k_dir[pid] = true;
                w_dir[pid] = true;
            } else {
                k_bcs.push(ScalarBoundaryCondition::ZeroGradient);
                w_bcs.push(ScalarBoundaryCondition::ZeroGradient);
            }
        }

        let wls_u = WlsGradient::new(mesh, &vel_dx);
        let wls_v = WlsGradient::new(mesh, &vel_dy);
        let wls_p = WlsGradient::new(mesh, &p_dir);
        let wls_k = WlsGradient::new(mesh, &k_dir);
        let wls_w = WlsGradient::new(mesh, &w_dir);
        let mut lim_ws = LimiterWorkspace::new(mesh);
        let mom_limiter: Option<SlopeLimiter> = match momentum_scheme {
            ConvectionScheme::LimitedLinearUpwind(lim) => Some(lim),
            _ => None,
        };
        let turb_limiter: Option<SlopeLimiter> = match turb_scheme {
            ConvectionScheme::LimitedLinearUpwind(lim) => Some(lim),
            _ => None,
        };
        let use_par = nc >= WLS_PARALLEL_THRESHOLD;

        let mut u = VectorField::new(nc, cfg.initial_velocity);
        let mut p = ScalarField::new(nc, 0.0);
        let mut k_field = ScalarField::new(nc, cfg.k_inlet);
        let mut w_field = ScalarField::new(nc, cfg.omega_inlet);
        let mut mu_t =
            vec![(cfg.rho * cfg.k_inlet / cfg.omega_inlet).clamp(0.0, NUT_RATIO_MAX * cfg.mu); nc];
        let mut mu_eff = vec![cfg.mu; nc];
        let mut gamma_k = vec![cfg.mu; nc];
        let mut gamma_w = vec![cfg.mu; nc];
        let mut wall_mu_override = vec![None; nb];
        let mut wall_k_gamma_override = vec![None; nb];
        let mut mass_flux = vec![0.0_f64; mesh.n_faces()];

        for f in 0..ni {
            let p_id = owners[f];
            let n_id = neighbors[f];
            let wt = mesh.weights[f];
            let uf = wt * u.x[p_id] + (1.0 - wt) * u.x[n_id];
            let vf = wt * u.y[p_id] + (1.0 - wt) * u.y[n_id];
            mass_flux[f] = cfg.rho * (uf * mesh.face_areas_x[f] + vf * mesh.face_areas_y[f]);
        }
        for (pid, patch) in mesh.patches.iter().enumerate() {
            let bc = bcs.velocity[pid];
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

        // Scratch buffers (zero allocations in outer loop)
        let mut u_prev = vec![0.0; nc];
        let mut v_prev = vec![0.0; nc];
        let mut k_prev = vec![0.0; nc];
        let mut w_prev = vec![0.0; nc];
        let mut d_cell = vec![0.0; nc];
        let mut p_prime = vec![0.0; nc];
        let (mut gx_p, mut gy_p, mut gz_p) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        let (mut gx_pp, mut gy_pp, mut gz_pp) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        let (mut gx_u, mut gy_u, mut gz_u) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        let (mut gx_v, mut gy_v, mut gz_v) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        let (mut gx_k, mut gy_k, mut gz_k) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        let (mut gx_w, mut gy_w, mut gz_w) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        let mut f1_arr = vec![1.0; nc];
        let mut f2_arr = vec![1.0; nc];
        let mut strain_arr = vec![0.0; nc];
        let mut pk_arr = vec![0.0; nc];
        let mut cd_arr = vec![0.0; nc];
        let mut src_buf = vec![0.0; nc];
        let mut res_buf = vec![0.0; nc];
        let mut cell_div = vec![0.0; nc];

        let u_params = SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 0.05,
            abs_tol: 1e-14,
            max_iters: 200,
        };
        let p_params = SolveParams {
            precond: p_precond,
            rel_tol: 0.01,
            abs_tol: 1e-14,
            max_iters: 500,
        };

        let mut init_p_norm: Option<f64> = None;
        let mut res_u = 1.0_f64;
        let mut res_v = 1.0_f64;
        let mut res_p = 1.0_f64;
        let mut res_k = 1.0_f64;
        let mut res_w = 1.0_f64;
        let mut mass_imb = f64::INFINITY;
        let mut iters_done = 0_usize;
        let mut converged = false;
        let mut termination = TerminationReason::MaxIterationsReached;

        for iter in 1..=cfg.max_iterations {
            iters_done = iter;

            // Update wall-function effective wall viscosity and smoothly blended log-layer k BC.
            for (pid, patch) in mesh.patches.iter().enumerate() {
                if !is_wall_patch[pid] {
                    continue;
                }
                for f in patch.start..patch.end {
                    let c = mesh.owner[f];
                    let dn = metrics.b_dist_n[f - ni];
                    let k_c = k_field.values[c].max(K_MIN);
                    let y_star = cfg.rho * BETA_STAR.powf(0.25) * k_c.sqrt() * dn / cfg.mu;
                    wall_mu_override[f - ni] =
                        Some(sst_wall_effective_mu(cfg.rho, cfg.mu, k_c, dn));
                    // Smoothly blend wall k diffusive conductance: molecular `mu` in the viscous
                    // sublayer (k = 0 Dirichlet) -> 0 in the log layer (dk/dn = 0 equilibrium),
                    // eliminating limit-cycle switching at y* = 11.225 in the buffer layer.
                    let y_ratio = y_star / 11.225;
                    let t4 = y_ratio * y_ratio * y_ratio * y_ratio;
                    let w_log = t4 / (1.0 + t4);
                    wall_k_gamma_override[f - ni] = Some((1.0 - w_log) * cfg.mu);
                }
            }
            for c in 0..nc {
                mu_eff[c] = cfg.mu + mu_t[c];
            }

            wls_p.compute_with_mode(
                mesh,
                &p.values,
                |pid| match bcs.pressure[pid] {
                    PressureBc::FixedValue(v) => Some(v),
                    _ => None,
                },
                &mut gx_p,
                &mut gy_p,
                &mut gz_p,
                use_par,
            );
            wls_u.compute_with_mode(
                mesh,
                &u.x,
                |pid| scalar_fixed(&u_bcs, pid),
                &mut gx_u,
                &mut gy_u,
                &mut gz_u,
                use_par,
            );
            wls_v.compute_with_mode(
                mesh,
                &u.y,
                |pid| scalar_fixed(&v_bcs, pid),
                &mut gx_v,
                &mut gy_v,
                &mut gz_v,
                use_par,
            );

            u_prev.copy_from_slice(&u.x);
            v_prev.copy_from_slice(&u.y);

            // 1. u* momentum with mu_eff and all-y+ wall mu_w
            for c in 0..nc {
                src_buf[c] = -gx_p[c];
            }
            if let Some(lim) = mom_limiter {
                lim_ws.compute(mesh, lim, &u_prev, &gx_u, &gy_u, &gz_u, |pid| {
                    scalar_fixed(&u_bcs, pid)
                });
            }
            let psi_u = mom_limiter.map(|_| lim_ws.psi.as_slice());
            assemble_scalar_transport_var_gamma(
                mesh,
                &metrics,
                &mass_flux,
                &mu_eff,
                Some(&wall_mu_override),
                momentum_scheme,
                &u_prev,
                &gx_u,
                &gy_u,
                &gz_u,
                psi_u,
                &u_bcs,
                Some(&src_buf),
                &mut u_mat,
            );
            if let Some(prof) = inlet_profile {
                if let Some((in_pid, in_patch)) = mesh
                    .patches
                    .iter()
                    .enumerate()
                    .find(|(_, pt)| pt.name == "inlet")
                {
                    let u_base = scalar_fixed(&u_bcs, in_pid).unwrap_or(prof.u_bulk);
                    for f in in_patch.start..in_patch.end {
                        let c = mesh.owner[f];
                        let area = mesh.face_area_mag[f];
                        let dn = metrics.b_dist_n[f - ni];
                        let mu_f = wall_mu_override[f - ni].unwrap_or(mu_eff[c]);
                        let a_b = mu_f * area / dn;
                        let u_f = prof.velocity_at(mesh.face_centers_y[f]);
                        let m_dot = mass_flux[f];
                        u_mat.rhs[c] += (a_b - m_dot) * (u_f - u_base);
                    }
                }
            }
            u_mat.apply_implicit_relaxation(&u_prev, cfg.urf_u, None);
            res_u = u_mat.fvm_scaled_residual(owners, neighbors, &u_prev, &mut res_buf);
            let _ = lin_ws.solve_bicgstab(&u_mat, owners, neighbors, &mut u.x, u_params);

            for c in 0..nc {
                d_cell[c] = mesh.cell_volumes[c] / u_mat.diag[c].max(1e-30);
            }

            // 2. v* momentum
            for c in 0..nc {
                src_buf[c] = -gy_p[c];
            }
            if let Some(lim) = mom_limiter {
                lim_ws.compute(mesh, lim, &v_prev, &gx_v, &gy_v, &gz_v, |pid| {
                    scalar_fixed(&v_bcs, pid)
                });
            }
            let psi_v = mom_limiter.map(|_| lim_ws.psi.as_slice());
            assemble_scalar_transport_var_gamma(
                mesh,
                &metrics,
                &mass_flux,
                &mu_eff,
                Some(&wall_mu_override),
                momentum_scheme,
                &v_prev,
                &gx_v,
                &gy_v,
                &gz_v,
                psi_v,
                &v_bcs,
                Some(&src_buf),
                &mut u_mat,
            );
            u_mat.apply_implicit_relaxation(&v_prev, cfg.urf_u, None);
            res_v = u_mat.fvm_scaled_residual(owners, neighbors, &v_prev, &mut res_buf);
            let _ = lin_ws.solve_bicgstab(&u_mat, owners, neighbors, &mut u.y, u_params);

            // 3. Rhie–Chow + SPD pressure correction
            compute_rhie_chow_flux(
                mesh,
                &metrics,
                cfg.rho,
                &u,
                &p.values,
                &gx_p,
                &gy_p,
                &gz_p,
                &d_cell,
                &bcs.velocity,
                &mut mass_flux,
            );
            if let Some(prof) = inlet_profile {
                if let Some(in_patch) = mesh.patches.iter().find(|pt| pt.name == "inlet") {
                    for f in in_patch.start..in_patch.end {
                        let u_f = prof.velocity_at(mesh.face_centers_y[f]);
                        mass_flux[f] = cfg.rho * u_f * mesh.face_areas_x[f];
                    }
                }
            }
            assemble_pressure_correction(
                mesh,
                &metrics,
                cfg.rho,
                &d_cell,
                &mass_flux,
                &bcs.pressure,
                has_fixed_p,
                &mut p_mat,
            );
            let mut cont_l1 = 0.0_f64;
            for &val in &p_mat.rhs {
                cont_l1 += val.abs();
            }
            let base = *init_p_norm.get_or_insert_with(|| cont_l1.max(1e-30));
            res_p = if base > 1e-30 {
                cont_l1 / base
            } else {
                cont_l1
            };

            if matches!(p_precond, Preconditioner::Amg) && (iter == 1 || iter % 20 == 0) {
                lin_ws.build_amg(&p_mat, owners, neighbors);
            }
            p_prime.fill(0.0);
            let _ = lin_ws.solve_pcg(&p_mat, owners, neighbors, &mut p_prime, p_params);
            correct_mass_flux(
                mesh,
                &metrics,
                cfg.rho,
                &d_cell,
                &p_prime,
                &bcs.pressure,
                &mut mass_flux,
            );
            wls_p.compute_with_mode(
                mesh,
                &p_prime,
                |pid| match bcs.pressure[pid] {
                    PressureBc::FixedValue(_) => Some(0.0),
                    _ => None,
                },
                &mut gx_pp,
                &mut gy_pp,
                &mut gz_pp,
                use_par,
            );
            for c in 0..nc {
                u.x[c] -= d_cell[c] * gx_pp[c];
                u.y[c] -= d_cell[c] * gy_pp[c];
                p.values[c] += cfg.urf_p * p_prime[c];
            }
            if !has_fixed_p {
                let p_ref = p.values[0];
                for val in &mut p.values {
                    *val -= p_ref;
                }
            }

            // 4. Turbulence gradients, blending functions F1/F2, strain S, and production P_k
            wls_u.compute_with_mode(
                mesh,
                &u.x,
                |pid| scalar_fixed(&u_bcs, pid),
                &mut gx_u,
                &mut gy_u,
                &mut gz_u,
                use_par,
            );
            wls_v.compute_with_mode(
                mesh,
                &u.y,
                |pid| scalar_fixed(&v_bcs, pid),
                &mut gx_v,
                &mut gy_v,
                &mut gz_v,
                use_par,
            );
            wls_k.compute_with_mode(
                mesh,
                &k_field.values,
                |pid| scalar_fixed(&k_bcs, pid),
                &mut gx_k,
                &mut gy_k,
                &mut gz_k,
                use_par,
            );
            wls_w.compute_with_mode(
                mesh,
                &w_field.values,
                |pid| scalar_fixed(&w_bcs, pid),
                &mut gx_w,
                &mut gy_w,
                &mut gz_w,
                use_par,
            );

            for c in 0..nc {
                let s = strain_rate_magnitude(
                    gx_u[c], gy_u[c], gz_u[c], gx_v[c], gy_v[c], gz_v[c], 0.0, 0.0, 0.0,
                );
                let gkw = gx_k[c] * gx_w[c] + gy_k[c] * gy_w[c] + gz_k[c] * gz_w[c];
                let (f1, f2, cd_raw_pos) = sst_blending_functions(
                    cfg.rho,
                    nu,
                    k_field.values[c],
                    w_field.values[c],
                    wall_dist[c],
                    gkw,
                );
                f1_arr[c] = f1;
                f2_arr[c] = f2;
                strain_arr[c] = s;
                cd_arr[c] = (1.0 - f1) * cd_raw_pos;
                pk_arr[c] = sst_limited_production(
                    cfg.rho,
                    mu_t[c],
                    k_field.values[c],
                    w_field.values[c],
                    s,
                );

                let sk = f1 * SIGMA_K1 + (1.0 - f1) * SIGMA_K2;
                let sw = f1 * SIGMA_W1 + (1.0 - f1) * SIGMA_W2;
                gamma_k[c] = cfg.mu + sk * mu_t[c];
                gamma_w[c] = cfg.mu + sw * mu_t[c];
            }

            // Smoothly blend wall-adjacent k production from resolved `mu_t * S^2` (sublayer)
            // to Launder-Spalding / Menter equilibrium log-law production (log layer),
            // avoiding discontinuous switching in the buffer layer.
            for (pid, patch) in mesh.patches.iter().enumerate() {
                if !is_wall_patch[pid] {
                    continue;
                }
                for f in patch.start..patch.end {
                    let c = mesh.owner[f];
                    let dn = metrics.b_dist_n[f - ni];
                    let k_c = k_field.values[c].max(K_MIN);
                    let u_tau_k = BETA_STAR.powf(0.25) * k_c.sqrt();
                    let y_star = cfg.rho * u_tau_k * dn / cfg.mu;
                    let y_ratio = y_star / 11.225;
                    let t4 = y_ratio * y_ratio * y_ratio * y_ratio;
                    let w_log = t4 / (1.0 + t4);
                    if w_log > 1e-4 {
                        let area = mesh.face_area_mag[f].max(1e-30);
                        let nx = mesh.face_areas_x[f] / area;
                        let ny = mesh.face_areas_y[f] / area;
                        let nz = mesh.face_areas_z[f] / area;
                        let un = u.x[c] * nx + u.y[c] * ny + u.z[c] * nz;
                        let tx = u.x[c] - un * nx;
                        let ty = u.y[c] - un * ny;
                        let tz = u.z[c] - un * nz;
                        let ut_mag = (tx * tx + ty * ty + tz * tz).sqrt();
                        let mu_w = wall_mu_override[f - ni].unwrap_or(cfg.mu);
                        let tau_w = mu_w * ut_mag / dn;
                        let p_lim = PROD_LIMIT_FACTOR
                            * BETA_STAR
                            * cfg.rho
                            * k_c
                            * w_field.values[c].max(OMEGA_MIN);
                        let pk_log = (tau_w * u_tau_k / (KAPPA * dn)).min(p_lim).max(0.0);
                        pk_arr[c] = ((1.0 - w_log) * pk_arr[c] + w_log * pk_log)
                            .min(p_lim)
                            .max(0.0);
                    }
                }
            }

            // 5. Solve omega equation (implicit destruction + strong all-y+ wall-cell value)
            w_prev.copy_from_slice(&w_field.values);
            if let Some(lim) = turb_limiter {
                lim_ws.compute(mesh, lim, &w_prev, &gx_w, &gy_w, &gz_w, |pid| {
                    scalar_fixed(&w_bcs, pid)
                });
            }
            let psi_w = turb_limiter.map(|_| lim_ws.psi.as_slice());
            assemble_scalar_transport_var_gamma(
                mesh,
                &metrics,
                &mass_flux,
                &gamma_w,
                None,
                turb_scheme,
                &w_prev,
                &gx_w,
                &gy_w,
                &gz_w,
                psi_w,
                &w_bcs,
                None,
                &mut w_mat,
            );
            // Physical inletOutlet treatment on non-wall FixedValue boundaries (e.g. C-grid
            // farfield at nonzero AoA where m_dot > 0 leaves the domain): switch outflow faces
            // from FixedValue to ZeroGradient outflow so M-matrix diagonal dominance holds and
            // omega/k never blow up or clamp at farfield/outlet corners. Inflow-only patches
            // (m_dot <= 0, e.g. FlatPlate/BFS) are bit-for-bit untouched.
            for (pid, patch) in mesh.patches.iter().enumerate() {
                if is_wall_patch[pid] {
                    continue;
                }
                if let ScalarBoundaryCondition::FixedValue(phi_b) = w_bcs[pid] {
                    for f in patch.start..patch.end {
                        let m_dot = mass_flux[f];
                        if m_dot > 0.0 {
                            let c = mesh.owner[f];
                            let a_b = gamma_w[c] * mesh.face_area_mag[f] / metrics.b_dist_n[f - ni];
                            w_mat.diag[c] = (w_mat.diag[c] - a_b) + m_dot;
                            w_mat.rhs[c] -= (a_b - m_dot) * phi_b;
                        }
                    }
                }
            }
            if let Some(prof) = inlet_profile {
                if let Some((in_pid, in_patch)) = mesh
                    .patches
                    .iter()
                    .enumerate()
                    .find(|(_, pt)| pt.name == "inlet")
                {
                    let w_base = scalar_fixed(&w_bcs, in_pid).unwrap_or(cfg.omega_inlet);
                    for f in in_patch.start..in_patch.end {
                        let c = mesh.owner[f];
                        let a_b = gamma_w[c] * mesh.face_area_mag[f] / metrics.b_dist_n[f - ni];
                        let w_f = prof.omega_at(mesh.face_centers_y[f]);
                        w_mat.rhs[c] += (a_b - mass_flux[f]) * (w_f - w_base);
                    }
                }
            }
            for c in 0..nc {
                let f1 = f1_arr[c];
                let alpha = f1 * ALPHA_1 + (1.0 - f1) * ALPHA_2;
                let beta = f1 * BETA_1 + (1.0 - f1) * BETA_2;
                let vol = mesh.cell_volumes[c];
                let nu_t_c = mu_t[c] / cfg.rho;
                let p_omega = if nu_t_c > 1e-30 {
                    alpha * pk_arr[c] / nu_t_c
                } else {
                    0.0
                };
                w_mat.diag[c] += beta * cfg.rho * w_prev[c].max(OMEGA_MIN) * vol;
                w_mat.rhs[c] += (p_omega + cd_arr[c]) * vol;
            }
            w_mat.apply_implicit_relaxation(&w_prev, cfg.urf_turb, None);
            // Enforce blended all-y+ omega directly on wall-adjacent cells (row override).
            for c in 0..nc {
                if is_wall_cell[c] {
                    let w_wall = sst_wall_omega(nu, k_field.values[c], wall_cell_dist[c]);
                    w_mat.diag[c] = 1.0;
                    w_mat.rhs[c] = w_wall;
                    w_field.values[c] = w_wall;
                }
            }
            for f in 0..ni {
                if is_wall_cell[owners[f]] {
                    w_mat.upper[f] = 0.0;
                }
                if is_wall_cell[neighbors[f]] {
                    w_mat.lower[f] = 0.0;
                }
            }
            res_w = w_mat.fvm_scaled_residual(owners, neighbors, &w_prev, &mut res_buf);
            let _ = lin_ws.solve_bicgstab(&w_mat, owners, neighbors, &mut w_field.values, u_params);
            for v in &mut w_field.values {
                if !v.is_finite() || *v < OMEGA_MIN {
                    *v = OMEGA_MIN;
                }
            }

            // 6. Solve k equation (implicit destruction beta* rho omega)
            k_prev.copy_from_slice(&k_field.values);
            if let Some(lim) = turb_limiter {
                lim_ws.compute(mesh, lim, &k_prev, &gx_k, &gy_k, &gz_k, |pid| {
                    scalar_fixed(&k_bcs, pid)
                });
            }
            let psi_k = turb_limiter.map(|_| lim_ws.psi.as_slice());
            assemble_scalar_transport_var_gamma(
                mesh,
                &metrics,
                &mass_flux,
                &gamma_k,
                Some(&wall_k_gamma_override),
                turb_scheme,
                &k_prev,
                &gx_k,
                &gy_k,
                &gz_k,
                psi_k,
                &k_bcs,
                None,
                &mut k_mat,
            );
            for (pid, patch) in mesh.patches.iter().enumerate() {
                if is_wall_patch[pid] {
                    continue;
                }
                if let ScalarBoundaryCondition::FixedValue(phi_b) = k_bcs[pid] {
                    for f in patch.start..patch.end {
                        let m_dot = mass_flux[f];
                        if m_dot > 0.0 {
                            let c = mesh.owner[f];
                            let g_f = wall_k_gamma_override[f - ni].unwrap_or(gamma_k[c]);
                            let a_b = g_f * mesh.face_area_mag[f] / metrics.b_dist_n[f - ni];
                            k_mat.diag[c] = (k_mat.diag[c] - a_b) + m_dot;
                            k_mat.rhs[c] -= (a_b - m_dot) * phi_b;
                        }
                    }
                }
            }
            if let Some(prof) = inlet_profile {
                if let Some((in_pid, in_patch)) = mesh
                    .patches
                    .iter()
                    .enumerate()
                    .find(|(_, pt)| pt.name == "inlet")
                {
                    let k_base = scalar_fixed(&k_bcs, in_pid).unwrap_or(cfg.k_inlet);
                    for f in in_patch.start..in_patch.end {
                        let c = mesh.owner[f];
                        let g_f = wall_k_gamma_override[f - ni].unwrap_or(gamma_k[c]);
                        let a_b = g_f * mesh.face_area_mag[f] / metrics.b_dist_n[f - ni];
                        let k_f = prof.k_at(mesh.face_centers_y[f]);
                        k_mat.rhs[c] += (a_b - mass_flux[f]) * (k_f - k_base);
                    }
                }
            }
            for c in 0..nc {
                let vol = mesh.cell_volumes[c];
                k_mat.diag[c] += BETA_STAR * cfg.rho * w_field.values[c] * vol;
                k_mat.rhs[c] += pk_arr[c] * vol;
            }
            k_mat.apply_implicit_relaxation(&k_prev, cfg.urf_turb, None);
            res_k = k_mat.fvm_scaled_residual(owners, neighbors, &k_prev, &mut res_buf);
            let _ = lin_ws.solve_bicgstab(&k_mat, owners, neighbors, &mut k_field.values, u_params);
            for v in &mut k_field.values {
                if !v.is_finite() || *v < K_MIN {
                    *v = K_MIN;
                }
            }

            // 7. Update eddy viscosity mu_t with under-relaxation blend for smooth startup
            for c in 0..nc {
                let nu_t_new = sst_eddy_viscosity(
                    nu,
                    k_field.values[c],
                    w_field.values[c],
                    strain_arr[c],
                    f2_arr[c],
                );
                mu_t[c] = (1.0 - cfg.urf_turb) * mu_t[c] + cfg.urf_turb * (cfg.rho * nu_t_new);
            }

            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    termination = TerminationReason::MaxIterationsReached;
                    break;
                }
            }
            let (imb, _) = compute_mass_imbalance(mesh, &mass_flux, &mut cell_div, has_fixed_p);
            mass_imb = imb;

            if let Some(cb) = on_progress.as_deref_mut() {
                cb(crate::SolveProgress {
                    iter,
                    res_u,
                    res_v,
                    res_w: 0.0,
                    res_p,
                    res_t: res_k.max(res_w),
                    mass_imbalance: mass_imb,
                });
            }

            let max_res = res_u.max(res_v).max(res_p).max(res_k).max(res_w);
            if !max_res.is_finite()
                || u.x.iter().any(|v| !v.is_finite())
                || u.y.iter().any(|v| !v.is_finite())
                || k_field.values.iter().any(|v| !v.is_finite())
                || w_field.values.iter().any(|v| !v.is_finite())
            {
                termination = TerminationReason::NumericalFailure;
                break;
            }

            if let Some(every) = cfg.log_every {
                if iter == 1 || iter % every == 0 {
                    println!(
                        "SST iter={iter:5} res_u={res_u:.3e} res_v={res_v:.3e} res_p={res_p:.3e} res_k={res_k:.3e} res_w={res_w:.3e} mass_imb={mass_imb:.3e}"
                    );
                }
            }

            if iter >= 20 && max_res <= cfg.residual_tolerance && mass_imb <= 1e-6 {
                converged = true;
                termination = TerminationReason::Converged;
                break;
            }
        }

        // Compute y+ range along solid walls
        let mut y_plus_min = f64::INFINITY;
        let mut y_plus_max = 0.0_f64;
        for (pid, patch) in mesh.patches.iter().enumerate() {
            if !is_wall_patch[pid] {
                continue;
            }
            for f in patch.start..patch.end {
                let c = mesh.owner[f];
                let dn = metrics.b_dist_n[f - ni];
                let area = mesh.face_area_mag[f].max(1e-30);
                let nx = mesh.face_areas_x[f] / area;
                let ny = mesh.face_areas_y[f] / area;
                let nz = mesh.face_areas_z[f] / area;
                let un = u.x[c] * nx + u.y[c] * ny + u.z[c] * nz;
                let tx = u.x[c] - un * nx;
                let ty = u.y[c] - un * ny;
                let tz = u.z[c] - un * nz;
                let ut_mag = (tx * tx + ty * ty + tz * tz).sqrt();
                let mu_w = wall_mu_override[f - ni].unwrap_or(cfg.mu);
                let tau_w = mu_w * ut_mag / dn;
                let u_tau = (tau_w / cfg.rho).max(0.0).sqrt();
                let yp = cfg.rho * u_tau * dn / cfg.mu;
                if yp < y_plus_min {
                    y_plus_min = yp;
                }
                if yp > y_plus_max {
                    y_plus_max = yp;
                }
            }
        }
        if !y_plus_min.is_finite() {
            y_plus_min = 0.0;
        }

        let k_min = k_field.values.iter().copied().fold(f64::INFINITY, f64::min);
        let omega_min = w_field.values.iter().copied().fold(f64::INFINITY, f64::min);

        let overall_status = match termination {
            TerminationReason::Converged => RunStatus::Pass,
            TerminationReason::MaxIterationsReached => RunStatus::Partial,
            _ => RunStatus::Failed,
        };

        let verdict = RunVerdict {
            case_name: case_name.to_owned(),
            case_sha256: case_sha256.to_owned(),
            schema_version: ok_core::SCHEMA_VERSION.to_owned(),
            overall_status,
            termination,
            verification: VerificationStatus::Unproven,
            validation: ValidationStatus::Unproven,
            notes: vec![format!(
                "k-omega SST finished in {iters_done} iters (res_u={res_u:.3e}, res_p={res_p:.3e}, res_k={res_k:.3e}, res_w={res_w:.3e}, y+=[{y_plus_min:.2}, {y_plus_max:.2}])."
            )],
        };

        Ok((
            SstSolution {
                flow: FlowSolution {
                    velocity: u,
                    pressure: p,
                    temperature: None,
                    mass_flux,
                },
                k: k_field,
                omega: w_field,
                mu_t: ScalarField { values: mu_t },
                wall_distance: wall_dist,
            },
            SstReport {
                iterations: iters_done,
                converged,
                termination,
                res_u,
                res_v,
                res_p,
                res_k,
                res_omega: res_w,
                mass_imbalance: mass_imb,
                y_plus_min,
                y_plus_max,
                k_min,
                omega_min,
                verdict,
            },
        ))
    }

    /// Extract local skin friction coefficient `Cf(x) = tau_w / (0.5 * rho * u_inf^2)`
    /// on a flat wall patch face nearest to `x_target`.
    #[must_use]
    pub fn wall_cf_at(
        mesh: &Mesh,
        patch_name: &str,
        x_target: f64,
        rho: f64,
        mu: f64,
        u_inf: f64,
        sol: &SstSolution,
    ) -> Option<(f64, f64)> {
        let patch = mesh.patches.iter().find(|p| p.name == patch_name)?;
        let mut best_f = None;
        let mut best_dx = f64::INFINITY;
        for (f, &fx) in mesh
            .face_centers_x
            .iter()
            .enumerate()
            .take(patch.end)
            .skip(patch.start)
        {
            let dx = (fx - x_target).abs();
            if dx < best_dx {
                best_dx = dx;
                best_f = Some(f);
            }
        }
        let f = best_f?;
        let c = mesh.owner[f];
        let area = mesh.face_area_mag[f].max(1e-30);
        let nx = mesh.face_areas_x[f] / area;
        let ny = mesh.face_areas_y[f] / area;
        let nz = mesh.face_areas_z[f] / area;
        let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
            + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
            + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
            .abs()
            .max(1e-30);
        let mu_w = sst_wall_effective_mu(rho, mu, sol.k.values[c], dn);
        let tau_w = mu_w * sol.flow.velocity.x[c].abs() / dn;
        let cf = tau_w / (0.5 * rho * u_inf * u_inf);
        Some((mesh.face_centers_x[f], cf))
    }

    /// Estimate BFS reattachment length `x_r` along `wall_bottom` (`x > 0`, `y == 0`) via
    /// linear interpolation where streamwise velocity near the floor crosses from `< 0` to `> 0`.
    #[must_use]
    pub fn bfs_reattachment_x(mesh: &Mesh, sol: &SstSolution) -> Option<f64> {
        let patch = mesh.patches.iter().find(|p| p.name == "wall_bottom")?;
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for f in patch.start..patch.end {
            if mesh.face_centers_x[f] > 0.0 && mesh.face_centers_y[f] < 1e-6 {
                let c = mesh.owner[f];
                pts.push((mesh.face_centers_x[f], sol.flow.velocity.x[c]));
            }
        }
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut saw_negative = false;
        for w in pts.windows(2) {
            if w[0].1 < 0.0 {
                saw_negative = true;
            }
            if saw_negative && w[0].1 <= 0.0 && w[1].1 > 0.0 {
                let frac = (-w[0].1) / (w[1].1 - w[0].1);
                return Some(w[0].0 + frac * (w[1].0 - w[0].0));
            }
        }
        None
    }

    /// Extract signed bottom-wall `(x/H, Cf)` and `(x/H, Cp)` profiles along `wall_bottom`
    /// (`y < 1e-6`). `Cp` is referenced to the earliest upstream floor pressure `p_ref` on the
    /// bottom wall (or `p(x_min)` when the inlet begins at `x/H > -4`), so the chosen station is
    /// returned explicitly alongside both curves.
    #[must_use]
    pub fn bfs_bottom_wall_cf_cp(
        mesh: &Mesh,
        rho: f64,
        mu: f64,
        u_ref: f64,
        sol: &SstSolution,
    ) -> (Vec<[f64; 2]>, Vec<[f64; 2]>, Option<f64>) {
        let Some(patch) = mesh.patches.iter().find(|p| p.name == "wall_bottom") else {
            return (Vec::new(), Vec::new(), None);
        };
        let q_dyn = 0.5 * rho * u_ref * u_ref;
        let mut raw_rows: Vec<(f64, f64, f64)> = Vec::new();
        for f in patch.start..patch.end {
            if mesh.face_centers_y[f] >= 1e-6 {
                continue;
            }
            let c = mesh.owner[f];
            let area = mesh.face_area_mag[f].max(1e-30);
            let nx = mesh.face_areas_x[f] / area;
            let ny = mesh.face_areas_y[f] / area;
            let nz = mesh.face_areas_z[f] / area;
            let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
                + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
                + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
                .abs()
                .max(1e-30);
            let mu_w = sst_wall_effective_mu(rho, mu, sol.k.values[c], dn);
            let tau_w = mu_w * sol.flow.velocity.x[c] / dn;
            let cf = if q_dyn > 0.0 { tau_w / q_dyn } else { 0.0 };
            raw_rows.push((mesh.face_centers_x[f], cf, sol.flow.pressure.values[c]));
        }
        raw_rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let p_ref_station = raw_rows.first().map(|r| r.0);
        let p_ref = raw_rows.first().map_or(0.0, |r| r.2);
        let cf_pts = raw_rows.iter().map(|&(x, cf, _)| [x, cf]).collect();
        let cp_pts = raw_rows
            .iter()
            .map(|&(x, _, p)| {
                [
                    x,
                    if q_dyn > 0.0 {
                        (p - p_ref) / q_dyn
                    } else {
                        0.0
                    },
                ]
            })
            .collect();
        (cf_pts, cp_pts, p_ref_station)
    }

    /// Extract signed full bottom-wall `(x/H, Cf)` and `(x/H, Cp)` profiles including BOTH the
    /// upstream channel floor (`x/H < 0`, `y = step_height`) and the downstream step floor
    /// (`x/H >= 0`, `y = 0`), enabling full-range `ER = 1.125` validation against Driver & Seegmiller.
    #[must_use]
    pub fn bfs_full_bottom_wall_cf_cp(
        mesh: &Mesh,
        rho: f64,
        mu: f64,
        u_ref: f64,
        sol: &SstSolution,
    ) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        let Some(patch) = mesh.patches.iter().find(|p| p.name == "wall_bottom") else {
            return (Vec::new(), Vec::new());
        };
        let q_dyn = 0.5 * rho * u_ref * u_ref;
        let mut raw_rows: Vec<(f64, f64, f64)> = Vec::new();
        for f in patch.start..patch.end {
            let c = mesh.owner[f];
            let area = mesh.face_area_mag[f].max(1e-30);
            let nx = mesh.face_areas_x[f] / area;
            let ny = mesh.face_areas_y[f] / area;
            let nz = mesh.face_areas_z[f] / area;
            let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
                + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
                + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
                .abs()
                .max(1e-30);
            let mu_w = sst_wall_effective_mu(rho, mu, sol.k.values[c], dn);
            let tau_w = mu_w * sol.flow.velocity.x[c] / dn;
            let cf = if q_dyn > 0.0 { tau_w / q_dyn } else { 0.0 };
            raw_rows.push((mesh.face_centers_x[f], cf, sol.flow.pressure.values[c]));
        }
        raw_rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Reference p_ref near x/H = -4.0 (matching Driver & Seegmiller's cp_orig convention).
        let p_ref = raw_rows
            .iter()
            .min_by(|a, b| (a.0 + 4.0).abs().total_cmp(&(b.0 + 4.0).abs()))
            .map_or(0.0, |r| r.2);
        let cf_pts = raw_rows.iter().map(|&(x, cf, _)| [x, cf]).collect();
        let cp_pts = raw_rows
            .iter()
            .map(|&(x, _, p)| {
                [
                    x,
                    if q_dyn > 0.0 {
                        (p - p_ref) / q_dyn
                    } else {
                        0.0
                    },
                ]
            })
            .collect();
        (cf_pts, cp_pts)
    }

    /// Extract the full `(x, Cf)` profile along a flat solid wall patch (sorted by `x`).
    #[must_use]
    pub fn wall_cf_profile(
        mesh: &Mesh,
        patch_name: &str,
        rho: f64,
        mu: f64,
        u_inf: f64,
        sol: &SstSolution,
    ) -> Vec<[f64; 2]> {
        let Some(patch) = mesh.patches.iter().find(|p| p.name == patch_name) else {
            return Vec::new();
        };
        let q_dyn = 0.5 * rho * u_inf * u_inf;
        let mut pts = Vec::with_capacity(patch.face_count());
        for f in patch.start..patch.end {
            let c = mesh.owner[f];
            let area = mesh.face_area_mag[f].max(1e-30);
            let nx = mesh.face_areas_x[f] / area;
            let ny = mesh.face_areas_y[f] / area;
            let nz = mesh.face_areas_z[f] / area;
            let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
                + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
                + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
                .abs()
                .max(1e-30);
            let mu_w = sst_wall_effective_mu(rho, mu, sol.k.values[c], dn);
            let tau_w = mu_w * sol.flow.velocity.x[c].abs() / dn;
            let cf = if q_dyn > 0.0 { tau_w / q_dyn } else { 0.0 };
            pts.push([mesh.face_centers_x[f], cf]);
        }
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        pts
    }

    /// Extract the wall-normal `(log10(y+), u+)` profile at the streamwise station nearest `x_target`
    /// along `patch_name` for comparison against NASA TMR `flatplate_u+y+_sstv.dat`.
    #[must_use]
    pub fn wall_normal_u_plus_y_plus(
        mesh: &Mesh,
        patch_name: &str,
        x_target: f64,
        rho: f64,
        mu: f64,
        sol: &SstSolution,
    ) -> Option<(f64, Vec<[f64; 2]>)> {
        let patch = mesh.patches.iter().find(|p| p.name == patch_name)?;
        let mut best_f = None;
        let mut best_dx = f64::INFINITY;
        for (f, &fx) in mesh
            .face_centers_x
            .iter()
            .enumerate()
            .take(patch.end)
            .skip(patch.start)
        {
            let dx = (fx - x_target).abs();
            if dx < best_dx {
                best_dx = dx;
                best_f = Some(f);
            }
        }
        let f0 = best_f?;
        let x0 = mesh.face_centers_x[f0];
        let y0 = mesh.face_centers_y[f0];
        let c0 = mesh.owner[f0];
        let area = mesh.face_area_mag[f0].max(1e-30);
        let nx = mesh.face_areas_x[f0] / area;
        let ny = mesh.face_areas_y[f0] / area;
        let nz = mesh.face_areas_z[f0] / area;
        let dn = ((x0 - mesh.cell_centers_x[c0]) * nx
            + (y0 - mesh.cell_centers_y[c0]) * ny
            + (mesh.face_centers_z[f0] - mesh.cell_centers_z[c0]) * nz)
            .abs()
            .max(1e-30);
        let mu_w = sst_wall_effective_mu(rho, mu, sol.k.values[c0], dn);
        let tau_w = (mu_w * sol.flow.velocity.x[c0].abs() / dn).max(1e-30);
        let u_tau = (tau_w / rho).sqrt().max(1e-30);

        // Estimate column half-width from nearest distinct x coordinate on the patch.
        let mut min_col_gap = f64::INFINITY;
        for &fx in mesh.face_centers_x.iter().take(patch.end).skip(patch.start) {
            let gap = (fx - x0).abs();
            if gap > 1e-12 && gap < min_col_gap {
                min_col_gap = gap;
            }
        }
        let x_tol = if min_col_gap.is_finite() {
            0.49 * min_col_gap
        } else {
            1e-6
        };
        let mut pts = Vec::new();
        for c in 0..mesh.n_cells {
            if (mesh.cell_centers_x[c] - x0).abs() <= x_tol {
                let y = (mesh.cell_centers_y[c] - y0).abs().max(1e-15);
                let yp = rho * u_tau * y / mu;
                let up = sol.flow.velocity.x[c].abs() / u_tau;
                if yp > 0.0 && yp.is_finite() && up.is_finite() {
                    pts.push([yp.log10(), up]);
                }
            }
        }
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        (!pts.is_empty()).then_some((x0, pts))
    }
}

fn scalar_fixed(bcs: &[ScalarBoundaryCondition], pid: usize) -> Option<f64> {
    match bcs.get(pid).copied() {
        Some(ScalarBoundaryCondition::FixedValue(v)) => Some(v),
        _ => None,
    }
}
