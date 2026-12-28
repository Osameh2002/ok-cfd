//! Transient incompressible solvers (`PISO` and `PIMPLE`) with `ImplicitEuler` and `BDF2`.
//!
//! Includes finite-volume Courant number (`max_cfl`) monitoring and zero hot-loop allocations.

use ok_core::CoreError;
use ok_fvm::{
    assemble_pressure_correction, assemble_scalar_transport_with_limiter, compute_rhie_chow_flux,
    correct_mass_flux, BoundarySet, ConvectionScheme, FaceMetrics, LimiterWorkspace, PressureBc,
    ScalarBoundaryCondition, ScalarField, VelocityBc, WlsGradient,
};
use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::Mesh;

use crate::{compute_axisym_pressure_gradient, compute_mass_imbalance, FlowSolution};

/// Optional controlled asymmetric startup perturbation to break mirror symmetry cleanly
/// in transient vortex-shedding simulations (`t <= duration_s`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientKickConfig {
    /// Transverse velocity perturbation magnitude `v_kick` (`m/s`).
    pub v_amplitude: f64,
    /// Active duration of the initial pulse (`s`).
    pub duration_s: f64,
}

/// Temporal discretization scheme for transient equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeScheme {
    /// First-order Backward Euler: `(phi^{n+1} - phi^n) / dt`.
    ImplicitEuler,
    /// Second-order Backward Differentiation Formula (starts with 1st-order Euler on step 1):
    /// `(3/2 phi^{n+1} - 2 phi^n + 1/2 phi^{n-1}) / dt`.
    Bdf2,
}

/// Configuration shared by [`PisoSolver`] and [`PimpleSolver`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransientConfig {
    /// Fluid density `rho` (`kg/m^3`).
    pub rho: f64,
    /// Dynamic viscosity `mu` (`Pa·s`).
    pub mu: f64,
    /// Specific heat capacity `c_p` (`J/(kg·K)`).
    pub cp: f64,
    /// Thermal conductivity `k` (`W/(m·K)`).
    pub k: f64,
    /// Fixed time step size `dt` (`s`).
    pub dt: f64,
    /// Number of time steps to execute.
    pub n_steps: usize,
    /// Temporal discretization scheme.
    pub time_scheme: TimeScheme,
    /// Convective discretization scheme.
    pub convection_scheme: ConvectionScheme,
    /// Number of inner PISO pressure-correction sweeps per outer iteration (typically `2`–`3`).
    pub n_piso_correctors: usize,
    /// Number of outer SIMPLE-style iterations per time step (`1` for pure PISO; `>= 2` for PIMPLE).
    pub n_outer_correctors: usize,
    /// Velocity URF used in outer PIMPLE loops (`1.0` for pure PISO).
    pub urf_u: f64,
    /// Pressure URF used in outer PIMPLE loops (`1.0` for pure PISO).
    pub urf_p: f64,
    /// Outer residual convergence threshold for PIMPLE early exit.
    pub outer_tolerance: f64,
    /// Solve energy equation when `true`.
    pub solve_energy: bool,
    /// Solve `w`-momentum when `true` (3D).
    pub solve_z_momentum: bool,
    /// Optional non-orthogonal correction sweeps on `p'` inside each corrector.
    pub n_non_ortho_correctors: usize,
}

/// Summary metrics reported after a transient `PISO` or `PIMPLE` run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientReport {
    /// Total time steps completed.
    pub steps: usize,
    /// Final simulation time (`s`).
    pub final_time: f64,
    /// Maximum cell Courant number observed across all steps.
    pub max_cfl: f64,
    /// Maximum relative global mass imbalance observed across all steps.
    pub max_mass_imbalance: f64,
    /// Final time step mass imbalance.
    pub final_mass_imbalance: f64,
    /// Final step residual norm (momentum/energy max).
    pub final_residual: f64,
}

/// Pure PISO transient solver (`n_outer_correctors = 1`, `urf_u = urf_p = 1.0`).
pub struct PisoSolver;

/// Merged PIMPLE transient solver (outer SIMPLE loop around inner PISO pressure corrections).
pub struct PimpleSolver;

impl PisoSolver {
    /// Advance `initial` fields forward using PISO with optional snapshot callback.
    pub fn solve<F>(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &TransientConfig,
        initial: FlowSolution,
        on_step: F,
    ) -> Result<(FlowSolution, TransientReport), CoreError>
    where
        F: FnMut(usize, f64, &FlowSolution) -> Result<(), CoreError>,
    {
        let mut piso_cfg = cfg.clone();
        piso_cfg.n_outer_correctors = 1;
        piso_cfg.urf_u = 1.0;
        piso_cfg.urf_p = 1.0;
        run_transient(mesh, bcs, &piso_cfg, initial, None, on_step)
    }
}

impl PimpleSolver {
    /// Advance `initial` fields forward using PIMPLE with optional snapshot callback.
    pub fn solve<F>(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &TransientConfig,
        initial: FlowSolution,
        on_step: F,
    ) -> Result<(FlowSolution, TransientReport), CoreError>
    where
        F: FnMut(usize, f64, &FlowSolution) -> Result<(), CoreError>,
    {
        run_transient(mesh, bcs, cfg, initial, None, on_step)
    }

    /// Advance `initial` fields forward using PIMPLE with an optional controlled asymmetric
    /// startup perturbation (`TransientKickConfig`) applied strictly during `t <= duration_s`.
    pub fn solve_with_kick<F>(
        mesh: &Mesh,
        bcs: &BoundarySet,
        cfg: &TransientConfig,
        initial: FlowSolution,
        kick: Option<TransientKickConfig>,
        on_step: F,
    ) -> Result<(FlowSolution, TransientReport), CoreError>
    where
        F: FnMut(usize, f64, &FlowSolution) -> Result<(), CoreError>,
    {
        run_transient(mesh, bcs, cfg, initial, kick, on_step)
    }
}

#[allow(clippy::too_many_lines)]
fn run_transient<F>(
    mesh: &Mesh,
    bcs: &BoundarySet,
    cfg: &TransientConfig,
    mut sol: FlowSolution,
    kick: Option<TransientKickConfig>,
    mut on_step: F,
) -> Result<(FlowSolution, TransientReport), CoreError>
where
    F: FnMut(usize, f64, &FlowSolution) -> Result<(), CoreError>,
{
    if !cfg.dt.is_finite() || cfg.dt <= 0.0 || cfg.n_steps == 0 {
        return Err(CoreError::Validation(
            "transient dt must be > 0 and n_steps >= 1".to_owned(),
        ));
    }
    if cfg.rho <= 0.0 || cfg.mu <= 0.0 || cfg.cp <= 0.0 || cfg.k <= 0.0 {
        return Err(CoreError::Validation(
            "transient fluid properties must be strictly positive".to_owned(),
        ));
    }

    let nc = mesh.n_cells;
    let ni = mesh.n_internal_faces;
    let np = mesh.patches.len();
    let owners = &mesh.owner[..ni];
    let neighbors = &mesh.neighbor;
    let has_fixed_p = bcs.has_fixed_pressure();
    let alpha_thermal = cfg.k / cfg.cp;

    let metrics = FaceMetrics::from_mesh(mesh);
    let mut u_mat = LduMatrix::new(nc, ni);
    let mut p_mat = LduMatrix::new(nc, ni);
    let mut t_mat = LduMatrix::new(nc, ni);
    let mut lin_ws = LinearSolverWorkspace::new(nc, owners, neighbors);
    let mut lim_ws = LimiterWorkspace::new(mesh);

    let (vel_d_x, vel_d_y, vel_d_z, u_bcs, v_bcs, w_bcs) = build_component_bcs(mesh, bcs);
    let t_d: Vec<bool> = bcs
        .thermal
        .iter()
        .map(|b| matches!(b, ok_fvm::ThermalBc::FixedTemperature(_)))
        .collect();
    let p_d: Vec<bool> = bcs
        .pressure
        .iter()
        .map(|b| matches!(b, PressureBc::FixedValue(_)))
        .collect();
    let mut t_bcs = Vec::with_capacity(np);
    for &bc in &bcs.thermal {
        match bc {
            ok_fvm::ThermalBc::FixedTemperature(tv) => {
                t_bcs.push(ScalarBoundaryCondition::FixedValue(tv));
            }
            ok_fvm::ThermalBc::Adiabatic => t_bcs.push(ScalarBoundaryCondition::ZeroGradient),
            ok_fvm::ThermalBc::FixedHeatFlux(q) => {
                t_bcs.push(ScalarBoundaryCondition::FixedInwardFlux(q / cfg.cp));
            }
        }
    }
    while t_bcs.len() < np {
        t_bcs.push(ScalarBoundaryCondition::ZeroGradient);
    }

    let mut wls_u = WlsGradient::new(mesh, &vel_d_x);
    let mut wls_v = WlsGradient::new(mesh, &vel_d_y);
    let mut wls_w = WlsGradient::new(mesh, &vel_d_z);
    let mut wls_p = WlsGradient::new(mesh, &p_d);
    let mut wls_t = WlsGradient::new(mesh, &t_d);

    let mut u_n = sol.velocity.x.clone();
    let mut v_n = sol.velocity.y.clone();
    let mut w_n = sol.velocity.z.clone();
    let mut u_nm1 = u_n.clone();
    let mut v_nm1 = v_n.clone();
    let mut w_nm1 = w_n.clone();

    let mut t_field = sol
        .temperature
        .take()
        .unwrap_or_else(|| ScalarField::new(nc, 0.0));
    let mut t_n = t_field.values.clone();
    let mut t_nm1 = t_n.clone();

    let mut u_prev = vec![0.0; nc];
    let mut v_prev = vec![0.0; nc];
    let mut w_prev = vec![0.0; nc];
    let mut t_prev = vec![0.0; nc];
    let mut d_cell = vec![0.0; nc];
    let mut p_prime = vec![0.0; nc];
    let mut grad_p_x = vec![0.0; nc];
    let mut grad_p_y = vec![0.0; nc];
    let mut grad_p_z = vec![0.0; nc];
    let mut grad_pp_x = vec![0.0; nc];
    let mut grad_pp_y = vec![0.0; nc];
    let mut grad_pp_z = vec![0.0; nc];
    let mut grad_fx = vec![0.0; nc];
    let mut grad_fy = vec![0.0; nc];
    let mut grad_fz = vec![0.0; nc];
    let mut src_buf = vec![0.0; nc];
    let mut res_buf = vec![0.0; nc];
    let mut cell_div = vec![0.0; nc];

    let has_non_ortho = metrics.tf_x.iter().any(|&v| v.abs() > 1e-18)
        || metrics.tf_y.iter().any(|&v| v.abs() > 1e-18)
        || metrics.tf_z.iter().any(|&v| v.abs() > 1e-18);
    let limiter = match cfg.convection_scheme {
        ConvectionScheme::LimitedLinearUpwind(lim) => Some(lim),
        _ => None,
    };
    let need_field_grad = has_non_ortho || limiter.is_some();

    let mut max_cfl = 0.0_f64;
    let mut max_mass_imb = 0.0_f64;
    let mut final_mass_imb = 0.0_f64;
    let mut final_res = 0.0_f64;

    // Initialize face mass fluxes consistently via Rhie–Chow from initial condition.
    if let Some(axi) = &mesh.axisym {
        compute_axisym_pressure_gradient(
            mesh,
            axi,
            &sol.pressure.values,
            &bcs.pressure,
            false,
            &mut grad_p_x,
            &mut grad_p_y,
            &mut grad_p_z,
        );
    } else {
        wls_p.compute(
            mesh,
            &sol.pressure.values,
            |pid| match bcs.pressure.get(pid).copied() {
                Some(PressureBc::FixedValue(v)) => Some(v),
                _ => None,
            },
            &mut grad_p_x,
            &mut grad_p_y,
            &mut grad_p_z,
        );
    }
    d_cell.fill(cfg.dt / cfg.rho);
    compute_rhie_chow_flux(
        mesh,
        &metrics,
        cfg.rho,
        &sol.velocity,
        &sol.pressure.values,
        &grad_p_x,
        &grad_p_y,
        &grad_p_z,
        &d_cell,
        &bcs.velocity,
        &mut sol.mass_flux,
    );

    let inv_dt = 1.0 / cfg.dt;
    let base_p_solve = SolveParams {
        precond: Preconditioner::SymmetricGaussSeidel,
        rel_tol: 1e-4,
        abs_tol: 1e-14,
        max_iters: 600,
    };
    let base_u_solve = SolveParams {
        precond: Preconditioner::SymmetricGaussSeidel,
        rel_tol: 1e-3,
        abs_tol: 1e-14,
        max_iters: 300,
    };

    for step in 1..=cfg.n_steps {
        let time = step as f64 * cfg.dt;
        let use_bdf2 = cfg.time_scheme == TimeScheme::Bdf2 && step >= 2;
        let diag_time_factor = if use_bdf2 { 1.5 } else { 1.0 };

        // Optional temporary transverse pulse (zero after duration_s) to break exact symmetry.
        let active_kick_v = kick.and_then(|k| {
            if k.duration_s > 0.0 && time <= k.duration_s {
                let phase = std::f64::consts::PI * (time / k.duration_s);
                Some(k.v_amplitude * phase.sin())
            } else {
                None
            }
        });
        let mut step_v_bcs;
        let mut step_vel_bcs;
        let (v_bcs_ref, vel_bcs_ref) = if let Some(vk) = active_kick_v {
            step_v_bcs = v_bcs.clone();
            step_vel_bcs = bcs.velocity.clone();
            for (pid, patch) in mesh.patches.iter().enumerate() {
                if patch.name == "inlet" {
                    if let Some(VelocityBc::Fixed([ux, _, uz])) = step_vel_bcs.get(pid).copied() {
                        step_vel_bcs[pid] = VelocityBc::Fixed([ux, vk, uz]);
                        step_v_bcs[pid] = ScalarBoundaryCondition::FixedValue(vk);
                    }
                }
            }
            (step_v_bcs.as_slice(), step_vel_bcs.as_slice())
        } else {
            (v_bcs.as_slice(), bcs.velocity.as_slice())
        };

        let n_outer = cfg.n_outer_correctors.max(1);
        let n_piso = cfg.n_piso_correctors.max(1);

        for outer in 0..n_outer {
            let apply_urf = outer + 1 < n_outer && n_outer > 1;
            let urf_u = if apply_urf { cfg.urf_u } else { 1.0 };
            let urf_p = if n_outer > 1 { cfg.urf_p } else { 1.0 };

            if let Some(axi) = &mesh.axisym {
                compute_axisym_pressure_gradient(
                    mesh,
                    axi,
                    &sol.pressure.values,
                    &bcs.pressure,
                    false,
                    &mut grad_p_x,
                    &mut grad_p_y,
                    &mut grad_p_z,
                );
            } else {
                wls_p.compute(
                    mesh,
                    &sol.pressure.values,
                    |pid| match bcs.pressure.get(pid).copied() {
                        Some(PressureBc::FixedValue(v)) => Some(v),
                        _ => None,
                    },
                    &mut grad_p_x,
                    &mut grad_p_y,
                    &mut grad_p_z,
                );
            }

            u_prev.copy_from_slice(&sol.velocity.x);
            v_prev.copy_from_slice(&sol.velocity.y);
            if cfg.solve_z_momentum {
                w_prev.copy_from_slice(&sol.velocity.z);
            }

            // --- u* predictor ---
            if need_field_grad {
                wls_u.compute(
                    mesh,
                    &u_prev,
                    |pid| fixed_val(&u_bcs, pid),
                    &mut grad_fx,
                    &mut grad_fy,
                    &mut grad_fz,
                );
                if let Some(lim) = limiter {
                    lim_ws.compute(mesh, lim, &u_prev, &grad_fx, &grad_fy, &grad_fz, |pid| {
                        fixed_val(&u_bcs, pid)
                    });
                }
            }
            for c in 0..nc {
                src_buf[c] = -grad_p_x[c];
            }
            let psi_opt = limiter.map(|_| lim_ws.psi.as_slice());
            assemble_scalar_transport_with_limiter(
                mesh,
                &metrics,
                &sol.mass_flux,
                cfg.mu,
                cfg.convection_scheme,
                &u_prev,
                &grad_fx,
                &grad_fy,
                &grad_fz,
                psi_opt,
                &u_bcs,
                Some(&src_buf),
                &mut u_mat,
            );
            add_time_term(
                mesh,
                cfg.rho,
                inv_dt,
                diag_time_factor,
                use_bdf2,
                &u_n,
                &u_nm1,
                &mut u_mat,
            );
            if urf_u < 1.0 {
                u_mat.apply_implicit_relaxation(&u_prev, urf_u, None);
            }
            let res_u = u_mat.fvm_scaled_residual(owners, neighbors, &u_prev, &mut res_buf);
            let _ =
                lin_ws.solve_bicgstab(&u_mat, owners, neighbors, &mut sol.velocity.x, base_u_solve);

            for c in 0..nc {
                d_cell[c] = mesh.cell_volumes[c] / u_mat.diag[c].max(1e-30);
            }

            // --- v* predictor ---
            if need_field_grad {
                wls_v.compute(
                    mesh,
                    &v_prev,
                    |pid| fixed_val(v_bcs_ref, pid),
                    &mut grad_fx,
                    &mut grad_fy,
                    &mut grad_fz,
                );
                if let Some(lim) = limiter {
                    lim_ws.compute(mesh, lim, &v_prev, &grad_fx, &grad_fy, &grad_fz, |pid| {
                        fixed_val(v_bcs_ref, pid)
                    });
                }
            }
            for c in 0..nc {
                src_buf[c] = -grad_p_y[c];
            }
            let psi_opt = limiter.map(|_| lim_ws.psi.as_slice());
            assemble_scalar_transport_with_limiter(
                mesh,
                &metrics,
                &sol.mass_flux,
                cfg.mu,
                cfg.convection_scheme,
                &v_prev,
                &grad_fx,
                &grad_fy,
                &grad_fz,
                psi_opt,
                v_bcs_ref,
                Some(&src_buf),
                &mut u_mat,
            );
            if let Some(axi) = &mesh.axisym {
                for c in 0..nc {
                    let r_p = axi.cell_r[c].max(1e-12);
                    u_mat.diag[c] += cfg.mu * mesh.cell_volumes[c] / (r_p * r_p);
                }
            }
            add_time_term(
                mesh,
                cfg.rho,
                inv_dt,
                diag_time_factor,
                use_bdf2,
                &v_n,
                &v_nm1,
                &mut u_mat,
            );
            if urf_u < 1.0 {
                u_mat.apply_implicit_relaxation(&v_prev, urf_u, None);
            }
            let res_v = u_mat.fvm_scaled_residual(owners, neighbors, &v_prev, &mut res_buf);
            let _ =
                lin_ws.solve_bicgstab(&u_mat, owners, neighbors, &mut sol.velocity.y, base_u_solve);

            let mut res_w = 0.0_f64;
            if cfg.solve_z_momentum {
                if need_field_grad {
                    wls_w.compute(
                        mesh,
                        &w_prev,
                        |pid| fixed_val(&w_bcs, pid),
                        &mut grad_fx,
                        &mut grad_fy,
                        &mut grad_fz,
                    );
                    if let Some(lim) = limiter {
                        lim_ws.compute(mesh, lim, &w_prev, &grad_fx, &grad_fy, &grad_fz, |pid| {
                            fixed_val(&w_bcs, pid)
                        });
                    }
                }
                for c in 0..nc {
                    src_buf[c] = -grad_p_z[c];
                }
                let psi_opt = limiter.map(|_| lim_ws.psi.as_slice());
                assemble_scalar_transport_with_limiter(
                    mesh,
                    &metrics,
                    &sol.mass_flux,
                    cfg.mu,
                    cfg.convection_scheme,
                    &w_prev,
                    &grad_fx,
                    &grad_fy,
                    &grad_fz,
                    psi_opt,
                    &w_bcs,
                    Some(&src_buf),
                    &mut u_mat,
                );
                add_time_term(
                    mesh,
                    cfg.rho,
                    inv_dt,
                    diag_time_factor,
                    use_bdf2,
                    &w_n,
                    &w_nm1,
                    &mut u_mat,
                );
                if urf_u < 1.0 {
                    u_mat.apply_implicit_relaxation(&w_prev, urf_u, None);
                }
                res_w = u_mat.fvm_scaled_residual(owners, neighbors, &w_prev, &mut res_buf);
                let _ = lin_ws.solve_bicgstab(
                    &u_mat,
                    owners,
                    neighbors,
                    &mut sol.velocity.z,
                    base_u_solve,
                );
            }

            // --- Inner PISO pressure-correction loop ---
            for _corr in 0..n_piso {
                if let Some(axi) = &mesh.axisym {
                    compute_axisym_pressure_gradient(
                        mesh,
                        axi,
                        &sol.pressure.values,
                        &bcs.pressure,
                        false,
                        &mut grad_p_x,
                        &mut grad_p_y,
                        &mut grad_p_z,
                    );
                } else {
                    wls_p.compute(
                        mesh,
                        &sol.pressure.values,
                        |pid| match bcs.pressure.get(pid).copied() {
                            Some(PressureBc::FixedValue(v)) => Some(v),
                            _ => None,
                        },
                        &mut grad_p_x,
                        &mut grad_p_y,
                        &mut grad_p_z,
                    );
                }
                compute_rhie_chow_flux(
                    mesh,
                    &metrics,
                    cfg.rho,
                    &sol.velocity,
                    &sol.pressure.values,
                    &grad_p_x,
                    &grad_p_y,
                    &grad_p_z,
                    &d_cell,
                    vel_bcs_ref,
                    &mut sol.mass_flux,
                );
                assemble_pressure_correction(
                    mesh,
                    &metrics,
                    cfg.rho,
                    &d_cell,
                    &sol.mass_flux,
                    &bcs.pressure,
                    has_fixed_p,
                    &mut p_mat,
                );

                p_prime.fill(0.0);
                let _ = lin_ws.solve_pcg(&p_mat, owners, neighbors, &mut p_prime, base_p_solve);

                // Optional non-orthogonal p' correction sweeps
                for _no in 0..cfg.n_non_ortho_correctors {
                    if !has_non_ortho {
                        break;
                    }
                    wls_p.compute(
                        mesh,
                        &p_prime,
                        |pid| match bcs.pressure.get(pid).copied() {
                            Some(PressureBc::FixedValue(_)) => Some(0.0),
                            _ => None,
                        },
                        &mut grad_pp_x,
                        &mut grad_pp_y,
                        &mut grad_pp_z,
                    );
                    assemble_pressure_correction(
                        mesh,
                        &metrics,
                        cfg.rho,
                        &d_cell,
                        &sol.mass_flux,
                        &bcs.pressure,
                        has_fixed_p,
                        &mut p_mat,
                    );
                    for f in 0..ni {
                        let p_id = owners[f];
                        let n_id = neighbors[f];
                        let w = mesh.weights[f];
                        let omw = 1.0 - w;
                        let df = w * d_cell[p_id] + omw * d_cell[n_id];
                        let gpx = w * grad_pp_x[p_id] + omw * grad_pp_x[n_id];
                        let gpy = w * grad_pp_y[p_id] + omw * grad_pp_y[n_id];
                        let gpz = w * grad_pp_z[p_id] + omw * grad_pp_z[n_id];
                        let non_ortho = cfg.rho
                            * df
                            * (gpx * metrics.tf_x[f]
                                + gpy * metrics.tf_y[f]
                                + gpz * metrics.tf_z[f]);
                        p_mat.rhs[p_id] += non_ortho;
                        p_mat.rhs[n_id] -= non_ortho;
                    }
                    if !has_fixed_p {
                        p_mat.pin_cell_symmetric(owners, neighbors, 0, 0.0);
                    }
                    let _ = lin_ws.solve_pcg(&p_mat, owners, neighbors, &mut p_prime, base_p_solve);
                }

                correct_mass_flux(
                    mesh,
                    &metrics,
                    cfg.rho,
                    &d_cell,
                    &p_prime,
                    &bcs.pressure,
                    &mut sol.mass_flux,
                );
                if let Some(axi) = &mesh.axisym {
                    compute_axisym_pressure_gradient(
                        mesh,
                        axi,
                        &p_prime,
                        &bcs.pressure,
                        true,
                        &mut grad_pp_x,
                        &mut grad_pp_y,
                        &mut grad_pp_z,
                    );
                } else {
                    wls_p.compute(
                        mesh,
                        &p_prime,
                        |pid| match bcs.pressure.get(pid).copied() {
                            Some(PressureBc::FixedValue(_)) => Some(0.0),
                            _ => None,
                        },
                        &mut grad_pp_x,
                        &mut grad_pp_y,
                        &mut grad_pp_z,
                    );
                }
                for c in 0..nc {
                    sol.velocity.x[c] -= d_cell[c] * grad_pp_x[c];
                    sol.velocity.y[c] -= d_cell[c] * grad_pp_y[c];
                    if cfg.solve_z_momentum {
                        sol.velocity.z[c] -= d_cell[c] * grad_pp_z[c];
                    }
                    sol.pressure.values[c] += urf_p * p_prime[c];
                }
                if !has_fixed_p {
                    let p_ref = sol.pressure.values[0];
                    for val in &mut sol.pressure.values {
                        *val -= p_ref;
                    }
                }
            }

            // --- Energy step ---
            let mut res_t = 0.0_f64;
            if cfg.solve_energy {
                t_prev.copy_from_slice(&t_field.values);
                if need_field_grad {
                    wls_t.compute(
                        mesh,
                        &t_prev,
                        |pid| fixed_val(&t_bcs, pid),
                        &mut grad_fx,
                        &mut grad_fy,
                        &mut grad_fz,
                    );
                    if let Some(lim) = limiter {
                        lim_ws.compute(mesh, lim, &t_prev, &grad_fx, &grad_fy, &grad_fz, |pid| {
                            fixed_val(&t_bcs, pid)
                        });
                    }
                }
                let psi_opt = limiter.map(|_| lim_ws.psi.as_slice());
                assemble_scalar_transport_with_limiter(
                    mesh,
                    &metrics,
                    &sol.mass_flux,
                    alpha_thermal,
                    cfg.convection_scheme,
                    &t_prev,
                    &grad_fx,
                    &grad_fy,
                    &grad_fz,
                    psi_opt,
                    &t_bcs,
                    None,
                    &mut t_mat,
                );
                add_time_term(
                    mesh,
                    cfg.rho,
                    inv_dt,
                    diag_time_factor,
                    use_bdf2,
                    &t_n,
                    &t_nm1,
                    &mut t_mat,
                );
                res_t = t_mat.fvm_scaled_residual(owners, neighbors, &t_prev, &mut res_buf);
                let _ = lin_ws.solve_bicgstab(
                    &t_mat,
                    owners,
                    neighbors,
                    &mut t_field.values,
                    base_u_solve,
                );
            }

            final_res = res_u.max(res_v).max(res_w).max(res_t);
            if n_outer > 1 && outer >= 1 && final_res <= cfg.outer_tolerance {
                break;
            }
        }

        // Compute step Courant number and mass imbalance
        let cfl = compute_max_cfl(mesh, cfg.rho, cfg.dt, &sol.mass_flux, &mut cell_div);
        if cfl > max_cfl {
            max_cfl = cfl;
        }
        let (imb, _) = compute_mass_imbalance(mesh, &sol.mass_flux, &mut cell_div, has_fixed_p);
        final_mass_imb = imb;
        if imb > max_mass_imb {
            max_mass_imb = imb;
        }

        if cfg.solve_energy {
            sol.temperature = Some(t_field.clone());
        }
        on_step(step, time, &sol)?;
        if cfg.solve_energy {
            sol.temperature = None;
        }

        // Roll time levels
        std::mem::swap(&mut u_nm1, &mut u_n);
        u_n.copy_from_slice(&sol.velocity.x);
        std::mem::swap(&mut v_nm1, &mut v_n);
        v_n.copy_from_slice(&sol.velocity.y);
        if cfg.solve_z_momentum {
            std::mem::swap(&mut w_nm1, &mut w_n);
            w_n.copy_from_slice(&sol.velocity.z);
        }
        if cfg.solve_energy {
            std::mem::swap(&mut t_nm1, &mut t_n);
            t_n.copy_from_slice(&t_field.values);
        }
    }

    if cfg.solve_energy {
        sol.temperature = Some(t_field);
    }

    Ok((
        sol,
        TransientReport {
            steps: cfg.n_steps,
            final_time: cfg.n_steps as f64 * cfg.dt,
            max_cfl,
            max_mass_imbalance: max_mass_imb,
            final_mass_imbalance: final_mass_imb,
            final_residual: final_res,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn add_time_term(
    mesh: &Mesh,
    rho: f64,
    inv_dt: f64,
    diag_time_factor: f64,
    use_bdf2: bool,
    phi_n: &[f64],
    phi_nm1: &[f64],
    mat: &mut LduMatrix,
) {
    for c in 0..mesh.n_cells {
        let a_t = rho * mesh.cell_volumes[c] * inv_dt;
        mat.diag[c] += diag_time_factor * a_t;
        if use_bdf2 {
            mat.rhs[c] += a_t * (2.0 * phi_n[c] - 0.5 * phi_nm1[c]);
        } else {
            mat.rhs[c] += a_t * phi_n[c];
        }
    }
}

fn compute_max_cfl(
    mesh: &Mesh,
    rho: f64,
    dt: f64,
    mass_flux: &[f64],
    flux_abs_sum: &mut [f64],
) -> f64 {
    flux_abs_sum.fill(0.0);
    let ni = mesh.n_internal_faces;
    for f in 0..ni {
        let am = mass_flux[f].abs();
        flux_abs_sum[mesh.owner[f]] += am;
        flux_abs_sum[mesh.neighbor[f]] += am;
    }
    for f in ni..mesh.n_faces() {
        flux_abs_sum[mesh.owner[f]] += mass_flux[f].abs();
    }
    let factor = 0.5 * dt / rho;
    let mut max_cfl = 0.0_f64;
    for (c, &fs) in flux_abs_sum.iter().enumerate() {
        let cfl = factor * fs / mesh.cell_volumes[c];
        if cfl > max_cfl {
            max_cfl = cfl;
        }
    }
    max_cfl
}

fn fixed_val(bcs: &[ScalarBoundaryCondition], pid: usize) -> Option<f64> {
    match bcs.get(pid).copied() {
        Some(ScalarBoundaryCondition::FixedValue(v)) => Some(v),
        _ => None,
    }
}

/// Build component-aware velocity BCs so axis-aligned `Symmetry` planes enforce zero normal
/// velocity while keeping tangential velocity zero-gradient.
#[allow(clippy::type_complexity)]
pub(crate) fn build_component_bcs(
    mesh: &Mesh,
    bcs: &BoundarySet,
) -> (
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    Vec<ScalarBoundaryCondition>,
    Vec<ScalarBoundaryCondition>,
    Vec<ScalarBoundaryCondition>,
) {
    let np = mesh.patches.len();
    let mut dx = Vec::with_capacity(np);
    let mut dy = Vec::with_capacity(np);
    let mut dz = Vec::with_capacity(np);
    let mut ub = Vec::with_capacity(np);
    let mut vb = Vec::with_capacity(np);
    let mut wb = Vec::with_capacity(np);

    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = bcs
            .velocity
            .get(pid)
            .copied()
            .unwrap_or(VelocityBc::Symmetry);
        match bc {
            VelocityBc::Fixed(vel) => {
                dx.push(true);
                dy.push(true);
                dz.push(true);
                ub.push(ScalarBoundaryCondition::FixedValue(vel[0]));
                vb.push(ScalarBoundaryCondition::FixedValue(vel[1]));
                wb.push(ScalarBoundaryCondition::FixedValue(vel[2]));
            }
            VelocityBc::ZeroGradient => {
                dx.push(false);
                dy.push(false);
                dz.push(false);
                ub.push(ScalarBoundaryCondition::ZeroGradient);
                vb.push(ScalarBoundaryCondition::ZeroGradient);
                wb.push(ScalarBoundaryCondition::ZeroGradient);
            }
            VelocityBc::Symmetry => {
                if let Some(axi) = &mesh.axisym {
                    if axi.is_axis_patch[pid] {
                        // Axis of symmetry at r = 0: u_r = 0, du_x/dr = 0, dw/dr = 0.
                        dx.push(false);
                        dy.push(true);
                        dz.push(false);
                        ub.push(ScalarBoundaryCondition::ZeroGradient);
                        vb.push(ScalarBoundaryCondition::FixedValue(0.0));
                        wb.push(ScalarBoundaryCondition::ZeroGradient);
                        continue;
                    }
                    if axi.is_empty_patch[pid] {
                        dx.push(false);
                        dy.push(false);
                        dz.push(false);
                        ub.push(ScalarBoundaryCondition::ZeroGradient);
                        vb.push(ScalarBoundaryCondition::ZeroGradient);
                        wb.push(ScalarBoundaryCondition::ZeroGradient);
                        continue;
                    }
                }
                if patch.start < patch.end {
                    let f = patch.start;
                    let mag = mesh.face_area_mag[f].max(1e-30);
                    let nx = (mesh.face_areas_x[f] / mag).abs();
                    let ny = (mesh.face_areas_y[f] / mag).abs();
                    let nz = (mesh.face_areas_z[f] / mag).abs();
                    if nx > 0.99 {
                        dx.push(true);
                        dy.push(false);
                        dz.push(false);
                        ub.push(ScalarBoundaryCondition::FixedValue(0.0));
                        vb.push(ScalarBoundaryCondition::ZeroGradient);
                        wb.push(ScalarBoundaryCondition::ZeroGradient);
                    } else if ny > 0.99 {
                        dx.push(false);
                        dy.push(true);
                        dz.push(false);
                        ub.push(ScalarBoundaryCondition::ZeroGradient);
                        vb.push(ScalarBoundaryCondition::FixedValue(0.0));
                        wb.push(ScalarBoundaryCondition::ZeroGradient);
                    } else if nz > 0.99 {
                        dx.push(false);
                        dy.push(false);
                        dz.push(true);
                        ub.push(ScalarBoundaryCondition::ZeroGradient);
                        vb.push(ScalarBoundaryCondition::ZeroGradient);
                        wb.push(ScalarBoundaryCondition::FixedValue(0.0));
                    } else {
                        dx.push(false);
                        dy.push(false);
                        dz.push(false);
                        ub.push(ScalarBoundaryCondition::ZeroGradient);
                        vb.push(ScalarBoundaryCondition::ZeroGradient);
                        wb.push(ScalarBoundaryCondition::ZeroGradient);
                    }
                } else {
                    dx.push(false);
                    dy.push(false);
                    dz.push(false);
                    ub.push(ScalarBoundaryCondition::ZeroGradient);
                    vb.push(ScalarBoundaryCondition::ZeroGradient);
                    wb.push(ScalarBoundaryCondition::ZeroGradient);
                }
            }
        }
    }
    (dx, dy, dz, ub, vb, wb)
}
