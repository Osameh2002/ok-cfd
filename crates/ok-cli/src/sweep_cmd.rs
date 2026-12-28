//! Automated 1D parametric sweep CLI command (`ok-cfd sweep`).

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use ok_core::sha256_hex;
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_io::{
    parse_sweep_values, write_sweep_outputs, SweepCaseKind, SweepParamKind, SweepRow, SweepSpec,
};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_bfs_2d, generate_channel_block_2d, generate_elbow_90_2d, generate_nozzle_diffuser_2d,
    generate_pipe_axisymmetric_2d, generate_rect_2d, generate_rect_2d_stretched,
    ChannelBlockParams, Elbow90Params, Mesh, NozzleDiffuserParams,
};
use ok_solver::{
    compute_pressure_drop_and_darcy_f, BoussinesqConfig, SimpleConfig, SimpleSolver, SstConfig,
    SstSolver,
};

const RELEASE_LABEL: &str = "v1.0.0-rc2";

#[allow(clippy::too_many_arguments)]
pub fn run_sweep_command(
    case_raw: &str,
    param_raw: &str,
    values_raw: &str,
    out_dir: &Path,
    base_n: usize,
    base_param: f64,
    max_iters: usize,
    tol: f64,
) -> ExitCode {
    let case = match SweepCaseKind::parse(case_raw) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let param = match SweepParamKind::parse(param_raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let values = match parse_sweep_values(values_raw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let spec = SweepSpec {
        case,
        param,
        values,
        base_grid_n: base_n,
        base_param,
        max_iters,
        tol,
    };
    if let Err(e) = spec.validate() {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    println!(
        "SWEEP_START case={} param={} points={} base_n={}",
        spec.case.as_str(),
        spec.param.as_str(),
        spec.values.len(),
        spec.base_grid_n
    );

    let mut rows = Vec::with_capacity(spec.values.len());
    for &val in &spec.values {
        match execute_sweep_point(&spec, val) {
            Ok(row) => {
                println!(
                    "  SWEEP_ROW {}={:.4e} | cells={} | iters={} | conv={} | mass={:.2e} | max_u={:.4} | dP={} | f={} | Nu={} | xr/H={} | ms={:.1}",
                    spec.param.as_str(),
                    row.param_value,
                    row.n_cells,
                    row.iters,
                    row.converged,
                    row.mass_imbalance,
                    row.max_u,
                    row.dp.map_or("—".to_owned(), |v| format!("{v:.4}")),
                    row.friction_factor.map_or("—".to_owned(), |v| format!("{v:.4}")),
                    row.nu_avg.map_or("—".to_owned(), |v| format!("{v:.4}")),
                    row.xr_over_h.map_or("—".to_owned(), |v| format!("{v:.4}")),
                    row.elapsed_ms
                );
                rows.push(row);
            }
            Err(e) => {
                eprintln!(
                    "FAILED: sweep point {}={val} error: {e}",
                    spec.param.as_str()
                );
                return ExitCode::FAILURE;
            }
        }
    }

    match write_sweep_outputs(&spec, &rows, out_dir, RELEASE_LABEL) {
        Ok((csv_p, fa_p, en_p)) => {
            println!("SWEEP_CSV: {}", csv_p.display());
            println!("SWEEP_HTML_FA: {}", fa_p.display());
            println!("SWEEP_HTML_EN: {}", en_p.display());
            println!("SWEEP_DONE=PASS (rows={})", rows.len());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("FAILED: could not write sweep outputs: {e}");
            ExitCode::FAILURE
        }
    }
}

fn default_channel_bcs(mesh: &Mesh, u_in: f64, q_flux: Option<f64>) -> BoundarySet {
    let mut vb = Vec::with_capacity(mesh.patches.len());
    let mut pb = Vec::with_capacity(mesh.patches.len());
    let mut tb = Vec::with_capacity(mesh.patches.len());
    for patch in &mesh.patches {
        let low = patch.name.to_ascii_lowercase();
        if low.contains("inlet") {
            vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
            pb.push(PressureBc::ZeroGradient);
            tb.push(ThermalBc::FixedTemperature(300.0));
        } else if low.contains("outlet") {
            vb.push(VelocityBc::ZeroGradient);
            pb.push(PressureBc::FixedValue(0.0));
            tb.push(ThermalBc::Adiabatic);
        } else if low.contains("axis") || low.contains("symmetry") || low.contains("front") {
            vb.push(VelocityBc::Symmetry);
            pb.push(PressureBc::ZeroGradient);
            tb.push(ThermalBc::Adiabatic);
        } else {
            vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
            pb.push(PressureBc::ZeroGradient);
            if let Some(q) = q_flux {
                tb.push(ThermalBc::FixedHeatFlux(q));
            } else {
                tb.push(ThermalBc::Adiabatic);
            }
        }
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

pub fn execute_sweep_point(spec: &SweepSpec, value: f64) -> Result<SweepRow, String> {
    let t0 = Instant::now();
    let n = if spec.param == SweepParamKind::GridN {
        value.round() as usize
    } else {
        spec.base_grid_n
    };
    let u_in = if spec.param == SweepParamKind::UIn {
        value
    } else {
        1.0
    };
    let q_flux = if spec.param == SweepParamKind::QFlux {
        Some(value)
    } else {
        None
    };
    let re_or_ra = if matches!(spec.param, SweepParamKind::Re | SweepParamKind::Ra) {
        value
    } else {
        spec.base_param
    };
    let sha = sha256_hex(
        format!(
            "sweep_{}_{}_{value}",
            spec.case.as_str(),
            spec.param.as_str()
        )
        .as_bytes(),
    );

    match spec.case {
        SweepCaseKind::Poiseuille => {
            let h = 0.1_f64;
            let lx = 1.0_f64;
            let dh = 2.0 * h;
            let re = if spec.param == SweepParamKind::Re {
                value
            } else if spec.param == SweepParamKind::UIn {
                value * dh / 0.01
            } else {
                20.0
            };
            let mu = (1.0 * u_in * dh / re.max(1.0)).max(1e-6);
            let mesh = generate_rect_2d((n * 5 / 2).max(16), n.max(8), lx, h)
                .map_err(|e| e.to_string())?;
            let bcs = default_channel_bcs(&mesh, u_in, q_flux);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1005.0,
                k: 0.026,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: q_flux.is_some(),
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "sweep_pois",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let dm = compute_pressure_drop_and_darcy_f(&mesh, &sol, 1.0, mu, dh);
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: dm.map(|d| d.delta_p),
                friction_factor: dm.map(|d| d.f_darcy),
                max_u,
                nu_avg: None,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::PipeAxisym => {
            let radius = 0.05_f64;
            let diam = 2.0 * radius;
            let lx = 2.5_f64;
            let re = if spec.param == SweepParamKind::Re {
                value
            } else {
                20.0
            };
            let mu = (1.0 * u_in * diam / re.max(1.0)).max(1e-6);
            let mesh =
                generate_pipe_axisymmetric_2d(lx, radius, (n * 5 / 2).max(20), n.max(8), 0.0)
                    .map_err(|e| e.to_string())?;
            let bcs = default_channel_bcs(&mesh, u_in, q_flux);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1.0,
                k: 0.05,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: q_flux.is_some(),
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "sweep_pipe",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let dm = compute_pressure_drop_and_darcy_f(&mesh, &sol, 1.0, mu, diam);
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: dm.map(|d| d.delta_p),
                friction_factor: dm.map(|d| d.f_darcy),
                max_u,
                nu_avg: None,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::DeVahlDavis => {
            let ra = re_or_ra.max(1.0);
            let pr = 0.71_f64;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            let mesh = if ra >= 1e5 && n >= 32 {
                generate_rect_2d_stretched(n, n, 1.0, 1.0, 1.6).map_err(|e| e.to_string())?
            } else {
                generate_rect_2d(n.max(12), n.max(12), 1.0, 1.0).map_err(|e| e.to_string())?
            };
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "inlet" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        tb.push(ThermalBc::FixedTemperature(1.0));
                    }
                    "outlet" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        tb.push(ThermalBc::FixedTemperature(0.0));
                    }
                    "wall_bottom" | "wall_top" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        tb.push(ThermalBc::Adiabatic);
                    }
                    _ => {
                        vb.push(VelocityBc::Symmetry);
                        tb.push(ThermalBc::Adiabatic);
                    }
                }
                pb.push(PressureBc::ZeroGradient);
            }
            let bcs = BoundarySet {
                velocity: vb,
                pressure: pb,
                thermal: tb,
            };
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1.0,
                k,
                max_iterations: spec.max_iters.max(2000),
                residual_tolerance: spec.tol,
                urf_u: if ra >= 1e5 { 0.4 } else { 0.55 },
                urf_p: if ra >= 1e5 { 0.15 } else { 0.25 },
                urf_t: if ra >= 1e5 { 0.75 } else { 0.85 },
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: true,
                boussinesq: Some(BoussinesqConfig {
                    gravity: [0.0, -1.0, 0.0],
                    beta: 1.0,
                    t_ref: 0.5,
                }),
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 0.5,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "sweep_dvd",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let nu = sol
                .temperature
                .as_ref()
                .and_then(|tf| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
                .map(|q| q / k);
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: None,
                friction_factor: None,
                max_u,
                nu_avg: nu,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::Cavity => {
            let re = re_or_ra.max(1.0);
            let mu = (1.0 * u_in / re).max(1e-6);
            let mesh =
                generate_rect_2d(n.max(12), n.max(12), 1.0, 1.0).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "wall_top" => vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0])),
                    "inlet" | "outlet" | "wall_bottom" => vb.push(VelocityBc::Fixed([0.0; 3])),
                    _ => vb.push(VelocityBc::Symmetry),
                }
                pb.push(PressureBc::ZeroGradient);
                tb.push(ThermalBc::Adiabatic);
            }
            let bcs = BoundarySet {
                velocity: vb,
                pressure: pb,
                thermal: tb,
            };
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1005.0,
                k: 0.026,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "sweep_cavity",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: None,
                friction_factor: None,
                max_u,
                nu_avg: None,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::Bfs => {
            let re = if spec.param == SweepParamKind::Re {
                value
            } else {
                36_000.0
            };
            let ny = n.max(12);
            let mesh = generate_bfs_2d(1.0, 2.0, 4.0, 18.0, ny / 2, ny * 2, ny / 2, ny, 0.0)
                .map_err(|e| e.to_string())?;
            let mu = (1.0 * u_in * 1.0 / re.max(100.0)).max(1e-7);
            let bcs = default_channel_bcs(&mesh, u_in, None);
            let cfg = SstConfig {
                rho: 1.0,
                mu,
                k_inlet: 1.5 * (0.03 * u_in).powi(2),
                omega_inlet: 5.0 * u_in,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol.max(1e-5),
                urf_u: 0.45,
                urf_p: 0.2,
                urf_turb: 0.4,
                initial_velocity: [u_in, 0.0, 0.0],
                wall_patches: vec![
                    "wall_bottom".to_owned(),
                    "wall_step".to_owned(),
                    "wall_top".to_owned(),
                ],
                log_every: None,
            };
            let (sol, rep) = SstSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 }),
                ConvectionScheme::Upwind,
                Preconditioner::Amg,
                "sweep_bfs",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let xr = SstSolver::bfs_reattachment_x(&mesh, &sol);
            let max_u = sol
                .flow
                .velocity
                .x
                .iter()
                .zip(sol.flow.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: None,
                friction_factor: None,
                max_u,
                nu_avg: None,
                xr_over_h: xr,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        SweepCaseKind::Diffuser
        | SweepCaseKind::CdNozzle
        | SweepCaseKind::Elbow90
        | SweepCaseKind::ChannelBlock => {
            let mesh = match spec.case {
                SweepCaseKind::Diffuser => {
                    let p = NozzleDiffuserParams {
                        nx: (n * 2).max(16),
                        ny: n.max(8),
                        ..Default::default()
                    };
                    generate_nozzle_diffuser_2d(&p).map_err(|e| e.to_string())?
                }
                SweepCaseKind::CdNozzle => {
                    let p = NozzleDiffuserParams {
                        throat_height: Some(0.12),
                        outlet_height: 0.20,
                        nx: (n * 2).max(16),
                        ny: n.max(8),
                        ..Default::default()
                    };
                    generate_nozzle_diffuser_2d(&p).map_err(|e| e.to_string())?
                }
                SweepCaseKind::Elbow90 => {
                    let p = Elbow90Params {
                        n_bend: n.max(12),
                        ..Default::default()
                    };
                    generate_elbow_90_2d(&p).map_err(|e| e.to_string())?
                }
                _ => {
                    let p = ChannelBlockParams {
                        nx: (n * 2).max(24),
                        ny: n.max(12),
                        ..Default::default()
                    };
                    generate_channel_block_2d(&p).map_err(|e| e.to_string())?
                }
            };
            let mu = if spec.param == SweepParamKind::Re {
                (1.0 * u_in * 0.2 / value.max(1.0)).max(1e-6)
            } else {
                0.01
            };
            let bcs = default_channel_bcs(&mesh, u_in, q_flux);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1005.0,
                k: 0.026,
                max_iterations: spec.max_iters,
                residual_tolerance: spec.tol,
                urf_u: 0.65,
                urf_p: 0.25,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: q_flux.is_some(),
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "sweep_param",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let dm = compute_pressure_drop_and_darcy_f(&mesh, &sol, 1.0, mu, 0.2);
            let max_u = sol
                .velocity
                .x
                .iter()
                .zip(sol.velocity.y.iter())
                .map(|(u, v)| (u * u + v * v).sqrt())
                .fold(0.0_f64, f64::max);
            Ok(SweepRow {
                param_value: value,
                n_cells: mesh.n_cells,
                iters: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                dp: dm.map(|d| d.delta_p),
                friction_factor: None,
                max_u,
                nu_avg: None,
                xr_over_h: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
    }
}
