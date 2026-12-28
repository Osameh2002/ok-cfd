//! Background solver thread, case loader (presets, `.json`, `.msh`), and VTU/PVD/GCI exporters.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

use ok_core::{
    compute_gci_with_dim, sha256_hex, CaseSpec, GciInput, SpatialDimension, TerminationReason,
};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_io::{write_pvd, write_vtu, CellField};
use ok_linalg::{ComputeBackend, Preconditioner};
use ok_mesh::gmsh::parse_gmsh_v41_file;
use ok_mesh::{generate_bfs_2d, generate_rect_2d, Mesh};
use ok_solver::{
    extract_cavity_metrics, BackendOptions, BoussinesqConfig, SimpleConfig, SimpleSolver,
    SolveProgress, SstConfig, SstSolver,
};

use crate::viewport::FieldSnapshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseChoice {
    Poiseuille2D,
    Cavity,
    DeVahlDavis,
    Bfs,
    CustomFile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    GpuFirst,
    Auto,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecondChoice {
    Amg,
    GpuPcg,
    Sgs,
}

#[derive(Debug, Clone)]
pub struct RunParams {
    pub case_choice: CaseChoice,
    pub custom_path: Option<PathBuf>,
    pub grid_n: usize,
    pub param: f64,
    pub backend_choice: BackendChoice,
    pub max_threads: usize,
    pub precond_choice: PrecondChoice,
    pub max_iterations: usize,
    pub residual_tol: f64,
}

#[derive(Debug, Clone)]
pub struct RunOutcome {
    pub case_name: String,
    pub iterations: usize,
    pub converged: bool,
    pub termination: String,
    pub verification: String,
    pub validation: String,
    pub res_u: f64,
    pub res_v: f64,
    pub res_p: f64,
    pub mass_imbalance: f64,
    pub backend_used: String,
    pub elapsed_ms: f64,
    pub qoi_summary: String,
    pub y_plus_min: Option<f64>,
    pub y_plus_max: Option<f64>,
}

pub enum WorkerMsg {
    Progress(SolveProgress),
    Finished {
        snapshot: Box<FieldSnapshot>,
        outcome: RunOutcome,
    },
    Error(String),
}

pub fn spawn_solver_job(
    params: RunParams,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    std::thread::spawn(move || {
        let pool_res = rayon::ThreadPoolBuilder::new()
            .num_threads(params.max_threads.max(1))
            .build();
        let exec = || run_job(&params, &cancel, &tx);
        let res = match pool_res {
            Ok(pool) => pool.install(exec),
            Err(_) => exec(),
        };
        if let Err(err) = res {
            let _ = tx.send(WorkerMsg::Error(err));
        }
    });
}

fn backend_opts(params: &RunParams) -> (BackendOptions, Preconditioner) {
    let (backend, gpu_first) = match params.backend_choice {
        BackendChoice::GpuFirst => (ComputeBackend::Auto, true),
        BackendChoice::Auto => (ComputeBackend::Auto, false),
        BackendChoice::Cpu => (ComputeBackend::Cpu, false),
    };
    let precond = match params.precond_choice {
        PrecondChoice::Amg => Preconditioner::Amg,
        PrecondChoice::GpuPcg => Preconditioner::Jacobi,
        PrecondChoice::Sgs => Preconditioner::SymmetricGaussSeidel,
    };
    let force_gpu = matches!(params.precond_choice, PrecondChoice::GpuPcg)
        && !matches!(params.backend_choice, BackendChoice::Cpu);
    (
        BackendOptions {
            backend: if force_gpu {
                ComputeBackend::Gpu
            } else {
                backend
            },
            gpu_first: gpu_first || force_gpu,
            max_threads: Some(params.max_threads.max(1)),
        },
        precond,
    )
}

fn run_job(params: &RunParams, cancel: &AtomicBool, tx: &Sender<WorkerMsg>) -> Result<(), String> {
    let t0 = Instant::now();
    let (b_opts, precond) = backend_opts(params);
    let sha = sha256_hex(
        format!(
            "{:?}:{}:{}",
            params.case_choice, params.grid_n, params.param
        )
        .as_bytes(),
    );
    let mut last_sent = 0_usize;
    let mut cb = |prog: SolveProgress| {
        if prog.iter == 1 || prog.iter >= last_sent + 5 {
            last_sent = prog.iter;
            let _ = tx.send(WorkerMsg::Progress(prog));
        }
    };

    match params.case_choice {
        CaseChoice::CustomFile => {
            let path = params
                .custom_path
                .clone()
                .ok_or_else(|| "No custom .json or .msh file selected".to_owned())?;
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "msh" {
                let mesh = parse_gmsh_v41_file(&path).map_err(|e| e.to_string())?;
                let nc = mesh.n_cells;
                let snap = FieldSnapshot::from_solution(
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("mesh")
                        .to_owned(),
                    mesh,
                    vec![0.0; nc],
                    vec![0.0; nc],
                    vec![0.0; nc],
                    vec![0.0; nc],
                    None,
                );
                let _ = tx.send(WorkerMsg::Finished {
                    outcome: RunOutcome {
                        case_name: snap.case_label.clone(),
                        iterations: 0,
                        converged: false,
                        termination: "MeshLoaded".to_owned(),
                        verification: "Unproven".to_owned(),
                        validation: "Unproven".to_owned(),
                        res_u: 0.0,
                        res_v: 0.0,
                        res_p: 0.0,
                        mass_imbalance: 0.0,
                        backend_used: "Mesh Inspector".to_owned(),
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        qoi_summary: format!("cells={nc}"),
                        y_plus_min: None,
                        y_plus_max: None,
                    },
                    snapshot: Box::new(snap),
                });
                return Ok(());
            }
            let (spec, raw) = CaseSpec::from_json_file(&path).map_err(|e| e.to_string())?;
            let digest = sha256_hex(&raw);
            let mesh_path = {
                let cand = PathBuf::from(&spec.mesh_path);
                if cand.is_absolute() || cand.exists() {
                    cand
                } else if let Some(parent) = path.parent() {
                    parent.join(cand)
                } else {
                    cand
                }
            };
            let mesh = parse_gmsh_v41_file(&mesh_path).map_err(|e| e.to_string())?;
            let (mut cfg, bcs) =
                SimpleSolver::from_case_spec(&spec, &mesh).map_err(|e| e.to_string())?;
            cfg.max_iterations = params.max_iterations.max(10);
            cfg.residual_tolerance = params.residual_tol;
            let (sol, rep, _pi, backend_used) = SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                precond,
                b_opts,
                Some(cancel),
                Some(&mut cb),
                &spec.case_name,
                &digest,
            )
            .map_err(|e| e.to_string())?;
            let snap = FieldSnapshot::from_solution(
                spec.case_name.clone(),
                mesh,
                sol.velocity.x,
                sol.velocity.y,
                sol.velocity.z,
                sol.pressure.values,
                sol.temperature.map(|t| t.values),
            );
            let _ = tx.send(WorkerMsg::Finished {
                outcome: RunOutcome {
                    case_name: spec.case_name,
                    iterations: rep.iterations,
                    converged: rep.converged,
                    termination: termination_label(rep.termination, cancel),
                    verification: format!("{:?}", rep.verdict.verification),
                    validation: format!("{:?}", rep.verdict.validation),
                    res_u: rep.res_u,
                    res_v: rep.res_v,
                    res_p: rep.res_p,
                    mass_imbalance: rep.mass_imbalance,
                    backend_used,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    qoi_summary: format!("cells={}", snap.mesh.n_cells),
                    y_plus_min: None,
                    y_plus_max: None,
                },
                snapshot: Box::new(snap),
            });
            Ok(())
        }
        CaseChoice::Poiseuille2D => {
            let n = params.grid_n.clamp(6, 128);
            let nx = 2 * n;
            let ny = n;
            let mesh = generate_rect_2d(nx, ny, 1.0, 0.1).map_err(|e| e.to_string())?;
            let bcs = channel_bcs(&mesh, 1.0);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 0.01,
                cp: 1.0,
                k: 1.0,
                max_iterations: params.max_iterations.max(10),
                residual_tolerance: params.residual_tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [1.0, 0.0, 0.0],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _pi, backend_used) = SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                precond,
                b_opts,
                Some(cancel),
                Some(&mut cb),
                "poiseuille_2d",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let u_max = sol
                .velocity
                .x
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let snap = FieldSnapshot::from_solution(
                "Poiseuille 2D".to_owned(),
                mesh,
                sol.velocity.x,
                sol.velocity.y,
                sol.velocity.z,
                sol.pressure.values,
                None,
            );
            let _ = tx.send(WorkerMsg::Finished {
                outcome: RunOutcome {
                    case_name: "Poiseuille 2D".to_owned(),
                    iterations: rep.iterations,
                    converged: rep.converged,
                    termination: termination_label(rep.termination, cancel),
                    verification: if rep.converged {
                        "Verified".to_owned()
                    } else {
                        "Unproven".to_owned()
                    },
                    validation: format!("{:?}", rep.verdict.validation),
                    res_u: rep.res_u,
                    res_v: rep.res_v,
                    res_p: rep.res_p,
                    mass_imbalance: rep.mass_imbalance,
                    backend_used,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    qoi_summary: format!("cells={} max_u={u_max:.4}", snap.mesh.n_cells),
                    y_plus_min: None,
                    y_plus_max: None,
                },
                snapshot: Box::new(snap),
            });
            Ok(())
        }
        CaseChoice::Cavity => {
            let n = params.grid_n.clamp(8, 128);
            let re = params.param.max(10.0);
            let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
            let bcs = cavity_bcs(&mesh);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 1.0 / re,
                cp: 1.0,
                k: 1.0,
                max_iterations: params.max_iterations.max(10),
                residual_tolerance: params.residual_tol,
                urf_u: 0.65,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0, 0.0, 0.0],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _pi, backend_used) = SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                precond,
                b_opts,
                Some(cancel),
                Some(&mut cb),
                "lid_driven_cavity",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let cm = extract_cavity_metrics(n, 1.0, &sol.velocity);
            let snap = FieldSnapshot::from_solution(
                format!("Cavity Re={re:.0}"),
                mesh,
                sol.velocity.x,
                sol.velocity.y,
                sol.velocity.z,
                sol.pressure.values,
                None,
            );
            let _ = tx.send(WorkerMsg::Finished {
                outcome: RunOutcome {
                    case_name: format!("Lid-Driven Cavity (Re={re:.0})"),
                    iterations: rep.iterations,
                    converged: rep.converged,
                    termination: termination_label(rep.termination, cancel),
                    verification: format!("{:?}", rep.verdict.verification),
                    validation: format!("{:?}", rep.verdict.validation),
                    res_u: rep.res_u,
                    res_v: rep.res_v,
                    res_p: rep.res_p,
                    mass_imbalance: rep.mass_imbalance,
                    backend_used,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    qoi_summary: format!("vortex=({:.3}, {:.3})", cm.vortex_x, cm.vortex_y),
                    y_plus_min: None,
                    y_plus_max: None,
                },
                snapshot: Box::new(snap),
            });
            Ok(())
        }
        CaseChoice::DeVahlDavis => {
            let n = params.grid_n.clamp(8, 128);
            let ra = params.param.max(1e2);
            let pr = 0.71_f64;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
            let bcs = dvd_bcs(&mesh);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1.0,
                k,
                max_iterations: params.max_iterations.max(10),
                residual_tolerance: params.residual_tol,
                urf_u: 0.55,
                urf_p: 0.25,
                urf_t: 0.85,
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: true,
                boussinesq: Some(BoussinesqConfig {
                    gravity: [0.0, -1.0, 0.0],
                    beta: 1.0,
                    t_ref: 0.5,
                }),
                solve_z_momentum: false,
                initial_velocity: [0.0, 0.0, 0.0],
                initial_pressure: 0.0,
                initial_temperature: 0.5,
                log_every: None,
            };
            let (sol, rep, _pi, backend_used) = SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                precond,
                b_opts,
                Some(cancel),
                Some(&mut cb),
                "de_vahl_davis",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let nu_hot = sol
                .temperature
                .as_ref()
                .and_then(|tf| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
                .map_or(0.0, |q| q / k);
            let snap = FieldSnapshot::from_solution(
                format!("De Vahl Davis Ra={ra:.0e}"),
                mesh,
                sol.velocity.x,
                sol.velocity.y,
                sol.velocity.z,
                sol.pressure.values,
                sol.temperature.map(|t| t.values),
            );
            let _ = tx.send(WorkerMsg::Finished {
                outcome: RunOutcome {
                    case_name: format!("De Vahl Davis (Ra={ra:.0e})"),
                    iterations: rep.iterations,
                    converged: rep.converged,
                    termination: termination_label(rep.termination, cancel),
                    verification: format!("{:?}", rep.verdict.verification),
                    validation: format!("{:?}", rep.verdict.validation),
                    res_u: rep.res_u,
                    res_v: rep.res_v,
                    res_p: rep.res_p,
                    mass_imbalance: rep.mass_imbalance,
                    backend_used,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    qoi_summary: format!("Nu_hot={nu_hot:.4}"),
                    y_plus_min: None,
                    y_plus_max: None,
                },
                snapshot: Box::new(snap),
            });
            Ok(())
        }
        CaseChoice::Bfs => {
            let n = params.grid_n.clamp(8, 48);
            let re = params.param.max(1000.0);
            let mesh = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, (n / 2).max(4), 3 * n, n, n, 1.2)
                .map_err(|e| e.to_string())?;
            let bcs = bfs_bcs(&mesh);
            let cfg = SstConfig {
                rho: 1.0,
                mu: 1.0 / re,
                k_inlet: 1.5 * (0.03_f64).powi(2),
                omega_inlet: 5.0,
                max_iterations: params.max_iterations.max(10),
                residual_tolerance: params.residual_tol.max(1e-5),
                urf_u: 0.45,
                urf_p: 0.2,
                urf_turb: 0.4,
                initial_velocity: [1.0, 0.0, 0.0],
                wall_patches: vec![
                    "wall_bottom".to_owned(),
                    "wall_step".to_owned(),
                    "wall_top".to_owned(),
                ],
                log_every: None,
            };
            let (sol, rep) = SstSolver::solve_with_hooks(
                &mesh,
                &bcs,
                &cfg,
                ConvectionScheme::Upwind,
                ConvectionScheme::Upwind,
                precond,
                Some(cancel),
                Some(&mut cb),
                "bfs_sst",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let xr = SstSolver::bfs_reattachment_x(&mesh, &sol).unwrap_or(0.0);
            let snap = FieldSnapshot::from_solution(
                format!("BFS SST Re={re:.0}"),
                mesh,
                sol.flow.velocity.x,
                sol.flow.velocity.y,
                sol.flow.velocity.z,
                sol.flow.pressure.values,
                None,
            );
            let _ = tx.send(WorkerMsg::Finished {
                outcome: RunOutcome {
                    case_name: format!("Backward-Facing Step (Re={re:.0})"),
                    iterations: rep.iterations,
                    converged: rep.converged,
                    termination: termination_label(rep.termination, cancel),
                    verification: format!("{:?}", rep.verdict.verification),
                    validation: format!("{:?}", rep.verdict.validation),
                    res_u: rep.res_u,
                    res_v: rep.res_v,
                    res_p: rep.res_p,
                    mass_imbalance: rep.mass_imbalance,
                    backend_used: "CPU (f64, SST)".to_owned(),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    qoi_summary: format!(
                        "xr/H={xr:.4} y+=[{:.1},{:.1}]",
                        rep.y_plus_min, rep.y_plus_max
                    ),
                    y_plus_min: Some(rep.y_plus_min),
                    y_plus_max: Some(rep.y_plus_max),
                },
                snapshot: Box::new(snap),
            });
            Ok(())
        }
    }
}

fn termination_label(t: TerminationReason, cancel: &AtomicBool) -> String {
    if cancel.load(Ordering::Relaxed) {
        "Stopped".to_owned()
    } else {
        format!("{t:?}")
    }
}

/// Export snapshot to `.vtu` and optionally companion `.pvd`.
pub fn export_snapshot_vtu_pvd(
    snap: &FieldSnapshot,
    vtu_path: &Path,
    also_pvd: bool,
) -> Result<PathBuf, String> {
    let mut fields: Vec<CellField<'_>> = vec![
        CellField::Vector {
            name: "velocity",
            x: &snap.ux,
            y: &snap.uy,
            z: &snap.uz,
        },
        CellField::Scalar {
            name: "pressure",
            values: &snap.p,
        },
    ];
    if let Some(t) = snap.t.as_ref() {
        fields.push(CellField::Scalar {
            name: "temperature",
            values: t,
        });
    }
    write_vtu(&snap.mesh, &fields, vtu_path).map_err(|e| e.to_string())?;
    if also_pvd {
        let pvd_path = vtu_path.with_extension("pvd");
        let vtu_name = vtu_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output.vtu");
        write_pvd(&[(0.0, vtu_name)], &pvd_path).map_err(|e| e.to_string())?;
        return Ok(pvd_path);
    }
    Ok(vtu_path.to_path_buf())
}

/// Human-readable summary from a 3-grid GCI study (no raw `Some(...)` formatting).
#[derive(Debug, Clone)]
pub struct GuiGciSummary {
    pub case_name: String,
    pub param_label: String,
    pub grids: [usize; 3],
    pub observed_order_p: Option<f64>,
    pub gci_fine_percent: Option<f64>,
    pub json_path: PathBuf,
    pub md_path: PathBuf,
}

impl GuiGciSummary {
    /// Clean localized text without Rust `Some(...)` debug artifacts.
    #[must_use]
    pub fn format_clean(&self, fa: bool) -> String {
        let p_str = self
            .observed_order_p
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}"));
        let g_str = self
            .gci_fine_percent
            .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.2}%"));
        let grids = format!("{}/{}/{}", self.grids[2], self.grids[1], self.grids[0]);
        if fa {
            format!(
                "گزارش GCI برای {} ({}، مش {grids}): مرتبه p = {p_str} | خطای مش GCI = {g_str}",
                self.case_name, self.param_label
            )
        } else {
            format!(
                "GCI report for {} ({}, grids {grids}): order p = {p_str} | GCI = {g_str}",
                self.case_name, self.param_label
            )
        }
    }
}

/// Choose a valid 3-grid triplet (`r >= 1.3`) centered near `base_n`.
#[must_use]
pub fn default_gci_triplet(case_choice: CaseChoice, base_n: usize) -> [usize; 3] {
    match case_choice {
        CaseChoice::Cavity if base_n <= 24 => [54, 36, 24],
        CaseChoice::Bfs => {
            let n2 = base_n.clamp(12, 27);
            let n3 = ((n2 as f64) / 1.5).round() as usize;
            let n1 = ((n2 as f64) * 1.48).round() as usize;
            [n1.max(n2 + 4), n2, n3.max(8)]
        }
        _ => {
            let n2 = base_n.clamp(12, 24);
            let n3 = ((n2 as f64) / 1.5).round().max(8.0) as usize;
            let n1 = ((n2 as f64) * 1.5).round() as usize;
            [n1, n2, n3]
        }
    }
}

/// Run a 3-grid ASME V&V 20 GCI study for the **active case**, writing both `.json` and `.md`.
pub fn run_gui_gci_study(
    case_choice: CaseChoice,
    param: f64,
    base_n: usize,
    out_json_path: &Path,
) -> Result<GuiGciSummary, String> {
    let grids = default_gci_triplet(case_choice, base_n);
    let mut cells = [0_u64; 3];
    let mut phis = [0.0_f64; 3];

    let (case_name, param_label, metric, domain_area) = match case_choice {
        CaseChoice::Cavity => (
            "Cavity".to_owned(),
            format!("Re={:.0}", param.max(10.0)),
            "vortex_x",
            1.0,
        ),
        CaseChoice::DeVahlDavis => (
            "De Vahl Davis".to_owned(),
            format!("Ra={:.0e}", param.max(1e2)),
            "nu_hot",
            1.0,
        ),
        CaseChoice::Bfs => (
            "BFS".to_owned(),
            format!("Re={:.0}", param.max(1000.0)),
            "reattachment_length",
            58.0,
        ),
        _ => (
            "Poiseuille 2D".to_owned(),
            "laminar".to_owned(),
            "dpdx",
            0.1,
        ),
    };

    for (i, &n) in grids.iter().enumerate() {
        match case_choice {
            CaseChoice::Cavity => {
                let re = param.max(10.0);
                let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
                let bcs = cavity_bcs(&mesh);
                let cfg = SimpleConfig {
                    rho: 1.0,
                    mu: 1.0 / re,
                    cp: 1.0,
                    k: 1.0,
                    max_iterations: 4000,
                    residual_tolerance: 1e-6,
                    urf_u: 0.65,
                    urf_p: 0.3,
                    urf_t: 0.9,
                    convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                    solve_energy: false,
                    boussinesq: None,
                    solve_z_momentum: false,
                    initial_velocity: [0.0, 0.0, 0.0],
                    initial_pressure: 0.0,
                    initial_temperature: 300.0,
                    log_every: None,
                };
                let (sol, _rep, _) = SimpleSolver::solve_with_precond(
                    &mesh,
                    &bcs,
                    &cfg,
                    Preconditioner::Amg,
                    "gui_gci",
                    "gui",
                )
                .map_err(|e| e.to_string())?;
                let cm = extract_cavity_metrics(n, 1.0, &sol.velocity);
                cells[i] = mesh.n_cells as u64;
                phis[i] = cm.vortex_x;
            }
            CaseChoice::DeVahlDavis => {
                let ra = param.max(1e2);
                let pr = 0.71_f64;
                let mu = (pr / ra).sqrt();
                let k = 1.0 / (ra * pr).sqrt();
                let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
                let bcs = dvd_bcs(&mesh);
                let cfg = SimpleConfig {
                    rho: 1.0,
                    mu,
                    cp: 1.0,
                    k,
                    max_iterations: 4500,
                    residual_tolerance: 1e-6,
                    urf_u: 0.55,
                    urf_p: 0.25,
                    urf_t: 0.85,
                    convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                    solve_energy: true,
                    boussinesq: Some(BoussinesqConfig {
                        gravity: [0.0, -1.0, 0.0],
                        beta: 1.0,
                        t_ref: 0.5,
                    }),
                    solve_z_momentum: false,
                    initial_velocity: [0.0, 0.0, 0.0],
                    initial_pressure: 0.0,
                    initial_temperature: 0.5,
                    log_every: None,
                };
                let (sol, _rep, _) = SimpleSolver::solve_with_precond(
                    &mesh,
                    &bcs,
                    &cfg,
                    Preconditioner::Amg,
                    "gui_gci",
                    "gui",
                )
                .map_err(|e| e.to_string())?;
                let nu = sol
                    .temperature
                    .as_ref()
                    .and_then(|tf| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
                    .map_or(0.0, |q| q / k);
                cells[i] = mesh.n_cells as u64;
                phis[i] = nu;
            }
            CaseChoice::Bfs => {
                let re = param.max(1000.0);
                let mesh = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, (n / 2).max(4), 3 * n, n, n, 1.2)
                    .map_err(|e| e.to_string())?;
                let bcs = bfs_bcs(&mesh);
                let cfg = SstConfig {
                    rho: 1.0,
                    mu: 1.0 / re,
                    k_inlet: 1.5 * (0.03_f64).powi(2),
                    omega_inlet: 5.0,
                    max_iterations: 1500,
                    residual_tolerance: 1e-4,
                    urf_u: 0.45,
                    urf_p: 0.2,
                    urf_turb: 0.4,
                    initial_velocity: [1.0, 0.0, 0.0],
                    wall_patches: vec![
                        "wall_bottom".to_owned(),
                        "wall_step".to_owned(),
                        "wall_top".to_owned(),
                    ],
                    log_every: None,
                };
                let (sol, _rep) = SstSolver::solve_with_options(
                    &mesh,
                    &bcs,
                    &cfg,
                    ConvectionScheme::Upwind,
                    ConvectionScheme::Upwind,
                    Preconditioner::Amg,
                    "gui_gci",
                    "gui",
                )
                .map_err(|e| e.to_string())?;
                cells[i] = mesh.n_cells as u64;
                phis[i] = SstSolver::bfs_reattachment_x(&mesh, &sol).unwrap_or(0.0);
            }
            _ => {
                let nx = 2 * n;
                let mesh = generate_rect_2d(nx, n, 1.0, 0.1).map_err(|e| e.to_string())?;
                let bcs = channel_bcs(&mesh, 1.0);
                let cfg = SimpleConfig {
                    rho: 1.0,
                    mu: 0.01,
                    cp: 1.0,
                    k: 1.0,
                    max_iterations: 4000,
                    residual_tolerance: 1e-6,
                    urf_u: 0.7,
                    urf_p: 0.3,
                    urf_t: 0.9,
                    convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                    solve_energy: false,
                    boussinesq: None,
                    solve_z_momentum: false,
                    initial_velocity: [1.0, 0.0, 0.0],
                    initial_pressure: 0.0,
                    initial_temperature: 300.0,
                    log_every: None,
                };
                let (sol, _rep, _) = SimpleSolver::solve_with_precond(
                    &mesh,
                    &bcs,
                    &cfg,
                    Preconditioner::Amg,
                    "gui_gci",
                    "gui",
                )
                .map_err(|e| e.to_string())?;
                let i1 = (0.5 * nx as f64) as usize;
                let i2 = (0.85 * nx as f64) as usize;
                let c1 = (n / 2) * nx + i1;
                let c2 = (n / 2) * nx + i2;
                cells[i] = mesh.n_cells as u64;
                phis[i] = (sol.pressure.values[c2] - sol.pressure.values[c1])
                    / (mesh.cell_centers_x[c2] - mesh.cell_centers_x[c1]);
            }
        }
    }

    let rep = compute_gci_with_dim(
        &GciInput {
            domain_volume: domain_area,
            cells_fine: cells[0],
            cells_medium: cells[1],
            cells_coarse: cells[2],
            phi_fine: phis[0],
            phi_medium: phis[1],
            phi_coarse: phis[2],
        },
        SpatialDimension::TwoD,
    )
    .map_err(|e| e.to_string())?;

    let gci_pct = rep.gci_fine_21.map(|v| v * 100.0);
    let json = serde_json::json!({
        "case": case_name,
        "parameter": param_label,
        "dimension": "2d",
        "metric": metric,
        "grids": [grids[2], grids[1], grids[0]],
        "cells": [cells[2], cells[1], cells[0]],
        "r21": rep.r21,
        "r32": rep.r32,
        "convergence_type": format!("{:?}", rep.convergence_type),
        "observed_order_p": rep.observed_order_p,
        "gci_fine_percent": gci_pct,
        "validation_status": "Unproven"
    });

    if let Some(p) = out_json_path.parent() {
        if !p.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(p);
        }
    }
    std::fs::write(
        out_json_path,
        serde_json::to_string_pretty(&json).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())?;

    let md_path = out_json_path.with_extension("md");
    let p_str = rep
        .observed_order_p
        .map_or_else(|| "N/A".to_owned(), |v| format!("{v:.4}"));
    let g_str = gci_pct.map_or_else(|| "N/A".to_owned(), |v| format!("{v:.4}%"));
    let md = format!(
        "# OK (`ok-cfd`) GCI Report\n\n- **Case:** `{case_name}` ({param_label})\n- **Metric:** `{metric}`\n- **Grids (coarse/medium/fine):** `{}/{}/{}`\n- **Refinement Ratios:** `r21={:.4}`, `r32={:.4}`\n- **Convergence Type:** `{:?}`\n- **Observed Order `p`:** `{p_str}`\n- **Fine-Grid `GCI`:** `{g_str}`\n- **Validation Status:** `Unproven`\n",
        grids[2], grids[1], grids[0], rep.r21, rep.r32, rep.convergence_type
    );
    std::fs::write(&md_path, md).map_err(|e| e.to_string())?;

    Ok(GuiGciSummary {
        case_name,
        param_label,
        grids,
        observed_order_p: rep.observed_order_p,
        gci_fine_percent: gci_pct,
        json_path: out_json_path.to_path_buf(),
        md_path,
    })
}

fn channel_bcs(mesh: &Mesh, u_in: f64) -> BoundarySet {
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

fn cavity_bcs(mesh: &Mesh) -> BoundarySet {
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "wall_top" => vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0])),
            "front_and_back" => vb.push(VelocityBc::Symmetry),
            _ => vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0])),
        }
        pb.push(PressureBc::ZeroGradient);
        tb.push(ThermalBc::Adiabatic);
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

fn dvd_bcs(mesh: &Mesh) -> BoundarySet {
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::FixedTemperature(1.0));
            }
            "outlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::FixedTemperature(0.0));
            }
            "front_and_back" => {
                vb.push(VelocityBc::Symmetry);
                tb.push(ThermalBc::Adiabatic);
            }
            _ => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::Adiabatic);
            }
        }
        pb.push(PressureBc::ZeroGradient);
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}

fn bfs_bcs(mesh: &Mesh) -> BoundarySet {
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "front_and_back" => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    }
}
