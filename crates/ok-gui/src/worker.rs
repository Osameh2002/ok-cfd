//! Background solver thread, case loader (presets, `.json`, `.msh`), and VTU/PVD/GCI exporters.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

use ok_core::{
    compute_gci_with_dim, sha256_hex, BoundaryConditionSpec, BoundaryKind, CaseSpec, FlowRegime,
    FluidProperties, GciInput, SolverConfig, SpatialDimension, TerminationReason, SCHEMA_VERSION,
};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_io::{
    write_csv_with_profile, write_forces_csv, write_offline_html_report_with_xy, write_pvd,
    write_vtu, CellField, HtmlReportData, XyCurve,
};
use ok_linalg::{ComputeBackend, Preconditioner};
use ok_mesh::gmsh::parse_gmsh_v41_file;
use ok_mesh::{
    generate_bfs_2d, generate_pipe_axisymmetric_2d, generate_rect_2d, generate_rect_2d_stretched,
    Mesh,
};
use ok_solver::{
    compute_local_h_and_nu_heat_flux, compute_pressure_drop_and_darcy_f, extract_cavity_metrics,
    BackendOptions, BoussinesqConfig, SimpleConfig, SimpleSolver, SolveProgress, SstConfig,
    SstSolver,
};

use crate::viewport::FieldSnapshot;

// Re-export parametric/custom/vortex APIs extracted into `worker_parametric.rs`.
pub use crate::worker_parametric::{
    build_parametric_mesh_for_gui, build_parametric_mesh_for_gui_with_coord,
    build_simple_from_custom_msh, default_custom_bcs_for_patches, default_custom_patch_bc,
    is_empty_2d_patch, spawn_custom_msh_solver_job, spawn_custom_msh_solver_job_with_coord,
    spawn_in_memory_mesh_solver_job, spawn_in_memory_mesh_solver_job_with_coord,
    spawn_vortex_shedding_job, CustomBcKind, CustomFluidConfig, CustomMshSetup, CustomPatchBc,
    ParametricBuilderState, ParametricShape, VortexLiveMsg, WallThermalMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseChoice {
    Poiseuille2D,
    PipeAxisym,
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
    pub tol_requested: f64,
    pub tol_effective: f64,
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

/// Summary metadata returned when inspecting an external Gmsh v4.1 `.msh` file in the GUI.
#[derive(Debug, Clone)]
pub struct LoadedMeshInfo {
    pub path: PathBuf,
    pub n_cells: usize,
    pub n_nodes: usize,
    pub n_internal_faces: usize,
    pub n_boundary_faces: usize,
    pub patches: Vec<String>,
    pub quality_status: String,
    pub max_non_orth_deg: f64,
    pub max_skewness: f64,
    pub gauss_closure_err: f64,
    pub is_2d_compatible: bool,
    pub note: String,
}

/// Rename generic rectangular/pipe mesh boundary patches to physically honest preset names:
/// - `Cavity`: `wall_left`, `wall_right`, `wall_bottom`, `wall_top (moving lid)` (zero `inlet`/`outlet`!)
/// - `DeVahlDavis`: `wall_hot`, `wall_cold`, `wall_bottom`, `wall_top`
/// - `PipeAxisym`: `axis`, `wall`, `inlet`, `outlet`
pub fn normalize_preset_mesh_patches(case: CaseChoice, mesh: &mut Mesh) {
    match case {
        CaseChoice::Cavity => {
            for p in &mut mesh.patches {
                match p.name.as_str() {
                    "inlet" => p.name = "wall_left".to_owned(),
                    "outlet" => p.name = "wall_right".to_owned(),
                    "wall_top" => p.name = "wall_top (moving lid)".to_owned(),
                    _ => {}
                }
            }
        }
        CaseChoice::DeVahlDavis => {
            for p in &mut mesh.patches {
                match p.name.as_str() {
                    "inlet" => p.name = "wall_hot".to_owned(),
                    "outlet" => p.name = "wall_cold".to_owned(),
                    _ => {}
                }
            }
        }
        CaseChoice::PipeAxisym => {
            for p in &mut mesh.patches {
                if p.name == "wall_top" {
                    p.name = "wall".to_owned();
                }
            }
        }
        _ => {}
    }
}

/// Return the visible 2D boundary patch names for any built-in preset (excluding `front_and_back`).
#[must_use]
pub fn preset_visible_patch_names(case: CaseChoice) -> Vec<String> {
    crate::smoke::build_preset_preview_snapshot(case, 12)
        .map(|s| {
            s.mesh
                .patches
                .iter()
                .filter(|p| !is_empty_2d_patch(&p.name))
                .map(|p| p.name.clone())
                .collect()
        })
        .unwrap_or_default()
}

/// Build a strict SI-unit [`CaseSpec`] from the current GUI parameters.
#[must_use]
pub fn build_case_spec_from_params(params: &RunParams, mesh_path: &str) -> CaseSpec {
    let clean_mesh = if mesh_path.trim().is_empty() {
        "meshes/poiseuille_2d_medium.msh".to_owned()
    } else {
        mesh_path.trim().to_owned()
    };
    let (
        case_name,
        flow_regime,
        fluid,
        boundaries,
        urf_u,
        urf_p,
        urf_t,
        urf_turb,
        gravity,
        beta,
        t_ref,
    ) = match params.case_choice {
        CaseChoice::DeVahlDavis => {
            let ra = params.param.max(100.0);
            let pr = 0.71_f64;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            (
                format!("de_vahl_davis_ra_{ra:.0}"),
                FlowRegime::ThermalBoussinesq,
                FluidProperties {
                    density_kg_m3: 1.0,
                    dynamic_viscosity_pa_s: mu,
                    specific_heat_j_kg_k: 1.0,
                    thermal_conductivity_w_m_k: k,
                },
                vec![
                    BoundaryConditionSpec {
                        patch_name: "wall_hot".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: Some(301.0),
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_cold".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: Some(300.0),
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_bottom".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: Some(0.0),
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_top".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: Some(0.0),
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "front_and_back".to_owned(),
                        kind: BoundaryKind::Symmetry,
                    },
                ],
                0.5,
                0.2,
                Some(0.8),
                None,
                Some([0.0, -1.0, 0.0]),
                Some(1.0),
                Some(300.5),
            )
        }
        CaseChoice::Cavity => {
            let re = params.param.max(10.0);
            (
                format!("cavity_re_{re:.0}"),
                FlowRegime::LaminarIncompressible,
                FluidProperties {
                    density_kg_m3: 1.0,
                    dynamic_viscosity_pa_s: 1.0 / re,
                    specific_heat_j_kg_k: 1005.0,
                    thermal_conductivity_w_m_k: 0.026,
                },
                vec![
                    BoundaryConditionSpec {
                        patch_name: "wall_top (moving lid)".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: Some([1.0, 0.0, 0.0]),
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_bottom".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_left".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_right".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "front_and_back".to_owned(),
                        kind: BoundaryKind::Symmetry,
                    },
                ],
                0.7,
                0.3,
                None,
                None,
                None,
                None,
                None,
            )
        }
        CaseChoice::Bfs => {
            let re = params.param.max(1000.0);
            (
                format!("bfs_sst_re_{re:.0}"),
                FlowRegime::TurbulentKOmegaSst,
                FluidProperties {
                    density_kg_m3: 1.0,
                    dynamic_viscosity_pa_s: 1.0 / re,
                    specific_heat_j_kg_k: 1005.0,
                    thermal_conductivity_w_m_k: 0.026,
                },
                vec![
                    BoundaryConditionSpec {
                        patch_name: "inlet".to_owned(),
                        kind: BoundaryKind::VelocityInlet {
                            velocity_m_s: [1.0, 0.0, 0.0],
                            temperature_k: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "outlet".to_owned(),
                        kind: BoundaryKind::PressureOutlet {
                            gauge_pressure_pa: 0.0,
                            temperature_k: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_bottom".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_step".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_top".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "front_and_back".to_owned(),
                        kind: BoundaryKind::Symmetry,
                    },
                ],
                0.45,
                0.2,
                None,
                Some(0.4),
                None,
                None,
                None,
            )
        }
        CaseChoice::PipeAxisym => {
            let re_d = if params.param >= 5.0 && params.param <= 2000.0 {
                params.param
            } else {
                20.0
            };
            let mu = 1.0 * 1.0 * 0.1 / re_d;
            (
                format!("pipe_axisym_re_{re_d:.0}"),
                FlowRegime::LaminarIncompressible,
                FluidProperties {
                    density_kg_m3: 1.0,
                    dynamic_viscosity_pa_s: mu,
                    specific_heat_j_kg_k: 1000.0,
                    thermal_conductivity_w_m_k: 1.0,
                },
                vec![
                    BoundaryConditionSpec {
                        patch_name: "inlet".to_owned(),
                        kind: BoundaryKind::VelocityInlet {
                            velocity_m_s: [1.0, 0.0, 0.0],
                            temperature_k: Some(300.0),
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "outlet".to_owned(),
                        kind: BoundaryKind::PressureOutlet {
                            gauge_pressure_pa: 0.0,
                            temperature_k: None,
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "axis".to_owned(),
                        kind: BoundaryKind::Symmetry,
                    },
                    BoundaryConditionSpec {
                        patch_name: "wall_top".to_owned(),
                        kind: BoundaryKind::NoSlipWall {
                            velocity_m_s: None,
                            temperature_k: None,
                            heat_flux_w_m2: Some(50.0),
                        },
                    },
                    BoundaryConditionSpec {
                        patch_name: "front_and_back".to_owned(),
                        kind: BoundaryKind::Symmetry,
                    },
                ],
                0.7,
                0.3,
                Some(0.9),
                None,
                None,
                None,
                None,
            )
        }
        CaseChoice::Poiseuille2D | CaseChoice::CustomFile => (
            "poiseuille_2d_workbench".to_owned(),
            FlowRegime::LaminarIncompressible,
            FluidProperties {
                density_kg_m3: 1000.0,
                dynamic_viscosity_pa_s: 0.001,
                specific_heat_j_kg_k: 4182.0,
                thermal_conductivity_w_m_k: 0.6,
            },
            vec![
                BoundaryConditionSpec {
                    patch_name: "inlet".to_owned(),
                    kind: BoundaryKind::VelocityInlet {
                        velocity_m_s: [0.01, 0.0, 0.0],
                        temperature_k: Some(293.15),
                    },
                },
                BoundaryConditionSpec {
                    patch_name: "outlet".to_owned(),
                    kind: BoundaryKind::PressureOutlet {
                        gauge_pressure_pa: 0.0,
                        temperature_k: None,
                    },
                },
                BoundaryConditionSpec {
                    patch_name: "top_wall".to_owned(),
                    kind: BoundaryKind::NoSlipWall {
                        velocity_m_s: None,
                        temperature_k: None,
                        heat_flux_w_m2: None,
                    },
                },
                BoundaryConditionSpec {
                    patch_name: "bottom_wall".to_owned(),
                    kind: BoundaryKind::NoSlipWall {
                        velocity_m_s: None,
                        temperature_k: None,
                        heat_flux_w_m2: None,
                    },
                },
                BoundaryConditionSpec {
                    patch_name: "front_back".to_owned(),
                    kind: BoundaryKind::Symmetry,
                },
            ],
            0.7,
            0.3,
            None,
            None,
            None,
            None,
            None,
        ),
    };

    CaseSpec {
        schema_version: SCHEMA_VERSION.to_owned(),
        case_name,
        flow_regime,
        fluid,
        mesh_path: clean_mesh,
        boundaries,
        solver: SolverConfig {
            max_iterations: params.max_iterations.max(1) as u64,
            residual_tolerance: params.residual_tol.clamp(1e-12, 0.5),
            velocity_urf: urf_u,
            pressure_urf: urf_p,
            energy_urf: urf_t,
            turbulence_urf: urf_turb,
            gravity_m_s2: gravity,
            thermal_expansion_1_k: beta,
            reference_temperature_k: t_ref,
        },
    }
}

/// Strictly validate and save a [`CaseSpec`] JSON file to disk.
pub fn save_case_spec_json(spec: &CaseSpec, path: &Path) -> Result<(), String> {
    spec.validate().map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(spec).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| format!("Failed to write {}: {e}", path.display()))
}

/// Strictly load and validate a [`CaseSpec`] JSON file, returning `(spec, sha256_hex)`.
pub fn load_case_spec_json(path: &Path) -> Result<(CaseSpec, String), String> {
    let (spec, raw) = CaseSpec::from_json_file(path).map_err(|e| e.to_string())?;
    Ok((spec, sha256_hex(&raw)))
}

/// Parse an ASCII Gmsh v4.1 `.msh` file, check 2D extruded compatibility for the contour
/// viewport, inspect quality metrics, and build a preview [`FieldSnapshot`].
pub fn inspect_gmsh_for_gui(path: &Path) -> Result<(FieldSnapshot, LoadedMeshInfo), String> {
    let mesh = parse_gmsh_v41_file(path).map_err(|e| e.to_string())?;
    if mesh.n_cells == 0 {
        return Err("Mesh contains zero cells.".to_owned());
    }
    let mut z_planes = BTreeSet::new();
    for &z in &mesh.nodes_z {
        z_planes.insert((z * 1.0e6).round() as i64);
        if z_planes.len() > 2 {
            break;
        }
    }
    let is_2d = z_planes.len() <= 2;
    if !is_2d {
        return Err(
            "Incompatible 3D volume mesh (>2 Z planes) for the 2D workbench / مش سه‌بعدی با بیش از ۲ صفحه Z با میزکار دوبعدی سازگار نیست."
                .to_owned(),
        );
    }

    let q = mesh.inspect_quality();
    let patches: Vec<String> = mesh.patches.iter().map(|p| p.name.clone()).collect();
    let label = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh.msh")
        .to_owned();
    let nc = mesh.n_cells;
    let info = LoadedMeshInfo {
        path: path.to_path_buf(),
        n_cells: mesh.n_cells,
        n_nodes: mesh.n_nodes(),
        n_internal_faces: mesh.n_internal_faces,
        n_boundary_faces: mesh.n_boundary_faces,
        patches,
        quality_status: q.status.as_str().to_owned(),
        max_non_orth_deg: q.max_non_orthogonality_deg,
        max_skewness: q.max_skewness,
        gauss_closure_err: q.max_gauss_closure_error,
        is_2d_compatible: is_2d,
        note:
            "Loaded extruded 2D Gmsh v4.1 mesh; assign BCs in the Custom BC Editor and click Start."
                .to_owned(),
    };
    let snap = FieldSnapshot::from_solution(
        label,
        mesh,
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        None,
    );
    Ok((snap, info))
}

pub fn spawn_solver_job(
    params: RunParams,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    spawn_solver_job_with_stretch(params, 0.0, cancel, tx);
}

/// Same as [`spawn_solver_job`], applying optional wall clustering factor `stretch_beta` (`0.0` = uniform).
pub fn spawn_solver_job_with_stretch(
    params: RunParams,
    stretch_beta: f64,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    let beta_safe = if stretch_beta.is_finite() && stretch_beta > 0.0 {
        stretch_beta.clamp(0.0, 2.5)
    } else {
        0.0
    };
    std::thread::spawn(move || {
        let pool_res = rayon::ThreadPoolBuilder::new()
            .num_threads(params.max_threads.max(1))
            .build();
        let exec = || run_job(&params, beta_safe, &cancel, &tx);
        let res = match pool_res {
            Ok(pool) => pool.install(exec),
            Err(_) => exec(),
        };
        if let Err(err) = res {
            let _ = tx.send(WorkerMsg::Error(err));
        }
    });
}

pub(crate) fn backend_opts(params: &RunParams) -> (BackendOptions, Preconditioner) {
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

fn run_job(
    params: &RunParams,
    stretch_beta: f64,
    cancel: &AtomicBool,
    tx: &Sender<WorkerMsg>,
) -> Result<(), String> {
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
                        tol_requested: params.residual_tol,
                        tol_effective: params.residual_tol,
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
                    tol_requested: params.residual_tol,
                    tol_effective: cfg.residual_tolerance,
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
        CaseChoice::PipeAxisym => {
            let nr = params.grid_n.clamp(8, 64);
            let nx = (2 * nr).max(24);
            let r_pipe = 0.05_f64;
            let d_pipe = 2.0 * r_pipe;
            let l_pipe = 3.0_f64;
            let u_mean = 1.0_f64;
            let rho = 1.0_f64;
            let re_d = if params.param >= 5.0 && params.param <= 2000.0 {
                params.param
            } else {
                20.0
            };
            let mu = rho * u_mean * d_pipe / re_d;
            let q_flux = 50.0_f64;
            let k_cond = 1.0_f64;
            let mut mesh = generate_pipe_axisymmetric_2d(l_pipe, r_pipe, nx, nr, stretch_beta)
                .map_err(|e| e.to_string())?;
            normalize_preset_mesh_patches(CaseChoice::PipeAxisym, &mut mesh);
            let (mut vel, mut pres, mut therm) = (Vec::new(), Vec::new(), Vec::new());
            for p in &mesh.patches {
                match p.name.as_str() {
                    "inlet" => {
                        vel.push(VelocityBc::Fixed([u_mean, 0.0, 0.0]));
                        pres.push(PressureBc::ZeroGradient);
                        therm.push(ThermalBc::FixedTemperature(300.0));
                    }
                    "outlet" => {
                        vel.push(VelocityBc::ZeroGradient);
                        pres.push(PressureBc::FixedValue(0.0));
                        therm.push(ThermalBc::Adiabatic);
                    }
                    "axis" | "front_and_back" => {
                        vel.push(VelocityBc::Symmetry);
                        pres.push(PressureBc::ZeroGradient);
                        therm.push(ThermalBc::Adiabatic);
                    }
                    _ => {
                        vel.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                        pres.push(PressureBc::ZeroGradient);
                        therm.push(ThermalBc::FixedHeatFlux(q_flux));
                    }
                }
            }
            let bcs = BoundarySet {
                velocity: vel,
                pressure: pres,
                thermal: therm,
            };
            let cfg = SimpleConfig {
                rho,
                mu,
                cp: 1000.0,
                k: k_cond,
                max_iterations: params.max_iterations.max(200),
                residual_tolerance: params.residual_tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: true,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [u_mean, 0.0, 0.0],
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
                "hagen_poiseuille_pipe_axisym",
                &sha,
            )
            .map_err(|e| e.to_string())?;
            let u_max = sol
                .velocity
                .x
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let dm = compute_pressure_drop_and_darcy_f(&mesh, &sol, rho, mu, d_pipe);
            let nu_dev = sol.temperature.as_ref().and_then(|tf| {
                let s = compute_local_h_and_nu_heat_flux(
                    &mesh, "wall_top", q_flux, k_cond, d_pipe, &sol, tf,
                );
                let tail: Vec<f64> = s
                    .iter()
                    .filter(|p| p.x >= 0.65 * l_pipe && p.x <= 0.95 * l_pipe)
                    .map(|p| p.nu)
                    .collect();
                if tail.is_empty() {
                    None
                } else {
                    Some(tail.iter().sum::<f64>() / tail.len() as f64)
                }
            });
            let f_txt = dm.map_or_else(String::new, |d| {
                format!(
                    " f_full={:.4} (64/Re_D={:.4}, Re_D={:.1})",
                    d.f_darcy, d.f_laminar_plates, d.re_dh
                )
            });
            let nu_txt =
                nu_dev.map_or_else(String::new, |n| format!(" Nu_D={n:.4} (48/11=4.3636)"));
            let snap = FieldSnapshot::from_solution(
                "Circular Pipe (Axi)".to_owned(),
                mesh,
                sol.velocity.x,
                sol.velocity.y,
                sol.velocity.z,
                sol.pressure.values,
                sol.temperature.map(|t| t.values),
            );
            let _ = tx.send(WorkerMsg::Finished {
                outcome: RunOutcome {
                    case_name: "Circular Pipe (Hagen-Poiseuille Axisym)".to_owned(),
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
                    tol_requested: params.residual_tol,
                    tol_effective: cfg.residual_tolerance,
                    mass_imbalance: rep.mass_imbalance,
                    backend_used,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    qoi_summary: format!("u_max/U={:.4}{f_txt}{nu_txt}", u_max / u_mean),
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
            let mesh = if stretch_beta > 0.0 {
                generate_rect_2d_stretched(nx, ny, 1.0, 0.1, stretch_beta)
            } else {
                generate_rect_2d(nx, ny, 1.0, 0.1)
            }
            .map_err(|e| e.to_string())?;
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
                    tol_requested: params.residual_tol,
                    tol_effective: cfg.residual_tolerance,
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
            let mut mesh = if stretch_beta > 0.0 {
                generate_rect_2d_stretched(n, n, 1.0, 1.0, stretch_beta)
            } else {
                generate_rect_2d(n, n, 1.0, 1.0)
            }
            .map_err(|e| e.to_string())?;
            normalize_preset_mesh_patches(CaseChoice::Cavity, &mut mesh);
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
                    tol_requested: params.residual_tol,
                    tol_effective: cfg.residual_tolerance,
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
            let mut mesh = if stretch_beta > 0.0 {
                generate_rect_2d_stretched(n, n, 1.0, 1.0, stretch_beta)
            } else {
                generate_rect_2d(n, n, 1.0, 1.0)
            }
            .map_err(|e| e.to_string())?;
            normalize_preset_mesh_patches(CaseChoice::DeVahlDavis, &mut mesh);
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
                .and_then(|tf| {
                    SimpleSolver::patch_heat_flux(&mesh, "wall_hot", k, 1.0, tf)
                        .or_else(|| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
                })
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
                    tol_requested: params.residual_tol,
                    tol_effective: cfg.residual_tolerance,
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
            let bfs_stretch = if stretch_beta > 0.0 {
                stretch_beta
            } else {
                1.2
            };
            let mesh = generate_bfs_2d(
                1.0,
                2.0,
                2.0,
                18.0,
                (n / 2).max(4),
                3 * n,
                n,
                n,
                bfs_stretch,
            )
            .map_err(|e| e.to_string())?;
            let bcs = bfs_bcs(&mesh);
            let cfg = SstConfig {
                rho: 1.0,
                mu: 1.0 / re,
                k_inlet: 1.5 * (0.03_f64).powi(2),
                omega_inlet: 5.0,
                max_iterations: params.max_iterations.max(10),
                // Honor the user's exact requested residual tolerance (no silent 1e-5 clamp).
                residual_tolerance: params.residual_tol,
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
                    tol_requested: params.residual_tol,
                    tol_effective: cfg.residual_tolerance,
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

pub(crate) fn termination_label(t: TerminationReason, cancel: &AtomicBool) -> String {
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

/// Export snapshot cell fields and companion centerline/wall profile CSV files.
pub fn export_snapshot_csv(
    snap: &FieldSnapshot,
    csv_path: &Path,
) -> Result<(PathBuf, PathBuf), String> {
    write_csv_with_profile(
        &snap.mesh,
        &snap.ux,
        &snap.uy,
        &snap.p,
        snap.t.as_deref(),
        csv_path,
    )
    .map_err(|e| e.to_string())
}

/// Export transient vortex-shedding force history to `<stem>_forces.csv`.
pub fn export_forces_csv_companion(
    samples: &[(f64, f64, f64)],
    main_csv_path: &Path,
) -> Result<PathBuf, String> {
    let out = ok_io::forces_csv_path(main_csv_path);
    let rows: Vec<[f64; 3]> = samples.iter().map(|&(t, cd, cl)| [t, cd, cl]).collect();
    write_forces_csv(&rows, &out).map_err(|e| e.to_string())
}

/// Export a self-contained offline printable HTML engineering report with optional `XY` SVG plots.
pub fn export_offline_html_report(data: &HtmlReportData, path: &Path) -> Result<PathBuf, String> {
    export_offline_html_report_with_xy(data, &[], path)
}

/// Export a self-contained offline printable HTML report embedding `xy_curves` as inline `<svg>`.
pub fn export_offline_html_report_with_xy(
    data: &HtmlReportData,
    xy_curves: &[XyCurve],
    path: &Path,
) -> Result<PathBuf, String> {
    write_offline_html_report_with_xy(data, xy_curves, path).map_err(|e| e.to_string())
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
        if patch.name.starts_with("wall_top") {
            vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
        } else if patch.name == "front_and_back" {
            vb.push(VelocityBc::Symmetry);
        } else {
            vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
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
            "wall_hot" | "inlet" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                tb.push(ThermalBc::FixedTemperature(1.0));
            }
            "wall_cold" | "outlet" => {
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
