//! Parametric 2D & Axisymmetric mesh builders, self-sustained transient `von Kármán`
//! vortex-shedding worker, and external `.msh` Custom BC Editor validation/execution.
//! Extracted from `worker.rs` in Phase 16 (`v0.9.9-beta`) with all public symbols
//! re-exported via `ok_gui::worker::*`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::time::Instant;

use ok_core::{
    sha256_hex, BoundaryConditionSpec, BoundaryKind, CaseSpec, FlowRegime, FluidProperties,
    SolverConfig, SCHEMA_VERSION,
};
use ok_fvm::{
    BoundarySet, ConvectionScheme, PressureBc, ScalarField, ThermalBc, VectorField, VelocityBc,
};
use ok_mesh::gmsh::parse_gmsh_v41_file;
use ok_mesh::{
    generate_channel_block_2d, generate_elbow_90_2d, generate_nozzle_axisymmetric_2d,
    generate_nozzle_diffuser_2d, generate_parametric_bfs_2d, is_axis_patch_name,
    to_axisymmetric_1rad, ChannelBlockParams, CoordinateSystem, Elbow90Params, Mesh,
    NozzleDiffuserParams, ParametricBfsParams,
};
use ok_solver::{
    compute_axisym_mass_flow_rates, compute_patch_forces, compute_pressure_drop_and_darcy_f,
    compute_strouhal_and_metrics, FlowSolution, ForceSample, PimpleSolver, SimpleConfig,
    SimpleSolver, SolveProgress, TimeScheme, TransientConfig, TransientKickConfig, VortexMetrics,
};

use crate::viewport::FieldSnapshot;
use crate::worker::{
    backend_opts, termination_label, LoadedMeshInfo, RunOutcome, RunParams, WorkerMsg,
};

/// Built-in parametric 2D geometries available without external Gmsh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParametricShape {
    NozzleDiffuser,
    Elbow90,
    ChannelBlock,
    Bfs,
}

impl ParametricShape {
    pub const ALL: [Self; 4] = [
        Self::NozzleDiffuser,
        Self::Elbow90,
        Self::ChannelBlock,
        Self::Bfs,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::NozzleDiffuser => "nozzle_diffuser",
            Self::Elbow90 => "elbow_90",
            Self::ChannelBlock => "channel_block",
            Self::Bfs => "parametric_bfs",
        }
    }
}

/// Editable parameter bundle for the GUI internal Geometry Builder.
#[derive(Debug, Clone)]
pub struct ParametricBuilderState {
    pub shape: ParametricShape,
    pub nozzle: NozzleDiffuserParams,
    pub elbow: Elbow90Params,
    pub block: ChannelBlockParams,
    pub bfs: ParametricBfsParams,
}

impl Default for ParametricBuilderState {
    fn default() -> Self {
        Self {
            shape: ParametricShape::NozzleDiffuser,
            nozzle: NozzleDiffuserParams::default(),
            elbow: Elbow90Params::default(),
            block: ChannelBlockParams::default(),
            bfs: ParametricBfsParams::compact_er1125(12),
        }
    }
}

/// Build an in-memory parametric 2D mesh (Planar or Axisymmetric nozzle/diffuser).
pub fn build_parametric_mesh_for_gui_with_coord(
    state: &ParametricBuilderState,
    coord: CoordinateSystem,
) -> Result<
    (
        FieldSnapshot,
        LoadedMeshInfo,
        String,
        CustomFluidConfig,
        f64,
    ),
    String,
> {
    let (mesh, label, fluid, inlet_u) = match state.shape {
        ParametricShape::NozzleDiffuser => {
            let m = if coord == CoordinateSystem::Axisymmetric2D {
                generate_nozzle_axisymmetric_2d(&state.nozzle).map_err(|e| e.to_string())?
            } else {
                generate_nozzle_diffuser_2d(&state.nozzle).map_err(|e| e.to_string())?
            };
            let tag = if coord == CoordinateSystem::Axisymmetric2D {
                "Axi "
            } else {
                ""
            };
            let lbl = match state.nozzle.throat_height {
                Some(ht) => format!(
                    "{tag}Nozzle-Diffuser (L={:.2}, H={:.2}->{:.2}->{:.2})",
                    state.nozzle.length, state.nozzle.inlet_height, ht, state.nozzle.outlet_height
                ),
                None => format!(
                    "{tag}Diffuser/Nozzle (L={:.2}, H={:.2}->{:.2})",
                    state.nozzle.length, state.nozzle.inlet_height, state.nozzle.outlet_height
                ),
            };
            let fl = CustomFluidConfig {
                rho: 1.0,
                mu: 0.01,
                solve_energy: false,
                cp: 1005.0,
                k: 0.026,
            };
            (m, lbl, fl, 1.0)
        }
        ParametricShape::Elbow90 => {
            let m = generate_elbow_90_2d(&state.elbow).map_err(|e| e.to_string())?;
            let lbl = format!(
                "90° Elbow (R_in={:.2}, W={:.2})",
                state.elbow.inner_radius, state.elbow.channel_width
            );
            let fl = CustomFluidConfig {
                rho: 1.0,
                mu: 0.01,
                solve_energy: false,
                cp: 1005.0,
                k: 0.026,
            };
            (m, lbl, fl, 1.0)
        }
        ParametricShape::ChannelBlock => {
            let m = generate_channel_block_2d(&state.block).map_err(|e| e.to_string())?;
            let lbl = format!(
                "Channel+Block ({:.2}x{:.2}, blk {:.2}x{:.2})",
                state.block.channel_len,
                state.block.channel_height,
                state.block.block_width,
                state.block.block_height
            );
            let fl = CustomFluidConfig {
                rho: 1.0,
                mu: 0.01,
                solve_energy: false,
                cp: 1005.0,
                k: 0.026,
            };
            (m, lbl, fl, 1.0)
        }
        ParametricShape::Bfs => {
            let m = generate_parametric_bfs_2d(&state.bfs).map_err(|e| e.to_string())?;
            let er = state.bfs.expansion_ratio();
            let lbl = format!(
                "Parametric BFS (ER={er:.3}, H={:.2})",
                state.bfs.step_height
            );
            let fl = CustomFluidConfig {
                rho: 1.0,
                mu: 0.005,
                solve_energy: false,
                cp: 1005.0,
                k: 0.026,
            };
            (m, lbl, fl, 1.0)
        }
    };

    let q = mesh.inspect_quality();
    let patches: Vec<String> = mesh.patches.iter().map(|p| p.name.clone()).collect();
    let nc = mesh.n_cells;
    let info = LoadedMeshInfo {
        path: PathBuf::from(format!("<parametric:{}>", state.shape.slug())),
        n_cells: mesh.n_cells,
        n_nodes: mesh.n_nodes(),
        n_internal_faces: mesh.n_internal_faces,
        n_boundary_faces: mesh.n_boundary_faces,
        patches,
        quality_status: q.status.as_str().to_owned(),
        max_non_orth_deg: q.max_non_orthogonality_deg,
        max_skewness: q.max_skewness,
        gauss_closure_err: q.max_gauss_closure_error,
        is_2d_compatible: true,
        note: "Built-in parametric 2D mesh ready; edit BCs and click Start.".to_owned(),
    };
    let snap = FieldSnapshot::from_solution(
        label.clone(),
        mesh,
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        vec![0.0; nc],
        None,
    );
    Ok((snap, info, label, fluid, inlet_u))
}

/// Legacy planar signature wrapper for [`build_parametric_mesh_for_gui_with_coord`].
pub fn build_parametric_mesh_for_gui(
    state: &ParametricBuilderState,
) -> Result<
    (
        FieldSnapshot,
        LoadedMeshInfo,
        String,
        CustomFluidConfig,
        f64,
    ),
    String,
> {
    build_parametric_mesh_for_gui_with_coord(state, CoordinateSystem::Planar2D)
}

/// Spawn a real solve directly on an in-memory parametric [`Mesh`] using Custom BC Editor settings.
pub fn spawn_in_memory_mesh_solver_job(
    mesh: Mesh,
    case_label: String,
    params: RunParams,
    fluid: CustomFluidConfig,
    patch_bcs: Vec<CustomPatchBc>,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    spawn_in_memory_mesh_solver_job_with_coord(
        mesh,
        case_label,
        params,
        fluid,
        patch_bcs,
        CoordinateSystem::Planar2D,
        cancel,
        tx,
    );
}

/// Same as [`spawn_in_memory_mesh_solver_job`] with explicit [`CoordinateSystem`].
#[allow(clippy::too_many_arguments)]
pub fn spawn_in_memory_mesh_solver_job_with_coord(
    mesh: Mesh,
    case_label: String,
    params: RunParams,
    fluid: CustomFluidConfig,
    patch_bcs: Vec<CustomPatchBc>,
    coord: CoordinateSystem,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    std::thread::spawn(move || {
        let pool_res = rayon::ThreadPoolBuilder::new()
            .num_threads(params.max_threads.max(1))
            .build();
        let exec = || {
            run_in_memory_mesh_job(
                mesh, case_label, &params, &fluid, &patch_bcs, coord, &cancel, &tx,
            )
        };
        let res = match pool_res {
            Ok(pool) => pool.install(exec),
            Err(_) => exec(),
        };
        if let Err(err) = res {
            let _ = tx.send(WorkerMsg::Error(err));
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn run_in_memory_mesh_job(
    base_mesh: Mesh,
    case_label: String,
    params: &RunParams,
    fluid: &CustomFluidConfig,
    patch_bcs: &[CustomPatchBc],
    coord: CoordinateSystem,
    cancel: &AtomicBool,
    tx: &Sender<WorkerMsg>,
) -> Result<(), String> {
    let t0 = Instant::now();
    let (b_opts, precond) = backend_opts(params);
    let mesh = if coord == CoordinateSystem::Axisymmetric2D && base_mesh.axisym.is_none() {
        to_axisymmetric_1rad(&base_mesh).map_err(|e| e.to_string())?
    } else {
        base_mesh
    };
    let pseudo_path = PathBuf::from(format!("{case_label}.parametric"));
    let digest = sha256_hex(
        format!(
            "{case_label}:{}:{}:{}:{}",
            mesh.n_cells, mesh.n_internal_faces, fluid.rho, fluid.mu
        )
        .as_bytes(),
    );
    let (cfg, bcs, _spec, _bc_lines) = build_simple_from_custom_msh(
        &mesh,
        &pseudo_path,
        fluid,
        patch_bcs,
        params.max_iterations,
        params.residual_tol,
        &case_label,
    )?;

    let mut last_sent = 0_usize;
    let mut cb = |prog: SolveProgress| {
        if prog.iter == 1 || prog.iter >= last_sent + 5 {
            last_sent = prog.iter;
            let _ = tx.send(WorkerMsg::Progress(prog));
        }
    };
    let (sol, rep, _pi, backend_used) = SimpleSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        precond,
        b_opts,
        Some(cancel),
        Some(&mut cb),
        &case_label,
        &digest,
    )
    .map_err(|e| e.to_string())?;
    let max_u = sol
        .velocity
        .x
        .iter()
        .zip(sol.velocity.y.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(0.0_f64, f64::max);
    let mut qoi_summary = format!("cells={} max_u={max_u:.4}", mesh.n_cells);
    if mesh.axisym.is_some() {
        if let Some((mi, mo)) = compute_axisym_mass_flow_rates(&mesh, &sol) {
            let err = (mi - mo).abs() / mi.max(1e-30);
            qoi_summary = format!("{qoi_summary} m_dot_2pi={mi:.4e} mass_err={err:.2e}");
        }
    }
    if let Some(inlet) = mesh.patches.iter().find(|p| p.name == "inlet") {
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for &y in &mesh.face_centers_y[inlet.start..inlet.end] {
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
        let h_in = (y_max - y_min).max(0.0);
        if h_in > 1e-12 {
            let d_h = if mesh.axisym.is_some() {
                2.0 * y_max
            } else {
                2.0 * h_in
            };
            if let Some(dm) =
                compute_pressure_drop_and_darcy_f(&mesh, &sol, fluid.rho, fluid.mu, d_h)
            {
                qoi_summary = format!(
                    "{qoi_summary} dP={:.4e} f={:.4} f_ref={:.4} Re_Dh={:.1}",
                    dm.delta_p, dm.f_darcy, dm.f_laminar_plates, dm.re_dh
                );
            }
        }
    }
    let snap = FieldSnapshot::from_solution(
        case_label.clone(),
        mesh,
        sol.velocity.x,
        sol.velocity.y,
        sol.velocity.z,
        sol.pressure.values,
        sol.temperature.map(|t| t.values),
    );
    let _ = tx.send(WorkerMsg::Finished {
        outcome: RunOutcome {
            case_name: case_label,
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
            qoi_summary,
            y_plus_min: None,
            y_plus_max: None,
        },
        snapshot: Box::new(snap),
    });
    Ok(())
}

/// Thermal boundary condition mode for `Wall` patches in the Custom BC Editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WallThermalMode {
    #[default]
    Adiabatic,
    FixedTemp,
    HeatFlux,
}

impl WallThermalMode {
    pub const ALL: [Self; 3] = [Self::Adiabatic, Self::FixedTemp, Self::HeatFlux];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Adiabatic => "Adiabatic",
            Self::FixedTemp => "Fixed T",
            Self::HeatFlux => "Heat Flux (q'')",
        }
    }
}

/// Side-channel live messages for transient von Kármán vortex shedding (keeps `WorkerMsg` frozen).
pub enum VortexLiveMsg {
    Sample {
        step: usize,
        total_steps: usize,
        t: f64,
        cd: f64,
        cl: f64,
        snap: Option<Box<FieldSnapshot>>,
    },
    Finished {
        metrics: VortexMetrics,
        steps: usize,
        final_time: f64,
        max_cfl: f64,
        mass_imbalance: f64,
        elapsed_ms: f64,
        snap: Box<FieldSnapshot>,
    },
    Error(String),
}

/// Spawn a refined transient `PIMPLE/BDF2` von Kármán vortex-shedding run on `Channel + Block`
/// using pure 2nd-order central convection and a controlled initial transverse symmetry-breaking kick.
pub fn spawn_vortex_shedding_job(
    re: f64,
    dt: f64,
    n_steps: usize,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<VortexLiveMsg>,
) {
    std::thread::spawn(move || {
        let t0 = Instant::now();
        let re_safe = re.clamp(10.0, 2000.0);
        let dt_safe = dt.clamp(0.01, 0.25);
        let steps_safe = n_steps.clamp(20, 4000);
        let d_char = 1.0_f64;
        let u_in = 1.0_f64;
        let rho = 1.0_f64;
        let mu = rho * u_in * d_char / re_safe;

        // Phase 16 fix: 6 cells across D (`nx=88, ny=48`), zero upwind dissipation (`CentralDeferred(1.0)`),
        // tight inner PIMPLE (`n_outer=5, outer_tol=1e-5`), and controlled initial transverse kick.
        let params = ChannelBlockParams {
            channel_len: 18.0,
            channel_height: 8.0,
            block_x: 4.0,
            block_width: d_char,
            block_height: d_char,
            block_y_bottom: Some(3.5),
            nx: 88,
            ny: 48,
            stretch_y: 0.0,
        };
        let mesh = match generate_channel_block_2d(&params) {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(VortexLiveMsg::Error(e.to_string()));
                return;
            }
        };

        let mut vel = Vec::with_capacity(mesh.patches.len());
        let mut pres = Vec::with_capacity(mesh.patches.len());
        let mut therm = Vec::with_capacity(mesh.patches.len());
        for p in &mesh.patches {
            match p.name.as_str() {
                "inlet" => {
                    vel.push(VelocityBc::Fixed([u_in, 0.0, 0.0]));
                    pres.push(PressureBc::ZeroGradient);
                }
                "outlet" => {
                    vel.push(VelocityBc::ZeroGradient);
                    pres.push(PressureBc::FixedValue(0.0));
                }
                "obstacle" => {
                    vel.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                    pres.push(PressureBc::ZeroGradient);
                }
                _ => {
                    vel.push(VelocityBc::Symmetry);
                    pres.push(PressureBc::ZeroGradient);
                }
            }
            therm.push(ThermalBc::Adiabatic);
        }
        let bcs = BoundarySet {
            velocity: vel,
            pressure: pres,
            thermal: therm,
        };
        let nc = mesh.n_cells;
        let initial = FlowSolution {
            velocity: VectorField::new(nc, [u_in, 0.0, 0.0]),
            pressure: ScalarField::new(nc, 0.0),
            temperature: None,
            mass_flux: vec![0.0; mesh.n_faces()],
        };
        let cfg = TransientConfig {
            rho,
            mu,
            cp: 1005.0,
            k: 0.026,
            dt: dt_safe,
            n_steps: steps_safe,
            time_scheme: TimeScheme::Bdf2,
            convection_scheme: ConvectionScheme::CentralDeferred(1.0),
            n_piso_correctors: 2,
            n_outer_correctors: 5,
            urf_u: 0.75,
            urf_p: 0.35,
            outer_tolerance: 1e-5,
            solve_energy: false,
            solve_z_momentum: false,
            n_non_ortho_correctors: 0,
        };

        let mut samples = Vec::with_capacity(steps_safe);
        let mesh_ref = &mesh;
        let kick = Some(TransientKickConfig {
            v_amplitude: 0.15 * u_in,
            duration_s: 2.0,
        });
        let res =
            PimpleSolver::solve_with_kick(&mesh, &bcs, &cfg, initial, kick, |step, t, sol| {
                if cancel.load(Ordering::Relaxed) {
                    return Err(ok_core::CoreError::Validation("Cancelled".to_owned()));
                }
                if let Some(frc) =
                    compute_patch_forces(mesh_ref, "obstacle", rho, mu, u_in, d_char, sol)
                {
                    samples.push(ForceSample {
                        t,
                        cd: frc.cd,
                        cl: frc.cl,
                        fx: frc.fx_total,
                        fy: frc.fy_total,
                    });
                    let snap = if step == 1 || step % 10 == 0 || step == steps_safe {
                        Some(Box::new(FieldSnapshot::from_solution(
                            format!("Vortex Shedding (Re={re_safe:.0})"),
                            mesh_ref.clone(),
                            sol.velocity.x.clone(),
                            sol.velocity.y.clone(),
                            sol.velocity.z.clone(),
                            sol.pressure.values.clone(),
                            None,
                        )))
                    } else {
                        None
                    };
                    let _ = tx.send(VortexLiveMsg::Sample {
                        step,
                        total_steps: steps_safe,
                        t,
                        cd: frc.cd,
                        cl: frc.cl,
                        snap,
                    });
                }
                Ok(())
            });

        match res {
            Ok((sol, rep)) => {
                let metrics = compute_strouhal_and_metrics(&samples, d_char, u_in, 0.45);
                let snap = Box::new(FieldSnapshot::from_solution(
                    format!("Vortex Shedding (Re={re_safe:.0})"),
                    mesh,
                    sol.velocity.x,
                    sol.velocity.y,
                    sol.velocity.z,
                    sol.pressure.values,
                    None,
                ));
                let _ = tx.send(VortexLiveMsg::Finished {
                    metrics,
                    steps: rep.steps,
                    final_time: rep.final_time,
                    max_cfl: rep.max_cfl,
                    mass_imbalance: rep.final_mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    snap,
                });
            }
            Err(e) => {
                let _ = tx.send(VortexLiveMsg::Error(e.to_string()));
            }
        }
    });
}

/// Boundary condition type selectable in the GUI Custom BC Editor for external `.msh` meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomBcKind {
    Inlet,
    Outlet,
    Wall,
    Symmetry,
    Axis,
}

impl CustomBcKind {
    pub const ALL: [Self; 5] = [
        Self::Inlet,
        Self::Outlet,
        Self::Wall,
        Self::Symmetry,
        Self::Axis,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Inlet => "Inlet",
            Self::Outlet => "Outlet",
            Self::Wall => "Wall",
            Self::Symmetry => "Symmetry",
            Self::Axis => "Axis",
        }
    }
}

/// Per-patch boundary condition editable in the GUI Custom BC Editor.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomPatchBc {
    pub patch_name: String,
    pub kind: CustomBcKind,
    pub u: f64,
    pub v: f64,
    pub gauge_pressure: f64,
    pub wall_u: f64,
    pub wall_is_fixed_temp: bool,
    pub wall_thermal_mode: WallThermalMode,
    pub wall_heat_flux: f64,
    pub temp_k: Option<f64>,
}

/// Fluid properties editable in the GUI Custom BC Editor for external `.msh` meshes.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomFluidConfig {
    pub rho: f64,
    pub mu: f64,
    pub solve_energy: bool,
    pub cp: f64,
    pub k: f64,
}

impl Default for CustomFluidConfig {
    fn default() -> Self {
        Self {
            rho: 1000.0,
            mu: 0.001,
            solve_energy: false,
            cp: 4182.0,
            k: 0.6,
        }
    }
}

/// Complete custom `.msh` solve configuration sent from the GUI to the background worker.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomMshSetup {
    pub mesh_path: PathBuf,
    pub fluid: CustomFluidConfig,
    pub patch_bcs: Vec<CustomPatchBc>,
}

/// Returns `true` for standard extruded-2D empty front/back planes handled automatically as `Symmetry`.
#[must_use]
pub fn is_empty_2d_patch(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "front_and_back" | "front_back" | "front" | "back" | "empty"
    )
}

/// Infer a sensible editable default boundary condition from a mesh physical patch name.
#[must_use]
pub fn default_custom_patch_bc(patch_name: &str) -> CustomPatchBc {
    let low = patch_name.to_ascii_lowercase();
    if is_axis_patch_name(patch_name) {
        CustomPatchBc {
            patch_name: patch_name.to_owned(),
            kind: CustomBcKind::Axis,
            u: 0.0,
            v: 0.0,
            gauge_pressure: 0.0,
            wall_u: 0.0,
            wall_is_fixed_temp: false,
            wall_thermal_mode: WallThermalMode::Adiabatic,
            wall_heat_flux: 0.0,
            temp_k: None,
        }
    } else if low.contains("inlet") || low.contains("inflow") {
        CustomPatchBc {
            patch_name: patch_name.to_owned(),
            kind: CustomBcKind::Inlet,
            u: 0.01,
            v: 0.0,
            gauge_pressure: 0.0,
            wall_u: 0.0,
            wall_is_fixed_temp: false,
            wall_thermal_mode: WallThermalMode::Adiabatic,
            wall_heat_flux: 0.0,
            temp_k: Some(293.15),
        }
    } else if low.contains("outlet") || low.contains("outflow") {
        CustomPatchBc {
            patch_name: patch_name.to_owned(),
            kind: CustomBcKind::Outlet,
            u: 0.0,
            v: 0.0,
            gauge_pressure: 0.0,
            wall_u: 0.0,
            wall_is_fixed_temp: false,
            wall_thermal_mode: WallThermalMode::Adiabatic,
            wall_heat_flux: 0.0,
            temp_k: None,
        }
    } else if low.contains("sym") {
        CustomPatchBc {
            patch_name: patch_name.to_owned(),
            kind: CustomBcKind::Symmetry,
            u: 0.0,
            v: 0.0,
            gauge_pressure: 0.0,
            wall_u: 0.0,
            wall_is_fixed_temp: false,
            wall_thermal_mode: WallThermalMode::Adiabatic,
            wall_heat_flux: 0.0,
            temp_k: None,
        }
    } else {
        CustomPatchBc {
            patch_name: patch_name.to_owned(),
            kind: CustomBcKind::Wall,
            u: 0.0,
            v: 0.0,
            gauge_pressure: 0.0,
            wall_u: 0.0,
            wall_is_fixed_temp: false,
            wall_thermal_mode: WallThermalMode::Adiabatic,
            wall_heat_flux: 0.0,
            temp_k: Some(300.0),
        }
    }
}

/// Build smart default editable rows for every non-empty 2D physical patch of a loaded `.msh`.
#[must_use]
pub fn default_custom_bcs_for_patches(patches: &[String]) -> Vec<CustomPatchBc> {
    patches
        .iter()
        .filter(|p| !is_empty_2d_patch(p))
        .map(|p| default_custom_patch_bc(p))
        .collect()
}

/// Validate custom `.msh` fluid properties and patch BCs and build `(SimpleConfig, BoundarySet, CaseSpec, bc_lines)`.
pub fn build_simple_from_custom_msh(
    mesh: &Mesh,
    mesh_path: &Path,
    fluid: &CustomFluidConfig,
    patch_bcs: &[CustomPatchBc],
    max_iterations: usize,
    residual_tol: f64,
    case_name: &str,
) -> Result<(SimpleConfig, BoundarySet, CaseSpec, Vec<String>), String> {
    if !fluid.rho.is_finite() || fluid.rho <= 0.0 {
        return Err(
            "Invalid fluid density rho (must be finite and > 0) / چگالی rho باید مثبت و متناهی باشد."
                .to_owned(),
        );
    }
    if !fluid.mu.is_finite() || fluid.mu <= 0.0 {
        return Err(
            "Invalid dynamic viscosity mu (must be finite and > 0) / ویسکوزیته mu باید مثبت و متناهی باشد."
                .to_owned(),
        );
    }
    if fluid.solve_energy
        && (!fluid.cp.is_finite() || fluid.cp <= 0.0 || !fluid.k.is_finite() || fluid.k <= 0.0)
    {
        return Err(
            "Invalid thermal properties cp/k (must be finite and > 0) / خواص حرارتی cp و k باید مثبت و متناهی باشند."
                .to_owned(),
        );
    }
    let cp_safe = if fluid.cp.is_finite() && fluid.cp > 0.0 {
        fluid.cp
    } else {
        4182.0
    };
    let k_safe = if fluid.k.is_finite() && fluid.k > 0.0 {
        fluid.k
    } else {
        0.6
    };

    let mut vel_bcs = Vec::with_capacity(mesh.patches.len());
    let mut p_bcs = Vec::with_capacity(mesh.patches.len());
    let mut t_bcs = Vec::with_capacity(mesh.patches.len());
    let mut spec_bcs = Vec::with_capacity(mesh.patches.len());
    let mut bc_lines = Vec::with_capacity(mesh.patches.len());

    let mut has_outlet = false;
    let mut init_vel = [0.0_f64; 3];
    let mut saw_inlet = false;
    let mut t_sum = 0.0_f64;
    let mut t_cnt = 0_usize;

    for patch in &mesh.patches {
        if is_empty_2d_patch(&patch.name) {
            vel_bcs.push(VelocityBc::Symmetry);
            p_bcs.push(PressureBc::ZeroGradient);
            t_bcs.push(ThermalBc::Adiabatic);
            spec_bcs.push(BoundaryConditionSpec {
                patch_name: patch.name.clone(),
                kind: BoundaryKind::Symmetry,
            });
            bc_lines.push(format!("{} -> Symmetry (2D empty)", patch.name));
            continue;
        }
        let Some(bc) = patch_bcs.iter().find(|b| b.patch_name == patch.name) else {
            return Err(format!(
                "Missing boundary condition for patch '{}' / شرط مرزی برای patch '{}' تعریف نشده است.",
                patch.name, patch.name
            ));
        };
        match bc.kind {
            CustomBcKind::Inlet => {
                if !bc.u.is_finite() || !bc.v.is_finite() {
                    return Err(format!(
                        "Non-finite inlet velocity on '{}' / سرعت ورودی روی '{}' نامعتبر است.",
                        bc.patch_name, bc.patch_name
                    ));
                }
                let t_opt = if fluid.solve_energy {
                    let tv = bc.temp_k.unwrap_or(293.15);
                    if !tv.is_finite() || tv <= 0.0 {
                        return Err(format!(
                            "Invalid inlet temperature T on '{}' (must be > 0 K) / دمای ورودی روی '{}' باید مثبت باشد.",
                            bc.patch_name, bc.patch_name
                        ));
                    }
                    t_sum += tv;
                    t_cnt += 1;
                    Some(tv)
                } else {
                    None
                };
                if !saw_inlet {
                    init_vel = [bc.u, bc.v, 0.0];
                    saw_inlet = true;
                }
                vel_bcs.push(VelocityBc::Fixed([bc.u, bc.v, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(t_opt.map_or(ThermalBc::Adiabatic, ThermalBc::FixedTemperature));
                spec_bcs.push(BoundaryConditionSpec {
                    patch_name: bc.patch_name.clone(),
                    kind: BoundaryKind::VelocityInlet {
                        velocity_m_s: [bc.u, bc.v, 0.0],
                        temperature_k: t_opt,
                    },
                });
                bc_lines.push(match t_opt {
                    Some(tv) => format!(
                        "{} -> Inlet (u={}, v={}, T={} K)",
                        bc.patch_name, bc.u, bc.v, tv
                    ),
                    None => format!("{} -> Inlet (u={}, v={})", bc.patch_name, bc.u, bc.v),
                });
            }
            CustomBcKind::Outlet => {
                if !bc.gauge_pressure.is_finite() {
                    return Err(format!(
                        "Non-finite outlet pressure on '{}' / فشار خروجی روی '{}' نامعتبر است.",
                        bc.patch_name, bc.patch_name
                    ));
                }
                has_outlet = true;
                vel_bcs.push(VelocityBc::ZeroGradient);
                p_bcs.push(PressureBc::FixedValue(bc.gauge_pressure));
                t_bcs.push(ThermalBc::Adiabatic);
                spec_bcs.push(BoundaryConditionSpec {
                    patch_name: bc.patch_name.clone(),
                    kind: BoundaryKind::PressureOutlet {
                        gauge_pressure_pa: bc.gauge_pressure,
                        temperature_k: None,
                    },
                });
                bc_lines.push(format!(
                    "{} -> Outlet (p={} Pa)",
                    bc.patch_name, bc.gauge_pressure
                ));
            }
            CustomBcKind::Wall => {
                if !bc.wall_u.is_finite() {
                    return Err(format!(
                        "Non-finite wall velocity on '{}' / سرعت دیواره روی '{}' نامعتبر است.",
                        bc.patch_name, bc.patch_name
                    ));
                }
                let eff_mode = if bc.wall_thermal_mode == WallThermalMode::Adiabatic
                    && bc.wall_is_fixed_temp
                {
                    WallThermalMode::FixedTemp
                } else {
                    bc.wall_thermal_mode
                };
                let (t_opt, q_opt, therm_bc) = if !fluid.solve_energy {
                    (None, None, ThermalBc::Adiabatic)
                } else {
                    match eff_mode {
                        WallThermalMode::Adiabatic => (None, Some(0.0), ThermalBc::Adiabatic),
                        WallThermalMode::FixedTemp => {
                            let tv = bc.temp_k.unwrap_or(300.0);
                            if !tv.is_finite() || tv <= 0.0 {
                                return Err(format!(
                                    "Invalid wall temperature T_w on '{}' (must be > 0 K) / دمای دیواره روی '{}' باید مثبت باشد.",
                                    bc.patch_name, bc.patch_name
                                ));
                            }
                            t_sum += tv;
                            t_cnt += 1;
                            (Some(tv), None, ThermalBc::FixedTemperature(tv))
                        }
                        WallThermalMode::HeatFlux => {
                            let q = bc.wall_heat_flux;
                            if !q.is_finite() {
                                return Err(format!(
                                    "Invalid wall heat flux q'' on '{}' / شار حرارتی دیواره روی '{}' نامعتبر است.",
                                    bc.patch_name, bc.patch_name
                                ));
                            }
                            (None, Some(q), ThermalBc::FixedHeatFlux(q))
                        }
                    }
                };
                vel_bcs.push(VelocityBc::Fixed([bc.wall_u, 0.0, 0.0]));
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(therm_bc);
                spec_bcs.push(BoundaryConditionSpec {
                    patch_name: bc.patch_name.clone(),
                    kind: BoundaryKind::NoSlipWall {
                        velocity_m_s: if bc.wall_u.abs() > 0.0 {
                            Some([bc.wall_u, 0.0, 0.0])
                        } else {
                            None
                        },
                        temperature_k: t_opt,
                        heat_flux_w_m2: q_opt,
                    },
                });
                bc_lines.push(match (t_opt, q_opt) {
                    (Some(tv), _) => format!(
                        "{} -> Wall (u_w={}, T_w={} K)",
                        bc.patch_name, bc.wall_u, tv
                    ),
                    (None, Some(q)) if eff_mode == WallThermalMode::HeatFlux => format!(
                        "{} -> Wall (u_w={}, q''={} W/m^2)",
                        bc.patch_name, bc.wall_u, q
                    ),
                    _ => format!("{} -> Wall (u_w={}, Adiabatic)", bc.patch_name, bc.wall_u),
                });
            }
            CustomBcKind::Symmetry | CustomBcKind::Axis => {
                vel_bcs.push(VelocityBc::Symmetry);
                p_bcs.push(PressureBc::ZeroGradient);
                t_bcs.push(ThermalBc::Adiabatic);
                spec_bcs.push(BoundaryConditionSpec {
                    patch_name: bc.patch_name.clone(),
                    kind: BoundaryKind::Symmetry,
                });
                bc_lines.push(if bc.kind == CustomBcKind::Axis {
                    format!("{} -> Axis (r=0 symmetry)", bc.patch_name)
                } else {
                    format!("{} -> Symmetry", bc.patch_name)
                });
            }
        }
    }

    if !has_outlet {
        return Err(
            "Incompatible boundary conditions: at least one Outlet patch is required / شرایط مرزی ناسازگار است: حداقل یک مرز خروجی (Outlet) لازم است."
                .to_owned(),
        );
    }

    let t_init = if t_cnt > 0 {
        t_sum / t_cnt as f64
    } else {
        293.15
    };
    let tol = residual_tol.clamp(1e-12, 0.5);
    let max_it = max_iterations.max(10);

    let cfg = SimpleConfig {
        rho: fluid.rho,
        mu: fluid.mu,
        cp: cp_safe,
        k: k_safe,
        max_iterations: max_it,
        residual_tolerance: tol,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.85,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: fluid.solve_energy,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: init_vel,
        initial_pressure: 0.0,
        initial_temperature: t_init,
        log_every: None,
    };

    let spec = CaseSpec {
        schema_version: SCHEMA_VERSION.to_owned(),
        case_name: case_name.to_owned(),
        flow_regime: if fluid.solve_energy {
            FlowRegime::ThermalBoussinesq
        } else {
            FlowRegime::LaminarIncompressible
        },
        fluid: FluidProperties {
            density_kg_m3: fluid.rho,
            dynamic_viscosity_pa_s: fluid.mu,
            specific_heat_j_kg_k: cp_safe,
            thermal_conductivity_w_m_k: k_safe,
        },
        mesh_path: mesh_path.display().to_string(),
        boundaries: spec_bcs,
        solver: SolverConfig {
            max_iterations: max_it as u64,
            residual_tolerance: tol,
            velocity_urf: 0.7,
            pressure_urf: 0.3,
            energy_urf: fluid.solve_energy.then_some(0.85),
            turbulence_urf: None,
            gravity_m_s2: fluid.solve_energy.then_some([0.0, 0.0, 0.0]),
            thermal_expansion_1_k: fluid.solve_energy.then_some(1e-5),
            reference_temperature_k: fluid.solve_energy.then_some(t_init),
        },
    };
    spec.validate().map_err(|e| e.to_string())?;

    Ok((
        cfg,
        BoundarySet {
            velocity: vel_bcs,
            pressure: p_bcs,
            thermal: t_bcs,
        },
        spec,
        bc_lines,
    ))
}

/// Spawn a real steady SIMPLE solve on an external Gmsh v4.1 2D `.msh` with user-edited BCs.
pub fn spawn_custom_msh_solver_job(
    params: RunParams,
    setup: CustomMshSetup,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    spawn_custom_msh_solver_job_with_coord(params, setup, CoordinateSystem::Planar2D, cancel, tx);
}

/// Same as [`spawn_custom_msh_solver_job`] with explicit [`CoordinateSystem`].
pub fn spawn_custom_msh_solver_job_with_coord(
    params: RunParams,
    setup: CustomMshSetup,
    coord: CoordinateSystem,
    cancel: std::sync::Arc<AtomicBool>,
    tx: Sender<WorkerMsg>,
) {
    std::thread::spawn(move || {
        let pool_res = rayon::ThreadPoolBuilder::new()
            .num_threads(params.max_threads.max(1))
            .build();
        let exec = || run_custom_msh_job(&params, &setup, coord, &cancel, &tx);
        let res = match pool_res {
            Ok(pool) => pool.install(exec),
            Err(_) => exec(),
        };
        if let Err(err) = res {
            let _ = tx.send(WorkerMsg::Error(err));
        }
    });
}

fn run_custom_msh_job(
    params: &RunParams,
    setup: &CustomMshSetup,
    coord: CoordinateSystem,
    cancel: &AtomicBool,
    tx: &Sender<WorkerMsg>,
) -> Result<(), String> {
    let t0 = Instant::now();
    let (b_opts, precond) = backend_opts(params);
    let base_mesh = parse_gmsh_v41_file(&setup.mesh_path).map_err(|e| e.to_string())?;
    let mut z_planes = BTreeSet::new();
    for &z in &base_mesh.nodes_z {
        z_planes.insert((z * 1.0e6).round() as i64);
        if z_planes.len() > 2 {
            break;
        }
    }
    if z_planes.len() > 2 {
        return Err(
            "Incompatible 3D volume mesh (>2 Z planes) / مش سه‌بعدی با حلگر دوبعدی GUI سازگار نیست."
                .to_owned(),
        );
    }
    let mesh = if coord == CoordinateSystem::Axisymmetric2D {
        to_axisymmetric_1rad(&base_mesh).map_err(|e| e.to_string())?
    } else {
        base_mesh
    };

    let raw_msh = std::fs::read(&setup.mesh_path).map_err(|e| e.to_string())?;
    let digest = sha256_hex(&raw_msh);
    let case_name = setup
        .mesh_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("custom_msh")
        .to_owned();
    let (cfg, bcs, _spec, _bc_lines) = build_simple_from_custom_msh(
        &mesh,
        &setup.mesh_path,
        &setup.fluid,
        &setup.patch_bcs,
        params.max_iterations,
        params.residual_tol,
        &case_name,
    )?;

    let mut last_sent = 0_usize;
    let mut cb = |prog: SolveProgress| {
        if prog.iter == 1 || prog.iter >= last_sent + 5 {
            last_sent = prog.iter;
            let _ = tx.send(WorkerMsg::Progress(prog));
        }
    };
    let (sol, rep, _pi, backend_used) = SimpleSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        precond,
        b_opts,
        Some(cancel),
        Some(&mut cb),
        &case_name,
        &digest,
    )
    .map_err(|e| e.to_string())?;
    let max_u = sol
        .velocity
        .x
        .iter()
        .zip(sol.velocity.y.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(0.0_f64, f64::max);
    let snap = FieldSnapshot::from_solution(
        case_name.clone(),
        mesh,
        sol.velocity.x,
        sol.velocity.y,
        sol.velocity.z,
        sol.pressure.values,
        sol.temperature.map(|t| t.values),
    );
    let _ = tx.send(WorkerMsg::Finished {
        outcome: RunOutcome {
            case_name,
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
            qoi_summary: format!("cells={} max_u={max_u:.4}", snap.mesh.n_cells),
            y_plus_min: None,
            y_plus_max: None,
        },
        snapshot: Box::new(snap),
    });
    Ok(())
}
