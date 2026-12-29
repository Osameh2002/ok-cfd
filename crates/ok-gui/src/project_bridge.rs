//! Clean bridge connecting `ok-gui` state to versioned **`.okproj` v1** project files and the
//! **6 solved offline coursework labs** under `examples/lab_manual/`.

use std::path::PathBuf;

use ok_io::{
    OkProject, ProjectCaseSpec, ProjectFluid, ProjectPatchBc, ProjectResults,
    ProjectSolverSettings, ProjectXyCurve, ReportGciInfo, ResidualPoint, XyCurve,
};
use ok_mesh::CoordinateSystem;
use ok_solver::SolveProgress;

use crate::worker::{
    BackendChoice, CaseChoice, CustomBcKind, CustomFluidConfig, CustomPatchBc, GuiGciSummary,
    ParametricBuilderState, ParametricShape, PrecondChoice, RunOutcome, WallThermalMode,
};

/// Metadata descriptor for one of the 6 built-in offline coursework labs.
#[derive(Debug, Clone, Copy)]
pub struct BuiltinLab {
    pub num: u8,
    pub slug: &'static str,
    pub filename: &'static str,
    pub title_en: &'static str,
    pub title_fa: &'static str,
    pub ref_en: &'static str,
    pub ref_fa: &'static str,
    pub case_choice: CaseChoice,
    pub coord_system: CoordinateSystem,
    pub transient_vortex: bool,
    pub grid_n: usize,
    pub param: f64,
    pub parametric_shape: Option<ParametricShape>,
    pub dt: Option<f64>,
    pub steps: Option<usize>,
}

/// Ordered catalog of the 6 solved offline university labs (`Lab 01` .. `Lab 06`).
pub const BUILTIN_LABS: [BuiltinLab; 6] = [
    BuiltinLab {
        num: 1,
        slug: "poiseuille_channel",
        filename: "01_poiseuille_channel.okproj",
        title_en: "Lab 01: Laminar Channel (Poiseuille 2D)",
        title_fa: "آزمایش 1: جریان آرام کانال (Poiseuille 2D)",
        ref_en: "Analytical f = 96 / Re_Dh",
        ref_fa: "تحلیلی f = 96 / Re_Dh",
        case_choice: CaseChoice::Poiseuille2D,
        coord_system: CoordinateSystem::Planar2D,
        transient_vortex: false,
        grid_n: 20,
        param: 20.0,
        parametric_shape: None,
        dt: None,
        steps: None,
    },
    BuiltinLab {
        num: 2,
        slug: "axisym_hagen_poiseuille",
        filename: "02_axisym_hagen_poiseuille.okproj",
        title_en: "Lab 02: Circular Pipe (Axisymmetric + q'')",
        title_fa: "آزمایش 2: لوله دایره‌ای (متقارن‌محوری + شار ثابت)",
        ref_en: "u_max/U=2.0, f=64/Re_D, Nu_D=48/11",
        ref_fa: "u_max/U=2.0, f=64/Re_D, Nu_D=48/11",
        case_choice: CaseChoice::PipeAxisym,
        coord_system: CoordinateSystem::Axisymmetric2D,
        transient_vortex: false,
        grid_n: 24,
        param: 20.0,
        parametric_shape: None,
        dt: None,
        steps: None,
    },
    BuiltinLab {
        num: 3,
        slug: "de_vahl_davis_cavity",
        filename: "03_de_vahl_davis_cavity.okproj",
        title_en: "Lab 03: Natural Convection (De Vahl Davis)",
        title_fa: "آزمایش 3: جابه‌جایی طبیعی حفره (De Vahl Davis)",
        ref_en: "Ra = 1e3..1e6, Nu_avg (Secondary)",
        ref_fa: "Ra = 1e3..1e6, Nu_avg (مرجع ثانویه)",
        case_choice: CaseChoice::DeVahlDavis,
        coord_system: CoordinateSystem::Planar2D,
        transient_vortex: false,
        grid_n: 32,
        param: 1e4,
        parametric_shape: None,
        dt: None,
        steps: None,
    },
    BuiltinLab {
        num: 4,
        slug: "internal_pressure_drop_elbow",
        filename: "04_internal_pressure_drop_elbow.okproj",
        title_en: "Lab 04: Internal Pressure Drop (90° Elbow)",
        title_fa: "آزمایش 4: افت فشار داخلی (زانویی 90°)",
        ref_en: "ΔP & K_L,total = ΔP / (0.5·ρ·U²) (friction + bend)",
        ref_fa: "ΔP و K_L,total (اصطکاک آرام + انحنا)",
        case_choice: CaseChoice::CustomFile,
        coord_system: CoordinateSystem::Planar2D,
        transient_vortex: false,
        grid_n: 16,
        param: 100.0,
        parametric_shape: Some(ParametricShape::Elbow90),
        dt: None,
        steps: None,
    },
    BuiltinLab {
        num: 5,
        slug: "bfs_turbulent_er1125",
        filename: "05_bfs_turbulent_er1125.okproj",
        title_en: "Lab 05: Turbulent Step (BFS ER=1.125, SST)",
        title_fa: "آزمایش 5: جریان توربولانس پله پس‌رو (BFS ER=1.125)",
        ref_en: "xr/H, Cf/Cp vs NASA TMR raw exp",
        ref_fa: "xr/H و Cf/Cp مقابل داده خام NASA TMR",
        case_choice: CaseChoice::Bfs,
        coord_system: CoordinateSystem::Planar2D,
        transient_vortex: false,
        grid_n: 24,
        param: 36_000.0,
        parametric_shape: Some(ParametricShape::Bfs),
        dt: None,
        steps: None,
    },
    BuiltinLab {
        num: 6,
        slug: "vortex_shedding_channel_block",
        filename: "06_vortex_shedding_channel_block.okproj",
        title_en: "Lab 06: Vortex Shedding (Channel+Block, Re=100)",
        title_fa: "آزمایش 6: گردابه‌ریزی گذرا (Channel+Block, Re=100)",
        ref_en: "Cd, Cl, St, self-sustained limit cycle",
        ref_fa: "Cd, Cl, St و نوسان خودپایدار",
        case_choice: CaseChoice::CustomFile,
        coord_system: CoordinateSystem::Planar2D,
        transient_vortex: true,
        grid_n: 48,
        param: 100.0,
        parametric_shape: Some(ParametricShape::ChannelBlock),
        dt: Some(0.08),
        steps: Some(1000),
    },
];

/// Locate `examples/lab_manual/` preferring the folder beside `current_exe()` so extracted
/// student ZIP bundles work standalone anywhere without a Git repository.
#[must_use]
pub fn find_lab_manual_dir() -> Option<PathBuf> {
    find_bundled_dir("examples/lab_manual")
}

/// Locate `examples/student_templates/` preferring the folder beside `current_exe()`.
#[must_use]
pub fn find_student_templates_dir() -> Option<PathBuf> {
    find_bundled_dir("examples/student_templates")
}

fn find_bundled_dir(rel: &str) -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(4);
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(rel));
            candidates.push(dir.join("../..").join(rel));
        }
    }
    candidates.push(PathBuf::from(rel));
    candidates.push(PathBuf::from(r"E:\ok-cfd").join(rel));
    candidates.into_iter().find(|p| p.is_dir())
}

#[must_use]
pub fn case_choice_to_preset_id(case: CaseChoice) -> Option<&'static str> {
    match case {
        CaseChoice::Poiseuille2D => Some("poiseuille_2d"),
        CaseChoice::PipeAxisym => Some("pipe_axisym"),
        CaseChoice::Cavity => Some("cavity"),
        CaseChoice::DeVahlDavis => Some("de_vahl_davis"),
        CaseChoice::Bfs => Some("bfs"),
        CaseChoice::CustomFile => None,
    }
}

#[must_use]
pub fn preset_id_to_case_choice(id: &str) -> Option<CaseChoice> {
    match id {
        "poiseuille_2d" => Some(CaseChoice::Poiseuille2D),
        "pipe_axisym" => Some(CaseChoice::PipeAxisym),
        "cavity" => Some(CaseChoice::Cavity),
        "de_vahl_davis" => Some(CaseChoice::DeVahlDavis),
        "bfs" => Some(CaseChoice::Bfs),
        _ => None,
    }
}

#[must_use]
pub fn backend_to_str(b: BackendChoice) -> &'static str {
    match b {
        BackendChoice::GpuFirst => "gpu_first",
        BackendChoice::Auto => "auto",
        BackendChoice::Cpu => "cpu",
    }
}

#[must_use]
pub fn str_to_backend(s: &str) -> BackendChoice {
    match s {
        "auto" => BackendChoice::Auto,
        "cpu" => BackendChoice::Cpu,
        _ => BackendChoice::GpuFirst,
    }
}

#[must_use]
pub fn precond_to_str(p: PrecondChoice) -> &'static str {
    match p {
        PrecondChoice::Amg => "amg",
        PrecondChoice::GpuPcg => "gpu_pcg",
        PrecondChoice::Sgs => "sgs",
    }
}

#[must_use]
pub fn str_to_precond(s: &str) -> PrecondChoice {
    match s {
        "gpu_pcg" => PrecondChoice::GpuPcg,
        "sgs" => PrecondChoice::Sgs,
        _ => PrecondChoice::Amg,
    }
}

#[must_use]
pub fn custom_bcs_to_project(bcs: &[CustomPatchBc]) -> Vec<ProjectPatchBc> {
    bcs.iter()
        .map(|b| ProjectPatchBc {
            patch_name: b.patch_name.clone(),
            kind: match b.kind {
                CustomBcKind::Inlet => "Inlet",
                CustomBcKind::Outlet => "Outlet",
                CustomBcKind::Wall => "Wall",
                CustomBcKind::Symmetry => "Symmetry",
                CustomBcKind::Axis => "Axis",
            }
            .to_owned(),
            u: b.u,
            v: b.v,
            gauge_pressure: b.gauge_pressure,
            wall_u: b.wall_u,
            wall_thermal_mode: match b.wall_thermal_mode {
                WallThermalMode::Adiabatic => "Adiabatic",
                WallThermalMode::FixedTemp => "FixedTemp",
                WallThermalMode::HeatFlux => "HeatFlux",
            }
            .to_owned(),
            wall_heat_flux: b.wall_heat_flux,
            temp_k: b.temp_k,
        })
        .collect()
}

#[must_use]
pub fn project_bcs_to_custom(bcs: &[ProjectPatchBc]) -> Vec<CustomPatchBc> {
    bcs.iter()
        .map(|b| {
            let wmode = match b.wall_thermal_mode.as_str() {
                "FixedTemp" => WallThermalMode::FixedTemp,
                "HeatFlux" => WallThermalMode::HeatFlux,
                _ => WallThermalMode::Adiabatic,
            };
            CustomPatchBc {
                patch_name: b.patch_name.clone(),
                kind: match b.kind.as_str() {
                    "Inlet" => CustomBcKind::Inlet,
                    "Outlet" => CustomBcKind::Outlet,
                    "Symmetry" => CustomBcKind::Symmetry,
                    "Axis" => CustomBcKind::Axis,
                    _ => CustomBcKind::Wall,
                },
                u: b.u,
                v: b.v,
                gauge_pressure: b.gauge_pressure,
                wall_u: b.wall_u,
                wall_is_fixed_temp: wmode == WallThermalMode::FixedTemp,
                wall_thermal_mode: wmode,
                wall_heat_flux: b.wall_heat_flux,
                temp_k: b.temp_k,
            }
        })
        .collect()
}

/// Snapshot current GUI parameters and optional solved outputs into a sealed `.okproj` v1 document.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_okproj_from_gui(
    case_choice: CaseChoice,
    transient_selected: bool,
    coord_system: CoordinateSystem,
    case_name: String,
    grid_n: usize,
    param: f64,
    stretch_beta: f64,
    use_wall_stretch: bool,
    custom_path: &str,
    geo_state: &ParametricBuilderState,
    has_parametric_mesh: bool,
    fluid: &CustomFluidConfig,
    patch_bcs: &[CustomPatchBc],
    backend_choice: BackendChoice,
    precond_choice: PrecondChoice,
    max_iters: usize,
    tol_requested: f64,
    max_threads: usize,
    vortex_re: f64,
    vortex_dt: f64,
    vortex_steps: usize,
    outcome: Option<&RunOutcome>,
    history: &[SolveProgress],
    vortex_samples: &[(f64, f64, f64)],
    xy_curves: &[XyCurve],
    gci: Option<&GuiGciSummary>,
) -> OkProject {
    let (mode, mesh_path, parametric_shape, parametric_params_json) = if transient_selected {
        (
            "transient_vortex".to_owned(),
            None,
            Some("channel_block".to_owned()),
            None,
        )
    } else if has_parametric_mesh && matches!(case_choice, CaseChoice::CustomFile) {
        (
            "parametric".to_owned(),
            None,
            Some(geo_state.shape.slug().to_owned()),
            None,
        )
    } else if matches!(case_choice, CaseChoice::CustomFile)
        && custom_path.to_ascii_lowercase().ends_with(".msh")
    {
        (
            "custom_msh".to_owned(),
            Some(custom_path.to_owned()),
            None,
            None,
        )
    } else if matches!(case_choice, CaseChoice::CustomFile) && !custom_path.trim().is_empty() {
        (
            "custom_json".to_owned(),
            Some(custom_path.to_owned()),
            None,
            None,
        )
    } else {
        ("preset".to_owned(), None, None, None)
    };

    let spec = ProjectCaseSpec {
        mode,
        preset_id: if transient_selected {
            Some("channel_block_vortex".to_owned())
        } else {
            case_choice_to_preset_id(case_choice).map(str::to_owned)
        },
        case_name,
        grid_n: grid_n.max(1),
        param: if transient_selected { vortex_re } else { param },
        stretch_beta: stretch_beta.clamp(0.0, 2.5),
        use_wall_stretch,
        mesh_path,
        parametric_shape,
        parametric_params_json,
        coord_system,
        fluid: ProjectFluid {
            rho: fluid.rho,
            mu: fluid.mu,
            cp: fluid.cp,
            k: fluid.k,
            solve_energy: fluid.solve_energy,
        },
        patch_bcs: custom_bcs_to_project(patch_bcs),
        solver: ProjectSolverSettings {
            backend: backend_to_str(backend_choice).to_owned(),
            preconditioner: precond_to_str(precond_choice).to_owned(),
            max_iters: max_iters.max(1),
            tol_requested: tol_requested.max(1e-12),
            dt: transient_selected.then_some(vortex_dt),
            steps: transient_selected.then_some(vortex_steps),
            max_threads: max_threads.max(1),
        },
    };

    let results = outcome.map(|o| ProjectResults {
        case_name: o.case_name.clone(),
        iterations: o.iterations,
        converged: o.converged,
        termination: o.termination.clone(),
        verification: o.verification.clone(),
        validation: o.validation.clone(),
        res_u: o.res_u,
        res_v: o.res_v,
        res_p: o.res_p,
        tol_effective: o.tol_effective,
        mass_imbalance: o.mass_imbalance,
        backend_used: o.backend_used.clone(),
        elapsed_ms: o.elapsed_ms,
        qoi_summary: o.qoi_summary.clone(),
        y_plus_min: o.y_plus_min,
        y_plus_max: o.y_plus_max,
        residuals: history
            .iter()
            .map(|p| ResidualPoint {
                iter: p.iter,
                res_u: p.res_u,
                res_v: p.res_v,
                res_p: p.res_p,
                res_t: p.res_t,
                mass_imbalance: p.mass_imbalance,
            })
            .collect(),
        force_series: vortex_samples
            .iter()
            .map(|&(t, cd, cl)| [t, cd, cl])
            .collect(),
        xy_profiles: xy_curves
            .iter()
            .map(|c| ProjectXyCurve {
                id: c.id.to_owned(),
                title_en: c.title_en.to_owned(),
                title_fa: c.title_fa.to_owned(),
                x_label: c.x_label.to_owned(),
                y_label: c.y_label.to_owned(),
                points: c.points.clone(),
            })
            .collect(),
        gci: gci.map(|g| ReportGciInfo {
            case_name: g.case_name.clone(),
            param_label: g.param_label.clone(),
            grids: g.grids,
            observed_order_p: g.observed_order_p,
            gci_fine_percent: g.gci_fine_percent,
            json_path: g.json_path.display().to_string(),
        }),
    });

    OkProject::new(spec, results)
}

/// Build an offline [`ok_io::HtmlReportData`] payload cleanly from live GUI state.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_html_report_data(
    lang: crate::i18n::Lang,
    release_label: &str,
    snap: &crate::viewport::FieldSnapshot,
    outcome: Option<&RunOutcome>,
    last_case_source: Option<&str>,
    last_case_sha256: Option<&str>,
    last_fluid_summary: Option<&str>,
    last_bc_lines: &[String],
    history: &[SolveProgress],
    last_gci_summary: Option<&GuiGciSummary>,
    residual_tol_exp: f64,
) -> ok_io::HtmlReportData {
    let q = snap.mesh.inspect_quality();
    let max_u = snap
        .ux
        .iter()
        .zip(snap.uy.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(0.0_f64, f64::max);
    let hist: Vec<ResidualPoint> = history
        .iter()
        .map(|p| ResidualPoint {
            iter: p.iter,
            res_u: p.res_u,
            res_v: p.res_v,
            res_p: p.res_p,
            res_t: p.res_t,
            mass_imbalance: p.mass_imbalance,
        })
        .collect();
    let gci = last_gci_summary.map(|g| ReportGciInfo {
        case_name: g.case_name.clone(),
        param_label: g.param_label.clone(),
        grids: g.grids,
        observed_order_p: g.observed_order_p,
        gci_fine_percent: g.gci_fine_percent,
        json_path: g.json_path.display().to_string(),
    });
    let rlang = match lang {
        crate::i18n::Lang::En => ok_io::ReportLang::En,
        crate::i18n::Lang::Fa => ok_io::ReportLang::Fa,
    };
    let tol_req = 10.0_f64.powf(residual_tol_exp);
    let (nu_value, xr_over_h) = outcome.map_or((None, None), |o| {
        let nu = o
            .qoi_summary
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("Nu_hot="))
            .and_then(|s| s.parse::<f64>().ok());
        let xr = o
            .qoi_summary
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("xr/H="))
            .and_then(|s| s.parse::<f64>().ok());
        (nu, xr)
    });
    ok_io::HtmlReportData {
        lang: rlang,
        release_label: release_label.to_owned(),
        internal_version: ok_core::OK_VERSION.to_owned(),
        title: outcome.map_or_else(
            || format!("OK (ok-cfd) — {} (Preview)", snap.case_label),
            |o| format!("OK (ok-cfd) — {}", o.case_name),
        ),
        case_name: outcome.map_or_else(|| snap.case_label.clone(), |o| o.case_name.clone()),
        case_source: last_case_source
            .map(str::to_owned)
            .unwrap_or_else(|| snap.case_label.clone()),
        case_sha256: last_case_sha256.unwrap_or("N/A").to_owned(),
        backend_used: outcome.map_or_else(
            || "Mesh Inspector (Not Run)".to_owned(),
            |o| o.backend_used.clone(),
        ),
        fluid_summary: last_fluid_summary
            .unwrap_or("See case configuration")
            .to_owned(),
        bc_lines: last_bc_lines.to_vec(),
        mesh_n_cells: snap.mesh.n_cells,
        mesh_n_nodes: snap.mesh.n_nodes(),
        mesh_n_internal_faces: snap.mesh.n_internal_faces,
        mesh_n_boundary_faces: snap.mesh.n_boundary_faces,
        mesh_quality_status: q.status.as_str().to_owned(),
        mesh_max_non_orth_deg: q.max_non_orthogonality_deg,
        mesh_max_skewness: q.max_skewness,
        mesh_max_aspect_ratio: q.max_aspect_ratio,
        mesh_gauss_closure_err: q.max_gauss_closure_error,
        iterations: outcome.map_or(0, |o| o.iterations),
        elapsed_ms: outcome.map_or(0.0, |o| o.elapsed_ms),
        termination: outcome.map_or_else(|| "NotRun".to_owned(), |o| o.termination.clone()),
        verification: outcome.map_or_else(|| "Unproven".to_owned(), |o| o.verification.clone()),
        validation: outcome.map_or_else(|| "Unproven".to_owned(), |o| o.validation.clone()),
        res_u: outcome.map_or(0.0, |o| o.res_u),
        res_v: outcome.map_or(0.0, |o| o.res_v),
        res_p: outcome.map_or(0.0, |o| o.res_p),
        res_t: outcome
            .and_then(|_| history.last())
            .map(|p| p.res_t)
            .filter(|&v| v > 0.0),
        tol_requested: outcome.map_or(tol_req, |o| o.tol_requested),
        tol_effective: outcome.map_or(tol_req, |o| o.tol_effective),
        mass_imbalance: outcome.map_or(0.0, |o| o.mass_imbalance),
        max_u,
        qoi_summary: outcome.map_or_else(
            || format!("cells={}", snap.mesh.n_cells),
            |o| o.qoi_summary.clone(),
        ),
        y_plus_min: outcome.and_then(|o| o.y_plus_min),
        y_plus_max: outcome.and_then(|o| o.y_plus_max),
        nu_value,
        xr_over_h,
        history: hist,
        gci,
    }
}

/// Resolve a lab file path if `examples/lab_manual/<filename>` exists on disk.
#[must_use]
pub fn lab_okproj_path(lab: &BuiltinLab) -> Option<PathBuf> {
    let dir = find_lab_manual_dir()?;
    let p = dir.join(lab.filename);
    p.is_file().then_some(p)
}
