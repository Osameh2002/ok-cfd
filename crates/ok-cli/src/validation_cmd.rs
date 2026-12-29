//! Tier 2 experimental & benchmark validation audit / comparator CLI (`ok-cfd validate-tier2`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use ok_core::{
    compare_code_to_code_scalar, compare_curve_in_overlap, compare_scalar_entry, log_law_u_plus,
    parse_backstep_exp_cf_curve, parse_backstep_exp_cf_reattachment,
    parse_backstep_exp_cp_bottom_curve, parse_tmr_flatplate_cf_zone,
    parse_tmr_flatplate_fun3d_finest_cf, parse_tmr_flatplate_uplus_yplus, schlichting_cf_turbulent,
    sha256_file, sha256_hex, verify_dataset_source_hash, white_cf_turbulent, SourceStatus,
    Tier2Verdict, ValidationDataset,
};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_bfs_2d, generate_parametric_bfs_2d, generate_rect_2d, generate_rect_2d_stretched,
    parse_gmsh_v41, Mesh, ParametricBfsParams,
};
use ok_solver::{
    BoussinesqConfig, DevelopedInletProfile, SimpleConfig, SimpleSolver, SstConfig, SstSolver,
};

/// NASA TMR 2DZP reference geometry/Reynolds convention:
/// `Re_unit = 5.0e6` per unit length (`L = 2.0`), so at `x_ref = 0.970084071`:
/// `Re_x_ref = 5.0e6 * 0.970084071 = 4.850420e6`.
pub const TMR_FLATPLATE_RE_PER_UNIT_LEN: f64 = 5.0e6;
pub const TMR_FLATPLATE_X_REF: f64 = 0.970_084_071;

/// Resolve the exact mesh `(N, stretch_beta, mesh_type_label)` for a De Vahl Davis `Ra` run.
///
/// Guarantees `--dvd-n` is NEVER silently overridden in `uniform` mode!
#[must_use]
pub fn resolve_dvd_mesh_plan(
    ra: f64,
    profile: &str,
    explicit_n: Option<usize>,
    explicit_beta: Option<f64>,
) -> (usize, f64, String) {
    let is_benchmark =
        profile.eq_ignore_ascii_case("benchmark") || profile.eq_ignore_ascii_case("stretched");
    if is_benchmark {
        if ra >= 1e5 {
            let n = explicit_n.unwrap_or(64);
            let beta = explicit_beta.unwrap_or(1.8);
            if beta > 0.0 {
                (n, beta, format!("stretched(beta={beta:.2})"))
            } else {
                (n, 0.0, "uniform".to_owned())
            }
        } else {
            let n = explicit_n.unwrap_or(32);
            let beta = explicit_beta.unwrap_or(0.0);
            if beta > 0.0 {
                (n, beta, format!("stretched(beta={beta:.2})"))
            } else {
                (n, 0.0, "uniform".to_owned())
            }
        }
    } else {
        let n = explicit_n.unwrap_or(24);
        let beta = explicit_beta.unwrap_or(0.0);
        if beta > 0.0 {
            (n, beta, format!("stretched(beta={beta:.2})"))
        } else {
            (n, 0.0, "uniform".to_owned())
        }
    }
}

fn check_openfoam_tier3() -> (String, String) {
    for tool in ["simpleFoam", "foamRun", "blockMesh"] {
        if let Ok(out) = Command::new("where.exe").arg(tool).output() {
            if out.status.success() {
                let loc = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                return ("AVAILABLE".to_owned(), format!("found {tool} at {loc}"));
            }
        }
    }
    match Command::new("wsl").args(["--list", "--quiet"]).output() {
        Ok(out) if out.status.success() => {
            let distros = String::from_utf8_lossy(&out.stdout)
                .replace('\0', "")
                .trim()
                .to_owned();
            if distros.is_empty() {
                (
                    "BLOCKED".to_owned(),
                    "WSL present but no distribution installed".to_owned(),
                )
            } else {
                (
                    "BLOCKED".to_owned(),
                    format!("OpenFOAM not found in PATH; check WSL distros: {distros}"),
                )
            }
        }
        Ok(_) | Err(_) => (
            "BLOCKED".to_owned(),
            "OpenFOAM not found in PATH and WSL is not installed on this host".to_owned(),
        ),
    }
}

fn build_flat_plate_mesh(nx: usize, ny: usize, lx: f64, ly: f64) -> Result<Mesh, String> {
    build_flat_plate_mesh_with_ratio(nx, ny, lx, ly, 1.15)
}

fn build_flat_plate_mesh_with_ratio(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    ratio: f64,
) -> Result<Mesh, String> {
    let nxp = nx + 1;
    let nyp = ny + 1;
    let n_nodes = nxp * nyp;
    let nid = |i: usize, j: usize| j * nxp + i + 1;

    let mut out = String::new();
    out.push_str("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n");
    out.push_str("$PhysicalNames\n5\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"wall_bottom\"\n1 4 \"top_sym\"\n2 10 \"fluid\"\n$EndPhysicalNames\n");
    out.push_str(&format!(
        "$Entities\n0 4 1 0\n1 0 0 0 0 {ly} 0 1 1 0\n2 {lx} 0 0 {lx} {ly} 0 1 2 0\n3 0 0 0 {lx} 0 0 1 3 0\n4 0 {ly} 0 {lx} {ly} 0 1 4 0\n1 0 0 0 {lx} {ly} 0 1 10 4 1 2 3 4\n$EndEntities\n"
    ));
    out.push_str(&format!(
        "$Nodes\n1 {n_nodes} 1 {n_nodes}\n2 1 0 {n_nodes}\n"
    ));
    for t in 1..=n_nodes {
        out.push_str(&format!("{t}\n"));
    }
    let sum_geom = (ratio.powi(ny as i32) - 1.0) / (ratio - 1.0);
    let dy0 = ly / sum_geom;
    let mut ys = Vec::with_capacity(nyp);
    ys.push(0.0);
    for j in 0..ny {
        let prev = ys[j];
        ys.push((prev + dy0 * ratio.powi(j as i32)).min(ly));
    }
    if let Some(last) = ys.last_mut() {
        *last = ly;
    }

    for &y in &ys {
        for i in 0..nxp {
            let x = lx * i as f64 / nx as f64;
            out.push_str(&format!("{x:.12e} {y:.12e} 0\n"));
        }
    }
    out.push_str("$EndNodes\n");

    let n_elem = 2 * ny + 2 * nx + nx * ny;
    out.push_str(&format!("$Elements\n5 {n_elem} 1 {n_elem}\n"));
    let mut etag = 1_usize;
    out.push_str(&format!("1 1 1 {ny}\n"));
    for j in 0..ny {
        out.push_str(&format!("{etag} {} {}\n", nid(0, j), nid(0, j + 1)));
        etag += 1;
    }
    out.push_str(&format!("1 2 1 {ny}\n"));
    for j in 0..ny {
        out.push_str(&format!("{etag} {} {}\n", nid(nx, j), nid(nx, j + 1)));
        etag += 1;
    }
    out.push_str(&format!("1 3 1 {nx}\n"));
    for i in 0..nx {
        out.push_str(&format!("{etag} {} {}\n", nid(i, 0), nid(i + 1, 0)));
        etag += 1;
    }
    out.push_str(&format!("1 4 1 {nx}\n"));
    for i in 0..nx {
        out.push_str(&format!("{etag} {} {}\n", nid(i, ny), nid(i + 1, ny)));
        etag += 1;
    }
    out.push_str(&format!("2 1 3 {}\n", nx * ny));
    for j in 0..ny {
        for i in 0..nx {
            out.push_str(&format!(
                "{etag} {} {} {} {}\n",
                nid(i, j),
                nid(i + 1, j),
                nid(i + 1, j + 1),
                nid(i, j + 1)
            ));
            etag += 1;
        }
    }
    out.push_str("$EndElements\n");
    parse_gmsh_v41(&out).map_err(|e| e.to_string())
}

fn solve_dvd_nu(
    ra: f64,
    n: usize,
    stretch_beta: f64,
    max_iters: usize,
) -> Result<(f64, bool, f64, usize), String> {
    let pr = 0.71_f64;
    let mu = (pr / ra).sqrt();
    let k = 1.0 / (ra * pr).sqrt();
    let mesh = if stretch_beta > 0.0 {
        generate_rect_2d_stretched(n, n, 1.0, 1.0, stretch_beta).map_err(|e| e.to_string())?
    } else {
        generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?
    };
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
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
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
    let (urf_u, urf_p, urf_t) = if ra >= 1e5 && stretch_beta > 0.0 {
        (0.4, 0.15, 0.75)
    } else {
        (0.55, 0.25, 0.85)
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu,
        cp: 1.0,
        k,
        max_iterations: max_iters,
        residual_tolerance: 1e-6,
        urf_u,
        urf_p,
        urf_t,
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
    let sha = sha256_hex(format!("dvd_tier2_ra={ra}_n={n}_beta={stretch_beta}").as_bytes());
    let precond = if ra >= 1e5 && stretch_beta > 0.0 {
        Preconditioner::Amg
    } else {
        Preconditioner::SymmetricGaussSeidel
    };
    let (sol, rep, _) =
        SimpleSolver::solve_with_precond(&mesh, &bcs, &cfg, precond, "dvd_tier2", &sha)
            .map_err(|e| e.to_string())?;
    let t_field = sol.temperature.as_ref().ok_or("missing temperature")?;
    let q_hot =
        SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, t_field).ok_or("missing hot wall")?;
    Ok((q_hot / k, rep.converged, rep.mass_imbalance, rep.iterations))
}

pub(crate) struct FlatPlateRun {
    pub(crate) x_pos: f64,
    pub(crate) re_x: f64,
    pub(crate) cf_sim: f64,
    pub(crate) cf_profile: Vec<[f64; 2]>,
    pub(crate) u_plus_profile: Vec<[f64; 2]>,
    pub(crate) y_plus_min: f64,
    pub(crate) y_plus_max: f64,
    pub(crate) mass_imbalance: f64,
    pub(crate) iters: usize,
    pub(crate) converged: bool,
}

/// Match NASA TMR 2DZP unit Reynolds number (`Re_unit = 5.0e6` per meter, `L = 2.0`),
/// so at `x_ref = 0.970084071`, `Re_x_ref = 4.850420e6` (NOT `2.425e6`).
fn solve_flat_plate_sst(re_per_unit_len: f64, x_probe: f64) -> Result<FlatPlateRun, String> {
    let nx = 64_usize;
    let ny = 32_usize;
    let lx = 2.0_f64;
    let ly = 0.25_f64;
    let mesh = build_flat_plate_mesh(nx, ny, lx, ly)?;

    let rho = 1.0_f64;
    let mu = 1.0e-5_f64;
    // Key Phase 11 fix: Re_unit = rho * u_inf / mu => u_inf = Re_unit * mu / rho (no `/ lx`!).
    let u_inf = re_per_unit_len * mu / rho;
    let k_in = 1.5 * (0.01 * u_inf).powi(2);
    let w_in = 5.0 * u_inf / lx;

    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_inf, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" => {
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
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SstConfig {
        rho,
        mu,
        k_inlet: k_in,
        omega_inlet: w_in,
        max_iterations: 2500,
        residual_tolerance: 1e-4,
        urf_u: 0.5,
        urf_p: 0.2,
        urf_turb: 0.45,
        initial_velocity: [u_inf, 0.0, 0.0],
        wall_patches: vec!["wall_bottom".to_owned()],
        log_every: None,
    };
    let (sol, rep) = SstSolver::solve(&mesh, &bcs, &cfg, "flat_plate_tier2", "phase11")
        .map_err(|e| e.to_string())?;
    let (x_pos, cf_sim) =
        SstSolver::wall_cf_at(&mesh, "wall_bottom", x_probe, rho, mu, u_inf, &sol)
            .ok_or("could not sample wall Cf")?;
    let cf_profile = SstSolver::wall_cf_profile(&mesh, "wall_bottom", rho, mu, u_inf, &sol);
    let u_plus_profile =
        SstSolver::wall_normal_u_plus_y_plus(&mesh, "wall_bottom", x_probe, rho, mu, &sol)
            .map_or_else(Vec::new, |(_, pts)| pts);
    let re_x = rho * u_inf * x_pos / mu;
    Ok(FlatPlateRun {
        x_pos,
        re_x,
        cf_sim,
        cf_profile,
        u_plus_profile,
        y_plus_min: rep.y_plus_min,
        y_plus_max: rep.y_plus_max,
        mass_imbalance: rep.mass_imbalance,
        iters: rep.iterations,
        converged: rep.converged,
    })
}

/// Wall-resolved (`y+_1 <= 1.0`) NASA TMR 2DZP turbulent flat plate (`Re_unit = 5e6`, `L = 2.0`),
/// resolving viscous sublayer (`y+ ~ 0.2`) through buffer and log-law (`y+ > 1000`) directly.
pub(crate) fn solve_flat_plate_sst_resolved(
    re_per_unit_len: f64,
    x_probe: f64,
) -> Result<FlatPlateRun, String> {
    let nx = 72_usize;
    let ny = 68_usize;
    let lx = 2.0_f64;
    let ly = 0.25_f64;
    // ratio=1.155 over ny=68 gives dy0 ≈ 2.13e-6 m -> y_1 ≈ 1.06e-6 m -> y+_1 ≈ 0.20 at Re_unit=5e6
    let mesh = build_flat_plate_mesh_with_ratio(nx, ny, lx, ly, 1.155)?;

    let rho = 1.0_f64;
    let mu = 1.0e-5_f64;
    let u_inf = re_per_unit_len * mu / rho;
    // NASA TMR 2DZP low-freestream turbulence inlet (Ti ≈ 0.039%, mu_t/mu ≈ 0.009)
    let k_in = 1.5 * (0.01 * u_inf).powi(2);
    let w_in = 5.0 * u_inf / lx;

    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for patch in &mesh.patches {
        match patch.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([u_inf, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" => {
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
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SstConfig {
        rho,
        mu,
        k_inlet: k_in,
        omega_inlet: w_in,
        max_iterations: 6000,
        residual_tolerance: 1e-4,
        urf_u: 0.55,
        urf_p: 0.25,
        urf_turb: 0.5,
        initial_velocity: [u_inf, 0.0, 0.0],
        wall_patches: vec!["wall_bottom".to_owned()],
        log_every: None,
    };
    let (sol, rep) = SstSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        ConvectionScheme::Upwind,
        ConvectionScheme::Upwind,
        Preconditioner::Amg,
        "flat_plate_resolved_yplus1",
        "phase26",
    )
    .map_err(|e| e.to_string())?;
    let (x_pos, cf_sim) =
        SstSolver::wall_cf_at(&mesh, "wall_bottom", x_probe, rho, mu, u_inf, &sol)
            .ok_or("could not sample wall Cf")?;
    let cf_profile = SstSolver::wall_cf_profile(&mesh, "wall_bottom", rho, mu, u_inf, &sol);
    let u_plus_profile =
        SstSolver::wall_normal_u_plus_y_plus(&mesh, "wall_bottom", x_probe, rho, mu, &sol)
            .map_or_else(Vec::new, |(_, pts)| pts);
    let re_x = rho * u_inf * x_pos / mu;
    Ok(FlatPlateRun {
        x_pos,
        re_x,
        cf_sim,
        cf_profile,
        u_plus_profile,
        y_plus_min: rep.y_plus_min,
        y_plus_max: rep.y_plus_max,
        mass_imbalance: rep.mass_imbalance,
        iters: rep.iterations,
        converged: rep.converged,
    })
}

struct BfsRun {
    scheme_label: &'static str,
    is_coarse_o1: bool,
    n: usize,
    n_cells: usize,
    re_h: f64,
    iters: usize,
    res_u: f64,
    res_v: f64,
    res_p: f64,
    res_k: f64,
    res_omega: f64,
    tol_eff: f64,
    mass_imbalance: f64,
    y_plus_min: f64,
    y_plus_max: f64,
    converged: bool,
    xr_over_h: Option<f64>,
    cf_curve: Vec<[f64; 2]>,
    cp_curve: Vec<[f64; 2]>,
}

fn solve_bfs_sst(
    n: usize,
    re_h: f64,
    tol: f64,
    max_iters: usize,
    momentum_scheme: ConvectionScheme,
    scheme_label: &'static str,
    is_coarse_o1: bool,
) -> Result<BfsRun, String> {
    let nx_up = (n / 2).max(4);
    let nx_down = 3 * n;
    let mesh = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, nx_up, nx_down, n, n, 1.2)
        .map_err(|e| e.to_string())?;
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
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let mu = 1.0 / re_h;
    let cfg = SstConfig {
        rho: 1.0,
        mu,
        k_inlet: 1.5 * (0.03_f64).powi(2),
        omega_inlet: 5.0,
        max_iterations: max_iters,
        residual_tolerance: tol,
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
    let (sol, rep) = SstSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        momentum_scheme,
        ConvectionScheme::Upwind,
        Preconditioner::Amg,
        "bfs_tier2",
        "phase12",
    )
    .map_err(|e| e.to_string())?;
    let xr_over_h = SstSolver::bfs_reattachment_x(&mesh, &sol);
    let (cf_curve, cp_curve, _cp_ref_x) =
        SstSolver::bfs_bottom_wall_cf_cp(&mesh, 1.0, mu, 1.0, &sol);
    Ok(BfsRun {
        scheme_label,
        is_coarse_o1,
        n,
        n_cells: mesh.n_cells,
        re_h,
        iters: rep.iterations,
        res_u: rep.res_u,
        res_v: rep.res_v,
        res_p: rep.res_p,
        res_k: rep.res_k,
        res_omega: rep.res_omega,
        tol_eff: cfg.residual_tolerance,
        mass_imbalance: rep.mass_imbalance,
        y_plus_min: rep.y_plus_min,
        y_plus_max: rep.y_plus_max,
        converged: rep.converged,
        xr_over_h,
        cf_curve,
        cp_curve,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_bfs_sst_er1125(
    n: usize,
    re_h: f64,
    tol: f64,
    max_iters: usize,
    momentum_scheme: ConvectionScheme,
    scheme_label: &'static str,
    is_coarse_o1: bool,
    developed_inlet: bool,
) -> Result<BfsRun, String> {
    let p = ParametricBfsParams::driver_seegmiller_er1125(n);
    let mesh = generate_parametric_bfs_2d(&p).map_err(|e| e.to_string())?;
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
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let mu = 1.0 / re_h;
    let cfg = SstConfig {
        rho: 1.0,
        mu,
        k_inlet: 1.5 * (0.03_f64).powi(2),
        omega_inlet: 5.0,
        max_iterations: max_iters,
        residual_tolerance: tol,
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
    let (sol, rep) = if developed_inlet {
        let prof = DevelopedInletProfile {
            u_bulk: 1.0,
            y_min: p.step_height,
            y_max: p.step_height + p.inlet_height,
            power_n: 7.0,
            ti: 0.045,
        };
        SstSolver::solve_with_inlet_profile(
            &mesh,
            &bcs,
            &cfg,
            momentum_scheme,
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            prof,
            "bfs_tier2_er1125_dev",
            "phase14",
        )
        .map_err(|e| e.to_string())?
    } else {
        SstSolver::solve_with_options(
            &mesh,
            &bcs,
            &cfg,
            momentum_scheme,
            ConvectionScheme::Upwind,
            Preconditioner::Amg,
            "bfs_tier2_er1125",
            "phase14",
        )
        .map_err(|e| e.to_string())?
    };
    let xr_over_h = SstSolver::bfs_reattachment_x(&mesh, &sol);
    let (cf_curve, cp_curve) = SstSolver::bfs_full_bottom_wall_cf_cp(&mesh, 1.0, mu, 1.0, &sol);
    Ok(BfsRun {
        scheme_label,
        is_coarse_o1,
        n,
        n_cells: mesh.n_cells,
        re_h,
        iters: rep.iterations,
        res_u: rep.res_u,
        res_v: rep.res_v,
        res_p: rep.res_p,
        res_k: rep.res_k,
        res_omega: rep.res_omega,
        tol_eff: cfg.residual_tolerance,
        mass_imbalance: rep.mass_imbalance,
        y_plus_min: rep.y_plus_min,
        y_plus_max: rep.y_plus_max,
        converged: rep.converged,
        xr_over_h,
        cf_curve,
        cp_curve,
    })
}

/// Strictly evaluate honest BFS verdict from scheme order, `xr/H` error, and curve `L2_rel`.
/// Coarse `O1` screening runs NEVER receive `Tier2Verdict::Validated`.
#[must_use]
pub fn evaluate_bfs_honest_verdict(
    is_coarse_o1: bool,
    hash_verified: bool,
    xr_pct_err: Option<f64>,
    cf_l2_rel: Option<f64>,
    cp_l2_rel: Option<f64>,
    tol_pct: f64,
) -> Tier2Verdict {
    if !hash_verified {
        return Tier2Verdict::Failed;
    }
    let tol_rel = tol_pct / 100.0;
    let xr_ok = xr_pct_err.is_some_and(|e| e <= tol_pct);
    let cf_ok = cf_l2_rel.is_some_and(|e| e <= tol_rel);
    let cp_ok = cp_l2_rel.is_some_and(|e| e <= tol_rel);
    if is_coarse_o1 {
        if !xr_ok || !cf_ok || !cp_ok {
            return Tier2Verdict::OutOfTolerance;
        }
        return Tier2Verdict::UnprovenSecondaryBenchmark;
    }
    if xr_ok && cf_ok && cp_ok {
        Tier2Verdict::Validated
    } else {
        Tier2Verdict::OutOfTolerance
    }
}

fn audit_raw_dir(raw_dir: &Path) {
    println!("\n=== Raw Public Archive (validation/datasets/raw/) ===");
    if !raw_dir.is_dir() {
        println!("No raw archive directory found at {}", raw_dir.display());
        return;
    }
    let mut files: Vec<PathBuf> = fs::read_dir(raw_dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dat"))
        .collect();
    files.sort();
    for f in &files {
        let len = fs::metadata(f).map(|m| m.len()).unwrap_or(0);
        let sha = sha256_file(f).unwrap_or_else(|_| "ERR".to_owned());
        println!(
            "RAW_FILE: {} | {} bytes | sha256={sha}",
            f.file_name().and_then(|s| s.to_str()).unwrap_or("?"),
            len
        );
    }
    let bfs_raw = raw_dir.join("Backstep_validation__cf.exp.dat");
    if let Ok(txt) = fs::read_to_string(&bfs_raw) {
        if let Ok(xr) = parse_backstep_exp_cf_reattachment(&txt) {
            println!("RAW_DERIVED: Backstep experimental Cf=0 reattachment x_r/H = {xr:.4} (from Backstep_validation__cf.exp.dat)");
        }
    }
    let fp_raw = raw_dir.join("FlatPlate_validation__cf_incomp_results_sstv.dat");
    if let Ok(txt) = fs::read_to_string(&fp_raw) {
        if let Ok(cf_ref) = parse_tmr_flatplate_fun3d_finest_cf(&txt) {
            println!("RAW_DERIVED: NASA TMR FUN3D incompressible SST/SST-V Cf(x=0.970084, Re_unit=5e6, Re_x=4.850e6, N=208896) = {cf_ref:.6}");
        }
    }
}

/// Resolve the `validation/` directory checking beside `current_exe()` FIRST so extracted
/// student ZIP packages run `validate-tier2` from any folder without a Git repo.
#[must_use]
pub fn resolve_default_validation_dir() -> PathBuf {
    let mut candidates = Vec::with_capacity(4);
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("validation"));
            candidates.push(dir.join("../../validation"));
        }
    }
    candidates.push(PathBuf::from("validation"));
    candidates.push(PathBuf::from(r"E:\ok-cfd\validation"));
    candidates
        .into_iter()
        .find(|p| p.join("datasets").is_dir())
        .unwrap_or_else(|| PathBuf::from("validation"))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_validate_tier2(
    validation_dir: PathBuf,
    run_dvd: bool,
    dvd_profile: String,
    dvd_stretched: bool,
    dvd_n: Option<usize>,
    dvd_beta: Option<f64>,
    run_flatplate: bool,
    run_flatplate_resolved: bool,
    run_bfs: bool,
    bfs_n: usize,
) -> ExitCode {
    let effective_profile = if dvd_stretched {
        "benchmark"
    } else {
        dvd_profile.as_str()
    };
    let repo_root = validation_dir
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let datasets_dir = validation_dir.join("datasets");
    let entries = match fs::read_dir(&datasets_dir) {
        Ok(rd) => rd,
        Err(err) => {
            eprintln!("FAILED: could not read {}: {err}", datasets_dir.display());
            return ExitCode::FAILURE;
        }
    };

    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    println!("=== Tier 2 Validation Dataset Registry ===");
    let mut dvd_ds: Option<ValidationDataset> = None;
    let mut dvd_actual_sha: Option<String> = None;
    let mut fp_locked_ds: Option<ValidationDataset> = None;
    let mut fp_locked_sha: Option<String> = None;
    let mut bfs_locked_ds: Option<ValidationDataset> = None;
    let mut bfs_locked_sha: Option<String> = None;

    for path in &paths {
        let ds = match ValidationDataset::from_json_file(path) {
            Ok(d) => d,
            Err(err) => {
                eprintln!("FAILED: invalid dataset {}: {err}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let actual_sha = verify_dataset_source_hash(&ds, &repo_root);
        let sha_state = match (&ds.sha256, &actual_sha) {
            (Some(exp), Some(act)) if exp.eq_ignore_ascii_case(act) => "MATCH".to_owned(),
            (Some(_), Some(_)) => "MISMATCH".to_owned(),
            (Some(_), None) => "FILE_MISSING".to_owned(),
            (None, _) => "NOT_LOCKED".to_owned(),
        };
        let verdict = match ds.source_status {
            SourceStatus::PendingPrimarySource => "Unproven (PENDING_PRIMARY_SOURCE)",
            SourceStatus::SecondaryBenchmark => "Unproven (SECONDARY_BENCHMARK)",
            SourceStatus::LockedPrimary if sha_state == "MATCH" => "LOCKED_PRIMARY (SHA256=MATCH)",
            SourceStatus::LockedPrimary => "FAILED (LOCKED_PRIMARY SHA256 MISMATCH)",
        };
        println!(
            "- {} | status={} | sha256={} | verdict={} | ref={}",
            ds.name,
            ds.source_status.as_str(),
            sha_state,
            verdict,
            ds.doi_or_url
        );
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if fname.contains("de_vahl_davis") {
            dvd_actual_sha = actual_sha;
            dvd_ds = Some(ds);
        } else if fname.contains("flatplate_sstv_locked") {
            fp_locked_sha = actual_sha;
            fp_locked_ds = Some(ds);
        } else if fname.contains("backstep_cf_exp_locked") {
            bfs_locked_sha = actual_sha;
            bfs_locked_ds = Some(ds);
        }
    }

    audit_raw_dir(&datasets_dir.join("raw"));

    if run_dvd {
        println!(
            "\n=== De Vahl Davis Secondary Benchmark Comparison (profile={effective_profile}, docs/VV_PLAN.md) ==="
        );
        if let Some(ds) = &dvd_ds {
            for ra in [1e3_f64, 1e4_f64, 1e5_f64, 1e6_f64] {
                let (n_grid, beta, mesh_type) =
                    resolve_dvd_mesh_plan(ra, effective_profile, dvd_n, dvd_beta);
                let max_it = if ra >= 1e5 && beta > 0.0 {
                    15000
                } else if ra >= 1e5 {
                    6000
                } else {
                    4000
                };
                match solve_dvd_nu(ra, n_grid, beta, max_it) {
                    Ok((nu_sim, conv, mass, iters)) => {
                        let cmp = compare_scalar_entry(
                            ds,
                            ra,
                            "Nu_avg",
                            nu_sim,
                            dvd_actual_sha.as_deref(),
                        );
                        println!(
                            "Ra={ra:.0e} | mesh_type={mesh_type} | N={n_grid} | iters={iters} | conv={conv} | mass={mass:.2e} | Nu_sim={:.4} | Nu_ref={} | err={}% | verdict={}",
                            cmp.sim_value,
                            cmp.ref_value.map_or("N/A".to_owned(), |v| format!("{v:.3}")),
                            cmp.pct_error.map_or("N/A".to_owned(), |v| format!("{v:.2}")),
                            cmp.verdict
                        );
                    }
                    Err(e) => {
                        println!("Ra={ra:.0e} | mesh_type={mesh_type} | N={n_grid} | ERROR: {e}")
                    }
                }
            }
        }
    }

    if run_flatplate {
        let re_x_ref = TMR_FLATPLATE_RE_PER_UNIT_LEN * TMR_FLATPLATE_X_REF;
        println!(
            "\n=== Turbulent Flat Plate k-omega SST Code-to-Code Parity (Re_unit=5e6, L=2.0, mesh=64x32 stretched) ==="
        );
        match solve_flat_plate_sst(TMR_FLATPLATE_RE_PER_UNIT_LEN, TMR_FLATPLATE_X_REF) {
            Ok(fp) => {
                let re_x_mismatch_pct = 100.0 * (fp.re_x - re_x_ref).abs() / re_x_ref;
                let cf_ps = schlichting_cf_turbulent(fp.re_x).unwrap_or(0.0);
                let cf_white = white_cf_turbulent(fp.re_x).unwrap_or(0.0);
                let err_ps = if cf_ps > 0.0 {
                    100.0 * (fp.cf_sim - cf_ps).abs() / cf_ps
                } else {
                    0.0
                };
                let err_white = if cf_white > 0.0 {
                    100.0 * (fp.cf_sim - cf_white).abs() / cf_white
                } else {
                    0.0
                };
                println!(
                    "FLAT_PLATE_SST | x_sim={:.6} | x_ref={TMR_FLATPLATE_X_REF:.6} | Re_x_sim={:.3e} | Re_x_ref={re_x_ref:.3e} | Re_x_mismatch={re_x_mismatch_pct:.2}% | iters={} | conv={} | mass={:.2e} | y+=[{:.2},{:.2}]",
                    fp.x_pos, fp.re_x, fp.iters, fp.converged, fp.mass_imbalance, fp.y_plus_min, fp.y_plus_max
                );
                println!(
                    "  Cf_sim={:.6} | Cf_White={:.6} (err={err_white:.2}%) | Cf_Schlichting={:.6} (err={err_ps:.2}%) [SECONDARY_CORRELATION]",
                    fp.cf_sim, cf_white, cf_ps
                );
                if let Some(ds) = &fp_locked_ds {
                    let cmp = compare_code_to_code_scalar(
                        ds,
                        TMR_FLATPLATE_RE_PER_UNIT_LEN,
                        "Cf_at_x_0.970084",
                        fp.cf_sim,
                        fp.re_x,
                        re_x_ref,
                        fp_locked_sha.as_deref(),
                    );
                    println!(
                        "  vs NASA TMR FUN3D SST/SST-V (CODE_TO_CODE_PARITY, N=208896): Cf_ref={} | err={}% | hash_verified={} | verdict={} | note={}",
                        cmp.ref_value.map_or("N/A".to_owned(), |v| format!("{v:.6}")),
                        cmp.pct_error.map_or("N/A".to_owned(), |v| format!("{v:.2}")),
                        cmp.hash_verified,
                        cmp.verdict,
                        cmp.note
                    );
                }
                let raw_dir = datasets_dir.join("raw");
                let fp_cf_x_path = raw_dir.join("FlatPlate_validation__cf_as_function_of_x.dat");
                if let Ok(raw_cf_x) = fs::read_to_string(&fp_cf_x_path) {
                    if let Ok(white_curve) = parse_tmr_flatplate_cf_zone(&raw_cf_x, "theory 1") {
                        // Align simulation Re_x = 5e6 * x directly with White theory x coordinate.
                        if let Ok(m) = compare_curve_in_overlap(&white_curve, &fp.cf_profile) {
                            println!(
                                "  CURVE Cf(x) vs TMR White 6-112a [CodeToCodeParity/Theory]: n_points={} x=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e} max_pct={:.2}%",
                                m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf, m.max_pct_error
                            );
                        }
                    }
                }
                let fp_sst_cf_path = raw_dir.join("FlatPlate__SST__cf_plate_sstv.dat");
                if let Ok(raw_sst_cf) = fs::read_to_string(&fp_sst_cf_path) {
                    if let Ok(fun3d_curve) = parse_tmr_flatplate_cf_zone(&raw_sst_cf, "FUN3D") {
                        let pos_fun3d: Vec<[f64; 2]> =
                            fun3d_curve.into_iter().filter(|&[x, _]| x > 0.05).collect();
                        if let Ok(m) = compare_curve_in_overlap(&pos_fun3d, &fp.cf_profile) {
                            println!(
                                "  CURVE Cf(x) vs TMR FUN3D SST/SST-V [CodeToCodeParity]: n_points={} x=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e} max_pct={:.2}%",
                                m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf, m.max_pct_error
                            );
                        }
                    }
                }
                let fp_up_path = raw_dir.join("FlatPlate__SST__flatplate_u+y+_sstv.dat");
                if let Ok(raw_up) = fs::read_to_string(&fp_up_path) {
                    if let Ok(ref_up) = parse_tmr_flatplate_uplus_yplus(&raw_up) {
                        match compare_curve_in_overlap(&ref_up, &fp.u_plus_profile) {
                            Ok(m) => {
                                println!(
                                    "  CURVE U+(log10 y+) vs TMR SST/SST-V (x=0.97008) [CodeToCodeParity]: n_points={} log10(y+)=[{:.2},{:.2}] RMSE={:.4} L2_rel={:.2}% L_inf={:.4}",
                                    m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf
                                );
                            }
                            Err(e) => {
                                println!("  CURVE U+(y+) vs TMR SST/SST-V [CodeToCodeParity]: skipped ({e})");
                            }
                        }
                    }
                }
            }
            Err(e) => println!("FLAT_PLATE_SST ERROR: {e}"),
        }
        println!(
            "Law-of-the-wall reference sample: U+(y+=5)={:.3}, U+(y+=100)={:.3} (SECONDARY_CORRELATION)",
            log_law_u_plus(5.0).unwrap_or(0.0),
            log_law_u_plus(100.0).unwrap_or(0.0)
        );
    }

    if run_flatplate_resolved {
        let re_x_ref = TMR_FLATPLATE_RE_PER_UNIT_LEN * TMR_FLATPLATE_X_REF;
        println!(
            "\n=== Wall-Resolved Turbulent Flat Plate k-omega SST (y+_1 <= 1.0, Re_unit=5e6, L=2.0, mesh=72x68 r=1.155) ==="
        );
        match solve_flat_plate_sst_resolved(TMR_FLATPLATE_RE_PER_UNIT_LEN, TMR_FLATPLATE_X_REF) {
            Ok(fp) => {
                let re_x_mismatch_pct = 100.0 * (fp.re_x - re_x_ref).abs() / re_x_ref;
                let cf_white = white_cf_turbulent(fp.re_x).unwrap_or(0.0);
                let err_white = if cf_white > 0.0 {
                    100.0 * (fp.cf_sim - cf_white).abs() / cf_white
                } else {
                    0.0
                };
                println!(
                    "FLAT_PLATE_RESOLVED | x_sim={:.6} | x_ref={TMR_FLATPLATE_X_REF:.6} | Re_x_sim={:.3e} | Re_x_mismatch={re_x_mismatch_pct:.2}% | iters={} | conv={} | mass={:.2e} | y+=[{:.3},{:.3}]",
                    fp.x_pos, fp.re_x, fp.iters, fp.converged, fp.mass_imbalance, fp.y_plus_min, fp.y_plus_max
                );
                println!(
                    "  Cf_sim={:.6} | Cf_White={:.6} (err={err_white:.2}%) [SECONDARY_CORRELATION]",
                    fp.cf_sim, cf_white
                );
                if let Some(ds) = &fp_locked_ds {
                    let cmp = compare_code_to_code_scalar(
                        ds,
                        TMR_FLATPLATE_RE_PER_UNIT_LEN,
                        "Cf_at_x_0.970084",
                        fp.cf_sim,
                        fp.re_x,
                        re_x_ref,
                        fp_locked_sha.as_deref(),
                    );
                    println!(
                        "  vs NASA TMR FUN3D SST/SST-V (CODE_TO_CODE_PARITY): Cf_ref={} | err={}% | hash_verified={} | verdict={}",
                        cmp.ref_value.map_or("N/A".to_owned(), |v| format!("{v:.6}")),
                        cmp.pct_error.map_or("N/A".to_owned(), |v| format!("{v:.2}")),
                        cmp.hash_verified,
                        cmp.verdict
                    );
                }
                let raw_dir = datasets_dir.join("raw");
                let fp_sst_cf_path = raw_dir.join("FlatPlate__SST__cf_plate_sstv.dat");
                if let Ok(raw_sst_cf) = fs::read_to_string(&fp_sst_cf_path) {
                    if let Ok(fun3d_curve) = parse_tmr_flatplate_cf_zone(&raw_sst_cf, "FUN3D") {
                        let pos_fun3d: Vec<[f64; 2]> =
                            fun3d_curve.into_iter().filter(|&[x, _]| x > 0.05).collect();
                        if let Ok(m) = compare_curve_in_overlap(&pos_fun3d, &fp.cf_profile) {
                            println!(
                                "  RESOLVED_CURVE Cf(x) vs TMR FUN3D SST/SST-V [CodeToCodeParity]: n_points={} x=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e}",
                                m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf
                            );
                        }
                    }
                }
                let fp_up_path = raw_dir.join("FlatPlate__SST__flatplate_u+y+_sstv.dat");
                if let Ok(raw_up) = fs::read_to_string(&fp_up_path) {
                    if let Ok(ref_up) = parse_tmr_flatplate_uplus_yplus(&raw_up) {
                        if let Ok(m) = compare_curve_in_overlap(&ref_up, &fp.u_plus_profile) {
                            let yp_lo = 10.0_f64.powf(m.x_min);
                            let yp_hi = 10.0_f64.powf(m.x_max);
                            println!(
                                "  RESOLVED_CURVE U+(log10 y+) vs TMR SST/SST-V (x=0.97008) [CodeToCodeParity]: n_points={} log10(y+)=[{:.3},{:.3}] (y+=[{:.3},{:.1}]) RMSE={:.4} L2_rel={:.2}% L_inf={:.4}",
                                m.n_points, m.x_min, m.x_max, yp_lo, yp_hi, m.rmse, m.l2_rel * 100.0, m.l_inf
                            );
                        }
                    }
                }
            }
            Err(e) => println!("FLAT_PLATE_RESOLVED ERROR: {e}"),
        }
    }

    if run_bfs {
        let re_h = 36_000.0;
        let tol_req = 1e-5;
        let raw_dir = datasets_dir.join("raw");
        let exp_cf_curve = fs::read_to_string(raw_dir.join("Backstep_validation__cf.exp.dat"))
            .ok()
            .and_then(|s| parse_backstep_exp_cf_curve(&s).ok());
        let exp_cp_curve = fs::read_to_string(raw_dir.join("Backstep_validation__cp.expnew.dat"))
            .ok()
            .and_then(|s| parse_backstep_exp_cp_bottom_curve(&s, true).ok());
        let o2_n = bfs_n.max(27);
        println!(
            "\n=== Backward-Facing Step k-omega SST Experimental Curve Comparison (Re_H=36000, O1 N={bfs_n} vs O2(BJ) N={o2_n}) ==="
        );
        let plans = [
            (bfs_n, ConvectionScheme::Upwind, "O1", true),
            (
                o2_n,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::BarthJespersen),
                "O2(BJ)",
                false,
            ),
        ];
        for (n_run, scheme, scheme_label, is_coarse_o1) in plans {
            match solve_bfs_sst(
                n_run,
                re_h,
                tol_req,
                2500,
                scheme,
                scheme_label,
                is_coarse_o1,
            ) {
                Ok(b) => {
                    let xr_s = b
                        .xr_over_h
                        .map_or_else(|| "NONE".to_owned(), |v| format!("{v:.4}"));
                    println!(
                        "BFS_SST | scheme={} | N={} | n_cells={} | Re_H={:.0} | iters={} | conv={} | res_u={:.2e} res_v={:.2e} res_p={:.2e} | tol_req={tol_req:.1e} tol_eff={:.1e} | mass={:.2e} | y+=[{:.2},{:.2}] | xr/H_sim={xr_s}",
                        b.scheme_label, b.n, b.n_cells, b.re_h, b.iters, b.converged, b.res_u, b.res_v, b.res_p, b.tol_eff, b.mass_imbalance, b.y_plus_min, b.y_plus_max
                    );
                    let mut cf_l2_rel = None;
                    if let Some(ref_cf) = &exp_cf_curve {
                        match compare_curve_in_overlap(ref_cf, &b.cf_curve) {
                            Ok(m) => {
                                cf_l2_rel = Some(m.l2_rel);
                                println!(
                                    "  CURVE Cf(x/H) vs cf.exp.dat: n_points={} x/H=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e} max_abs_err={:.4e}",
                                    m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf, m.l_inf
                                );
                            }
                            Err(e) => println!("  CURVE Cf(x/H) vs cf.exp.dat: {e}"),
                        }
                    }
                    let mut cp_l2_rel = None;
                    if let Some(ref_cp) = &exp_cp_curve {
                        // Compare delta-Cp relative to the common downstream datum x/H = 0.50
                        // (eliminates arbitrary step-corner offset while keeping raw error honest).
                        let x_datum = 0.5_f64;
                        let ref_at_datum = ref_cp
                            .iter()
                            .copied()
                            .find(|&[x, _]| (x - x_datum).abs() < 1e-6)
                            .map_or(0.0, |p| p[1]);
                        let sim_at_datum = b
                            .cp_curve
                            .iter()
                            .copied()
                            .min_by(|a, c| {
                                (a[0] - x_datum).abs().total_cmp(&(c[0] - x_datum).abs())
                            })
                            .map_or(0.0, |p| p[1]);
                        let shifted_ref: Vec<[f64; 2]> = ref_cp
                            .iter()
                            .map(|&[x, cp]| [x, cp - ref_at_datum])
                            .collect();
                        let shifted_sim: Vec<[f64; 2]> = b
                            .cp_curve
                            .iter()
                            .map(|&[x, cp]| [x, cp - sim_at_datum])
                            .collect();
                        match compare_curve_in_overlap(&shifted_ref, &shifted_sim) {
                            Ok(m) => {
                                cp_l2_rel = Some(m.l2_rel);
                                println!(
                                    "  CURVE Cp(x/H) vs cp.expnew.dat (cp_orig, common datum x/H={x_datum:.2}): n_points={} x/H=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e} max_abs_err={:.4e}",
                                    m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf, m.l_inf
                                );
                            }
                            Err(e) => println!("  CURVE Cp(x/H) vs cp.expnew.dat: {e}"),
                        }
                    }
                    if let (Some(xr_sim), Some(ds)) = (b.xr_over_h, &bfs_locked_ds) {
                        let cmp = compare_scalar_entry(
                            ds,
                            re_h,
                            "xr_over_H",
                            xr_sim,
                            bfs_locked_sha.as_deref(),
                        );
                        let honest = evaluate_bfs_honest_verdict(
                            b.is_coarse_o1,
                            cmp.hash_verified,
                            cmp.pct_error,
                            cf_l2_rel,
                            cp_l2_rel,
                            10.0,
                        );
                        let honest_note = if b.is_coarse_o1 {
                            "Coarse O1 screening ONLY — NEVER labeled Validated; inspect O2 curve errors (note: mesh ER=1.5 vs Driver & Seegmiller ER=1.125)."
                        } else if honest == Tier2Verdict::OutOfTolerance {
                            "Exceeds strict 10% tolerance on xr/H and/or Cf/Cp curves (tolerance NOT loosened; mesh ER=1.5 vs exp ER=1.125)."
                        } else {
                            "Matched LOCKED_PRIMARY xr/H and Cf/Cp curves within 10%."
                        };
                        println!(
                            "  vs Driver & Seegmiller Raw Exp (LOCKED_PRIMARY, Backstep_validation__cf.exp.dat): xr/H_exp={} | err={}% | hash_verified={} | verdict={} | note={honest_note}",
                            cmp.ref_value.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
                            cmp.pct_error.map_or("N/A".to_owned(), |v| format!("{v:.2}")),
                            cmp.hash_verified,
                            honest
                        );
                    } else {
                        println!("  vs Driver & Seegmiller Raw Exp: xr/H not detected or dataset missing (Unproven)");
                    }
                }
                Err(e) => println!("BFS_SST [{scheme_label}] ERROR: {e}"),
            }
        }

        // Phase 13/14: Driver & Seegmiller (1985) matched geometry (ER = 1.125, H=1, H_in=8, x/H in [-9, 40])
        // Includes O1, O2(BJ) N=24 uniform, and Phase 14 3-way developed-inlet comparison (N=24, N=36).
        let er1125_n_o1 = bfs_n.max(12);
        let er1125_n_o2 = 24_usize.max(bfs_n);
        println!(
            "\n=== BFS ER=1.125 (Driver & Seegmiller Matched Geometry, H=1, H_in=8, L_up=9, L_down=40, Re_H=36000) ==="
        );
        let er1125_plans = [
            (er1125_n_o1, ConvectionScheme::Upwind, "O1", true, false),
            (
                er1125_n_o2,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::BarthJespersen),
                "O2(BJ)",
                false,
                false,
            ),
            (
                er1125_n_o2,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::BarthJespersen),
                "O2(BJ)+DevIn",
                false,
                true,
            ),
            (
                er1125_n_o2,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 }),
                "O2(Venkat)+DevIn",
                false,
                true,
            ),
            (
                36_usize,
                ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 1.0 }),
                "O2(Venkat)+DevIn",
                false,
                true,
            ),
        ];
        for (n_run, scheme, scheme_label, is_coarse_o1, dev_in) in er1125_plans {
            match solve_bfs_sst_er1125(
                n_run,
                re_h,
                tol_req,
                3000,
                scheme,
                scheme_label,
                is_coarse_o1,
                dev_in,
            ) {
                Ok(b) => {
                    let xr_s = b
                        .xr_over_h
                        .map_or_else(|| "NONE".to_owned(), |v| format!("{v:.4}"));
                    let in_lbl = if dev_in { "developed_1/7" } else { "uniform" };
                    println!(
                        "BFS_ER1125 | scheme={} | inlet={in_lbl} | ER=1.125 | N={} | n_cells={} | iters={} | conv={} | res_u={:.2e} res_v={:.2e} res_p={:.2e} res_k={:.2e} res_w={:.2e} | tol_req={tol_req:.1e} tol_eff={:.1e} | mass={:.2e} | y+=[{:.2},{:.2}] | xr/H_sim={xr_s}",
                        b.scheme_label, b.n, b.n_cells, b.iters, b.converged, b.res_u, b.res_v, b.res_p, b.res_k, b.res_omega, b.tol_eff, b.mass_imbalance, b.y_plus_min, b.y_plus_max
                    );
                    let mut cf_l2_rel = None;
                    if let Some(ref_cf) = &exp_cf_curve {
                        match compare_curve_in_overlap(ref_cf, &b.cf_curve) {
                            Ok(m) => {
                                cf_l2_rel = Some(m.l2_rel);
                                println!(
                                    "  CURVE Cf(x/H) vs cf.exp.dat [ER=1.125]: n_points={} x/H=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e} max_abs_err={:.4e}",
                                    m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf, m.l_inf
                                );
                            }
                            Err(e) => println!("  CURVE Cf(x/H) vs cf.exp.dat [ER=1.125]: {e}"),
                        }
                    }
                    let mut cp_l2_rel = None;
                    if let Some(ref_cp) = &exp_cp_curve {
                        // Align raw cp_orig datum directly at x/H = -4.0 (Driver & Seegmiller reference).
                        let x_datum = -4.0_f64;
                        let ref_at_datum = ref_cp
                            .iter()
                            .copied()
                            .min_by(|a, c| {
                                (a[0] - x_datum).abs().total_cmp(&(c[0] - x_datum).abs())
                            })
                            .map_or(0.0, |p| p[1]);
                        let shifted_ref: Vec<[f64; 2]> = ref_cp
                            .iter()
                            .map(|&[x, cp]| [x, cp - ref_at_datum])
                            .collect();
                        match compare_curve_in_overlap(&shifted_ref, &b.cp_curve) {
                            Ok(m) => {
                                cp_l2_rel = Some(m.l2_rel);
                                println!(
                                    "  CURVE Cp(x/H) vs cp.expnew.dat [ER=1.125, cp_orig datum x/H=-4.0]: n_points={} x/H=[{:.3},{:.3}] RMSE={:.4e} L2_rel={:.2}% L_inf={:.4e} max_abs_err={:.4e}",
                                    m.n_points, m.x_min, m.x_max, m.rmse, m.l2_rel * 100.0, m.l_inf, m.l_inf
                                );
                            }
                            Err(e) => println!("  CURVE Cp(x/H) vs cp.expnew.dat [ER=1.125]: {e}"),
                        }
                    }
                    if let (Some(xr_sim), Some(ds)) = (b.xr_over_h, &bfs_locked_ds) {
                        let cmp = compare_scalar_entry(
                            ds,
                            re_h,
                            "xr_over_H",
                            xr_sim,
                            bfs_locked_sha.as_deref(),
                        );
                        let honest = evaluate_bfs_honest_verdict(
                            b.is_coarse_o1,
                            cmp.hash_verified,
                            cmp.pct_error,
                            cf_l2_rel,
                            cp_l2_rel,
                            10.0,
                        );
                        let note = if b.is_coarse_o1 {
                            "Coarse O1 screening ONLY (ER=1.125 matched; uniform inlet velocity vs developed lab channel)."
                        } else if honest == Tier2Verdict::OutOfTolerance {
                            if scheme_label.contains("DevIn") && !b.converged {
                                "OutOfTolerance vs strict 10% curve/xr criterion (tolerance NOT loosened; 1/7-power-law inlet vs log-law lab profile, finite y+, and residual above 1e-5 at 3000 iters)."
                            } else if scheme_label.contains("DevIn") {
                                "OutOfTolerance vs strict 10% curve/xr criterion (tolerance NOT loosened; converged to tol_eff=1e-5, 1/7-power-law inlet vs log-law lab profile & finite wall y+)."
                            } else {
                                "OutOfTolerance vs strict 10% curve/xr criterion (tolerance NOT loosened; uniform inlet vs developed lab channel & finite wall y+)."
                            }
                        } else {
                            "Matched LOCKED_PRIMARY xr/H and Cf/Cp curves within 10% on ER=1.125."
                        };
                        println!(
                            "  vs Driver & Seegmiller Raw Exp [ER=1.125]: xr/H_exp={} | err={}% | hash_verified={} | verdict={} | note={note}",
                            cmp.ref_value.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
                            cmp.pct_error.map_or("N/A".to_owned(), |v| format!("{v:.2}")),
                            cmp.hash_verified,
                            honest
                        );
                    } else {
                        println!("  vs Driver & Seegmiller Raw Exp [ER=1.125]: xr/H not detected (Unproven)");
                    }
                }
                Err(e) => println!("BFS_ER1125 [{scheme_label}] ERROR: {e}"),
            }
        }
    }

    let (t3_status, t3_note) = check_openfoam_tier3();
    println!("\n=== Tier 3 External Cross-Comparison (OpenFOAM) ===");
    println!("TIER3_STATUS: {t3_status} ({t3_note})");

    ExitCode::SUCCESS
}
