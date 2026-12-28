//! Automated 3-grid ASME V&V 20 / Celik (2008) / Roache GCI runner (`ok-cfd gci`).

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use ok_core::{
    compute_gci_with_dim, sha256_hex, ConvergenceType, GciInput, SpatialDimension,
    GCI_SAFETY_FACTOR,
};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, SlopeLimiter, ThermalBc, VelocityBc};
use ok_linalg::Preconditioner;
use ok_mesh::{generate_bfs_2d, generate_rect_2d};
use ok_solver::{
    extract_cavity_metrics, BoussinesqConfig, SimpleConfig, SimpleSolver, SstConfig, SstSolver,
};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct GridRunRecord {
    n_param: usize,
    n_cells: usize,
    h: f64,
    phi: f64,
    iterations: usize,
    converged: bool,
    mass_imbalance: f64,
    elapsed_ms: f64,
}

#[derive(Debug, Serialize)]
struct AutomatedGciReport {
    case: String,
    dimension: String,
    metric: String,
    scheme: String,
    precond: String,
    param: Option<f64>,
    config_sha256: String,
    safety_factor: f64,
    r21: f64,
    r32: f64,
    convergence_type: String,
    observed_order_p: Option<f64>,
    phi_ext_21: Option<f64>,
    gci_fine_21: Option<f64>,
    gci_fine_percent: Option<f64>,
    label: String,
    validation_status: String,
    exit_code: i32,
    grids: Vec<GridRunRecord>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_gci_command(
    case_name: String,
    mut grids: Vec<usize>,
    metric: String,
    dim_flag: Option<String>,
    scheme_flag: Option<String>,
    precond_flag: Option<String>,
    param: Option<f64>,
    out_dir: PathBuf,
) -> ExitCode {
    if grids.len() != 3 {
        eprintln!("FAIL: --grids requires exactly 3 grid parameters");
        return ExitCode::FAILURE;
    }
    grids.sort_unstable_by(|a, b| b.cmp(a));
    if grids[0] == grids[1] || grids[1] == grids[2] || grids[2] == 0 {
        eprintln!("FAIL: grid parameters must be strictly distinct positive integers");
        return ExitCode::FAILURE;
    }

    let (dim, dim_str) = match dim_flag.as_deref() {
        Some("2d") | Some("2D") => (SpatialDimension::TwoD, "2d"),
        Some("3d") | Some("3D") => (SpatialDimension::ThreeD, "3d"),
        Some(other) => {
            eprintln!("FAIL: invalid --dim '{other}' (expected '2d' or '3d')");
            return ExitCode::FAILURE;
        }
        None => (SpatialDimension::TwoD, "2d"),
    };

    let (scheme, scheme_str) = match scheme_flag.as_deref() {
        None | Some("upwind") | Some("o1") => (ConvectionScheme::Upwind, "upwind"),
        Some("bj") | Some("barth-jespersen") | Some("o2") => (
            ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::BarthJespersen),
            "bj",
        ),
        Some("venkat") | Some("venkatakrishnan") => (
            ConvectionScheme::LimitedLinearUpwind(SlopeLimiter::Venkatakrishnan { k: 0.3 }),
            "venkat",
        ),
        Some(other) => {
            eprintln!("FAIL: invalid --scheme '{other}' (expected 'upwind', 'bj', or 'venkat')");
            return ExitCode::FAILURE;
        }
    };

    let (p_precond, precond_str) = match precond_flag.as_deref() {
        None | Some("sgs") => (Preconditioner::SymmetricGaussSeidel, "sgs"),
        Some("jacobi") => (Preconditioner::Jacobi, "jacobi"),
        Some("amg") => (Preconditioner::Amg, "amg"),
        Some(other) => {
            eprintln!("FAIL: invalid --precond '{other}' (expected 'sgs', 'jacobi', or 'amg')");
            return ExitCode::FAILURE;
        }
    };

    let cfg_json = format!(
        "{{\"case\":\"{case_name}\",\"dim\":\"{dim_str}\",\"metric\":\"{metric}\",\"scheme\":\"{scheme_str}\",\"precond\":\"{precond_str}\",\"grids\":[{},{},{}],\"param\":{}}}",
        grids[0],
        grids[1],
        grids[2],
        param.map_or_else(|| "null".to_owned(), |v| format!("{v}"))
    );
    let config_sha256 = sha256_hex(cfg_json.as_bytes());

    let mut records = Vec::with_capacity(3);
    for &n in &grids {
        match run_single_grid(
            &case_name,
            n,
            &metric,
            param,
            dim,
            scheme,
            p_precond,
            &config_sha256,
        ) {
            Ok(rec) => records.push(rec),
            Err(err) => {
                eprintln!("FAIL: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let domain_measure = match case_name.as_str() {
        "poiseuille" | "couette" => 1.0 * 0.1,
        "de_vahl_davis" | "cavity" => 1.0,
        "bfs" => 2.0 * 2.0 + 18.0 * 3.0,
        other => {
            eprintln!("FAIL: unsupported case '{other}'");
            return ExitCode::FAILURE;
        }
    };

    let gci = match compute_gci_with_dim(
        &GciInput {
            domain_volume: domain_measure,
            cells_fine: records[0].n_cells as u64,
            cells_medium: records[1].n_cells as u64,
            cells_coarse: records[2].n_cells as u64,
            phi_fine: records[0].phi,
            phi_medium: records[1].phi,
            phi_coarse: records[2].phi,
        },
        dim,
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("FAIL: {err}");
            return ExitCode::FAILURE;
        }
    };

    let all_converged = records.iter().all(|r| r.converged);
    let max_mass_imb = records
        .iter()
        .map(|r| r.mass_imbalance)
        .fold(0.0_f64, f64::max);

    let (label, exit_code) = if max_mass_imb > 1e-6 {
        ("FAIL".to_owned(), 1)
    } else if gci.convergence_type == ConvergenceType::Unknown {
        ("UNKNOWN".to_owned(), 0)
    } else if let Some(g) = gci.gci_fine_21 {
        if g <= 0.05 && all_converged {
            ("PASS".to_owned(), 0)
        } else {
            ("CAUTION".to_owned(), 0)
        }
    } else {
        ("UNKNOWN".to_owned(), 0)
    };

    let validation_status = match case_name.as_str() {
        "de_vahl_davis" => "ReferenceNuInVVPlan",
        "cavity" | "bfs" => "Unproven",
        _ => "AnalyticalVerified",
    }
    .to_owned();

    let report = AutomatedGciReport {
        case: case_name,
        dimension: dim_str.to_owned(),
        metric,
        scheme: scheme_str.to_owned(),
        precond: precond_str.to_owned(),
        param,
        config_sha256,
        safety_factor: GCI_SAFETY_FACTOR,
        r21: gci.r21,
        r32: gci.r32,
        convergence_type: format!("{:?}", gci.convergence_type),
        observed_order_p: gci.observed_order_p,
        phi_ext_21: gci.phi_ext_21,
        gci_fine_21: gci.gci_fine_21,
        gci_fine_percent: gci.gci_fine_21.map(|v| v * 100.0),
        label,
        validation_status,
        exit_code,
        grids: records,
    };

    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("FAIL: could not create out-dir: {err}");
        return ExitCode::FAILURE;
    }

    let json_path = out_dir.join("gci_report.json");
    let json_str = match serde_json::to_string_pretty(&report) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("FAIL: JSON serialization failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = fs::write(&json_path, &json_str) {
        eprintln!("FAIL: could not write gci_report.json: {err}");
        return ExitCode::FAILURE;
    }

    let md_path = out_dir.join("gci_report.md");
    let mut md = String::new();
    md.push_str("# OK (`ok-cfd`) Automated 3-Grid GCI Report\n\n");
    md.push_str(&format!("- **Case:** `{}`\n", report.case));
    md.push_str(&format!("- **Dimension:** `{}`\n", report.dimension));
    md.push_str(&format!("- **Metric:** `{}`\n", report.metric));
    md.push_str(&format!("- **Scheme:** `{}`\n", report.scheme));
    md.push_str(&format!("- **Pressure Precond:** `{}`\n", report.precond));
    if let Some(p) = report.param {
        md.push_str(&format!("- **Parameter:** `{p}`\n"));
    }
    md.push_str(&format!(
        "- **Config SHA256:** `{}`\n",
        report.config_sha256
    ));
    md.push_str(&format!(
        "- **Safety Factor ($F_s$):** `{:.2}`\n",
        report.safety_factor
    ));
    md.push_str(&format!(
        "- **Refinement Ratios:** $r_{{21}} = {:.4}$, $r_{{32}} = {:.4}$\n",
        report.r21, report.r32
    ));
    md.push_str(&format!(
        "- **Convergence Type:** `{}`\n",
        report.convergence_type
    ));
    md.push_str(&format!(
        "- **Observed Order ($p$):** {}\n",
        report
            .observed_order_p
            .map_or("N/A".to_owned(), |v| format!("{v:.4}"))
    ));
    md.push_str(&format!(
        "- **Extrapolated Value ($\\phi_{{\\text{{ext}}}}^{{21}}$):** {}\n",
        report
            .phi_ext_21
            .map_or("N/A".to_owned(), |v| format!("{v:.8}"))
    ));
    md.push_str(&format!(
        "- **Fine-Grid GCI ($GCI_{{\\text{{fine}}}}^{{21}}$):** {}\n",
        report
            .gci_fine_percent
            .map_or("N/A".to_owned(), |v| format!("{v:.4}%"))
    ));
    md.push_str(&format!("- **Label:** `{}`\n", report.label));
    md.push_str(&format!(
        "- **Validation Status:** `{}`\n",
        report.validation_status
    ));
    md.push_str(&format!("- **Exit Code:** `{}`\n\n", report.exit_code));
    md.push_str(
        "| Grid | Cells | `h` | `phi` | Iterations | Converged | Mass Imbalance | Time (ms) |\n",
    );
    md.push_str("| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |\n");
    for (idx, g) in report.grids.iter().enumerate() {
        md.push_str(&format!(
            "| G{} (`N={}`) | {} | {:.6e} | {:.8} | {} | {} | {:.3e} | {:.2} |\n",
            idx + 1,
            g.n_param,
            g.n_cells,
            g.h,
            g.phi,
            g.iterations,
            g.converged,
            g.mass_imbalance,
            g.elapsed_ms
        ));
    }
    if let Err(err) = fs::write(&md_path, &md) {
        eprintln!("FAIL: could not write gci_report.md: {err}");
        return ExitCode::FAILURE;
    }

    println!("GCI_LABEL: {}", report.label);
    println!("dimension: {}", report.dimension);
    println!("config_sha256: {}", report.config_sha256);
    println!("r21: {:.6} | r32: {:.6}", report.r21, report.r32);
    println!("convergence_type: {}", report.convergence_type);
    if let Some(p) = report.observed_order_p {
        println!("observed_order_p: {p:.6}");
    }
    if let Some(gp) = report.gci_fine_percent {
        println!("gci_fine_percent: {gp:.4}%");
    }
    println!("validation_status: {}", report.validation_status);
    println!("report_json: {}", json_path.display());
    println!("report_md: {}", md_path.display());

    if exit_code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn grid_spacing(area_or_vol: f64, n_cells: usize, dim: SpatialDimension) -> f64 {
    let r = area_or_vol / n_cells as f64;
    match dim {
        SpatialDimension::TwoD => r.sqrt(),
        SpatialDimension::ThreeD => r.cbrt(),
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_single_grid(
    case_name: &str,
    n: usize,
    metric: &str,
    param: Option<f64>,
    dim: SpatialDimension,
    scheme: ConvectionScheme,
    p_precond: Preconditioner,
    sha: &str,
) -> Result<GridRunRecord, String> {
    let t0 = Instant::now();
    match case_name {
        "poiseuille" => {
            let nx = 2 * n;
            let ny = n;
            let mesh = generate_rect_2d(nx, ny, 1.0, 0.1).map_err(|e| e.to_string())?;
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
            let bcs = BoundarySet {
                velocity: vb,
                pressure: pb,
                thermal: tb,
            };
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 0.01,
                cp: 1.0,
                k: 1.0,
                max_iterations: 6000,
                residual_tolerance: 1e-7,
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
            let (sol, rep) = SimpleSolver::solve(&mesh, &bcs, &cfg, "poiseuille_gci", sha)
                .map_err(|e| e.to_string())?;
            let phi = match metric {
                "dpdx" => {
                    let i1 = (0.5 * nx as f64) as usize;
                    let i2 = (0.85 * nx as f64) as usize;
                    let c1 = (ny / 2) * nx + i1;
                    let c2 = (ny / 2) * nx + i2;
                    (sol.pressure.values[c2] - sol.pressure.values[c1])
                        / (mesh.cell_centers_x[c2] - mesh.cell_centers_x[c1])
                }
                "max_u" => sol
                    .velocity
                    .x
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max),
                other => return Err(format!("metric '{other}' unsupported for poiseuille")),
            };
            Ok(GridRunRecord {
                n_param: n,
                n_cells: mesh.n_cells,
                h: grid_spacing(0.1, mesh.n_cells, dim),
                phi,
                iterations: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "couette" => {
            let nx = 2 * n;
            let ny = n;
            let mesh = generate_rect_2d(nx, ny, 1.0, 0.1).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "inlet" => {
                        vb.push(VelocityBc::Fixed([0.5, 0.0, 0.0]));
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
                    "wall_top" => {
                        vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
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
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 0.01,
                cp: 1.0,
                k: 1.0,
                max_iterations: 4000,
                residual_tolerance: 1e-7,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.5, 0.0, 0.0],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep) = SimpleSolver::solve(&mesh, &bcs, &cfg, "couette_gci", sha)
                .map_err(|e| e.to_string())?;
            let phi = sol
                .velocity
                .x
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            Ok(GridRunRecord {
                n_param: n,
                n_cells: mesh.n_cells,
                h: grid_spacing(0.1, mesh.n_cells, dim),
                phi,
                iterations: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "de_vahl_davis" => {
            let ra = param.unwrap_or(1e3);
            let pr = 0.71_f64;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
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
                max_iterations: 8000,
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
            let (sol, rep) = SimpleSolver::solve(&mesh, &bcs, &cfg, "dvd_gci", sha)
                .map_err(|e| e.to_string())?;
            let t_field = sol.temperature.as_ref().ok_or("missing temperature")?;
            let q_hot = SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, t_field)
                .ok_or("missing hot wall")?;
            let phi = match metric {
                "nu_hot" => q_hot / k,
                "max_u" => sol
                    .velocity
                    .x
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max),
                other => return Err(format!("metric '{other}' unsupported for de_vahl_davis")),
            };
            Ok(GridRunRecord {
                n_param: n,
                n_cells: mesh.n_cells,
                h: grid_spacing(1.0, mesh.n_cells, dim),
                phi,
                iterations: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "cavity" => {
            let re = param.unwrap_or(100.0);
            let mu = 1.0 / re;
            let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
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
            let bcs = BoundarySet {
                velocity: vb,
                pressure: pb,
                thermal: tb,
            };
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1.0,
                k: 1.0,
                max_iterations: 6000,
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
            let (sol, rep, _) =
                SimpleSolver::solve_with_precond(&mesh, &bcs, &cfg, p_precond, "cavity_gci", sha)
                    .map_err(|e| e.to_string())?;
            let cm = extract_cavity_metrics(n, 1.0, &sol.velocity);
            let phi = match metric {
                "vortex_x" => cm.vortex_x,
                "max_u" => cm.u_center_min.abs(),
                other => return Err(format!("metric '{other}' unsupported for cavity")),
            };
            Ok(GridRunRecord {
                n_param: n,
                n_cells: mesh.n_cells,
                h: grid_spacing(1.0, mesh.n_cells, dim),
                phi,
                iterations: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        "bfs" => {
            let re = param.unwrap_or(36_000.0);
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
            let cfg = SstConfig {
                rho: 1.0,
                mu: 1.0 / re,
                k_inlet: 1.5 * (0.03_f64).powi(2),
                omega_inlet: 5.0,
                max_iterations: 2500,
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
            let (sol, rep) = SstSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                scheme,
                ConvectionScheme::Upwind,
                p_precond,
                "bfs_gci",
                sha,
            )
            .map_err(|e| e.to_string())?;
            let phi = match metric {
                "reattachment_length" => SstSolver::bfs_reattachment_x(&mesh, &sol)
                    .ok_or("no reattachment crossing found")?,
                "max_u" => sol
                    .flow
                    .velocity
                    .x
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max),
                other => return Err(format!("metric '{other}' unsupported for bfs")),
            };
            Ok(GridRunRecord {
                n_param: n,
                n_cells: mesh.n_cells,
                h: grid_spacing(58.0, mesh.n_cells, dim),
                phi,
                iterations: rep.iterations,
                converged: rep.converged,
                mass_imbalance: rep.mass_imbalance,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        other => Err(format!("unsupported case '{other}'")),
    }
}
