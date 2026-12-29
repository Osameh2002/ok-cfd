//! One-Click Automated 3-Grid Celik (2008) / Roache GCI pipeline (`ok-cfd gci-auto`).
//!
//! Supports `poiseuille`, `pipe_axisym`, `cavity`, `de_vahl_davis`, `airfoil`, and `heatsink`.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use ok_core::{sha256_hex, SpatialDimension};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_io::{build_gci_auto_report, write_gci_auto_outputs, GciGridLevel};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_naca_cgrid_2d, generate_pipe_axisymmetric_2d, generate_rect_2d, AirfoilCGridParams,
};
use ok_solver::{
    compute_airfoil_wind_axis_metrics, extract_cavity_metrics, solve_finned_heatsink_cht,
    BoussinesqConfig, HeatSinkParams, SimpleConfig, SimpleSolver,
};

const RELEASE_LABEL: &str = "v1.0.0-rc9";

fn parse_grid_triplet(raw: &str) -> Result<[usize; 3], String> {
    let mut vals: Vec<usize> = raw
        .split([',', ';', ' ', '/'])
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|e| format!("Invalid grid size '{s}': {e}"))
        })
        .collect::<Result<_, _>>()?;
    if vals.len() != 3 {
        return Err(format!(
            "--grids requires exactly 3 comma-separated integers (e.g. 16,24,36), got {}",
            vals.len()
        ));
    }
    vals.sort_unstable_by(|a, b| b.cmp(a)); // [fine, medium, coarse]
    if vals[0] == vals[1] || vals[1] == vals[2] || vals[2] < 6 {
        return Err("Grid sizes must be 3 strictly distinct integers >= 6".to_owned());
    }
    Ok([vals[0], vals[1], vals[2]])
}

#[allow(clippy::too_many_lines)]
fn solve_case_level(
    case_key: &str,
    label: &str,
    n: usize,
    sha: &str,
) -> Result<(GciGridLevel, &'static str, &'static str, Option<f64>, f64), String> {
    let t0 = Instant::now();
    match case_key {
        "poiseuille" => {
            let nx = 2 * n;
            let ny = n;
            let lx = 1.0_f64;
            let ly = 0.1_f64;
            let domain_area = lx * ly;
            let mesh = generate_rect_2d(nx, ny, lx, ly).map_err(|e| e.to_string())?;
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
                        vb.push(VelocityBc::Fixed([0.0; 3]));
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
                residual_tolerance: 1e-8,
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
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gci_auto_poiseuille",
                sha,
            )
            .map_err(|e| e.to_string())?;
            // Developed Darcy friction factor f_dev = (-dp/dx)_dev * D_h / (0.5 * rho * U^2)
            // using cross-section pressure average at x/L = 0.55 and x/L = 0.85 (exact = 96/Re_Dh = 4.8).
            let i1 = ((0.55 * nx as f64) as usize).min(nx - 2);
            let i2 = ((0.85 * nx as f64) as usize).clamp(i1 + 1, nx - 1);
            let p1: f64 = (0..ny).map(|j| sol.pressure.values[j * nx + i1]).sum::<f64>() / ny as f64;
            let p2: f64 = (0..ny).map(|j| sol.pressure.values[j * nx + i2]).sum::<f64>() / ny as f64;
            let x1 = mesh.cell_centers_x[i1];
            let x2 = mesh.cell_centers_x[i2];
            let dpdx = (p1 - p2) / (x2 - x1);
            let d_h = 2.0 * ly;
            let phi = dpdx * d_h / (0.5 * cfg.rho * 1.0 * 1.0);
            let h = (domain_area / mesh.n_cells as f64).sqrt();
            Ok((
                GciGridLevel {
                    label: label.to_owned(),
                    n_param: n,
                    n_cells: mesh.n_cells,
                    h,
                    phi,
                    iterations: rep.iterations,
                    converged: rep.converged,
                    mass_imbalance: rep.mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                "f_dev",
                "-",
                Some(4.8),
                domain_area,
            ))
        }
        "pipe_axisym" => {
            let nx = 2 * n;
            let nr = n;
            let lx = 1.0_f64;
            let r_pipe = 0.05_f64;
            let domain_area = lx * r_pipe;
            let mesh = generate_pipe_axisymmetric_2d(lx, r_pipe, nx, nr, 0.0)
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
                    "wall_top" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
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
                mu: 0.005, // Re_D = 1.0 * 1.0 * 0.1 / 0.005 = 20.0 -> f = 64/20 = 3.2
                cp: 1.0,
                k: 1.0,
                max_iterations: 6000,
                residual_tolerance: 1e-8,
                urf_u: 0.65,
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
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gci_auto_pipe_axisym",
                sha,
            )
            .map_err(|e| e.to_string())?;
            // Developed axisymmetric Darcy friction factor f_dev = (-dp/dx)_dev * D / (0.5 * rho * U^2)
            // (exact Hagen-Poiseuille = 64 / Re_D = 3.2).
            let i1 = ((0.55 * nx as f64) as usize).min(nx - 2);
            let i2 = ((0.85 * nx as f64) as usize).clamp(i1 + 1, nx - 1);
            let mut p1_num = 0.0_f64;
            let mut p2_num = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for j in 0..nr {
                let c1 = j * nx + i1;
                let c2 = j * nx + i2;
                let r_wt = mesh.cell_centers_y[c1].max(1e-12);
                p1_num += sol.pressure.values[c1] * r_wt;
                p2_num += sol.pressure.values[c2] * r_wt;
                w_sum += r_wt;
            }
            let x1 = mesh.cell_centers_x[i1];
            let x2 = mesh.cell_centers_x[i2];
            let dpdx = (p1_num / w_sum - p2_num / w_sum) / (x2 - x1);
            let d_pipe = 2.0 * r_pipe;
            let phi = dpdx * d_pipe / (0.5 * cfg.rho * 1.0 * 1.0);
            let h = (domain_area / mesh.n_cells as f64).sqrt();
            Ok((
                GciGridLevel {
                    label: label.to_owned(),
                    n_param: n,
                    n_cells: mesh.n_cells,
                    h,
                    phi,
                    iterations: rep.iterations,
                    converged: rep.converged,
                    mass_imbalance: rep.mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                "f_dev",
                "-",
                Some(3.2),
                domain_area,
            ))
        }
        "cavity" => {
            let domain_area = 1.0_f64;
            let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "wall_top" => vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0])),
                    "front_and_back" => vb.push(VelocityBc::Symmetry),
                    _ => vb.push(VelocityBc::Fixed([0.0; 3])),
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
                mu: 0.01,
                cp: 1.0,
                k: 1.0,
                max_iterations: 6000,
                residual_tolerance: 1e-7,
                urf_u: 0.6,
                urf_p: 0.25,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::CentralDeferred(1.0),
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
                "gci_auto_cavity",
                sha,
            )
            .map_err(|e| e.to_string())?;
            let m = extract_cavity_metrics(n, 1.0, &sol.velocity);
            let h = (domain_area / mesh.n_cells as f64).sqrt();
            Ok((
                GciGridLevel {
                    label: label.to_owned(),
                    n_param: n,
                    n_cells: mesh.n_cells,
                    h,
                    phi: m.vortex_x,
                    iterations: rep.iterations,
                    converged: rep.converged,
                    mass_imbalance: rep.mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                "vortex_x",
                "m",
                None,
                domain_area,
            ))
        }
        "de_vahl_davis" => {
            let ra = 1e4_f64;
            let pr = 0.71_f64;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            let domain_area = 1.0_f64;
            let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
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
                    "front_and_back" => {
                        vb.push(VelocityBc::Symmetry);
                        tb.push(ThermalBc::Adiabatic);
                    }
                    _ => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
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
                "gci_auto_dvd",
                sha,
            )
            .map_err(|e| e.to_string())?;
            let t_field = sol.temperature.as_ref().ok_or("missing temperature")?;
            let q_hot = SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, t_field)
                .ok_or("missing inlet")?;
            let nu_avg = q_hot / k;
            let h = (domain_area / mesh.n_cells as f64).sqrt();
            Ok((
                GciGridLevel {
                    label: label.to_owned(),
                    n_param: n,
                    n_cells: mesh.n_cells,
                    h,
                    phi: nu_avg,
                    iterations: rep.iterations,
                    converged: rep.converged,
                    mass_imbalance: rep.mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                "Nu_avg",
                "-",
                Some(2.243),
                domain_area,
            ))
        }
        "airfoil" => {
            let n_chord = 2 * n;
            let n_normal = n;
            let n_wake = n;
            let params = AirfoilCGridParams {
                naca_code: "0012".to_owned(),
                chord: 1.0,
                farfield_radius: 10.0,
                wake_length: 10.0,
                n_chord,
                n_normal,
                n_wake,
                stretch_beta: 4.0,
            };
            let (mesh, _naca) = generate_naca_cgrid_2d(&params).map_err(|e| e.to_string())?;
            let domain_area: f64 = mesh.cell_volumes.iter().sum();
            let aoa_deg = 4.0_f64;
            let alpha = aoa_deg.to_radians();
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "airfoil" => {
                        vb.push(VelocityBc::Fixed([0.0; 3]));
                        pb.push(PressureBc::ZeroGradient);
                    }
                    "farfield" => {
                        vb.push(VelocityBc::Fixed([alpha.cos(), alpha.sin(), 0.0]));
                        pb.push(PressureBc::ZeroGradient);
                    }
                    "outlet" => {
                        vb.push(VelocityBc::ZeroGradient);
                        pb.push(PressureBc::FixedValue(0.0));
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
                mu: 1.0 / 500.0,
                cp: 1005.0,
                k: 0.026,
                max_iterations: 1500,
                residual_tolerance: 1e-6,
                urf_u: 0.55,
                urf_p: 0.25,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [alpha.cos(), alpha.sin(), 0.0],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            let (sol, rep, _) = SimpleSolver::solve_with_precond(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                "gci_auto_airfoil",
                sha,
            )
            .map_err(|e| e.to_string())?;
            let aero = compute_airfoil_wind_axis_metrics(
                &mesh, "airfoil", 1.0, cfg.mu, 1.0, 1.0, aoa_deg, &sol, 0.0, None,
            )
            .ok_or("airfoil patch missing")?;
            let h = (domain_area / mesh.n_cells as f64).sqrt();
            Ok((
                GciGridLevel {
                    label: label.to_owned(),
                    n_param: n,
                    n_cells: mesh.n_cells,
                    h,
                    phi: aero.cl,
                    iterations: rep.iterations,
                    converged: rep.converged,
                    mass_imbalance: rep.mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                "Cl",
                "-",
                None,
                domain_area,
            ))
        }
        "heatsink" => {
            let p = HeatSinkParams::for_gci_grid(n);
            let domain_area = p.channel_length * (p.t_base + p.channel_height);
            let res = solve_finned_heatsink_cht(&p).map_err(|e| e.to_string())?;
            let h = (domain_area / res.n_cells_total as f64).sqrt();
            Ok((
                GciGridLevel {
                    label: label.to_owned(),
                    n_param: n,
                    n_cells: res.n_cells_total,
                    h,
                    phi: res.r_th_k_per_w,
                    iterations: res.flow_iters + res.energy_iters,
                    converged: res.flow_converged && res.energy_converged,
                    mass_imbalance: res.mass_imbalance,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                "R_th",
                "K/W",
                None,
                domain_area,
            ))
        }
        other => Err(format!(
            "Unsupported --case '{other}' (use poiseuille|pipe_axisym|cavity|de_vahl_davis|airfoil|heatsink)"
        )),
    }
}

pub fn run_gci_auto_command(
    case_raw: &str,
    grids_raw: &str,
    out_dir: &Path,
    _lang: &str,
) -> ExitCode {
    let case_key = case_raw.trim().to_ascii_lowercase();
    let grids = match parse_grid_triplet(grids_raw) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let sha = sha256_hex(format!("gci_auto:{case_key}:{:?}", grids).as_bytes());

    let labels = ["Fine (1)", "Medium (2)", "Coarse (3)"];
    let mut levels = Vec::with_capacity(3);
    let mut metric_name = "";
    let mut metric_unit = "";
    let mut analytical_ref = None;
    let mut domain_area = 1.0_f64;

    for idx in 0..3 {
        match solve_case_level(&case_key, labels[idx], grids[idx], &sha) {
            Ok((lvl, mname, munit, aref, area)) => {
                metric_name = mname;
                metric_unit = munit;
                analytical_ref = aref;
                domain_area = area;
                println!(
                    "GCI_AUTO_GRID {:<10} N={:3} cells={:5} h={:.5e} {}={:.6} iters={:4} conv={} mass={:.2e} ms={:.1}",
                    lvl.label,
                    lvl.n_param,
                    lvl.n_cells,
                    lvl.h,
                    mname,
                    lvl.phi,
                    lvl.iterations,
                    lvl.converged,
                    lvl.mass_imbalance,
                    lvl.elapsed_ms
                );
                levels.push(lvl);
            }
            Err(e) => {
                eprintln!("FAILED: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let levels_arr: [GciGridLevel; 3] = match levels.try_into() {
        Ok(arr) => arr,
        Err(_) => return ExitCode::FAILURE,
    };

    let report = match build_gci_auto_report(
        RELEASE_LABEL,
        &case_key,
        metric_name,
        metric_unit,
        analytical_ref,
        domain_area,
        SpatialDimension::TwoD,
        &sha,
        levels_arr,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };

    let paths = match write_gci_auto_outputs(&report, out_dir) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "GCI_AUTO_SUMMARY case={} metric={} r21={:.4} r32={:.4} type={} p={} phi_ext={} ea_21={}% GCI_fine={}% GCI_coarse={}% AR={} verdict={}",
        report.case_name,
        report.metric_name,
        report.r21,
        report.r32,
        report.convergence_type,
        report.observed_order_p.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
        report.phi_ext_21.map_or("N/A".to_owned(), |v| format!("{v:.6}")),
        report.ea_21_pct.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
        report.gci_fine_21_pct.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
        report.gci_coarse_32_pct.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
        report.asymptotic_ratio.map_or("N/A".to_owned(), |v| format!("{v:.4}")),
        report.verdict
    );
    println!("GCI_AUTO_JSON: {}", paths.json_path.display());
    println!("GCI_AUTO_CSV: {}", paths.csv_path.display());
    println!("GCI_AUTO_HTML_FA: {}", paths.html_fa_path.display());
    println!("GCI_AUTO_HTML_EN: {}", paths.html_en_path.display());
    println!("GCI_AUTO_DONE=PASS");
    ExitCode::SUCCESS
}
