//! Pure-Rust AI-native Model Context Protocol (MCP) server over line-delimited JSON-RPC 2.0 `stdio`.
//!
//! Zero `tokio` / zero copyleft dependencies: uses `std::io`, `std::thread`, `serde_json`,
//! and enforces a strict `workspace_root` sandbox guard blocking `..` traversal, drive `C:`,
//! and any path outside the authorized root directory.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use ok_core::{
    compute_gci_with_dim, sha256_hex, CaseSpec, CoreError, SpatialDimension, OK_VERSION,
};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_io::{write_vtu, CellField};
use ok_linalg::{ComputeBackend, Preconditioner};
use ok_mesh::gmsh::parse_gmsh_v41_file;
use ok_mesh::{generate_bfs_2d, generate_rect_2d, Mesh};
use ok_solver::{
    extract_cavity_metrics, BackendOptions, BoussinesqConfig, SimpleConfig, SimpleSolver,
    SstConfig, SstSolver,
};
use serde_json::{json, Value};

/// Stored state for a synchronous or background solver job.
#[derive(Debug, Clone)]
struct JobRecord {
    status: String,
    case_name: String,
    iterations: usize,
    converged: bool,
    mass_imbalance: Option<f64>,
    qoi: Value,
    verdict: Value,
    error: Option<String>,
    backend_used: String,
    max_threads: Option<usize>,
}

/// Pure-Rust MCP server instance scoped strictly to `workspace_root`.
pub struct OkMcpServer {
    workspace_root: PathBuf,
    jobs: Arc<Mutex<HashMap<String, JobRecord>>>,
    next_job_id: u64,
}

impl OkMcpServer {
    /// Construct a new MCP server jailed to `workspace_root`.
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        let canonical = fs::canonicalize(&workspace_root).unwrap_or(workspace_root);
        Self {
            workspace_root: canonical,
            jobs: Arc::new(Mutex::new(HashMap::new())),
            next_job_id: 1,
        }
    }

    /// Run the line-delimited JSON-RPC 2.0 loop over `stdin` / `stdout`.
    pub fn serve_stdio(&mut self) -> Result<(), CoreError> {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let reader = BufReader::new(stdin.lock());
        let mut writer = stdout.lock();

        for line_res in reader.lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(resp) = self.handle_raw_line(trimmed) {
                let encoded = serde_json::to_string(&resp)?;
                writeln!(writer, "{encoded}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    /// Process a single JSON-RPC 2.0 line and return `Some(response)` for requests
    /// or `None` for notifications.
    pub fn handle_raw_line(&mut self, line: &str) -> Option<Value> {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(err) => {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("Parse error: {err}") }
                }));
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no `id` and expect no reply.
        if id.is_none() || method.starts_with("notifications/") {
            return None;
        }
        let req_id = id.unwrap_or(Value::Null);

        let result = match method {
            "initialize" => {
                let client_ver = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or("2024-11-05");
                let proto = if matches!(client_ver, "2024-11-05" | "2025-03-26") {
                    client_ver
                } else {
                    "2024-11-05"
                };
                Ok(json!({
                    "protocolVersion": proto,
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "ok-cfd",
                        "version": OK_VERSION
                    }
                }))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tool_definitions() })),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                Ok(self.call_tool(name, &args))
            }
            other => Err((-32601, format!("Method not found: {other}"))),
        };

        Some(match result {
            Ok(val) => json!({ "jsonrpc": "2.0", "id": req_id, "result": val }),
            Err((code, msg)) => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": code, "message": msg }
            }),
        })
    }

    fn call_tool(&mut self, name: &str, args: &Value) -> Value {
        let outcome = match name {
            "validate_case" => self.tool_validate_case(args),
            "inspect_mesh" => self.tool_inspect_mesh(args),
            "run_solver" => self.tool_run_solver(args),
            "solver_status" => self.tool_solver_status(args),
            "extract_qoi" => self.tool_extract_qoi(args),
            "run_gci_study" => self.tool_run_gci_study(args),
            "export_vtu" => self.tool_export_vtu(args),
            other => Err(format!("Unknown MCP tool '{other}'")),
        };

        match outcome {
            Ok(payload) => json!({
                "content": [{ "type": "text", "text": serde_json::to_string(&payload).unwrap_or_default() }],
                "isError": false
            }),
            Err(err_msg) => json!({
                "content": [{ "type": "text", "text": err_msg }],
                "isError": true
            }),
        }
    }

    /// Strict sandbox guard: blocks drive `C:`, `..` traversal, and paths outside `workspace_root`.
    fn resolve_safe_path(&self, raw: &str) -> Result<PathBuf, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Sandbox violation: empty path".to_owned());
        }
        let lower = trimmed.replace('\\', "/").to_lowercase();
        if lower.starts_with("c:/") || lower == "c:" {
            return Err(format!(
                "Sandbox violation: access to drive C: is forbidden ('{trimmed}')"
            ));
        }

        let p = Path::new(trimmed);
        for comp in p.components() {
            if matches!(comp, Component::ParentDir) {
                return Err(format!(
                    "Sandbox violation: parent traversal '..' is forbidden ('{trimmed}')"
                ));
            }
        }

        let candidate = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.workspace_root.join(p)
        };

        // Check normalized string prefix against canonical workspace_root.
        let root_norm = normalize_win_path(&self.workspace_root);
        let cand_norm = if candidate.exists() {
            let canon = fs::canonicalize(&candidate)
                .map_err(|e| format!("Sandbox path resolution failed: {e}"))?;
            normalize_win_path(&canon)
        } else {
            normalize_win_path(&candidate)
        };

        if cand_norm != root_norm && !cand_norm.starts_with(&format!("{root_norm}/")) {
            return Err(format!(
                "Sandbox violation: path '{trimmed}' escapes workspace root '{}'",
                self.workspace_root.display()
            ));
        }
        Ok(candidate)
    }

    fn tool_validate_case(&self, args: &Value) -> Result<Value, String> {
        let raw_path = args
            .get("case_path")
            .and_then(Value::as_str)
            .ok_or("Missing required string argument 'case_path'")?;
        let path = self.resolve_safe_path(raw_path)?;
        let (spec, raw_bytes) =
            CaseSpec::from_json_file(&path).map_err(|e| format!("Validation failed: {e}"))?;
        let sha = sha256_hex(&raw_bytes);
        Ok(json!({
            "status": "PASS",
            "case_name": spec.case_name,
            "schema_version": spec.schema_version,
            "flow_regime": format!("{:?}", spec.flow_regime),
            "sha256": sha
        }))
    }

    fn tool_inspect_mesh(&self, args: &Value) -> Result<Value, String> {
        let mesh = if let Some(path_str) = args.get("mesh_path").and_then(Value::as_str) {
            let path = self.resolve_safe_path(path_str)?;
            parse_gmsh_v41_file(&path).map_err(|e| e.to_string())?
        } else {
            let nx = args.get("nx").and_then(Value::as_u64).unwrap_or(20) as usize;
            let ny = args.get("ny").and_then(Value::as_u64).unwrap_or(10) as usize;
            let lx = args.get("lx").and_then(Value::as_f64).unwrap_or(1.0);
            let ly = args.get("ly").and_then(Value::as_f64).unwrap_or(0.2);
            generate_rect_2d(nx, ny, lx, ly).map_err(|e| e.to_string())?
        };
        let rep = mesh.inspect_quality();
        Ok(json!({
            "status": rep.status.as_str(),
            "n_nodes": mesh.n_nodes(),
            "n_cells": mesh.n_cells,
            "n_internal_faces": mesh.n_internal_faces,
            "n_boundary_faces": mesh.n_boundary_faces,
            "total_volume": rep.total_volume,
            "max_non_orthogonality_deg": rep.max_non_orthogonality_deg,
            "max_skewness": rep.max_skewness,
            "max_aspect_ratio": rep.max_aspect_ratio,
            "max_gauss_closure_error": rep.max_gauss_closure_error
        }))
    }

    fn tool_run_solver(&mut self, args: &Value) -> Result<Value, String> {
        let preset = args
            .get("case")
            .and_then(Value::as_str)
            .unwrap_or("poiseuille")
            .to_owned();
        let n = args.get("n").and_then(Value::as_u64).unwrap_or(16) as usize;
        let param = args.get("param").and_then(Value::as_f64);
        let async_mode = args
            .get("async_mode")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let backend_raw = args
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or("auto");
        let backend = ComputeBackend::parse(backend_raw)?;
        let gpu_first = args
            .get("gpu_first")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let max_threads = args
            .get("max_threads")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).max(1))
            .or(if gpu_first { Some(2) } else { None });
        let backend_opts = BackendOptions {
            backend,
            gpu_first,
            max_threads,
        };

        let job_id = format!("job_{}", self.next_job_id);
        self.next_job_id += 1;

        {
            let mut map = self.jobs.lock().map_err(|_| "job table lock poisoned")?;
            map.insert(
                job_id.clone(),
                JobRecord {
                    status: "RUNNING".to_owned(),
                    case_name: preset.clone(),
                    iterations: 0,
                    converged: false,
                    mass_imbalance: None,
                    qoi: json!({}),
                    verdict: json!({ "validation": "Unproven" }),
                    error: None,
                    backend_used: "pending".to_owned(),
                    max_threads,
                },
            );
        }

        if async_mode {
            let jobs = Arc::clone(&self.jobs);
            let jid = job_id.clone();
            thread::spawn(move || {
                let rec = execute_preset_with_pool(&preset, n, param, backend_opts);
                if let Ok(mut map) = jobs.lock() {
                    map.insert(jid, rec);
                }
            });
            Ok(json!({ "job_id": job_id, "status": "RUNNING", "max_threads": max_threads }))
        } else {
            let rec = execute_preset_with_pool(&preset, n, param, backend_opts);
            let payload = job_to_json(&job_id, &rec);
            let mut map = self.jobs.lock().map_err(|_| "job table lock poisoned")?;
            map.insert(job_id, rec);
            Ok(payload)
        }
    }

    fn tool_solver_status(&self, args: &Value) -> Result<Value, String> {
        let jid = args
            .get("job_id")
            .and_then(Value::as_str)
            .ok_or("Missing required argument 'job_id'")?;
        let map = self.jobs.lock().map_err(|_| "job table lock poisoned")?;
        let rec = map
            .get(jid)
            .ok_or_else(|| format!("Unknown job_id '{jid}'"))?;
        Ok(job_to_json(jid, rec))
    }

    fn tool_extract_qoi(&self, args: &Value) -> Result<Value, String> {
        let jid = args
            .get("job_id")
            .and_then(Value::as_str)
            .ok_or("Missing required argument 'job_id'")?;
        let map = self.jobs.lock().map_err(|_| "job table lock poisoned")?;
        let rec = map
            .get(jid)
            .ok_or_else(|| format!("Unknown job_id '{jid}'"))?;
        Ok(json!({
            "job_id": jid,
            "case_name": rec.case_name,
            "status": rec.status,
            "qoi": rec.qoi
        }))
    }

    fn tool_run_gci_study(&self, args: &Value) -> Result<Value, String> {
        let case_name = args.get("case").and_then(Value::as_str).unwrap_or("cavity");
        let dim_str = args.get("dim").and_then(Value::as_str).unwrap_or("2d");
        let dim = match dim_str {
            "2d" | "2D" => SpatialDimension::TwoD,
            "3d" | "3D" => SpatialDimension::ThreeD,
            other => return Err(format!("Invalid dim '{other}' (expected '2d' or '3d')")),
        };
        let grids_val = args
            .get("grids")
            .and_then(Value::as_array)
            .ok_or("Missing required array argument 'grids'")?;
        if grids_val.len() != 3 {
            return Err("'grids' must contain exactly 3 integers".to_owned());
        }
        let mut ns: Vec<usize> = grids_val
            .iter()
            .filter_map(Value::as_u64)
            .map(|v| v as usize)
            .collect();
        ns.sort_unstable_by(|a, b| b.cmp(a));
        let metric = args
            .get("metric")
            .and_then(Value::as_str)
            .unwrap_or("max_u");
        let param = args.get("param").and_then(Value::as_f64);

        let mut cells = [0_u64; 3];
        let mut phis = [0.0_f64; 3];
        for (i, &n) in ns.iter().enumerate() {
            let rec = execute_preset_case(case_name, n, param, BackendOptions::default());
            if let Some(e) = rec.error {
                return Err(e);
            }
            cells[i] = rec.qoi.get("n_cells").and_then(Value::as_u64).unwrap_or(0);
            phis[i] = rec.qoi.get(metric).and_then(Value::as_f64).unwrap_or(0.0);
        }

        let gci = compute_gci_with_dim(
            &ok_core::GciInput {
                domain_volume: 1.0,
                cells_fine: cells[0],
                cells_medium: cells[1],
                cells_coarse: cells[2],
                phi_fine: phis[0],
                phi_medium: phis[1],
                phi_coarse: phis[2],
            },
            dim,
        )
        .map_err(|e| e.to_string())?;

        Ok(json!({
            "case": case_name,
            "dim": dim_str,
            "metric": metric,
            "r21": gci.r21,
            "r32": gci.r32,
            "convergence_type": format!("{:?}", gci.convergence_type),
            "observed_order_p": gci.observed_order_p,
            "phi_ext_21": gci.phi_ext_21,
            "gci_fine_percent": gci.gci_fine_21.map(|v| v * 100.0),
            "validation_status": "Unproven"
        }))
    }

    fn tool_export_vtu(&self, args: &Value) -> Result<Value, String> {
        let out_raw = args
            .get("out_path")
            .and_then(Value::as_str)
            .ok_or("Missing required argument 'out_path'")?;
        let out_path = self.resolve_safe_path(out_raw)?;
        let nx = args.get("nx").and_then(Value::as_u64).unwrap_or(10) as usize;
        let ny = args.get("ny").and_then(Value::as_u64).unwrap_or(6) as usize;
        let lx = args.get("lx").and_then(Value::as_f64).unwrap_or(1.0);
        let ly = args.get("ly").and_then(Value::as_f64).unwrap_or(0.2);

        let mesh = generate_rect_2d(nx, ny, lx, ly).map_err(|e| e.to_string())?;
        let fields = [CellField::Scalar {
            name: "cell_volume",
            values: &mesh.cell_volumes,
        }];
        write_vtu(&mesh, &fields, &out_path).map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "PASS",
            "out_path": out_path.display().to_string(),
            "n_cells": mesh.n_cells
        }))
    }
}

fn job_to_json(job_id: &str, rec: &JobRecord) -> Value {
    json!({
        "job_id": job_id,
        "status": rec.status,
        "case_name": rec.case_name,
        "iterations": rec.iterations,
        "converged": rec.converged,
        "mass_imbalance": rec.mass_imbalance,
        "qoi": rec.qoi,
        "verdict": rec.verdict,
        "backend_used": rec.backend_used,
        "max_threads": rec.max_threads,
        "error": rec.error
    })
}

fn execute_preset_with_pool(
    case_name: &str,
    n: usize,
    param: Option<f64>,
    backend_opts: BackendOptions,
) -> JobRecord {
    if let Some(nt) = backend_opts.max_threads {
        if let Ok(pool) = rayon::ThreadPoolBuilder::new()
            .num_threads(nt.max(1))
            .build()
        {
            return pool.install(|| execute_preset_case(case_name, n, param, backend_opts));
        }
    }
    execute_preset_case(case_name, n, param, backend_opts)
}

fn execute_preset_case(
    case_name: &str,
    n: usize,
    param: Option<f64>,
    backend_opts: BackendOptions,
) -> JobRecord {
    let t0 = Instant::now();
    let sha = sha256_hex(format!("{case_name}:{n}:{param:?}").as_bytes());
    match case_name {
        "poiseuille" => {
            let nx = 2 * n;
            let ny = n;
            let mesh = match generate_rect_2d(nx, ny, 1.0, 0.1) {
                Ok(m) => m,
                Err(e) => return err_record(case_name, e.to_string()),
            };
            let bcs = channel_bcs(&mesh, 1.0, 0.0);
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
            match SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                backend_opts,
                None,
                None,
                "poiseuille",
                &sha,
            ) {
                Ok((sol, rep, _pi, backend_used)) => {
                    let i1 = (0.5 * nx as f64) as usize;
                    let i2 = (0.85 * nx as f64) as usize;
                    let c1 = (ny / 2) * nx + i1;
                    let c2 = (ny / 2) * nx + i2;
                    let dpdx = (sol.pressure.values[c2] - sol.pressure.values[c1])
                        / (mesh.cell_centers_x[c2] - mesh.cell_centers_x[c1]);
                    let max_u = sol
                        .velocity
                        .x
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    JobRecord {
                        status: "PASS".to_owned(),
                        case_name: case_name.to_owned(),
                        iterations: rep.iterations,
                        converged: rep.converged,
                        mass_imbalance: Some(rep.mass_imbalance),
                        qoi: json!({
                            "n_cells": mesh.n_cells,
                            "dpdx": dpdx,
                            "max_u": max_u,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
                        }),
                        verdict: serde_json::to_value(&rep.verdict).unwrap_or(Value::Null),
                        error: None,
                        backend_used,
                        max_threads: backend_opts.max_threads,
                    }
                }
                Err(e) => err_record(case_name, e.to_string()),
            }
        }
        "cavity" => {
            let re = param.unwrap_or(100.0);
            let mesh = match generate_rect_2d(n, n, 1.0, 1.0) {
                Ok(m) => m,
                Err(e) => return err_record(case_name, e.to_string()),
            };
            let bcs = cavity_bcs(&mesh);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 1.0 / re,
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
            match SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                backend_opts,
                None,
                None,
                "cavity",
                &sha,
            ) {
                Ok((sol, rep, _pi, backend_used)) => {
                    let cm = extract_cavity_metrics(n, 1.0, &sol.velocity);
                    JobRecord {
                        status: "PASS".to_owned(),
                        case_name: case_name.to_owned(),
                        iterations: rep.iterations,
                        converged: rep.converged,
                        mass_imbalance: Some(rep.mass_imbalance),
                        qoi: json!({
                            "n_cells": mesh.n_cells,
                            "vortex_x": cm.vortex_x,
                            "vortex_y": cm.vortex_y,
                            "max_u": cm.u_center_min.abs(),
                            "psi_min": cm.psi_min,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
                        }),
                        verdict: serde_json::to_value(&rep.verdict).unwrap_or(Value::Null),
                        error: None,
                        backend_used,
                        max_threads: backend_opts.max_threads,
                    }
                }
                Err(e) => err_record(case_name, e.to_string()),
            }
        }
        "de_vahl_davis" => {
            let ra = param.unwrap_or(1e3);
            let pr = 0.71;
            let mu = (pr / ra).sqrt();
            let k = 1.0 / (ra * pr).sqrt();
            let mesh = match generate_rect_2d(n, n, 1.0, 1.0) {
                Ok(m) => m,
                Err(e) => return err_record(case_name, e.to_string()),
            };
            let bcs = dvd_bcs(&mesh);
            let cfg = SimpleConfig {
                rho: 1.0,
                mu,
                cp: 1.0,
                k,
                max_iterations: 6000,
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
            match SimpleSolver::solve_with_options(
                &mesh,
                &bcs,
                &cfg,
                Preconditioner::Amg,
                backend_opts,
                None,
                None,
                "de_vahl_davis",
                &sha,
            ) {
                Ok((sol, rep, _pi, backend_used)) => {
                    let nu_hot = sol
                        .temperature
                        .as_ref()
                        .and_then(|tf| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
                        .map_or(0.0, |q| q / k);
                    JobRecord {
                        status: "PASS".to_owned(),
                        case_name: case_name.to_owned(),
                        iterations: rep.iterations,
                        converged: rep.converged,
                        mass_imbalance: Some(rep.mass_imbalance),
                        qoi: json!({
                            "n_cells": mesh.n_cells,
                            "nu_hot": nu_hot,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
                        }),
                        verdict: serde_json::to_value(&rep.verdict).unwrap_or(Value::Null),
                        error: None,
                        backend_used,
                        max_threads: backend_opts.max_threads,
                    }
                }
                Err(e) => err_record(case_name, e.to_string()),
            }
        }
        "bfs" => {
            let re = param.unwrap_or(36000.0);
            let mesh = match generate_bfs_2d(1.0, 2.0, 2.0, 18.0, 6, 3 * n, n, n, 1.5) {
                Ok(m) => m,
                Err(e) => return err_record(case_name, e.to_string()),
            };
            let bcs = bfs_bcs(&mesh);
            let cfg = SstConfig {
                rho: 1.0,
                mu: 1.0 / re,
                k_inlet: 1.5 * (0.03 * 1.0_f64).powi(2),
                omega_inlet: 5.0,
                max_iterations: 2000,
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
            match SstSolver::solve(&mesh, &bcs, &cfg, "bfs", &sha) {
                Ok((sol, rep)) => {
                    let xr = SstSolver::bfs_reattachment_x(&mesh, &sol);
                    JobRecord {
                        status: "PASS".to_owned(),
                        case_name: case_name.to_owned(),
                        iterations: rep.iterations,
                        converged: rep.converged,
                        mass_imbalance: Some(rep.mass_imbalance),
                        qoi: json!({
                            "n_cells": mesh.n_cells,
                            "reattachment_length": xr,
                            "y_plus_min": rep.y_plus_min,
                            "y_plus_max": rep.y_plus_max
                        }),
                        verdict: serde_json::to_value(&rep.verdict).unwrap_or(Value::Null),
                        error: None,
                        backend_used: "CPU (f64, SST)".to_owned(),
                        max_threads: backend_opts.max_threads,
                    }
                }
                Err(e) => err_record(case_name, e.to_string()),
            }
        }
        other => err_record(other, format!("Unsupported case '{other}'")),
    }
}

fn err_record(case_name: &str, msg: String) -> JobRecord {
    JobRecord {
        status: "FAILED".to_owned(),
        case_name: case_name.to_owned(),
        iterations: 0,
        converged: false,
        mass_imbalance: None,
        qoi: json!({}),
        verdict: json!({ "overall_status": "FAILED", "validation": "Unproven" }),
        error: Some(msg),
        backend_used: "none".to_owned(),
        max_threads: None,
    }
}

fn channel_bcs(mesh: &Mesh, u_in: f64, u_top: f64) -> BoundarySet {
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
            "wall_bottom" => {
                vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "wall_top" => {
                vb.push(VelocityBc::Fixed([u_top, 0.0, 0.0]));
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

fn normalize_win_path(p: &Path) -> String {
    let s = p.to_string_lossy().replace('\\', "/").to_lowercase();
    s.strip_prefix("//?/")
        .unwrap_or(&s)
        .trim_end_matches('/')
        .to_owned()
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "validate_case",
            "description": "Validate a CaseSpec JSON file and return its deterministic SHA256 digest.",
            "inputSchema": {
                "type": "object",
                "properties": { "case_path": { "type": "string" } },
                "required": ["case_path"]
            }
        },
        {
            "name": "inspect_mesh",
            "description": "Inspect mesh topology, boundary patches, quality metrics, and Gauss closure.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mesh_path": { "type": "string" },
                    "nx": { "type": "integer" },
                    "ny": { "type": "integer" },
                    "lx": { "type": "number" },
                    "ly": { "type": "number" }
                }
            }
        },
        {
            "name": "run_solver",
            "description": "Run a preset CFD simulation synchronously or in a background std::thread with optional GPU-first backend and CPU thread cap.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "case": { "type": "string", "enum": ["poiseuille", "cavity", "de_vahl_davis", "bfs"] },
                    "n": { "type": "integer" },
                    "param": { "type": "number" },
                    "async_mode": { "type": "boolean" },
                    "backend": { "type": "string", "enum": ["auto", "cpu", "gpu"] },
                    "gpu_first": { "type": "boolean" },
                    "max_threads": { "type": "integer" }
                },
                "required": ["case"]
            }
        },
        {
            "name": "solver_status",
            "description": "Query live status, residuals, mass imbalance, and RunVerdict of a job_id.",
            "inputSchema": {
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"]
            }
        },
        {
            "name": "extract_qoi",
            "description": "Extract quantities of interest (dpdx, nu_hot, max_u, y+, reattachment_length).",
            "inputSchema": {
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"]
            }
        },
        {
            "name": "run_gci_study",
            "description": "Run an automated 3-grid Celik (2008) / Roache GCI study with 2D or 3D spacing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "case": { "type": "string" },
                    "grids": { "type": "array", "items": { "type": "integer" }, "minItems": 3, "maxItems": 3 },
                    "metric": { "type": "string" },
                    "dim": { "type": "string", "enum": ["2d", "3d"] },
                    "param": { "type": "number" }
                },
                "required": ["case", "grids"]
            }
        },
        {
            "name": "export_vtu",
            "description": "Export a ParaView XML .vtu mesh snapshot inside the authorized workspace root.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "out_path": { "type": "string" },
                    "nx": { "type": "integer" },
                    "ny": { "type": "integer" },
                    "lx": { "type": "number" },
                    "ly": { "type": "number" }
                },
                "required": ["out_path"]
            }
        }
    ])
}
