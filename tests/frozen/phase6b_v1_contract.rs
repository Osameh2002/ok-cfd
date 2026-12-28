//! FROZEN Phase 6B (`V1.0`) contract tests:
//! - Warm-up + median-of-5 `SpMV` benchmark (`100K` and `250K`) fixing Phase 6A timing anomaly
//! - **`GPU-Resident Jacobi-PCG`** (`f32` VRAM + outer `f64` refinement) vs **`CPU AMG`** on
//!   `100,000` (`400x250`) and `250,000` (`500x500`) cells: separated `matrix_upload`, `rhs_upload`,
//!   `kernel`, `scalar_sync`, `readback`, `cpu_f64`, `total`, `rel_res_f64 <= 1e-9`, `||x_gpu - x_cpu||_inf`
//! - **`GPU-Resident BiCGSTAB`** on a nonsymmetric advection-diffusion system (`rel_res_f64 <= 1e-9`)
//! - Safe VRAM budget guard (`<= 1 GiB`, never trusting driver `u64::MAX`)
//! - CLI (`ok-cfd run --backend auto --gpu-first --max-threads 2`) & MCP `run_solver` contract
//! - Desktop GUI binary (`ok-cfd-gui.exe --smoke-test`) check when built

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{json, Value};

#[cfg(feature = "gpu")]
fn median_f64(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let m = values.len() / 2;
    if values.len() % 2 == 1 {
        values[m]
    } else {
        0.5 * (values[m - 1] + values[m])
    }
}

#[test]
#[cfg(feature = "gpu")]
fn gpu_resident_pcg_vs_cpu_amg_100k_and_250k_and_bicgstab() {
    use std::time::Instant;

    use ok_linalg::gpu::{
        solve_pcg_resident_or_cpu_fallback, GpuContext, ResidentSolveConfig, SAFE_VRAM_BUDGET_BYTES,
    };
    use ok_linalg::{CsrMatrix, LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
    use ok_mesh::generate_rect_2d;

    if cfg!(debug_assertions) {
        println!(
            "Phase 6B GPU-Resident benchmark skipped in debug profile (executed in --release)."
        );
        return;
    }

    let ctx = match GpuContext::try_init() {
        Ok(c) => c,
        Err(err) => {
            println!("GPU_STATUS=BLOCKED ({err})");
            let mesh = generate_rect_2d(32, 32, 1.0, 1.0).expect("fallback mesh");
            let ni = mesh.n_internal_faces;
            let mut mat = LduMatrix::new(mesh.n_cells, ni);
            for f in 0..ni {
                let p = mesh.owner[f];
                let nb = mesh.neighbor[f];
                mat.diag[p] += 1.0;
                mat.diag[nb] += 1.0;
                mat.upper[f] -= 1.0;
                mat.lower[f] -= 1.0;
            }
            for c in 0..mesh.n_cells {
                mat.diag[c] += 0.05;
                mat.rhs[c] = 1.0;
            }
            let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);
            let mut x = vec![0.0_f64; mesh.n_cells];
            let rep = solve_pcg_resident_or_cpu_fallback(
                &csr,
                &mat.rhs,
                &mut x,
                ResidentSolveConfig::default(),
            );
            assert!(rep.converged);
            assert!(!rep.used_gpu);
            println!("GPU_RESIDENT_FALLBACK | {}", rep.backend_used);
            return;
        }
    };

    println!(
        "GPU_ADAPTER_6B | name=\"{}\" vendor=0x{:04x} type={} backend={} shader_f64={} driver_max_buf={} safe_vram_cap={}",
        ctx.info.name,
        ctx.info.vendor,
        ctx.info.device_type,
        ctx.info.backend,
        ctx.info.supports_shader_f64,
        ctx.info.max_buffer_size,
        ctx.info.safe_vram_budget_bytes
    );
    assert!(ctx.info.safe_vram_budget_bytes <= SAFE_VRAM_BUDGET_BYTES);

    // 0. Verify safe VRAM budget guard rejects absurdly tiny budget cleanly (no panic, no trusting u64::MAX)
    {
        let mesh = generate_rect_2d(16, 16, 1.0, 1.0).expect("tiny mesh");
        let ni = mesh.n_internal_faces;
        let mut mat = LduMatrix::new(mesh.n_cells, ni);
        for f in 0..ni {
            let p = mesh.owner[f];
            let nb = mesh.neighbor[f];
            mat.diag[p] += 1.0;
            mat.diag[nb] += 1.0;
            mat.upper[f] -= 1.0;
            mat.lower[f] -= 1.0;
        }
        for d in &mut mat.diag {
            *d += 0.1;
        }
        let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);
        let guard_err = ctx.create_resident(&csr, 1024, false);
        assert!(guard_err.is_err(), "VRAM cap guard must reject tiny budget");
        println!("VRAM_CAP_GUARD=PASS");
    }

    // 1. Warm-up (2 runs) + median of 5 runs: CSR SpMV & GPU-Resident Jacobi-PCG vs CPU AMG
    let cases = [(400_usize, 250_usize), (500_usize, 500_usize)];
    for (nx, ny) in cases {
        let mesh = generate_rect_2d(nx, ny, 2.0, 2.0).expect("bench mesh");
        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let mut mat = LduMatrix::new(nc, ni);
        for f in 0..ni {
            let p = mesh.owner[f];
            let nb = mesh.neighbor[f];
            mat.diag[p] += 1.0;
            mat.diag[nb] += 1.0;
            mat.upper[f] -= 1.0;
            mat.lower[f] -= 1.0;
        }
        for c in 0..nc {
            // Screened 2D Poisson SPD matrix matching Phase 6A IR formulation
            mat.diag[c] += 0.05;
            mat.rhs[c] = (c as f64 * 0.031).sin() + 0.5;
        }
        let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);

        // 1a. Warmed-up median-of-5 SpMV benchmark
        let x_f64: Vec<f64> = (0..nc).map(|i| (i as f64 * 0.017).sin()).collect();
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let mut y_cpu = vec![0.0_f64; nc];
        let mut y_gpu = vec![0.0_f32; nc];
        let reps = 50_usize;
        for _ in 0..2 {
            csr.matvec(&x_f64, &mut y_cpu);
        }
        let mut cpu_spmv_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..reps {
                csr.matvec(&x_f64, &mut y_cpu);
            }
            cpu_spmv_samples.push(t.elapsed().as_secs_f64() * 1000.0 / reps as f64);
        }
        let cpu_spmv_ms = median_f64(&mut cpu_spmv_samples);

        let gpu_spmv_mat = ctx.upload_csr(&csr, 0.8).expect("upload spmv");
        let spmv_med = ctx
            .spmv_benchmark_median(&gpu_spmv_mat, &x_f32, &mut y_gpu, reps, 2, 5)
            .expect("spmv median");
        let y_scale = y_cpu.iter().map(|v| v.abs()).fold(1e-30_f64, f64::max);
        let spmv_err = y_cpu
            .iter()
            .zip(y_gpu.iter())
            .map(|(a, b)| (f64::from(*b) - *a).abs() / y_scale)
            .fold(0.0_f64, f64::max);
        println!(
            "GPU_SPMV_6B_MED5 ({nx}x{ny}, N={nc}) | cpu_f64={cpu_spmv_ms:.3}ms | upload={:.3}ms kernel_per={:.3}ms readback={:.3}ms total_1shot={:.3}ms | kernel_speedup={:.2}x | max_rel_err={spmv_err:.3e}",
            spmv_med.upload_ms,
            spmv_med.kernel_per_ms,
            spmv_med.readback_ms,
            spmv_med.total_1shot_ms,
            cpu_spmv_ms / spmv_med.kernel_per_ms.max(1e-6)
        );
        assert!(spmv_err < 1e-5);

        // 1b. CPU f64 AMG-PCG reference (2 warm-ups, median of 5 solves)
        let mut ws = LinearSolverWorkspace::new(nc, &mesh.owner[..ni], &mesh.neighbor);
        let mut x_cpu = vec![0.0_f64; nc];
        let amg_params = SolveParams {
            precond: Preconditioner::Amg,
            rel_tol: 1e-10,
            abs_tol: 1e-15,
            max_iters: 200,
        };
        let mut amg_build_samples = Vec::with_capacity(5);
        let mut amg_solve_samples = Vec::with_capacity(5);
        let mut amg_iters = 0_usize;
        for _ in 0..2 {
            ws.build_amg(&mat, &mesh.owner[..ni], &mesh.neighbor);
            x_cpu.fill(0.0);
            let _ = ws.solve_pcg(
                &mat,
                &mesh.owner[..ni],
                &mesh.neighbor,
                &mut x_cpu,
                amg_params,
            );
        }
        for _ in 0..5 {
            let tb = Instant::now();
            ws.build_amg(&mat, &mesh.owner[..ni], &mesh.neighbor);
            amg_build_samples.push(tb.elapsed().as_secs_f64() * 1000.0);
            x_cpu.fill(0.0);
            let ts = Instant::now();
            let s = ws.solve_pcg(
                &mat,
                &mesh.owner[..ni],
                &mesh.neighbor,
                &mut x_cpu,
                amg_params,
            );
            amg_solve_samples.push(ts.elapsed().as_secs_f64() * 1000.0);
            assert!(s.converged, "CPU AMG failed on {nc}");
            amg_iters = s.iterations;
        }
        let cpu_amg_build_ms = median_f64(&mut amg_build_samples);
        let cpu_amg_solve_ms = median_f64(&mut amg_solve_samples);

        // 1c. GPU-Resident Jacobi-PCG (f32 VRAM + outer f64 refinement, 2 warm-ups, median of 5 solves)
        let mut resident = ctx
            .create_resident(&csr, SAFE_VRAM_BUDGET_BYTES, false)
            .expect("create resident pcg");
        let res_cfg = ResidentSolveConfig {
            rel_tol: 1e-9,
            max_outer: 10,
            inner_rel_tol: 1e-4,
            max_inner_iters: 1024,
            chunk_size: 24,
            vram_budget_bytes: SAFE_VRAM_BUDGET_BYTES,
        };
        let mut x_gpu = vec![0.0_f64; nc];
        for _ in 0..2 {
            x_gpu.fill(0.0);
            let _ = resident
                .solve_pcg_resident(&csr, &mat.rhs, &mut x_gpu, res_cfg)
                .expect("warmup pcg");
        }
        let mut up_s = Vec::with_capacity(5);
        let mut kern_s = Vec::with_capacity(5);
        let mut sync_s = Vec::with_capacity(5);
        let mut rb_s = Vec::with_capacity(5);
        let mut cpu64_s = Vec::with_capacity(5);
        let mut tot_s = Vec::with_capacity(5);
        let mut last_rep = None;
        for _ in 0..5 {
            x_gpu.fill(0.0);
            let rep = resident
                .solve_pcg_resident(&csr, &mat.rhs, &mut x_gpu, res_cfg)
                .expect("resident pcg");
            up_s.push(rep.rhs_upload_ms);
            kern_s.push(rep.kernel_ms);
            sync_s.push(rep.scalar_sync_ms);
            rb_s.push(rep.readback_ms);
            cpu64_s.push(rep.cpu_f64_ms);
            tot_s.push(rep.total_ms);
            last_rep = Some(rep);
        }
        let rep = last_rep.expect("rep");
        let sol_diff_inf = x_gpu
            .iter()
            .zip(x_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let med_tot = median_f64(&mut tot_s);
        let med_up = median_f64(&mut up_s);
        let med_kern = median_f64(&mut kern_s);
        let med_sync = median_f64(&mut sync_s);
        let med_rb = median_f64(&mut rb_s);
        let med_cpu64 = median_f64(&mut cpu64_s);

        println!(
            "GPU_RESIDENT_PCG_MED5 ({nx}x{ny}, N={nc}) | vram={:.2}MiB mat_upload={:.3}ms | outer={} inner={} rel_res_f64={:.3e} conv={} | rhs_up={med_up:.3}ms kern={med_kern:.3}ms sync={med_sync:.3}ms rb={med_rb:.3}ms cpu_f64={med_cpu64:.3}ms total={med_tot:.3}ms | CPU_AMG: build={cpu_amg_build_ms:.3}ms solve={cpu_amg_solve_ms:.3}ms (it={amg_iters}) | speedup_vs_amg_solve={:.2}x | speedup_vs_amg_total={:.2}x | ||x_gpu-x_cpu||_inf={sol_diff_inf:.3e}",
            rep.estimated_vram_bytes as f64 / (1024.0 * 1024.0),
            rep.matrix_upload_ms,
            rep.outer_iters,
            rep.inner_iters_total,
            rep.final_rel_res_f64,
            rep.converged,
            cpu_amg_solve_ms / med_tot.max(1e-6),
            (cpu_amg_build_ms + cpu_amg_solve_ms) / (rep.matrix_upload_ms + med_tot).max(1e-6),
        );
        assert!(rep.used_gpu);
        assert!(rep.converged, "GPU-Resident PCG failed to converge on {nc}");
        assert!(rep.final_rel_res_f64 <= 1e-9);
        assert!(
            sol_diff_inf < 1e-6,
            "solution mismatch {sol_diff_inf:.3e} on {nc}"
        );
    }

    // 2. GPU-Resident BiCGSTAB on nonsymmetric advection-diffusion matrix (128x128 = 16,384)
    {
        let mesh = generate_rect_2d(128, 128, 1.0, 1.0).expect("bicg mesh");
        let nc = mesh.n_cells;
        let ni = mesh.n_internal_faces;
        let mut mat = LduMatrix::new(nc, ni);
        for f in 0..ni {
            let p = mesh.owner[f];
            let nb = mesh.neighbor[f];
            // Nonsymmetric upwind-like advection + diffusion
            mat.diag[p] += 1.0 + 0.15;
            mat.diag[nb] += 1.0;
            mat.upper[f] -= 1.0;
            mat.lower[f] -= 1.15;
        }
        for c in 0..nc {
            mat.diag[c] += 0.25;
            mat.rhs[c] = (c as f64 * 0.041).cos() + 1.0;
        }
        let csr = CsrMatrix::from_ldu(&mat, &mesh.owner[..ni], &mesh.neighbor);
        let mut ws = LinearSolverWorkspace::new(nc, &mesh.owner[..ni], &mesh.neighbor);
        let mut x_cpu = vec![0.0_f64; nc];
        let cpu_s = ws.solve_bicgstab(
            &mat,
            &mesh.owner[..ni],
            &mesh.neighbor,
            &mut x_cpu,
            SolveParams {
                precond: Preconditioner::Jacobi,
                rel_tol: 1e-11,
                abs_tol: 1e-15,
                max_iters: 500,
            },
        );
        assert!(cpu_s.converged);

        let mut resident = ctx
            .create_resident(&csr, SAFE_VRAM_BUDGET_BYTES, true)
            .expect("create resident bicgstab");
        let mut x_gpu = vec![0.0_f64; nc];
        let rep = resident
            .solve_bicgstab_resident(
                &csr,
                &mat.rhs,
                &mut x_gpu,
                ResidentSolveConfig {
                    rel_tol: 1e-9,
                    max_outer: 10,
                    inner_rel_tol: 1e-4,
                    max_inner_iters: 512,
                    chunk_size: 16,
                    vram_budget_bytes: SAFE_VRAM_BUDGET_BYTES,
                },
            )
            .expect("resident bicgstab");
        let diff_inf = x_gpu
            .iter()
            .zip(x_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "GPU_RESIDENT_BICGSTAB (128x128, N={nc}) | outer={} inner={} rel_res_f64={:.3e} conv={} | kern={:.3}ms rb={:.3}ms total={:.3}ms | ||x_gpu-x_cpu||_inf={diff_inf:.3e}",
            rep.outer_iters,
            rep.inner_iters_total,
            rep.final_rel_res_f64,
            rep.converged,
            rep.kernel_ms,
            rep.readback_ms,
            rep.total_ms
        );
        assert!(rep.converged && rep.final_rel_res_f64 <= 1e-9);
        assert!(diff_inf < 1e-6);
    }
}

#[test]
fn cli_gpu_first_and_max_threads_and_mcp_contract() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let case_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/cases/poiseuille_2d.json");
    let out_vtu =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/phase6b_cli_gpu_first.vtu");

    let out = Command::new(bin)
        .args([
            "run",
            case_path.to_str().expect("case utf8"),
            "--out",
            out_vtu.to_str().expect("out utf8"),
            "--backend",
            "auto",
            "--gpu-first",
            "--max-threads",
            "2",
        ])
        .output()
        .expect("execute ok-cfd run --gpu-first");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    println!("CLI_GPU_FIRST_STDOUT:\n{stdout}");
    assert!(out.status.success(), "ok-cfd run failed: {stderr}");
    assert!(
        stdout.contains("[threads] rayon max_threads=2"),
        "missing max_threads=2 log: {stdout}"
    );
    assert!(
        stdout.contains("[backend]"),
        "missing honest [backend] log: {stdout}"
    );
    assert!(
        stdout.contains("CPU (f64, Amg) — auto/gpu-first threshold"),
        "expected smart CPU AMG threshold routing for 640-cell poiseuille: {stdout}"
    );

    let mass_line = stdout
        .lines()
        .find(|l| l.starts_with("mass_imbalance:"))
        .expect("mass_imbalance line");
    let mass_val: f64 = mass_line
        .split(':')
        .nth(1)
        .expect("mass val")
        .trim()
        .parse()
        .expect("parse mass");
    assert!(mass_val < 1e-8, "mass_imbalance too high: {mass_val:e}");
    assert!(out_vtu.exists(), "VTU output missing");
    let _ = std::fs::remove_file(&out_vtu);

    // MCP run_solver with backend/gpu_first/max_threads
    let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut child = Command::new(bin)
        .args(["mcp", "--workspace-root", ws_root.to_str().expect("root")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn ok-cfd mcp");

    let mut stdin = child.stdin.take().expect("mcp stdin");
    let mut stdout_r = BufReader::new(child.stdout.take().expect("mcp stdout"));
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "run_solver",
            "arguments": {
                "case": "poiseuille",
                "n": 10,
                "backend": "auto",
                "gpu_first": true,
                "max_threads": 2
            }
        }
    });
    writeln!(stdin, "{req}").expect("write mcp req");
    stdin.flush().expect("flush mcp req");
    drop(stdin);

    let mut line = String::new();
    stdout_r.read_line(&mut line).expect("read mcp resp");
    let _ = child.wait();
    let resp: Value = serde_json::from_str(&line).expect("parse mcp json");
    let text = resp["result"]["content"][0]["text"]
        .as_str()
        .expect("mcp content text");
    let payload: Value = serde_json::from_str(text).expect("parse payload");
    println!("MCP_GPU_FIRST_PAYLOAD={payload}");
    assert_eq!(payload["max_threads"], 2);
    assert!(payload["backend_used"].as_str().is_some());
    assert_eq!(payload["converged"], true);
    let mcp_mass = payload["mass_imbalance"].as_f64().expect("mcp mass");
    assert!(mcp_mass < 1e-8, "mcp mass_imbalance too high: {mcp_mass:e}");
}

#[test]
fn gui_smoke_test_if_built() {
    let gui_rel =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/ok-cfd-gui.exe");
    let gui_dbg =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/debug/ok-cfd-gui.exe");
    let gui_bin = if gui_rel.exists() {
        gui_rel
    } else if gui_dbg.exists() {
        gui_dbg
    } else {
        println!("GUI_SMOKE_SKIPPED=not_built_yet");
        return;
    };

    let out = Command::new(&gui_bin)
        .arg("--smoke-test")
        .output()
        .expect("run ok-cfd-gui --smoke-test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    println!("GUI_SMOKE_OUTPUT:\n{stdout}");
    assert!(
        out.status.success(),
        "ok-cfd-gui --smoke-test failed: {stderr}"
    );
    assert!(stdout.contains("GUI_SMOKE_I18N=PASS"));
    assert!(stdout.contains("GUI_SMOKE_SOLVE=PASS"));
    assert!(stdout.contains("GUI_SMOKE=PASS"));
}
