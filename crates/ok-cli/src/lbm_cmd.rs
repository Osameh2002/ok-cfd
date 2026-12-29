//! CLI subcommand `ok-cfd lbm` — GPU-Native `D3Q19` LBM (`Esoteric-Pull`, `FP16S`, `TRT`,
//! optional `Smagorinsky`) exporting final snapshot in zlib-compressed binary `.vtu` + JSON summary.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use ok_io::write_structured_grid_vtu_compressed;
use ok_solver::{run_lbm_simulation, LbmConfig, LbmPreset};
use serde_json::json;

#[allow(clippy::too_many_arguments)]
pub fn run_lbm_command(
    preset_raw: &str,
    n: usize,
    re_opt: Option<f64>,
    steps: usize,
    smagorinsky: bool,
    force_cpu: bool,
    skip_vtu: bool,
    out_dir: &Path,
) -> ExitCode {
    let preset = match LbmPreset::parse(preset_raw) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAILED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let re = re_opt.unwrap_or(100.0);
    let mut cfg = match preset {
        LbmPreset::Cavity3D => LbmConfig::cavity_3d(n, re, steps),
        LbmPreset::Cylinder => LbmConfig::cylinder(n, re, steps),
    };
    cfg.smagorinsky = smagorinsky;
    cfg.force_cpu = force_cpu;

    if let Err(e) = cfg.validate() {
        eprintln!("FAILED: {e}");
        return ExitCode::FAILURE;
    }

    println!(
        "LBM_START preset={} grid={}x{}x{} ({} cells) Re={:.1} steps={} tau={:.4} smagorinsky={}",
        cfg.preset.as_str(),
        cfg.nx,
        cfg.ny,
        cfg.nz,
        cfg.n_cells(),
        cfg.reynolds,
        cfg.steps,
        cfg.tau(),
        cfg.smagorinsky
    );

    let rep = match run_lbm_simulation(&cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("FAILED: LBM simulation error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        eprintln!("FAILED: could not create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }

    let vtu_path = out_dir.join(format!(
        "lbm_{}_{}x{}x{}.vtu",
        rep.preset.as_str(),
        rep.nx,
        rep.ny,
        rep.nz
    ));
    let vtu_bytes = if skip_vtu {
        0_u64
    } else {
        let dx = 1.0_f32 / (rep.ny.max(2) as f32);
        match write_structured_grid_vtu_compressed(
            rep.nx,
            rep.ny,
            rep.nz,
            dx,
            &rep.rho,
            &rep.ux,
            &rep.uy,
            &rep.uz,
            Some(&rep.flags),
            &vtu_path,
        ) {
            Ok(sz) => sz,
            Err(e) => {
                eprintln!("FAILED: could not write compressed VTU: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    if !rep.force_samples.is_empty() {
        let fcsv = out_dir.join("lbm_forces.csv");
        if let Ok(f) = File::create(&fcsv) {
            let mut w = BufWriter::new(f);
            let _ = writeln!(w, "step,fx,fy,cd,cl");
            for s in &rep.force_samples {
                let _ = writeln!(
                    w,
                    "{},{:.8e},{:.8e},{:.6},{:.6}",
                    s.step, s.fx, s.fy, s.cd, s.cl
                );
            }
        }
    }

    let summary_path = out_dir.join("lbm_summary.json");
    let summary = json!({
        "release_target": ok_core::PHASE30_RELEASE_TAG,
        "designed_by": ok_core::AUTHOR_CREDIT,
        "backend": rep.backend,
        "used_gpu": rep.used_gpu,
        "storage_scheme": rep.storage_scheme,
        "preset": rep.preset.as_str(),
        "grid": [rep.nx, rep.ny, rep.nz],
        "n_cells": rep.n_cells,
        "n_fluid_cells": rep.n_fluid_cells,
        "reynolds": rep.reynolds,
        "u_char": rep.u_char,
        "tau": rep.tau,
        "smagorinsky": rep.smagorinsky,
        "steps": rep.steps,
        "compute_ms": rep.compute_ms,
        "total_ms": rep.total_ms,
        "mlups_per_s": rep.mlups_per_s,
        "effective_gb_per_s": rep.effective_gb_per_s,
        "hardware_gb_per_s": rep.hardware_gb_per_s,
        "vram_bytes": rep.vram_bytes,
        "vram_mib": rep.vram_mib,
        "bytes_per_cell": rep.bytes_per_cell,
        "mass_drift": rep.mass_drift,
        "max_u_mag": rep.max_u_mag,
        "vtu_path": if skip_vtu { serde_json::Value::Null } else { json!(vtu_path.display().to_string()) },
        "vtu_bytes": vtu_bytes,
        "cavity_metrics": rep.cavity_metrics.as_ref().map(|c| json!({
            "u_center_min": c.u_center_min,
            "v_center_min": c.v_center_min,
            "v_center_max": c.v_center_max,
            "u_of_y": c.u_of_y,
            "v_of_x": c.v_of_x,
        })),
        "cylinder_metrics": rep.cylinder_metrics.as_ref().map(|c| json!({
            "cd_mean": c.cd_mean,
            "cd_amp": c.cd_amp,
            "cl_mean": c.cl_mean,
            "cl_rms": c.cl_rms,
            "cl_amp": c.cl_amp,
            "strouhal": c.strouhal,
            "shedding_period_steps": c.shedding_period_steps,
            "shedding_cycles": c.shedding_cycles,
        })),
    });
    if let Ok(pretty) = serde_json::to_string_pretty(&summary) {
        let _ = fs::write(&summary_path, pretty);
    }

    println!(
        "LBM_RESULT backend='{}' | grid={}x{}x{} ({}) | steps={} | compute={:.2}ms | MLUPs/s={:.2} | eff_BW={:.2} GB/s (hw={:.2} GB/s) | VRAM={:.2} MiB ({:.2} B/cell) | mass_drift={:.3e} | max|u|={:.4}",
        rep.backend,
        rep.nx,
        rep.ny,
        rep.nz,
        rep.n_cells,
        rep.steps,
        rep.compute_ms,
        rep.mlups_per_s,
        rep.effective_gb_per_s,
        rep.hardware_gb_per_s,
        rep.vram_mib,
        rep.bytes_per_cell,
        rep.mass_drift,
        rep.max_u_mag
    );
    if let Some(cm) = &rep.cavity_metrics {
        println!(
            "LBM_CAVITY3D u_min/U={:.4} v_min/U={:.4} v_max/U={:.4}",
            cm.u_center_min, cm.v_center_min, cm.v_center_max
        );
    }
    if let Some(cy) = &rep.cylinder_metrics {
        println!(
            "LBM_CYLINDER Cd_mean={:.4} (+/-{:.4}) | Cl_rms={:.4} (amp={:.4}) | St={:.4} (period={:.1} steps, cycles={})",
            cy.cd_mean, cy.cd_amp, cy.cl_rms, cy.cl_amp, cy.strouhal, cy.shedding_period_steps, cy.shedding_cycles
        );
    }
    if !skip_vtu {
        println!(
            "LBM_VTU: {} ({vtu_bytes} bytes, zlib binary)",
            vtu_path.display()
        );
    }
    println!("LBM_JSON: {}", summary_path.display());
    println!("LBM_DONE=PASS");
    ExitCode::SUCCESS
}
