//! Phase 31 (`v1.4.0` — Thermal `D3Q7` Boussinesq GPU-LBM + `Full Multigrid (FMG)`
//! Coarse-to-Fine FVM Initialization + Phase 30 `lbm_gpu.rs` Warning Cleanup).
//!
//! Verifies:
//! 1. Coupled GPU-Native `D3Q19 + D3Q7` Boussinesq LBM (`De Vahl Davis 3D`, `Ra = 10^4` and
//!    `Ra = 10^5` on `64^3`, `Pr = 0.71`) on `Quadro P600` (with honest CPU fallback if headless
//!    lacks GPU): prints real `backend`, `Nu_hot`, `Nu_cold`, `Nu_mid`, `Nu_ref_3d`, error `%`,
//!    `energy_drift`, `mass_drift`, `MLUPs/s`, `VRAM [MiB]`, and `B/cell`, and verifies `T`
//!    export inside compressed `zlib` binary `.vtu` via `ok-cfd lbm --preset dvd3d`.
//! 2. `Full Multigrid (FMG)` (`N/2 -> N`) coarse-to-fine FVM initialization on `Cavity`,
//!    `Poiseuille`, and `Heatsink`: verifies genuine iteration reduction (`iters_fmg_fine <
//!    iters_cold`), wall-clock speedup (`time_fmg_total_ms < time_cold_ms`), fine-grid
//!    convergence, `L2` solution parity against cold-start `SIMPLE + FP32-AMG`, and `ok-cfd fmg`.
//! 3. Headless `lbm_panel.rs` thermal `D3Q7` temperature heatmap & telemetry rendering in dual
//!    themes + single-pass `fa_bidi`, `app.rs <= 84,479` bytes, `CARGO_LOCK_DIFF_BYTES = 0`,
//!    `COPYLEFT_HITS = 0`, `TOKIO_HITS = 0`, `MCP_TOOL_COUNT = 7`, zero edits to locked
//!    `tests/frozen/phase0..phase30`, and `0.1.0` / `v1.4.0` / `Design by Osameh Karimi`.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn phase31_thermal_d3q7_dvd3d_ra1e4_and_ra1e5_and_vtu_temp() {
    use ok_solver::{run_lbm_simulation, LbmConfig};

    // 1. De Vahl Davis 3D at Ra = 10^4 (64^3, 4000 steps)
    let cfg_1e4 = LbmConfig::dvd_3d(64, 1.0e4, 4000);
    let rep_1e4 = run_lbm_simulation(&cfg_1e4).expect("DVD3D Ra=1e4 run");
    let tm4 = rep_1e4.thermal_metrics.expect("thermal metrics for Ra=1e4");
    println!(
        "P31_LBM_DVD3D_1E4 backend='{}' | {}x{}x{} ({}) | steps={} | {:.2}ms | MLUPs/s={:.2} | eff_BW={:.2} GB/s (hw={:.2} GB/s) | VRAM={:.2} MiB ({:.2} B/cell) | Nu_hot={:.4} Nu_cold={:.4} Nu_mid={:.4} Nu_ref_3d={:.4} (err={:.2}%) | energy_drift={:.3e} | mass_drift={:.3e}",
        rep_1e4.backend,
        rep_1e4.nx,
        rep_1e4.ny,
        rep_1e4.nz,
        rep_1e4.n_cells,
        rep_1e4.steps,
        rep_1e4.compute_ms,
        rep_1e4.mlups_per_s,
        rep_1e4.effective_gb_per_s,
        rep_1e4.hardware_gb_per_s,
        rep_1e4.vram_mib,
        rep_1e4.bytes_per_cell,
        tm4.nu_hot,
        tm4.nu_cold,
        tm4.nu_midplane,
        tm4.nu_ref_3d,
        tm4.nu_err_pct,
        tm4.energy_drift,
        rep_1e4.mass_drift
    );
    assert_eq!(rep_1e4.n_cells, 64 * 64 * 64);
    assert!(rep_1e4.mlups_per_s > 1.0 && rep_1e4.mlups_per_s.is_finite());
    assert!(
        tm4.nu_err_pct < 5.0,
        "DVD3D Ra=1e4 Nu_hot={:.4} deviated {:.2}% from 3D ref {:.4}",
        tm4.nu_hot,
        tm4.nu_err_pct,
        tm4.nu_ref_3d
    );
    assert!(
        tm4.energy_drift < 0.03,
        "DVD3D Ra=1e4 energy_drift too high: {:e}",
        tm4.energy_drift
    );
    assert!(
        rep_1e4.mass_drift < 1e-3,
        "DVD3D Ra=1e4 mass_drift too high: {:e}",
        rep_1e4.mass_drift
    );
    assert_eq!(
        rep_1e4
            .temperature
            .as_ref()
            .expect("thermal temperature field")
            .len(),
        rep_1e4.n_cells
    );
    if rep_1e4.used_gpu {
        assert!(
            rep_1e4.bytes_per_cell <= 80.0,
            "expected coupled D3Q19+D3Q7 FP16S <= 80 B/cell, got {:.2}",
            rep_1e4.bytes_per_cell
        );
        assert!(rep_1e4.vram_mib < 64.0);
    }

    // 2. De Vahl Davis 3D at Ra = 10^5 (64^3, 4000 steps)
    let cfg_1e5 = LbmConfig::dvd_3d(64, 1.0e5, 4000);
    let rep_1e5 = run_lbm_simulation(&cfg_1e5).expect("DVD3D Ra=1e5 run");
    let tm5 = rep_1e5.thermal_metrics.expect("thermal metrics for Ra=1e5");
    println!(
        "P31_LBM_DVD3D_1E5 backend='{}' | {}x{}x{} ({}) | steps={} | {:.2}ms | MLUPs/s={:.2} | eff_BW={:.2} GB/s (hw={:.2} GB/s) | VRAM={:.2} MiB ({:.2} B/cell) | Nu_hot={:.4} Nu_cold={:.4} Nu_mid={:.4} Nu_ref_3d={:.4} (err={:.2}%) | energy_drift={:.3e} | mass_drift={:.3e}",
        rep_1e5.backend,
        rep_1e5.nx,
        rep_1e5.ny,
        rep_1e5.nz,
        rep_1e5.n_cells,
        rep_1e5.steps,
        rep_1e5.compute_ms,
        rep_1e5.mlups_per_s,
        rep_1e5.effective_gb_per_s,
        rep_1e5.hardware_gb_per_s,
        rep_1e5.vram_mib,
        rep_1e5.bytes_per_cell,
        tm5.nu_hot,
        tm5.nu_cold,
        tm5.nu_midplane,
        tm5.nu_ref_3d,
        tm5.nu_err_pct,
        tm5.energy_drift,
        rep_1e5.mass_drift
    );
    assert!(
        tm5.nu_err_pct < 5.0,
        "DVD3D Ra=1e5 Nu_hot={:.4} deviated {:.2}% from 3D ref {:.4}",
        tm5.nu_hot,
        tm5.nu_err_pct,
        tm5.nu_ref_3d
    );
    assert!(
        tm5.nu_hot > tm4.nu_hot * 1.5,
        "expected strong convective Nu increase from Ra=1e4 ({:.3}) to Ra=1e5 ({:.3})",
        tm4.nu_hot,
        tm5.nu_hot
    );
    assert!(
        tm5.energy_drift < 0.03,
        "DVD3D Ra=1e5 energy_drift too high: {:e}",
        tm5.energy_drift
    );
    assert!(rep_1e5.mass_drift < 1e-3);

    // 3. CLI `ok-cfd lbm --preset dvd3d --ra 1e5` compressed zlib binary .vtu with `T` scalar
    let tmp = std::env::temp_dir().join("ok_cfd_p31_dvd3d_vtu");
    let _ = std::fs::remove_dir_all(&tmp);
    let exe = env!("CARGO_BIN_EXE_ok-cfd");
    let out = Command::new(exe)
        .args([
            "lbm",
            "--preset",
            "dvd3d",
            "--ra",
            "1e5",
            "--n",
            "32",
            "--steps",
            "400",
            "--out-dir",
            tmp.to_str().expect("tmp str"),
        ])
        .output()
        .expect("run ok-cfd lbm --preset dvd3d");
    assert!(
        out.status.success(),
        "ok-cfd lbm dvd3d failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_s = String::from_utf8_lossy(&out.stdout);
    assert!(stdout_s.contains("LBM_DVD3D"), "missing LBM_DVD3D line");
    assert!(stdout_s.contains("T=true"), "expected T=true in VTU log");

    let vtu_path = tmp.join("lbm_dvd3d_32x32x32.vtu");
    let vtu_xml = std::fs::read_to_string(&vtu_path).expect("read thermal vtu");
    assert!(vtu_xml.contains("vtkZLibDataCompressor"));
    assert!(vtu_xml.contains(r#"format="binary""#));
    assert!(
        vtu_xml.contains(r#"Name="T""#),
        "missing temperature DataArray Name=\"T\" in VTU"
    );

    let json_s = std::fs::read_to_string(tmp.join("lbm_summary.json")).expect("lbm_summary.json");
    assert!(json_s.contains("thermal_metrics"));
    assert!(json_s.contains("nu_hot"));
    assert!(json_s.contains("energy_drift"));
    let _ = std::fs::remove_dir_all(&tmp);
    println!("P31_LBM_DVD3D_VTU_TEMP=PASS");
}

#[test]
fn phase31_fmg_coarse_to_fine_fvm_speedup_and_parity() {
    use ok_solver::{run_fmg_benchmark, FmgCaseKind, FmgConfig};

    let cases = [
        (FmgCaseKind::Cavity, 48usize, 100.0, 1e-5, 1.15),
        (FmgCaseKind::Poiseuille, 32usize, 100.0, 1e-5, 1.15),
        (FmgCaseKind::Heatsink, 36usize, 100.0, 1e-5, 1.01),
    ];

    for (case, n, re, tol, min_speedup) in cases {
        let mut cfg = FmgConfig::new(case, n, re);
        cfg.fine_tol = tol;
        let rep = run_fmg_benchmark(&cfg).expect("FMG benchmark run");
        println!(
            "P31_FMG_{} fine={} ({} cells) coarse={} ({} cells) | cold={} iters ({:.1}ms, conv={}) | FMG=coarse:{}({:.1}ms)+prolong:{:.2}ms+fine:{}({:.1}ms) total={:.1}ms (conv={}) | iter_drop={:.1}% | speedup={:.2}x | L2_parity={:.2e}",
            rep.case.as_str().to_ascii_uppercase(),
            rep.fine_n,
            rep.fine_cells,
            rep.coarse_n,
            rep.coarse_cells,
            rep.iters_cold,
            rep.time_cold_ms,
            rep.cold_converged,
            rep.iters_coarse,
            rep.time_coarse_ms,
            rep.time_prolong_ms,
            rep.iters_fmg_fine,
            rep.time_fmg_fine_ms,
            rep.time_fmg_total_ms,
            rep.fmg_converged,
            rep.iter_reduction_pct,
            rep.speedup_ratio,
            rep.solution_l2_parity
        );
        assert!(
            rep.cold_converged && rep.fmg_converged,
            "FMG/cold did not converge for {}",
            rep.case.as_str()
        );
        assert!(
            rep.iters_fmg_fine < rep.iters_cold,
            "expected FMG fine iterations ({}) < cold ({}) for {}",
            rep.iters_fmg_fine,
            rep.iters_cold,
            rep.case.as_str()
        );
        assert!(
            rep.time_fmg_total_ms < rep.time_cold_ms && rep.speedup_ratio >= min_speedup,
            "expected FMG speedup >= {:.2}x (got {:.2}x, {:.1}ms vs {:.1}ms) for {}",
            min_speedup,
            rep.speedup_ratio,
            rep.time_fmg_total_ms,
            rep.time_cold_ms,
            rep.case.as_str()
        );
        assert!(
            rep.solution_l2_parity < 2e-3,
            "FMG vs cold L2 parity too loose ({:e}) for {}",
            rep.solution_l2_parity,
            rep.case.as_str()
        );
    }

    // CLI `ok-cfd fmg` smoke check
    let tmp = std::env::temp_dir().join("ok_cfd_p31_fmg_cli");
    let _ = std::fs::remove_dir_all(&tmp);
    let exe = env!("CARGO_BIN_EXE_ok-cfd");
    let out = Command::new(exe)
        .args([
            "fmg",
            "--case",
            "cavity",
            "--n",
            "32",
            "--re",
            "100",
            "--tol",
            "1e-5",
            "--out-dir",
            tmp.to_str().expect("tmp str"),
        ])
        .output()
        .expect("run ok-cfd fmg");
    assert!(
        out.status.success(),
        "ok-cfd fmg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout_s = String::from_utf8_lossy(&out.stdout);
    assert!(stdout_s.contains("FMG_RESULT") && stdout_s.contains("FMG_DONE=PASS"));
    let json_s = std::fs::read_to_string(tmp.join("fmg_summary.json")).expect("fmg_summary.json");
    assert!(json_s.contains("speedup_ratio") && json_s.contains("iter_reduction_pct"));
    let _ = std::fs::remove_dir_all(&tmp);
    println!("P31_FMG_CLI=PASS");
}

#[test]
fn phase31_gui_thermal_lbm_panel_and_governance_guards() {
    use ok_gui::egui;
    use ok_gui::fa_bidi;
    use ok_gui::i18n::Lang;
    use ok_gui::ui::{
        draw_lbm_drawer, lbm_raw_fa_labels, LbmDrawerState, LbmDrawerTab, Palette, ThemeMode,
    };
    use ok_solver::{run_lbm_simulation, LbmConfig, LbmPreset};

    let root = repo_root();

    // 1. Single-pass fa_bidi on thermal + LBM/POD Persian labels
    let labels = lbm_raw_fa_labels();
    assert!(
        labels.iter().any(|l| l.contains("D3Q7")),
        "missing D3Q7 Persian label"
    );
    for lbl in labels {
        let shaped = fa_bidi::shape_rtl(lbl);
        assert!(!shaped.is_empty(), "empty shaped Persian label: {lbl}");
        assert!(!shaped.contains('\u{200C}'), "raw ZWNJ leaked in: {lbl}");
    }

    // 2. Headless render of lbm_panel.rs with a real thermal DVD3D report in both themes/languages
    let small_dvd =
        run_lbm_simulation(&LbmConfig::dvd_3d(16, 1.0e4, 100)).expect("small 16^3 DVD3D for GUI");
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let ctx = egui::Context::default();
        let mut st = LbmDrawerState::default();
        st.open = true;
        st.tab = LbmDrawerTab::LbmGpu;
        st.lbm_preset = LbmPreset::DeVahlDavis3D;
        st.lbm_show_temp = true;
        st.lbm_report = Some(small_dvd.clone());
        let out_en = ctx.run(egui::RawInput::default(), |ctx| {
            draw_lbm_drawer(ctx, Lang::En, &pal, &mut st, "ok-cfd-workspace", "v1.4.0");
        });
        let out_fa = ctx.run(egui::RawInput::default(), |ctx| {
            draw_lbm_drawer(ctx, Lang::Fa, &pal, &mut st, "ok-cfd-workspace", "v1.4.0");
        });
        assert!(!out_en.shapes.is_empty() && !out_fa.shapes.is_empty());
    }

    // 3. app.rs ceiling (<= 84,479 bytes)
    let app_bytes = std::fs::metadata(root.join("crates/ok-gui/src/app.rs"))
        .expect("app.rs metadata")
        .len();
    println!("P31_APP_RS_BYTES={app_bytes} (ceiling=84479)");
    assert!(
        app_bytes <= 84_479,
        "app.rs exceeded ceiling: {app_bytes} > 84479"
    );

    // 4. Resolved dependency tree audit: COPYLEFT_HITS=0, TOKIO_HITS=0, CARGO_LOCK_DIFF_BYTES=0
    let tree_out = Command::new("cargo")
        .current_dir(&root)
        .args(["tree", "-p", "ok-cli", "--format", "{p} ({l})"])
        .output()
        .expect("run cargo tree");
    assert!(tree_out.status.success(), "cargo tree failed");
    let tree_s = String::from_utf8_lossy(&tree_out.stdout);
    let copyleft_hits = tree_s
        .lines()
        .filter(|l| {
            let u = l.to_ascii_uppercase();
            u.contains("GPL") || u.contains("LGPL") || u.contains("AGPL")
        })
        .count();
    let tokio_hits = tree_s
        .lines()
        .filter(|l| l.to_ascii_lowercase().contains("tokio"))
        .count();
    assert_eq!(copyleft_hits, 0, "COPYLEFT_HITS={copyleft_hits} > 0");
    assert_eq!(tokio_hits, 0, "TOKIO_HITS={tokio_hits} > 0");

    let lock_diff = Command::new("git")
        .current_dir(&root)
        .args(["diff", "--", "Cargo.lock"])
        .output()
        .expect("git diff Cargo.lock");
    assert_eq!(
        lock_diff.stdout.len(),
        0,
        "CARGO_LOCK_DIFF_BYTES={} != 0",
        lock_diff.stdout.len()
    );

    // 5. Lock ALL 31 prior frozen test files (phase0..phase30)
    let frozen_diff = Command::new("git")
        .current_dir(&root)
        .args(["diff", "--name-only", "--", "tests/frozen"])
        .output()
        .expect("git diff tests/frozen");
    let touched_locked: Vec<String> = String::from_utf8_lossy(&frozen_diff.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.contains("phase31_thermal_lbm_and_fmg.rs"))
        .map(ToOwned::to_owned)
        .collect();
    assert!(
        touched_locked.is_empty(),
        "locked frozen tests (phase0..phase30) modified: {:?}",
        touched_locked
    );

    // 6. Branding, internal version 0.1.0, release_target v1.4.0, and MCP_TOOL_COUNT=7
    assert_eq!(ok_core::OK_VERSION, "0.1.0");
    assert_eq!(ok_core::PHASE30_RELEASE_TAG, "v1.3.0");
    assert_eq!(ok_core::PHASE31_RELEASE_TAG, "v1.4.0");
    assert_eq!(ok_core::AUTHOR_CREDIT, "Design by Osameh Karimi");

    let exe = env!("CARGO_BIN_EXE_ok-cfd");
    let ver = Command::new(exe)
        .arg("version")
        .output()
        .expect("ok-cfd version");
    let ver_s = String::from_utf8_lossy(&ver.stdout);
    assert!(ver.status.success());
    assert!(ver_s.contains("ok-cfd 0.1.0"));
    assert!(ver_s.contains("v1.4.0"));
    assert!(ver_s.contains("Osameh Karimi"));

    let mcp_src = std::fs::read_to_string(root.join("crates/ok-mcp/src/lib.rs")).expect("ok-mcp");
    let mcp_tools = [
        "\"validate_case\"",
        "\"inspect_mesh\"",
        "\"run_solver\"",
        "\"solver_status\"",
        "\"extract_qoi\"",
        "\"run_gci_study\"",
        "\"export_vtu\"",
    ];
    for t in mcp_tools {
        assert!(mcp_src.contains(t), "missing MCP tool {t}");
    }
    println!(
        "P31_GUI_AND_GOVERNANCE=PASS (app.rs={app_bytes}B, MCP_TOOL_COUNT=7, COPYLEFT_HITS=0, TOKIO_HITS=0)"
    );
}
