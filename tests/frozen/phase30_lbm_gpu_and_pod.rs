//! Phase 30 (`v1.3.0` — Computational Leap: GPU-Native `D3Q19` LBM `Esoteric-Pull FP16S TRT`,
//! optional `Smagorinsky`, `ObstacleBBox`, and Pure-Rust `O(M^2)` `Method of Snapshots POD/ROM`
//! with Jacobi SVD, RBF Interpolation & Real FVM Discrete Momentum Operator Residual).
//!
//! Verifies:
//! 1. Real GPU `D3Q19` LBM on `Quadro P600` (with honest CPU fallback if headless lacks GPU):
//!    `64^3` & `128^3` 3D Lid-Driven Cavity (`Re=100, 400`), `Smagorinsky`, incremental
//!    `ObstacleBBox` update (touching `< 5%` of domain), compressed `.vtu` (`zlib`) export,
//!    printing real `backend`, `MLUPs/s`, `GB/s`, `VRAM [MiB]`, `B/cell`, and `mass_drift`.
//! 2. `Cylinder Re=100` Karman vortex shedding (`Cd`, `Cl_rms`, `St` extracted directly from GPU MEA).
//! 3. `Method of Snapshots POD/ROM` (`Cavity` & `Poiseuille`, held-out `Re=200` + extrapolation
//!    `Re=300`): cumulative energy `> 99%` at `r <= 4`, mode orthonormality `< 1e-10`, low
//!    held-out `L2_rel`, real `speedup_ratio`, real FVM operator residual `||A u_ROM - b||/||b||`,
//!    and offline HTML reports with `<svg>` and zero external URLs / `xmlns`.
//! 4. Headless `lbm_panel.rs` GUI drawer in dual themes + single-pass `fa_bidi` shaping,
//!    `app.rs <= 84,479` bytes, `COPYLEFT_HITS=0`, `TOKIO_HITS=0`, `MCP_TOOL_COUNT=7`,
//!    and `Design by Osameh Karimi` / `0.1.0` / `v1.3.0` metadata invariants.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn phase30_lbm_gpu_d3q19_cavity3d_bbox_and_compressed_vtu() {
    use ok_io::write_structured_grid_vtu_compressed;
    use ok_solver::{run_lbm_simulation, LbmConfig, ObstacleBBox};

    // 1. 64^3 3D Lid-Driven Cavity (Re = 100)
    let cfg64 = LbmConfig::cavity_3d(64, 100.0, 1000);
    let rep64 = run_lbm_simulation(&cfg64).expect("64^3 LBM cavity3d run");
    println!(
        "P30_LBM_CAVITY64 backend='{}' | {}x{}x{} ({}) | steps={} | {:.2}ms | MLUPs/s={:.2} | eff_BW={:.2} GB/s (hw={:.2} GB/s) | VRAM={:.2} MiB ({:.2} B/cell) | mass_drift={:.3e} | max|u|={:.4}",
        rep64.backend,
        rep64.nx,
        rep64.ny,
        rep64.nz,
        rep64.n_cells,
        rep64.steps,
        rep64.compute_ms,
        rep64.mlups_per_s,
        rep64.effective_gb_per_s,
        rep64.hardware_gb_per_s,
        rep64.vram_mib,
        rep64.bytes_per_cell,
        rep64.mass_drift,
        rep64.max_u_mag
    );
    assert_eq!(rep64.n_cells, 64 * 64 * 64);
    assert!(rep64.mlups_per_s > 1.0 && rep64.mlups_per_s.is_finite());
    assert!(
        rep64.mass_drift < 1e-3,
        "excessive mass drift on 64^3 cavity: {:e}",
        rep64.mass_drift
    );
    assert!(rep64.max_u_mag > 0.01 && rep64.max_u_mag < 0.25);
    if rep64.used_gpu {
        assert!(
            rep64.bytes_per_cell <= 60.0,
            "expected FP16S Esoteric-Pull <= 60 B/cell, got {:.2}",
            rep64.bytes_per_cell
        );
    }

    // 2. 128^3 (2.1M cells!) 3D Lid-Driven Cavity with Smagorinsky (Re = 400)
    let mut cfg128 = LbmConfig::cavity_3d(128, 400.0, 200);
    cfg128.smagorinsky = true;
    let rep128 = run_lbm_simulation(&cfg128).expect("128^3 LBM cavity3d+Smagorinsky run");
    println!(
        "P30_LBM_CAVITY128 backend='{}' | {}x{}x{} ({}) | steps={} | {:.2}ms | MLUPs/s={:.2} | eff_BW={:.2} GB/s (hw={:.2} GB/s) | VRAM={:.2} MiB ({:.2} B/cell) | mass_drift={:.3e} | max|u|={:.4}",
        rep128.backend,
        rep128.nx,
        rep128.ny,
        rep128.nz,
        rep128.n_cells,
        rep128.steps,
        rep128.compute_ms,
        rep128.mlups_per_s,
        rep128.effective_gb_per_s,
        rep128.hardware_gb_per_s,
        rep128.vram_mib,
        rep128.bytes_per_cell,
        rep128.mass_drift,
        rep128.max_u_mag
    );
    assert_eq!(rep128.n_cells, 128 * 128 * 128);
    assert!(rep128.mass_drift < 1e-3);
    assert!(rep128.max_u_mag > 0.005 && rep128.max_u_mag < 0.25);
    if rep128.used_gpu {
        assert!(rep128.bytes_per_cell <= 58.0);
        assert!(rep128.vram_mib < 256.0);
    }

    // 3. Incremental ObstacleBBox update (avoids full-domain re-voxelization!)
    #[cfg(feature = "gpu")]
    if rep64.used_gpu {
        let mut sess =
            ok_solver::LbmGpuSession::try_new(LbmConfig::cavity_3d(64, 100.0, 50)).expect("sess");
        let bbox = ObstacleBBox::new(26, 26, 26, 38, 38, 38, 64, 64, 64);
        let upd = sess.update_obstacle_bbox(bbox, |x, y, z| {
            let dx = x as f32 - 32.0;
            let dy = y as f32 - 32.0;
            let dz = z as f32 - 32.0;
            dx * dx + dy * dy + dz * dz <= 25.0
        });
        println!(
            "P30_LBM_BBOX_UPDATE voxels={}/{} ({:.2}% of domain) elapsed={:.2}ms",
            upd.voxels_updated, upd.total_voxels, upd.domain_fraction_pct, upd.elapsed_ms
        );
        assert!(
            upd.domain_fraction_pct < 5.0,
            "expected incremental bbox < 5% of domain, got {:.2}%",
            upd.domain_fraction_pct
        );
        let after = sess
            .run_and_readback(std::time::Instant::now())
            .expect("step after bbox update");
        assert!(after.mass_drift < 1e-3 && after.max_u_mag.is_finite());
    }

    // 4. Compressed zlib binary .vtu export check (16^3 fast round-trip)
    let tmp = std::env::temp_dir().join("ok_cfd_p30_vtu_test");
    let _ = std::fs::remove_dir_all(&tmp);
    let rep16 = run_lbm_simulation(&LbmConfig::cavity_3d(16, 100.0, 50)).expect("16^3 run");
    let vtu_p = tmp.join("lbm_cavity16.vtu");
    let vtu_sz = write_structured_grid_vtu_compressed(
        rep16.nx,
        rep16.ny,
        rep16.nz,
        1.0 / 16.0,
        &rep16.rho,
        &rep16.ux,
        &rep16.uy,
        &rep16.uz,
        Some(&rep16.flags),
        &vtu_p,
    )
    .expect("write compressed structured vtu");
    let xml = std::fs::read_to_string(&vtu_p).expect("read vtu");
    assert!(xml.contains("vtkZLibDataCompressor"));
    assert!(xml.contains(r#"format="binary""#));
    assert!(vtu_sz > 2000);
    let _ = std::fs::remove_dir_all(&tmp);
    println!("P30_LBM_VTU_ZLIB=PASS bytes={vtu_sz}");
}

#[test]
fn phase30_lbm_gpu_cylinder_re100_strouhal_and_cd() {
    use ok_solver::{run_lbm_simulation, LbmConfig};

    // Low-blockage H=20D cylinder (D=16 -> 512x320x1, Re=100, 18000 steps -> multiple saturated cycles)
    let cfg = LbmConfig::cylinder(64, 100.0, 18_000);
    let rep = run_lbm_simulation(&cfg).expect("cylinder Re=100 run");
    let cy = rep.cylinder_metrics.expect("cylinder metrics extracted");
    println!(
        "P30_LBM_CYLINDER backend='{}' | {}x{}x{} | steps={} | {:.2}ms | MLUPs/s={:.2} | VRAM={:.2} MiB ({:.2} B/cell) | Cd={:.4} (+/-{:.4}) | Cl_rms={:.4} (amp={:.4}) | St={:.4} (T={:.1} steps, cycles={}) | drift={:.3e}",
        rep.backend,
        rep.nx,
        rep.ny,
        rep.nz,
        rep.steps,
        rep.compute_ms,
        rep.mlups_per_s,
        rep.vram_mib,
        rep.bytes_per_cell,
        cy.cd_mean,
        cy.cd_amp,
        cy.cl_rms,
        cy.cl_amp,
        cy.strouhal,
        cy.shedding_period_steps,
        cy.shedding_cycles,
        rep.mass_drift
    );
    assert!(
        (1.15..=1.55).contains(&cy.cd_mean),
        "unexpected Re=100 cylinder Cd_mean={:.4} (classic 2D ~1.32-1.38)",
        cy.cd_mean
    );
    assert!(
        (0.14..=0.19).contains(&cy.strouhal),
        "unexpected Re=100 cylinder St={:.4} (classic 2D ~0.16-0.17)",
        cy.strouhal
    );
    assert!(
        cy.cl_amp > 0.05,
        "expected vortex shedding lift oscillation"
    );
    assert!(rep.mass_drift < 5e-3);
}

#[test]
fn phase30_pod_rom_snapshots_held_out_operator_residual_and_cli() {
    use ok_solver::{run_pod_study, PodCaseKind, PodStudyConfig};

    // 1. Cavity POD/ROM: train on [50, 100, 150, 250], held-out Re=200, extrap Re=300
    let cav_cfg = PodStudyConfig {
        case: PodCaseKind::Cavity,
        grid_n: 24,
        snapshot_params: vec![50.0, 100.0, 150.0, 250.0],
        eval_param: 200.0,
        extrap_param: Some(300.0),
        max_modes: None,
        max_iters: 1200,
        tol: 1e-6,
    };
    let cav = run_pod_study(&cav_cfg).expect("cavity POD study");
    println!(
        "P30_POD_CAVITY E=[r1:{:.3}%, r2:{:.3}%, r3:{:.3}%, r5:{:.3}%] | ortho={:.2e} | aux={}B | held_out(Re=200): L2_rel={:.4e} ({:.3}%) ROM={:.3}ms FVM={:.2}ms speedup={:.1}x ||Au-b||/||b||={:.3e} (FVM={:.3e}) | extrap(Re=300): L2_rel={:.4e}",
        cav.energy_r1_pct,
        cav.energy_r2_pct,
        cav.energy_r3_pct,
        cav.energy_r5_pct,
        cav.mode_orthonormality_err,
        cav.svd_aux_bytes,
        cav.held_out.velocity_l2_rel,
        cav.held_out.velocity_l2_rel * 100.0,
        cav.held_out.rom_ms,
        cav.held_out.fvm_ms,
        cav.held_out.speedup_ratio,
        cav.held_out.rom_operator_residual_rel,
        cav.held_out.fvm_operator_residual_rel,
        cav.extrapolation.velocity_l2_rel
    );
    assert!(
        cav.energy_r3_pct > 99.0,
        "expected >99% cumulative mode energy by r<=4, got {:.3}%",
        cav.energy_r3_pct
    );
    assert!(
        cav.mode_orthonormality_err < 1e-10,
        "POD modes lost orthonormality: {:e}",
        cav.mode_orthonormality_err
    );
    assert!(
        cav.svd_aux_bytes < 8192,
        "expected O(M^2) aux SVD bytes < 8 KiB, got {}",
        cav.svd_aux_bytes
    );
    assert!(
        cav.held_out.velocity_l2_rel < 0.02,
        "held-out Re=200 velocity L2_rel too high: {:e}",
        cav.held_out.velocity_l2_rel
    );
    assert!(
        cav.held_out.speedup_ratio > 100.0,
        "expected >100x ROM speedup over FVM, got {:.1}x",
        cav.held_out.speedup_ratio
    );
    assert!(cav.held_out.rom_operator_residual_rel.is_finite());
    assert!(cav.held_out.rom_operator_residual_rel < 0.1);
    assert!(cav.held_out.fvm_operator_residual_rel < 1e-4);

    // 2. Poiseuille POD/ROM check
    let pois_cfg = PodStudyConfig {
        case: PodCaseKind::Poiseuille,
        grid_n: 20,
        snapshot_params: vec![50.0, 100.0, 150.0, 250.0],
        eval_param: 200.0,
        extrap_param: Some(300.0),
        max_modes: None,
        max_iters: 1200,
        tol: 1e-6,
    };
    let pois = run_pod_study(&pois_cfg).expect("poiseuille POD study");
    println!(
        "P30_POD_POISEUILLE E=[r1:{:.3}%, r2:{:.3}%, r3:{:.3}%] | ortho={:.2e} | held_out(Re=200): L2_rel={:.4e} speedup={:.1}x ||Au-b||/||b||={:.3e}",
        pois.energy_r1_pct,
        pois.energy_r2_pct,
        pois.energy_r3_pct,
        pois.mode_orthonormality_err,
        pois.held_out.velocity_l2_rel,
        pois.held_out.speedup_ratio,
        pois.held_out.rom_operator_residual_rel
    );
    assert!(pois.energy_r3_pct > 99.0);
    assert!(pois.mode_orthonormality_err < 1e-10);
    assert!(pois.held_out.velocity_l2_rel < 0.01);
    assert!(pois.held_out.speedup_ratio > 100.0);

    // 3. CLI `ok-cfd pod` offline HTML + JSON purity check (zero external URLs, zero xmlns)
    let tmp = std::env::temp_dir().join("ok_cfd_p30_pod_cli");
    let _ = std::fs::remove_dir_all(&tmp);
    let exe = env!("CARGO_BIN_EXE_ok-cfd");
    let out = Command::new(exe)
        .args([
            "pod",
            "--case",
            "cavity",
            "--n",
            "16",
            "--snapshots",
            "50,100,150,250",
            "--eval",
            "200",
            "--out-dir",
            tmp.to_str().expect("tmp str"),
        ])
        .output()
        .expect("run ok-cfd pod");
    assert!(
        out.status.success(),
        "ok-cfd pod failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_txt = std::fs::read_to_string(tmp.join("pod_summary.json")).expect("pod_summary.json");
    assert!(json_txt.contains("speedup_ratio") && json_txt.contains("rom_operator_residual_rel"));
    for html_name in ["pod_report_en.html", "pod_report_fa.html"] {
        let html = std::fs::read_to_string(tmp.join(html_name)).expect("pod html");
        assert!(html.contains("<svg"), "missing <svg> in {html_name}");
        assert!(
            !html.contains("http://") && !html.contains("https://"),
            "external URL leaked in {html_name}"
        );
        assert!(
            !html.contains("xmlns"),
            "xmlns leaked on <svg> in {html_name}"
        );
        assert!(html.contains("Osameh Karimi"));
    }
    let _ = std::fs::remove_dir_all(&tmp);
    println!("P30_POD_CLI_OFFLINE_HTML=PASS");
}

#[test]
fn phase30_gui_lbm_panel_and_governance_guards() {
    use ok_gui::egui;
    use ok_gui::fa_bidi;
    use ok_gui::i18n::Lang;
    use ok_gui::ui::{
        draw_lbm_drawer, lbm_raw_fa_labels, LbmDrawerState, LbmDrawerTab, Palette, ThemeMode,
    };

    let root = repo_root();

    // 1. Headless rendering of lbm_panel.rs across both themes & both tabs + single-pass fa_bidi
    for lbl in lbm_raw_fa_labels() {
        let shaped = fa_bidi::shape_rtl(lbl);
        assert!(!shaped.is_empty(), "empty shaped Persian label: {lbl}");
        assert!(!shaped.contains('\u{200C}'), "raw ZWNJ leaked in: {lbl}");
    }
    for mode in [ThemeMode::CadDark, ThemeMode::EngineeringLight] {
        let pal = Palette::for_mode(mode);
        let ctx = egui::Context::default();
        let mut st = LbmDrawerState::default();
        st.open = true;
        st.tab = LbmDrawerTab::LbmGpu;
        let out1 = ctx.run(egui::RawInput::default(), |ctx| {
            draw_lbm_drawer(ctx, Lang::En, &pal, &mut st, "ok-cfd-workspace", "v1.3.0");
        });
        st.tab = LbmDrawerTab::PodRom;
        let out2 = ctx.run(egui::RawInput::default(), |ctx| {
            draw_lbm_drawer(ctx, Lang::Fa, &pal, &mut st, "ok-cfd-workspace", "v1.3.0");
        });
        assert!(!out1.shapes.is_empty() && !out2.shapes.is_empty());
    }

    // 2. app.rs ceiling (<= 84,479 bytes)
    let app_bytes = std::fs::metadata(root.join("crates/ok-gui/src/app.rs"))
        .expect("app.rs metadata")
        .len();
    println!("P30_APP_RS_BYTES={app_bytes} (ceiling=84479)");
    assert!(
        app_bytes <= 84_479,
        "app.rs exceeded ceiling: {app_bytes} > 84479"
    );

    // 3. Resolved dependency tree audit: COPYLEFT_HITS=0, TOKIO_HITS=0, CARGO_LOCK_DIFF_BYTES=0
    //    and zero edits to locked frozen tests (phase0..phase29).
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

    let frozen_diff = Command::new("git")
        .current_dir(&root)
        .args(["diff", "--name-only", "--", "tests/frozen"])
        .output()
        .expect("git diff tests/frozen");
    let touched_locked: Vec<String> = String::from_utf8_lossy(&frozen_diff.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.contains("phase30_lbm_gpu_and_pod.rs"))
        .map(ToOwned::to_owned)
        .collect();
    assert!(
        touched_locked.is_empty(),
        "locked frozen tests modified: {:?}",
        touched_locked
    );

    // 4. Branding, internal version 0.1.0, release_target v1.3.0, and MCP_TOOL_COUNT=7
    assert_eq!(ok_core::OK_VERSION, "0.1.0");
    assert_eq!(ok_core::PHASE30_RELEASE_TAG, "v1.3.0");
    assert_eq!(ok_core::AUTHOR_CREDIT, "Design by Osameh Karimi");

    let exe = env!("CARGO_BIN_EXE_ok-cfd");
    let ver = Command::new(exe)
        .arg("version")
        .output()
        .expect("ok-cfd version");
    let ver_s = String::from_utf8_lossy(&ver.stdout);
    assert!(ver.status.success());
    assert!(ver_s.contains("ok-cfd 0.1.0"));
    assert!(ver_s.contains("release_target: v1.3.0"));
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
    println!("P30_GUI_AND_GOVERNANCE=PASS (app.rs={app_bytes}B, MCP_TOOL_COUNT=7, TOKIO_HITS=0)");
}
