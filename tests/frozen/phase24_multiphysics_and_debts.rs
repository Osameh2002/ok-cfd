//! Phase 24 (`v1.0.0-rc7`) regression contract:
//! 1. Passive scalar / species transport (`Pe = 1` & `Pe = 20`, bounded `0 <= C <= 1`, transient
//!    step stability, and 2D channel plume conservation `< 1e-6`).
//! 2. Porous media `Darcy-Forchheimer` (`C_F = 0` & `C_F > 0`, `< 0.5%` error vs exact `dp/L`,
//!    implicit stability at `K = 1e-6`, 2D baffle flow diversion, safe rejection of `K <= 0`).
//! 3. Rotating flows (`Taylor-Couette` seamless 360° `O-grid` `v_theta(r)` & torque balance;
//!    `MRF Solid-Body` centrifugal pressure `p(r) - p(r0) = 0.5*rho*Omega^2*(r^2 - r0^2)`).
//! 4. CLI `ok-cfd multiphysics` outputs (offline HTML `dir="rtl"`, `<svg>` without `xmlns`, zero
//!    `http://`/`https://`).
//! 5. Single-pass `fa_bidi` on new Persian labels (`انتقال گونه`, `محیط متخلخل`, `تراوایی`,
//!    `قاب چرخان`, `دیواره دوار`, `چندفیزیکی`) and `app.rs <= 94,466` bytes ceiling.

use std::path::PathBuf;
use std::process::Command;

use ok_gui::fa_bidi;
use ok_gui::ui::multiphysics_raw_fa_labels;
use ok_solver::{
    effective_species_gamma, mrf_body_force, solve_mrf_solid_body, solve_porous_channel_2d,
    solve_porous_darcy_verify, solve_species_1d, solve_species_2d, solve_taylor_couette_ogrid,
    step_species_1d_transient, PorousParams, DEFAULT_SC_T,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase24_species_transport_1d_2d_and_transient() {
    // 1. Pe = 1.0 (diffusion-dominated) and Pe = 20.0 (convection-dominated, strictly bounded)
    let r1 = solve_species_1d(1.0, 64).expect("species Pe=1");
    let r20 = solve_species_1d(20.0, 64).expect("species Pe=20");
    let r20_coarse = solve_species_1d(20.0, 16).expect("species Pe=20 coarse");
    println!(
        "P24_SPECIES_1D Pe=1  L2_rel={:.3}% bounded={} cons={:.2e}",
        r1.l2_rel_err * 100.0,
        r1.bounded_ok,
        r1.conservation_err
    );
    println!(
        "P24_SPECIES_1D Pe=20 L2_rel={:.3}% bounded={} cons={:.2e} (coarse16 bounded={})",
        r20.l2_rel_err * 100.0,
        r20.bounded_ok,
        r20.conservation_err,
        r20_coarse.bounded_ok
    );
    assert!(r1.bounded_ok && r20.bounded_ok && r20_coarse.bounded_ok);
    assert!(r1.l2_rel_err < 0.01, "Pe=1 L2_rel={}", r1.l2_rel_err);
    assert!(r20.l2_rel_err < 0.05, "Pe=20 L2_rel={}", r20.l2_rel_err);
    assert!(r1.conservation_err < 1e-10 && r20.conservation_err < 1e-10);

    // Turbulent diffusivity helper check
    let g_eff = effective_species_gamma(1.0, 1e-5, 0.07, DEFAULT_SC_T);
    assert!((g_eff - (1e-5 + 0.1)).abs() < 1e-12);

    // Transient implicit step stays bounded in [0, 1]
    let c0 = vec![0.0_f64; 32];
    let c1 = step_species_1d_transient(&c0, 20.0, 0.05).expect("transient step");
    assert!(c1
        .iter()
        .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert!(c1[31] > c1[0]);

    // 2. 2D channel species plume conservation
    let r2d = solve_species_2d(24, 14, 1e-3).expect("species 2d");
    println!(
        "P24_SPECIES_2D cells={} mass_err={:.3e} bounded={} conv={}",
        r2d.n_cells, r2d.conservation_err, r2d.bounded_ok, r2d.converged
    );
    assert!(r2d.bounded_ok, "2D species field exceeded [0, 1]");
    assert!(
        r2d.conservation_err < 1e-6,
        "2D species mass imbalance {}",
        r2d.conservation_err
    );
}

#[test]
fn phase24_porous_darcy_forchheimer_and_channel_baffle() {
    // Reject invalid K <= 0 or C_F < 0
    assert!(solve_porous_darcy_verify(
        PorousParams {
            permeability_k: 0.0,
            forchheimer_cf: 0.0,
        },
        1000.0,
        1e-3,
        1.0
    )
    .is_err());
    assert!(solve_porous_darcy_verify(
        PorousParams {
            permeability_k: -1e-6,
            forchheimer_cf: 0.0,
        },
        1000.0,
        1e-3,
        1.0
    )
    .is_err());
    assert!(solve_porous_darcy_verify(
        PorousParams {
            permeability_k: 1e-6,
            forchheimer_cf: -0.1,
        },
        1000.0,
        1e-3,
        1.0
    )
    .is_err());

    // Pure Darcy limit (C_F = 0, K = 1e-6)
    let darcy = solve_porous_darcy_verify(
        PorousParams {
            permeability_k: 1e-6,
            forchheimer_cf: 0.0,
        },
        1000.0,
        1e-3,
        1.0,
    )
    .expect("pure darcy");
    // Inertial Forchheimer regime (C_F = 0.55, K = 1e-6)
    let forch = solve_porous_darcy_verify(
        PorousParams {
            permeability_k: 1e-6,
            forchheimer_cf: 0.55,
        },
        1000.0,
        1e-3,
        1.0,
    )
    .expect("forchheimer");
    println!("P24_POROUS_DARCY: {}", darcy.summary_line);
    println!("P24_POROUS_FORCH: {}", forch.summary_line);
    assert!(darcy.l2_rel_err < 0.005);
    assert!(forch.l2_rel_err < 0.005);
    assert!(forch.pressure_drop.expect("dp") > darcy.pressure_drop.expect("dp"));

    // 2D porous baffle causes flow diversion and elevated pressure drop
    let ch = solve_porous_channel_2d(
        30,
        16,
        PorousParams {
            permeability_k: 1e-4,
            forchheimer_cf: 0.55,
        },
    )
    .expect("porous channel");
    println!("P24_POROUS_CHANNEL: {}", ch.summary_line);
    let dp_p = ch.pressure_drop.expect("dp_porous");
    let dp_c = ch.pressure_drop_ref.expect("dp_clear");
    let u_p = ch.mean_u_porous.expect("u_porous");
    let u_o = ch.mean_u_open.expect("u_open");
    assert!(
        dp_p > dp_c,
        "expected dP_porous ({dp_p}) > dP_clear ({dp_c})"
    );
    assert!(
        u_o > u_p,
        "expected flow diversion u_open ({u_o}) > u_porous ({u_p})"
    );
}

#[test]
fn phase24_taylor_couette_and_mrf_solid_body() {
    let tc = solve_taylor_couette_ogrid(16, 48, 2.0).expect("taylor-couette");
    println!("P24_TAYLOR_COUETTE: {}", tc.summary_line);
    assert!(
        tc.l2_rel_err < 0.05,
        "Taylor-Couette v_theta L2_rel={:.3}% exceeded 5%",
        tc.l2_rel_err * 100.0
    );
    let tq = tc.torque_imbalance.expect("torque imbalance");
    assert!(
        tq < 0.15,
        "Taylor-Couette torque imbalance {:.2}% too large",
        tq * 100.0
    );

    // MRF Coriolis sign sanity check: omega=[0,0,5], u_r=[1,0,0] -> -2*rho*(Omega x u_r) = [0, -10*rho]
    let f_cor = mrf_body_force(1.0, 5.0, 0.0, 0.0, 1.0, 0.0);
    assert!((f_cor[0]).abs() < 1e-12 && (f_cor[1] + 10.0).abs() < 1e-12);

    let mrf = solve_mrf_solid_body(16, 48, 5.0).expect("mrf solid body");
    println!("P24_MRF_SOLID_BODY: {}", mrf.summary_line);
    assert!(
        mrf.l2_rel_err < 0.02,
        "MRF p(r) L2_rel={:.3}% exceeded 2%",
        mrf.l2_rel_err * 100.0
    );
    assert!(mrf.max_rel_speed.expect("imb") < 0.05);
}

#[test]
fn phase24_cli_multiphysics_fa_bidi_and_app_rs_ceiling() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
    let out_dir = std::env::temp_dir().join("ok_cfd_p24_cli_test");
    let _ = std::fs::remove_dir_all(&out_dir);

    for preset in ["species-1d", "porous-darcy", "taylor-couette"] {
        let pdir = out_dir.join(preset);
        let out = Command::new(&bin)
            .args([
                "multiphysics",
                "--preset",
                preset,
                "--out-dir",
                pdir.to_str().expect("utf8"),
            ])
            .output()
            .expect("run ok-cfd multiphysics");
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        assert!(
            out.status.success() && stdout.contains("MULTI_DONE=PASS"),
            "CLI multiphysics {preset} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let fa_html =
            std::fs::read_to_string(pdir.join("multiphysics_report_fa.html")).expect("read fa");
        let en_html =
            std::fs::read_to_string(pdir.join("multiphysics_report_en.html")).expect("read en");
        assert!(fa_html.contains("dir=\"rtl\"") && en_html.contains("dir=\"ltr\""));
        for (name, txt) in [("fa", &fa_html), ("en", &en_html)] {
            assert!(txt.contains("<svg"), "{name} missing <svg>");
            assert!(!txt.contains("xmlns="), "{name} leaked xmlns on <svg>");
            assert!(
                !txt.contains("http://") && !txt.contains("https://"),
                "{name} leaked external URL"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&out_dir);

    // Single-pass fa_bidi check on required Persian labels
    let required = [
        "انتقال گونه",
        "محیط متخلخل",
        "تراوایی",
        "قاب چرخان",
        "دیواره دوار",
        "چندفیزیکی",
    ];
    let labels = multiphysics_raw_fa_labels();
    for req in required {
        assert!(labels.contains(&req), "missing Persian label '{req}'");
        let once = fa_bidi::shape_rtl(req);
        let twice = fa_bidi::shape_rtl(&once);
        assert!(!once.is_empty() && once != req && once != twice);
        assert!(
            !once.contains('\u{200C}') && !once.contains('\u{0654}') && !once.contains('\u{FFFD}')
        );
    }

    // app.rs ceiling check (<= 94,466 bytes)
    let app_bytes = std::fs::metadata(repo_root().join("crates/ok-gui/src/app.rs"))
        .expect("stat app.rs")
        .len();
    println!("PHASE24_APP_RS_BYTES={app_bytes} (ceiling=94466)");
    assert!(
        app_bytes <= 94_466,
        "app.rs exceeded Phase 24 ceiling of 94,466 bytes (got {app_bytes})"
    );
}
