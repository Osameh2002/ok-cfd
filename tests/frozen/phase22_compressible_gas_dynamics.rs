//! Phase 22 regression test (`v1.0.0-rc5` — Compressible Gas Dynamics & NACA SST Audit).
//!
//! Verifies:
//! 1. IdealGas SI thermodynamics & strict rejection of non-physical parameters.
//! 2. 1D Sod Shock Tube (`t_end = 0.20`): exact conservation (`< 1e-12`), `HLLC + MUSCL` beats
//!    `Rusanov + O1` on density `L1_rel`, and grid convergence `N = 100 -> 200 -> 400`.
//! 3. Quasi-1D De Laval nozzle: quiescent patch test (`|u| < 1e-12`), all 3 regimes
//!    (`nozzle-subsonic`, `nozzle-supersonic`, `nozzle-shock`) vs exact isentropic +
//!    Rankine–Hugoniot normal-shock solutions.
//! 4. CLI `ok-cfd compressible` (`sod` and `nozzle-shock`) offline JSON/CSV/HTML outputs
//!    (zero `http://`/`https://`, `dir="rtl"` in FA, `<svg` without `xmlns`).
//! 5. Single-pass `fa_bidi` on new Persian labels and `app.rs <= 95,484` bytes ceiling.

use std::path::PathBuf;
use std::process::Command;

use ok_gui::fa_bidi;
use ok_gui::ui::ribbon_raw_fa_labels;
use ok_solver::{
    run_nozzle_quiescent_patch_test, solve_de_laval_nozzle, solve_sod_shock_tube,
    CompressiblePreset, FluxScheme, IdealGas, ReconScheme,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase22_ideal_gas_and_sod_shock_tube() {
    let air = IdealGas::air();
    assert!((air.cp() - 1004.703).abs() < 0.01);
    assert!((air.cv() - 717.645).abs() < 0.01);
    let a = air.speed_of_sound(1.225, 101_325.0);
    assert!((a - 340.29).abs() < 0.2, "unexpected speed of sound {a}");
    let t = air.temperature(1.225, 101_325.0);
    let t0 = air.stagnation_temp(t, 1.0);
    assert!((t0 / t - 1.2).abs() < 1e-12);
    let p0 = air.stagnation_pressure(101_325.0, 1.0);
    assert!((p0 / 101_325.0 - 1.2_f64.powf(3.5)).abs() < 1e-10);

    // Reject non-physical gas parameters and states.
    assert!(IdealGas {
        gamma: 1.0,
        r_gas: 287.0
    }
    .validate()
    .is_err());
    assert!(IdealGas {
        gamma: 1.4,
        r_gas: -1.0
    }
    .validate()
    .is_err());
    assert!(air.validate_state(0.0, 101_325.0).is_err());
    assert!(air.validate_state(1.2, -10.0).is_err());
    assert!(air.validate_state(f64::NAN, 101_325.0).is_err());

    // Compare Rusanov+O1 vs HLLC+MUSCL at N=200.
    let rus_o1 = solve_sod_shock_tube(
        air,
        FluxScheme::Rusanov,
        ReconScheme::FirstOrder,
        200,
        0.20,
        0.45,
    )
    .expect("sod rusanov o1");
    let hllc_m = solve_sod_shock_tube(air, FluxScheme::Hllc, ReconScheme::Muscl, 200, 0.20, 0.45)
        .expect("sod hllc muscl");
    println!(
        "P22_SOD rusanov+o1  N=200 rho_L1={:.4}% u_L1={:.4}% p_L1={:.4}% M_L1={:.4}% cons=({:.2e},{:.2e},{:.2e})",
        rus_o1.err_rho.l1_rel * 100.0,
        rus_o1.err_u.l1_rel * 100.0,
        rus_o1.err_p.l1_rel * 100.0,
        rus_o1.err_mach.l1_rel * 100.0,
        rus_o1.mass_cons_err,
        rus_o1.mom_cons_err,
        rus_o1.energy_cons_err
    );
    assert!(rus_o1.mass_cons_err < 1e-12);
    assert!(rus_o1.mom_cons_err < 1e-12);
    assert!(rus_o1.energy_cons_err < 1e-12);
    assert!(hllc_m.mass_cons_err < 1e-12);
    assert!(hllc_m.mom_cons_err < 1e-12);
    assert!(hllc_m.energy_cons_err < 1e-12);
    assert!(
        hllc_m.err_rho.l1_rel < rus_o1.err_rho.l1_rel,
        "HLLC+MUSCL must beat Rusanov+O1 on Sod density L1"
    );

    // Grid convergence N = 100 -> 200 -> 400 (HLLC + MUSCL).
    let mut prev_rho_l1 = f64::INFINITY;
    for n in [100_usize, 200, 400] {
        let r = solve_sod_shock_tube(air, FluxScheme::Hllc, ReconScheme::Muscl, n, 0.20, 0.45)
            .expect("sod grid conv");
        println!(
            "P22_SOD hllc+muscl  N={n} steps={} rho_L1={:.4}% u_L1={:.4}% p_L1={:.4}% M_L1={:.4}% cons=({:.2e},{:.2e},{:.2e})",
            r.steps,
            r.err_rho.l1_rel * 100.0,
            r.err_u.l1_rel * 100.0,
            r.err_p.l1_rel * 100.0,
            r.err_mach.l1_rel * 100.0,
            r.mass_cons_err,
            r.mom_cons_err,
            r.energy_cons_err
        );
        assert!(
            r.err_rho.l1_rel < prev_rho_l1,
            "non-monotone Sod rho L1 at N={n}"
        );
        prev_rho_l1 = r.err_rho.l1_rel;
    }
}

#[test]
fn phase22_de_laval_nozzle_quiescent_and_three_regimes() {
    let air = IdealGas::air();
    let max_u =
        run_nozzle_quiescent_patch_test(air, FluxScheme::Hllc, 80, 50).expect("quiescent nozzle");
    println!("P22_NOZZLE_QUIESCENT max_u={max_u:.3e}");
    assert!(max_u < 1e-12, "quiescent nozzle max_u={max_u}");

    let sub = solve_de_laval_nozzle(
        air,
        CompressiblePreset::NozzleSubsonic,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        120,
        Some(0.97),
    )
    .expect("subsonic nozzle");
    println!(
        "P22_NOZZLE_SUB      steps={} conv={} m_dot={:.4} (exact {:.4}, err={:.3}%) M_L2={:.3}% p_L2={:.3}%",
        sub.steps,
        sub.converged,
        sub.m_dot_num.unwrap(),
        sub.m_dot_exact.unwrap(),
        sub.m_dot_err_rel.unwrap() * 100.0,
        sub.err_mach.l2_rel * 100.0,
        sub.err_p.l2_rel * 100.0
    );
    assert!(sub.m_dot_err_rel.unwrap() < 0.02);
    assert!(sub.err_p.l2_rel < 0.01);

    let sup = solve_de_laval_nozzle(
        air,
        CompressiblePreset::NozzleSupersonic,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        120,
        None,
    )
    .expect("supersonic nozzle");
    println!(
        "P22_NOZZLE_SUP      steps={} conv={} m_dot={:.4} (exact {:.4}, err={:.3}%) M_L2={:.3}% p_L2={:.3}%",
        sup.steps,
        sup.converged,
        sup.m_dot_num.unwrap(),
        sup.m_dot_exact.unwrap(),
        sup.m_dot_err_rel.unwrap() * 100.0,
        sup.err_mach.l2_rel * 100.0,
        sup.err_p.l2_rel * 100.0
    );
    assert!(sup.m_dot_err_rel.unwrap() < 0.02);
    assert!(sup.err_mach.l2_rel < 0.03);

    let sh = solve_de_laval_nozzle(
        air,
        CompressiblePreset::NozzleShock,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        160,
        Some(0.65),
    )
    .expect("shock nozzle");
    println!(
        "P22_NOZZLE_SHOCK    steps={} conv={} m_dot={:.4} (exact {:.4}, err={:.3}%) xs={:.4} (exact {:.4}) p02/p01={:.5} (exact {:.5}) M_L2={:.3}% p_L2={:.3}%",
        sh.steps,
        sh.converged,
        sh.m_dot_num.unwrap(),
        sh.m_dot_exact.unwrap(),
        sh.m_dot_err_rel.unwrap() * 100.0,
        sh.shock_x_num.unwrap_or(-1.0),
        sh.shock_x_exact.unwrap_or(-1.0),
        sh.p02_over_p01_num.unwrap_or(-1.0),
        sh.p02_over_p01_exact.unwrap_or(-1.0),
        sh.err_mach.l2_rel * 100.0,
        sh.err_p.l2_rel * 100.0
    );
    assert!(sh.m_dot_err_rel.unwrap() < 0.02);
    let xs_err = (sh.shock_x_num.expect("shock detected") - sh.shock_x_exact.unwrap()).abs();
    assert!(
        xs_err < 0.12,
        "shock location error {xs_err:.4} m too large"
    );
    let p0_err = (sh.p02_over_p01_num.unwrap() - sh.p02_over_p01_exact.unwrap()).abs();
    assert!(p0_err < 0.03, "p02/p01 error {p0_err:.5} too large");
}

#[test]
fn phase22_cli_compressible_bidi_and_app_rs_ceiling() {
    let exe = repo_root().join("dist").join("current").join("ok-cfd.exe");
    if !exe.is_file() {
        eprintln!("SKIP_MISSING_EXE: run deploy_current.ps1 first");
        if cfg!(all(feature = "gpu", not(debug_assertions))) {
            panic!("release gate requires {}", exe.display());
        }
        return;
    }

    let tmp = std::env::temp_dir().join("ok_cfd_p22_cli_test");
    let _ = std::fs::remove_dir_all(&tmp);
    for (preset, pb) in [("sod", None), ("nozzle-shock", Some("0.65"))] {
        let out_dir = tmp.join(preset);
        let mut cmd = Command::new(&exe);
        cmd.args([
            "compressible",
            "--preset",
            preset,
            "--flux",
            "hllc",
            "--scheme",
            "muscl",
            "--n",
            "200",
        ]);
        if let Some(p) = pb {
            cmd.args(["--pb-ratio", p]);
        }
        cmd.args(["--out-dir", out_dir.to_str().unwrap()]);
        let out = cmd.output().expect("ok-cfd compressible");
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("=== CLI compressible {preset} ===\n{stdout}");
        assert!(
            out.status.success(),
            "compressible {preset} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        for fname in [
            "compressible_summary.json",
            "compressible_profile.csv",
            "compressible_report_fa.html",
            "compressible_report_en.html",
        ] {
            let fp = out_dir.join(fname);
            assert!(fp.is_file(), "missing {}", fp.display());
        }
        let fa = std::fs::read_to_string(out_dir.join("compressible_report_fa.html")).unwrap();
        let en = std::fs::read_to_string(out_dir.join("compressible_report_en.html")).unwrap();
        assert!(fa.contains("dir=\"rtl\"") && fa.contains("<svg") && !fa.contains("xmlns"));
        assert!(en.contains("dir=\"ltr\"") && en.contains("<svg") && !en.contains("xmlns"));
        assert!(!fa.contains("http://") && !fa.contains("https://"));
        assert!(!en.contains("http://") && !en.contains("https://"));
    }
    let _ = std::fs::remove_dir_all(&tmp);

    // Check single-pass fa_bidi on all new Persian labels.
    let all_labels = ribbon_raw_fa_labels();
    for lbl in [
        "جریان تراکم‌پذیر",
        "لوله ضربه Sod",
        "نازل همگرا-واگرا",
        "موج ضربه‌ای قائم",
        "عدد ماخ",
        "فشار سکون",
    ] {
        assert!(all_labels.contains(&lbl), "missing FA label {lbl}");
        let s1 = fa_bidi::shape_rtl(lbl);
        let s2 = fa_bidi::shape_rtl(&s1);
        assert!(
            !s1.is_empty() && s1 != lbl && s1 != s2,
            "single-pass shaping check failed on {lbl}"
        );
        assert!(!s1.contains('\u{200C}') && !s1.contains('\u{0654}') && !s1.contains('\u{FFFD}'));
    }

    // Check app.rs ceiling (<= 95,484 bytes).
    let app_bytes = std::fs::metadata(repo_root().join("crates/ok-gui/src/app.rs"))
        .expect("app.rs metadata")
        .len();
    println!("PHASE22_APP_RS_BYTES={app_bytes} (ceiling=95484)");
    assert!(app_bytes <= 95_484, "app.rs grew to {app_bytes} bytes");
}
