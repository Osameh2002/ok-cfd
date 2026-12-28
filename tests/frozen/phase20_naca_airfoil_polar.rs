//! Phase 20 (`v1.0.0-rc3`) regression contract:
//! 1. NACA 4-Digit (`0012`, `2412`, `4412`) analytical profile & seamless `C-grid` quality
//!    (zero inverted cells, Gauss closure `< 1e-12`, invalid code rejection).
//! 2. Wind-axis aerodynamics physics verification (prints every raw numeric row for audit!):
//!    - `NACA 0012` at `α = 0°`: `|Cl| < 5e-3`, `Cd > 0`, `Cd_p + Cd_v == Cd` (`< 1e-12`).
//!    - `NACA 0012` anti-symmetry at `α = +4°` / `-4°`: `Cl(+4°) > 0`, `|Cl(+4°)+Cl(-4°)|/|Cl(+4°)| < 5%`, `|Cd(+4°)-Cd(-4°)|/Cd(+4°) < 5%`.
//!    - Camber effect: `NACA 2412` at `α = 0°` gives `Cl > 0.05`.
//!    - Lift-slope monotonicity over `α = 0°, 2°, 4°, 6°` + prints `dCl/dα [rad^-1]` vs `2π` (`SecondaryTheory`).
//! 3. CLI `ok-cfd airfoil --polar` output checks (`airfoil_polar.csv`, `airfoil_cp.csv`,
//!    `airfoil_report_{fa,en}.html`, zero `http://`/`https://`, inline `<svg>`, `dir="rtl"`).
//! 4. Phase 19 audit gap closure: prints raw `sweep_summary.csv` rows for `poiseuille` (`u_in=0.5,1.0,2.0`).
//! 5. Single-pass `fa_bidi` on 6 new Persian labels + `app.rs <= 97,963` bytes ceiling.

use std::path::PathBuf;
use std::process::Command;

use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_gui::fa_bidi;
use ok_gui::ui::ribbon::ribbon_raw_fa_labels;
use ok_linalg::Preconditioner;
use ok_mesh::{generate_naca_cgrid_2d, AirfoilCGridParams, Naca4Digit};
use ok_solver::{compute_airfoil_wind_axis_metrics, SimpleConfig, SimpleSolver};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn solve_laminar_airfoil(
    naca_code: &str,
    aoa_deg: f64,
    re: f64,
    n_chord: usize,
    n_normal: usize,
    n_wake: usize,
) -> ok_solver::AirfoilAeroMetrics {
    let params = AirfoilCGridParams {
        naca_code: naca_code.to_owned(),
        chord: 1.0,
        n_chord,
        n_normal,
        n_wake,
        farfield_radius: 10.0,
        wake_length: 12.0,
        stretch_beta: 4.5,
    };
    let (mesh, _) = generate_naca_cgrid_2d(&params).expect("c-grid");
    let alpha = aoa_deg.to_radians();
    let u_inf = 1.0_f64;
    let mu = 1.0 / re;
    let mut vb = Vec::with_capacity(mesh.patches.len());
    let mut pb = Vec::with_capacity(mesh.patches.len());
    let mut tb = Vec::with_capacity(mesh.patches.len());
    for p in &mesh.patches {
        match p.name.as_str() {
            "airfoil" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                pb.push(PressureBc::ZeroGradient);
            }
            "farfield" => {
                vb.push(VelocityBc::Fixed([
                    u_inf * alpha.cos(),
                    u_inf * alpha.sin(),
                    0.0,
                ]));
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
        mu,
        cp: 1005.0,
        k: 0.026,
        max_iterations: 2000,
        residual_tolerance: 1e-5,
        urf_u: 0.45,
        urf_p: 0.15,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::Upwind,
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [u_inf * alpha.cos(), u_inf * alpha.sin(), 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _) = SimpleSolver::solve_with_precond(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        "p20_airfoil",
        "phase20",
    )
    .expect("solve airfoil");
    let aero = compute_airfoil_wind_axis_metrics(
        &mesh, "airfoil", 1.0, mu, u_inf, 1.0, aoa_deg, &sol, 0.0, None,
    )
    .expect("airfoil metrics");
    println!(
        "P20_AERO naca={naca_code} aoa={aoa_deg:+.1} Re={re:.0} iters={} conv={} mass={:.2e} Cl={:.5} Cd={:.5} (p={:.5} v={:.5}) Cm_c4={:.5} L/D={}",
        rep.iterations,
        rep.converged,
        rep.mass_imbalance,
        aero.cl,
        aero.cd,
        aero.cd_pressure,
        aero.cd_viscous,
        aero.cm_c4,
        aero.l_over_d.map_or("—".to_owned(), |v| format!("{v:.3}"))
    );
    aero
}

#[test]
fn phase20_naca_geometry_and_cgrid_quality() {
    for code in ["0012", "2412", "4412"] {
        let params = AirfoilCGridParams {
            naca_code: code.to_owned(),
            chord: 1.0,
            n_chord: 40,
            n_normal: 20,
            n_wake: 16,
            farfield_radius: 10.0,
            wake_length: 12.0,
            stretch_beta: 4.5,
        };
        let (mesh, naca) = generate_naca_cgrid_2d(&params).expect("generate cgrid");
        let q = mesh.inspect_quality();
        println!(
            "P20_CGRID naca={} cells={} min_vol={:.3e} max_no={:.2}° max_sk={:.4} max_ar={:.2} gauss={:.2e}",
            naca.as_str(),
            mesh.n_cells,
            q.min_cell_volume,
            q.max_non_orthogonality_deg,
            q.max_skewness,
            q.max_aspect_ratio,
            q.max_gauss_closure_error
        );
        assert!(q.min_cell_volume > 0.0);
        assert!(
            q.max_gauss_closure_error < 1e-12,
            "Gauss closure too large for NACA {code}: {}",
            q.max_gauss_closure_error
        );
        assert!(mesh.patches.iter().any(|p| p.name == "airfoil"));
        assert!(mesh.patches.iter().any(|p| p.name == "farfield"));
        assert!(mesh.patches.iter().any(|p| p.name == "outlet"));
    }

    // Verify NACA 0012 exact symmetry & thickness (~0.06 at x/c=0.30).
    let n0012 = Naca4Digit::parse("0012").expect("0012");
    let (pu, pl) = n0012.surface_points(0.30, 1.0);
    assert!((pu.1 + pl.1).abs() < 1e-12, "0012 must be symmetric");
    assert!(
        (pu.1 - 0.06).abs() < 0.002,
        "0012 max half-thickness ~0.06, got {}",
        pu.1
    );

    // Reject invalid NACA codes cleanly.
    for bad in ["0000", "0050", "2012", "abcd", "001"] {
        assert!(
            Naca4Digit::parse(bad).is_err(),
            "expected rejection for NACA '{bad}'"
        );
    }
}

#[test]
fn phase20_aerodynamic_physics_symmetry_camber_and_slope() {
    let re = 500.0;
    let a0 = solve_laminar_airfoil("0012", 0.0, re, 36, 20, 14);
    assert!(
        a0.cl.abs() < 5e-3,
        "NACA 0012 at alpha=0 must have |Cl| < 5e-3, got {}",
        a0.cl
    );
    assert!(a0.cd > 0.0, "Cd must be positive, got {}", a0.cd);
    assert!(
        (a0.cd_pressure + a0.cd_viscous - a0.cd).abs() < 1e-12,
        "Cd_p + Cd_v must equal Cd"
    );

    let ap4 = solve_laminar_airfoil("0012", 4.0, re, 36, 20, 14);
    let am4 = solve_laminar_airfoil("0012", -4.0, re, 36, 20, 14);
    assert!(ap4.cl > 0.05, "Cl(+4) must be positive, got {}", ap4.cl);
    let cl_asym = (ap4.cl + am4.cl).abs() / ap4.cl.abs();
    let cd_asym = (ap4.cd - am4.cd).abs() / ap4.cd.abs();
    println!(
        "P20_ANTISYMM cl_err={:.3}% cd_err={:.3}%",
        cl_asym * 100.0,
        cd_asym * 100.0
    );
    assert!(cl_asym < 0.05, "Cl anti-symmetry > 5%: {}", cl_asym);
    assert!(cd_asym < 0.05, "Cd symmetry > 5%: {}", cd_asym);

    // Camber effect: NACA 2412 at 0 deg must produce positive lift.
    let c2412 = solve_laminar_airfoil("2412", 0.0, re, 36, 20, 14);
    assert!(
        c2412.cl > 0.05,
        "NACA 2412 at alpha=0 must have Cl > 0.05, got {}",
        c2412.cl
    );

    // Lift-slope monotonicity over 0, 2, 4, 6 deg + thin-airfoil 2*pi comparison (SecondaryTheory).
    let a2 = solve_laminar_airfoil("0012", 2.0, re, 36, 20, 14);
    let a6 = solve_laminar_airfoil("0012", 6.0, re, 36, 20, 14);
    assert!(
        a0.cl < a2.cl && a2.cl < ap4.cl && ap4.cl < a6.cl,
        "Cl must increase monotonically over 0..6 deg"
    );
    let dcl_da = (a6.cl - a0.cl) / 6.0_f64.to_radians();
    println!(
        "P20_LIFT_SLOPE dCl/da={dcl_da:.4} rad^-1 (vs thin-airfoil 2*pi={:.4}, SecondaryTheory)",
        2.0 * std::f64::consts::PI
    );
}

#[test]
fn phase20_cli_polar_raw_sweep_audit_bidi_and_app_rs() {
    let exe = repo_root().join("dist").join("current").join("ok-cfd.exe");
    if !exe.is_file() {
        eprintln!("SKIP_MISSING_EXE: run deploy_current.ps1 first");
        if cfg!(all(feature = "gpu", not(debug_assertions))) {
            panic!("release gate requires {}", exe.display());
        }
        return;
    }

    let tmp_dir = std::env::temp_dir().join("ok_cfd_p20_cli_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");

    // 1. CLI airfoil --polar
    let af_dir = tmp_dir.join("airfoil");
    let af = Command::new(&exe)
        .args([
            "airfoil",
            "--naca",
            "0012",
            "--polar",
            "-4,0,2,4,6",
            "--re",
            "500",
            "--model",
            "laminar",
            "--n-chord",
            "32",
            "--n-normal",
            "18",
            "--n-wake",
            "12",
            "--out-dir",
            af_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd airfoil");
    let af_s = String::from_utf8_lossy(&af.stdout);
    assert!(
        af.status.success() && af_s.contains("AIRFOIL_DONE=PASS"),
        "airfoil CLI failed: {af_s}\n{}",
        String::from_utf8_lossy(&af.stderr)
    );
    let polar_csv = std::fs::read_to_string(af_dir.join("airfoil_polar.csv")).expect("polar csv");
    println!("=== RAW airfoil_polar.csv ===\n{polar_csv}");
    assert_eq!(polar_csv.lines().count(), 6);
    assert!(af_dir.join("airfoil_cp.csv").is_file());
    for (fname, dir_attr) in [
        ("airfoil_report_fa.html", "dir=\"rtl\""),
        ("airfoil_report_en.html", "dir=\"ltr\""),
    ] {
        let html = std::fs::read_to_string(af_dir.join(fname)).expect("html");
        assert!(html.contains(dir_attr));
        assert!(html.contains("<svg"));
        assert!(
            !html.contains("http://") && !html.contains("https://"),
            "{fname} must contain zero http:// or https://"
        );
    }

    // 2. Phase 19 audit gap closure: print raw sweep_summary.csv for poiseuille u_in=0.5,1.0,2.0
    let sw_dir = tmp_dir.join("sweep");
    let sw = Command::new(&exe)
        .args([
            "sweep",
            "--case",
            "poiseuille",
            "--param",
            "u_in",
            "--values",
            "0.5,1.0,2.0",
            "--out-dir",
            sw_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd sweep");
    assert!(
        sw.status.success(),
        "sweep CLI failed: {}",
        String::from_utf8_lossy(&sw.stderr)
    );
    let sw_csv = std::fs::read_to_string(sw_dir.join("sweep_summary.csv")).expect("sweep csv");
    println!("=== RAW sweep_summary.csv (poiseuille u_in=0.5,1.0,2.0) ===\n{sw_csv}");
    assert_eq!(sw_csv.lines().count(), 4);

    // 3. Single-pass fa_bidi & app.rs ceiling check
    let required = [
        "ایرفویل NACA",
        "زاویه حمله",
        "ضریب برآ",
        "ضریب پسا",
        "منحنی پلار",
        "گشتاور ربع وتری",
    ];
    let labels = ribbon_raw_fa_labels();
    for raw in required {
        assert!(
            labels.contains(&raw),
            "missing '{raw}' in ribbon_raw_fa_labels()"
        );
        let once = fa_bidi::shape_rtl(raw);
        let twice = fa_bidi::shape_rtl(&once);
        assert!(!once.is_empty() && once != raw && once != twice);
        assert!(
            !once.contains('\u{200C}') && !once.contains('\u{0654}') && !once.contains('\u{FFFD}')
        );
    }
    let app_bytes = std::fs::metadata(repo_root().join("crates/ok-gui/src/app.rs"))
        .expect("stat app.rs")
        .len();
    println!("PHASE20_APP_RS_BYTES={app_bytes} (ceiling=97963)");
    assert!(
        app_bytes <= 97_963,
        "app.rs exceeded Phase 20 ceiling 97,963 B (got {app_bytes})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
    println!("PHASE20_CLI_SWEEP_BIDI=PASS");
}
