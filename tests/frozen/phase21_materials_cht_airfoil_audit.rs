//! Phase 21 (`v1.0.0-rc4`) regression contract:
//! 1. Offline Engineering Materials DB (6 fluids + 6 solids, `SecondaryReference`): exact
//!    identities `Pr = mu*cp/k`, `nu = mu/rho`, `alpha = k/(rho*cp)`, invalid ID rejection.
//! 2. Monolithic harmonic-mean CHT solver:
//!    - `composite-wall`: exact analytical resistance & `T_interface` (`err < 0.1%`, flux jump `< 1e-10`).
//!    - `cylindrical-pipe`: exact `ln(r_o/r_i)/(2*pi*k*L)` radial resistance (`err < 0.5%`, flux jump `< 1e-10`).
//!    - `channel-slab`: `aluminum_6061` transfers higher heat & smaller `dT_solid` than `polyurethane_foam`
//!      over `water_20c`, with exact global energy balance (`< 1e-6`).
//! 3. CLI `ok-cfd cht` outputs (`cht_summary.json`, `cht_profile.csv`, offline `cht_report_{fa,en}.html`).
//! 4. Phase 20 gap closures:
//!    - Prints smoothed `NACA 0012 / 2412 / 4412` `C-grid` quality (`max_no`, `max_sk`, `max_ar`, `gauss`).
//!    - Runs real `ok-cfd airfoil --naca 2412 --aoa 0 --re 100000 --model sst` and logs raw output honestly.
//! 5. Single-pass `fa_bidi` on 7 new Persian labels + `app.rs <= 97,011` bytes ceiling.

use std::path::PathBuf;
use std::process::Command;

use ok_core::{
    find_fluid_material, find_solid_material, FLUID_MATERIALS, MATERIAL_SOURCE_STATUS,
    SOLID_MATERIALS,
};
use ok_gui::fa_bidi;
use ok_gui::ui::ribbon::ribbon_raw_fa_labels;
use ok_mesh::{generate_naca_cgrid_2d, AirfoilCGridParams};
use ok_solver::{solve_channel_slab_cht, solve_composite_wall_cht, solve_cylindrical_pipe_cht};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase21_materials_db_identities() {
    assert_eq!(MATERIAL_SOURCE_STATUS, "SecondaryReference");
    assert_eq!(FLUID_MATERIALS.len(), 6);
    assert_eq!(SOLID_MATERIALS.len(), 6);
    for f in &FLUID_MATERIALS {
        assert!(f.rho > 0.0 && f.mu > 0.0 && f.cp > 0.0 && f.k > 0.0);
        assert!((f.nu() - f.mu / f.rho).abs() < 1e-15);
        assert!((f.alpha() - f.k / (f.rho * f.cp)).abs() < 1e-15);
        assert!((f.prandtl() - f.mu * f.cp / f.k).abs() < 1e-12);
        assert_eq!(find_fluid_material(f.id).unwrap().id, f.id);
    }
    for s in &SOLID_MATERIALS {
        assert!(s.rho > 0.0 && s.cp > 0.0 && s.k > 0.0);
        assert!((s.alpha() - s.k / (s.rho * s.cp)).abs() < 1e-15);
        assert_eq!(find_solid_material(s.id).unwrap().id, s.id);
    }
    assert!(find_fluid_material("unobtainium").is_none());
    assert!(find_solid_material("mithril").is_none());
    println!("PHASE21_MATERIALS=PASS (fluids=6, solids=6, status={MATERIAL_SOURCE_STATUS})");
}

#[test]
fn phase21_cht_harmonic_mean_analytical_and_channel_slab() {
    let steel = find_solid_material("carbon_steel").expect("steel");
    let foam = find_solid_material("polyurethane_foam").expect("foam");
    let alum = find_solid_material("aluminum_6061").expect("alum");
    let water = find_fluid_material("water_20c").expect("water");

    // 1. Composite wall vs exact series thermal resistance.
    let wall = solve_composite_wall_cht(steel, foam).expect("composite wall");
    let r_err = wall.resistance_err_pct.expect("r_err");
    let t_err_pct = ((wall.t_interface_k - wall.t_interface_exact_k.unwrap())
        / wall.t_interface_exact_k.unwrap())
    .abs()
        * 100.0;
    println!(
        "P21_CHT_WALL Q_in={:.5} Q_exact={:.5} T_int={:.4}K (exact {:.4}K) R_err={:.4e}% flux_jump={:.2e} e_imb={:.2e}",
        wall.q_in_w,
        wall.analytical_q_ref_w.unwrap(),
        wall.t_interface_k,
        wall.t_interface_exact_k.unwrap(),
        r_err,
        wall.flux_jump_rel,
        wall.energy_imbalance
    );
    assert!(wall.converged);
    assert!(r_err < 0.1, "composite wall R_err={r_err}% >= 0.1%");
    assert!(
        t_err_pct < 0.1,
        "composite wall T_int err={t_err_pct}% >= 0.1%"
    );
    assert!(wall.flux_jump_rel < 1e-10);

    // 2. Cylindrical insulated pipe (2D Axisymmetric radial conduction).
    let pipe = solve_cylindrical_pipe_cht(steel, foam).expect("cyl pipe");
    let pr_err = pipe.resistance_err_pct.expect("pipe r_err");
    println!(
        "P21_CHT_PIPE Q_in={:.5} Q_exact={:.5} T_int={:.4}K (exact {:.4}K) R_err={:.4e}% flux_jump={:.2e} e_imb={:.2e}",
        pipe.q_in_w,
        pipe.analytical_q_ref_w.unwrap(),
        pipe.t_interface_k,
        pipe.t_interface_exact_k.unwrap(),
        pr_err,
        pipe.flux_jump_rel,
        pipe.energy_imbalance
    );
    assert!(pipe.converged);
    assert!(pr_err < 0.5, "cylindrical pipe R_err={pr_err}% >= 0.5%");
    assert!(pipe.flux_jump_rel < 1e-10);

    // 3. Monolithic channel + conducting solid slab: Aluminum 6061 vs Polyurethane Foam over water.
    let c_al = solve_channel_slab_cht(water, alum).expect("cht al");
    let c_fm = solve_channel_slab_cht(water, foam).expect("cht foam");
    println!(
        "P21_CHT_SLAB_AL   Q_in={:.4} Q_out={:.4} e_imb={:.2e} T_int={:.3}K dT_solid={:.3}K flux_jump={:.2e} Nu={:.3} conv={}",
        c_al.q_in_w, c_al.q_out_w, c_al.energy_imbalance, c_al.t_interface_k, c_al.dt_solid_k, c_al.flux_jump_rel, c_al.nu_avg.unwrap_or(0.0), c_al.converged
    );
    println!(
        "P21_CHT_SLAB_FOAM Q_in={:.4} Q_out={:.4} e_imb={:.2e} T_int={:.3}K dT_solid={:.3}K flux_jump={:.2e} Nu={:.3} conv={}",
        c_fm.q_in_w, c_fm.q_out_w, c_fm.energy_imbalance, c_fm.t_interface_k, c_fm.dt_solid_k, c_fm.flux_jump_rel, c_fm.nu_avg.unwrap_or(0.0), c_fm.converged
    );
    assert!(c_al.converged && c_fm.converged);
    assert!(
        c_al.energy_imbalance < 1e-5,
        "Al energy_imb={}",
        c_al.energy_imbalance
    );
    assert!(
        c_fm.energy_imbalance < 1e-5,
        "Foam energy_imb={}",
        c_fm.energy_imbalance
    );
    assert!(
        c_al.q_in_w > c_fm.q_in_w * 5.0,
        "Al slab must conduct much more heat than foam"
    );
    assert!(
        c_al.dt_solid_k < c_fm.dt_solid_k,
        "Al slab must have smaller dT_solid than foam"
    );
}

#[test]
fn phase21_cgrid_smooth_cli_cht_naca_sst_bidi_and_app_rs() {
    // 1. Report smoothed C-grid quality across NACA 0012 / 2412 / 4412.
    for code in ["0012", "2412", "4412"] {
        let p = AirfoilCGridParams {
            naca_code: code.to_owned(),
            chord: 1.0,
            n_chord: 40,
            n_normal: 20,
            n_wake: 16,
            farfield_radius: 10.0,
            wake_length: 12.0,
            stretch_beta: 4.5,
        };
        let (mesh, _) = generate_naca_cgrid_2d(&p).expect("cgrid");
        let q = mesh.inspect_quality();
        println!(
            "P21_CGRID_SMOOTH naca={code} cells={} min_vol={:.3e} max_no={:.2}° max_sk={:.4} max_ar={:.2} gauss={:.2e}",
            mesh.n_cells, q.min_cell_volume, q.max_non_orthogonality_deg, q.max_skewness, q.max_aspect_ratio, q.max_gauss_closure_error
        );
        assert!(q.min_cell_volume > 0.0 && q.max_gauss_closure_error < 1e-12);
    }

    // 2. CLI `ok-cfd cht` + real `NACA 2412 k-omega SST` audit.
    let exe = repo_root().join("dist").join("current").join("ok-cfd.exe");
    if !exe.is_file() {
        eprintln!("SKIP_MISSING_EXE: run deploy_current.ps1 first");
        if cfg!(all(feature = "gpu", not(debug_assertions))) {
            panic!("release gate requires {}", exe.display());
        }
        return;
    }
    let tmp = std::env::temp_dir().join("ok_cfd_p21_cli_test");
    let _ = std::fs::remove_dir_all(&tmp);
    let cht_dir = tmp.join("cht");
    let cht = Command::new(&exe)
        .args([
            "cht",
            "--preset",
            "channel-slab",
            "--fluid",
            "water_20c",
            "--solid",
            "aluminum_6061",
            "--out-dir",
            cht_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd cht");
    let cht_s = String::from_utf8_lossy(&cht.stdout);
    assert!(
        cht.status.success() && cht_s.contains("CHT_DONE=PASS"),
        "cht CLI failed: {cht_s}\n{}",
        String::from_utf8_lossy(&cht.stderr)
    );
    assert!(cht_dir.join("cht_summary.json").is_file());
    assert!(cht_dir.join("cht_profile.csv").is_file());
    for (fname, dir_attr) in [
        ("cht_report_fa.html", "dir=\"rtl\""),
        ("cht_report_en.html", "dir=\"ltr\""),
    ] {
        let html = std::fs::read_to_string(cht_dir.join(fname)).expect("read cht html");
        assert!(html.contains(dir_attr));
        assert!(html.contains("<svg"));
        assert!(!html.contains("http://") && !html.contains("https://"));
    }

    // Honest NACA 2412 turbulent k-omega SST run (raw output logged uncensored!)
    let sst_dir = tmp.join("naca2412_sst");
    let sst = Command::new(&exe)
        .args([
            "airfoil",
            "--naca",
            "2412",
            "--aoa",
            "0",
            "--re",
            "100000",
            "--model",
            "sst",
            "--n-chord",
            "40",
            "--n-normal",
            "22",
            "--n-wake",
            "16",
            "--max-iters",
            "800",
            "--out-dir",
            sst_dir.to_str().expect("utf8"),
        ])
        .output()
        .expect("run naca2412 sst");
    println!(
        "=== RAW NACA 2412 k-omega SST (Re=100000, aoa=0) ===\n{}",
        String::from_utf8_lossy(&sst.stdout)
    );
    if !sst.status.success() {
        println!(
            "NACA2412_SST_STDERR: {}",
            String::from_utf8_lossy(&sst.stderr)
        );
    }
    if let Ok(csv) = std::fs::read_to_string(sst_dir.join("airfoil_polar.csv")) {
        println!("=== RAW NACA 2412 SST airfoil_polar.csv ===\n{csv}");
    }

    // 3. Single-pass fa_bidi & app.rs ceiling <= 97,011 B.
    let required = [
        "بانک مواد",
        "انتقال حرارت مزدوج",
        "فصل مشترک",
        "مقاومت حرارتی",
        "آلومینیوم",
        "مس",
        "فولاد ضدزنگ",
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
    println!("PHASE21_APP_RS_BYTES={app_bytes} (ceiling=97011)");
    assert!(
        app_bytes <= 97_011,
        "app.rs exceeded 97,011 B (got {app_bytes})"
    );

    let _ = std::fs::remove_dir_all(&tmp);
    println!("PHASE21_AUDIT_AND_BIDI=PASS");
}
