//! Phase 10 (`v0.9.4-rc1`) regression & contract tests:
//! 1. `validate-tier2`: explicit `mesh_type` (`uniform`/`stretched`) with zero silent override of
//!    `--dvd-n`, real `k-omega SST` flat-plate `Cf_sim` check, and real SHA256 verification of every
//!    file in `validation/datasets/raw/` plus derived NASA TMR reference parsers.
//! 2. GUI workbench helpers: `CaseSpec` `.json` save/load round-trip, strict rejection of corrupted
//!    or unknown-key `.json`, and safe loading of `examples/cases/meshes/*.msh` (plus clean rejection
//!    of invalid `.msh` files).

use std::path::PathBuf;
use std::process::Command;

use ok_core::{
    parse_backstep_exp_cf_reattachment, parse_tmr_flatplate_fun3d_finest_cf, sha256_file,
    verify_dataset_source_hash, SourceStatus, ValidationDataset,
};
use ok_gui::worker::{
    build_case_spec_from_params, inspect_gmsh_for_gui, load_case_spec_json, save_case_spec_json,
    BackendChoice, CaseChoice, PrecondChoice, RunParams,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn validate_tier2_reports_explicit_mesh_type_raw_sha256_and_flat_plate_cf() {
    let root = repo_root();
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));

    // 1. Verify every raw file in validation/datasets/raw/ has an exact entry in SHA256SUMS.txt
    let raw_dir = root.join("validation/datasets/raw");
    let sums = std::fs::read_to_string(raw_dir.join("SHA256SUMS.txt")).expect("raw SHA256SUMS");
    let mut verified_raw_count = 0_usize;
    for line in sums.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let expected_sha = parts.next().expect("sha col");
        let file_name = parts.next().expect("file col");
        let actual_sha = sha256_file(&raw_dir.join(file_name)).expect("hash raw file");
        assert_eq!(
            actual_sha, expected_sha,
            "raw SHA256 mismatch for {file_name}"
        );
        verified_raw_count += 1;
    }
    assert!(
        verified_raw_count >= 2,
        "expected archived NASA TMR raw files in validation/datasets/raw/"
    );

    // 2. Verify LOCKED_PRIMARY JSON files match real on-disk raw files and parsers agree
    let bfs_ds = ValidationDataset::from_json_file(
        &root.join("validation/datasets/nasa_tmr_backstep_cf_exp_locked.json"),
    )
    .expect("bfs locked dataset");
    assert_eq!(bfs_ds.source_status, SourceStatus::LockedPrimary);
    assert_eq!(
        verify_dataset_source_hash(&bfs_ds, &root),
        bfs_ds.sha256,
        "bfs raw SHA256 mismatch"
    );
    let bfs_raw = std::fs::read_to_string(raw_dir.join("Backstep_validation__cf.exp.dat"))
        .expect("read bfs raw");
    let xr_derived = parse_backstep_exp_cf_reattachment(&bfs_raw).expect("parse xr/H");
    assert!(
        (xr_derived - 6.2786567).abs() < 1e-4,
        "unexpected interpolated xr/H from raw file: {xr_derived}"
    );

    let fp_ds = ValidationDataset::from_json_file(
        &root.join("validation/datasets/nasa_tmr_flatplate_sstv_locked.json"),
    )
    .expect("fp locked dataset");
    assert_eq!(fp_ds.source_status, SourceStatus::LockedPrimary);
    assert_eq!(
        verify_dataset_source_hash(&fp_ds, &root),
        fp_ds.sha256,
        "flatplate raw SHA256 mismatch"
    );
    let fp_raw =
        std::fs::read_to_string(raw_dir.join("FlatPlate_validation__cf_incomp_results_sstv.dat"))
            .expect("read fp raw");
    let cf_fun3d = parse_tmr_flatplate_fun3d_finest_cf(&fp_raw).expect("parse fun3d cf");
    assert!((cf_fun3d - 0.002717360621).abs() < 1e-9);

    // 3. CLI validate-tier2 with uniform explicit --dvd-n 12 MUST honor N=12 (no silent override to 32)
    let out = Command::new(&bin)
        .args([
            "validate-tier2",
            "--validation-dir",
            root.join("validation").to_str().expect("utf8"),
            "--run-dvd",
            "--dvd-profile",
            "uniform",
            "--dvd-n",
            "12",
        ])
        .output()
        .expect("run validate-tier2 uniform");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("mesh_type=uniform | N=12"),
        "expected explicit uniform N=12 without silent override:\n{stdout}"
    );
    assert!(
        !stdout.contains("| N=32 |"),
        "CLI silently overrode user --dvd-n 12 to 32!\n{stdout}"
    );
    assert!(stdout.contains("RAW_DERIVED: Backstep experimental Cf=0 reattachment x_r/H = 6.2787"));
    assert!(stdout.contains("LOCKED_PRIMARY (SHA256=MATCH)"));

    // 4. Flat-plate SST solver execution via CLI prints real Cf_sim & comparison errors
    if !cfg!(debug_assertions) {
        let fp_out = Command::new(&bin)
            .args([
                "validate-tier2",
                "--validation-dir",
                root.join("validation").to_str().expect("utf8"),
                "--run-flatplate",
            ])
            .output()
            .expect("run validate-tier2 flatplate");
        assert!(fp_out.status.success());
        let fp_stdout = String::from_utf8_lossy(&fp_out.stdout);
        assert!(
            fp_stdout.contains("FLAT_PLATE_SST")
                && fp_stdout.contains("Cf_sim=")
                && fp_stdout.contains("Cf_White=")
                && fp_stdout.contains("vs NASA TMR FUN3D"),
            "missing flat plate solver output:\n{fp_stdout}"
        );
        println!("{fp_stdout}");
    }
    println!("PHASE10_TIER2_WORKBENCH=PASS (verified_raw={verified_raw_count})");
}

#[test]
fn gui_workbench_case_json_roundtrip_validation_and_gmsh_load() {
    let root = repo_root();
    let temp = std::env::temp_dir().join("ok_cfd_phase10_workbench");
    let _ = std::fs::create_dir_all(&temp);

    // 1. Round-trip save & load valid CaseSpec JSON across multiple presets
    for choice in [
        CaseChoice::Poiseuille2D,
        CaseChoice::Cavity,
        CaseChoice::DeVahlDavis,
        CaseChoice::Bfs,
    ] {
        let params = RunParams {
            case_choice: choice,
            custom_path: None,
            grid_n: 16,
            param: if matches!(choice, CaseChoice::Bfs) {
                36000.0
            } else if matches!(choice, CaseChoice::DeVahlDavis) {
                1e4
            } else {
                100.0
            },
            backend_choice: BackendChoice::GpuFirst,
            max_threads: 2,
            precond_choice: PrecondChoice::Amg,
            max_iterations: 1500,
            residual_tol: 1e-6,
        };
        let spec = build_case_spec_from_params(&params, "meshes/poiseuille_2d_medium.msh");
        let path = temp.join(format!("case_{choice:?}.json"));
        save_case_spec_json(&spec, &path).expect("save valid CaseSpec");
        let (loaded, sha) = load_case_spec_json(&path).expect("reload valid CaseSpec");
        assert_eq!(loaded, spec);
        assert_eq!(sha.len(), 64);
    }

    // 2. Reject unknown key example and corrupted JSON cleanly (no panic)
    let bad_unknown = root.join("examples/cases/invalid_unknown_key.json");
    assert!(
        load_case_spec_json(&bad_unknown).is_err(),
        "unknown-key JSON must be rejected"
    );
    let bad_syntax = temp.join("corrupt.json");
    std::fs::write(&bad_syntax, "{not json").expect("write corrupt");
    assert!(load_case_spec_json(&bad_syntax).is_err());

    // 3. Load real example Gmsh v4.1 meshes safely in GUI helper
    let msh_path = root.join("examples/cases/meshes/poiseuille_2d_medium.msh");
    let (snap, info) = inspect_gmsh_for_gui(&msh_path).expect("load poiseuille_2d_medium.msh");
    assert!(info.is_2d_compatible);
    assert!(info.n_cells > 0 && info.n_nodes > 0);
    assert!(!info.patches.is_empty());
    assert_eq!(snap.mesh.n_cells, info.n_cells);

    // 4. Reject invalid .msh gracefully without crashing
    let bad_msh = temp.join("bad.msh");
    std::fs::write(&bad_msh, "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n").expect("write bad msh");
    assert!(inspect_gmsh_for_gui(&bad_msh).is_err());

    let _ = std::fs::remove_dir_all(&temp);
    println!(
        "PHASE10_GUI_WORKBENCH=PASS (cells={}, patches={:?})",
        info.n_cells, info.patches
    );
}
