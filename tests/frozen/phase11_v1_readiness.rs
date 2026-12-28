//! Phase 11 (`v1.0.0-rc1`) readiness & regression tests:
//! 1. Flat-plate `Re_x_sim` vs `Re_x_ref` alignment (`Re_unit=5e6, x_ref=0.970084 => Re_x=4.850e6`)
//!    and strict separation of `CodeToCodeParity (FUN3D SST/SST-V)` from experimental `Validated`.
//! 2. Real `--run-bfs` execution compared honestly against raw experimental `6.2787`.
//! 3. GUI visual/numeric fixes: single-shaped `همگرا شده` (never double-shaped `هدش ارگمه`),
//!    `.msh` button extension stays LTR, `V&V Matrix` footer uses `wrap_and_shape_rtl`,
//!    uniform physical `(x, y)` `Vectors` binning on stretched `BFS` mesh, and `tol_req`/`tol_eff`
//!    reporting without silent `1e-5` clamp.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

use ok_core::{
    compare_code_to_code_scalar, sha256_file, verify_dataset_source_hash, Tier2Verdict,
    ValidationDataset,
};
use ok_gui::advisor::backend_explanation;
use ok_gui::app::{format_finished_status, format_tol_label, format_vv_tier3_footer};
use ok_gui::fa_bidi::shape_rtl;
use ok_gui::i18n::Lang;
use ok_gui::viewport::select_uniform_vector_indices;
use ok_gui::worker::{BackendChoice, CaseChoice};
use ok_mesh::generate_bfs_2d;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn flat_plate_rex_alignment_and_code_to_code_parity_label() {
    let root = repo_root();
    let fp_ds = ValidationDataset::from_json_file(
        &root.join("validation/datasets/nasa_tmr_flatplate_sstv_locked.json"),
    )
    .expect("fp locked dataset");
    let fp_sha = verify_dataset_source_hash(&fp_ds, &root);
    assert_eq!(fp_sha, fp_ds.sha256);

    // 1. Misaligned Re_x (2.448e6 vs 4.850e6) MUST fail as MISALIGNED_REX (never Validated or Parity)
    let bad = compare_code_to_code_scalar(
        &fp_ds,
        5.0e6,
        "Cf_at_x_0.970084",
        0.002955,
        2.448e6,
        4.850_420e6,
        fp_sha.as_deref(),
    );
    assert_eq!(bad.verdict, Tier2Verdict::Failed);
    assert!(
        bad.note.contains("MISALIGNED_REX"),
        "expected MISALIGNED_REX, got: {}",
        bad.note
    );

    // 2. Aligned Re_x yields CodeToCodeParity (NEVER experimental `Validated`)
    let ok = compare_code_to_code_scalar(
        &fp_ds,
        5.0e6,
        "Cf_at_x_0.970084",
        0.00275,
        4.85e6,
        4.850_420e6,
        fp_sha.as_deref(),
    );
    assert_eq!(ok.verdict, Tier2Verdict::CodeToCodeParity);
    assert_ne!(ok.verdict, Tier2Verdict::Validated);
    assert_eq!(ok.verdict.as_label(), "CodeToCodeParity (FUN3D SST/SST-V)");

    // 3. Live CLI checks in release profile: aligned flat-plate Re_x & real BFS vs 6.2787
    if !cfg!(debug_assertions) {
        let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));
        let out = Command::new(&bin)
            .args([
                "validate-tier2",
                "--validation-dir",
                root.join("validation").to_str().expect("utf8"),
                "--run-flatplate",
                "--run-bfs",
                "--bfs-n",
                "18",
            ])
            .output()
            .expect("validate-tier2 phase11");
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        assert!(stdout.contains("Re_x_sim=") && stdout.contains("Re_x_ref=4.850e6"));
        assert!(stdout.contains("x_sim=") && stdout.contains("x_ref=0.970084"));
        assert!(!stdout.contains("MISALIGNED_REX"));
        assert!(stdout.contains("CODE_TO_CODE_PARITY"));
        assert!(stdout.contains("BFS_SST") && stdout.contains("xr/H_exp=6.2787"));
        assert!(stdout.contains("tol_eff="));
        // Double check raw hash integrity
        let bfs_raw = root.join("validation/datasets/raw/Backstep_validation__cf.exp.dat");
        assert_eq!(
            sha256_file(&bfs_raw).expect("hash"),
            "cd9b6434b7956bc58e859de6af654cd7f891e25303babf1dd8633d6c58f74276"
        );
    }
    println!("PHASE11_VALIDATION_SCIENTIFIC=PASS");
}

#[test]
fn gui_persian_status_typography_vectors_and_tol_checks() {
    // 1. Finished Persian status must be shaped EXACTLY ONCE (matches single shape_rtl("همگرا شده"))
    let status_fa = format_finished_status(Lang::Fa, "Converged", 63, 32.8);
    let expected_term = shape_rtl("همگرا شده");
    let double_shaped_bug = shape_rtl(&expected_term);
    assert!(
        status_fa.contains(&expected_term),
        "expected properly shaped `همگرا شده` ({expected_term:?}), got: {status_fa:?}"
    );
    assert!(
        !status_fa.contains("همگرا شده"),
        "raw unshaped Persian leaked: {status_fa:?}"
    );
    assert_ne!(
        status_fa, double_shaped_bug,
        "double-shaping regression detected: {status_fa:?}"
    );
    assert!(status_fa.contains("32.8 ms") && status_fa.contains("63"));

    let status_en = format_finished_status(Lang::En, "Converged", 63, 32.8);
    assert_eq!(status_en, "Converged | 63 iters | 32.8 ms");

    // 2. `.msh` button keeps extension dot strictly in LTR order (never `msh.`)
    let btn_fa = shape_rtl("بارگذاری فایل .msh");
    assert!(
        btn_fa.contains(".msh"),
        "expected intact `.msh` extension in Persian label, got: {btn_fa:?}"
    );
    assert!(
        !btn_fa.contains("msh."),
        "reversed `msh.` regression in Persian label: {btn_fa:?}"
    );

    // 3. Smart Advisor Poiseuille Persian text avoids dangling `(<` split
    let adv_fa = backend_explanation(
        Lang::Fa,
        CaseChoice::Poiseuille2D,
        16,
        BackendChoice::GpuFirst,
        false,
    );
    assert!(
        adv_fa.contains("50,000") && !adv_fa.contains("(<"),
        "expected readable `کمتر از 50,000` without `(<`, got: {adv_fa:?}"
    );

    // 4. V&V Matrix Tier 3 footer wraps and shapes Persian cleanly
    let footer_fa = format_vv_tier3_footer(Lang::Fa);
    assert!(
        footer_fa.contains("Tier 3")
            && footer_fa.contains("OpenFOAM")
            && footer_fa.contains("ok-cfd validate-tier2")
            && footer_fa.contains("BLOCKED"),
        "unexpected V&V footer shaping: {footer_fa:?}"
    );
    assert!(footer_fa.contains(&shape_rtl("لایه")));

    // 5. Uniform physical (x, y) vector sampling avoids columnar piling on stretched BFS mesh
    let bfs = generate_bfs_2d(1.0, 2.0, 2.0, 18.0, 9, 54, 18, 18, 1.2).expect("bfs mesh");
    let x_min = bfs
        .cell_centers_x
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let x_max = bfs
        .cell_centers_x
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let y_min = bfs
        .cell_centers_y
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let y_max = bfs
        .cell_centers_y
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let cols = 20_usize;
    let rows = 8_usize;
    let selected = select_uniform_vector_indices(
        &bfs.cell_centers_x,
        &bfs.cell_centers_y,
        x_min,
        x_max,
        y_min,
        y_max,
        cols,
        rows,
    );
    assert!(!selected.is_empty() && selected.len() <= cols * rows);
    let mut per_col: HashMap<usize, usize> = HashMap::new();
    let dx = (x_max - x_min).max(1e-12);
    for idx in selected {
        let bx = ((((bfs.cell_centers_x[idx] - x_min) / dx).clamp(0.0, 0.999_999) * cols as f64)
            .floor() as usize)
            .min(cols - 1);
        *per_col.entry(bx).or_insert(0) += 1;
    }
    assert!(
        per_col.len() >= 18,
        "expected vectors spread across nearly all columns, got {} columns",
        per_col.len()
    );
    assert!(
        per_col.values().all(|&cnt| cnt <= rows),
        "column overflow detected: {per_col:?}"
    );

    // 6. tol / tol_eff formatting consistency
    assert_eq!(format_tol_label(1e-6, 1e-6), "tol=1.0e-6");
    let diff = format_tol_label(1e-6, 1e-5);
    assert!(diff.contains("tol_req=1.0e-6") && diff.contains("tol_eff=1.0e-5"));

    println!("PHASE11_GUI_FIXES=PASS");
}
