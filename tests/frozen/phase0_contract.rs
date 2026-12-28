//! FROZEN Phase 0 contract tests — do NOT weaken or delete assertions.

use std::path::PathBuf;
use std::process::Command;

use ok_core::{
    compute_gci, sha256_file, sha256_hex, CaseSpec, ConvergenceType, GciInput, RunStatus,
    RunVerdict, TerminationReason, ValidationStatus, VerificationStatus, GCI_SAFETY_FACTOR,
};

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/cases")
}

fn load_valid_spec() -> CaseSpec {
    let path = examples_dir().join("poiseuille_2d.json");
    let (spec, _) = CaseSpec::from_json_file(&path).expect("poiseuille_2d.json must be valid");
    spec
}

#[test]
fn accepts_valid_poiseuille_case() {
    let spec = load_valid_spec();
    assert_eq!(spec.schema_version, "1.0");
    assert_eq!(spec.case_name, "poiseuille_2d_laminar");
    assert_eq!(spec.fluid.density_kg_m3, 1000.0);
    assert_eq!(spec.boundaries.len(), 5);
}

#[test]
fn rejects_unknown_key_example() {
    let path = examples_dir().join("invalid_unknown_key.json");
    let err = CaseSpec::from_json_file(&path)
        .expect_err("invalid_unknown_key.json must be rejected by deny_unknown_fields");
    assert!(
        err.to_string().contains("unknown field"),
        "expected unknown field error, got: {err}"
    );
}

#[test]
fn rejects_non_positive_and_non_finite_fluid_properties() {
    let base = load_valid_spec();

    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base.clone();
        s.fluid.density_kg_m3 = bad;
        assert!(s.validate().is_err(), "density {bad} must fail");

        let mut s = base.clone();
        s.fluid.dynamic_viscosity_pa_s = bad;
        assert!(s.validate().is_err(), "viscosity {bad} must fail");

        let mut s = base.clone();
        s.fluid.specific_heat_j_kg_k = bad;
        assert!(s.validate().is_err(), "cp {bad} must fail");

        let mut s = base.clone();
        s.fluid.thermal_conductivity_w_m_k = bad;
        assert!(s.validate().is_err(), "k {bad} must fail");
    }
}

#[test]
fn rejects_invalid_urfs_and_accepts_unit_urf() {
    let base = load_valid_spec();

    for bad in [0.0, -0.2, 1.0001, f64::NAN, f64::INFINITY] {
        let mut s = base.clone();
        s.solver.velocity_urf = bad;
        assert!(s.validate().is_err(), "velocity_urf {bad} must fail");

        let mut s = base.clone();
        s.solver.pressure_urf = bad;
        assert!(s.validate().is_err(), "pressure_urf {bad} must fail");

        let mut s = base.clone();
        s.solver.energy_urf = Some(bad);
        assert!(s.validate().is_err(), "energy_urf {bad} must fail");

        let mut s = base.clone();
        s.solver.turbulence_urf = Some(bad);
        assert!(s.validate().is_err(), "turbulence_urf {bad} must fail");
    }

    let mut ok = base;
    ok.solver.velocity_urf = 1.0;
    ok.solver.pressure_urf = 1.0;
    ok.solver.energy_urf = Some(1.0);
    ok.solver.turbulence_urf = Some(1.0);
    ok.validate().expect("URF = 1.0 must be allowed");
}

#[test]
fn sha256_is_deterministic_and_matches_nist_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let path = examples_dir().join("poiseuille_2d.json");
    let h1 = sha256_file(&path).expect("hash 1");
    let h2 = sha256_file(&path).expect("hash 2");
    assert_eq!(h1, h2);
    assert_eq!(h1.len(), 64);

    let mut mutated = std::fs::read(&path).expect("read raw");
    mutated.push(b' ');
    assert_ne!(h1, sha256_hex(&mutated));
}

#[test]
fn verdict_separates_convergence_from_validation() {
    let verdict = RunVerdict::validated_schema_only(
        "poiseuille_2d_laminar".to_owned(),
        sha256_hex(b"demo"),
        "1.0".to_owned(),
    );
    assert_eq!(verdict.overall_status, RunStatus::Pass);
    assert_eq!(verdict.termination, TerminationReason::NotRun);
    assert_eq!(verdict.verification, VerificationStatus::Unproven);
    assert_eq!(verdict.validation, ValidationStatus::Unproven);
    assert!(verdict.is_honest());

    let dishonest = RunVerdict {
        validation: ValidationStatus::Validated,
        ..verdict
    };
    assert!(!dishonest.is_honest());
}

#[test]
fn gci_recovers_exact_second_order_triplet_at_r_1_5() {
    // V = 1.0, N = 18^3, 12^3, 8^3 => exact r21 = r32 = 1.5
    let v = 1.0_f64;
    let n1 = 18_u64.pow(3);
    let n2 = 12_u64.pow(3);
    let n3 = 8_u64.pow(3);
    let h1 = (v / n1 as f64).cbrt();
    let h2 = (v / n2 as f64).cbrt();
    let h3 = (v / n3 as f64).cbrt();

    let phi_exact = 2.0_f64;
    let c = 0.4_f64;
    let phi1 = phi_exact + c * h1 * h1;
    let phi2 = phi_exact + c * h2 * h2;
    let phi3 = phi_exact + c * h3 * h3;

    let report = compute_gci(&GciInput {
        domain_volume: v,
        cells_fine: n1,
        cells_medium: n2,
        cells_coarse: n3,
        phi_fine: phi1,
        phi_medium: phi2,
        phi_coarse: phi3,
    })
    .expect("valid second-order triplet");

    assert_eq!(report.convergence_type, ConvergenceType::Monotonic);
    assert!((report.r21 - 1.5).abs() < 1e-12);
    assert!((report.r32 - 1.5).abs() < 1e-12);

    let p = report.observed_order_p.expect("p must exist");
    let phi_ext = report.phi_ext_21.expect("phi_ext must exist");
    let gci = report.gci_fine_21.expect("gci must exist");

    assert!((p - 2.0).abs() < 1e-10, "expected p=2.0, got {p}");
    assert!(
        (phi_ext - phi_exact).abs() < 1e-10,
        "expected phi_ext={phi_exact}, got {phi_ext}"
    );
    let expected_gci =
        GCI_SAFETY_FACTOR * ((phi1 - phi2).abs() / phi1.abs()) / (1.5_f64.powf(p) - 1.0);
    assert!(
        (gci - expected_gci).abs() < 1e-12,
        "expected gci={expected_gci}, got {gci}"
    );
}

#[test]
fn gci_reports_unknown_for_oscillatory_triplet() {
    let report = compute_gci(&GciInput {
        domain_volume: 1.0,
        cells_fine: 18_u64.pow(3),
        cells_medium: 12_u64.pow(3),
        cells_coarse: 8_u64.pow(3),
        phi_fine: 1.02,
        phi_medium: 0.96,
        phi_coarse: 1.08,
    })
    .expect("oscillatory triplet returns Unknown rather than error");

    assert_eq!(report.convergence_type, ConvergenceType::Unknown);
    assert!(report.observed_order_p.is_none());
    assert!(report.phi_ext_21.is_none());
    assert!(report.gci_fine_21.is_none());
}

#[test]
fn gci_rejects_refinement_ratio_below_1_3() {
    let err = compute_gci(&GciInput {
        domain_volume: 1.0,
        cells_fine: 11_u64.pow(3),
        cells_medium: 10_u64.pow(3),
        cells_coarse: 8_u64.pow(3),
        phi_fine: 2.01,
        phi_medium: 2.02,
        phi_coarse: 2.04,
    })
    .expect_err("r21 = 1.1 < 1.3 must fail");
    assert!(err.to_string().contains("1.3"));
}

#[test]
fn gci_solves_non_uniform_refinement_ratios() {
    // N = 21^3, 14^3, 10^3 => r21 = 1.5, r32 = 1.4 (both >= 1.3)
    let v = 1.0_f64;
    let n1 = 21_u64.pow(3);
    let n2 = 14_u64.pow(3);
    let n3 = 10_u64.pow(3);
    let h1 = (v / n1 as f64).cbrt();
    let h2 = (v / n2 as f64).cbrt();
    let h3 = (v / n3 as f64).cbrt();

    let phi1 = 5.0 + 0.7 * h1.powf(1.8);
    let phi2 = 5.0 + 0.7 * h2.powf(1.8);
    let phi3 = 5.0 + 0.7 * h3.powf(1.8);

    let report = compute_gci(&GciInput {
        domain_volume: v,
        cells_fine: n1,
        cells_medium: n2,
        cells_coarse: n3,
        phi_fine: phi1,
        phi_medium: phi2,
        phi_coarse: phi3,
    })
    .expect("valid non-uniform triplet");

    assert_eq!(report.convergence_type, ConvergenceType::Monotonic);
    let p = report.observed_order_p.expect("p must exist");
    assert!((p - 1.8).abs() < 1e-10, "expected p=1.8, got {p}");
}

#[test]
fn cli_validate_and_version_behave_per_contract() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let valid_path = examples_dir().join("poiseuille_2d.json");
    let invalid_path = examples_dir().join("invalid_unknown_key.json");
    let expected_sha = sha256_file(&valid_path).expect("expected sha256");

    let ok_out = Command::new(bin)
        .args(["validate", valid_path.to_str().expect("utf8 path")])
        .output()
        .expect("run ok-cfd validate valid");
    assert!(
        ok_out.status.success(),
        "expected exit 0, stderr: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(stdout.contains("PASS"), "stdout missing PASS: {stdout}");
    assert!(
        stdout.contains(&expected_sha),
        "stdout missing sha256 {expected_sha}: {stdout}"
    );

    let bad_out = Command::new(bin)
        .args(["validate", invalid_path.to_str().expect("utf8 path")])
        .output()
        .expect("run ok-cfd validate invalid");
    assert!(
        !bad_out.status.success(),
        "expected non-zero exit for unknown key"
    );
    let stderr = String::from_utf8_lossy(&bad_out.stderr);
    assert!(stderr.contains("FAILED"), "stderr missing FAILED: {stderr}");

    let ver_out = Command::new(bin)
        .arg("version")
        .output()
        .expect("run ok-cfd version");
    assert!(ver_out.status.success());
    let ver_stdout = String::from_utf8_lossy(&ver_out.stdout);
    assert!(ver_stdout.contains("ok-cfd 0.1.0"));
    assert!(ver_stdout.contains("MIT OR Apache-2.0"));
}
