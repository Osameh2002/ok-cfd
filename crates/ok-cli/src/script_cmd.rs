//! Reproducible, sandboxed `.okscript` batch runner (`ok-cfd script <file.okscript>`).
//! Executes ONLY the 7 validated allowlist commands in-process — zero shell spawns.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use ok_core::{sha256_hex, CaseSpec};
use ok_io::{load_okscript_file, write_compare_outputs, ScriptCommandKind};

use crate::{airfoil_cmd, cht_cmd, compressible_cmd, multiphysics_cmd, sweep_cmd};

const RELEASE_LABEL: &str = "v1.1.0";

fn flag_val<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == key {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn resolve_path(base: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

pub fn run_script_command(script_path: &Path) -> ExitCode {
    let steps = match load_okscript_file(script_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SCRIPT_REJECTED: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let t_total = Instant::now();
    println!(
        "SCRIPT_START file={} steps={}",
        script_path.display(),
        steps.len()
    );

    for (idx, step) in steps.iter().enumerate() {
        let t0 = Instant::now();
        println!(
            "SCRIPT_STEP [{}/{}] line={} cmd={} args={:?}",
            idx + 1,
            steps.len(),
            step.line_no,
            step.kind.as_str(),
            step.args
        );
        let rc = match step.kind {
            ScriptCommandKind::Validate => {
                let Some(raw_path) = step.args.first() else {
                    eprintln!(
                        "SCRIPT_FAIL line={}: validate requires <path>",
                        step.line_no
                    );
                    return ExitCode::FAILURE;
                };
                let p = resolve_path(&cwd, raw_path);
                match CaseSpec::from_json_file(&p) {
                    Ok((spec, bytes)) => {
                        println!(
                            "SCRIPT_VALIDATE_OK case={} sha256={}",
                            spec.case_name,
                            sha256_hex(&bytes)
                        );
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("SCRIPT_FAIL line={}: {e}", step.line_no);
                        ExitCode::FAILURE
                    }
                }
            }
            ScriptCommandKind::Sweep => {
                let case = flag_val(&step.args, "--case").unwrap_or("poiseuille");
                let param = flag_val(&step.args, "--param").unwrap_or("n");
                let values = flag_val(&step.args, "--values").unwrap_or("10,14");
                let out = flag_val(&step.args, "--out-dir").unwrap_or("tmp/script_sweep");
                let base_n = flag_val(&step.args, "--base-n")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(14);
                let base_p = flag_val(&step.args, "--base-param")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(100.0);
                sweep_cmd::run_sweep_command(
                    case,
                    param,
                    values,
                    &resolve_path(&cwd, out),
                    base_n,
                    base_p,
                    1000,
                    1e-6,
                )
            }
            ScriptCommandKind::Airfoil => {
                let naca = flag_val(&step.args, "--naca").unwrap_or("0012");
                let aoa = flag_val(&step.args, "--aoa").and_then(|v| v.parse().ok());
                let polar = flag_val(&step.args, "--polar").map(str::to_owned);
                let re = flag_val(&step.args, "--re")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(500.0);
                let model = flag_val(&step.args, "--model").unwrap_or("laminar");
                let out = flag_val(&step.args, "--out-dir").unwrap_or("tmp/script_airfoil");
                airfoil_cmd::run_airfoil_command(
                    naca,
                    aoa,
                    polar,
                    re,
                    model,
                    28,
                    16,
                    12,
                    1.6,
                    false,
                    &resolve_path(&cwd, out),
                    600,
                    1e-5,
                )
            }
            ScriptCommandKind::Cht => {
                let preset = flag_val(&step.args, "--preset").unwrap_or("composite-wall");
                let fluid = flag_val(&step.args, "--fluid").unwrap_or("water_20c");
                let solid = flag_val(&step.args, "--solid").unwrap_or("carbon_steel");
                let ins = flag_val(&step.args, "--insulation").unwrap_or("polyurethane_foam");
                let out = flag_val(&step.args, "--out-dir").unwrap_or("tmp/script_cht");
                cht_cmd::run_cht_command(preset, fluid, solid, ins, &resolve_path(&cwd, out))
            }
            ScriptCommandKind::Compressible => {
                let preset = flag_val(&step.args, "--preset").unwrap_or("sod");
                let flux = flag_val(&step.args, "--flux").unwrap_or("hllc");
                let scheme = flag_val(&step.args, "--scheme").unwrap_or("muscl");
                let n = flag_val(&step.args, "--n")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(100);
                let gamma = flag_val(&step.args, "--gamma")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1.4);
                let t_end = flag_val(&step.args, "--t-end")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.2);
                let pb = flag_val(&step.args, "--pb-ratio").and_then(|v| v.parse().ok());
                let out = flag_val(&step.args, "--out-dir").unwrap_or("tmp/script_comp");
                compressible_cmd::run_compressible_command(
                    preset,
                    flux,
                    scheme,
                    n,
                    gamma,
                    t_end,
                    pb,
                    &resolve_path(&cwd, out),
                )
            }
            ScriptCommandKind::Multiphysics => {
                let preset = flag_val(&step.args, "--preset").unwrap_or("porous-darcy");
                let out = flag_val(&step.args, "--out-dir").unwrap_or("tmp/script_multi");
                let lang = flag_val(&step.args, "--lang").unwrap_or("fa");
                multiphysics_cmd::run_multiphysics_command(preset, &resolve_path(&cwd, out), lang)
            }
            ScriptCommandKind::Compare => {
                if step.args.len() < 2 {
                    eprintln!(
                        "SCRIPT_FAIL line={}: compare requires <a> <b> [--out <dir>]",
                        step.line_no
                    );
                    return ExitCode::FAILURE;
                }
                let a = resolve_path(&cwd, &step.args[0]);
                let b = resolve_path(&cwd, &step.args[1]);
                let out = flag_val(&step.args, "--out")
                    .or_else(|| flag_val(&step.args, "--out-dir"))
                    .unwrap_or("tmp/script_compare");
                match write_compare_outputs(&a, &b, &resolve_path(&cwd, out), RELEASE_LABEL) {
                    Ok((_, fa, en)) => {
                        println!("SCRIPT_COMPARE_OK fa={} en={}", fa.display(), en.display());
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("SCRIPT_FAIL line={}: {e}", step.line_no);
                        ExitCode::FAILURE
                    }
                }
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "SCRIPT_STEP_DONE [{}/{}] elapsed_ms={ms:.1}",
            idx + 1,
            steps.len()
        );
        if rc != ExitCode::SUCCESS {
            eprintln!("SCRIPT_ABORTED at line {}", step.line_no);
            return ExitCode::FAILURE;
        }
    }

    println!(
        "SCRIPT_DONE=PASS steps={} total_ms={:.1}",
        steps.len(),
        t_total.elapsed().as_secs_f64() * 1000.0
    );
    ExitCode::SUCCESS
}
