//! Optional Windows PE icon embedding via `windres` (MinGW-w64).
//!
//! Gracefully skips embedding if `windres` is absent or on non-Windows targets so builds
//! remain portable across toolchains without requiring extra host installs.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn find_windres() -> Option<&'static str> {
    for candidate in ["windres", "x86_64-w64-mingw32-windres"] {
        if let Ok(out) = Command::new(candidate).arg("--version").output() {
            if out.status.success() {
                return Some(candidate);
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=ok-cfd.rc");
    println!("cargo:rerun-if-changed=../../assets/ok-cfd-icon.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let rc_path = manifest_dir.join("ok-cfd.rc");
    let ico_path = manifest_dir.join("../../assets/ok-cfd-icon.ico");
    if !rc_path.exists() || !ico_path.exists() {
        println!("cargo:warning=ok-cfd.rc or assets/ok-cfd-icon.ico missing; skipping PE icon");
        return;
    }

    let Some(windres) = find_windres() else {
        println!("cargo:warning=windres not found; skipping PE icon embedding");
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let res_obj = out_dir.join("ok-cfd-icon.o");
    let status = Command::new(windres)
        .args([
            "-i",
            rc_path.to_str().expect("utf8 rc"),
            "-O",
            "coff",
            "-o",
            res_obj.to_str().expect("utf8 out"),
        ])
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-link-arg-bin=ok-cfd={}", res_obj.display());
        }
        Ok(s) => {
            println!("cargo:warning=windres failed with status {s}; continuing without PE icon");
        }
        Err(e) => {
            println!("cargo:warning=failed to run {windres}: {e}; continuing without PE icon");
        }
    }
}
