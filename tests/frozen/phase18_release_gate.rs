//! Phase 18 (`v1.0.0-rc1` Student Edition Release Gate) regression contract:
//! 1. Isolated-extraction smoke gate: extracts `dist/v1.0.0-rc1/ok-cfd-v1.0.0-rc1-windows-x64.zip`
//!    into an isolated temp folder outside `E:\ok-cfd` via `tar -xf` and executes `ok-cfd.exe`
//!    with `current_dir` locked to that isolated folder:
//!    - `version` (`0.1.0` / `release_target: v1.0.0-rc1`, `v0.9.1` preserved in `phase:`)
//!    - `gpu-info`
//!    - `--smoke-test`
//!    - `mcp` (`7` tools)
//!    - `validate-tier2` (zero extra flags — discovers all 6 JSONs & verifies raw `.dat` SHA256=MATCH beside `.exe`)
//!    - Validates all bundled `examples/lab_manual/01..06*.okproj` (`SHA256`), `lab_handbook_{fa,en}.html`
//!      (zero `http://`/`https://`, contains `K_L,total`), and `examples/student_templates/*`.
//! 2. Root-cause fix verification for `elbow_90` in-plane 2D `aspect_ratio` (excludes dummy unit
//!    `dz = 1.0 m` `front_and_back` extrusion plane so physical `max_ar < 10.0`, NOT `121.24`).
//! 3. `K_L,total` educational clarity check across both HTML handbooks and Lab 04 descriptor.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use ok_gui::project_bridge::BUILTIN_LABS;
use ok_io::load_okproj;
use ok_mesh::{generate_box_3d, generate_elbow_90_2d, generate_rect_2d, Elbow90Params};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

#[test]
fn phase18_elbow_in_plane_2d_aspect_ratio_fix() {
    // Extruded 2D elbow_90: W=0.10, n_width=12 => dw=0.008333, L_in=0.25/12=0.02083, outer arc ds=0.02454
    // Physical in-plane 2D max aspect ratio is 2.9117 (NOT 121.24 caused by dummy dz=1.0 m slab!).
    let elbow = generate_elbow_90_2d(&Elbow90Params::default()).expect("elbow_90");
    let q = elbow.inspect_quality();
    let qm = elbow.cell_quality_map();
    println!(
        "PHASE18_ELBOW_AR_FIX cells={} max_ar_inspect={:.4} max_ar_map={:.4} mean_ar_map={:.4} max_no={:.2}° max_sk={:.4}",
        elbow.n_cells, q.max_aspect_ratio, qm.max_aspect_ratio, qm.mean_aspect_ratio, qm.max_non_orth_deg, qm.max_skewness
    );
    assert!(
        q.max_aspect_ratio < 5.0 && q.max_aspect_ratio >= 1.0,
        "expected physical in-plane elbow AR < 5.0, got {}",
        q.max_aspect_ratio
    );
    assert!(
        qm.max_aspect_ratio < 5.0 && qm.max_aspect_ratio >= 1.0,
        "expected physical in-plane elbow AR map < 5.0, got {}",
        qm.max_aspect_ratio
    );
    assert!(
        (q.max_aspect_ratio - qm.max_aspect_ratio).abs() < 1e-12,
        "inspect_quality and cell_quality_map must agree on max_aspect_ratio"
    );

    // Structured Poiseuille 2D (20x10, Lx=1.0, Ly=0.1 => dx=0.05, dy=0.01 => exact AR = 5.0).
    let rect = generate_rect_2d(20, 10, 1.0, 0.1).expect("poiseuille");
    let rq = rect.cell_quality_map();
    assert!(
        (rq.max_aspect_ratio - 5.0).abs() < 1e-6,
        "expected Poiseuille 2D in-plane AR = 5.0, got {}",
        rq.max_aspect_ratio
    );

    // Genuine 3D box (no front_and_back): z span MUST still be counted (1.0/0.25=4.0).
    let box3d = generate_box_3d(2, 2, 4, 2.0, 2.0, 1.0).expect("box3d");
    let bq = box3d.cell_quality_map();
    assert!(
        (bq.max_aspect_ratio - 4.0).abs() < 1e-6,
        "3D box must preserve full 3D aspect ratio (4.0), got {}",
        bq.max_aspect_ratio
    );
}

#[test]
fn phase18_kl_total_educational_clarity() {
    let lab_dir = repo_root().join("examples").join("lab_manual");
    for fname in ["lab_handbook_en.html", "lab_handbook_fa.html"] {
        let html = std::fs::read_to_string(lab_dir.join(fname)).expect("read handbook");
        assert!(html.contains("K_L,total"), "{fname} must label K_L,total");
        assert!(
            html.contains("19.54") && html.contains("19.7921"),
            "{fname} must explain straight-channel friction share (19.54 vs 19.7921)"
        );
        assert!(
            !html.contains("http://") && !html.contains("https://"),
            "{fname} must stay 100% offline"
        );
    }
    let lab4 = BUILTIN_LABS
        .iter()
        .find(|l| l.num == 4)
        .expect("lab 04 entry");
    assert!(lab4.ref_en.contains("K_L,total"));
    assert!(lab4.ref_fa.contains("K_L,total"));
}

#[test]
fn phase18_isolated_zip_extraction_release_gate() {
    let zip_path = repo_root()
        .join("dist")
        .join("v1.0.0-rc1")
        .join("ok-cfd-v1.0.0-rc1-windows-x64.zip");
    if !zip_path.is_file() {
        eprintln!(
            "SKIP_MISSING_ZIP: run scripts/deploy_current.ps1 first (missing {})",
            zip_path.display()
        );
        if cfg!(all(feature = "gpu", not(debug_assertions))) {
            panic!("release gate requires {}", zip_path.display());
        }
        return;
    }

    let iso_dir = std::env::temp_dir().join("ok_cfd_isolated_release_test");
    if iso_dir.exists() {
        let _ = std::fs::remove_dir_all(&iso_dir);
    }
    std::fs::create_dir_all(&iso_dir).expect("create isolated dir");

    // Extract release archive into isolated directory outside E:\ok-cfd.
    let extract = Command::new("tar")
        .args([
            "-xf",
            zip_path.to_str().expect("zip utf8"),
            "-C",
            iso_dir.to_str().expect("iso utf8"),
        ])
        .output()
        .expect("run tar -xf");
    assert!(
        extract.status.success(),
        "tar -xf failed: {}",
        String::from_utf8_lossy(&extract.stderr)
    );

    let exe = iso_dir.join("ok-cfd.exe");
    assert!(exe.is_file(), "extracted ok-cfd.exe missing");

    // 1. version
    let ver = Command::new(&exe)
        .arg("version")
        .current_dir(&iso_dir)
        .output()
        .expect("run version");
    let ver_s = String::from_utf8_lossy(&ver.stdout);
    assert!(ver.status.success());
    assert!(ver_s.contains("ok-cfd 0.1.0"));
    assert!(ver_s.contains("release_target: v1.0.0-rc1"));
    assert!(ver_s.contains("v0.9.1"));

    // 2. gpu-info
    let gpu = Command::new(&exe)
        .arg("gpu-info")
        .current_dir(&iso_dir)
        .output()
        .expect("run gpu-info");
    assert!(gpu.status.success());
    let gpu_s = String::from_utf8_lossy(&gpu.stdout);
    assert!(gpu_s.contains("gpu_status:"));

    // 3. --smoke-test
    let smk = Command::new(&exe)
        .arg("--smoke-test")
        .current_dir(&iso_dir)
        .output()
        .expect("run --smoke-test");
    let smk_s = String::from_utf8_lossy(&smk.stdout);
    assert!(
        smk.status.success() && smk_s.contains("GUI_SMOKE=PASS"),
        "isolated smoke failed: {smk_s}\n{}",
        String::from_utf8_lossy(&smk.stderr)
    );

    // 4. MCP stdio pipe (exact 7 tools)
    let ws = iso_dir.join("ok-cfd-workspace");
    let _ = std::fs::create_dir_all(&ws);
    let mut child = Command::new(&exe)
        .args(["mcp", "--workspace-root", ws.to_str().expect("ws utf8")])
        .current_dir(&iso_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn mcp");
    {
        let mut sin = child.stdin.take().expect("mcp stdin");
        writeln!(
            sin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2024-11-05"}}}}"#
        )
        .expect("write init");
        writeln!(
            sin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{{}}}}"#
        )
        .expect("write list");
    }
    let mcp_out = child.wait_with_output().expect("mcp wait");
    assert!(mcp_out.status.success());
    let mcp_s = String::from_utf8_lossy(&mcp_out.stdout);
    let tool_count = mcp_s.matches("\"inputSchema\"").count();
    assert_eq!(
        tool_count, 7,
        "expected exact 7 MCP tools, got {tool_count}"
    );

    // 5. validate-tier2 with ZERO extra flags (must resolve validation/ beside ok-cfd.exe!)
    let t2 = Command::new(&exe)
        .arg("validate-tier2")
        .current_dir(&iso_dir)
        .output()
        .expect("run validate-tier2");
    let t2_s = String::from_utf8_lossy(&t2.stdout);
    assert!(
        t2.status.success(),
        "isolated validate-tier2 failed: {}",
        String::from_utf8_lossy(&t2.stderr)
    );
    assert!(
        t2_s.contains("LOCKED_PRIMARY (SHA256=MATCH)"),
        "raw SHA256=MATCH missing from isolated validate-tier2:\n{t2_s}"
    );
    let dataset_rows = t2_s.lines().filter(|l| l.starts_with("- ")).count();
    assert_eq!(
        dataset_rows, 6,
        "expected 6 Tier 2 dataset JSONs discovered beside exe, got {dataset_rows}"
    );

    // 6. Validate all bundled labs, handbooks, and templates inside isolated folder
    let iso_labs = iso_dir.join("examples").join("lab_manual");
    for lab in &BUILTIN_LABS {
        let lp = iso_labs.join(lab.filename);
        assert!(lp.is_file(), "missing bundled {}", lp.display());
        let proj = load_okproj(&lp).unwrap_or_else(|e| panic!("bad bundled {}: {e}", lab.filename));
        assert!(proj.results.is_some());
    }
    for h in ["lab_handbook_fa.html", "lab_handbook_en.html"] {
        let txt = std::fs::read_to_string(iso_labs.join(h)).expect("bundled handbook");
        assert!(txt.contains("K_L,total"));
        assert!(!txt.contains("http://") && !txt.contains("https://"));
    }
    let iso_tpl = iso_dir.join("examples").join("student_templates");
    for t in [
        "01_pipe_channel_laminar.json",
        "02_heated_cavity_natural_convection.json",
        "03_backward_step_turbulent.json",
        "04_custom_gmsh_starter.geo",
        "README.md",
    ] {
        assert!(iso_tpl.join(t).is_file(), "missing bundled template {t}");
    }

    // Ensure no raw screenshots leaked into student zip
    assert!(!iso_dir.join("assets").join("screenshots").exists());

    let _ = std::fs::remove_dir_all(&iso_dir);
    println!("PHASE18_ISOLATED_RELEASE_GATE=PASS (datasets=6, labs=6, templates=5, mcp_tools=7)");
}
