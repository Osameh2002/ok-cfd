//! FROZEN Phase 7 (`v0.9.1`) contract tests:
//! - Unified single binary `ok-cfd.exe` (CPU + GPU + GUI + CLI + MCP) & real Windows `stdio` pipe
//! - Persian shaping fixes (`100%`, ZWNJ, `هٔ`, multi-word LTR), natural copy, & fixed `LEFT` layout
//! - AI & Agent Hub (`MCP Connect` JSON + self-test + offline `TcpListener` BYOK mock, zero key leaks)
//! - Integrated `--smoke-test` (`wgpu`, clean `GCI` format without `Some(...)`, temp-dir exports)

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;

use serde_json::{json, Value};

#[test]
fn unified_binary_cli_gpu_and_mcp_stdio_pipe() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_ok-cfd"));

    // 1. Version keeps internal 0.1.0 for frozen Phase 0 contract and reports v0.9.1 target
    let ver = Command::new(&bin)
        .arg("version")
        .output()
        .expect("ok-cfd version");
    assert!(ver.status.success());
    let ver_out = String::from_utf8_lossy(&ver.stdout);
    assert!(ver_out.contains("ok-cfd 0.1.0"), "ver: {ver_out}");
    assert!(ver_out.contains("MIT OR Apache-2.0"), "ver: {ver_out}");
    assert!(ver_out.contains("v0.9.1"), "ver: {ver_out}");

    // 2. gpu-info must be AVAILABLE or honestly BLOCKED (never DISABLED in unified binary)
    let gi = Command::new(&bin)
        .arg("gpu-info")
        .output()
        .expect("ok-cfd gpu-info");
    assert!(gi.status.success());
    let gi_out = String::from_utf8_lossy(&gi.stdout);
    println!("GPU_INFO_7:\n{gi_out}");
    assert!(
        gi_out.contains("AVAILABLE") || gi_out.contains("BLOCKED"),
        "unified binary must include GPU backend: {gi_out}"
    );
    assert!(
        !gi_out.contains("DISABLED"),
        "unified binary must not be DISABLED"
    );

    // 3. Smart threshold: 640-cell poiseuille with --backend auto --gpu-first -> CPU AMG
    let case_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/cases/poiseuille_2d.json");
    let out_vtu = std::env::temp_dir().join("ok_cfd_phase7_poiseuille.vtu");
    let run_out = Command::new(&bin)
        .args([
            "run",
            case_path.to_str().expect("utf8 case"),
            "--out",
            out_vtu.to_str().expect("utf8 out"),
            "--backend",
            "auto",
            "--gpu-first",
            "--max-threads",
            "2",
        ])
        .output()
        .expect("ok-cfd run");
    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let r_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(r_stdout.contains("[threads] rayon max_threads=2"));
    assert!(
        r_stdout.contains("CPU (f64, Amg) — auto/gpu-first threshold"),
        "unexpected routing: {r_stdout}"
    );
    let mass_val: f64 = r_stdout
        .lines()
        .find(|l| l.starts_with("mass_imbalance:"))
        .expect("mass line")
        .split(':')
        .nth(1)
        .expect("mass val")
        .trim()
        .parse()
        .expect("parse mass");
    assert!(mass_val < 1e-8);
    let _ = std::fs::remove_file(&out_vtu);

    // 4. Real stdin/stdout pipe test for `ok-cfd.exe mcp`
    let ws_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let count = ok_gui::ai_hub::run_mcp_self_test(&bin, &ws_root).expect("MCP stdio pipe test");
    assert_eq!(count, 7, "expected 7 MCP tools over stdio pipe");
    println!("MCP_STDIO_PIPE_7=PASS (tools={count})");
}

#[test]
fn persian_shaping_localization_and_fixed_layout_contract() {
    use ok_gui::fa_bidi::shape_rtl;
    use ok_gui::i18n::{sidebar_is_left, Lang, FIXED_SIDEBAR_SIDE};

    assert_eq!(FIXED_SIDEBAR_SIDE, "LEFT");
    assert!(sidebar_is_left(Lang::En));
    assert!(sidebar_is_left(Lang::Fa));

    let p = shape_rtl("رندر ۱۰۰٪ GPU (wgpu)");
    assert!(p.contains("100%"), "100% broken: {p}");
    assert!(
        !p.contains('٪') && !p.contains("۰۰۱"),
        "percent reversed: {p}"
    );

    let step = shape_rtl("پلهٔ پس‌رو (BFS)");
    assert!(!step.contains('\u{200C}') && !step.contains('\u{0654}') && !step.contains('ء'));
    assert!(step.contains("BFS"));

    let threads = shape_rtl("رشته‌های CPU");
    assert!(!threads.contains('\u{200C}') && threads.contains("CPU"));

    let dvd = shape_rtl("حفره حرارتی (De Vahl Davis)");
    assert!(dvd.contains("De Vahl Davis"), "LTR reversed: {dvd}");

    let gci = shape_rtl(
        "گزارش GCI برای Cavity (Re=100، مش 24/36/54): مرتبه p = 1.94 | خطای مش GCI = 0.80%",
    );
    assert!(gci.contains("0.80%") && gci.contains("24/36/54") && gci.contains("Re=100"));

    assert_ne!(Lang::Fa.ready(), "Ready");
    assert_ne!(Lang::Fa.termination_label("Converged"), "Converged");
    assert_ne!(Lang::Fa.termination_label("NotRun"), "NotRun");
    assert!(!Lang::Fa.case_label("de_vahl_davis").contains("دو وال"));
}

fn read_full_http_request(stream: &mut std::net::TcpStream) -> String {
    let mut data = Vec::with_capacity(16384);
    let mut chunk = [0_u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: usize = 0;
    loop {
        let n = stream.read(&mut chunk).expect("read req");
        if n == 0 {
            break;
        }
        data.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                let end = pos + 4;
                header_end = Some(end);
                let hdr = String::from_utf8_lossy(&data[..end]);
                for line in hdr.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if data.len() >= end + content_len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&data).into_owned()
}

#[test]
fn ai_hub_mcp_configs_and_offline_byok_mock_zero_key_leak() {
    use ok_gui::ai_hub::{
        build_mcp_config_json, run_byok_turn, AiWorkerMsg, ByokRequest, McpClientKind, SecretKey,
    };

    // 1. Validate MCP Connect JSON across all 6 clients + control-char rejection
    for client in McpClientKind::ALL {
        let j = build_mcp_config_json(client, "E:\\ok-cfd\\ok-cfd.exe", "E:\\ok-cfd")
            .expect("mcp config json");
        let parsed: Value = serde_json::from_str(&j).expect("valid json");
        assert!(parsed.is_object());
    }
    assert!(build_mcp_config_json(McpClientKind::Cursor, "", "E:\\ok-cfd").is_err());
    assert!(build_mcp_config_json(McpClientKind::Cursor, "ok-cfd\n.exe", "E:\\ok-cfd").is_err());

    // 2. SecretKey Debug redaction
    let mut secret = SecretKey::default();
    let raw_key = "sk-SUPER-SECRET-TEST-KEY-987654";
    secret.as_mut_string().push_str(raw_key);
    let dbg = format!("{secret:?}");
    assert!(!dbg.contains(raw_key), "SecretKey leaked in Debug: {dbg}");
    assert_eq!(dbg, "<redacted>");

    // 3. Offline local OpenAI-compat mock server: Round 1 tool call (extract_qoi) -> Round 2 answer
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let addr = listener.local_addr().expect("local addr");
    let server_handle = std::thread::spawn(move || {
        for round in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let req_text = read_full_http_request(&mut stream);
            assert!(
                req_text.contains("Authorization: Bearer sk-SUPER-SECRET-TEST-KEY-987654")
                    || req_text
                        .to_ascii_lowercase()
                        .contains("authorization: bearer sk-super-secret-test-key-987654"),
                "missing auth header in mock request"
            );
            let body = if round == 0 {
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_qoi_1",
                                "type": "function",
                                "function": {
                                    "name": "extract_qoi",
                                    "arguments": "{}"
                                }
                            }]
                        }
                    }]
                })
            } else {
                // Verify real live snapshot data was returned as tool output!
                assert!(
                    req_text.contains("2.2744"),
                    "round 2 missing tool snapshot value 2.2744"
                );
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Snapshot reports Nu_hot=2.2744 and Validation=Unproven."
                        }
                    }]
                })
            };
            let body_s = body.to_string();
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            stream.write_all(http.as_bytes()).expect("write resp");
        }
    });

    let (tx, rx) = mpsc::channel();
    let mut req = ByokRequest {
        base_url: format!("http://{addr}/v1"),
        model: "mock-model".to_owned(),
        api_key: secret.clone(),
        requires_key: true,
        workspace_root: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .display()
            .to_string(),
        snapshot_json: json!({
            "case": "De Vahl Davis",
            "Nu_hot": 2.2744,
            "validation": "Unproven"
        }),
        messages: vec![json!({ "role": "user", "content": "check qoi" })],
    };
    run_byok_turn(&mut req, &tx);
    server_handle.join().expect("mock server thread");

    let mut saw_tool = false;
    let mut saw_reply = false;
    while let Ok(msg) = rx.try_recv() {
        let s = format!("{msg:?}");
        assert!(
            !s.contains(raw_key),
            "API key leaked in worker message: {s}"
        );
        match msg {
            AiWorkerMsg::ToolNote(t) if t.contains("extract_qoi") => saw_tool = true,
            AiWorkerMsg::AssistantReply(r) if r.contains("2.2744") && r.contains("Unproven") => {
                saw_reply = true
            }
            AiWorkerMsg::Error(e) => panic!("unexpected mock error: {e}"),
            _ => {}
        }
    }
    assert!(saw_tool && saw_reply, "expected tool call + final reply");

    // 4. Heavy tool approval gate (`run_solver` must pause for explicit UI approval)
    let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind mock 2");
    let addr2 = listener2.local_addr().expect("addr 2");
    let h2 = std::thread::spawn(move || {
        let (mut stream, _) = listener2.accept().expect("accept 2");
        let _ = read_full_http_request(&mut stream);
        let body_s = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_run_1",
                        "type": "function",
                        "function": {
                            "name": "run_solver",
                            "arguments": "{\"case\":\"cavity\",\"n\":16}"
                        }
                    }]
                }
            }]
        })
        .to_string();
        let http = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
            body_s.len()
        );
        stream.write_all(http.as_bytes()).expect("write resp 2");
    });
    let (tx2, rx2) = mpsc::channel();
    let mut req2 = ByokRequest {
        base_url: format!("http://{addr2}/v1"),
        model: "mock".to_owned(),
        api_key: secret.clone(),
        requires_key: true,
        workspace_root: ".".to_owned(),
        snapshot_json: json!({}),
        messages: vec![json!({ "role": "user", "content": "run cavity" })],
    };
    run_byok_turn(&mut req2, &tx2);
    h2.join().expect("mock 2");
    match rx2.recv().expect("approval msg") {
        AiWorkerMsg::NeedsApproval(p) => assert_eq!(p.name, "run_solver"),
        other => panic!("expected NeedsApproval for heavy tool, got {other:?}"),
    }

    // 5. Offline error path redacts key cleanly
    let (tx3, rx3) = mpsc::channel();
    let mut req3 = ByokRequest {
        base_url: "http://127.0.0.1:1/v1".to_owned(),
        model: "mock".to_owned(),
        api_key: secret,
        requires_key: true,
        workspace_root: ".".to_owned(),
        snapshot_json: json!({}),
        messages: vec![json!({ "role": "user", "content": "hi" })],
    };
    run_byok_turn(&mut req3, &tx3);
    match rx3.recv().expect("offline err") {
        AiWorkerMsg::Error(e) => {
            assert!(!e.contains(raw_key), "API key leaked on offline error: {e}");
        }
        other => panic!("expected offline Error, got {other:?}"),
    }
    println!("AI_HUB_BYOK_MOCK=PASS");
}

#[test]
fn unified_binary_gui_smoke_test() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let mut child = Command::new(bin)
        .arg("--smoke-test")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ok-cfd --smoke-test");

    let mut reader = BufReader::new(child.stdout.take().expect("stdout"));
    let mut lines = String::new();
    let mut line = String::new();
    while reader.read_line(&mut line).expect("read") > 0 {
        lines.push_str(&line);
        line.clear();
    }
    let status = child.wait().expect("wait ok-cfd --smoke-test");
    assert!(status.success(), "smoke test exited with {status}");
    println!("UNIFIED_GUI_SMOKE:\n{lines}");
    assert!(lines.contains("GUI_SMOKE_I18N=PASS"));
    assert!(lines.contains("fixed_sidebar=LEFT"));
    assert!(lines.contains("GUI_SMOKE_SOLVE=PASS"));
    assert!(lines.contains("GUI_SMOKE_GCI_FORMAT=PASS"));
    assert!(!lines.contains("Some("), "raw Some(...) leaked: {lines}");
    assert!(
        !lines.contains("E:/ok-cfd/tmp") && !lines.contains("E:\\ok-cfd\\tmp"),
        "hardcoded tmp path leaked: {lines}"
    );
    assert!(lines.contains("GUI_SMOKE_MCP_CFG=PASS"));
    assert!(lines.contains("GUI_SMOKE=PASS"));
}
