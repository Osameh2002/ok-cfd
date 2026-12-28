//! Phase 9 (`v0.9.3-rc1`) regression & contract tests:
//! 1. Tier 2 validation comparator (`L2`, `L_inf`, `% error`, anti-fabrication `PENDING_PRIMARY_SOURCE` lock)
//! 2. `BYOK Copilot` hardening via local `TcpListener` mocks (`string` & `object` tool arguments,
//!    keyless Ollama omitting `Authorization`, offline Ollama message, HTTP `401`/`404`/`429`/`500`
//!    with zero API-key leakage even when echoed in a long error body)
//! 3. `ok-gui` unit checks (real `BFS` advisor keeps `مدل توربولانس` on line 1, safe
//!    `default_workspace_root != USERPROFILE`, `stale_contour` banner + `iter X / max`)

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;

use ok_core::{
    compare_profile, compare_profile_entry, compare_scalar_entry, compute_error_metrics,
    log_law_u_plus, percent_error, schlichting_cf_turbulent, sha256_hex,
    verify_dataset_source_hash, white_cf_turbulent, ProfileRef, ScalarRef, SourceStatus,
    Tier2Verdict, ValidationDataset,
};
use serde_json::{json, Value};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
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
fn tier2_comparator_metrics_and_anti_fabrication_lock() {
    // 1. Exact L2, relative L2, L_inf, and percentage error checks
    let sim = [1.1, 2.0, 3.3];
    let reference = [1.0, 2.0, 3.0];
    let m = compute_error_metrics(&sim, &reference).expect("error metrics");
    let expected_l2 = ((0.01_f64 + 0.0 + 0.09) / 3.0).sqrt();
    let expected_ref_rms = ((1.0_f64 + 4.0 + 9.0) / 3.0).sqrt();
    assert_eq!(m.count, 3);
    assert!((m.l2_norm - expected_l2).abs() < 1e-12);
    assert!((m.l2_relative - expected_l2 / expected_ref_rms).abs() < 1e-12);
    assert!((m.l_inf - 0.3).abs() < 1e-12);
    assert!((m.max_pct_error - 10.0).abs() < 1e-12);
    assert!((percent_error(2.243, 2.243).expect("pct") - 0.0).abs() < 1e-15);
    assert!((percent_error(2.4673, 2.243).expect("pct") - 10.0).abs() < 1e-12);

    // 2. Linear profile interpolation onto reference coordinates
    let ref_pts = [[0.25, 0.25], [0.75, 0.85]];
    let sim_pts = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]];
    let pm = compare_profile(&ref_pts, &sim_pts).expect("profile metrics");
    // At x=0.25 sim=0.25 (err 0.0); at x=0.75 sim=0.75 (err 0.1)
    assert!((pm.l_inf - 0.1).abs() < 1e-12);
    assert!((pm.l2_norm - (0.01_f64 / 2.0).sqrt()).abs() < 1e-12);

    // 3. Validate all 4 real datasets on disk under validation/datasets/
    let root = repo_root();
    let ds_dir = root.join("validation/datasets");
    let expected_files = [
        "ghia_1982_cavity.json",
        "nasa_tmr_flatplate_2dzp.json",
        "driver_seegmiller_1985_bfs.json",
        "de_vahl_davis_1983.json",
    ];
    for fname in expected_files {
        let ds = ValidationDataset::from_json_file(&ds_dir.join(fname))
            .unwrap_or_else(|e| panic!("dataset {fname} failed schema: {e}"));
        let actual_sha = verify_dataset_source_hash(&ds, &root);
        if fname == "de_vahl_davis_1983.json" {
            assert_eq!(ds.source_status, SourceStatus::SecondaryBenchmark);
            assert!(
                actual_sha.is_some() && actual_sha == ds.sha256,
                "de_vahl_davis_1983.json sha256 must match docs/VV_PLAN.md"
            );
            // Even an exact numerical match against SECONDARY_BENCHMARK must NOT become Validated
            let cmp = compare_scalar_entry(&ds, 1e4, "Nu_avg", 2.243, actual_sha.as_deref());
            assert_eq!(cmp.verdict, Tier2Verdict::UnprovenSecondaryBenchmark);
            assert_ne!(cmp.verdict, Tier2Verdict::Validated);
            assert!(cmp.pct_error.unwrap_or(1.0) < 1e-12);
            assert!(cmp.hash_verified);
        } else {
            assert_eq!(ds.source_status, SourceStatus::PendingPrimarySource);
            assert!(ds.sha256.is_none());
            assert!(ds.scalar_refs.is_empty());
            assert!(ds.profiles.is_empty());
            let cmp = compare_scalar_entry(&ds, 36000.0, "xr_over_H", 6.26, None);
            assert_eq!(cmp.verdict, Tier2Verdict::UnprovenPendingPrimarySource);
            assert_eq!(cmp.verdict.as_label(), "Unproven (PENDING_PRIMARY_SOURCE)");
            assert_ne!(cmp.verdict, Tier2Verdict::Validated);
        }
    }

    // 4. Even if someone inserts points into a PENDING_PRIMARY_SOURCE dataset, verdict NEVER becomes Validated
    let pending_with_data = ValidationDataset {
        name: "Synthetic Pending".to_owned(),
        reference_citation: "Test Citation".to_owned(),
        doi_or_url: "https://example.org/test".to_owned(),
        source_status: SourceStatus::PendingPrimarySource,
        source_file: None,
        sha256: None,
        re_or_ra: json!({ "kind": "Re", "values": [100.0] }),
        quantities: vec!["u_centerline_vs_y".to_owned(), "xr_over_H".to_owned()],
        license_note: "Test only".to_owned(),
        notes: None,
        scalar_refs: vec![ScalarRef {
            param: 100.0,
            quantity: "xr_over_H".to_owned(),
            value: 6.0,
            tolerance_pct: Some(5.0),
            source_location: None,
        }],
        profiles: vec![ProfileRef {
            param: 100.0,
            quantity: "u_centerline_vs_y".to_owned(),
            x_label: "y".to_owned(),
            y_label: "u".to_owned(),
            points: vec![[0.0, 0.0], [1.0, 1.0]],
        }],
    };
    let ps = compare_scalar_entry(&pending_with_data, 100.0, "xr_over_H", 6.0, None);
    assert_eq!(ps.verdict, Tier2Verdict::UnprovenPendingPrimarySource);
    let pp = compare_profile_entry(
        &pending_with_data,
        100.0,
        "u_centerline_vs_y",
        &[[0.0, 0.0], [1.0, 1.0]],
        0.05,
        None,
    );
    assert_eq!(pp.verdict, Tier2Verdict::UnprovenPendingPrimarySource);

    // 5. LOCKED_PRIMARY yields Validated ONLY when SHA256 matches AND error <= tolerance
    let good_hash = sha256_hex(b"primary_raw_data");
    let locked_ds = ValidationDataset {
        source_status: SourceStatus::LockedPrimary,
        source_file: Some("validation/raw/sample.csv".to_owned()),
        sha256: Some(good_hash.clone()),
        ..pending_with_data
    };
    assert_eq!(
        compare_scalar_entry(&locked_ds, 100.0, "xr_over_H", 6.1, Some(&good_hash)).verdict,
        Tier2Verdict::Validated
    );
    assert_eq!(
        compare_scalar_entry(&locked_ds, 100.0, "xr_over_H", 6.1, Some("deadbeef")).verdict,
        Tier2Verdict::Failed
    );
    assert_eq!(
        compare_scalar_entry(&locked_ds, 100.0, "xr_over_H", 7.0, Some(&good_hash)).verdict,
        Tier2Verdict::Failed
    );

    // 6. Flat-plate textbook sanity correlations are finite and positive
    assert!(schlichting_cf_turbulent(1e6).unwrap() > 0.0);
    assert!(white_cf_turbulent(1e6).unwrap() > 0.0);
    assert!((log_law_u_plus(5.0).unwrap() - 5.0).abs() < 1e-12);
    assert!(log_law_u_plus(100.0).unwrap() > 15.0);
    println!("PHASE9_TIER2_COMPARATOR=PASS");
}

#[test]
fn byok_hardening_string_and_object_args_ollama_keyless_and_http_errors() {
    use ok_gui::ai_hub::{
        is_local_ollama_url, parse_tool_arguments, post_chat_completion, run_byok_turn,
        AiWorkerMsg, ByokRequest, SecretKey,
    };

    // 1. Direct unit check of parse_tool_arguments for string, object, null, and invalid JSON
    assert_eq!(
        parse_tool_arguments(&json!("{\"case\":\"cavity\",\"n\":16}")).expect("string args"),
        json!({"case": "cavity", "n": 16})
    );
    assert_eq!(
        parse_tool_arguments(&json!({"case": "bfs", "n": 12})).expect("object args"),
        json!({"case": "bfs", "n": 12})
    );
    assert_eq!(parse_tool_arguments(&Value::Null).expect("null"), json!({}));
    assert!(parse_tool_arguments(&json!("{not valid json")).is_err());

    // 2. (a) tool_calls with arguments as direct JSON OBJECT (Ollama-style) + (b) keyless Ollama omits Authorization
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ollama mock");
    let addr = listener.local_addr().expect("addr");
    let srv = std::thread::spawn(move || {
        for round in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let raw_req = read_full_http_request(&mut stream);
            let hdr_part = raw_req
                .split("\r\n\r\n")
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            assert!(
                !hdr_part.contains("authorization:"),
                "keyless Ollama MUST NOT send Authorization header! headers:\n{hdr_part}"
            );
            let body = if round == 0 {
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_obj_1",
                                "type": "function",
                                "function": {
                                    "name": "extract_qoi",
                                    "arguments": {}
                                }
                            }]
                        }
                    }]
                })
            } else {
                assert!(raw_req.contains("4.519"), "round 2 missing snapshot Nu");
                json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Object-args tool call succeeded (Nu_avg=4.519)."
                        }
                    }]
                })
            };
            let body_s = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            stream.write_all(resp.as_bytes()).expect("write");
        }
    });

    let (tx, rx) = mpsc::channel();
    let mut ollama_req = ByokRequest {
        base_url: format!("http://{addr}/v1"),
        model: "llama3.1".to_owned(),
        api_key: SecretKey::default(),
        requires_key: false,
        workspace_root: repo_root().display().to_string(),
        snapshot_json: json!({ "Nu_avg": 4.519, "validation": "Unproven" }),
        messages: vec![json!({ "role": "user", "content": "check" })],
    };
    run_byok_turn(&mut ollama_req, &tx);
    srv.join().expect("ollama srv");

    let mut saw_tool = false;
    let mut saw_reply = false;
    while let Ok(msg) = rx.try_recv() {
        match msg {
            AiWorkerMsg::ToolNote(t) if t.contains("extract_qoi") => saw_tool = true,
            AiWorkerMsg::AssistantReply(r) if r.contains("4.519") => saw_reply = true,
            AiWorkerMsg::Error(e) => panic!("unexpected error on keyless mock: {e}"),
            _ => {}
        }
    }
    assert!(
        saw_tool && saw_reply,
        "expected object-arg tool call + reply"
    );

    // 3. String arguments on heavy tool (`run_solver`) AND object arguments on heavy tool (`run_solver`)
    for use_object_args in [false, true] {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind args mock");
        let a = l.local_addr().expect("addr");
        let h = std::thread::spawn(move || {
            let (mut stream, _) = l.accept().expect("accept");
            let _ = read_full_http_request(&mut stream);
            let args_json = if use_object_args {
                json!({ "case": "cavity", "n": 16 })
            } else {
                json!("{\"case\":\"cavity\",\"n\":16}")
            };
            let body_s = json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_heavy",
                            "type": "function",
                            "function": {
                                "name": "run_solver",
                                "arguments": args_json
                            }
                        }]
                    }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            stream.write_all(resp.as_bytes()).expect("write");
        });
        let (tx_h, rx_h) = mpsc::channel();
        let mut req_h = ByokRequest {
            base_url: format!("http://{a}/v1"),
            model: "mock".to_owned(),
            api_key: SecretKey::default(),
            requires_key: false,
            workspace_root: repo_root().display().to_string(),
            snapshot_json: json!({}),
            messages: vec![json!({ "role": "user", "content": "run" })],
        };
        run_byok_turn(&mut req_h, &tx_h);
        h.join().expect("join heavy mock");
        match rx_h.recv().expect("approval msg") {
            AiWorkerMsg::NeedsApproval(p) => {
                assert_eq!(p.name, "run_solver");
                assert_eq!(p.arguments["case"], "cavity");
                assert_eq!(p.arguments["n"], 16);
            }
            other => panic!("expected NeedsApproval, got {other:?}"),
        }
    }

    // 4. Local Ollama offline error message detection (via real post_chat_completion path)
    assert!(is_local_ollama_url("http://127.0.0.1:11434/v1"));
    assert!(is_local_ollama_url("http://localhost:11434/v1"));
    if std::net::TcpStream::connect_timeout(
        &"127.0.0.1:11434".parse().expect("sockaddr"),
        std::time::Duration::from_millis(200),
    )
    .is_err()
    {
        let offline_req = ByokRequest {
            base_url: "http://127.0.0.1:11434/v1".to_owned(),
            model: "llama3.1".to_owned(),
            api_key: SecretKey::default(),
            requires_key: false,
            workspace_root: repo_root().display().to_string(),
            snapshot_json: json!({}),
            messages: vec![json!({ "role": "user", "content": "hi" })],
        };
        let msg = post_chat_completion(&offline_req).expect_err("offline Ollama should fail");
        assert!(
            msg.contains("Ollama") && msg.contains("آفلاین"),
            "expected bilingual offline Ollama error, got: {msg}"
        );
    }

    // 4b. Malformed tool_calls JSON string yields clean Error (no panic)
    {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind bad args mock");
        let a = l.local_addr().expect("addr");
        let h = std::thread::spawn(move || {
            let (mut stream, _) = l.accept().expect("accept");
            let _ = read_full_http_request(&mut stream);
            let body_s = json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_bad",
                            "type": "function",
                            "function": {
                                "name": "extract_qoi",
                                "arguments": "{bad json"
                            }
                        }]
                    }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            stream.write_all(resp.as_bytes()).expect("write");
        });
        let (tx_b, rx_b) = mpsc::channel();
        let mut req_b = ByokRequest {
            base_url: format!("http://{a}/v1"),
            model: "mock".to_owned(),
            api_key: SecretKey::default(),
            requires_key: false,
            workspace_root: repo_root().display().to_string(),
            snapshot_json: json!({}),
            messages: vec![json!({ "role": "user", "content": "check" })],
        };
        run_byok_turn(&mut req_b, &tx_b);
        h.join().expect("join bad args mock");
        match rx_b.recv().expect("bad args msg") {
            AiWorkerMsg::Error(e) => assert!(e.contains("Invalid tool arguments"), "got: {e}"),
            other => panic!("expected Error for malformed tool args, got {other:?}"),
        }
    }

    // 5. (c) HTTP 401 and 429 (plus 404/500) error handling with ZERO API key leak even when echoed
    let secret_str = "sk-PHASE9-SUPER-SECRET-TOKEN-123456789";
    let mut secret = SecretKey::default();
    secret.as_mut_string().push_str(secret_str);

    for (code, reason) in [
        (401_u16, "Unauthorized"),
        (404_u16, "Not Found"),
        (429_u16, "Too Many Requests"),
        (500_u16, "Internal Server Error"),
    ] {
        let l = TcpListener::bind("127.0.0.1:0").expect("bind err mock");
        let a = l.local_addr().expect("addr");
        let echoed_key = secret_str.to_owned();
        let h = std::thread::spawn(move || {
            let (mut stream, _) = l.accept().expect("accept");
            let raw_req = read_full_http_request(&mut stream);
            assert!(
                raw_req.to_ascii_lowercase().contains(&format!(
                    "authorization: bearer {}",
                    echoed_key.to_ascii_lowercase()
                )),
                "expected bearer header on keyed provider"
            );
            // Put padding + full key across the 200-char boundary to prove sanitize runs BEFORE truncation!
            let pad = "x".repeat(175);
            let body_s = json!({
                "error": {
                    "message": format!("{pad} bad key {echoed_key} trailing")
                }
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                body_s.len()
            );
            stream.write_all(resp.as_bytes()).expect("write");
        });
        let (tx_e, rx_e) = mpsc::channel();
        let mut req_e = ByokRequest {
            base_url: format!("http://{a}/v1"),
            model: "mock".to_owned(),
            api_key: secret.clone(),
            requires_key: true,
            workspace_root: repo_root().display().to_string(),
            snapshot_json: json!({}),
            messages: vec![json!({ "role": "user", "content": "hi" })],
        };
        run_byok_turn(&mut req_e, &tx_e);
        h.join().expect("join err mock");
        match rx_e.recv().expect("err msg") {
            AiWorkerMsg::Error(e) => {
                assert!(e.contains(&code.to_string()), "missing HTTP {code}: {e}");
                assert!(!e.contains(secret_str), "FULL KEY LEAKED on {code}: {e}");
                assert!(
                    !e.contains("sk-PHASE9-SUPER"),
                    "PARTIAL KEY PREFIX LEAKED on {code}: {e}"
                );
            }
            other => panic!("expected Error for HTTP {code}, got {other:?}"),
        }
    }
    println!("PHASE9_BYOK_HARDENING=PASS");
}

#[test]
fn ok_gui_bfs_advisor_workspace_root_and_stale_contour_checks() {
    use ok_gui::advisor::backend_explanation;
    use ok_gui::ai_hub::{default_workspace_root, is_broad_workspace_root};
    use ok_gui::app::{format_iter_label, format_stale_contour_banner};
    use ok_gui::fa_bidi::shape_rtl;
    use ok_gui::i18n::Lang;
    use ok_gui::worker::{BackendChoice, CaseChoice};

    // 1. Direct check on REAL BFS advisor output in Persian
    let bfs_fa = backend_explanation(
        Lang::Fa,
        CaseChoice::Bfs,
        18,
        BackendChoice::GpuFirst,
        false,
    );
    let lines: Vec<&str> = bfs_fa.lines().collect();
    assert!(
        !lines.is_empty(),
        "BFS advisor returned empty text: {bfs_fa:?}"
    );
    let shaped_phrase = shape_rtl("مدل توربولانس");
    assert!(
        lines[0].contains(&shaped_phrase),
        "expected shaped `مدل توربولانس` ({shaped_phrase:?}) on line 1, got lines: {lines:?}"
    );
    assert!(
        lines[0].contains("k-ω SST"),
        "expected `k-ω SST` on line 1 alongside `مدل توربولانس`, got lines: {lines:?}"
    );

    // 2. default_workspace_root must NOT equal USERPROFILE and must not be broad
    let def_ws = default_workspace_root();
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let norm_def = def_ws
            .trim()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase();
        let norm_prof = profile
            .trim()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase();
        assert_ne!(
            norm_def, norm_prof,
            "default_workspace_root must not equal USERPROFILE: {def_ws}"
        );
    }
    assert!(
        !is_broad_workspace_root(&def_ws),
        "default_workspace_root must not be flagged broad: {def_ws}"
    );

    // 3. stale_contour banner + `iter X / max` format checks (EN & FA)
    assert_eq!(format_iter_label(42, 2000), "iter 42 / 2000");
    let banner_en = format_stale_contour_banner(Lang::En, "Poiseuille 2D", 42, 2000);
    assert!(banner_en.contains("Previous view (Poiseuille 2D)"));
    assert!(banner_en.contains("iter 42 / 2000"));
    let banner_fa = format_stale_contour_banner(Lang::Fa, "Poiseuille 2D", 42, 2000);
    assert!(banner_fa.contains("Poiseuille 2D"));
    assert!(banner_fa.contains("iter 42 / 2000"));
    assert!(banner_fa.contains(&shape_rtl("نمای قبلی")));
    println!("PHASE9_GUI_CHECKS=PASS");
}
