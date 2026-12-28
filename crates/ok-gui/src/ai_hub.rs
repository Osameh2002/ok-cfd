//! AI & Agent Hub:
//! - **Tab 1 (`MCP Connect`)**: Always-offline config JSON generator for Claude Code / Cursor /
//!   VS Code / Antigravity / OpenCode / Roo Code + real local `stdio` MCP self-test (`7` tools).
//! - **Tab 2 (`BYOK Copilot`)**: Optional OpenAI-compatible Chat Completions client (`ureq` +
//!   Windows native TLS, zero `tokio`, zero GPL) with **RAM-only** masked API key storage,
//!   strict anti-hallucination system prompt, and explicit user-approval gate before running
//!   heavy tools (`run_solver`, `run_gci_study`, `export_vtu`).

use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::Sender;
use std::time::Duration;

use serde_json::{json, Value};

/// Strict anti-hallucination system prompt embedded into every BYOK Copilot session.
pub const ANTI_HALLUCINATION_SYSTEM_PROMPT: &str = "\
You are OK-CFD Copilot inside ok-cfd v1.0.0-rc1. Follow these rules strictly:\n\
1. NEVER fabricate, guess, or extrapolate numerical CFD results, residuals, Nu, Cf, xr/H, or GCI values.\n\
2. Cite numbers ONLY from the attached live simulation snapshot JSON or actual tool outputs.\n\
3. Keep Numerical Verification ('verified') strictly distinct from Experimental Validation ('validated'). \
If validation is 'Unproven', explicitly state it is Unproven.\n\
4. Respond concisely in the user's language (Persian or English) using SI units.\n\
5. When offline data is insufficient, say so clearly and suggest running an appropriate ok-cfd tool.";

/// Supported external MCP client config formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpClientKind {
    ClaudeCode,
    Cursor,
    VsCode,
    Antigravity,
    OpenCode,
    RooCode,
}

impl McpClientKind {
    pub const ALL: [Self; 6] = [
        Self::ClaudeCode,
        Self::Cursor,
        Self::VsCode,
        Self::Antigravity,
        Self::OpenCode,
        Self::RooCode,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Cursor => "Cursor",
            Self::VsCode => "VS Code",
            Self::Antigravity => "Antigravity",
            Self::OpenCode => "OpenCode",
            Self::RooCode => "Roo Code",
        }
    }
}

/// Compute a safe dedicated default `workspace_root` (never `USERPROFILE` or drive root).
///
/// Prefers `<exe_dir>/ok-cfd-workspace` when writable; otherwise falls back to
/// `<temp_dir>/ok-cfd-workspace`.
#[must_use]
pub fn default_workspace_root() -> String {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("ok-cfd-workspace");
            if std::fs::create_dir_all(&candidate).is_ok() {
                let probe = candidate.join(".ok_write_probe");
                if std::fs::write(&probe, b"").is_ok() {
                    let _ = std::fs::remove_file(&probe);
                    return candidate.display().to_string();
                }
            }
        }
    }
    let fallback = std::env::temp_dir().join("ok-cfd-workspace");
    let _ = std::fs::create_dir_all(&fallback);
    fallback.display().to_string()
}

/// Return `true` when `raw` points to an overly broad directory (drive root, `USERPROFILE`,
/// `HOME`, or `C:\Users`) where MCP sandboxing should warn the user.
#[must_use]
pub fn is_broad_workspace_root(raw: &str) -> bool {
    let norm = raw
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if norm.is_empty() {
        return true;
    }
    // Root like "/" or "c:" or "e:"
    if norm == "/" || (norm.len() == 2 && norm.as_bytes()[1] == b':') {
        return true;
    }
    if norm == "c:/users" || norm == "/users" || norm == "/home" {
        return true;
    }
    for var in ["USERPROFILE", "HOME"] {
        if let Ok(val) = std::env::var(var) {
            let vnorm = val
                .trim()
                .replace('\\', "/")
                .trim_end_matches('/')
                .to_ascii_lowercase();
            if !vnorm.is_empty() && norm == vnorm {
                return true;
            }
        }
    }
    false
}

/// Reject empty strings or control characters before generating MCP JSON configs.
fn validate_clean_path(raw: &str, label: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} cannot be empty"));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!("{label} contains forbidden control characters"));
    }
    Ok(trimmed.to_owned())
}

/// Generate valid, ready-to-paste MCP server JSON for the selected client.
pub fn build_mcp_config_json(
    client: McpClientKind,
    exe_path: &str,
    workspace_root: &str,
) -> Result<String, String> {
    let exe = validate_clean_path(exe_path, "executable path")?;
    let ws = validate_clean_path(workspace_root, "workspace_root")?;

    let server_entry = json!({
        "command": exe,
        "args": ["mcp", "--workspace-root", ws]
    });

    let root = match client {
        McpClientKind::VsCode => json!({
            "servers": {
                "ok-cfd": {
                    "type": "stdio",
                    "command": exe,
                    "args": ["mcp", "--workspace-root", ws]
                }
            }
        }),
        McpClientKind::OpenCode => json!({
            "mcp": {
                "ok-cfd": {
                    "type": "local",
                    "command": [exe, "mcp", "--workspace-root", ws],
                    "enabled": true
                }
            }
        }),
        _ => json!({
            "mcpServers": {
                "ok-cfd": server_entry
            }
        }),
    };

    serde_json::to_string_pretty(&root).map_err(|e| format!("JSON serialize failed: {e}"))
}

/// Spawn `exe_path mcp --workspace-root <ws>` over real `stdio` pipes, send
/// `initialize` + `tools/list`, and return the verified tool count (expected `7`).
pub fn run_mcp_self_test(exe_path: &Path, workspace_root: &Path) -> Result<usize, String> {
    let mut child = Command::new(exe_path)
        .args([
            "mcp",
            "--workspace-root",
            workspace_root
                .to_str()
                .ok_or_else(|| "invalid UTF-8 workspace root".to_owned())?,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn MCP server: {e}"))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed to open MCP stdin".to_owned())?;
    let mut stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| "failed to open MCP stdout".to_owned())?,
    );

    let init_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": { "protocolVersion": "2024-11-05" }
    });
    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    });

    writeln!(stdin, "{init_req}").map_err(|e| format!("write init: {e}"))?;
    writeln!(stdin, "{list_req}").map_err(|e| format!("write tools/list: {e}"))?;
    stdin.flush().map_err(|e| format!("flush mcp: {e}"))?;
    drop(stdin);

    let mut line1 = String::new();
    let mut line2 = String::new();
    stdout
        .read_line(&mut line1)
        .map_err(|e| format!("read init resp: {e}"))?;
    stdout
        .read_line(&mut line2)
        .map_err(|e| format!("read list resp: {e}"))?;
    let _ = child.wait();

    let v1: Value = serde_json::from_str(&line1).map_err(|e| format!("bad init JSON: {e}"))?;
    if v1["result"]["serverInfo"]["name"].as_str() != Some("ok-cfd") {
        return Err("unexpected MCP initialize serverInfo".to_owned());
    }
    let v2: Value =
        serde_json::from_str(&line2).map_err(|e| format!("bad tools/list JSON: {e}"))?;
    let tools = v2["result"]["tools"]
        .as_array()
        .ok_or_else(|| "missing tools array in MCP response".to_owned())?;
    Ok(tools.len())
}

/// RAM-only API key wrapper that refuses to reveal its contents via `Debug`.
#[derive(Clone, Default)]
pub struct SecretKey(String);

impl SecretKey {
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.trim()
    }

    pub fn as_mut_string(&mut self) -> &mut String {
        &mut self.0
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.trim().is_empty()
    }
}

impl fmt::Debug for SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            f.write_str("<empty>")
        } else {
            f.write_str("<redacted>")
        }
    }
}

/// Remove any accidental occurrence of the API key from logs or error messages.
#[must_use]
pub fn sanitize_secret(text: &str, api_key: &str) -> String {
    let trimmed = api_key.trim();
    if trimmed.is_empty() {
        return text.to_owned();
    }
    text.replace(trimmed, "<REDACTED_API_KEY>")
}

/// Built-in OpenAI-compatible provider presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByokProvider {
    OllamaLocal,
    OpenAi,
    Gemini,
    DeepSeek,
    OpenRouter,
    Custom,
}

impl ByokProvider {
    pub const ALL: [Self; 6] = [
        Self::OllamaLocal,
        Self::OpenAi,
        Self::Gemini,
        Self::DeepSeek,
        Self::OpenRouter,
        Self::Custom,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OllamaLocal => "Ollama (Local)",
            Self::OpenAi => "OpenAI",
            Self::Gemini => "Gemini (OpenAI-compat)",
            Self::DeepSeek => "DeepSeek",
            Self::OpenRouter => "OpenRouter",
            Self::Custom => "Custom OpenAI-compat",
        }
    }

    #[must_use]
    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::OllamaLocal => "http://127.0.0.1:11434/v1",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta/openai",
            Self::DeepSeek => "https://api.deepseek.com/v1",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::Custom => "http://127.0.0.1:8080/v1",
        }
    }

    #[must_use]
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::OllamaLocal => "llama3.1",
            Self::OpenAi => "gpt-4o-mini",
            Self::Gemini => "gemini-2.5-flash",
            Self::DeepSeek => "deepseek-chat",
            Self::OpenRouter => "openai/gpt-4o-mini",
            Self::Custom => "local-model",
        }
    }

    #[must_use]
    pub const fn requires_key(self) -> bool {
        !matches!(self, Self::OllamaLocal | Self::Custom)
    }
}

/// Request payload for a single BYOK Copilot turn.
#[derive(Clone)]
pub struct ByokRequest {
    pub base_url: String,
    pub model: String,
    pub api_key: SecretKey,
    pub requires_key: bool,
    pub workspace_root: String,
    pub snapshot_json: Value,
    pub messages: Vec<Value>,
}

/// Tool call awaiting explicit user approval before execution (`run_solver`, `run_gci_study`, `export_vtu`).
#[derive(Debug, Clone)]
pub struct PendingToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    pub assistant_message: Value,
}

/// Result returned from a background BYOK HTTP thread.
#[derive(Debug, Clone)]
pub enum AiWorkerMsg {
    AssistantReply(String),
    ToolNote(String),
    NeedsApproval(PendingToolCall),
    Error(String),
}

/// Tools that require explicit UI confirmation because they run heavy solves or write files.
#[must_use]
pub fn is_heavy_tool(name: &str) -> bool {
    matches!(name, "run_solver" | "run_gci_study" | "export_vtu")
}

/// OpenAI Chat Completions tool definitions for OK (`ok-cfd`).
#[must_use]
pub fn openai_tool_schemas() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_current_snapshot",
                "description": "Read the live GUI simulation state (case, N, Re/Ra, residuals, mass_imbalance, QoI, y+, Validation status).",
                "parameters": { "type": "object", "properties": {} }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "validate_case",
                "description": "Validate a CaseSpec JSON file inside workspace_root.",
                "parameters": {
                    "type": "object",
                    "properties": { "case_path": { "type": "string" } },
                    "required": ["case_path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_mesh",
                "description": "Inspect mesh quality and topology inside workspace_root or a structured rectangle.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mesh_path": { "type": "string" },
                        "nx": { "type": "integer" },
                        "ny": { "type": "integer" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "extract_qoi",
                "description": "Extract quantities of interest from a prior MCP job_id or the live snapshot.",
                "parameters": {
                    "type": "object",
                    "properties": { "job_id": { "type": "string" } }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_solver",
                "description": "Run a CFD simulation (requires explicit user confirmation in UI).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case": { "type": "string", "enum": ["poiseuille", "cavity", "de_vahl_davis", "bfs"] },
                        "n": { "type": "integer" },
                        "param": { "type": "number" },
                        "backend": { "type": "string", "enum": ["auto", "cpu", "gpu"] },
                        "gpu_first": { "type": "boolean" },
                        "max_threads": { "type": "integer" }
                    },
                    "required": ["case"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_gci_study",
                "description": "Run a 3-grid ASME V&V 20 GCI study (requires explicit user confirmation in UI).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case": { "type": "string" },
                        "grids": { "type": "array", "items": { "type": "integer" }, "minItems": 3, "maxItems": 3 },
                        "metric": { "type": "string" },
                        "param": { "type": "number" }
                    },
                    "required": ["case", "grids"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "export_vtu",
                "description": "Export a VTU mesh snapshot inside workspace_root (requires user confirmation).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "out_path": { "type": "string" },
                        "nx": { "type": "integer" },
                        "ny": { "type": "integer" }
                    },
                    "required": ["out_path"]
                }
            }
        }
    ])
}

/// Execute a single tool locally using the sandboxed `ok_mcp::OkMcpServer`.
pub fn execute_local_tool(
    name: &str,
    args: &Value,
    workspace_root: &str,
    snapshot_json: &Value,
) -> Value {
    if name == "get_current_snapshot" {
        return snapshot_json.clone();
    }
    if name == "extract_qoi" && args.get("job_id").and_then(Value::as_str).is_none() {
        return snapshot_json.clone();
    }
    let root = Path::new(workspace_root);
    let mut server = ok_mcp::OkMcpServer::new(root.to_path_buf());
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": args
        }
    });
    match server.handle_raw_line(&req.to_string()) {
        Some(resp) => {
            if let Some(txt) = resp["result"]["content"][0]["text"].as_str() {
                serde_json::from_str(txt).unwrap_or_else(|_| json!({ "text": txt }))
            } else {
                resp
            }
        }
        None => json!({ "error": "empty MCP response" }),
    }
}

/// Parse OpenAI-compatible `tool_calls[].function.arguments` supporting BOTH JSON string
/// (OpenAI / OpenRouter / DeepSeek / Gemini) and direct JSON object (Ollama / local servers).
pub fn parse_tool_arguments(raw: &Value) -> Result<Value, String> {
    match raw {
        Value::Object(_) => Ok(raw.clone()),
        Value::Null => Ok(json!({})),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(json!({}));
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("Invalid tool arguments JSON string: {e}"))?;
            match parsed {
                Value::Object(_) => Ok(parsed),
                other => Err(format!(
                    "Tool arguments must decode to a JSON object, got {other}"
                )),
            }
        }
        other => Err(format!(
            "Unsupported tool arguments type (expected string or object): {other}"
        )),
    }
}

/// Return `true` when `base_url` points to a local Ollama endpoint (default port `11434`).
#[must_use]
pub fn is_local_ollama_url(base_url: &str) -> bool {
    let low = base_url.trim().to_ascii_lowercase();
    for prefix in [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
        "http://[::1]:11434",
        "https://127.0.0.1:11434",
        "https://localhost:11434",
    ] {
        if low == prefix || low.starts_with(&format!("{prefix}/")) {
            return true;
        }
    }
    false
}

/// Sanitize the FULL error body BEFORE truncating so partial API key prefixes never leak.
fn sanitize_and_excerpt(body: &str, api_key: &str, max_chars: usize) -> String {
    let cleaned = sanitize_secret(body, api_key)
        .replace(['\r', '\n', '\t'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.chars().count() <= max_chars {
        cleaned
    } else {
        let mut out: String = cleaned.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

/// Classify HTTP error codes (`401`, `403`, `404`, `429`, `5xx`, etc.) into concise bilingual
/// messages with full API-key sanitization.
#[must_use]
pub fn classify_http_status(status: u16, body: &str, api_key: &str) -> String {
    let excerpt = sanitize_and_excerpt(body, api_key, 200);
    let base = match status {
        401 | 403 => format!(
            "HTTP {status} — کلید API نامعتبر یا فاقد مجوز است / Unauthorized or invalid API key."
        ),
        404 => "HTTP 404 — نشانی endpoint یا نام مدل یافت نشد / Endpoint or model not found (check Base URL and Model).".to_owned(),
        429 => "HTTP 429 — محدودیت نرخ یا سهمیه تمام شده است / Rate limit or quota exceeded; retry shortly.".to_owned(),
        500..=599 => format!(
            "HTTP {status} — خطای موقت سرور سرویس‌دهنده / Provider server error ({status})."
        ),
        _ => format!("HTTP {status} — خطای درخواست / HTTP request error ({status})."),
    };
    let full = if excerpt.is_empty() {
        base
    } else {
        format!("{base} Detail: {excerpt}")
    };
    sanitize_secret(&full, api_key)
}

/// Convert a `ureq::Error` into a short, clear bilingual message with zero API-key leakage.
#[must_use]
pub fn format_http_error(err: ureq::Error, base_url: &str, api_key: &str) -> String {
    match err {
        ureq::Error::Status(code, resp) => {
            let body = resp.into_string().unwrap_or_default();
            classify_http_status(code, &body, api_key)
        }
        ureq::Error::Transport(transport) => {
            let raw = transport.to_string();
            let low = raw.to_ascii_lowercase();
            let is_timeout = low.contains("timed out")
                || low.contains("timeout")
                || transport.kind() == ureq::ErrorKind::Io && low.contains("deadline");
            let msg = if is_timeout {
                format!(
                    "زمان انتظار پاسخ سرور به پایان رسید (timeout) / Request timed out ({base_url})."
                )
            } else if is_local_ollama_url(base_url) {
                format!(
                    "سرور محلی Ollama در دسترس نیست (آفلاین). سرویس Ollama را اجرا کنید (`ollama serve`) / Local Ollama server is offline ({base_url})."
                )
            } else {
                format!(
                    "اتصال به سرور برقرار نشد ({base_url}) / Server unreachable or offline. Detail: {}",
                    sanitize_and_excerpt(&raw, api_key, 160)
                )
            };
            sanitize_secret(&msg, api_key)
        }
    }
}

/// Call an OpenAI-compatible `/chat/completions` endpoint once, never leaking `api_key`.
pub fn post_chat_completion(req: &ByokRequest) -> Result<Value, String> {
    if req.requires_key && req.api_key.is_empty() {
        return Err("API key required for this provider (stored in RAM only).".to_owned());
    }
    let url = format!("{}/chat/completions", req.base_url.trim_end_matches('/'));
    let mut full_msgs = Vec::with_capacity(req.messages.len() + 1);
    full_msgs.push(json!({
        "role": "system",
        "content": format!(
            "{ANTI_HALLUCINATION_SYSTEM_PROMPT}\n\nLIVE_SIMULATION_SNAPSHOT:\n{}",
            req.snapshot_json
        )
    }));
    full_msgs.extend(req.messages.iter().cloned());

    let payload = json!({
        "model": req.model,
        "messages": full_msgs,
        "tools": openai_tool_schemas(),
        "tool_choice": "auto",
        "temperature": 0.1
    });

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(45))
        .timeout_write(Duration::from_secs(15))
        .timeout(Duration::from_secs(60))
        .build();

    let mut http = agent.post(&url).set("Content-Type", "application/json");
    // Omit Authorization header entirely when API key is empty (required for keyless local Ollama).
    if !req.api_key.is_empty() {
        http = http.set("Authorization", &format!("Bearer {}", req.api_key.as_str()));
    }

    let resp = http
        .send_json(payload)
        .map_err(|err| format_http_error(err, &req.base_url, req.api_key.as_str()))?;

    resp.into_json::<Value>().map_err(|err| {
        let raw = format!("Invalid JSON response: {err}");
        sanitize_secret(&raw, req.api_key.as_str())
    })
}

/// Synchronous BYOK loop (runs up to 3 tool rounds, pausing on heavy tools for UI confirmation).
pub fn run_byok_turn(req: &mut ByokRequest, tx: &Sender<AiWorkerMsg>) {
    for _round in 0..3 {
        let body = match post_chat_completion(req) {
            Ok(v) => v,
            Err(e) => {
                let _ = tx.send(AiWorkerMsg::Error(sanitize_secret(
                    &e,
                    req.api_key.as_str(),
                )));
                return;
            }
        };
        let msg = &body["choices"][0]["message"];
        if msg.is_null() {
            let err_msg = body["error"]["message"]
                .as_str()
                .map(|s| format!("Provider error: {s}"))
                .unwrap_or_else(|| "Empty response from provider.".to_owned());
            let _ = tx.send(AiWorkerMsg::Error(sanitize_secret(
                &err_msg,
                req.api_key.as_str(),
            )));
            return;
        }

        if let Some(calls) = msg["tool_calls"].as_array() {
            if !calls.is_empty() {
                let first = &calls[0];
                let call_id = first["id"].as_str().unwrap_or("call_1").to_owned();
                let fn_name = first["function"]["name"].as_str().unwrap_or("").to_owned();
                let args_val = match parse_tool_arguments(&first["function"]["arguments"]) {
                    Ok(v) => v,
                    Err(err) => {
                        let _ = tx.send(AiWorkerMsg::Error(sanitize_secret(
                            &err,
                            req.api_key.as_str(),
                        )));
                        return;
                    }
                };
                if is_heavy_tool(&fn_name) {
                    let _ = tx.send(AiWorkerMsg::NeedsApproval(PendingToolCall {
                        id: call_id,
                        name: fn_name,
                        arguments: args_val,
                        assistant_message: msg.clone(),
                    }));
                    return;
                }
                let result = execute_local_tool(
                    &fn_name,
                    &args_val,
                    &req.workspace_root,
                    &req.snapshot_json,
                );
                let _ = tx.send(AiWorkerMsg::ToolNote(sanitize_secret(
                    &format!("Tool `{fn_name}` executed."),
                    req.api_key.as_str(),
                )));
                req.messages.push(msg.clone());
                req.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result.to_string()
                }));
                continue;
            }
        }

        let content = msg["content"].as_str().unwrap_or("").to_owned();
        let _ = tx.send(AiWorkerMsg::AssistantReply(sanitize_secret(
            &content,
            req.api_key.as_str(),
        )));
        return;
    }
    let _ = tx.send(AiWorkerMsg::Error(
        "Stopped after 3 tool-call rounds.".to_owned(),
    ));
}

/// Spawn a background `std::thread` to execute a BYOK turn without blocking the GUI.
pub fn spawn_byok_turn(mut req: ByokRequest, tx: Sender<AiWorkerMsg>) {
    std::thread::spawn(move || run_byok_turn(&mut req, &tx));
}

/// Execute an explicitly approved heavy tool and resume the BYOK turn on a background thread.
pub fn spawn_approved_tool(
    mut req: ByokRequest,
    pending: PendingToolCall,
    tx: Sender<AiWorkerMsg>,
) {
    std::thread::spawn(move || {
        let result = execute_local_tool(
            &pending.name,
            &pending.arguments,
            &req.workspace_root,
            &req.snapshot_json,
        );
        let _ = tx.send(AiWorkerMsg::ToolNote(sanitize_secret(
            &format!("Approved tool `{}` completed.", pending.name),
            req.api_key.as_str(),
        )));
        req.messages.push(pending.assistant_message);
        req.messages.push(json!({
            "role": "tool",
            "tool_call_id": pending.id,
            "content": result.to_string()
        }));
        run_byok_turn(&mut req, &tx);
    });
}

/// Non-blocking result returned by probing a local Ollama server (`GET /api/tags`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaCheckResult {
    pub online: bool,
    pub endpoint: String,
    pub models: Vec<String>,
    pub message_en: String,
    pub message_fa: String,
}

/// Derive the Ollama `/api/tags` URL from a base URL (strips trailing `/v1` if present).
#[must_use]
pub fn ollama_tags_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let root = if trimmed.is_empty() {
        "http://127.0.0.1:11434"
    } else if let Some(stripped) = trimmed.strip_suffix("/v1") {
        stripped
    } else {
        trimmed
    };
    format!("{root}/api/tags")
}

/// Probe a local Ollama endpoint (`GET <root>/api/tags`) with a short timeout (`2s` default).
/// Sends **no** API key / `Authorization` header and never panics when Ollama is offline.
#[must_use]
pub fn check_local_ollama(base_url: &str, timeout: Duration) -> OllamaCheckResult {
    let endpoint = ollama_tags_url(base_url);
    let safe_timeout = timeout
        .min(Duration::from_secs(5))
        .max(Duration::from_millis(200));
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(safe_timeout)
        .timeout_read(safe_timeout)
        .timeout_write(safe_timeout)
        .timeout(safe_timeout)
        .build();
    match agent.get(&endpoint).call() {
        Ok(resp) => match resp.into_json::<Value>() {
            Ok(v) => {
                let mut models = Vec::new();
                if let Some(arr) = v.get("models").and_then(Value::as_array) {
                    for item in arr {
                        if let Some(name) = item
                            .get("name")
                            .or_else(|| item.get("model"))
                            .and_then(Value::as_str)
                        {
                            if !name.trim().is_empty() {
                                models.push(name.trim().to_owned());
                            }
                        }
                    }
                }
                let count = models.len();
                let preview = if models.is_empty() {
                    "none pulled".to_owned()
                } else {
                    models.join(", ")
                };
                OllamaCheckResult {
                    online: true,
                    endpoint,
                    models,
                    message_en: format!("Ollama online — {count} local model(s): {preview}"),
                    message_fa: format!("Ollama فعال است — {count} مدل محلی: {preview}"),
                }
            }
            Err(e) => OllamaCheckResult {
                online: false,
                endpoint,
                models: Vec::new(),
                message_en: format!("Ollama responded with invalid JSON: {e}"),
                message_fa: "پاسخ Ollama نامعتبر است (JSON خراب)".to_owned(),
            },
        },
        Err(_) => OllamaCheckResult {
            online: false,
            endpoint,
            models: Vec::new(),
            message_en: "Offline / Local Ollama unavailable (start with `ollama serve`)."
                .to_owned(),
            message_fa: "آفلاین / Ollama محلی در دسترس نیست.".to_owned(),
        },
    }
}

/// Convenience wrapper probing local Ollama with a strict `2s` timeout (used by GUI & tests).
#[must_use]
pub fn check_local_ollama_offline(base_url: &str) -> OllamaCheckResult {
    check_local_ollama(base_url, Duration::from_secs(2))
}

/// Spawn a non-blocking background thread to check local Ollama without freezing the UI.
pub fn spawn_ollama_check(base_url: String, tx: Sender<OllamaCheckResult>) {
    std::thread::spawn(move || {
        let _ = tx.send(check_local_ollama_offline(&base_url));
    });
}

#[cfg(test)]
mod tests {
    use super::{default_workspace_root, is_broad_workspace_root};

    #[test]
    fn broad_workspace_root_flags_roots_and_profile() {
        assert!(is_broad_workspace_root(""));
        assert!(is_broad_workspace_root("C:\\"));
        assert!(is_broad_workspace_root("E:/"));
        assert!(is_broad_workspace_root("C:\\Users"));
        assert!(is_broad_workspace_root("/"));
        if let Ok(profile) = std::env::var("USERPROFILE") {
            assert!(
                is_broad_workspace_root(&profile),
                "USERPROFILE must be flagged as broad: {profile}"
            );
        }
        assert!(!is_broad_workspace_root(r"E:\ok-cfd\ok-cfd-workspace"));
        assert!(!is_broad_workspace_root(r"C:\temp\ok-cfd-workspace"));
    }

    #[test]
    fn default_workspace_root_is_dedicated_safe_subfolder() {
        let def = default_workspace_root();
        assert!(
            def.ends_with("ok-cfd-workspace"),
            "expected ok-cfd-workspace subfolder, got: {def}"
        );
        assert!(
            !is_broad_workspace_root(&def),
            "default workspace_root must not be broad: {def}"
        );
    }
}
