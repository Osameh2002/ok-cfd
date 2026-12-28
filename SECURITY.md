# Security Policy

## Reporting a Vulnerability
Please report security issues privately by opening a GitHub Security Advisory (preferred) or contacting the repository maintainers privately — **do not** post secrets, credentials, or active exploit payloads in public issues.

## Security Model & Scope

### 1. Local MCP Server Sandbox (`ok-cfd mcp`)
- `ok-cfd mcp` exposes `7` JSON-RPC 2.0 tools over local `stdio` only (no listening network port).
- File access is restricted to `--workspace-root` using canonical path checks (`ok-mcp`).
- **Recommended default:** The GUI sets `workspace_root` to a dedicated **`ok-cfd-workspace`** subfolder (never `USERPROFILE`, `HOME`, or a drive root). Avoid pointing MCP agents at broad system or home directories.

### 2. Optional BYOK Copilot (`AI & Agents` Hub)
- API keys entered in the **BYOK Copilot** tab are stored **strictly in RAM** (`SecretKey`, masked input, `Debug` prints `<redacted>`).
- Keys are **never** written to disk, logs, `.vtu`, `.pvd`, `.json` reports, SHA256 provenance, or git commits.
- Local Ollama (`http://127.0.0.1:11434/v1`) works with no API key.
- Heavy solver/export tool calls (`run_solver`, `run_gci_study`, `export_vtu`) pause for **explicit user approval** in the UI before executing.

### 3. Supported Versions
Security fixes target the latest published pre-release (`v0.9.x`).
