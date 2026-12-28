"""Fail-closed PreToolUse safety gate for OK (ok-cfd).

Blocks:
1. Any edit/write targeting tests/frozen/.
2. Any recursive delete outside E:\\ok-cfd\\tmp.
3. Any destructive deletion/modification targeting drive C:.
4. Any shell command attempting to write/modify/remove files under tests/frozen/.

Critical Antigravity hook contract:
- Always exit with code 0.
- Emit exact JSON on stdout: {"decision": "deny", "reason": "..."} when blocked
  (including inside the fail-closed exception handler), or {"decision": "allow"}.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import PureWindowsPath


ALLOWED_TMP_ROOT = "e:/ok-cfd/tmp"
FROZEN_PATTERN = re.compile(r"(^|[\\/\"'\s=:])tests[\\/]+frozen([\\/\"'\s]|$)", re.IGNORECASE)
C_DRIVE_PATH_PATTERN = re.compile(r"(^|[\s\"'=:(\[,;])c:[\\/]", re.IGNORECASE)
C_DRIVE_ROOT_PATTERN = re.compile(r"(^|[\s\"'=:(\[,;])c:([\\/]*($|[\s\"'),;]))", re.IGNORECASE)
CHAIN_OPERATORS = re.compile(r"(&&|\|\||;|\||\r|\n|`|\$\()")

RECURSIVE_DELETE_PATTERNS = [
    re.compile(r"\brm\s+[^\r\n]*-[^\r\n]*(?:r[^\r\n]*f|f[^\r\n]*r|r\b|--recursive)", re.IGNORECASE),
    re.compile(r"\b(?:rmdir|rd)\s+[^\r\n]*/s\b", re.IGNORECASE),
    re.compile(r"\b(?:del|erase)\s+[^\r\n]*/s\b", re.IGNORECASE),
    re.compile(r"\b(?:remove-item|ri|rm)\b[^\r\n]*-recurse\b", re.IGNORECASE),
]

DESTRUCTIVE_C_PATTERNS = [
    re.compile(r"\bformat(?:\.com)?\s+c:", re.IGNORECASE),
    re.compile(r"\bdiskpart\b", re.IGNORECASE),
    re.compile(r"\bcipher\s+/w:c:", re.IGNORECASE),
    re.compile(
        r"\b(?:rm|rmdir|rd|del|erase|remove-item|ri|move-item|mi|mv|rename-item|rni|"
        r"clear-content|clc|set-content|sc|out-file|add-content|ac|takeown|icacls|attrib)\b"
        r"[^\r\n]*\bc:[\\/]",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:rmdir|rd|del|erase|remove-item|ri|rm)\b[^\r\n]*\bc:(?:[\\/]*)(?:[\s\"']|$)", re.IGNORECASE),
    re.compile(r">>?\s*[\"']?c:[\\/]", re.IGNORECASE),
]

FROZEN_CMD_MUTATION_PATTERNS = [
    re.compile(
        r"\b(?:rm|rmdir|rd|del|erase|remove-item|ri|move-item|mi|mv|copy-item|cp|copy|"
        r"rename-item|rni|set-content|sc|add-content|ac|out-file|clear-content|clc|"
        r"truncate|tee|sed\s+-i|perl\s+-i|chmod|attrib)\b[^\r\n]*tests[\\/]+frozen",
        re.IGNORECASE,
    ),
    re.compile(r">>?\s*[\"']?[^\s\"']*tests[\\/]+frozen", re.IGNORECASE),
]


def emit(decision: str, reason: str | None = None) -> None:
    payload: dict[str, str] = {"decision": decision}
    if reason is not None:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def norm_path(raw: str) -> str:
    return raw.strip().strip('"').strip("'").replace("\\", "/").lower()


def is_strictly_inside_tmp(raw_target: str) -> bool:
    cleaned = raw_target.strip().strip('"').strip("'")
    if not cleaned or ".." in cleaned:
        return False
    norm = cleaned.replace("\\", "/").lower()
    if norm.startswith("e:/ok-cfd/tmp/"):
        return True
    if norm == ALLOWED_TMP_ROOT:
        return True
    try:
        resolved = str(PureWindowsPath(cleaned)).replace("\\", "/").lower()
    except Exception:
        return False
    return resolved == ALLOWED_TMP_ROOT or resolved.startswith("e:/ok-cfd/tmp/")


def extract_delete_targets(cmd: str) -> list[str]:
    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', cmd)
    candidates = [a or b for a, b in quoted]
    stripped = re.sub(r'"[^"]*"|\'[^\']*\'', " ", cmd)
    for tok in stripped.split():
        low = tok.lower()
        if low.startswith("-") or low.startswith("/"):
            continue
        if low in {
            "rm",
            "rmdir",
            "rd",
            "del",
            "erase",
            "remove-item",
            "ri",
            "-path",
            "-literalpath",
            "-force",
            "-recurse",
            "-erroraction",
            "silentlycontinue",
            "continue",
            "stop",
        }:
            continue
        candidates.append(tok)
    return candidates


def check_file_tool(tool_name: str, tool_input: dict) -> tuple[str, str | None]:
    path_val = (
        tool_input.get("Path")
        or tool_input.get("path")
        or tool_input.get("file_path")
        or tool_input.get("target_file")
        or ""
    )
    if not isinstance(path_val, str) or not path_val.strip():
        return "deny", f"{tool_name} missing target path (fail-closed)."

    norm = norm_path(path_val)
    if re.search(r"(^|/)tests/frozen(/|$)", norm):
        return "deny", "Blocked: tests/frozen/ is immutable and cannot be edited or overwritten."
    if norm.startswith("c:/") or norm == "c:":
        return "deny", "Blocked: writing or editing on drive C: is forbidden; keep all files inside E:\\ok-cfd."
    return "allow", None


def check_run_command(tool_input: dict) -> tuple[str, str | None]:
    cmd = (
        tool_input.get("CommandLine")
        or tool_input.get("command")
        or tool_input.get("cmd")
        or ""
    )
    if not isinstance(cmd, str):
        return "deny", "run_command payload has non-string command (fail-closed)."

    # 1. Block destructive actions targeting drive C:
    for pat in DESTRUCTIVE_C_PATTERNS:
        if pat.search(cmd):
            return "deny", "Blocked: destructive command targeting drive C: is strictly forbidden."

    # 2. Block shell mutations on tests/frozen/
    for pat in FROZEN_CMD_MUTATION_PATTERNS:
        if pat.search(cmd):
            return "deny", "Blocked: mutating tests/frozen/ via shell command is strictly forbidden."
    if FROZEN_PATTERN.search(cmd) and re.search(r"(?:>>?|\bwrite\b|\bunlink\b|\brmtree\b|\bremove\b)", cmd, re.IGNORECASE):
        return "deny", "Blocked: possible write or delete targeting tests/frozen/."

    # 3. Block recursive deletion outside E:\ok-cfd\tmp
    for pat in RECURSIVE_DELETE_PATTERNS:
        if pat.search(cmd):
            if CHAIN_OPERATORS.search(cmd):
                return "deny", "Blocked: chained recursive delete command is not allowed."
            if C_DRIVE_PATH_PATTERN.search(cmd) or C_DRIVE_ROOT_PATTERN.search(cmd):
                return "deny", "Blocked: recursive delete targeting drive C: is strictly forbidden."
            targets = extract_delete_targets(cmd)
            if not targets or not all(is_strictly_inside_tmp(t) for t in targets):
                return (
                    "deny",
                    "Blocked: recursive deletion is permitted only strictly inside E:\\ok-cfd\\tmp.",
                )

    return "allow", None


def evaluate(payload: dict) -> tuple[str, str | None]:
    if not isinstance(payload, dict):
        return "deny", "Invalid hook payload type (fail-closed)."

    tool_name = str(payload.get("tool_name") or payload.get("tool") or payload.get("name") or "")
    tool_input = payload.get("tool_input")
    if tool_input is None:
        tool_input = payload.get("input")
    if tool_input is None:
        tool_input = payload.get("arguments")
    if tool_input is None:
        tool_input = payload.get("params")

    if not isinstance(tool_input, dict):
        return "deny", f"Missing or invalid tool_input for {tool_name or 'unknown'} (fail-closed)."

    lowered = tool_name.lower()
    if lowered in {"edit_file", "write_file"}:
        return check_file_tool(tool_name, tool_input)
    if lowered == "run_command":
        return check_run_command(tool_input)
    return "allow", None


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw or not raw.strip():
            emit("deny", "Empty hook input payload (fail-closed).")
            return 0
        payload = json.loads(raw)
        decision, reason = evaluate(payload)
        emit(decision, reason)
        return 0
    except Exception as exc:
        emit("deny", f"Safety gate exception (fail-closed): {type(exc).__name__}: {exc}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
