# OK (`ok-cfd`) — Agent Governance & Repository Rules

## 1. Workspace & Drive Lock (`E:\ok-cfd` Only)
- Project root is strictly **`E:\ok-cfd`**.
- **Never** create, modify, cache, or delete files on drive `C:` or outside `E:\ok-cfd`.
- Rust build outputs are locked to `E:/ok-cfd/target` via `.cargo/config.toml`; Rust toolchain lives in `E:\rust-env`.
- Temporary scratch files belong strictly in `E:\ok-cfd\tmp`.

## 2. Clean-Room & Licensing Mandate
- License: **`MIT OR Apache-2.0`**.
- **Absolute Clean-Room:** Never copy, translate, or port code or configuration files from OpenFOAM (GPL-3.0) or ANSYS. Formulations derive solely from public literature (*Moukalled/Darwish/Mangani*, *Ferziger & Perić*, *Versteeg & Malalasekera*, *Jasak* thesis, *ASME V&V 20*).
- **Zero Copyleft Dependencies:** No `GPL`, `LGPL`, or `AGPL` crates in `Cargo.lock`. Verify with `cargo tree --format "{p} ({l})"`.
- Permissive licenses only (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`, `MPL-2.0` only if justified—prefer MIT/Apache/BSD).

## 3. Numerical & Memory Discipline (Solver Phases)
- **Zero Heap Allocation in Hot Loops:** Core solver iteration loops (linear solvers, assembly, flux sweeps) must preallocate buffers and forbid `Vec::push`, `Box::new`, or `.clone()` per cell/face/iteration.
- **Double Precision Conservation:** Use `f64` for mass, momentum, and energy conservation balances, residual norms, and GCI calculations.
- **SI Units Only:** Every physical parameter and boundary condition uses base/derived SI units.
- **Explicit Status Vocabulary:** Report outcomes exclusively as `PASS`, `PARTIAL`, `BLOCKED`, `UNPROVEN`, or `FAILED`. Keep `verified` distinct from `validated`.

## 4. Frozen Tests, Two-Tier Test Policy & Anti-Tampering Lock
- **`tests/frozen/` is immutable.** Never weaken, skip, comment out, or delete assertions in `tests/frozen/` to force a passing build.
- **Two-Tier Test Policy (laptop CPU/GPU protection):**
  - **Intermediate phases (`23`, `24`, `25`) — Fast Affected Gate ONLY (do NOT run full `cargo test --workspace`):**
    1. `cargo fmt --all -- --check`
    2. `cargo clippy --workspace --all-targets -- -D warnings`
    3. `cargo test --release -p ok-solver --test zero_alloc -- --nocapture`
    4. `cargo test --release -p ok-linalg --test zero_alloc_amg -- --nocapture`
    5. `cargo test -p ok-gui --lib`
    6. Contract tests affected by modified crates/files (e.g., Phase 23 UI/docs: `phase7_unified_ai_contract`, `phase11_v1_readiness`, `phase15_cad_ui_ux`, `phase17_project_labs_polish`, `phase18_release_gate`, `phase19_postproc_sweep_fix`, and `phase23_fluent_ui_icons_readme`).
    7. Untouched heavy solver tests (`phase2`, `phase3`, `phase4`, `phase5`, `phase6a`, `phase6b`, `phase20`, `phase21`, `phase22`, etc.) must be logged transparently in the QA report as **`SKIPPED_UNCHANGED (deferred to Phase 26 full release gate)`**.
  - **Release gate (`Phase 26`) — Full Workspace Run:**
    - Run `cargo test --workspace` once in full alongside `cargo tree --format "{p} ({l})"` before closing Phase 26.
- Run Python scripts (such as hooks) via the verified `uv` Python binary: `C:/Users/winte/AppData/Roaming/uv/python/cpython-3.14-windows-x86_64-none/python.exe`.

## 5. End-of-Phase QA Bundle, Auto Shortcut Sync & Permanent Cleanup Policy
At the close of every release/update or phase:
1. **Mandatory post-build sync (`scripts/deploy_current.ps1`):** After every successful new build, run **`scripts/deploy_current.ps1`** (e.g., `.\scripts\deploy_current.ps1 -VersionDir "dist\v0.9.3-rc1" -ReleaseLabel "v0.9.3-rc1"`) so that:
   - `E:\ok-cfd\dist\current\` is synced with the latest `ok-cfd.exe`, `ok-cfd-icon.ico`, `LICENSE*`, `README.md`, and `SHA256SUMS.txt`.
   - Both Windows shortcuts **`Desktop\OK CFD.lnk`** and **`%APPDATA%\Microsoft\Windows\Start Menu\Programs\OK CFD.lnk`** are rewritten with fixed target `E:\ok-cfd\dist\current\ok-cfd.exe`, `WorkingDirectory = E:\ok-cfd\dist\current`, `IconLocation = E:\ok-cfd\dist\current\ok-cfd-icon.ico,0`, and updated `Description`.
   - The Windows shell icon cache is refreshed (`ie4uinit.exe -show`).
   - **`SHA256(dist\current\ok-cfd.exe) == SHA256(dist\<release>\ok-cfd.exe)`** is verified and recorded alongside a readback of both `.lnk` files' properties.
2. **Mandatory Single-Phase, Single-Report Cleanup Policy:** At the close of every phase/release:
   - Delete **all** previous phase report and bundle files inside `E:\ok-cfd\qa_artifacts\current\` (every `*_report*.txt` and `phase_*_bundle*.zip` other than the current phase).
   - Delete **all** older directories inside `E:\ok-cfd\dist\` (except `dist\<current_release>\` and `dist\current\`).
   - Delete **all** extra directories/files inside `E:\ok-cfd\qa_artifacts\*` (except `current\`).
   - Delete **all** contents of `E:\ok-cfd\tmp\*`.
   - The final QA report **must** print `Get-ChildItem E:\ok-cfd\qa_artifacts\current\` confirming **exact count = `2` files**: `<current_release>_report.txt` and `phase_<N>_bundle.zip` (flat bundle verified with `tar -tf`).
   - Remove obsolete binaries in `E:\ok-cfd\target\release\` while preserving the active build outputs and active regression suite `tests/frozen/*.rs`.
3. **Local-Only Git Commit Policy (No `git push` through Phase 26):**
   - GitHub push is paused through Phase 26; after each phase's QA passes, create one local-only `git commit` after verifying zero binaries/screenshots/artifacts are staged. Keep `qa_artifacts\current\` strictly to 2 files (latest report + latest flat bundle zip).
