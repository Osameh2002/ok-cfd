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

## 4. Frozen Tests & Anti-Tampering Lock
- **`tests/frozen/` is immutable.** Never weaken, skip, comment out, or delete assertions in `tests/frozen/` to force a passing build.
- Official verification commands (must pass cleanly with zero warnings):
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`
  - `cargo tree --format "{p} ({l})"`
- Run Python scripts (such as hooks) via the verified `uv` Python binary: `C:/Users/winte/AppData/Roaming/uv/python/cpython-3.14-windows-x86_64-none/python.exe`.

## 5. End-of-Phase QA Bundle & Permanent Cleanup Policy
At the close of every release/update or phase:
1. Inside `E:\ok-cfd\qa_artifacts\current\`, keep **only the latest report folder** (e.g., `v0.9.2_report.txt` and optional flat bundle zip verified with `tar -tf`; delete older `phase_*` / previous release report directories).
2. Inside `E:\ok-cfd\dist\`, after confirming the new version build succeeds, **delete all older version directories** so only **one current version folder** (e.g., `dist\v0.9.2\`) plus the **stable shortcut target `dist\current\`** remain.
3. Clear temporary files in `E:\ok-cfd\tmp\` and remove obsolete binaries in `E:\ok-cfd\target\release\` (preserving the active build outputs and active regression suite `tests/frozen/*.rs`).
