# Contributing to OK (`ok-cfd`)

Thank you for helping improve **OK (`ok-cfd`)**. Please follow these core engineering rules before opening a pull request:

## 1. Clean-Room & Licensing
- All contributions are dual-licensed under **`MIT OR Apache-2.0`**.
- **Strictly Clean-Room:** Do **not** copy, translate, or port code or configs from OpenFOAM (`GPL-3.0`) or commercial CFD solvers. Base formulations on public textbooks and papers (see [README.md](README.md)).
- **Zero Copyleft Dependencies:** No `GPL`, `LGPL`, or `AGPL` crates may enter `Cargo.lock`. Verify with `cargo tree --format "{p} ({l})"`.

## 2. Numerical & Frozen-Test Discipline
- Keep mass, momentum, energy conservation, residuals, and GCI math in `f64` and SI units.
- Keep hot solver loops free of heap allocations (`crates/ok-solver/tests/zero_alloc.rs`, `crates/ok-linalg/tests/zero_alloc_amg.rs`).
- **Do not weaken or delete assertions in `tests/frozen/*.rs`.** Frozen contract tests verify cumulative backward compatibility across phases.
- Keep `verified` (numerical/analytical checks) strictly separate from `validated` (locked primary experimental datasets).

## 3. Required Local Checks
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p ok-cli --no-default-features --test phase0_contract
```

If you modify `assets/ok-cfd-icon.svg`, regenerate the raster icons and `.ico` via `scripts/gen_brand_assets.py` instead of editing binaries manually.
