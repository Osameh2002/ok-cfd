# OK (`ok-cfd`) — Clean-Room AI-Native CFD Engine (`v0.9.0-rc1`)

**OK (`ok-cfd`)** is a lightweight, Clean-Room, AI-native (**CLI + MCP + Bilingual Desktop GUI**) Computational Fluid Dynamics (CFD) engine written in **Rust** (`f64` conservation core), dual-licensed under **`MIT OR Apache-2.0`**.

> **Release Status (`v0.9.0-rc1` — Verification-Passed / External Validation Pending):** The internal Cargo/CLI binary version string intentionally remains **`0.1.0`** to preserve the frozen Phase 0 contract test (`tests/frozen/phase0_contract.rs` asserts `ok-cfd 0.1.0`). The first public release candidate tag is **`v0.9.0-rc1`** because numerical verification (`verified`) passes cleanly while raw primary experimental validation datasets (Ghia 1982, NASA TMR, Driver & Seegmiller) are not yet locked on disk (`Validation: Unproven`).
>
> **Smart Backend Routing (`--backend auto` / `--gpu-first`):** For meshes with `n_cells < 50_000`, `auto` (with or without `--gpu-first`) routes automatically to fast **`CPU (f64, AMG)`** so small/medium cases complete in ~`100–200 ms`; meshes with `n_cells >= 50_000` route to **`GPU-Resident Jacobi-PCG` (`f32` VRAM + `f64` refinement)**. Pass `--backend gpu` to force GPU execution on any mesh size. All CPU paths and GPU fallbacks default to **`AMG`**.

---

## Clean-Room & Licensing Statement
- Dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Strictly **Clean-Room**: no source code or configuration files are copied, translated, or ported from OpenFOAM (GPL-3.0) or commercial CFD solvers.
- All formulations derive from public literature (*Moukalled, Darwish & Mangani*; *Ferziger & Perić*; *Versteeg & Malalasekera*; *Jasak* 1996; *Vaněk, Mandel & Brezina* 1996; *Menter, Kuntz & Langtry* 2003; *Celik et al.* 2008; *ASME V&V 20*).
- **`COPYLEFT_HITS = 0`** across all three builds (default lean CPU CLI, `--features gpu` CLI, and `ok-gui` desktop binary).

## Workspace Architecture (9 Crates)

| Crate | Purpose | Status |
| --- | --- | --- |
| `crates/ok-core` | Strict `CaseSpec` (`deny_unknown_fields`), SI checks, `SHA256` provenance, `RunVerdict`, Celik (2008) GCI (`2D`/`3D`) | Implemented |
| `crates/ok-mesh` | SoA/LDU topology, CSR pattern, Gmsh v4.1 parser, 2D/3D/skewed/stretched/BFS generators, BVH wall distance (`rayon`) | Implemented |
| `crates/ok-linalg` | LDU & CSR sparse matrices, `PCG`, `BiCGSTAB`, Jacobi/SGS, Aggregation `AMG`, `ComputeBackend`, optional `GpuResidentContext` (`Jacobi-PCG` + `BiCGSTAB` WGSL, 1 GiB safe VRAM cap) | Implemented |
| `crates/ok-fvm` | Collocated fields, WLS gradients (`rayon`), Barth–Jespersen & Venkatakrishnan limiters, Rhie–Chow flux | Implemented |
| `crates/ok-solver` | Steady `SIMPLE` + `Boussinesq` + optional GPU pressure solve, transient `PISO`/`PIMPLE`, Menter (2003) `k-ω SST` (`O1`/`O2`, smooth all-`y+`), progress/stop hooks | Implemented |
| `crates/ok-io` | ParaView XML UnstructuredGrid (`.vtu`) and transient collection (`.pvd`) writers | Implemented |
| `crates/ok-mcp` | Pure-Rust line-delimited JSON-RPC 2.0 MCP server over `stdio` (7 tools, `backend`/`gpu_first`/`max_threads`, sandbox path guard) | Implemented |
| `crates/ok-cli` | `ok-cfd` binary (`validate`, `inspect-mesh`, `export-vtu`, `run --backend --gpu-first --max-threads`, `gci`, `mcp`, `gpu-info`, `version`) | Implemented |
| `crates/ok-gui` | Separate `ok-cfd-gui` binary (`eframe`/`egui 0.31.1` + `wgpu 24.0.5`, bilingual `FA/RTL` & `EN/LTR`, GPU contour viewport, live convergence chart, `--smoke-test`) | Implemented |

## GUI Stack Decision (`egui + wgpu` vs `Tauri 2`)
Pre-build host audit on `rustc 1.101.0 (x86_64-pc-windows-gnu)`:
- `node`, `npm`, `pnpm`, and `cargo-tauri` are **not installed** (WebView2 Runtime `159.0.4402.78` is present).
- To avoid pulling Node/npm toolchains or risking MSVC Build Tools bloat on drive `C:` (`~25.4 GB` free), the desktop GUI is implemented in pure Rust via **`eframe`/`egui 0.31.1` + `wgpu 24.0.5`** (`MIT OR Apache-2.0`), reusing the workspace's existing `wgpu 24` dependency with zero duplicate `wgpu` versions, zero Node/MSVC, and zero GPL dependencies.
- Persian (`RTL`) uses a clean-room zero-dependency Presentation Forms-B reshaper and BiDi line reorderer (`crates/ok-gui/src/fa_bidi.rs`) with runtime Windows system font loading (`C:\Windows\Fonts\tahoma.ttf`, fallback `segoeui.ttf` / `arial.ttf`).

## Release Artifacts (`dist/v0.9.0-rc1/`, `x86_64-pc-windows-gnu`)

| Artifact | Build Command | Notes |
| --- | --- | --- |
| `ok-cfd-cpu.exe` | `cargo build --release -p ok-cli` | Lean default CPU CLI (`AMG`, zero `wgpu`/GUI deps) |
| `ok-cfd-gpu.exe` | `cargo build --release -p ok-cli --features gpu` | Vulkan/DX12 `wgpu` GPU-Resident `Jacobi-PCG` & `BiCGSTAB` (`auto` threshold `50,000` cells) |
| `ok-cfd-gui.exe` | `cargo build --release -p ok-gui` | Bilingual `FA/RTL` & `EN/LTR` 100% `wgpu`-rendered desktop app |
| `LICENSE`, `README.md`, `SHA256SUMS.txt` | Copied & hashed | Dual license, release documentation, integrity checksums |

## Honest Verification & Validation Matrix (`v0.9.0-rc1`)

`verified` (code/analytical/mesh-convergence checks) is strictly separated from `validated` (comparison against locked primary experimental datasets):

| Benchmark | Result | Status |
| --- | --- | --- |
| Poiseuille 2D / Couette 2D / 3D Square Duct / 45° Skewed Channel | Matches exact analytical solutions (`< 1%` `L2`, `mass_imb < 1e-6`) | `PASS` (`Verified`) |
| De Vahl Davis `Ra = 1e6` (`64×64, β=1.8`, `AMG`, Phase 6A) | `Nu = 8.8275` vs `8.800` (`0.31%` error, `mass = 6.279e-12`) | `PASS` (`ReferenceNuInVVPlan`) |
| Lid-Driven Cavity `Re = 100` (`24/36/54`, `--dim 2d`) | `r21 = 1.5000`, `p = 2.2787`, `GCI_fine = 1.0288%` | `PASS` / **`Unproven`** (Ghia 1982 raw table not locked) |
| Turbulent Flat Plate `k-ω SST` All-`y+` (3 regimes, Phase 6A) | `Cf = 0.00330 / 0.00353 / 0.00336` (`spread = 6.76%`) | `PASS` / **`Unproven`** (TMR data not locked) |
| Backward-Facing Step `k-ω SST` `O2` BJ (`18/27/40`, Phase 6A) | `xr/H = 6.4119 → 6.8901 → 7.1296`, `p = 1.6693`, `GCI_fine = 4.5069%` | `PASS` / **`Unproven`** (Driver & Seegmiller table not locked) |
| Zero-Heap-Allocation Proofs (`--release`) | `PCG = 0`, `BiCGSTAB = 0`, `SIMPLE step = 0`, `AMG-PCG = 0` allocs | `PASS` |
| `GPU SpMV` Median-of-5 (2 warm-ups, `Quadro P600`, Vulkan) | `100K`: `up = 0.080–0.245 ms`, `kern = 0.120–0.167 ms` (`10.36–24.10×`); `250K`: `up = 0.162–0.163 ms`, `kern = 0.730–0.741 ms` (`3.22–5.19×`) | `PASS` (upload scales linearly with `N`) |
| `GPU-Resident Jacobi-PCG` vs `CPU AMG` (2 warm-ups, median-of-5, `Quadro P600`) | `100K` (`6.86 MiB`): `rel_res_f64 = 7.884e-13`, `diff = 3.856e-10`, idle run `166.47 ms` vs AMG `78.11 ms` solve / `146.80 ms` total (`0.47× / 0.87×`); QA run `199.88 ms` vs AMG `189.09 ms` solve / `369.87 ms` total (`0.95× / 1.81×`). `250K` (`17.16 MiB`): `rel_res_f64 = 7.245e-13`, `diff = 1.628e-10`, idle run `381.27 ms` vs AMG `166.13 ms` solve / `300.03 ms` total (`0.44× / 0.78×`); QA run `384.72 ms` vs AMG `267.75 ms` solve / `498.18 ms` total (`0.70× / 1.27×`). | `PASS` (hardware verified, `f64` parity) |
| `GPU-Resident BiCGSTAB` (`128×128`, nonsymmetric) | `outer = 3`, `inner = 62`, `rel_res_f64 = 1.814e-13`, `||x_gpu - x_cpu||_inf = 1.410e-10` | `PASS` |
| External OpenFOAM Cross-Check (Tier 3) | OpenFOAM not installed on build host | **`BLOCKED`** |

## Quick Start (CLI, GPU-First, MCP & GUI)

```powershell
# 1. Lean CPU CLI build (3.981 MiB, zero wgpu/GUI dependencies)
cargo build --release -p ok-cli

# 2. GPU-accelerated CLI build (12.947 MiB, Vulkan/DX12 wgpu)
cargo build --release -p ok-cli --features gpu
.\target\release\ok-cfd.exe gpu-info

# 3. Smart routing (n_cells < 50,000 -> fast CPU f64 AMG; >= 50,000 -> GPU-Resident; light CPU threads)
.\dist\v0.9.0-rc1\ok-cfd-gpu.exe run examples/cases/poiseuille_2d.json --out tmp/out.vtu --backend auto --gpu-first --max-threads 2

# 3b. Force GPU-Resident execution regardless of mesh size
.\dist\v0.9.0-rc1\ok-cfd-gpu.exe run examples/cases/poiseuille_2d.json --out tmp/out_gpu.vtu --backend gpu --max-threads 2

# 4. Run bilingual 100% GPU-rendered desktop GUI (or headless --smoke-test)
.\dist\v0.9.0-rc1\ok-cfd-gui.exe --smoke-test
.\dist\v0.9.0-rc1\ok-cfd-gui.exe

# 5. Start pure-Rust JSON-RPC 2.0 MCP server (supports backend/gpu_first/max_threads)
.\dist\v0.9.0-rc1\ok-cfd-cpu.exe mcp --workspace-root .
```

## Public GitHub `v0.9.0-rc1` Release Checklist (No Push Performed)
- [x] `cargo fmt --all -- --check` exits `0`.
- [x] `cargo clippy -- -D warnings` exits `0` for CPU, `--features gpu`, and `ok-gui`.
- [x] All 8 contract test suites (`phase0`..`phase6b`) + `ok-gui` unit tests (`fa_bidi::tests`) pass; SHA256 hashes of `phase0`..`phase6a` verified unchanged.
- [x] `zero_alloc.rs` and `zero_alloc_amg.rs` report `0` heap allocations in `--release`.
- [x] `COPYLEFT_HITS = 0` verified across CPU, GPU, and GUI dependency trees.
- [x] 3 distinct release binaries (`ok-cfd-cpu.exe`, `ok-cfd-gpu.exe`, `ok-cfd-gui.exe`) staged in `dist/v0.9.0-rc1/` with `LICENSE`, `README.md`, and `SHA256SUMS.txt`.
- [ ] Before `v1.0.0`: lock raw primary experimental datasets (Ghia 1982, NASA TMR, Driver & Seegmiller) to move Tier 2 validation status from `Unproven` to `Validated`.
- [ ] After project manager sign-off: tag `v0.9.0-rc1`, push, and attach `dist/v0.9.0-rc1/*` assets to GitHub Release.

## خلاصهٔ فارسی (`OK / ok-cfd` — نسخهٔ `v0.9.0-rc1`)
- **وضعیت صداقت نسخه:** نسخهٔ داخلی باینری برای حفظ تست یخ‌زدهٔ فاز ۰ (`ok-cfd 0.1.0`) فعلاً `0.1.0` مانده و اولین انتشار عمومی روی **`v0.9.0-rc1` (Verification-Passed / External Validation Pending)** تنظیم می‌شود.
- **آستانهٔ هوشمند بک‌اند:** در `--backend auto` (با یا بدون `--gpu-first`) مش‌های کوچک‌تر از `50,000` سلول سریعاً روی **`CPU (f64, AMG)`** اجرا می‌شوند و مش‌های `>= 50,000` سلول روی **`GPU-Resident Jacobi-PCG`** می‌روند؛ با `--backend gpu` مسیر GPU اجباری است و هر fallback پیش‌فرض به **`AMG`** برمی‌گردد.
- **سه باینری تفکیک‌شده در `dist/v0.9.0-rc1/`:** `ok-cfd-cpu.exe`، `ok-cfd-gpu.exe` و `ok-cfd-gui.exe` به‌همراه `LICENSE`، `README.md` و `SHA256SUMS.txt`.
