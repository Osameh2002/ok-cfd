<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK · ok-cfd — Clean-Room, Single-Binary, 100% Offline Rust CFD Workbench" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.9.6--beta-0EA5E9?style=flat-square" alt="Release v0.9.6-beta" />
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/offline-100%25%20%7C%20~9%20MB%20ZIP-0284C7?style=flat-square" alt="100% Offline ~9 MB ZIP" />
  <img src="https://img.shields.io/badge/Rust-x86__64--pc--windows--gnu-F97316?style=flat-square&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/Verification-Passed-16A34A?style=flat-square" alt="Verification: Passed" />
  <img src="https://img.shields.io/badge/Tier%202%20Validation-Partial%20%28BFS%20OutOfTolerance%29-D97706?style=flat-square" alt="Tier 2 Validation: Partial" />
</p>

**OK (`ok-cfd` `v0.9.6-beta`)** is a **100% offline, ~9 MB ZIP, Clean-Room, single-binary** CFD workbench written in **Rust** (`f64` conservation core), dual-licensed under **`MIT OR Apache-2.0`**. Built for mechanical engineering students and researchers on everyday laptops or slow/restricted connections, it now includes a **built-in parametric 2D geometry & mesh builder (no Gmsh needed)**, **single-source `XY` plots** inside both the GUI and offline printable HTML reports, external `.msh` Custom BC editing, and Excel-ready CSV exports.

> **Release Versioning Note (`v0.9.6-beta` / `internal binary version 0.1.0`):** The internal Cargo/CLI binary version string intentionally remains **`0.1.0`** to preserve the frozen Phase 0 contract test (`tests/frozen/phase0_contract.rs` asserts `ok-cfd 0.1.0`). CLI metadata reports `release_target: v0.9.6-beta` (keeping `v0.9.1` inside the `phase:` lineage string).
>
> **One Unified Download (`ok-cfd.exe` / `ok-cfd-v0.9.6-beta-windows-x64.zip`, ~9 MB):** Bundles **CPU (`f64`, `AMG`, `rayon`) + GPU (`wgpu` Vulkan/DX12) + Bilingual Desktop CFD Workbench (`OK` emblem) + CLI + MCP** in a single executable:
> - **Double-click (no arguments) or `OK CFD.lnk`:** detaches its own empty console (`FreeConsole`) and opens the **Offline Student CFD Workbench** GUI with the custom **Vortex & Streamlines `OK` icon**.
> - **With subcommands (`run`, `gci`, `validate-tier2`, `mcp`, `validate`, `inspect-mesh`, `export-vtu`, `gpu-info`, `version`, `--smoke-test`):** stays natively on the Windows console subsystem for reliable `stdio` MCP pipes and PowerShell/CMD capture.
> - **Smart Backend Routing:** In `--backend auto` (with or without `--gpu-first`), meshes with `n_cells < 50_000` run on fast **`CPU (f64, AMG)`**; meshes with `n_cells >= 50_000` route to **`GPU-Resident Jacobi-PCG` (`f32` VRAM + `f64` refinement)**. Pass `--backend gpu` to force GPU on any mesh. All CPU paths and GPU fallbacks default to **`AMG`**.

---

## Clean-Room, Licensing & Key Security
- Dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Strictly **Clean-Room**: no source code or configuration files are copied, translated, or ported from OpenFOAM (GPL-3.0) or commercial CFD solvers.
- All formulations derive exclusively from public literature:
  - *Moukalled, Darwish & Mangani* — *The Finite Volume Method in Computational Fluid Dynamics*
  - *Ferziger & Perić* — *Computational Methods for Fluid Dynamics*
  - *Versteeg & Malalasekera* — *An Introduction to Computational Fluid Dynamics*
  - *Jasak* (1996) — PhD Thesis (*Error Analysis and Estimation for the Finite Volume Method*)
  - *Vaněk, Mandel & Brezina* (1996) — Smoothed Aggregation Algebraic Multigrid (`AMG`)
  - *Menter, Kuntz & Langtry* (2003) — `k-ω SST` turbulence model (smooth all-`y+`)
  - *Celik et al.* (2008) — *Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications* (`GCI`)
  - *ASME V&V 20* — *Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*
- **`COPYLEFT_HITS = 0`** and **`TOKIO_HITS = 0`** across the unified dependency tree (`cargo tree -p ok-cli -e normal --format "{p} ({l})"`).
- **BYOK API Key & Sandbox Safety:** Optional OpenAI-compatible API keys remain **strictly in RAM** (masked field, `Debug` prints `<redacted>`, full error bodies sanitized **before** truncation, never persisted). Heavy tools require **explicit UI approval**. `BYOK Copilot` is **tested against local mock servers (`TcpListener`)**, not live paid cloud APIs. See [SECURITY.md](SECURITY.md).

## Workspace Architecture (9 Crates)

| Crate | Purpose | Status |
| --- | --- | --- |
| `crates/ok-core` | Strict `CaseSpec` (`deny_unknown_fields`), SI checks, `SHA256` provenance, `RunVerdict`, Celik (2008) GCI (`2D`/`3D`), Tier 2 comparator, raw NASA TMR curve parsers (`Cf`, `Cp`, `U+`/`y+`), anti-fabrication guard (`CodeToCodeParity` vs `OutOfTolerance` vs `Validated`) | Implemented |
| `crates/ok-mesh` | SoA/LDU topology, CSR, Gmsh v4.1 parser, **4 internal parametric 2D generators (`Nozzle/Diffuser`, `90° Elbow`, `Channel+Block`, `Parametric BFS ER=1.125`)**, 2D/3D/skewed/stretched generators, BVH wall distance (`rayon`) | Implemented |
| `crates/ok-linalg` | LDU & CSR sparse matrices, `PCG`, `BiCGSTAB`, Jacobi/SGS, Aggregation `AMG`, `ComputeBackend`, optional `GpuResidentContext` (`Jacobi-PCG` + `BiCGSTAB` WGSL, 1 GiB safe VRAM cap) | Implemented |
| `crates/ok-fvm` | Collocated fields, WLS gradients (`rayon`), Barth–Jespersen & Venkatakrishnan limiters, Rhie–Chow flux | Implemented |
| `crates/ok-solver` | Steady `SIMPLE` + `Boussinesq` + optional GPU pressure solve, transient `PISO`/`PIMPLE`, Menter (2003) `k-ω SST` (`O1`/`O2`, smooth all-`y+`), full-floor `BFS` `Cf`/`Cp` & flat-plate `U+(y+)` extractors | Implemented |
| `crates/ok-io` | ParaView `.vtu`/`.pvd`, Excel/Origin/Python **CSV** + `_profile.csv`, **single-source `profiles.rs` `XY` extractor** (`u(y)`, `p(x)`, `Cp(x)`, `Cf(x)`, `Nu(y)`), and **100% offline printable HTML reports** with embedded `<svg>` convergence + `XY` plots (zero `http://`/`https://`) | Implemented |
| `crates/ok-mcp` | Pure-Rust line-delimited JSON-RPC 2.0 MCP server over `stdio` (exactly **7 tools**, sandbox path guard) | Implemented |
| `crates/ok-gui` | Unified `eframe`/`egui 0.31.1` + `wgpu 24.0.5` bilingual CFD Workbench (`EN`/`FA` fixed `LEFT` sidebar, **`Geometry Builder`**, `Custom BC Editor`, **`XY Plots` tab**, `Export CSV`, `HTML Report`, uniform `Vectors`, `V&V Matrix`, `OK` icon, `Smart Advisor`, `AI & Agents` Hub) | Implemented |
| `crates/ok-cli` | Unified `ok-cfd.exe` (`gui`, `validate`, `validate-tier2`, `inspect-mesh`, `export-vtu`, `run --csv --report-html --lang`, `gci`, `mcp`, `gpu-info`, `version`, `--smoke-test`) + `windres` PE icon | Implemented |

## New in `v0.9.6-beta` — Parametric Mesher, `XY Plots`, & `BFS ER=1.125`
- **Internal Parametric 2D Geometry & Mesh Builder (`crates/ok-mesh/src/parametric.rs` — zero Gmsh needed):**
  - **Nozzle / Diffuser 2D** (smooth cosine transition + optional converging-diverging throat)
  - **90° Elbow / Bend 2D** (single seamless curvilinear grid, strictly positive Jacobian everywhere, `non_orth = 1.45°`)
  - **Channel + Rectangular Block 2D** (body-fitted grid cutout with named `obstacle` patch, `non_orth = 0.00°`)
  - **Parametric BFS 2D** (configurable `ER = (H_in + H) / H_in`, including exact **`ER = 1.125`** Driver & Seegmiller preset!)
  - Integrated in GUI under **`Geometry Builder` / `سازنده هندسه`** with 2-click presets (`Diffuser`, `90° Elbow`, `Block`, `BFS ER=1.125`), wireframe preview, and direct editing via the Phase 12 `Custom BC Editor`.
- **Single-Source Analytical `XY` Plots (`crates/ok-io/src/profiles.rs`):**
  - One canonical extractor feeds `_profile.csv`, the interactive GUI **`XY Plots` / `نمودارهای تحلیلی XY`** tab (next to `Convergence (log10)`), and embedded inline `<svg>` charts in the offline printable `HTML` report—eliminating numerical drift across outputs (`u(y)`, `p(x)`, `Cp(x)`, `Cf(x)`, and thermal local `Nu(y)`).
- **Raw Public Validation Data Tracking (`.gitignore` Fix):**
  - Added `!validation/datasets/raw/*.dat` so all 8 public-domain NASA Langley TMR / TMBWG `.dat` files (`~385 KB` total, verified by `validation/datasets/raw/SHA256SUMS.txt`) are trackable directly in Git without manual downloads.

## Honest Verification & Validation Matrix (`v0.9.6-beta`)

### Tier 1 — Parametric Meshes & Numerical Verification (`Verified`)

| Geometry / Benchmark | Cells / Faces | Quality (`non_orth` / `skew` / `gauss`) | Solver Result | Status |
| --- | --- | --- | --- | --- |
| `Nozzle / Diffuser` (smooth) | `512` (`976i/1120b`) | `6.29°` / `4.72e-3` / `6.94e-18` | `53 iters`, `mass = 1.64e-11`, `res_p = 6.56e-6` | `PASS` |
| `Converging-Diverging Nozzle` | `512` (`976i/1120b`) | `17.02°` / `2.59e-2` / `3.47e-18` | Verified topology & closure | `PASS` |
| `90° Elbow / Bend` | `480` (`908i/1064b`) | `1.45°` / `2.36e-2` / `1.73e-18` | Verified topology & closure | `PASS` |
| `Channel + Rectangular Block` | `702` (`1337i/1538b`) | `0.00°` / `3.16e-14` / `1.73e-18` | `53 iters`, `mass = 1.97e-11`, `res_p = 9.39e-6` | `PASS` |
| `Parametric BFS ER=1.125` | `1872` (`3654i/3924b`) | `0.00°` / `3.28e-13` / `1.11e-16` | Verified topology & closure | `PASS` |
| Zero-Heap-Allocation Proofs (`--release`) | `PCG`, `BiCGSTAB`, `SIMPLE`, `AMG` | `PCG_ALLOCS=0`, `BICGSTAB_ALLOCS=0`, `SIMPLE_STEP_ALLOCS=0`, `AMG_PCG_ALLOCS=0` | `PASS` | `PASS` |
| `GPU-Resident` (`Quadro P600`, Vulkan) | `100K` / `250K` / `BiCGSTAB` | `rel_res_f64 = 7.884e-13` / `7.245e-13` / `1.814e-13` | Hardware verified | `PASS` |

### Tier 2 — Classic Benchmarks (`validate-tier2`)

#### Backward-Facing Step `k-ω SST` (`Re_H = 36000`): **`ER = 1.125`** (Matched) vs **`ER = 1.5`** (Legacy)

*(Strict `10%` tolerance is NOT loosened. Matching Driver & Seegmiller's `ER = 1.125` and `x/H ∈ [-9, 40]` covers ALL `20` `Cf` points and ALL `33` bottom-wall `Cp` points, nearly halving `Cp` RMSE; remaining discrepancy honestly reflects uniform inlet velocity vs developed turbulent lab channel profile and finite near-wall `y+`.)*

| Geometry & Scheme | `cells` | `iters` / `mass` | `y+` | `xr/H_sim` (`vs 6.2787`) | `Cf(x/H)` RMSE / `L2_rel` / `L_inf` | `Cp(x/H)` RMSE / `L2_rel` / `L_inf` | Verdict |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `ER=1.5` `O1` (`N=18`, `n_cf=12`, `n_cp=18`) | `2106` | `741` / `8.31e-11` | `[2.95, 73.66]` | `5.6925` (`err=9.34%`) | `6.1384e-4` / `57.45%` / `1.3248e-3` | `1.5459e-1` / `103.09%` / `2.1331e-1` | **`OutOfTolerance`** |
| `ER=1.5` `O2(BJ)` (`N=27`, `n_cf=12`, `n_cp=18`) | `4725` | `1432` / `3.75e-10` | `[1.40, 36.56]` | `6.8819` (`err=9.61%`) | `5.5016e-4` / `51.49%` / `1.1291e-3` | `1.1746e-1` / `78.33%` / `2.0696e-1` | **`OutOfTolerance`** |
| **`ER=1.125`** `O1` (`N=18`, `n_cf=20`, `n_cp=33`) | `4212` | `533` / `1.76e-10` | `[4.22, 155.59]` | `3.9700` (`err=36.77%`) | `1.1912e-3` / `67.65%` / `2.3679e-3` | `9.4581e-2` / `88.44%` / `2.3708e-1` | **`OutOfTolerance`** |
| **`ER=1.125`** `O2(BJ)` (`N=24`, `n_cf=20`, `n_cp=33`) | `7488` | `1008` / `2.60e-10` | `[1.51, 80.13]` | `5.1488` (`err=18.00%`) | `9.7668e-4` / `55.46%` / `2.1387e-3` | **`6.7726e-2` / `63.33%` / `1.3288e-1`** | **`OutOfTolerance`** |

#### Turbulent Flat Plate `k-ω SST` (`Re_unit = 5e6`, `L = 2.0`, `64×32` stretched — **`CodeToCodeParity`**)
- `Cf` point vs NASA TMR `FUN3D` (`N=208896`): `0.002645` vs `0.002717` (**`err = 2.67%`**, `Re_x_mismatch = 1.47%`)
- `Cf(x)` curve vs `FUN3D`: `n=399`, `RMSE=5.3964e-5`, **`L2_rel = 1.71%`**, `L_inf=2.1448e-4`
- `Cf(x)` curve vs `White 6-112a`: `n=985`, `RMSE=1.9835e-4`, **`L2_rel = 6.66%`**, `L_inf=1.1158e-3`
- `U+(log10 y+)` vs `SST/SST-V` (`x=0.97008`): `n=229`, `RMSE=0.8288`, **`L2_rel = 3.58%`**, `L_inf=1.0245`

#### De Vahl Davis (`SECONDARY_BENCHMARK`, `docs/VV_PLAN.md`) & Pending / Blocked Items
- `Ra=1e3` (`0.09%`), `1e4` (`0.95%`), `1e5` stretched `64×64` (`0.03%`), `1e6` stretched `64×64` (`0.31%`) — `Unproven (SECONDARY_BENCHMARK)`.
- **Ghia et al. (1982):** **`PENDING_PRIMARY_SOURCE`**.
- **Tier 3 OpenFOAM:** **`BLOCKED`** (OpenFOAM not in `PATH`, WSL not installed).
- **BYOK Copilot:** **`Tested against local mock server`**.

## Quick Start (`dist/v0.9.6-beta/` & `dist/current/`)

```powershell
# Launch Offline Student CFD Workbench (GUI with Geometry Builder & XY Plots)
.\dist\current\ok-cfd.exe gui
.\dist\current\ok-cfd.exe --smoke-test

# CLI template run with Excel CSV + offline Persian HTML report (with embedded XY SVG plots)
.\dist\current\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --out tmp\channel.vtu --csv tmp\channel.csv --report-html tmp\channel_fa.html --lang fa

# Honest Tier 2 audit (legacy ER=1.5 + Driver & Seegmiller matched ER=1.125)
.\dist\current\ok-cfd.exe validate-tier2 --run-bfs

# Sync dist\current\ and Windows shortcuts after any new release build
.\scripts\deploy_current.ps1 -VersionDir "dist\v0.9.6-beta" -ReleaseLabel "v0.9.6-beta" -StageFromTarget -CreateZip

# Start sandboxed MCP stdio server (exactly 7 tools)
.\dist\current\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

## خلاصهٔ فارسی (`OK / ok-cfd` — نسخهٔ `v0.9.6-beta`)
- **هندسه و مش‌ساز پارامتریک داخلی (بدون نیاز به Gmsh):** ۴ هندسهٔ آماده (`Nozzle / Diffuser`، `90° Elbow`، `Channel + Block` با patch دیوارهٔ `obstacle`، و `Parametric BFS` با نسبت انبساط دقیق `ER=1.125`) با بستار گوس در حد دقت ماشین (`1e-18..1e-16`) و پیش‌نمایش wireframe در بخش **`سازنده هندسه`** پنل چپ (`LEFT` ثابت).
- **نمودارهای تحلیلی `XY` تک‌منبع:** ماژول مشترک `crates/ok-io/src/profiles.rs` هم‌زمان فایل `_profile.csv`، تب **`نمودارهای تحلیلی XY`** داخل GUI و `<svg>`های گزارش چاپی آفلاین `HTML` (`u(y)`, `p(x)`, `Cp(x)`, `Cf(x)`, `Nu(y)`) را بدون هیچ لینک خارجی تغذیه می‌کند.
- **راستی‌آزمایی `BFS ER=1.125` در برابر `ER=1.5`:** با منطبق‌سازی `ER=1.125` و طول `x/H ∈ [-9, 40]` روی تمام `20` نقطهٔ `Cf` و `33` نقطهٔ `Cp` آزمایشگاه، خطای `RMSE` منحنی `Cp` از `0.117` (`ER=1.5 O2`) به **`0.068`** (`ER=1.125 O2`, `L2_rel=63.33%`) کاهش یافت و `xr/H` روی `O2(BJ)` برابر **`5.1488`** (`err=18.00%`) شد؛ هر دو طرح همچنان صادقانه **`OutOfTolerance`** گزارش می‌شوند (علت: پروفیل ورودی یکنواخت در برابر جریان توسعه‌یافتهٔ کانال آزمایشگاه و `y+` محدود).
- **ردیابی فایل‌های خام عمومی در Git:** با افزودن `!validation/datasets/raw/*.dat` در `.gitignore`، تمام ۸ فایل عمومی NASA TMR/TMBWG (`~385 KB`) قابل track شدن در مخزن هستند.
