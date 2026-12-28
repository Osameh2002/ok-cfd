<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK · ok-cfd — Clean-Room, Single-Binary, 100% Offline Rust CFD Workbench" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.9.5--beta-0EA5E9?style=flat-square" alt="Release v0.9.5-beta" />
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/offline-100%25%20%7C%20~9%20MB%20ZIP-0284C7?style=flat-square" alt="100% Offline ~9 MB ZIP" />
  <img src="https://img.shields.io/badge/Rust-x86__64--pc--windows--gnu-F97316?style=flat-square&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/Verification-Passed-16A34A?style=flat-square" alt="Verification: Passed" />
  <img src="https://img.shields.io/badge/Tier%202%20Validation-Partial%20%28BFS%20OutOfTolerance%29-D97706?style=flat-square" alt="Tier 2 Validation: Partial" />
</p>

**OK (`ok-cfd` `v0.9.5-beta`)** is a **100% offline, ~9 MB ZIP, Clean-Room, single-binary** CFD workbench written in **Rust** (`f64` conservation core), dual-licensed under **`MIT OR Apache-2.0`**. It is built so mechanical engineering students and researchers—especially on slow or restricted internet connections and everyday laptops—can run real 2D/3D CFD coursework, edit boundary conditions on external Gmsh meshes, export Excel-ready CSV tables, and print self-contained HTML engineering reports without downloading gigabytes of proprietary or cracked software.

> **Release Versioning Note (`v0.9.5-beta` / `internal binary version 0.1.0`):** The internal Cargo/CLI binary version string intentionally remains **`0.1.0`** to preserve the frozen Phase 0 contract test (`tests/frozen/phase0_contract.rs` asserts `ok-cfd 0.1.0`). CLI metadata reports `release_target: v0.9.5-beta`.
>
> **One Unified Download (`ok-cfd.exe` / `ok-cfd-v0.9.5-beta-windows-x64.zip`, ~9 MB):** Bundles **CPU (`f64`, `AMG`, `rayon`) + GPU (`wgpu` Vulkan/DX12) + Bilingual Desktop CFD Workbench (`OK` emblem) + CLI + MCP** in a single executable:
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
- **BYOK API Key & Sandbox Safety:** Optional OpenAI-compatible API keys are held **strictly in RAM** (masked password field, `Debug` prints `<redacted>`, full error bodies sanitized **before** truncation, never written to disk, logs, `.vtu`, `.csv`, `.html`, `.json`, SHA256 provenance, or git). Heavy tools (`run_solver`, `run_gci_study`, `export_vtu`) require **explicit user approval** in the UI before executing. The default MCP sandbox points to a dedicated **`ok-cfd-workspace`** subfolder. **Honest Testing Note:** `BYOK Copilot` is **tested against local mock servers (`TcpListener`)**, not live paid cloud API endpoints. See [SECURITY.md](SECURITY.md).

## Workspace Architecture (9 Crates)

| Crate | Purpose | Status |
| --- | --- | --- |
| `crates/ok-core` | Strict `CaseSpec` (`deny_unknown_fields`), SI checks, `SHA256` provenance, `RunVerdict`, Celik (2008) GCI (`2D`/`3D`), Tier 2 validation comparator, raw NASA TMR curve parsers (`Cf`, `Cp`, `U+`/`y+`), and anti-fabrication guard (`CodeToCodeParity` vs `OutOfTolerance` vs `Validated`) | Implemented |
| `crates/ok-mesh` | SoA/LDU topology, CSR pattern, Gmsh v4.1 parser, 2D/3D/skewed/stretched/BFS generators, BVH wall distance (`rayon`) | Implemented |
| `crates/ok-linalg` | LDU & CSR sparse matrices, `PCG`, `BiCGSTAB`, Jacobi/SGS, Aggregation `AMG`, `ComputeBackend`, optional `GpuResidentContext` (`Jacobi-PCG` + `BiCGSTAB` WGSL, 1 GiB safe VRAM cap) | Implemented |
| `crates/ok-fvm` | Collocated fields, WLS gradients (`rayon`), Barth–Jespersen & Venkatakrishnan limiters, Rhie–Chow flux | Implemented |
| `crates/ok-solver` | Steady `SIMPLE` + `Boussinesq` + optional GPU pressure solve, transient `PISO`/`PIMPLE`, Menter (2003) `k-ω SST` (`O1`/`O2`, smooth all-`y+`), BFS `Cf`/`Cp` & flat-plate `U+(y+)` extractors | Implemented |
| `crates/ok-io` | ParaView XML `.vtu`/`.pvd` writers, Excel/Origin/Python **CSV** + companion `_profile.csv` exporter, and **100% offline printable HTML report** writer (inline `<svg>` `log10` chart, `dir="rtl"` FA / `dir="ltr"` EN, zero `http://`/`https://`) | Implemented |
| `crates/ok-mcp` | Pure-Rust line-delimited JSON-RPC 2.0 MCP server over `stdio` (exactly **7 tools**, `backend`/`gpu_first`/`max_threads`, sandbox path guard) | Implemented |
| `crates/ok-gui` | Unified `eframe`/`egui 0.31.1` + `wgpu 24.0.5` bilingual CFD Workbench (`EN`/`FA` fixed left sidebar, **`Custom BC Editor`** for external `.msh`, `Open Case`/`Save Case` `.json`, `Export CSV`, `HTML Report`, uniform `Vectors`, `V&V Matrix` drawer, `OK` icon, `Smart Advisor`, `AI & Agents` Hub) | Implemented |
| `crates/ok-cli` | Unified `ok-cfd.exe` (`gui` on double-click via `FreeConsole`, `validate`, `validate-tier2`, `inspect-mesh`, `export-vtu`, `run --csv --report-html --lang`, `gci`, `mcp`, `gpu-info`, `version`, `--smoke-test`) + `windres` PE icon embedding | Implemented |

## New in `v0.9.5-beta` — Offline Student CFD Workbench
- **Custom BC Editor on External Gmsh `.msh` v4.1:** Loading any valid extruded 2D `.msh` lists all physical patches (automatically marking `front_and_back`/`front_back` as 2D empty `Symmetry`), suggests smart defaults by patch name, and lets students configure **`Inlet` (`u, v[, T]`)**, **`Outlet` (`p`)**, **`Wall` (`u_w`, adiabatic or fixed `T_w`)**, **`Symmetry`**, and fluid properties (`rho`, `mu`, optional energy `cp`, `k`). Clicking **Start** runs the real `ok-solver` engine on that mesh with contours, vectors, residuals, and mass imbalance. Invalid 3D meshes, missing outlets, or non-positive properties are rejected cleanly with bilingual messages.
- **Student Starter Templates (`examples/student_templates/`):** Ready-to-edit templates (`01_pipe_channel_laminar.json`, `02_heated_cavity_natural_convection.json`, `03_backward_step_turbulent.json`, `04_custom_gmsh_starter.geo`) plus a bilingual `README.md`.
- **University Deliverable Exports (`CSV` + Offline `HTML`):**
  - **`Export CSV` / `--csv <path>`:** Saves cell fields (`cell_id,x,y,u,v,u_mag,p[,T]`) plus `<stem>_profile.csv` (`centerline_x`, `centerline_y`, `bottom_wall`) ready for Excel, Origin, or Python.
  - **`HTML Report` / `--report-html <path> --lang en|fa`:** Single self-contained offline HTML report designed for `Ctrl+P → Save as PDF` with **zero `http://` or `https://` links**, zero external fonts/CDNs/scripts, real RTL (`dir="rtl"`) in Persian, `SHA256` provenance, mesh quality, QOI summary, embedded inline `<svg>` `log10` convergence curve, optional session `GCI` table, and honest `Verification` vs `Validation` badges.

## Honest Verification & Validation Matrix (`v0.9.5-beta`)

`Verification` (analytical/numerical/mesh checks) and `Code-to-Code Parity` are strictly separated from `Experimental Validation`. Tolerances are never loosened to manufacture a pass.

### Tier 1 — Numerical & Analytical Verification (`Verified`)

| Benchmark | Result | Status |
| --- | --- | --- |
| Poiseuille 2D / Couette 2D / 3D Square Duct / 45° Skewed Channel | Matches exact analytical solutions (`< 1%` `L2`, `mass_imb < 1e-6`) | `PASS` (`Verified`) |
| Custom BC Editor on `poiseuille_2d_medium.msh` | `iters = 131`, `mass = 2.78e-16`, `max_u = 0.01488` (parabolic `~1.5× u_in`) | `PASS` |
| Lid-Driven Cavity `Re = 100` (`24/36/54`, `--dim 2d`) | `r21 = 1.5000`, `p = 2.2787`, `GCI_fine = 1.0288%` | `PASS` (`Verified`) / **`Pending Primary Source`** (Ghia 1982) |
| Zero-Heap-Allocation Proofs (`--release -- --nocapture`) | `PCG_ALLOCS=0`, `BICGSTAB_ALLOCS=0`, `SIMPLE_STEP_ALLOCS=0`, `AMG_PCG_ALLOCS=0` | `PASS` |
| `GPU-Resident Jacobi-PCG` & `BiCGSTAB` (`Quadro P600`, Vulkan) | `100K`: `rel_res_f64 = 7.884e-13`; `250K`: `rel_res_f64 = 7.245e-13`; `BiCGSTAB 128×128`: `rel_res_f64 = 1.814e-13` | `PASS` (hardware verified) |

### Tier 2 — Classic Benchmarks (`validate-tier2`)

#### De Vahl Davis (`Pr = 0.71`, `--dvd-profile benchmark`, vs `docs/VV_PLAN.md`)

| `Ra` | Mesh Type | `N` | `iters` | `mass` | `Nu_sim` | `Nu_ref` | Error | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1e3` | `uniform` | `32` | `478` | `2.44e-10` | `1.1190` | `1.118` | **`0.09%`** | `Unproven (SECONDARY_BENCHMARK)` |
| `1e4` | `uniform` | `32` | `285` | `2.68e-10` | `2.2644` | `2.243` | **`0.95%`** | `Unproven (SECONDARY_BENCHMARK)` |
| `1e5` | `stretched(beta=1.80)` | `64` | `1664` | `2.19e-12` | `4.5203` | `4.519` | **`0.03%`** | `Unproven (SECONDARY_BENCHMARK)` |
| `1e6` | `stretched(beta=1.80)` | `64` | `1310` | `6.28e-12` | `8.8275` | `8.800` | **`0.31%`** | `Unproven (SECONDARY_BENCHMARK)` |

#### Turbulent Flat Plate `k-ω SST` (`Re_unit = 5e6`, `L = 2.0`, `64×32` stretched — **Code-to-Code Parity**)

| Comparison Curve / Point | `n_points` / Station | Range | `RMSE` (`L2`) | `L2_rel` / Scalar Err | `L_inf` | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `Cf` point vs NASA TMR `FUN3D` (`N=208896`) | `x_sim=0.984375` (`Re_x_mismatch=1.47%`) | `Cf_sim=0.002645` vs `0.002717` | — | **`2.67%`** | — | **`CodeToCodeParity`** |
| `Cf(x)` curve vs TMR `FUN3D SST/SST-V` | `399` | `x=[0.051, 1.979]` | `5.3964e-5` | **`1.71%`** | `2.1448e-4` | **`CodeToCodeParity`** |
| `Cf(x)` curve vs TMR `White 6-112a` | `985` | `x=[0.016, 1.984]` | `1.9835e-4` | **`6.66%`** | `1.1158e-3` | **`CodeToCodeParity/Theory`** |
| `U+(log10 y+)` curve vs TMR `SST/SST-V` (`x=0.97008`) | `229` | `log10(y+)=[1.60, 4.62]` | `0.8288` | **`3.58%`** | `1.0245` | **`CodeToCodeParity`** |

#### Backward-Facing Step `k-ω SST` (`Re_H = 36000`, honest curve comparison vs Driver & Seegmiller raw `.dat`)

*(Previous `v1.0.0-rc1` scalar-only `Validated` tag on coarse `O1` has been removed. Both `O1` and `O2(BJ)` are compared directly against raw `Backstep_validation__cf.exp.dat` and `Backstep_validation__cp.expnew.dat`; note `generate_bfs_2d` uses expansion ratio `ER = 1.5` vs Driver & Seegmiller `ER = 1.125`, and the strict `10%` tolerance is NOT loosened.)*

| Scheme & Grid | `iters` / `mass` | `y+` | `xr/H_sim` (`vs 6.2787`) | `Cf(x/H)` (`n=12`) RMSE / `L2_rel` / `L_inf` | `Cp(x/H)` (`n=18`, datum `x/H=0.50`) RMSE / `L2_rel` / `L_inf` | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **`O1`** (`N=18`, `2106` cells) | `741` / `8.31e-11` | `[2.95, 73.66]` | `5.6925` (`err=9.34%`) | `6.1384e-4` / `57.45%` / `1.3248e-3` | `1.5459e-1` / `103.09%` / `2.1331e-1` | **`OutOfTolerance`** *(coarse screening only)* |
| **`O2(BJ)`** (`N=27`, `4725` cells) | `1432` / `3.75e-10` | `[1.40, 36.56]` | `6.8819` (`err=9.61%`) | `5.5016e-4` / `51.49%` / `1.1291e-3` | `1.1746e-1` / `78.33%` / `2.0696e-1` | **`OutOfTolerance`** |

#### Pending / Blocked Items
- **Ghia, Ghia & Shin (1982) Lid-Driven Cavity:** **`Pending Primary Source`** (paywalled JCP 1982 paper; zero memorized numbers fabricated).
- **Tier 3 External OpenFOAM Cross-Check:** **`Blocked`** (OpenFOAM not in `PATH` and WSL not installed on build host).
- **BYOK Copilot:** **`Tested against local mock server`** (`TcpListener` tests covering string/object tool arguments, keyless Ollama, and HTTP `401`/`404`/`429`/`500` secret redaction).

## Screenshots
See [assets/screenshots/README.md](assets/screenshots/README.md) for placing verified desktop screenshots.

## Quick Start (`dist/v0.9.5-beta/` & `dist/current/`)

```powershell
# Double-click OK CFD.lnk (or dist\current\ok-cfd.exe) to open the Offline Student Workbench, OR:
.\dist\current\ok-cfd.exe gui
.\dist\current\ok-cfd.exe --smoke-test

# CLI, GPU, student template run with CSV + offline Persian HTML report
.\dist\current\ok-cfd.exe version
.\dist\current\ok-cfd.exe gpu-info
.\dist\current\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --out tmp\channel.vtu --csv tmp\channel.csv --report-html tmp\channel_fa.html --lang fa

# Honest Tier 2 validation audit (O1 + O2 BFS curves & Flat Plate CodeToCodeParity curves)
.\dist\current\ok-cfd.exe validate-tier2 --run-dvd --dvd-profile benchmark --run-flatplate --run-bfs

# Sync dist\current\ and Windows shortcuts after any new release build
.\scripts\deploy_current.ps1 -VersionDir "dist\v0.9.5-beta" -ReleaseLabel "v0.9.5-beta" -StageFromTarget -CreateZip

# Start sandboxed MCP stdio server (exactly 7 tools)
.\dist\current\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

## خلاصهٔ فارسی (`OK / ok-cfd` — نسخهٔ `v0.9.5-beta`)
- **میزکار تمام‌آفلاینِ دانشجوی مهندسی مکانیک ایران:** یک ابزار CFD سبک (~9 MB فایل فشرده ZIP)، کاملاً رایگان (`MIT OR Apache-2.0`)، Clean-Room و تک‌باینری بدون نیاز به دانلود گیگابایتی نرم‌افزارهای کرک‌شده.
- **قابلیت‌های جدید فاز ۱۲ (`v0.9.5-beta`):**
  - **ویرایشگر شرایط مرزی روی مش خارجی Gmsh `.msh` v4.1:** نمایش خودکار تمام `physical patch`ها (و تشخیص خودکار `front_and_back` در 2D)، تنظیم `Inlet` / `Outlet` / `Wall` / `Symmetry` و خواص سیال (`rho`, `mu`, `cp`, `k`) و اجرای مستقیم حلگر با پیام خطای دوزبانهٔ واضح در صورت نامعتبر بودن مش یا نبود خروجی.
  - **خروجی تحویل پروژهٔ دانشگاهی:** دکمه و پرچم **`خروجی CSV`** (`--csv` همراه با فایل پروفیل `_profile.csv` برای Excel/Origin/Python) و **`گزارش HTML`** (`--report-html` کاملاً آفلاین بدون هیچ لینک `http://`/`https://` یا فونت خارجی، راست‌به‌چپ واقعی `dir="rtl"`، نمودار `log10` توکار `<svg>`، `SHA256` و آمادهٔ چاپ PDF با `Ctrl+P`).
  - **قالب‌های آمادهٔ دانشجویی:** ۴ فایل در `examples/student_templates/` همراه با راهنمای دوزبانه (`01_pipe_channel_laminar.json`، `02_heated_cavity_natural_convection.json`، `03_backward_step_turbulent.json`، `04_custom_gmsh_starter.geo`).
- **صداقت علمی و اصلاح `validate-tier2`:** برچسب خوش‌بینانهٔ `Validated` از روی `BFS O1` حذف شد؛ مقایسهٔ واقعی منحنی‌های `Cf(x/H)` و `Cp(x/H)` (دیتوم مشترک `x/H=0.50`) روی **`O1` (`N=18`)** و **`O2(BJ)` (`N=27`)** هر دو صادقانه **`OutOfTolerance`** گزارش می‌شوند (`ER=1.5` در برابر `1.125`). مقایسهٔ صفحهٔ تخت با `FUN3D` (خطای منحنی `Cf(x)` برابر **`1.71%`** و `U+(y+)` برابر **`3.58%`**) با برچسب **`CodeToCodeParity`** از اعتبارسنجی تجربی جدا است؛ **`Ghia 1982`** برابر `Pending Primary Source`، **`OpenFOAM` Tier 3** برابر `Blocked` و **`BYOK Copilot`** برابر `Tested against local mock server` باقی مانده‌اند.
