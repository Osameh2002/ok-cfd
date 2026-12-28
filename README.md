<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK · ok-cfd — Clean-Room, Single-Binary Rust CFD Engine" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.9.2--pre-0EA5E9?style=flat-square" alt="Release v0.9.2-pre" />
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/Rust-x86__64--pc--windows--gnu-F97316?style=flat-square&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/platform-Windows%20x64-2563EB?style=flat-square" alt="Windows x64" />
  <img src="https://img.shields.io/badge/Verification-Passed-16A34A?style=flat-square" alt="Verification: Passed" />
  <img src="https://img.shields.io/badge/Validation-Pending-D97706?style=flat-square" alt="Validation: Pending" />
</p>

**OK (`ok-cfd`)** is a single-binary, Clean-Room, AI-native (**Desktop Studio GUI + CLI + MCP + AI Hub**) Computational Fluid Dynamics (CFD) engine written in **Rust** (`f64` conservation core), dual-licensed under **`MIT OR Apache-2.0`**.

> **Release Status (`v0.9.2` — Verification-Passed / External Validation Pending):** The internal Cargo/CLI binary version string intentionally remains **`0.1.0`** to preserve the frozen Phase 0 contract test (`tests/frozen/phase0_contract.rs` asserts `ok-cfd 0.1.0`). Numerical verification (`verified`) passes cleanly, while raw primary experimental validation datasets (Ghia 1982, NASA TMR, Driver & Seegmiller) are not yet locked on disk (`Validation: Unproven`).
>
> **One Unified Download (`ok-cfd.exe` / `ok-cfd-v0.9.2-windows-x64.zip`):** Bundles **CPU (`f64`, `AMG`, `rayon`) + GPU (`wgpu` Vulkan/DX12) + Bilingual Desktop GUI (`OK` emblem) + CLI + MCP** in a single executable:
> - **Double-click (no arguments) or `OK CFD.lnk`:** detaches its own empty console (`FreeConsole`) and opens the **Unified CFD Studio** GUI with the custom **Vortex & Streamlines `OK` icon**.
> - **With subcommands (`run`, `gci`, `mcp`, `validate`, `inspect-mesh`, `export-vtu`, `gpu-info`, `version`, `--smoke-test`):** stays natively on the Windows console subsystem so `stdio` pipes for MCP agents and PowerShell/CMD output capture are reliable.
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
- **`COPYLEFT_HITS = 0`** across the unified dependency tree (zero `GPL`/`LGPL`/`AGPL`, zero `tokio`).
- **BYOK API Key & Sandbox Safety:** Optional OpenAI-compatible API keys are held **strictly in RAM** (masked password field, `Debug` prints `<redacted>`, never written to disk, logs, `.vtu`, `.json`, SHA256 provenance, or git). Heavy tools (`run_solver`, `run_gci_study`, `export_vtu`) require **explicit user approval** in the UI before executing. The default MCP sandbox points to a dedicated **`ok-cfd-workspace`** subfolder (never `USERPROFILE` or a drive root), with a warning if a broad folder is selected manually. See [SECURITY.md](SECURITY.md).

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
| `crates/ok-gui` | Unified `eframe`/`egui 0.31.1` + `wgpu 24.0.5` bilingual Studio (`EN`/`FA` fixed left sidebar, `OK` window icon, `Smooth` contour toggle, `GCI` Save dialog, `Smart Advisor`, `AI & Agents` Hub: `MCP Connect` + RAM-only `BYOK`) | Implemented |
| `crates/ok-cli` | Unified `ok-cfd.exe` (`gui` on double-click via `FreeConsole`, `validate`, `inspect-mesh`, `export-vtu`, `run`, `gci`, `mcp`, `gpu-info`, `version`, `--smoke-test`) + optional `windres` PE icon embedding | Implemented |

## Key Studio & Engine Features (`v0.9.1` – `v0.9.2`)
- **Brand Identity & Persistent Shortcut (`v0.9.2`):** Clean-Room vector emblem **`assets/ok-cfd-icon.svg`** ("Vortex & Streamlines"), multi-size **`ok-cfd-icon.ico`** (`16, 24, 32, 48, 64, 128, 256`), embedded `egui` window/taskbar icon (no default `e`), optional `windres` PE icon in `ok-cfd.exe`, and stable Windows shortcuts (**`OK CFD.lnk`**) targeting **`dist\current\ok-cfd.exe`**.
- **Fixed Layout & Natural Engineering Persian:** Switching languages **never mirrors panels or sliders** (sidebar always stays on the left). Proper `100%` rendering, ZWNJ (`U+200C`) join-breaking, `هٔ`/`ۀ` cleanup, intact `k-ω SST` / multi-word Latin phrases (`De Vahl Davis`, `Poiseuille 2D`), and logical word-wrapping before RTL shaping (`wrap_and_shape_rtl`).
- **Live Feedback, `GCI` Dialog & `Smooth` Contour:** Live `iter X / max` counter in both top bar and sidebar status, semi-transparent stale-contour overlay while solving a new case, native `rfd` Save dialog for **`GCI`** (writes `.json` + `.md` cleanly with zero `Some(...)`), `Smooth` (`Linear` / `Nearest`) contour toggle, and **`Smart Advisor`** one-click `Fast / Balanced / Accurate` presets plus backend rationale and `y+`/mass/tolerance warnings.
- **AI & Agents Hub:** Offline `MCP Connect` JSON generator (Claude Code, Cursor, VS Code, Antigravity, OpenCode, Roo Code) with sandbox picker (`ok-cfd-workspace` default) and local `stdio` self-test (`7` tools), plus optional OpenAI-compatible `BYOK Copilot` (`ureq` + Windows native TLS Schannel; supports Ollama local without a key, OpenAI, Gemini, DeepSeek, OpenRouter, or Custom).

## Screenshots
See [assets/screenshots/README.md](assets/screenshots/README.md) for placing verified real screenshots (`gui_dvd_fa.png`, `gui_bfs_fa.png`, `gui_ai_hub.png`). No synthetic placeholder images are included.

## Honest Verification & Validation Matrix (`v0.9.2`)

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

## Quick Start (`dist/v0.9.2/` & `dist/current/`)

```powershell
# Double-click OK CFD.lnk (or dist\current\ok-cfd.exe) to open Unified CFD Studio, OR:
.\dist\current\ok-cfd.exe gui
.\dist\current\ok-cfd.exe --smoke-test

# CLI & GPU checks
.\dist\current\ok-cfd.exe version
.\dist\current\ok-cfd.exe gpu-info
.\dist\current\ok-cfd.exe run examples/cases/poiseuille_2d.json --out tmp/out.vtu --backend auto --gpu-first --max-threads 2

# Force GPU-Resident Jacobi-PCG on any mesh
.\dist\current\ok-cfd.exe run examples/cases/poiseuille_2d.json --out tmp/out_gpu.vtu --backend gpu --max-threads 2

# Start sandboxed MCP stdio server (7 tools)
.\dist\current\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

## Roadmap to `v1.0.0`
- [ ] Lock raw primary experimental benchmark tables on disk: **Ghia et al. (1982)** (Cavity), **NASA TMR** (Zero-Pressure-Gradient Flat Plate), and **Driver & Seegmiller (1985)** (Backward-Facing Step).
- [ ] Run automated Tier 2 error-bound validation checks to move `Validation` from `Unproven` to `Validated` where error budgets pass.
- [ ] Complete Tier 3 cross-check against an independent OpenFOAM installation (currently `BLOCKED` due to host absence).
- [ ] Optional Linux CI TLS switch (`rustls` instead of `native-tls`) so `ubuntu-latest` CI runs without `libssl-dev`.

## خلاصهٔ فارسی (`OK / ok-cfd` — نسخهٔ `v0.9.2`)
- **هویت بصری و شورت‌کات پایدار ویندوز:** طراحی آیکون اختصاصی Clean-Room مدل **Vortex & Streamlines** (`assets/ok-cfd-icon.svg`، فایل چندسایزی `.ico`، بنر بالای GitHub) و حذف آیکون پیش‌فرض `e` از پنجرهٔ `eframe` و فایل `ok-cfd.exe`؛ ایجاد شورت‌کات ثابت **`OK CFD.lnk`** روی Desktop و Start Menu متصل به `dist\current\ok-cfd.exe`.
- **یک نرم‌افزار واحد (`ok-cfd.exe`):** ادغام `CPU (f64, AMG)` + `GPU (wgpu Vulkan/DX12)` + رابط دسکتاپ دوزبانه (چیدمان ثابت چپ، فارسی مهندسی روان با wrap منطقی و `k-ω SST` سالم) + `CLI` + `MCP` در یک باینری واحد.
- **امنیت و صداقت فنی:** کلیدهای اختیاری `BYOK` فقط در حافظهٔ `RAM` نگهداری می‌شوند؛ مسیر پیش‌فرض Sandbox روی پوشهٔ اختصاصی `ok-cfd-workspace` قفل شده است؛ نسخهٔ داخلی crate برای حفظ تست یخ‌زدهٔ فاز ۰ همچنان `0.1.0` است و وضعیت اعتبارسنجی تجربی تا قفل شدن داده‌های خام `Ghia 1982` / `NASA TMR` / `Driver & Seegmiller` صادقانه `Unproven` گزارش می‌شود.
- **قانون پاک‌سازی دائمی:** در `dist\` فقط نسخهٔ جاری (`v0.9.2`) و کپی پایدار `current\` و در `qa_artifacts\` فقط پوشهٔ `current\` نگه‌داری می‌شوند.
