<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK · ok-cfd — Clean-Room, Single-Binary, 100% Offline Rust CFD Workbench" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.0.0--rc5-0EA5E9?style=flat-square" alt="Release v1.0.0-rc5" />
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/offline-100%25%20%7C%20~9%20MB%20ZIP-0284C7?style=flat-square" alt="100% Offline ~9 MB ZIP" />
  <img src="https://img.shields.io/badge/Rust-x86__64--pc--windows--gnu-F97316?style=flat-square&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/Verification-Passed-16A34A?style=flat-square" alt="Verification: Passed" />
  <img src="https://img.shields.io/badge/Tier%202%20Validation-Partial%20%28BFS%20OutOfTolerance%29-D97706?style=flat-square" alt="Tier 2 Validation: Partial" />
</p>

**OK (`ok-cfd` `v1.0.0-rc5` — Student Edition)** is a **100% offline, ~9.1 MB self-contained ZIP, Clean-Room, single-binary** CAD/CFD workbench written in **Rust** (`f64` conservation core), dual-licensed under **`MIT OR Apache-2.0`**. Built so mechanical engineering students and researchers—especially on slow or restricted internet connections and everyday laptops—can solve real fluid mechanics, heat transfer, aerodynamics, and gas dynamics coursework (*White / Incropera / Çengel / Anderson / Toro*) inside a familiar **SolidWorks / AutoCAD-style interface** (5-step Ribbon, left FeatureManager Model Tree, interactive CAD viewport with zoom/pan/fit/probe/boundary-picking/mesh-quality heatmap/RK2 streamlines/discrete contour bands/cut-line rake, parametric sweep drawer, **offline Engineering Materials DB (`6` fluids + `6` solids)**, **monolithic harmonic-mean `CHT` solver**, smoothed **`NACA 4-Digit C-grid` Airfoil polar module**, **1D/Quasi-1D Compressible Euler gas dynamics (`Sod Shock Tube` + `De Laval` nozzle normal shock)**, and dual `CAD Dark` / `Engineering Light` themes) without downloading gigabytes of proprietary or cracked software. Every release ZIP ships **self-contained** with `ok-cfd.exe`, `docs/VV_PLAN.md`, **`FULL_PACKAGE_SHA256.txt`**, **`examples/compressible/`**, **`examples/cht/`**, **`examples/airfoil/`**, **6 solved `.okproj` v1 offline labs (`SHA256`-checked)**, **printable Persian/English HTML handbooks**, **starter templates**, and **locked NASA TMR / TMBWG raw `.dat` reference files**—so extracting into any folder works immediately with **zero `FILE_MISSING`** and no Git repository.

> **Honest Scope (`v1.0.0-rc5` — Student Edition):** *Educational / Student CFD Workbench (`2D Planar`, `2D Axisymmetric`, basic `3D` hexahedral laminar/steady, `Boussinesq`, monolithic `CHT`, `k-ω SST`, transient `PIMPLE/BDF2`, `NACA 4-Digit C-grid`, `1D/Quasi-1D Compressible Euler`). **NOT** certified for safety-critical or industrial multi-physics design.*
>
> **Release Versioning Note (`v1.0.0-rc5` / `internal binary version 0.1.0`):** The internal Cargo/CLI binary version string intentionally remains **`0.1.0`** to preserve the frozen Phase 0 contract test (`tests/frozen/phase0_contract.rs` asserts `ok-cfd 0.1.0`). CLI metadata reports `release_target: v1.0.0-rc5` (preserving `v0.9.1` in the `phase:` lineage string for compatibility with `phase7_unified_ai_contract.rs`).
>
> **One Self-Contained Download (`ok-cfd-v1.0.0-rc5-windows-x64.zip`, ~9.1 MB):** Bundles **CPU (`f64`, `AMG`, `rayon`) + GPU (`wgpu` Vulkan/DX12) + SolidWorks/AutoCAD-Style Bilingual Desktop CFD Workbench (`OK` emblem) + CLI + MCP + `docs/` + `examples/` + `validation/`**:
> - **Double-click (no arguments) or `OK CFD.lnk`:** detaches its own empty console (`FreeConsole`) and opens the **Offline Student CFD Workbench** GUI with the custom **Vortex & Streamlines `OK` icon**.
> - **With subcommands (`run`, `compressible`, `cht`, `airfoil`, `sweep`, `gci`, `validate-tier2`, `mcp`, `validate`, `inspect-mesh`, `export-vtu`, `gpu-info`, `version`, `--smoke-test`):** stays natively on the Windows console subsystem for reliable `stdio` MCP pipes and PowerShell/CMD capture.
> - **Smart Backend Routing:** In `--backend auto` (with or without `--gpu-first`), meshes with `n_cells < 50_000` run on fast **`CPU (f64, AMG)`**; meshes with `n_cells >= 50_000` route to **`GPU-Resident Jacobi-PCG` (`f32` VRAM + `f64` refinement)**. Pass `--backend gpu` to force GPU on any mesh. All CPU paths and GPU fallbacks default to **`AMG`**.

### Contents
- [3-Minute Student Quickstart](#3-minute-student-quickstart)
- [Clean-Room, Licensing & Key Security](#clean-room-licensing--key-security)
- [Workspace Architecture (9 Crates)](#workspace-architecture-9-crates)
- [What's New (`v0.9.5-beta` → `v1.0.0-rc5`)](#whats-new-v095-beta--v100-rc5)
- [Honest Verification & Validation Matrix (`v1.0.0-rc5`)](#honest-verification--validation-matrix-v100-rc5)
- [Screenshots](#screenshots)
- [Quick Start (CLI & MCP)](#quick-start-distv100-rc5--distcurrent)
- [خلاصهٔ فارسی](#خلاصهٔ-فارسی-ok--ok-cfd--نسخهٔ-v100-rc5-student-edition)

### 3-Minute Student Quickstart
1. **Download & Extract** `ok-cfd-v1.0.0-rc5-windows-x64.zip` into any folder (e.g., `Downloads\ok-cfd\`) — no installer, no admin rights, no internet required.
2. **Launch** by double-clicking **`ok-cfd.exe`** (switches cleanly between `EN`/`فارسی` and `CAD Dark`/`Engineering Light` in the top bar).
3. **Open a Solved Lab** via **`Labs` / `آزمایشگاه‌ها`** (`Lab 01` .. `Lab 06`) — or inspect **`examples\lab_manual\lab_handbook_fa.html`** / **`lab_handbook_en.html`** (`Ctrl+P → Save as PDF`).
4. **Solve & Export**: press **`Ctrl+R`** to run, explore **`Compressible Gas`**, **`Materials & CHT`**, **`NACA Airfoil`**, **`2. Mesh` Quality Map** (`Non-Orth`, `Skewness`, `Aspect Ratio`), and **`XY Plots`**, press **`Ctrl+S`** to save `.okproj`, and click **`HTML Report`** / **`CSV`** for submission.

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
- **BYOK API Key & Sandbox Safety:** Optional OpenAI-compatible API keys are held **strictly in RAM** (masked password field, `Debug` prints `<redacted>`, full error bodies sanitized **before** truncation, never written to disk, logs, `.vtu`, `.csv`, `.html`, `.json`, SHA256 provenance, or git). Heavy tools (`run_solver`, `run_gci_study`, `export_vtu`) require **explicit user approval** in the UI before executing. The default MCP sandbox points to a dedicated **`ok-cfd-workspace`** subfolder. **Honest Testing Note:** `BYOK Copilot` is **tested against local mock servers (`TcpListener`)** covering string/object tool arguments, keyless Ollama, and HTTP `401`/`404`/`429`/`500` secret redaction — not live paid cloud API endpoints. See [SECURITY.md](SECURITY.md).

## Workspace Architecture (9 Crates)

| Crate | Purpose | Status |
| --- | --- | --- |
| `crates/ok-core` | Strict `CaseSpec` (`deny_unknown_fields`), SI checks, `SHA256` provenance, `RunVerdict`, Celik (2008) GCI (`2D`/`3D`), Tier 2 validation comparator, raw NASA TMR curve parsers (`Cf`, `Cp`, `U+`/`y+`), anti-fabrication guard (`CodeToCodeParity` vs `OutOfTolerance` vs `Validated`) | Implemented |
| `crates/ok-mesh` | SoA/LDU topology, CSR pattern, Gmsh v4.1 parser, **`2D Axisymmetric` 1-radian wedge converter (`axisymmetric.rs`: Pappus `V_P = r̄·A_2d`, `A_f = r_f·ds`, pipe & nozzle generators)**, **4 internal parametric 2D generators (`Nozzle/Diffuser`, `90° Elbow`, `Channel+Block`, `Parametric BFS ER=1.125`)**, 2D/3D/skewed/stretched/BFS generators, BVH wall distance (`rayon`) | Implemented |
| `crates/ok-linalg` | LDU & CSR sparse matrices, `PCG`, `BiCGSTAB`, Jacobi/SGS, Aggregation `AMG`, `ComputeBackend`, optional `GpuResidentContext` (`Jacobi-PCG` + `BiCGSTAB` WGSL, 1 GiB safe VRAM cap) | Implemented |
| `crates/ok-fvm` | Collocated fields, WLS gradients (`rayon`), Barth–Jespersen & Venkatakrishnan limiters, Rhie–Chow flux | Implemented |
| `crates/ok-solver` | Steady `SIMPLE` + **`2D Axisymmetric` (gauge-shifted pressure gradient + `+μ V_P / r_P²` hoop stress)** + `Boussinesq` + `cp`-scaled `FixedHeatFlux(q'')`, transient `PISO`/`PIMPLE` (`BDF2` + `solve_with_kick`), Menter (2003) `k-ω SST` (`O1`/`O2`, optional **`DevelopedInletProfile`** `1/7`-power-law), **`aerodynamics.rs`** (`Cd`/`Cl`/`St`/`decay_ratio`, `ΔP`/`f` `96/Re_Dh` & `64/Re_D`, signed `2π` axisymmetric mass flow, local `h(x)`/`Nu(x)`), `BFS` `Cf`/`Cp` & flat-plate `U+(y+)` extractors | Implemented |
| `crates/ok-io` | ParaView `.vtu`/`.pvd`, Excel/Origin/Python **CSV** + `_profile.csv` + **`_forces.csv`**, **single-source `profiles.rs` `XY` extractor** (`u(y)`, `p(x)`, `Cp(x)`, `Cf(x)`, `Nu`, `Cd(t)`, `Cl(t)`), and **100% offline printable HTML reports** (`dir="rtl"` FA / `dir="ltr"` EN, inline `<svg>` convergence + `XY` plots, explicit `96/Re_Dh`, `64/Re_D`, `Nu_D = 48/11` & `Nu(x)`/`T_bulk(x)` formulas, zero `http://`/`https://`) | Implemented |
| `crates/ok-mcp` | Pure-Rust line-delimited JSON-RPC 2.0 MCP server over `stdio` (exactly **7 tools**, `backend`/`gpu_first`/`max_threads`, sandbox path guard) | Implemented |
| `crates/ok-gui` | Unified `eframe`/`egui 0.31.1` + `wgpu 24.0.5` modular SolidWorks/AutoCAD-style CFD Workbench (`ui/{theme,ribbon,model_tree,status_bar,viewport_panel,charts,drawers}.rs`, extracted **`worker_parametric.rs`**, dual `CAD Dark` / `Engineering Light` themes with WCAG `>= 7:1` contrast, 24 Clean-Room `egui::Painter` vector icons, 5-step Ribbon with **`2D Planar` / `2D Axisymmetric`** switch & **`Pipe (Hagen-Poiseuille)`** preset, fixed-`LEFT` FeatureManager Model Tree, interactive CAD viewport, `Advanced Settings`, `Geometry Builder`, `Vortex Shedding`, `Custom BC Editor` with **`Axis`**, `XY Plots`, CSV/HTML/VTU/PVD export, `V&V Matrix`, `Smart Advisor`, `AI & Agents` Hub) | Implemented |
| `crates/ok-cli` | Unified `ok-cfd.exe` (`gui` on double-click via `FreeConsole`, `validate`, `validate-tier2`, `inspect-mesh`, `export-vtu`, `run --csv --report-html --lang`, `gci`, `mcp`, `gpu-info`, `version`, `--smoke-test`) + `windres` PE icon embedding | Implemented |

## What's New (`v0.9.5-beta` → `v1.0.0-rc5`)

### New in `v1.0.0-rc5` (Phase 22 — Compressible Gas Dynamics, `Sod` `HLLC/MUSCL`, `De Laval` Normal Shock & `NACA SST α=4°` Audit)
- **Clean-Room 1D & Quasi-1D Compressible Euler Core (`crates/ok-solver/src/compressible.rs`, CLI `ok-cfd compressible`, `examples/compressible/`, GUI `ui/compressible_panel.rs` — `AnalyticalEuler`):**
  - **Ideal Gas SI Thermodynamics:** Configurable `gamma` (`air=1.4`, `helium/argon=1.667`, `co2=1.289`) & `r_gas`, exact `c_p`, `c_v`, `a`, `M`, `(T0, p0)`, strict rejection of non-physical values (`gamma <= 1`, `p <= 0`, `rho <= 0`, `NaN`).
  - **1D `Sod Shock Tube` (`t_end = 0.20`, `γ = 1.4`, vs Exact Newton–Raphson Riemann Solver):** `FluxScheme::{Rusanov, Hllc}` (PVRS wave speeds) + `ReconScheme::{FirstOrder, Muscl}` (`vanLeer` + `SSP-RK2`, open-boundary impulse-adjusted momentum conservation `~1e-15`):

| Scheme | `N` | `steps` | `ρ L1_rel` | `u L1_rel` | `p L1_rel` | `M L1_rel` | `(mass, mom, E)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Rusanov + O1` | `200` | — | `2.9858%` | `5.8394%` | `2.6173%` | `8.2731%` | `(1.18e-15, 4.16e-16, 3.39e-15)` |
| **`HLLC + MUSCL`** | `100` | `96` | `0.9572%` | `2.4515%` | `0.7681%` | `3.0103%` | `(1.38e-15, 1.39e-16, 1.61e-15)` |
| **`HLLC + MUSCL`** | `200` | `194` | **`0.5115%`** | `1.2413%` | **`0.3835%`** | `1.6025%` | `(9.87e-16, 6.94e-16, 3.07e-15)` |
| **`HLLC + MUSCL`** | `400` | `390` | **`0.2849%`** | `0.6461%` | **`0.1945%`** | `0.8709%` | `(1.20e-14, 6.94e-16, 1.07e-14)` |

  - **Quasi-1D `De Laval` Nozzle (`A(x) = 1.0 + 1.2·((x−1.5)/1.5)²`, `L = 3.0 m`, non-reflecting Riemann characteristic BCs + local time stepping):**
    - Quiescent patch test (`50` steps): **`max |u| = 8.599e-14`**.

| Regime | `N` | `steps` / `conv` | `m_dot` (vs exact) | `x_s` (vs exact) | `p02/p01` (vs RH) | `M L2_rel` / `p L2_rel` |
| --- | ---: | --- | --- | --- | --- | --- |
| `nozzle-subsonic` (`pb/p0=0.97`) | `120` | `40000` / **`false`** *(slow acoustic damping)* | `182.6433` vs `183.0523` (`0.223%`) | — | — | `0.286%` / `0.071%` |
| `nozzle-supersonic` | `120` | `2400` / **`true`** | `235.3459` vs `236.4239` (`0.456%`) | — | — | `0.072%` / `0.059%` |
| **`nozzle-shock` (`pb/p0=0.65`)** | `160` | `6400` / **`true`** | **`236.4154` vs `236.4239` (`0.004%`)** | **`2.6250` vs `2.6248`** | `0.72061` vs `0.72514` | `0.595%` / `0.125%` |
| **`nozzle-shock` CLI (`pb/p0=0.65`)** | `200` | `7400` / **`true`** | **`236.4185` vs `236.4239` (`0.002%`)** | **`2.6250` vs `2.6248`** | `0.72151` vs `0.72514` | `L1: M=0.060%, p=0.019%` |

- **Phase 21 Residual Closures (`NACA 2412 SST α=4°` Audit + `C-grid` Skewness Trade-Off):**
  - **`NACA 2412 k-ω SST`, `α = 4°`, `Re = 100,000` (uncensored residual breakdown in `AIRFOIL_RES`):**
    - `1200` iters: `conv=false`, `res_u=4.362e-11`, `res_v=3.313e-10`, `res_p=1.377e-7`, `res_k=2.258e-4`, **`res_w=2.500e-1`**, `Cl=0.56652, Cd=0.03293, Cm_c4=-0.03834, L/D=17.204`
    - `2000` iters: `conv=false`, `res_u=1.977e-11`, `res_v=2.799e-10`, `res_p=1.737e-7`, `res_k=2.085e-4`, **`res_w=2.500e-1`**, `Cl=0.56652, Cd=0.03293, Cm_c4=-0.03834, L/D=17.204`
    - `3000` iters: `conv=false`, `res_u=5.145e-11`, `res_v=7.608e-10`, `res_p=5.909e-7`, `res_k=3.881e-2`, **`res_w=2.500e-1`**, `Cl=0.56652, Cd=0.03293, Cm_c4=-0.03834, L/D=17.204`
    - *Root cause:* forces converge to 5 digits while `res_w` stays pinned at **`2.500e-1`** on the wall-cell `ω` row override (`sst_wall_omega` sensitivity to oscillating wall-adjacent `k` at buffer/log-law `y+ ∈ [9.6, 53.0]`). Left untouched in `turbulence_sst.rs` to protect frozen `phase20`/`phase21`/`BFS`.
  - **`C-grid` Smoothing Trade-Off (explicit):** 4-pass normal smoothing cut `max_no` from **`67.13°–76.04°` → `37.69°–39.92°`**, with a moderate skewness trade-off: **`max_sk` increased from `0.3742–0.3882` → `0.4727–0.5822`** (still `< 0.7` warning threshold; `gauss = 8.88e-16`).
- **GUI Modularity:** Grouped `Sweep`, `NACA Airfoil`, `Materials & CHT`, and `Compressible Gas` drawers into `ui::ToolDrawers`, **shrinking `app.rs` to `94,828` bytes** (`656 B` under the `95,484 B` ceiling!).

### Previous Milestone (`v1.0.0-rc4` Phase 21 — Offline Materials DB, Monolithic CHT Solver, Smoothed `C-grid` & `NACA 2412 SST` Audit)
- **Offline Engineering Materials DB (`crates/ok-core/src/materials.rs`, `SecondaryReference` — *Incropera / Çengel*):**
  - **6 SI Fluids:** `water_20c`, `air_300k`, `air_100c`, `engine_oil_40c`, `ethylene_glycol_20c`, `water_glycol_50_50_20c` (`rho`, `mu`, `cp`, `k`, derived `ν = μ/ρ`, `α = k/(ρc_p)`, `Pr = μc_p/k`, bilingual `EN`/`FA` names).
  - **6 SI Solids:** `aluminum_6061` (`k ≈ 167`), `copper_pure` (`401`), `carbon_steel` (`52`), `stainless_304` (`15`), `glass_soda_lime` (`1.05`), `polyurethane_foam` (`0.026`).
- **Monolithic Multi-Region CHT Solver (`crates/ok-solver/src/cht.rs`, CLI `ok-cfd cht`, `examples/cht/`, GUI `ui/materials_cht_panel.rs`):**
  - Exact **harmonic-mean face conductivity** `k_f = (d_P + d_N) / (d_P/k_P + d_N/k_N)` inside a single coupled energy linear system (excess-temperature `θ = T − T_in` formulation + exact divergence-free `SimpleSolver` mass flux; zero phantom inlet advection sink on diagonal!).
  - Verified presets (offline `cht_summary.json`, `cht_profile.csv`, `cht_report_{fa,en}.html` with inline `<svg>`, zero `http://`/`https://`, no `xmlns`):

| CHT Preset | Materials | `Q_in [W]` | `Q_out / Q_exact [W]` | `T_int [K]` | `dT_solid [K]` | `R_err` / `e_imb` | `flux_jump` | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `composite-wall` | `steel` + `foam` | `51.97401` | `51.97401` | `399.9500` | `0.0500` | `R_err = 4.79e-9%` / `4.72e-11` | `2.52e-12` | `PASS` |
| `cylindrical-pipe` (`Axi`) | `steel` + `foam` | `28.77700` | `28.77700` | `379.9839` | `0.0161` | `R_err = 1.48e-8%` / `1.47e-10` | `6.16e-12` | `PASS` |
| `channel-slab` | `water_20c` + `aluminum_6061` | `5646.3856` | `5646.3856` | `358.309` | `1.691` | `e_imb = 6.68e-12` (`Nu = 32.389`) | `9.20e-13` | `PASS` |
| `channel-slab` | `water_20c` + `polyurethane_foam` | `31.0367` | `31.0367` | `300.311` | `59.689` | `e_imb = 1.28e-12` (`Nu = 33.328`) | `4.15e-13` | `PASS` |

- **Two Phase 20 Audit Gaps Closed:**
  1. **Smoothed `C-grid` Non-Orthogonality (`crates/ok-mesh/src/airfoil.rs`):** 4 passes of `[0.25, 0.5, 0.25]` unit-normal smoothing + exponential farfield blending `exp(-dist / 2c) · (1 − η)` + `φ = (1 − s)^1.5` cut `max_no` by **`44–48%`** across all airfoils with `gauss = 8.88e-16` and zero crossings (`phase20` untouched, 3/3 `PASS`, `cl_err = 0.000%`, `cd_err = 0.000%`, `dCl/dα = 3.4024 rad⁻¹`):
     - `NACA 0012`: `67.13°` → **`37.69°`** (`max_sk = 0.4727`, `max_ar = 124.70`)
     - `NACA 2412`: `71.52°` → **`38.83°`** (`max_sk = 0.4871`, `max_ar = 124.70`)
     - `NACA 4412`: `76.04°` → **`39.92°`** (`max_sk = 0.5822`, `max_ar = 124.70`)
  2. **Honest Raw `NACA 2412 k-ω SST` Runs (`Re = 100,000`, `SecondaryTheory`, uncensored):**

| Case | Cells / `max_no` / `max_sk` | `iters` / `conv` / `mass` | `y+` | `Cl` | `Cd` (`Cd_p` / `Cd_v`) | `Cm,c/4` | `L/D` |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| `NACA 2412`, `α = 0°` | `2464` / `33.80°` / `0.4056` | `617` / **`true`** / `3.42e-12` | `[24.70, 53.44]` | **`+0.23684`** | `0.02776` (`0.02152` / `0.00624`) | **`-0.05255`** | `8.531` |
| `NACA 2412`, `α = 4°` | `3264` / `33.78°` / `0.4519` | `1200` / **`false`** / `4.95e-15` | `[9.63, 53.00]` | `+0.56652` | `0.03293` (`0.02587` / `0.00706`) | `-0.03834` | `17.204` |

  *(Honest note: `α = 4°` stopped at the `1200`-iter cap with `conv = false` despite `mass = 4.95e-15`; `y+` sits in the buffer/log-law wall-function regime, not resolved `y+ < 1`. **`app.rs` shrank further to `95,484` bytes**, `1,527 B` under the `97,011 B` ceiling.)*

### Previous Milestone (`v1.0.0-rc3` Phase 20 — `NACA 4-Digit` `C-grid` Airfoil Module, Wind-Axis Polar & Audit Closures)
- **Seamless `NACA 4-Digit` `C-grid` Mesher (`crates/ok-mesh/src/airfoil.rs`):** Supports any valid `MPTT` code (`0012`, `2412`, `4412`, etc.) with exact closed trailing-edge thickness (`-0.1036·s⁴`), blended cosine+linear chord clustering, wake-slit shared vertex IDs (ordinary internal FVM faces — zero cyclic BCs!), `R_far = 10c`, `L_wake = 12c`, `β = 4.5` default, Gauss closure **`8.88e-16`**, `max_sk = 0.37..0.39`.
- **Wind-Axis Aerodynamics Analyzer (`crates/ok-solver/src/aerodynamics.rs`):** Exact pressure + viscous decomposition projected onto wind axes at `α`: `Cl`, `Cd = Cd_p + Cd_v`, `L/D`, quarter-chord pitching moment **`Cm,c/4`** (nose-up positive), and sorted upper/lower **`Cp(x/c)`** + **`Cf(x/c)`** distributions (zero impact on legacy bluff-body `phase14`/`phase16` force integration).
- **CLI `ok-cfd airfoil` + `examples/airfoil/` + GUI Drawer (`ui/airfoil_panel.rs`):** Supports both `Laminar` and `k-ω SST` (`O2(Venkatakrishnan)`), single `α` or `--polar -4,0,2,4,6` (negative angles via `allow_hyphen_values`), exporting `airfoil_polar.csv`, `airfoil_cp.csv`, and 100% offline FA/EN HTML reports with inline `-Cp(x/c)`, `Cl(α)`, `Cd(α)`, `L/D(α)` `<svg>` charts (`SecondaryTheory`, zero `http://`/`https://`, no `xmlns`).
- **Live Laminar Verification (`Re = 500`, `36×20×14` `C-grid`, `SecondaryTheory`):**

| Airfoil | `α [deg]` | `iters` / `conv` / `mass` | `Cl` | `Cd` (`Cd_p` / `Cd_v`) | `Cm,c/4` | `L/D` |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| `NACA 0012` | `0.0°` | `329` / `true` / `2.88e-13` | **`0.00000`** | `0.20717` (`0.07019` / `0.13698`) | **`0.00000`** | `0.000` |
| `NACA 0012` | `+4.0°` | `355` / `true` / `8.28e-14` | **`+0.23090`** | `0.21957` (`0.08583` / `0.13375`) | `-0.00273` | `+1.052` |
| `NACA 0012` | `-4.0°` | `352` / `true` / `5.34e-14` | **`-0.23091`** | `0.21957` (`0.08583` / `0.13375`) | `+0.00273` | `-1.052` |
| `NACA 2412` | `0.0°` | `333` / `true` / `8.12e-14` | **`+0.06217`** | `0.21003` (`0.07344` / `0.13659`) | **`-0.02379`** | `+0.296` |

  *(Anti-symmetry error `0.001%` on `Cl`, `0.000%` on `Cd`; monotonic lift slope `dCl/dα = 3.1914 rad⁻¹` vs inviscid thin-airfoil `2π = 6.2832` — `SecondaryTheory`, zero fabricated wind-tunnel data.)*
- **Phase 19 Audit Closures & `app.rs` Ceiling:** Kept **`app.rs` at `97,011` bytes** (below `97,963 B` ceiling) by moving `format_iter_label`/`format_finished_status`/`format_tol_label` to `status_bar.rs` with `pub use` re-exports. Verified raw `sweep_summary.csv` linear scaling on `Poiseuille` (`u_in = 0.5/1.0/2.0` → `dP = 5.97/12.09/24.82`, `f = 9.55/4.84/2.48 ≈ 96/Re_Dh`).

### Previous Milestone (`v1.0.0-rc2` Phase 19 — Standalone `VV_PLAN` Fix, Fluent-Grade Post-Processing & Parametric Sweep)
- **Zero `FILE_MISSING` Standalone Package + `FULL_PACKAGE_SHA256.txt`:** `scripts/deploy_current.ps1` now bundles `docs/VV_PLAN.md` into `dist\v1.0.0-rc2\docs\`, `dist\current\docs\`, and the release ZIP so standalone `validate-tier2` reports **`sha256=MATCH`** on `De Vahl Davis` and both `LOCKED_PRIMARY` datasets (**zero `FILE_MISSING`**). Alongside the 6-line root `SHA256SUMS.txt`, **`FULL_PACKAGE_SHA256.txt`** records the `SHA256` digest of every single file inside the package.
- **Professional Post-Processing (`crates/ok-gui/src/postproc.rs`, zero new deps):**
  - **RK2 (Midpoint) `Streamlines`** with fast spatial grid lookup, inlet-perpendicular + interior recirculation/wake seeding (revealing cavities and BFS eddies), and theme-aware rendering (`CAD Dark` / `Engineering Light`).
  - **Discrete `Contour Bands` (`8` / `12` / `16` isobands)** with crisp 1-px isoline boundary edges alongside continuous `Smooth`.
  - **Derived Fields & Live Probe:** Out-of-plane **vorticity `ω_z = ∂v/∂x − ∂u/∂y`** (WLS gradient) and **dynamic pressure `q = ½ρ|u|²`** in both the viewport selector and Status Bar / Probe tooltip.
  - **`Cut-Line / Rake` Tool:** Quick presets (`H-Center`, `V-Center`, `x/H=3`) or custom `(x1, y1) → (x2, y2)` (`10..=200` pts), plotted live inside `XY Plots`, overlaid on the canvas, and exported to `_cutline.csv` and offline HTML `<svg>` (zero external links).
- **Parametric Sweep Engine (`crates/ok-io/src/sweep.rs`, `ok-cfd sweep`, `ui/sweep_panel.rs`):**
  - Sequential 1D sweeps (`2..=10` validated positive values) across `Re`, `Ra`, `U_in`, `q''`, or `grid_n` on all built-in cases (`poiseuille`, `pipe_axisym`, `de_vahl_davis`, `cavity`, `bfs`, `diffuser`, `elbow_90`, `cd_nozzle`, `channel_block`).
  - Exports **`sweep_summary.csv`** plus 100% offline **`sweep_report_fa.html`** (`dir="rtl"`) and **`sweep_report_en.html`** (`dir="ltr"`) with inline comparative `<svg>` plots and color-coded convergence tables.
- **GUI Modularity & Local Git Checkpoints:** Kept `crates/ok-gui/src/app.rs` **below the `98,571`-byte ceiling** (`97,963` bytes) by extracting icon/font loading into `smoke.rs` and isolating all post-processing/sweep logic into `postproc.rs` and `ui/sweep_panel.rs`. Local-only `git commit` checkpoints are now recorded after each phase passes QA (GitHub push paused through Phase 26).

### Previous Milestone (`v1.0.0-rc1` Phase 18 — Student Edition Release Gate)
- **Self-Contained Student Release ZIP (`examples/` & `validation/` Bundled):** `scripts/deploy_current.ps1` now packages `examples/lab_manual/` (6 `.okproj` + 2 HTML handbooks), `examples/student_templates/` (5 files), and `validation/` (6 dataset JSONs + 8 raw NASA TMR/TMBWG `.dat` files + `SHA256SUMS.txt`) alongside `ok-cfd.exe` (still ~9 MB ZIP, zero temp/screenshot files).
- **Exe-Relative Asset Discovery (`project_bridge.rs`, `drawers.rs`, `validation_cmd.rs`):** `ok-cfd.exe` checks next to `std::env::current_exe().parent()` **first**, so extracting the ZIP to any folder (e.g. Desktop / Downloads) lets `Labs`, `V&V Matrix`, and `ok-cfd.exe validate-tier2` work standalone with no Git checkout.
- **Root-Cause Fix for Extruded 2D `aspect_ratio` (`crates/ok-mesh/src/quality.rs`):** Excluded dummy unit-depth `front_and_back` extrusion planes (`dz = 1.0 m`) from aspect-ratio spans in both `inspect_quality()` and `compute_cell_quality_map()`. `elbow_90` (`W = 0.10 m`, `n_width = 12`, `dw = 0.00833 m`) previously reported `max_ar = 121.24` (`dz/dw = 120` plus minor bend tilt); it now reports the true physical in-plane 2D aspect ratio **`2.9117`** (`mean_ar = 2.4488`, while preserving full 3D `aspect_ratio` on true 3D meshes like `generate_box_3d`).
- **Scientific Clarity on `K_L,total` (Lab 04 Handbooks & Descriptor):** Relabeled `K_L` as **`K_L,total = ΔP / (0.5·ρ·U²)`** and documented that at laminar `Re_Dh = 20`, `K_L,total = 19.7921` combines straight-arm/path wall friction (**`f·L_tot/D_h = 4.80 × 0.814 / 0.20 ≈ 19.54`**) plus curvature loss (`~0.25`) — distinct from high-`Re` turbulent minor-loss tables (`~0.3–1.5`).
- **Updated `.github/workflows/ci.yml` & Isolated Release Gate (`phase18_release_gate.rs`):** CI now audits bundled raw `.dat`/lab assets, `fmt`, `clippy -D warnings`, core unit tests, `phase0_contract`, `--release` build, `phase17`, `deploy_current.ps1`, and isolated ZIP extraction (`phase18_release_gate.rs` extracts the ZIP outside `E:\ok-cfd`, runs `version`, `gpu-info`, `--smoke-test`, `mcp` 7-tool check, zero-flag `validate-tier2`, and verifies all bundled labs/handbooks/templates).

### Previous Milestone (`v0.9.10-beta` Phase 17) — Unified `.okproj`, 6 Solved Offline Labs, Mesh Quality Heatmap, Ollama Check & UI Polish
- **Versioned `.okproj` v1 Project Format (`crates/ok-io/src/project.rs`, zero new dependencies, `Cargo.lock` unchanged):**
  - Clean-Room canonical RFC 8259 JSON codec storing `schema_version = "1.0"`, `app_target = "v0.9.10-beta"`, `saved_at`, tamper-evident **`checksum_sha256`**, full case setup (preset / parametric / custom `.msh` or `.json`, `CoordinateSystem`, fluid properties, `CustomPatchBc` including `Axis` and `HeatFlux`, solver settings), and optional saved results (residuals, `Cd`/`Cl` force series, `XY` profiles, `GCI`).
  - Strict validation rejects corrupt JSON, unknown keys, unsupported versions, non-positive fluid values, and `SHA256` mismatches with clear bilingual (`EN` / `FA`) error messages without crashing.
  - **GUI & CAD Shortcuts:** `Save (.okproj)` / `Open` (`.okproj`, `.json`, `.msh`) in Quick Access Toolbar, unsaved dirty marker **`*`** in the window title, and real shortcuts **`Ctrl+S`**, **`Ctrl+O`**, **`Ctrl+R`** (Run), and **`F`** (Fit View).
- **6 Solved Offline University Labs (`examples/lab_manual/`) + In-App `Labs` Launcher:**
  - Six real, solver-verified `.okproj` project files (`01_poiseuille_channel.okproj` .. `06_vortex_shedding_channel_block.okproj`) with live computed results & `SHA256` checksums, plus printable offline handbooks **`lab_handbook_fa.html`** (`dir="rtl"`) and **`lab_handbook_en.html`** (`dir="ltr"`, zero `http://`/`https://` links, Persian CSS stack `"Vazirmatn", "IRANSansX", "Segoe UI", "Tahoma", sans-serif`, 3 analytical report questions per lab).
  - **1-click `Labs` / `آزمایشگاه‌ها` drawer** in the Quick Access Toolbar loads any lab straight into the workbench.
  - Highlights from live `ok-cfd` runs inside the handbook:
    - **Lab 01 (`Poiseuille 2D`, `50×20`):** `iters = 103`, `mass = 8.33e-16`, `u_max/U = 1.4926`, `f_dev = 4.7761` vs `96/Re_Dh = 4.8000` (`err = 0.50%`).
    - **Lab 02 (`Axisymmetric Pipe`, `60×24`):** `iters = 605`, `mass = 3.19e-14`, `u_max/U = 1.9966`, `f_dev = 3.1944` vs `64/Re_D = 3.2000` (`err = 0.17%`), `Nu_dev = 4.3697` vs `48/11 = 4.3636` (`err = 0.14%`).
    - **Lab 03 (`De Vahl Davis`, `Ra = 1e3..1e6`):** `Nu = 1.1190 (0.09%) / 2.2644 (0.95%) / 4.5203 (0.03%) / 8.8275 (0.31%)` (`SECONDARY_BENCHMARK`).
    - **Lab 04 (Internal `ΔP` & `K_L,total = ΔP / (0.5·ρ·U²)` at `Re_Dh = 20`):** `Diffuser` `ΔP = 1.3240`, `K_L,total = 2.6481`; `90° Elbow` `ΔP = 9.8960`, `K_L,total = 19.7921` (includes laminar friction share `f·L_tot/D_h ≈ 19.54` + curvature `~0.25`); `CD Nozzle` `ΔP = 5.5618`, `K_L,total = 11.1236`.
    - **Lab 05 (`BFS ER=1.125 O2(Venkat)+DevIn`):** `N=24` `iters=1109, conv=true, tol_eff=1.0e-5, xr/H=6.0480 (3.67%)`; `N=36` `iters=2003, conv=true, tol_eff=1.0e-5, xr/H=6.3376 (0.94%)` (`OutOfTolerance` vs strict `10%` `Cf`/`Cp` curve threshold).
    - **Lab 06 (`Channel+Block Re=100`, `88×48`):** `Cd_mean = 1.8230`, `Cl_amp = 0.1985`, `St = 0.1613`, `cycles = 6`, `decay_ratio = 1.020` (`SecondaryLitRange`, blockage `D/H = 12.5%`).
- **Mesh Quality Heatmap + Wall Stretching `β` + Local `Ollama` Check:**
  - Tab `2. Mesh` now computes real per-cell `non_orth_deg`, `skewness`, and `aspect_ratio` (`CellQualityMap` in `ok-mesh/src/quality.rs`) with interactive heatmap switch (**`Non-Orth [deg]` | `Skewness` | `Aspect Ratio`**), colorbar, summary stats (`AR_max`, `mean_no`, poor counts), and wall clustering **`β`** (`1.0..=2.5`). `ModelTree` flags amber `Warning` when `non_orth > 45°` or `skewness > 0.7`.
  - Non-blocking **`Check Local Ollama` / `بررسی Ollama محلی`** button in `AI & Agents Hub` probes `GET /api/tags` on a background thread (`2s` timeout, zero `Authorization` header, bilingual offline fallback).
- **Phase 15 & 16 Debts Closed:**
  - **Transparent `tol_req` / `tol_eff` audit on `BFS ER=1.125 DevIn`:** Both `tol_req` and `tol_eff` are now printed on every `validate-tier2 --run-bfs` row. Note why the earlier Phase 16 frozen test log showed `res_v = 9.99e-5`: `tests/frozen/phase16_axi_vortex_bfs.rs` ran with `residual_tolerance = 1e-4`, whereas `validation_cmd.rs` runs with `tol_req = 1e-5` and **already genuinely converges (`conv = true`, `tol_eff = 1.0e-5`)** for `O2(Venkat)+DevIn` at both `N=24` (`1109` iters) and `N=36` (`2003` iters). Strict `10%` curve tolerance remains untouched (`OutOfTolerance`).
  - **3 `v0.9.8-beta` UI bugs closed:** (1) Tab `2. Mesh` displays real `q`/`skew`/`non_orth` for structured presets too (no `q=- | non_orth=-`); (2) Status Bar clears both `cursor_world` and `probe` immediately when the cursor exits the mesh domain; (3) velocity arrows are Liang–Barsky-clipped strictly inside the domain rect (never poking past `outlet`), `Fluid & Physics` places each property on its own line with `W/(m·K)`, and transient `Vortex` controls in `4. Solve` appear only when the transient case is selected.
  - **QA Script Fix:** `dist\current\` lists directories as `[DIR]` and files with exact byte sizes (fixing `ok-cfd-workspace (1 bytes)`), and `AGENTS.md` enforces the single-phase, single-report cleanup rule (`qa_artifacts\current\` contains strictly `v0.9.10-beta_report.txt` and `phase_17_bundle.zip`).

### Previous Milestone (`v0.9.9-beta` Phase 16) — `2D Axisymmetric` Core, Self-Sustained `von Kármán`, `BFS DevIn` Convergence & `worker_parametric.rs`
- **`2D Axisymmetric` FVM Core (`1-radian` wedge, axis `y ≡ r = 0`, zero new dependencies):**
  - Exact Pappus centroid volume `V_P = r̄ · A_2d`, face area vector `S_f = r_f · ds · n_2d`, automatic zeroing of `axis` and empty `front_and_back` faces, strict rejection of negative radii (`r < 0`), implicit radial hoop-stress term **`+μ V_P / r_P²`**, and gauge-shifted radial pressure gradient **`∑(p_f - p_P) S_f / V_P`** eliminating catastrophic rounding at `p_0 = 101,325 Pa` (exact quiescent **`max |u| = 0.000e0`**).
  - GUI wiring: **`Planar (2D)` / `Axisymmetric (2D)`** switch in **`3. Physics & BCs`**, **`Axis`** BC auto-detection inside `Custom BC Editor`, **`Circular Pipe (Hagen-Poiseuille)`** preset, and `64/Re_D` + `Nu_D = 48/11` formulas in offline HTML reports.
  - Fixed signed net mass-flow calculation in `compute_axisym_mass_flow_rates` after discovering `1` outlet backflow face in the steep converging-diverging diffuser (`3.314e-4` false imbalance → **`3.976e-15`** exact conservation matching `solver_mass_imb = 3.989e-15`).
- **Self-Sustained `von Kármán` Vortex Shedding (`channel_block Re = 100`):**
  - Root cause of Phase 14 damping (`Cl_amp = 0.0045`): coarse `48×24` mesh (only `3` cells across obstacle height `D`), 15% upwind dissipation in `CentralDeferred(0.85)`, and coarse `dt = 0.20 s`.
  - Fix: refined `88×48` mesh (`4194` cells), `CentralDeferred(1.0)`, `dt = 0.08 s`, `n_steps = 1000` (`t_end = 80 s`), `n_outer = 5` (`outer_tol = 1e-5`), and controlled transient symmetry-breaking kick (`TransientKickConfig` via `PimpleSolver::solve_with_kick`, preserving legacy `TransientConfig` untouched). Result: **`cycles = 6`, `decay_ratio = 1.020` (`>= 0.85` self-sustained limit cycle), `Cd_mean = 1.8230`, `Cl_amp = 0.1985`, `St = 0.1613`**.
- **`BFS ER=1.125 DevIn` Real Convergence (`conv = true` on `N=24` & `N=36`):**
  - Root cause of Phase 14 stall (`conv = false` at `3000` iters): non-differentiable **`Barth-Jespersen`** limiter oscillation locking `res_v = 1.27e-4` and `res_p = 1.27e-3` from iter `2500` to `4000`.
  - Fix: smooth **`Venkatakrishnan { k: 1.0 }`** limiter added to `validate-tier2 --run-bfs` alongside legacy `O1`, `O2(BJ)` uniform, and `O2(BJ)+DevIn` rows. Both **`O2(Venkat)+DevIn N=24` (`1109` iters, `mass = 5.14e-13`)** and **`N=36` (`2003` iters, `mass = 9.80e-11`)** now reach **`conv = true`** cleanly with **`xr/H` error `3.67%` / `0.94%`** (strict `10%` curve criterion untouched — honestly remains **`OutOfTolerance`** because `Cf`/`Cp` curves stay above `10%`).
- **Modular `worker.rs` Refactor:** Extracted parametric builders, custom `.msh` runner, and transient vortex runner into `crates/ok-gui/src/worker_parametric.rs`, shrinking `worker.rs` (`90,155 B` → `~60 KB`, all `pub use` re-exports preserved).

### Previous Milestone (`v0.9.8-beta` Phase 15) — SolidWorks / AutoCAD-Style CAD/CFD UI & Modular `app.rs`
- **Clean Modularization (Zero New Dependencies, `Cargo.lock` Unchanged):** Split the monolithic `147 KB` `app.rs` into dedicated, maintainable modules under `crates/ok-gui/src/ui/` (`theme.rs`, `ribbon.rs`, `model_tree.rs`, `status_bar.rs`, `viewport_panel.rs`, `charts.rs`, `drawers.rs`) while keeping `app.rs` as a thin coordinator with `pub use` re-exports preserving every frozen test contract (`phase7..phase14`). Solver math/physics are untouched.
- **Dual Engineering Themes + 24 Custom Vector Icons (`egui::Painter`):**
  - **`CAD Dark`** (default, AutoCAD-inspired): canvas `#1F2329`, panels `#2A2E35`, borders `#3E444E`, text `#E6EAF0`, accent `#3B82F6`/`#22D3EE` (WCAG contrast `>= 11:1`).
  - **`Engineering Light`** (SolidWorks-inspired): canvas `#F3F5F8`, panels `#E8ECF1`, ribbon `#FFFFFF`, borders `#C5CCD6`, text `#1E242C`, accent `#0B63CE` (WCAG contrast `>= 13:1`), with theme-adapted chart series, plot grids, wireframes, vectors, and colorbar labels.
- **Quick Access Toolbar + 5-Step Workflow Ribbon:**
  - Compact top QAT (`Open`, `Save`, `Fit View (F)`, `V&V Matrix`, `AI Assistant`, **`Light/Dark`** vector toggle, and **`EN/FA`** toggle).
  - 5 staged icon tabs: **`1. Geometry`**, **`2. Mesh`**, **`3. Physics & BCs`**, **`4. Solve`** (prominent `Start Solve`/`Stop`, `Auto`/`GPU-First`/`CPU`, transient `Vortex`, and `AMG`/`GPU-PCG`/`SGS`, `log10(Tol)`, `Max Iters`, `Threads` tucked cleanly behind **`Advanced Settings`**), and **`5. Results & Report`** (`|u|/p/T`, `Vectors`, `Mesh`, `Smooth`, `Convergence`/`XY Plots`, `GCI`, `CSV`, **`HTML Report`**, `.vtu`/`.pvd`).
- **Fixed-`LEFT` FeatureManager Model Tree + Bottom Status Bar:** 6 collapsible nodes (`Geometry`, `Mesh`, `Fluid & Physics`, `Boundary Conditions`, `Solver Settings`, `Results`) with vector status glyphs (`Ready`, `Warning`, `NotRun`, `Active`), live `Smart Advisor`, and a full-width Status Bar (`ProgressBar`, live Probe readout, cell count, `CPU/GPU` backend, `SI: m, s, kg, Pa, K`, and `Verification`/`Validation` badges).
- **Interactive CAD Viewport (`ViewTransform`, Live Probe, Direct Boundary Picking):**
  - Exact reversible `world_to_screen` / `screen_to_world` camera with cursor-anchored scroll zoom (`0.25x..=20.0x`), middle/`Shift`/right-drag pan, `F`/double-click `Fit View`, `Reset View` button, corner `X/Y` triad & physical scale bar, polygon scanline contour rendering, and instant mesh wireframe preview on built-in presets.
  - Hovering solved fields shows live cell `(x, y, |u|, u, v, p, T)` in the Status Bar and a compact floating tooltip (properly returning `None` inside solid cutouts like the `Channel+Block` obstacle). Clicking any physical boundary edge (`inlet`, `outlet`, `wall`, `obstacle`) highlights it and focuses the corresponding patch row in the BC Editor.
- **QA Logging Fix:** `run_phase15_qa.ps1` captures PowerShell host stream (`*>&1`) so full `deploy_current.ps1` output (`SHA256_RELEASE`, `SHA256_CURRENT`, `SHA256_MATCH`, and both `.lnk` readbacks) lands directly inside `v0.9.8-beta_report.txt`.

### Previous Milestones (`v0.9.7-beta` Phase 14) — Coursework Physics & Gap Closures
- **Transient von Kármán Vortex Shedding (`Channel + Block`, `PIMPLE` / `BDF2`):**
  - Patch force integration (`compute_patch_forces`) on `obstacle` extracts `t`, `Cd(t)`, `Cl(t)`, `Cd_mean`, `Cl_amp`, and Strouhal `St = f·D/U_in` via linearly interpolated upward zero-crossings (with an honest diagnostic if the window is too short).
  - GUI preset **`Vortex Shedding (Transient)` / `گردابه‌ریزی گذرا`** (`Re`, `dt`, `steps`), live frame/time readout, live `Cd(t)`/`Cl(t)` curves in **`XY Plots`**, `<svg>` export inside offline HTML reports, and companion **`_forces.csv`** export.
- **Constant Heat Flux (`q''`) & Internal-Flow Coursework QOIs:**
  - Fixed a real energy-flux scaling bug in both `SimpleSolver` and `transient.rs`: the energy equation divides by `c_p` (`Γ = k/c_p`), so `ThermalBc::FixedHeatFlux(q)` now passes `q / c_p` into `ScalarBoundaryCondition::FixedInwardFlux`.
  - Added **`Wall: Heat Flux (q'')`** (`q'' [W/m²]`) inside `Custom BC Editor`, alongside `Adiabatic` and `Fixed T`.
  - Added automatic **`ΔP = p_in_avg - p_out_avg`**, Darcy friction factor **`f`** (`D_h = 2H` for 2D parallel plates), and local **`h(x)` / `Nu(x)`** with cross-sectional mass-flux-weighted `T_bulk(x)` (formulas printed explicitly in both EN and FA HTML reports).
- **3 Phase 13 Gaps Closed:**
  1. **Real `SimpleSolver` solves for `cd_nozzle` and `elbow_90`** (both converged cleanly to `res_p < 1e-6`, `mass < 1e-12`).
  2. **Developed `1/7`-power-law inlet profile (`DevelopedInletProfile`)** added to `SstSolver::solve_with_inlet_profile` (preserving legacy defaults) and benchmarked in a 3-way `BFS ER=1.125` comparison (`N=24` uniform vs `N=24` developed vs `N=36` developed).
  3. **Full `README.md` audit vs `f3aa190`:** Restored the condensed `De Vahl Davis` 4-row table, `Flat Plate` 4-row table, detailed Tier 1 rows, `## Screenshots`, detailed BYOK/sandbox security notes, and detailed Persian summary bullets.

### Previous Student Workbench Milestones (`v0.9.5-beta` & `v0.9.6-beta`)
- **Parametric 2D Geometry & Mesh Builder (`crates/ok-mesh/src/parametric.rs`, zero Gmsh needed):** `Nozzle / Diffuser`, `90° Elbow`, `Channel + Rectangular Block` (`obstacle` patch), and `Parametric BFS` (`ER = 1.125` preset) inside **`Geometry Builder` / `سازنده هندسه`**.
- **Custom BC Editor on External Gmsh `.msh` v4.1:** Lists all physical patches (auto-marking `front_and_back` as 2D empty `Symmetry`), configures `Inlet` / `Outlet` / `Wall` (`Adiabatic` / `Fixed T` / `Heat Flux q''`) / `Symmetry` and fluid properties (`rho`, `mu`, `cp`, `k`), with bilingual validation errors for 3D/invalid meshes or missing outlets.
- **Student Starter Templates (`examples/student_templates/`):** `01_pipe_channel_laminar.json`, `02_heated_cavity_natural_convection.json`, `03_backward_step_turbulent.json`, `04_custom_gmsh_starter.geo`, and bilingual `README.md`.
- **Single-Source Exports & Raw Data Tracking:** One canonical `profiles.rs` feeds `_profile.csv`, GUI **`XY Plots`**, and offline printable HTML `<svg>` reports (zero `http://`/`https://`, real `dir="rtl"` for Persian). `.gitignore` unignores `!validation/datasets/raw/*.dat` so all 8 public NASA TMR/TMBWG `.dat` files (`~385 KB`) are Git-trackable.

## Honest Verification & Validation Matrix (`v1.0.0-rc5`)

`Verification` (analytical/numerical/mesh checks) and `Code-to-Code Parity` are strictly separated from `Experimental Validation`. Tolerances are never loosened to manufacture a pass.

### Tier 1 — Parametric Meshes, `2D Axisymmetric` & Analytical/Numerical Verification (`Verified`)

| Geometry / Benchmark | Cells / Quality (`non_orth` / `skew` / `gauss`) | Result | Status |
| --- | --- | --- | --- |
| Poiseuille 2D / Couette 2D / 3D Square Duct / 45° Skewed Channel | Structured & 45° skewed | Matches exact analytical solutions (`< 1%` `L2`, `mass_imb < 1e-6`) | `PASS` (`Verified`) |
| **Darcy `f` vs `96 / Re_Dh`** (Laminar 2D Plates, `Re_Dh = 20.00`, `50×20`) | `1000` orthogonal | `dP_full = 58.7429`, `f_full = 4.6994` (`err = 2.10%`); **`f_dev = 4.7762` vs `4.8000` (`err = 0.50%`)** | `PASS` (`Verified`) |
| **Constant Heat Flux `q'' = 50 W/m²`** (2 heated plates, `50×20`) | `1000` orthogonal | **`Nu_sim = 8.2509` vs `140/17 = 8.2353` (`err = 0.19%`)**, `Custom BC q''` wired | `PASS` (`Verified`) |
| **`2D Axisymmetric` Quiescent Patch Test** (`p0 = 101,325 Pa`) | `1-radian` wedge | `iters = 10`, **`max |u| = 0.000e0`** (exact gauge-shifted balance); negative `r < 0` rejected | `PASS` (`Verified`) |
| **`2D Axisymmetric` Hagen-Poiseuille Pipe** (`Re_D = 20.00`, `60×24`) | `1440` (`1-rad` wedge) | `iters = 605`, `mass = 3.19e-14`, **`u(r) L2_rel = 0.121%`**, **`u_max/U_mean = 1.9966`** (vs `2.000`), **`f_dev = 3.1944` vs `64/Re_D = 3.2000` (`err = 0.17%`)** | `PASS` (`Verified`) |
| **`2D Axisymmetric` Heated Pipe `q'' = 50 W/m²`** (`Re_D = 20.00`) | `1440` (`1-rad` wedge) | **`Nu_dev = 4.3697` vs `48/11 = 4.3636` (`err = 0.14%`)** | `PASS` (`Verified`) |
| **`2D Axisymmetric` CD Nozzle** (`∫ ρ u_x · 2πr dr` conservation) | `512` (`32×16`) | `iters = 167`, `outlet_backflow_faces = 1`, `m_in = m_out = 3.141593e-2`, **`mass_err = 3.976e-15`** (`solver_mass_imb = 3.989e-15`) | `PASS` (`Verified`) |
| Custom BC Editor on `poiseuille_2d_medium.msh` | Gmsh v4.1 2D | `iters = 131`, `mass = 2.78e-16`, `max_u = 0.01488` (parabolic `~1.5× u_in`) | `PASS` |
| `Nozzle / Diffuser` (smooth) | `512` (`6.29°` / `4.72e-3` / `6.94e-18`) | `53 iters`, `conv = true`, `mass = 1.64e-11`, `res_p = 6.56e-6` | `PASS` |
| **`Converging-Diverging Nozzle` (`cd_nozzle`)** | `512` (`17.02°` / `2.59e-2` / `3.47e-18`) | **`58 iters`, `conv = true`, `mass = 9.93e-13`, `res_p = 7.34e-7`, `dP = 2.7446`** | `PASS` |
| **`90° Elbow / Bend` (`elbow_90`)** | `480` (`1.45°` / `2.36e-2` / `1.73e-18`) | **`57 iters`, `conv = true`, `mass = 7.21e-13`, `res_p = 9.51e-7`, `dP = 4.8770`** | `PASS` |
| `Channel + Rectangular Block` (`channel_block`) | `702` (`0.00°` / `3.16e-14` / `1.73e-18`) | `53 iters`, `conv = true`, `mass = 1.97e-11`, `res_p = 9.39e-6` | `PASS` |
| `Parametric BFS ER=1.125` | `1872` (`0.00°` / `3.28e-13` / `1.11e-16`) | Verified topology & Gauss closure | `PASS` |
| Lid-Driven Cavity `Re = 100` (`24/36/54`, `--dim 2d`) | GCI triplet | `r21 = 1.5000`, `p = 2.2787`, `GCI_fine = 1.0288%` | `PASS` (`Verified`) / **`Pending Primary Source`** (Ghia 1982) |
| Zero-Heap-Allocation Proofs (`--release`) | `PCG`, `BiCGSTAB`, `SIMPLE`, `AMG` | `PCG_ALLOCS=0`, `BICGSTAB_ALLOCS=0`, `SIMPLE_STEP_ALLOCS=0`, `AMG_PCG_ALLOCS=0` | `PASS` |
| `GPU-Resident` (`Quadro P600`, Vulkan) | `100K` / `250K` / `BiCGSTAB` | `rel_res_f64 = 7.884e-13` / `7.245e-13` / `1.814e-13` | `PASS` (hardware verified) |

### Tier 2 — Classic Benchmarks (`validate-tier2` & Transient Wake)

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

#### Backward-Facing Step `k-ω SST` (`Re_H = 36000`): `ER = 1.5` (Legacy) vs `ER = 1.125` (`uniform`, `O2(BJ)+DevIn`, & `O2(Venkat)+DevIn`)

*(Strict `10%` tolerance is NOT loosened. Replacing uniform inlet with a `1/7`-power-law profile on `ER = 1.125` cuts `xr/H` error from `18.00%` to **`0.94%` (`3.67%` on `N=24`)**, `Cf L2_rel` from `55.46%` to **`17.65%`**, and `Cp L2_rel` from `63.33%` to **`35.44%`**. Switching from non-differentiable `Barth-Jespersen` (`conv=false` stalled at `res_p=1.27e-3`) to smooth **`Venkatakrishnan { k: 1.0 }`** achieves genuine **`conv = true`** (`tol_eff = 1.0e-5`) on both `N=24` and `N=36`. All rows remain honestly **`OutOfTolerance`** because `Cf`/`Cp` curves exceed `10%`.)*

| Geometry, Scheme & Inlet | `cells` | `iters` / `conv` / `mass` | `res_v` / `res_p` / `res_k` / `res_ω` | `y+` | `xr/H_sim` (`vs 6.2787`) | `Cf(x/H)` RMSE / `L2_rel` / `L_inf` | `Cp(x/H)` RMSE / `L2_rel` / `L_inf` | Verdict |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `ER=1.5` `O1` uniform (`N=18`, `n=12/18`) | `2106` | `741` / `true` / `8.31e-11` | `5.98e-6` / `9.92e-6` / — | `[2.95, 73.66]` | `5.6925` (`err=9.34%`) | `6.1384e-4` / `57.45%` / `1.3248e-3` | `1.5459e-1` / `103.09%` / `2.1331e-1` | **`OutOfTolerance`** |
| `ER=1.5` `O2(BJ)` uniform (`N=27`, `n=12/18`) | `4725` | `1432` / `true` / `3.75e-10` | `9.18e-6` / `9.97e-6` / — | `[1.40, 36.56]` | `6.8819` (`err=9.61%`) | `5.5016e-4` / `51.49%` / `1.1291e-3` | `1.1746e-1` / `78.33%` / `2.0696e-1` | **`OutOfTolerance`** |
| `ER=1.125` `O1` uniform (`N=18`, `n=20/33`) | `4212` | `533` / `true` / `1.76e-10` | `4.85e-6` / `9.83e-6` / `8.99e-6` / `7.11e-7` | `[4.22, 155.59]` | `3.9700` (`err=36.77%`) | `1.1912e-3` / `67.65%` / `2.3679e-3` | `9.4581e-2` / `88.44%` / `2.3708e-1` | **`OutOfTolerance`** |
| `ER=1.125` `O2(BJ)` uniform (`N=24`, `n=20/33`) | `7488` | `1008` / `true` / `2.60e-10` | `5.33e-6` / `9.92e-6` / `5.82e-6` / `4.04e-7` | `[1.51, 80.13]` | `5.1488` (`err=18.00%`) | `9.7668e-4` / `55.46%` / `2.1387e-3` | `6.7726e-2` / `63.33%` / `1.3288e-1` | **`OutOfTolerance`** |
| `ER=1.125` `O2(BJ)+DevIn` `1/7` (`N=24`, stalled) | `7488` | `3000` / **`false`** / `4.80e-12` | `1.27e-4` / `1.27e-3` / `5.25e-8` / `3.51e-8` | `[0.83, 57.62]` | `6.0052` (`err=4.35%`) | `3.4013e-4` / `19.32%` / `8.7580e-4` | `4.1249e-2` / `38.57%` / `7.8075e-2` | **`OutOfTolerance`** |
| **`ER=1.125` `O2(Venkat)+DevIn` `1/7` (`N=24`)** | **`7488`** | **`1109` / `true` / `5.14e-13`** | `9.96e-6` / `3.44e-6` / `4.64e-6` / `1.60e-6` | `[0.33, 56.66]` | `6.0480` (`err=3.67%`) | `3.6073e-4` / `20.49%` / `8.4810e-4` | `4.1931e-2` / `39.21%` / `7.8515e-2` | **`OutOfTolerance`** |
| **`ER=1.125` `O2(Venkat)+DevIn` `1/7` (`N=36`)** | **`16848`** | **`2003` / `true` / `9.80e-11`** | `9.98e-6` / `4.34e-6` / `7.08e-6` / `2.32e-6` | **`[0.36, 31.76]`** | **`6.3376` (`err=0.94%`)** | **`3.1076e-4` / `17.65%` / `7.1846e-4`** | **`3.7904e-2` / `35.44%` / `6.4052e-2`** | **`OutOfTolerance`** |

#### Transient Vortex Shedding (`Channel + Block`, Square Cylinder `Re = 100`, `PIMPLE/BDF2`, Self-Sustained Limit Cycle)
- **Phase 16 (`88×48`, `4194` cells, `CentralDeferred(1.0)`, `dt = 0.08 s`, `1000` steps, `t_end = 80.00 s`, `n_outer = 5`, kick `v = 0.15` for `2.0 s`):**
  - Measured: `max_cfl = 0.970`, `mass = 2.20e-6`, **`Cd_mean = 1.8230`**, **`Cl_amp = 0.1985`**, **`St = 0.1613`** (`T = 6.2013 s`, `f = 0.1613 Hz`), **`cycles = 6`**, **`decay_ratio = 1.020`** (`>= 0.85` self-sustained).
  - **Honest Note (`Secondary literature range`, NOT a lab dataset):** Unconfined square-cylinder literature ranges at `Re = 100` are typically `Cd ~ 1.4–2.1` and `St ~ 0.14–0.16`. Our `St = 0.1613` sits slightly above `0.16` due to the confined channel blockage ratio (`D/H = 1/8 = 12.5%`). (Legacy Phase 14 `48×24`, `CentralDeferred(0.85)`, `dt = 0.20 s` damped to `Cl_amp = 0.0045`, `St = 0.1241`.)

#### Pending / Blocked Items
- **Ghia, Ghia & Shin (1982) Lid-Driven Cavity:** **`Pending Primary Source`** (paywalled JCP 1982 paper; zero memorized numbers fabricated).
- **Tier 3 External OpenFOAM Cross-Check:** **`Blocked`** (OpenFOAM not in `PATH` and WSL not installed on build host).
- **BYOK Copilot:** **`Tested against local mock server`** (`TcpListener` tests covering string/object tool arguments, keyless Ollama, and HTTP `401`/`404`/`429`/`500` secret redaction).

## Screenshots
See [assets/screenshots/README.md](assets/screenshots/README.md) for placing verified desktop screenshots.

## Roadmap
- **Future Validation:** Log-law turbulent channel inlet matching Driver & Seegmiller's measured upstream boundary layer (current `O2(Venkat)+DevIn` converges cleanly to `conv=true` with `xr/H err=0.94%`, while `Cf/Cp L2_rel` remain `17.65%/35.44%`), wider unconfined domain study for `St` vs `D/H=12.5%` blockage, and primary-source acquisition for Ghia (1982).

## Quick Start (`dist/v1.0.0-rc5/` & `dist/current/`)

```powershell
# Double-click OK CFD.lnk (or dist\current\ok-cfd.exe) to open the Offline Student Workbench, OR:
.\dist\current\ok-cfd.exe gui
.\dist\current\ok-cfd.exe --smoke-test

# Compressible Euler gas dynamics (JSON, CSV, offline FA/EN HTML with exact-vs-numerical SVG)
.\dist\current\ok-cfd.exe compressible --preset sod --flux hllc --scheme muscl --n 200 --out-dir tmp\comp_sod
.\dist\current\ok-cfd.exe compressible --preset nozzle-shock --flux hllc --scheme muscl --n 200 --pb-ratio 0.65 --out-dir tmp\comp_nozzle

# Monolithic CHT coursework presets (writes cht_summary.json, cht_profile.csv, offline FA/EN HTML)
.\dist\current\ok-cfd.exe cht --preset composite-wall --solid carbon_steel --insulation polyurethane_foam --out-dir tmp\cht_wall
.\dist\current\ok-cfd.exe cht --preset cylindrical-pipe --solid carbon_steel --insulation polyurethane_foam --out-dir tmp\cht_pipe
.\dist\current\ok-cfd.exe cht --preset channel-slab --fluid water_20c --solid aluminum_6061 --out-dir tmp\cht_slab

# NACA 4-Digit C-grid airfoil polar sweep (CSV + offline FA/EN HTML with -Cp(x/c), Cl, Cd, L/D SVG)
.\dist\current\ok-cfd.exe airfoil --naca 0012 --polar -4,0,2,4,6 --re 500 --model laminar --out-dir tmp\airfoil_0012
.\dist\current\ok-cfd.exe airfoil --naca 2412 --aoa 0 --re 100000 --model sst --out-dir tmp\airfoil_2412

# Parametric sweep (writes sweep_summary.csv + offline sweep_report_{fa,en}.html with inline SVG)
.\dist\current\ok-cfd.exe sweep --case poiseuille --param n --values 12,16,20 --out-dir tmp\sweep_pois
.\dist\current\ok-cfd.exe sweep --case de_vahl_davis --param ra --values 1e3,1e4,1e5 --out-dir tmp\sweep_dvd

# CLI template run with Excel CSV + offline Persian HTML report (with embedded XY SVG plots)
.\dist\current\ok-cfd.exe version
.\dist\current\ok-cfd.exe gpu-info
.\dist\current\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --out tmp\channel.vtu --csv tmp\channel.csv --report-html tmp\channel_fa.html --lang fa

# Honest Tier 2 audit (works standalone beside ok-cfd.exe — zero FILE_MISSING!)
.\dist\current\ok-cfd.exe validate-tier2
.\dist\current\ok-cfd.exe validate-tier2 --run-dvd --dvd-profile benchmark --run-flatplate --run-bfs

# Sync dist\current\, self-contained student ZIP (includes docs/, examples/, validation/, FULL_PACKAGE_SHA256.txt), and shortcuts
.\scripts\deploy_current.ps1 -VersionDir "dist\v1.0.0-rc5" -ReleaseLabel "v1.0.0-rc5" -StageFromTarget -CreateZip

# Start sandboxed MCP stdio server (exactly 7 tools)
.\dist\current\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

## خلاصهٔ فارسی (`OK / ok-cfd` — نسخهٔ `v1.0.0-rc5` Student Edition)
- **آپدیت فاز ۲۲ (`v1.0.0-rc5` — ۴ از ۸ فاز آفلاین تا انتشار GitHub):** کاملاً آفلاین، `~9.1 MB`، `MIT OR Apache-2.0`، `Cargo.lock` بدون تغییر (`0` بایت)، `COPYLEFT_HITS=0`، `TOKIO_HITS=0`، نسخهٔ داخلی باینری `0.1.0` و دقیقاً `7` ابزار `MCP`. *(صفر `git push`؛ پس از QA سبز یک `git commit` محلی امن ثبت می‌شود.)*
- **تغییرات فاز ۲۲ (`v1.0.0-rc5`):**
  - **جریان تراکم‌پذیر و گاز دینامیک ([compressible.rs](crates/ok-solver/src/compressible.rs)، دستور `ok-cfd compressible`، `examples/compressible/`، کشوی `جریان تراکم‌پذیر`):** گاز ایده‌آل SI (`air=1.4`, `helium/argon=1.667`, `co2=1.289`)، **`Sod Shock Tube`** با `HLLC`/`Rusanov` و `O1`/`MUSCL+SSP-RK2` در برابر حل تحلیلی دقیق ریمان (همگرایی یکنواخت `N=100: 0.957% → N=200: 0.511% → N=400: 0.285%` روی `ρ` با بقای جرم/مومنتوم/انرژی `~1e-15`) و نازل همگرا-واگرای **`De Laval`** (تست ساکن `max_u = 8.599e-14`؛ `nozzle-shock N=200`: **`m_dot err = 0.002%`**، مکان موج ضربه‌ای **`x_s = 2.6250`** در برابر مقدار تحلیلی **`2.6248`**، `M_L1 = 0.060%`؛ برچسب صادقانه `AnalyticalEuler`).
  - **بده‌های فاز ۲۱:** ممیزی باقیمانده‌های تفکیکی `NACA 2412 SST α=4°` در `1200/2000/3000` تکرار نشان داد نیروها تا ۵ رقم ثابت (`Cl=0.56652, Cd=0.03293`) و `res_u~1e-11, res_v~1e-10, res_p~1e-7` هستند اما `res_w` روی **`2.500e-1`** قفل می‌ماند (حساسیت `sst_wall_omega` نزدیک دیواره در `y+ ∈ [9.6, 53.0]`). همچنین trade-off هموارسازی `C-grid` (`max_no: 67°–76° → 37.7°–39.9°` در مقابل `max_sk: 0.37–0.39 → 0.47–0.58`) صریح ثبت شد.
  - **کنترل حجم `app.rs`:** کاهش بیشتر به **`94,828` بایت** (`656` بایت زیر سقف `95,484` بایت) با تجمیع ۴ کشوی ابزار در `ui::ToolDrawers`.
- **تغییرات فاز ۲۱ (`v1.0.0-rc4`):**
  - **بانک مواد مهندسی آفلاین ([materials.rs](crates/ok-core/src/materials.rs)):** `6` سیال و `6` جامد استاندارد (*Incropera / Çengel* با برچسب `SecondaryReference`)، محاسبهٔ خودکار `Pr`, `ν`, `α` و نام دوزبانهٔ `EN`/`FA`.
  - **حلگر انتقال حرارت مزدوج مونولیتیک `CHT` ([cht.rs](crates/ok-solver/src/cht.rs)):** با رسانایی **میانگین همساز** در فصل مشترک، فرمول‌بندی دمای اضافی `θ = T − T_in` و حذف چاه مصنوعی ورودی: دیوار مرکب (`R_err = 4.79e-9%`)، لولهٔ استوانه‌ای متقارن‌محوری (`R_err = 1.48e-8%`)، و کانال آرام + اسلب جامد (آلومینیوم `Q = 5646.4 W`, `e_imb = 6.68e-12`, `dT_solid = 1.691 K` در برابر فوم `Q = 31.04 W`, `e_imb = 1.28e-12`, `dT_solid = 59.689 K`!). همراه با دستور `ok-cfd cht`، پوشهٔ `examples/cht/` و کشوی `مواد و انتقال حرارت مزدوج` در GUI (بدون دست‌زدن به `examples/lab_manual/`).
  - **بستن ۲ شکاف فاز ۲۰:** هموارسازی ۴ پاسهٔ نرمال‌های واحد در مش `C-grid` که `max_no` را **`44%–48%`** کاهش داد (`0012`: `67.13°→37.69°`، `2412`: `71.52°→38.83°`، `4412`: `76.04°→39.92°`، `gauss = 8.88e-16`، `phase20` همچنان 3/3 سبز!). اجرای صادقانهٔ `NACA 2412 k-ω SST` (`Re = 100,000`): در `α = 0°` همگرا (`iters = 617`, `conv = true`, `Cl = +0.23684`, `Cd = 0.02776`, `Cm,c/4 = -0.05255`, `y+ = [24.7, 53.4]`) و در `α = 4°` سقف تکرار (`iters = 1200`, `conv = false`, `mass = 4.95e-15`, `Cl = +0.56652`, `L/D = 17.204`, `y+ = [9.6, 53.0]`).
  - **کنترل حجم `app.rs`:** `95,484` بایت (`1,527` بایت زیر سقف `97,011` بایت).
- **تغییرات فاز ۲۰ (`v1.0.0-rc3`):**
  - **ماژول ایرفویل `NACA 4-Digit` با مش `C-grid` ([airfoil.rs](crates/ok-mesh/src/airfoil.rs)):** تولید مش بدون درز با اتصال مستقیم گره‌های خط wake (بدون نیاز به cyclic BC)، بستار گوس `8.88e-16` و `max_sk = 0.37..0.39`.
  - **تحلیلگر محور باد + `CLI` و `GUI`:** محاسبهٔ `Cl`، `Cd = Cd_p + Cd_v`، `L/D`، `Cm,c/4` (دماغه-بالا مثبت) و `Cp/Cf(x/c)`؛ دستور `ok-cfd airfoil --polar`، پوشهٔ نمونهٔ `examples/airfoil/` (بدون دست‌زدن به `examples/lab_manual/`)، کشوی `ایرفویل NACA` در GUI و گزارش‌های HTML آفلاین با `<svg>` (`-Cp(x/c)` و پلار، `SecondaryTheory`).
  - **نتایج واقعی `Re = 500`:** `NACA 0012` در `0°` (`Cl = 0.00000`، `Cd = 0.20717`، `Cm = 0.00000`)، پاد-تقارن `±4°` با خطای **`0.001%`** روی `Cl` و **`0.000%`** روی `Cd`، اثر انحنای `NACA 2412` (`Cl(0°) = +0.06217`، `Cm,c/4 = -0.02379`).
  - **کنترل حجم `app.rs`:** `97,011` بایت (زیر سقف `97,963` بایت).
- **تغییرات فاز ۱۹ (`v1.0.0-rc2`):**
  - **رفع `FILE_MISSING` روی `De Vahl Davis` و افزودن `FULL_PACKAGE_SHA256.txt`:** فایل `docs/VV_PLAN.md` به بسته/ZIP اضافه شد تا `validate-tier2` مستقل روی هر `6` ردیف صفر `FILE_MISSING` و `3` ردیف `sha256=MATCH` بدهد؛ علاوه بر `SHA256SUMS.txt` شش‌خطی ریشه، هش تک‌تک فایل‌های بسته در `FULL_PACKAGE_SHA256.txt` ثبت می‌شود.
  - **پس‌پردازش مهندسی (`crates/ok-gui/src/postproc.rs`):** خطوط جریان **RK2 (Midpoint)** با بذردهی هوشمند (نمایش گردابه‌های حفره و پشت پلهٔ `BFS`)، **کانتور گسسته / ایزوباند (`8` / `12` / `16` سطح با خطوط مرز)**، دو میدان مشتق‌شدهٔ **چرخندگی `ω_z`** و **فشار دینامیکی `q`** در بوم و Live Probe، و ابزار **`برش خطی / Cut-Line Rake`** (`10..=200` نقطه، نمایش روی بوم و `XY Plots` + خروجی CSV و HTML `<svg>` آفلاین).
  - **موتور جاروب پارامتریک (`ok-cfd sweep` و کشوی `جاروب پارامتریک`):** اجرای متوالی `2..=10` مقدار روی `Re`، `Ra`، `U_in`، `q''` یا `N` برای تمام کیس‌های داخلی با خروجی **`sweep_summary.csv`** و گزارش‌های آفلاین **`sweep_report_fa.html`** (`dir="rtl"`) و **`sweep_report_en.html`** (`dir="ltr"`).
  - **کنترل حجم `app.rs`:** `crates/ok-gui/src/app.rs` با انتقال توابع فونت/آیکون به `smoke.rs` به **`97,963` بایت** (زیر سقف `98,571` بایت) رسید.
- **تغییرات فاز ۱۸ (`v1.0.0-rc1`):**
  - **بستهٔ ZIP کاملاً خودکفا:** افزودن `examples\lab_manual\` (۶ `.okproj` + ۲ کتابچهٔ HTML)، `examples\student_templates\` و `validation\` (۶ JSON + ۸ فایل خام `.dat` NASA TMR/TMBWG + `SHA256SUMS.txt`) به `dist\v1.0.0-rc1\`، `dist\current\` و آرشیو `ok-cfd-v1.0.0-rc1-windows-x64.zip`.
  - **حل مسیر نسبت به `current_exe()`:** `Labs`، `V&V Matrix` و `ok-cfd.exe validate-tier2` ابتدا پوشهٔ کنار `.exe` را می‌گردند تا استخراج ZIP در هر پوشه‌ای (بدون نیاز به Git repo) بی‌نقص کار کند.
  - **اصلاح علمی `aspect_ratio` در مش‌های دوبعدی اکسترودشده:** حذف صفحات مجازی `front_and_back` (`dz = 1.0 m`) از محاسبهٔ `aspect_ratio` در [quality.rs](crates/ok-mesh/src/quality.rs)؛ در `elbow_90` مقدار کاذب `121.24` (ناشی از `dz/dw = 1.0/0.00833`) به مقدار واقعی صفحه‌ای **`2.9117`** (`mean_ar = 2.4488`) اصلاح شد (در مش‌های واقعی سه‌بعدی مانند `box_3d` هر ۳ محور حفظ می‌شوند).
  - **شفاف‌سازی `K_L,total` در آزمایش ۴:** توضیح صریح اینکه در `Re_Dh = 20` مقدار `K_L,total = 19.7921` شامل اصطکاک آرام دیواره‌ها (**`f·L_tot/D_h ≈ 19.54`**) به‌علاوهٔ تلفات انحنا (`~0.25`) است و با ضریب افت موضعی توربولانس (`~0.3–1.5`) متفاوت است.
  - **ممیزی `.github/workflows/ci.yml` و تست اجرای منزوی (`phase18_release_gate.rs`):** استخراج کامل ZIP در یک پوشهٔ موقت خارج از `E:\ok-cfd` و تأیید `version`، `gpu-info`، `--smoke-test`، `mcp` (`7` ابزار)، `validate-tier2` (بدون هیچ پرچم اضافه، `6` JSON و `SHA256=MATCH`)، ۶ آزمایشگاه، ۲ کتابچه و ۵ قالب.
- **قابلیت‌های حفظ‌شدهٔ فاز ۱۷ (`v0.9.10-beta`):**
  - **فایل پروژهٔ یکپارچهٔ `.okproj` v1 (`crates/ok-io/src/project.rs`) + میان‌برهای CAD:** ذخیره و بازخوانی کامل کیس (`Axisymmetric2D`، خواص سیال، `CustomPatchBc` شامل `Axis` و `HeatFlux`، تنظیمات حلگر، باقیمانده‌ها، سری نیرو `Cd/Cl`، پروفیل‌های `XY` و `GCI`) با اعتبارسنجی سخت‌گیرانه و `checksum_sha256` (رد ایمن فایل دستکاری‌شده/خراب/نسخهٔ ناشناخته با خطای دوزبانه). نشانگر **`*`** در عنوان پنجره و میان‌برهای واقعی **`Ctrl+S`**، **`Ctrl+O`**، **`Ctrl+R`** و **`F`**.
  - **۶ آزمایشگاه حل‌شدهٔ آفلاین (`examples/lab_manual/`):** شش فایل `.okproj` معتبر با اعداد واقعی همین باینری (آزمایش ۱ `Poiseuille 2D`: `f_dev=4.7761` مقابل `4.8000` با خطای `0.50%`؛ آزمایش ۲ لولهٔ متقارن‌محوری: `u_max/U=1.9966`، `f_dev=3.1944` [`0.17%`]، `Nu_dev=4.3697` [`0.14%`]؛ آزمایش ۳ `De Vahl Davis Ra=1e3..1e6`؛ آزمایش ۴ افت فشار و `K_L,total` دیفیوزر/زانویی `90°`/نازل CD؛ آزمایش ۵ `BFS ER=1.125 O2(Venkat)+DevIn`؛ آزمایش ۶ گردابه‌ریزی `Re=100` خودپایدار با `decay_ratio=1.020`)، کتابچه‌های چاپی آفلاین **`lab_handbook_fa.html`** (`dir="rtl"`) و **`lab_handbook_en.html`** (`dir="ltr"`، صفر لینک `http://`/`https://`) و کشوی **`آزمایشگاه‌ها`** داخل برنامه (بارگذاری ۱-کلیکی).
  - **نقشهٔ حرارتی کیفیت مش (`Mesh Quality Map`) + کشیدگی دیواره `β` + چک غیردرگیر `Ollama`:** نمایش **`عدم تعامد` / `کجی سلول` / `نسبت منظر`** با colorbar و آمار در تب `2. Mesh`، اسلایدر `β` در بازهٔ امن `1.0..=2.5`، هشدار کهربایی در `ModelTree` (`non_orth > 45°` یا `skew > 0.7`) و دکمهٔ **`بررسی Ollama محلی`** روی thread پس‌زمینه (`timeout=2s`، بدون ارسال کلید).
  - **بستن کامل بدهی‌های فاز ۱۵ و ۱۶ + قانون پاک‌سازی سخت‌گیرانه:** شفافیت چاپ هم‌زمان `tol_req` و `tol_eff` در `validate-tier2 --run-bfs` (`O2(Venkat)+DevIn` روی `tol_eff=1.0e-5` همگرا می‌شود؛ در حالی که تست یخ‌زدهٔ `phase16` با `tol=1e-4` اجرا شده بود)، رفع ۳ ریزایراد UI (نمایش کیفیت واقعی مش پریست‌ها، پاک شدن Probe/مختصات در خروج موس از دامنه، کلیپ کردن فلش‌های سرعت داخل دامنه + اصلاح شکست خط `W/(m·K)` + نمایش کنترل‌های `Vortex` فقط در حالت گذرا)، نمایش `[DIR]`/`[FILE]` در گزارش QA و پاک‌سازی کامل به فقط **`2` فایل** در `qa_artifacts\current\` (`v0.9.10-beta_report.txt` و `phase_17_bundle.zip`).
- **قابلیت‌های حفظ‌شدهٔ فاز ۱۶ (`v0.9.9-beta`):**
  - **حلگر `2D Axisymmetric` (متقارن‌محوری `1-radian`، محور `y ≡ r = 0`):** حجم دقیق پاپوس `V_P = r̄·A_2d`، مساحت `A_f = r_f·ds`، جملهٔ تنش حلقوی ضمنی **`+μ V_P / r_P²`** و گرادیان فشار تغییرمبنا **`∑(p_f - p_P) S_f / V_P`** (تست فشار ثابت `101,325 Pa` با **`max |u| = 0.000e0`**). تأیید تحلیلی لولهٔ **`Hagen-Poiseuille`** (`u(r) L2_rel = 0.121%`، `u_max/U_mean = 1.9966`، `f_dev = 3.1944` در برابر `64/Re_D = 3.2000` با خطای **`0.17%`**)، لولهٔ با شار حرارتی ثابت **`q''`** (`Nu_dev = 4.3697` در برابر `48/11 = 4.3636` با خطای **`0.14%`**) و بقای جرم `2π` در **نازل متقارن‌محوری** (**`mass_err = 3.976e-15`** پس از اصلاح شار خالص علامت‌دار برای `1` وجه backflow خروجی). سوییچ **`مسطح (2D) / متقارن‌محوری (2D)`**، مرز **`محور تقارن (Axis)`** و پریست **`لوله دایره‌ای (Hagen-Poiseuille)`** به GUI و گزارش HTML اضافه شدند.
  - **گردابه‌ریزی خودپایدار `von Kármán` (`channel_block Re=100`):** ریشه‌یابی میرایی فاز ۱۴ (مش درشت با فقط `3` سلول روی `D` و استهلاک بالادست `CentralDeferred(0.85)`). روی مش `88×48` (`4194` سلول)، `CentralDeferred(1.0)`، `dt = 0.08 s` و تحریک اولیهٔ گذرا (`TransientKickConfig`) به نوسان خودپایدار رسید: **`cycles = 6`، `decay_ratio = 1.020`، `Cd_mean = 1.8230`، `Cl_amp = 0.1985`، `St = 0.1613`** (با ذکر صادقانهٔ اثر انسداد کانال `D/H = 12.5%` روی `St`).
  - **همگرایی واقعی `BFS ER=1.125 DevIn`:** ریشه‌یابی توقف `Barth-Jespersen` (`conv=false`, `res_p=1.27e-3`). با افزودن محدودکنندهٔ هموار **`Venkatakrishnan { k: 1.0 }`**، هر دو مش **`N=24`** (`1109` تکرار، `mass=5.14e-13`, `xr/H=6.0480`, `err=3.67%`) و **`N=36`** (`2003` تکرار، `mass=9.80e-11`, `xr/H=6.3376`, `err=0.94%`, `Cf L2_rel=17.65%`, `Cp L2_rel=35.44%`) به **`conv=true`** رسیدند (معیار سختگیرانهٔ `10%` دست‌نخورده و برچسب صادقانه همچنان `OutOfTolerance` است).
  - **سبک‌سازی `worker.rs`:** جداسازی توابع پارامتریک، `.msh` سفارشی و گردابه‌ریزی در `crates/ok-gui/src/worker_parametric.rs` با حفظ کامل `pub use`ها.
- **قابلیت‌های حفظ‌شدهٔ فاز ۱۵ (`v0.9.8-beta`):**
  - **بازطراحی رابط کاربری CAD/CFD و ماژولارسازی `app.rs`:** شکستن فایل تک‌پارچهٔ `147 KB` به ماژول‌های منظم `ui/{theme,ribbon,model_tree,status_bar,viewport_panel,charts,drawers}.rs` با حفظ کامل `pub use` برای تمام تست‌های یخ‌زدهٔ `phase7..phase14` (بدون تغییر در ریاضی/فیزیک حلگر).
  - **دو تم مهندسی استاندارد + ۲۴ آیکون برداری اختصاصی (`egui::Painter`):** تم پیش‌فرض تیرهٔ **`CAD Dark`** (الهام از AutoCAD، کنتراست `>= 11:1`) و تم روشن **`Engineering Light`** (الهام از SolidWorks، کنتراست `>= 13:1`) با سازگاری کامل رنگ نمودارها، محورها و مش در تم روشن.
  - **نوار دسترسی سریع، Ribbon ۵ مرحله‌ای و درخت مدل `LEFT` ثابت:** تب‌های مرحله‌ای **`1. هندسه`**، **`2. مش`**، **`3. فیزیک و مرزها`**، **`4. حل`** (گزینه‌های `AMG/GPU-PCG/SGS`، `log10(Tol)` و `Max CPU Threads` پشت سوییچ **`تنظیمات پیشرفته`**) و **`5. نتایج و گزارش`**؛ به‌همراه ۶ گرهٔ جمع‌شونده در درخت مدل با نشانگرهای برداری (`آماده`، `هشدار`، `اجرا نشده`، `فعال`) و **نوار وضعیت پایین** شامل نوار پیشرفت واقعی، Probe زنده، آمار مش، `CPU/GPU` و واحدهای `SI`.
  - **بوم تعاملی CAD:** دوربین معکوس‌پذیر `ViewTransform`، زوم چرخ موس روی محل نشانگر (`0.25x..=20x`)، Pan (کلیک وسط / `Shift+Drag` / کلیک راست)، `Fit View` (`F` یا دابل‌کلیک)، **کاوشگر زنده (Live Probe)** روی سلول‌های واقعی (`|u|, u, v, p, T`؛ در داخل مانع جامد `None`) و **انتخاب مستقیم مرز روی شکل (Direct Boundary Picking)** با هایلایت و باز شدن ردیف متناظر در ویرایشگر شرایط مرزی.
- **قابلیت‌های حفظ‌شدهٔ فاز ۱۴ (`v0.9.7-beta`):**
  - **گردابه‌ریزی گذرای `von Kármán` (`Channel + Block`, `Re=100`, `PIMPLE/BDF2`):** انتگرال‌گیری خودکار نیرو روی patch دیوارهٔ `obstacle`، استخراج `Cd(t)`، `Cl(t)`، `Cd_mean=1.7096`، `Cl_amp=0.0045` و عدد استروهال `St=0.1241` (`Secondary literature range`؛ صادقانه ذکر شده روی مش درشت `48×24` نوسان هنوز ضعیف است)، همراه با پریست **`گردابه‌ریزی گذرا`** در پنل چپ (`LEFT` ثابت)، فایل `_forces.csv` و `<svg>` توکار در گزارش آفلاین `HTML`.
  - **شار حرارتی ثابت (`q''`) و افت فشار دارسی:** رفع باگ واقعی تقسیم نشدن شار حرارتی بر `c_p` در `SimpleSolver` و `transient.rs`، افزودن **`شار حرارتی ثابت`** در ویرایشگر شرایط مرزی، تأیید تحلیلی **`Nu = 8.2509`** در برابر `140/17 = 8.2353` (**خطای `0.19%`**) و ضریب اصطکاک دارسی توسعه‌یافته **`f = 4.7762`** در برابر `96/Re_Dh = 4.8000` (**خطای `0.50%`**).
  - **بستن ۳ شکاف فاز ۱۳:** حل واقعی **`cd_nozzle`** (`58 iters, mass=9.93e-13, dP=2.7446`) و **`elbow_90`** (`57 iters, mass=7.21e-13, dP=4.8770`)؛ افزودن پروفیل ورودی توسعه‌یافتهٔ `1/7` روی **`BFS ER=1.125`** که خطای `xr/H` را از `18.00%` به **`0.28%`** (`6.2960` در برابر `6.2787`)، `Cf L2_rel` را از `55.46%` به **`16.78%`** و `Cp L2_rel` را از `63.33%` به **`34.68%`** کاهش داد (همچنان صادقانه **`OutOfTolerance`** تا رسیدن به معیار `10%`)؛ و بازگردانی تمام بخش‌های خلاصه‌شدهٔ `README.md` نسبت به `f3aa190`.
- **دستاوردهای حفظ‌شدهٔ فازهای ۱۲ و ۱۳ (`v0.9.5-beta` و `v0.9.6-beta`):**
  - **هندسه و مش‌ساز پارامتریک داخلی (بدون نیاز به Gmsh):** ۴ هندسه (`Nozzle / Diffuser`، `90° Elbow`، `Channel + Block`، `Parametric BFS ER=1.125`) با پیش‌نمایش wireframe در بخش **`سازنده هندسه`**.
  - **ویرایشگر شرایط مرزی `.msh` v4.1، قالب‌های دانشجویی و خروجی تحویل دانشگاه:** نمایش تمام `physical patch`ها (`front_and_back` خودکار `Symmetry`)، ۴ قالب آماده در `examples/student_templates/`، فایل **`CSV`** (`_profile.csv` + `_forces.csv`)، تب **`نمودارهای تحلیلی XY`** تک‌منبع و **`گزارش HTML`** کاملاً آفلاین بدون هیچ لینک `http://`/`https://` (`dir="rtl"` واقعی، نمودار `<svg>` توکار و `SHA256`).
  - **ردیابی داده‌های خام عمومی در Git:** افزودن `!validation/datasets/raw/*.dat` برای تمام ۸ فایل NASA TMR/TMBWG (`~385 KB`).
- **صداقت علمی:** مقایسهٔ صفحهٔ تخت با `FUN3D` (`Cf` برابر **`1.71%`** و `U+(y+)` برابر **`3.58%`**) با برچسب **`CodeToCodeParity`** جدا است؛ در `BFS ER=1.125` اجرای قدیمی `O2(BJ)+DevIn` با **`conv=false`** و اجراهای جدید **`O2(Venkat)+DevIn`** با **`conv=true`** (`xr/H err = 3.67% / 0.94%`) گزارش می‌شوند و به‌دلیل خطای منحنی `Cf/Cp > 10%` همگی صادقانه **`OutOfTolerance`** می‌مانند؛ در `channel_block Re=100` نوسان خودپایدار است (`decay_ratio = 1.020`) اما `St = 0.1613` به‌دلیل انسداد کانال (`12.5%`) کمی بالاتر از بازهٔ باز `0.14–0.16` است؛ **`Ghia 1982`** همچنان `Pending Primary Source`، **`OpenFOAM` Tier 3** همچنان `Blocked` و **`BYOK Copilot`** همچنان `Tested against local mock server` هستند.
