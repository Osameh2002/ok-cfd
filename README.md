<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK (ok-cfd) — Offline Rust CFD Workbench" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.0.0--rc9-0EA5E9?style=flat-square" alt="Release v1.0.0-rc9" />
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/offline-100%25%20%7C%20~9%20MB%20ZIP-0284C7?style=flat-square" alt="Offline ~9 MB ZIP" />
  <img src="https://img.shields.io/badge/Validation-Partial%20%28BFS%20OutOfTolerance%29-D97706?style=flat-square" alt="Validation Partial" />
</p>

# OK (`ok-cfd`) — `v1.0.0-rc9` (Student Edition)

Designed and engineered by Osameh Karimi.

## Why I built this

Most mechanical and aerospace students who want to learn CFD face an annoying choice: download multi-gigabyte commercial installers (often through unreliable internet or cracked copies), or spend weeks debugging compilers before solving a single pipe flow. I wanted one small, honest, **~9 MB offline binary** licensed under **`MIT OR Apache-2.0`** that runs on an ordinary laptop, solves real coursework problems (*White, Incropera, Çengel, Anderson, Toro*), and never lies about what converged or what matches experiments.

Everything is written clean-room in Rust from public textbooks and papers—no OpenFOAM (GPL-3.0) code, no ANSYS assets, zero copyleft crates (`COPYLEFT_HITS = 0`), and no `tokio` runtime (`TOKIO_HITS = 0`). The internal Cargo/CLI version stays **`0.1.0`** to keep the frozen Phase 0 contract test intact while `release_target` tracks `v1.0.0-rc9`.

---

## What it actually does

- **Flow & Heat Solvers (`f64` conservation core):**
  - Steady laminar `SIMPLE` (`2D Planar`, `2D Axisymmetric` 1-radian wedge, and basic `3D` hexahedral domains)
  - `Boussinesq` natural convection and constant heat flux (`q''`) energy equation
  - Menter (2003) `k-ω SST` turbulence (`O1`, `O2` Barth–Jespersen / Venkatakrishnan, optional `1/7` developed inlet)
  - Transient `PISO`/`PIMPLE` (`BDF2`) including vortex shedding on a square block in a channel
  - Monolithic Conjugate Heat Transfer (`CHT`) with harmonic-mean interface conductivity, parametric **2D Finned Heat Sink (`1..=10` fins) + `R_th` vs `W_pump` Pareto optimizer**, and offline Materials DB (`6` SI fluids, `6` SI solids)
  - `NACA 4-Digit` smoothed `C-grid` airfoils with wind-axis `Cl`, `Cd`, `Cm,c/4`, `Cp/Cf(x/c)`, and `k-ω SST` / laminar polar sweeps
  - 1D, Quasi-1D & **2D Compressible Euler** (`Sod`, `De Laval` RK4+IRS, **2D Oblique Shock Wedge `θ-β-M`** & **3-Region Regular Shock Reflection** with `HLLC`/`Rusanov` + `MUSCL`)
  - **One-Click 3-Grid Celik (2008) / Roache `GCI` (`gci-auto`)** with Richardson extrapolation, asymptotic-range check, and offline `<svg>` convergence reports
  - Applied Multiphysics: passive scalar / species transport (`Pe = 1, 20`, 2D channel plume), `Darcy-Forchheimer` porous media & baffle diversion, `Taylor-Couette` concentric `O-grid`, and `MRF` rotating-frame solid-body test (`force_imb = 0.59%`)
- **Built-in Parametric Geometry & Meshing:** `Nozzle / Diffuser`, `90° Elbow`, `Channel + Block`, `BFS ER=1.125`, plus Gmsh `.msh` v4.1 import and a boundary condition editor.
- **Fluent-Style Workflow Desktop UI (`eframe/egui` + `wgpu`):**
  - Clean single-row top bar, collapsible `Setup / Solution / Results` outline tree fixed on the left in both `EN` and `FA` (no layout mirroring), focused single-node task pages, and a 3-tab bottom dock (`Residuals | XY & Polar Plots | Console`).
  - 36 layered multi-color vector icons drawn directly with `egui::Painter` (zero external PNG/SVG dependencies), `CAD Dark` and `Engineering Light` themes (`>= 7:1` WCAG text contrast), and a 6-card Quick Start overlay before your first solve.
  - Interactive viewport with cursor-anchored zoom, pan, fit (`F`), live cell probe, direct boundary picking, mesh-quality heatmaps, RK2 streamlines, vorticity `ω_z`, dynamic pressure `q`, discrete contour bands, and cut-line rakes.
- **Reports, Projects & Local AI/MCP:**
  - Tamper-evident `.okproj` v1 project format (`SHA256`), 6 solved offline coursework labs with printable FA/EN HTML handbooks, CSV/VTU/PVD/HTML (`<svg>`) exports, and 3-grid Celik (2008) `GCI`.
  - Pure-Rust `stdio` MCP server exposing **7 sandboxed tools** (`ok-cfd mcp`), plus optional local Ollama check and RAM-only BYOK client.
- **Smart CPU/GPU Routing:** Meshes under `50,000` cells use CPU `f64` `AMG` to avoid GPU launch overhead; larger meshes route to `wgpu` `Jacobi-PCG` (`f32` storage + `f64` outer refinement). Pass `--backend gpu` to force GPU.

---

## Honest Limitations (Read Before Using for Reports)

This is an **educational / student workbench**—not certified for safety-critical or industrial multi-physics design. Known gaps stay visible instead of being hidden:

- **BFS (`ER=1.5` & `ER=1.125`) is `OutOfTolerance`:** With `O2(Venkat)+DevIn` at `N=36`, reattachment length is close (`xr/H = 6.3376` vs Driver & Seegmiller raw `6.2787`, `0.94%`), and it genuinely converges (`conv=true`), but `Cf L2_rel = 17.65%` and `Cp L2_rel = 35.44%` exceed our strict `10%` curve bar.
- **Ghia et al. (1982) Cavity is `PENDING_PRIMARY_SOURCE`:** No memorized numbers are copied in place of the primary paper.
- **Tier 3 OpenFOAM cross-comparison is `BLOCKED`:** OpenFOAM and WSL are not installed on the build machine.
- **`NACA 2412 k-ω SST` high-AoA separation:** Fixed the Phase 24 farfield outflow `inletOutlet` corner lock (`Re=100k, α=4°` now reaches `conv=true` in `691` iters with `res_w=1.06e-7`), while at `Re=500k, α=6°–8°` trailing-edge separation still prevents steady RANS convergence (`conv=false`, reported honestly).
- **`C-grid` smoothing skewness trade-off:** 4-pass normal smoothing drops `max_no` from `67°–76°` to `37.7°–39.9°`, raising `max_sk` from `0.37–0.39` to `0.47–0.58` (still under the `0.7` warning limit).
- **`De Laval` nozzle (`RK4 + IRS`):** `nozzle-subsonic` (`N=120`) and `nozzle-shock` (`N=200→400`) now converge (`conv=true`) with stagnation-temperature drift halving `E=1.44e-3 → 7.19e-4` and `p02/p01` approaching Rankine-Hugoniot (`0.72151 → 0.72332` vs `0.72514`).
- **BYOK Copilot is mock-tested only:** Verified against local `TcpListener` mock servers (including secret redaction on HTTP `401`/`404`/`429`/`500`), not live paid cloud APIs.

Full tables, raw error norms, and citations live in **[docs/VALIDATION.md](docs/VALIDATION.md)**.

---

## Start in 3 Steps

1. **Extract** `ok-cfd-v1.0.0-rc9-windows-x64.zip` anywhere on disk (no installer, no admin rights, works offline with `FULL_PACKAGE_SHA256.txt` and zero `FILE_MISSING`).
2. **Double-click `ok-cfd.exe`** (or the `OK CFD` desktop shortcut). Switch between `EN` / `فارسی` and `Light` / `Dark` on the top right.
3. **Click any Quick Start card** (`Pipe & Channel`, `Heated Cavity`, `Backward Step`, `NACA Airfoil`, `CHT`, `De Laval Nozzle`) — or open **`Labs`** for the 6 pre-solved coursework labs and printable HTML handbooks.

### Useful CLI Commands

```powershell
# Launch GUI or run headless smoke test
.\dist\current\ok-cfd.exe gui
.\dist\current\ok-cfd.exe --smoke-test

# Finned Heat Sink CHT + Pareto, One-Click GCI, and 2D Compressible Euler
.\dist\current\ok-cfd.exe heatsink --pareto --out-dir tmp\hs_pareto
.\dist\current\ok-cfd.exe gci-auto --case poiseuille --grids 16,24,36 --out-dir tmp\gci_pois
.\dist\current\ok-cfd.exe euler2d --preset wedge --mach 2.0 --theta 10.0 --nx 100 --ny 50 --out-dir tmp\e2d_wedge
.\dist\current\ok-cfd.exe euler2d --preset shock-reflection --mach 2.9 --theta 10.94 --nx 120 --ny 50 --out-dir tmp\e2d_refl

# Applied multiphysics, compressible Euler, CHT, Airfoil polar, and parametric sweeps
.\dist\current\ok-cfd.exe multiphysics --preset porous-darcy --out-dir tmp\multi_porous
.\dist\current\ok-cfd.exe multiphysics --preset taylor-couette --out-dir tmp\multi_tc
.\dist\current\ok-cfd.exe compressible --preset sod --flux hllc --scheme muscl --n 200 --out-dir tmp\comp_sod
.\dist\current\ok-cfd.exe compressible --preset nozzle-shock --flux hllc --scheme muscl --n 200 --out-dir tmp\comp_ns
.\dist\current\ok-cfd.exe cht --preset channel-slab --fluid water_20c --solid aluminum_6061 --out-dir tmp\cht_slab
.\dist\current\ok-cfd.exe airfoil --naca 0012 --polar -4,0,2,4,6 --re 500 --model laminar --out-dir tmp\airfoil
.\dist\current\ok-cfd.exe sweep --case poiseuille --param n --values 12,16,20 --out-dir tmp\sweep

# Offline case run + CSV + printable Persian HTML report
.\dist\current\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --out tmp\channel.vtu --csv tmp\channel.csv --report-html tmp\channel_fa.html --lang fa

# Tier 2 audit (reads bundled validation/ next to ok-cfd.exe) & 7-tool MCP server
.\dist\current\ok-cfd.exe validate-tier2
.\dist\current\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

---

## Documentation & Governance

- **[docs/VALIDATION.md](docs/VALIDATION.md)** — Full Tier 1/2 tables, `BFS`, `Flat Plate`, `NACA`, `CHT`, `Sod`/`De Laval`, and lab results.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 9-crate layout, SoA/LDU memory design, GPU strategy, Clean-Room UI modules, and phase history.
- **[docs/VV_PLAN.md](docs/VV_PLAN.md)** — ASME V&V 20 status vocabulary and rules.
- **[SECURITY.md](SECURITY.md)** & **[LICENSE](LICENSE)** — RAM-only key handling, sandbox rules, `MIT OR Apache-2.0`.
- **[CITATION.cff](CITATION.cff)** — Standard academic citation metadata (`Osameh Karimi`, `MIT OR Apache-2.0`).
- **Screenshots:** See [assets/screenshots/README.md](assets/screenshots/README.md).

---

## خلاصهٔ فارسی (از زبان سازنده)

این پروژه را از سرِ یک دردسر واقعی در درس‌های مکانیک سیالات و انتقال حرارت ساختم: برای یاد گرفتن CFD لازم نیست یک فایل چند گیگابایتی یا نسخهٔ کرک‌شده نصب کنید. **`ok-cfd` (`v1.0.0-rc7`)** یک فایل ZIP حدود **۹ مگابایتی**، کاملاً آفلاین و آزاد (`MIT OR Apache-2.0`) است که روی لپ‌تاپ معمولی بدون اینترنت اجرا می‌شود و کارهای واقعی درسی (کانال و لولهٔ متقارن‌محوری، حفرهٔ حرارتی، پلهٔ پس‌رو با `k-ω SST`، گردابه‌ریزی گذرا، انتقال حرارت مزدوج `CHT` با بانک مواد، ایرفویل `NACA`، نازل/لولهٔ ضربهٔ تراکم‌پذیر و چندفیزیکی انتقال گونه / محیط متخلخل / دیواره دوار و `MRF`) را انجام می‌دهد.

در نسخهٔ **`v1.0.0-rc9`** (فاز ۲۶) سه جهش علمی و مهندسی اضافه شد: هیت‌سینک پره‌دار `2D CHT` با بهینه‌سازی پارتو (`R_th` در برابر `W_pump`، مس در برابر آلومینیوم)، پایپ‌لاین تک‌کلیک `GCI` (`gci-auto`)، حلگر اویلر دوبعدی (`موج ضربه‌ای مایل θ-β-M` و `بازتاب منظم ۳ ناحیه‌ای`)، اعتبارسنجی صفحهٔ تخت `NASA TMR y+ < 1` (`L2_rel = 1.39%` روی ۳۳۴ نقطه)، و رفع سه بدهی عددی (`NACA SST α=4°`، `De Laval RK4+IRS` و `MRF O(h²)`).

**شفافیت مهم:** این ابزار برای آموزش و پروژه‌های دانشگاهی ساخته شده، نه طراحی حساس صنعتی. همهٔ ضعف‌های فعلی هم صریح نوشته شده‌اند: در `BFS` با اینکه `xr/H` به `0.94%` خطا رسیده، منحنی‌های `Cf/Cp` هنوز بالای `10%` خطا دارند (`OutOfTolerance`)؛ دادهٔ `Ghia 1982` هنوز `PENDING_PRIMARY_SOURCE` است؛ مقایسه با `OpenFOAM` روی این سیستم `BLOCKED` است؛ در `NACA 2412 SST α=4°` مقدار `res_w` روی `0.2500` می‌ماند؛ در `nozzle-shock` خطای دمای سکون `E=1.44e-3` (`N=200`) / `2.16e-3` (`N=400`) است و `BYOK` فعلاً فقط با سرور mock محلی تست شده. همهٔ جدول‌های عددی در **[docs/VALIDATION.md](docs/VALIDATION.md)** و جزئیات معماری در **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** هستند.
