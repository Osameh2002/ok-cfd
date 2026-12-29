<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK (ok-cfd) — Offline Rust CFD Workbench" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.2.0-0EA5E9?style=flat-square" alt="Release v1.2.0" />
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/offline-100%25%20%7C%20~11%20MB%20ZIP-0284C7?style=flat-square" alt="Offline ~11 MB ZIP" />
  <img src="https://img.shields.io/badge/Validation-Partial%20%28BFS%20OutOfTolerance%29-D97706?style=flat-square" alt="Validation Partial" />
</p>

# OK (`ok-cfd`) — `v1.2.0` (Student Edition)

Designed and engineered by **Osameh Karimi** (Mechanical Engineering Student, University of Zabol).
[Repository](https://github.com/Osameh2002/ok-cfd) · [Releases (`v1.2.0`)](https://github.com/Osameh2002/ok-cfd/releases/tag/v1.2.0) · [Documentation](https://github.com/Osameh2002/ok-cfd/tree/master/docs) · [Issues](https://github.com/Osameh2002/ok-cfd/issues)

## Why I built this

Most mechanical and aerospace students who want to learn CFD face an annoying choice: download multi-gigabyte commercial installers (often through unreliable internet or sanctions barriers), or spend weeks debugging toolchains before solving a single pipe flow. I wanted one small, honest, **~11 MB offline binary** licensed under **`MIT OR Apache-2.0`** that runs on an ordinary laptop, solves real coursework problems (*White, Incropera & DeWitt, Çengel, Anderson, Toro, Menter, Celik*), and never hides what failed to converge or fell outside experimental tolerance.

Everything is written clean-room in Rust from public textbooks and papers—no OpenFOAM (GPL-3.0) code, no ANSYS assets, zero copyleft crates (`COPYLEFT_HITS = 0`), and no `tokio` runtime (`TOKIO_HITS = 0`). The internal Cargo/CLI version stays **`0.1.0`** to keep the frozen Phase 0 contract test intact while `release_target` is **`v1.2.0`**.

---

## Visual Showcase (`1280×720` Clean-Room Renders)

<table>
  <tr>
    <td width="50%"><img src="assets/showcase/07_euler2d_oblique_wedge.png" alt="2D Euler Oblique Shock Wedge vs Exact theta-beta-M" width="100%"/></td>
    <td width="50%"><img src="assets/showcase/09_heatsink_pareto_cht.png" alt="Finned Heat Sink 2D CHT and Pareto Front Al vs Cu" width="100%"/></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/showcase/02_cavity_re100_smooth_vectors.png" alt="Lid-Driven Cavity Smooth Bilinear Contour and Scaled Vectors" width="100%"/></td>
    <td width="50%"><img src="assets/showcase/10_tmr_flatplate_uplus.png" alt="Wall-Resolved NASA TMR 2DZP Flat Plate u+(log10 y+)" width="100%"/></td>
  </tr>
</table>

All 10 `1280×720` showcase images live in `assets/showcase/` and can be regenerated offline with `ok-cfd render-showcase --out-dir assets/showcase`.

---

## What it actually does

- **Flow & Thermal Solvers (`f64` conservation core):**
  - Steady laminar `SIMPLE` (`2D Planar`, `2D Axisymmetric` 1-radian wedge, and basic `3D` hexahedral domains), `Boussinesq` natural convection, and constant heat flux (`q''`) energy transport.
  - Menter (2003) `k-ω SST` turbulence (`O1`, `O2` Barth–Jespersen / Venkatakrishnan, optional `1/7` developed inlet) validated wall-resolved (`y+ < 1`) against raw NASA TMR `2DZP` data (`u+(log10 y+)` `L2_rel = 1.39%` over `334` points).
  - Transient `PISO`/`PIMPLE` (`BDF2`) including vortex shedding behind a square block in a channel.
  - Monolithic Conjugate Heat Transfer (`CHT`) with harmonic-mean interface conductivity, parametric **2D Finned Heat Sink (`1..=10` fins) + `R_th` vs `W_pump` Pareto optimizer** (First-Law `T_bulk_out` exact to `< 0.01%`), offline Materials DB (`6` SI fluids, `6` SI solids), and **Incropera Double-Pipe Heat Exchanger (`Parallel-Flow` vs `Counter-Flow`, `ok-cfd hx`)** verified to `< 0.001%` against `LMTD` & `ε-NTU`.
  - `NACA 4-Digit` smoothed `C-grid` airfoils (`ok-cfd airfoil --wall-resolved`) with wind-axis `Cl`, `Cd`, `Cm,c/4`, `Cp/Cf(x/c)`, and explicit `UNCONVERGED / NOT FOR DESIGN` guards on any non-convergent point.
  - 1D, Quasi-1D & **2D Compressible Euler** (`Sod`, `De Laval` RK4+IRS, **Oblique Shock Wedge `θ-β-M`**, **3-Region Shock Reflection**, **Prandtl–Meyer Expansion Fan**, and **Supersonic Diamond Airfoil Shock-Expansion Polar** with `HLLC`/`Rusanov` + `MUSCL` + `SSP-RK2`).
  - **One-Click 3-Grid Celik (2008) / Roache `GCI` (`gci-auto`)** with Richardson extrapolation, asymptotic-range check, and offline `<svg>` convergence reports.
  - Applied Multiphysics: passive scalar / species transport (`Pe = 1, 20`, 2D channel plume), `Darcy-Forchheimer` porous media, `Taylor-Couette` `O-grid`, and `MRF` rotating frame (`force_imb = 0.59%`).
- **Hardware-Calibrated `ComputeGovernor`, Mixed-Precision `FP32-AMG / FP64-Outer`, `RCM` vs `Morton` & `ok-cfd bench`:**
  - Replaces static cell thresholds with a cached micro-benchmark (`ok-cfd-workspace/hw_profile.json`), real physical VRAM detection (preserving ~1 GB OS margin), live `iter/s` + `cells/s` + `ETA` telemetry, `k-ω SST` CPU `f64 AMG` policy in `Auto`, and automatic runtime GPU-to-CPU fallback.
  - Adds bandwidth-saving **`FP32` inner AMG V-cycle (`u32` indices) + `FP64` outer PCG** (zero inner heap allocations, exact `f64` residuals) and **`RCM` vs `Morton Z-order`** cell reordering plus binary zlib-compressed `.vtu`/snapshot I/O tuned for single-channel DDR4 laptops (see **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**).
- **Redesigned Visual Identity & Fluent-Style Desktop UI (`eframe/egui` + `wgpu`):**
  - Full-canvas engineered **Quick Start** landing page, vector `OK CFD` emblem matching the desktop icon, airy 3-zone top bar, non-overlapping 2-row viewport toolbar, single unified bottom `Convergence / XY & V&V / Console` dock, and slim bottom status bar.
  - Fixed `LEFT` `Setup / Solution / Results` outline tree with subtle active rail in both `EN` and `FA`, single-pass `fa_bidi` Persian shaping, deep slate-navy `CAD Dark` & soft blueprint `Engineering Light` themes (`>= 7:1` contrast), and 38 pure-Rust vector icons.
  - True nodal-averaged **bilinear `Smooth` contour rendering**, floating rounded Colorbar & CAD HUD, 4 scientific colormaps (`Turbo`, `Viridis`, `Plasma`, `Coolwarm`), manual `min/max` lock, labeled isolines, 3 velocity vector modes (`Scaled`, `Uniform + Color`, `Log-Scaled`), pill-toggled hover charts with live **NASA TMR Raw Data** overlay, and lowercase-SI Clean-Room **PNG export**.
- **Coursework Package & Local MCP:**
  - Tamper-evident `.okproj` v1 projects (`SHA256`), 6 pre-solved labs (`examples/lab_manual/`), 4 extended labs (`examples/extended_labs/` with upgraded FA/EN HTML handbooks), CSV/VTU/PVD/HTML/PNG exports, and a pure-Rust `stdio` MCP server exposing **7 sandboxed tools** (`ok-cfd mcp`).

---

## Honest Limitations (Read Before Using for Reports)

This is an **educational / student workbench**—not certified for safety-critical or industrial multi-physics design. Known gaps stay visible:

- **BFS (`ER=1.5` & `ER=1.125`) is `OutOfTolerance`:** With `O2(Venkat)+DevIn` at `N=36`, reattachment `xr/H = 6.3376` is within `0.94%` of Driver & Seegmiller raw data (`6.2787`) and converges (`conv=true`), but `Cf L2_rel = 17.65%` and `Cp L2_rel = 35.44%` exceed our strict `10%` curve bar.
- **Ghia et al. (1982) Cavity is `PENDING_PRIMARY_SOURCE`:** No memorized numbers replace the primary paper.
- **Tier 3 OpenFOAM cross-comparison is `BLOCKED`:** OpenFOAM and WSL are not installed on the build machine.
- **GPU vs CPU AMG honesty:** On our `Quadro P600` vs 12-core Intel CPU (`docs/BENCHMARKS.md`), `f64` CPU AMG-PCG (`10–12` iterations) beats `f32` GPU Jacobi-PCG (`247–506` iterations) across `25k–250k` 2D Poisson grids; `ComputeGovernor` reports this honestly instead of faking GPU speedups.
- **`NACA 2412 k-ω SST` high-AoA:** `--wall-resolved` stabilizes `Re=500k` across `α=4°, 6°, 8°` (`conv=true`, `res_w < 5e-7`); on coarser default meshes where separation stalls convergence, every unconverged row is flagged **`UNCONVERGED / NOT FOR DESIGN`**.
- **BYOK Copilot is mock-tested only:** Verified against local `TcpListener` mock servers and local `Ollama` probe, not live paid cloud APIs.

Full raw tables and error norms live in **[docs/VALIDATION.md](docs/VALIDATION.md)**.

---

## Start in 3 Steps

1. **Extract** `ok-cfd-v1.2.0-windows-x64.zip` anywhere on disk (no installer, no admin rights, works offline with `FULL_PACKAGE_SHA256.txt` and zero `FILE_MISSING`).
2. **Double-click `ok-cfd.exe`** (or the `OK CFD` desktop shortcut). Switch between `EN` / `فارسی` and `Light` / `Dark` on the top right.
3. **Click any Quick Start card** or open **`Labs`** for the 6 pre-solved coursework labs and printable FA/EN handbooks.

### Useful CLI Commands

```powershell
# Launch GUI, headless smoke test, hardware benchmark, and 10 showcase PNGs
.\dist\current\ok-cfd.exe gui
.\dist\current\ok-cfd.exe --smoke-test
.\dist\current\ok-cfd.exe bench --out docs\BENCHMARKS.md
.\dist\current\ok-cfd.exe render-showcase --out-dir assets\showcase

# Supersonic 2D Euler (Wedge, Reflection, Prandtl-Meyer Fan, Diamond Airfoil Polar)
.\dist\current\ok-cfd.exe euler2d --preset wedge --mach 2.0 --theta 10.0 --out-dir tmp\e2d_wedge
.\dist\current\ok-cfd.exe euler2d --preset shock-reflection --mach 2.9 --theta 10.94 --out-dir tmp\e2d_refl
.\dist\current\ok-cfd.exe euler2d --preset expansion-fan --mach 2.0 --theta 10.0 --out-dir tmp\e2d_exp
.\dist\current\ok-cfd.exe euler2d --preset diamond-airfoil --mach 2.0 --tc 0.10 --polar 0,2,4 --out-dir tmp\e2d_dia

# Incropera Double-Pipe Heat Exchanger, Finned Heat Sink Pareto, One-Click GCI, Wall-Resolved Airfoil
.\dist\current\ok-cfd.exe hx --mode both --hot water_20c --cold water_20c --wall copper_pure --out-dir tmp\hx
.\dist\current\ok-cfd.exe heatsink --pareto --out-dir tmp\hs_pareto
.\dist\current\ok-cfd.exe gci-auto --case poiseuille --grids 16,24,36 --out-dir tmp\gci_pois
.\dist\current\ok-cfd.exe airfoil --naca 2412 --polar 4,6,8 --re 500000 --model sst --wall-resolved --out-dir tmp\naca

# Offline case run with power profile, Tier 2 audit, and 7-tool MCP server
.\dist\current\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --profile balanced --out tmp\channel.vtu --csv tmp\channel.csv --report-html tmp\channel_fa.html --lang fa
.\dist\current\ok-cfd.exe validate-tier2
.\dist\current\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

---

## Documentation & Academic Package

- **[docs/PROFESSOR_BRIEF_FA.md](docs/PROFESSOR_BRIEF_FA.md)** & **[docs/PROFESSOR_BRIEF_EN.md](docs/PROFESSOR_BRIEF_EN.md)** — One-page academic brief for university faculty.
- **[docs/OUTREACH_TEMPLATE_FA.md](docs/OUTREACH_TEMPLATE_FA.md)** — Ready-to-send Persian email/message draft.
- **[docs/VALIDATION.md](docs/VALIDATION.md)** — Complete Tier 1/2 V&V tables, raw error norms, and honest limitations.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Real `CPU vs GPU` linear-solver timings (`25k`, `100k`, `250k`) and `ComputeGovernor` calibration.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 9-crate workspace layout, SoA/LDU memory design, and Clean-Room UI architecture.
- **[CITATION.cff](CITATION.cff)**, **[SECURITY.md](SECURITY.md)**, **[LICENSE](LICENSE)** — Academic citation metadata (`Osameh Karimi`), RAM-only key policy, `MIT OR Apache-2.0`.

---

## خلاصهٔ فارسی (از زبان سازنده)

این پروژه را به‌عنوان دانشجوی مهندسی مکانیک دانشگاه زابل از سرِ یک نیاز واقعی در دروس مکانیک سیالات، انتقال حرارت و آیرودینامیک ساختم: دانشجویان ایرانی در شرایط تحریم و اینترنت ناپایدار نباید برای یادگیری CFD مجبور به دانلود فایل‌های چند گیگابایتی تجاری یا نسخه‌های کرک‌شده باشند. **`OK CFD v1.2.0`** یک بستهٔ حدود **۱۱ مگابایتی**، کاملاً آفلاین، بدون نیاز به نصب، دوزبانه (فارسی/انگلیسی) و با مجوز آزاد **`MIT OR Apache-2.0`** است.

در نسخهٔ **`v1.2.0`** علاوه بر حلگرهای آرام، توربولانس `k-ω SST` دیواره‌حل‌شده (`y+ < 1` مقابل داده‌های خام `NASA TMR`)، هیت‌سینک پره‌دار `2D CHT` با بهینه‌سازی پارتو، مبدل حرارتی دولوله‌ای *Incropera* (`LMTD` و `ε-NTU`)، آیرودینامیک مافوق‌صوت `2D Euler`، مطالعهٔ تک‌کلیک `GCI` و بهینه‌سازی‌های سرعت و حافظه (`FP32-AMG / FP64-Outer`، بازمرتب‌سازی `RCM` و `Morton Z-order`، فشرده‌سازی باینری `VTU` و تشخیص واقعی VRAM)، **بازطراحی عمیق رابط گرافیکی (لندینگ‌پیج تمام‌قد، لوگوی یکپارچهٔ `OK`، رفع هم‌پوشانی نوار ابزار بوم، نوار تب واحد نمودارها، پالت عمیق `CAD Dark` و `Engineering Light`، و کانتورها/نمودارهای بازطراحی‌شده)** ارائه شده است.

**شفافیت علمی:** این ابزار برای آموزش و پروژه‌های دانشگاهی ساخته شده و محدودیت‌های آن (از جمله `OutOfTolerance` در منحنی `Cf/Cp` پلهٔ پس‌رو، `PENDING_PRIMARY_SOURCE` برای `Ghia 1982`، `BLOCKED` برای `OpenFOAM Tier 3` و مقایسهٔ صادقانهٔ سرعت `CPU AMG` در برابر `GPU Jacobi-PCG`) به‌صورت کامل در **[docs/VALIDATION.md](docs/VALIDATION.md)** و **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** مستند شده‌اند.
