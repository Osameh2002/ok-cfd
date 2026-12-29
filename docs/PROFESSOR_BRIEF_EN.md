# OK CFD (`v1.2.0` — Student Edition): One-Page Academic Brief

**Author:** Osameh Karimi — Mechanical Engineering Student, University of Zabol, Iran  
**Architecture & License:** 100% Clean-Room Rust · `MIT OR Apache-2.0` (`COPYLEFT_HITS = 0`, `TOKIO_HITS = 0`) · Portable Offline Windows ZIP (~11 MB, zero installer, zero internet requirement)  
**Repository & Release:** `https://github.com/Osameh2002/ok-cfd` · `https://github.com/Osameh2002/ok-cfd/releases/tag/v1.2.0` · Standard `CITATION.cff` included

---

## 1. Motivation & Educational Role
Mechanical and aerospace students—particularly in regions with restricted software licensing or unreliable internet—often face a barrier between theoretical fluid mechanics/heat transfer and practical numerical simulation. Commercial packages require multi-gigabyte installers and licenses, while complex open-source toolchains demand substantial Linux setup before solving a first pipe flow.

**`OK CFD v1.2.0`** delivers a single self-contained, bilingual (English / Persian) desktop & CLI workbench built clean-room from public textbooks (*White, Incropera & DeWitt, Çengel, Anderson, Toro, Menter, Celik 2008*). It pairs a redesigned desktop interface and double-precision (`f64`) conservation core with mixed-precision `FP32-AMG / FP64-Outer` preconditioning, `RCM` vs `Morton` reordering, a hardware-calibrated `ComputeGovernor` (`Eco`/`Balanced`/`Performance`), automated 3-grid `GCI` studies, and strict scientific transparency: unconverged or out-of-tolerance results are flagged openly rather than hidden.

---

## 2. Verified Engineering & Physics Capabilities (`v1.0.0` Release Binary)

| Coursework Domain | Benchmark & Reference | Measured `v1.0.0` Result | Honest Status |
| --- | --- | --- | --- |
| Internal Flow & Convection | 2D Poiseuille & Axisymmetric Pipe (*White / Incropera*) | `f_dev` err `0.17%`, `Nu_D = 4.370` vs `48/11` (`0.14%`), `GCI_fine = 0.08%–0.19%` | `Verified` |
| Natural Convection | De Vahl Davis Square Cavity (`Ra = 10³..10⁶`) | `Nu_hot` within `0.03%..0.95%` across all 4 decades of `Ra` | `SecondaryLitRange` |
| Wall-Resolved Turbulence | NASA TMR `2DZP` Flat Plate (`y+_1 = 0.19–0.29`, `Re_unit=5e6`) | Full sublayer-to-log-law `u+(log10 y+)` over 334 pts: `L2_rel = 1.39%`; `Cf` err `0.93%` vs FUN3D | `CodeToCodeParity` |
| Conjugate Heat Transfer | 2D Finned Heat Sink (`Al 6061` vs `Copper`) + Pareto Front | `e_imb = 4.07e-14`, `flux_jump = 3.5e-13`, exact First-Law `T_bulk_out` match, `R_th` vs `W_pump` front | `Verified` |
| Heat Exchangers | Incropera Double-Pipe HX (Parallel vs Counter-Flow) | `ε_counter = 0.4962 > ε_parallel = 0.4549` (`+9.1%`), `< 0.001%` vs exact `LMTD`/`ε-NTU`, `e_imb = 1.1e-13` | `AnalyticalHeatExchanger` |
| Supersonic Gas Dynamics | 2D Euler: Wedge `θ-β-M`, 3-Region Reflection, Prandtl–Meyer Fan, Diamond Airfoil | Wedge `β` `0.033%`; Reflection `p3/p1` `0.077%`; Prandtl–Meyer `M2` `0.32%`; Diamond `Cl` `0.13%`, `Cd_wave` `0.56%` | `AnalyticalEuler` |
| Subsonic Aerodynamics | `NACA 2412` Smoothed `C-grid` (`Re=5e5`, `k-ω SST`) | `--wall-resolved` converges at `α=4°, 6°, 8°` (`conv=true`, `res_w < 5e-7`); explicit `UNCONVERGED` flags otherwise | `SecondaryTheory` |
| Multiphysics & GCI | Darcy–Forchheimer, Species (`Pe=20`), Taylor–Couette, `MRF`, One-Click `gci-auto` | Darcy `1.5e-13`, `MRF` `p(r)` `0.069%` (`force_imb=0.59%`), Celik (2008) 3-grid HTML/SVG reports | `Verified` |

---

## 3. Explicit Honest Limitations
- **Backward-Facing Step (`ER = 1.125`):** Reattachment `xr/H = 6.338` is within `0.94%` of Driver & Seegmiller raw data (`6.279`), but surface `Cf` (`17.65%`) and `Cp` (`35.44%`) `L2_rel` errors exceed our `10%` curve threshold and remain honestly marked **`OutOfTolerance`**.
- **Ghia et al. (1982) Cavity:** Marked **`PENDING_PRIMARY_SOURCE`**; no memorized numbers are substituted for the primary paper.
- **Tier 3 OpenFOAM Cross-Check:** Marked **`BLOCKED`** (OpenFOAM/WSL unavailable on the build host).
- **Optional BYOK Copilot:** Verified via local `TcpListener` mock servers and local `Ollama` probe only; zero mandatory cloud connectivity.
- **Scope:** Designed for university coursework and learning, not certified for safety-critical or industrial design.

---

## 4. Integrity Verification & Teaching Package
The release ZIP bundles `ok-cfd.exe`, 6 pre-solved foundational labs (`examples/lab_manual/`), 4 extended labs (`examples/extended_labs/`), locked NASA TMR raw validation files (`validation/datasets/raw/`), 10 clean `1280×720` showcase renders (`assets/showcase/`), `docs/VALIDATION.md`, `docs/BENCHMARKS.md`, and **`FULL_PACKAGE_SHA256.txt`** for cryptographic verification of every single packaged file.

**Osameh Karimi** — Mechanical Engineering Student, University of Zabol
