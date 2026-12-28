# OK (`ok-cfd`) Verification & Validation (V&V) Plan

This plan separates **`verified`** (numerical & code correctness) from **`validated`** (agreement with peer-reviewed benchmarks / physical experiments) in accordance with **ASME V&V 20** and **Celik et al. (2008)**.

A converged residual (`TerminationReason::Converged`) NEVER implies `verified` or `validated` by itself.

## 1. Status Vocabulary
Every V&V entry and run verdict must use exactly one status:
- `PASS` — quantitative acceptance criteria met on frozen tests / locked reference data.
- `PARTIAL` — subset passed; remaining criteria pending or unverified.
- `BLOCKED` — execution halted due to missing prerequisite or environment constraint.
- `UNPROVEN` — not yet executed or reference table not yet locked from primary source.
- `FAILED` — quantitative discrepancy or invariant violation detected.

## 2. Three-Tier V&V Matrix

### Tier 1 — Analytical & Code Verification (`verified`)
Purpose: Prove discrete operator consistency, boundary condition enforcement, `f64` conservation, and expected spatial convergence order ($p \approx 2$ for second-order schemes) using `ok-core::gci` ($F_s = 1.25$, $r_{21}, r_{32} \ge 1.3$).

| Case | Target Phase | Exact Reference | Acceptance Checks |
| --- | --- | --- | --- |
| 1D Steady Heat Conduction | Phase 2 | $T(x) = T_0 + (T_1 - T_0) x/L$ (+ volumetric source quadratic case) | Energy balance error $< 10^{-12}$, machine-level exactness for linear profile |
| Planar Couette Flow | Phase 2 | $u(y) = U y / H$ | Momentum residual & shear stress match exact analytical value |
| Planar Poiseuille Flow (2D) | Phase 2 | $u(y) = \frac{1}{2\mu}\left(-\frac{dp}{dx}\right) y (H - y)$ | Observed order $p \in [1.8, 2.2]$ on $r = 1.5$ triplet, mass conservation $< 10^{-12}$ |
| Manufactured Solution (MMS) | Phase 2–3 | Smooth trigonometric $\mathbf{u}, p, T$ fields | Order of accuracy matches theoretical scheme order without limiter bias |

### Tier 2 — Classic Peer-Reviewed Benchmarks (`validated`)
Purpose: Validate coupled physics against established reference solutions.

#### 2.1 De Vahl Davis (1983) — 2D Differentially Heated Square Cavity ($\mathrm{Pr} = 0.71$)
Confirmed benchmark average hot-wall Nusselt numbers ($\overline{\mathrm{Nu}}$) for Boussinesq natural convection validation (Target: Phase 3):

| Rayleigh Number ($\mathrm{Ra}$) | Reference $\overline{\mathrm{Nu}}$ (De Vahl Davis, 1983) | Reference Status |
| --- | --- | --- |
| $10^3$ | `1.118` | Confirmed (Phase 0 baseline) |
| $10^4$ | `2.243` | Confirmed (Phase 0 baseline) |
| $10^5$ | `4.519` | Confirmed (Phase 0 baseline) |
| $10^6$ | `8.800` | Confirmed (Phase 0 baseline) |

#### 2.2 Ghia, Ghia & Shin (1982) — 2D Lid-Driven Cavity
- **Status:** `PLACEHOLDER — UNPROVEN` (do NOT populate from memory).
- **Lock Requirement:** Before Phase 3 validation execution, transcribe exact centerline $u(y)$ and $v(x)$ tables for $\mathrm{Re} = 100, 400, 1000, 3200, 10000$ directly from the primary 1982 paper (*J. Comput. Phys.* 48, 387–411) and freeze the table JSON under `tests/frozen/` with `SHA256` provenance.

#### 2.3 NASA Turbulence Modeling Resource (TMR) — $k-\omega$ SST
- **Status:** `PLACEHOLDER — UNPROVEN` (do NOT populate from memory).
- **Lock Requirement:** Before Phase 4 turbulence validation, download and record exact reference profiles ($C_f$, $C_p$, velocity profiles, mesh family definitions) from the official NASA Langley TMR primary source for:
  - 2D Zero-Pressure-Gradient Flat Plate (`2DZP`)
  - 2D Backward-Facing Step (`2DBFS`) or NACA 0012 Airfoil (`2DN00`)
  with exact source URLs, retrieval dates, and `SHA256` checksums.

### Tier 3 — External Cross-Comparison (Subprocess Isolation)
- **Boundary:** OpenFOAM (GPL-3.0) is **never** linked, embedded, or copied into `ok-cfd`.
- **Method:** External validation scripts (outside the shipped binary) may optionally invoke a separately installed OpenFOAM executable via subprocess on matching SI geometries/meshes and compare exported fields ($L_2$, $L_\infty$, integral forces, wall heat transfer).
- **Independence:** Discrepancies trigger root-cause investigation against analytical theory and Tier 2 benchmarks—never blind tuning to match OpenFOAM.

## 3. Phase 0 V&V Artifacts
In Phase 0 (no physical solver yet), V&V covers:
- Strict `CaseSpec` schema contract (accept valid `poiseuille_2d.json`, reject unknown keys, non-positive/NaN/Inf fluid properties, invalid URFs).
- Deterministic `SHA256` provenance repeatability.
- Exact numerical tests of `ok-core::gci` on a synthetic second-order convergent triplet ($r = 1.5$) with known exact limit and on an oscillatory triplet returning `ConvergenceType::Unknown`.
- CLI integration test verifying `ok-cfd validate` exit codes and output.
