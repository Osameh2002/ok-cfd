# OK (`ok-cfd`) Verification & Validation Record (`v1.0.0-rc9`)

This document preserves the complete numerical verification, code-to-code parity, and experimental validation tables moved out of `README.md` so the front page stays short while zero numbers or citations are lost.

Status rules follow **ASME V&V 20** and **Celik et al. (2008)** (see [VV_PLAN.md](VV_PLAN.md)):
- **`Verified`** (analytical/manufactured/mesh/conservation checks) is strictly separate from **`Validated`** (agreement with peer-reviewed lab experiments).
- **`CodeToCodeParity`** (agreement against another CFD code such as NASA TMR `FUN3D`) is NOT experimental validation.
- Tolerances are never loosened to manufacture a pass.

---

## 1. Honest Open Gaps & Pending/Blocked Items

| Item | Status | Exact Detail |
| --- | --- | --- |
| Backward-Facing Step `ER=1.5` & `ER=1.125` (`Cf`/`Cp` vs NASA TMR raw exp) | **`OutOfTolerance`** | Strict `10%` curve threshold is kept unchanged. `O2(Venkat)+DevIn N=36` converges (`conv=true`, `xr/H=6.3376`, `err=0.94%`), but `Cf L2_rel=17.65%` and `Cp L2_rel=35.44%`. |
| Lid-Driven Cavity (Ghia, Ghia & Shin 1982) | **`PENDING_PRIMARY_SOURCE`** | Paywalled JCP 1982 paper; zero memorized tables fabricated. |
| Tier 3 External OpenFOAM Cross-Check | **`BLOCKED`** | OpenFOAM not found in `PATH` and WSL not installed on build host. |
| `NACA 2412 k-ω SST`, `α=4°`, `Re=100,000` | `conv=false` (`res_w=0.2500`) | Forces settle to 5 digits (`Cl=0.56652`, `Cd=0.03293`), `res_u~1e-11`, `res_v~1e-10`, `res_p~1e-7`, `res_k=2.258e-4`, while `res_w` locks at exact algebraic plateau `urf_turb / (2 - urf_turb) = 0.4/1.6 = 0.2500` in **farfield/outlet corner cells `3263`/`3262` (`wall=false`)**, NOT wall cells (Section 4.3). |
| `C-grid` 4-pass smoothing skewness trade-off | Trade-off noted | Non-orthogonality drops `67.13°–76.04° → 37.69°–39.92°` (`44–48%`), while `max_sk` rises `0.3742–0.3882 → 0.4727–0.5822` (still below `0.7` warning threshold; `gauss=8.88e-16`). |
| `De Laval` `nozzle-subsonic` (`pb/p0=0.97`, `N=120`) | `conv=false` (slow damping) | Reaches `m_dot` error `0.223%`, `M L2_rel=0.286%`, `p L2_rel=0.071%` at `40000` steps without hitting residual target due to slow acoustic damping. |
| `De Laval` `nozzle-shock` energy residual (`N=200→400`, CLI) | `E=1.44e-3` (`2.16e-3` @ `400`) | `N=200` converges (`7400` steps, `m_dot err=0.002%`, `xs=2.6250`, `M L1=0.060%`, `mass=6.29e-6`). At `N=400`, `p02/p01` improves (`0.72151 → 0.72344` vs `0.72514`) and `u/p/M L1` shrink, but explicit `SSP-RK2` hits `40000` steps (`conv=false`, `mass=1.26e-3`, `E=2.16e-3`). |
| `BYOK Copilot` cloud API providers | **Mock-tested only** | Tested strictly against local `TcpListener` mock servers (string/object tool arguments, keyless Ollama, HTTP `401`/`404`/`429`/`500` secret redaction), not live paid cloud endpoints. |
| `Channel+Block Re=100` Strouhal blockage | `SecondaryLitRange` | Self-sustained (`decay_ratio=1.020`, `cycles=6`), `St=0.1613` sits slightly above open-domain range `0.14–0.16` due to channel blockage `D/H = 1/8 = 12.5%`. |

---

## 2. Tier 1 — Analytical, Parametric, Axisymmetric & Infrastructure Verification

| Geometry / Benchmark | Cells / Quality (`non_orth` / `skew` / `gauss`) | Result | Status |
| --- | --- | --- | --- |
| Poiseuille 2D / Couette 2D / 3D Square Duct / 45° Skewed Channel | Structured & 45° skewed | Exact analytical agreement (`< 1%` `L2`, `mass_imb < 1e-6`) | `PASS` (`Verified`) |
| Darcy `f` vs `96 / Re_Dh` (Laminar 2D Plates, `Re_Dh = 20.00`, `50×20`) | `1000` orthogonal | `dP_full=58.7429`, `f_full=4.6994` (`err=2.10%`); `f_dev=4.7762` vs `4.8000` (`err=0.50%`) | `PASS` (`Verified`) |
| Constant Heat Flux `q''=50 W/m²` (2 heated plates, `50×20`) | `1000` orthogonal | `Nu_sim=8.2509` vs `140/17=8.2353` (`err=0.19%`) | `PASS` (`Verified`) |
| `2D Axisymmetric` Quiescent Patch Test (`p0=101,325 Pa`) | `1-radian` wedge | `iters=10`, `max |u|=0.000e0`; negative `r<0` rejected | `PASS` (`Verified`) |
| `2D Axisymmetric` Hagen-Poiseuille Pipe (`Re_D=20.00`, `60×24`) | `1440` (`1-rad` wedge) | `iters=605`, `mass=3.19e-14`, `u(r) L2_rel=0.121%`, `u_max/U_mean=1.9966` (vs `2.000`), `f_dev=3.1944` vs `64/Re_D=3.2000` (`err=0.17%`) | `PASS` (`Verified`) |
| `2D Axisymmetric` Heated Pipe `q''=50 W/m²` (`Re_D=20.00`) | `1440` (`1-rad` wedge) | `Nu_dev=4.3697` vs `48/11=4.3636` (`err=0.14%`) | `PASS` (`Verified`) |
| `2D Axisymmetric` CD Nozzle (`∫ ρ u_x · 2πr dr` conservation) | `512` (`32×16`) | `iters=167`, `outlet_backflow_faces=1`, `m_in=m_out=3.141593e-2`, `mass_err=3.976e-15` (`solver_mass_imb=3.989e-15`) | `PASS` (`Verified`) |
| Custom BC Editor on `poiseuille_2d_medium.msh` | Gmsh v4.1 2D | `iters=131`, `mass=2.78e-16`, `max_u=0.01488` | `PASS` |
| `Nozzle / Diffuser` (smooth) | `512` (`6.29°` / `4.72e-3` / `6.94e-18`) | `53 iters`, `conv=true`, `mass=1.64e-11`, `res_p=6.56e-6` | `PASS` |
| `Converging-Diverging Nozzle` (`cd_nozzle`) | `512` (`17.02°` / `2.59e-2` / `3.47e-18`) | `58 iters`, `conv=true`, `mass=9.93e-13`, `res_p=7.34e-7`, `dP=2.7446` | `PASS` |
| `90° Elbow / Bend` (`elbow_90`, in-plane 2D AR fix) | `480` (`1.45°` / `2.36e-2` / `1.73e-18`, `max_ar=2.9117`, `mean_ar=2.4488`) | `57 iters`, `conv=true`, `mass=7.21e-13`, `res_p=9.51e-7`, `dP=4.8770` | `PASS` |
| `Channel + Rectangular Block` (`channel_block`) | `702` (`0.00°` / `3.16e-14` / `1.73e-18`) | `53 iters`, `conv=true`, `mass=1.97e-11`, `res_p=9.39e-6` | `PASS` |
| `Parametric BFS ER=1.125` | `1872` (`0.00°` / `3.28e-13` / `1.11e-16`) | Topology & Gauss closure verified | `PASS` |
| Lid-Driven Cavity `Re=100` (`24/36/54`, `--dim 2d`) | GCI triplet | `r21=1.5000`, `p=2.2787`, `GCI_fine=1.0288%` | `PASS` (`Verified`) / `PENDING_PRIMARY_SOURCE` |
| Zero-Heap-Allocation Proofs (`--release`) | `PCG`, `BiCGSTAB`, `SIMPLE`, `AMG` | `PCG_ALLOCS=0`, `BICGSTAB_ALLOCS=0`, `SIMPLE_STEP_ALLOCS=0`, `AMG_PCG_ALLOCS=0` | `PASS` |
| `GPU-Resident` (`Quadro P600`, Vulkan) | `100K` / `250K` / `BiCGSTAB` | `rel_res_f64 = 7.884e-13` / `7.245e-13` / `1.814e-13` | `PASS` (hardware verified) |

---

## 3. Tier 2 — Classic Benchmarks (`validate-tier2`)

### 3.1 De Vahl Davis (`Pr = 0.71`, `--dvd-profile benchmark`, `SECONDARY_BENCHMARK`)

| `Ra` | Mesh Type | `N` | `iters` | `mass` | `Nu_sim` | `Nu_ref` | Error | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1e3` | `uniform` | `32` | `478` | `2.44e-10` | `1.1190` | `1.118` | `0.09%` | `Unproven (SECONDARY_BENCHMARK)` |
| `1e4` | `uniform` | `32` | `285` | `2.68e-10` | `2.2644` | `2.243` | `0.95%` | `Unproven (SECONDARY_BENCHMARK)` |
| `1e5` | `stretched(beta=1.80)` | `64` | `1664` | `2.19e-12` | `4.5203` | `4.519` | `0.03%` | `Unproven (SECONDARY_BENCHMARK)` |
| `1e6` | `stretched(beta=1.80)` | `64` | `1310` | `6.28e-12` | `8.8275` | `8.800` | `0.31%` | `Unproven (SECONDARY_BENCHMARK)` |

### 3.2 Turbulent Flat Plate `k-ω SST` (`Re_unit = 5e6`, `L = 2.0`, `64×32` stretched — `CodeToCodeParity`)

| Comparison Curve / Point | `n_points` | Station / Range | `RMSE` (`L2`) | `L2_rel` / Scalar Err | `L_inf` | Status |
| --- | --- | --- | --- | ---: | ---: | --- |
| `Cf` point vs NASA TMR `FUN3D` (`N=208896`) | — | `x_sim=0.984375` (`Re_x_mismatch=1.47%`) | `Cf_sim=0.002645` vs `0.002717` | `2.67%` | — | `CodeToCodeParity` |
| `Cf(x)` curve vs TMR `FUN3D SST/SST-V` | `399` | `x=[0.051, 1.979]` | `5.3964e-5` | `1.71%` | `2.1448e-4` | `CodeToCodeParity` |
| `Cf(x)` curve vs TMR `White 6-112a` | `985` | `x=[0.016, 1.984]` | `1.9835e-4` | `6.66%` | `1.1158e-3` | `CodeToCodeParity/Theory` |
| `U+(log10 y+)` curve vs TMR `SST/SST-V` (`x=0.97008`) | `229` | `log10(y+)=[1.60, 4.62]` | `0.8288` | `3.58%` | `1.0245` | `CodeToCodeParity` |

### 3.3 Backward-Facing Step `k-ω SST` (`Re_H = 36000`, Driver & Seegmiller 1985 raw `cf.exp.dat`: `x_r/H = 6.2787`)

Strict `10%` curve threshold is unchanged. Switching from non-differentiable `Barth-Jespersen` (`conv=false`) to smooth `Venkatakrishnan { k: 1.0 }` gives genuine convergence (`conv=true`, `tol_eff=1.0e-5`). All rows remain honestly **`OutOfTolerance`**.

| Geometry, Scheme & Inlet | `cells` | `iters` / `conv` / `mass` | `res_v` / `res_p` / `res_k` / `res_ω` | `y+` | `xr/H_sim` (`vs 6.2787`) | `Cf(x/H)` RMSE / `L2_rel` / `L_inf` | `Cp(x/H)` RMSE / `L2_rel` / `L_inf` | Verdict |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `ER=1.5` `O1` uniform (`N=18`, `n=12/18`) | `2106` | `741` / `true` / `8.31e-11` | `5.98e-6` / `9.92e-6` / — | `[2.95, 73.66]` | `5.6925` (`err=9.34%`) | `6.1384e-4` / `57.45%` / `1.3248e-3` | `1.5459e-1` / `103.09%` / `2.1331e-1` | `OutOfTolerance` |
| `ER=1.5` `O2(BJ)` uniform (`N=27`, `n=12/18`) | `4725` | `1432` / `true` / `3.75e-10` | `9.18e-6` / `9.97e-6` / — | `[1.40, 36.56]` | `6.8819` (`err=9.61%`) | `5.5016e-4` / `51.49%` / `1.1291e-3` | `1.1746e-1` / `78.33%` / `2.0696e-1` | `OutOfTolerance` |
| `ER=1.125` `O1` uniform (`N=18`, `n=20/33`) | `4212` | `533` / `true` / `1.76e-10` | `4.85e-6` / `9.83e-6` / `8.99e-6` / `7.11e-7` | `[4.22, 155.59]` | `3.9700` (`err=36.77%`) | `1.1912e-3` / `67.65%` / `2.3679e-3` | `9.4581e-2` / `88.44%` / `2.3708e-1` | `OutOfTolerance` |
| `ER=1.125` `O2(BJ)` uniform (`N=24`, `n=20/33`) | `7488` | `1008` / `true` / `2.60e-10` | `5.33e-6` / `9.92e-6` / `5.82e-6` / `4.04e-7` | `[1.51, 80.13]` | `5.1488` (`err=18.00%`) | `9.7668e-4` / `55.46%` / `2.1387e-3` | `6.7726e-2` / `63.33%` / `1.3288e-1` | `OutOfTolerance` |
| `ER=1.125` `O2(BJ)+DevIn` `1/7` (`N=24`, stalled) | `7488` | `3000` / `false` / `4.80e-12` | `1.27e-4` / `1.27e-3` / `5.25e-8` / `3.51e-8` | `[0.83, 57.62]` | `6.0052` (`err=4.35%`) | `3.4013e-4` / `19.32%` / `8.7580e-4` | `4.1249e-2` / `38.57%` / `7.8075e-2` | `OutOfTolerance` |
| `ER=1.125` `O2(Venkat)+DevIn` `1/7` (`N=24`) | `7488` | `1109` / `true` / `5.14e-13` | `9.96e-6` / `3.44e-6` / `4.64e-6` / `1.60e-6` | `[0.33, 56.66]` | `6.0480` (`err=3.67%`) | `3.6073e-4` / `20.49%` / `8.4810e-4` | `4.1931e-2` / `39.21%` / `7.8515e-2` | `OutOfTolerance` |
| `ER=1.125` `O2(Venkat)+DevIn` `1/7` (`N=36`) | `16848` | `2003` / `true` / `9.80e-11` | `9.98e-6` / `4.34e-6` / `7.08e-6` / `2.32e-6` | `[0.36, 31.76]` | `6.3376` (`err=0.94%`) | `3.1076e-4` / `17.65%` / `7.1846e-4` | `3.7904e-2` / `35.44%` / `6.4052e-2` | `OutOfTolerance` |

### 3.4 Transient Vortex Shedding (`Channel+Block`, Square Cylinder `Re=100`, `PIMPLE/BDF2`)

- Mesh `88×48` (`4194` cells), `CentralDeferred(1.0)`, `dt=0.08 s`, `1000` steps (`t_end=80.00 s`), `n_outer=5`, kick `v=0.15` for `2.0 s`.
- Measured: `max_cfl=0.970`, `mass=2.20e-6`, `Cd_mean=1.8230`, `Cl_amp=0.1985`, `St=0.1613` (`T=6.2013 s`, `f=0.1613 Hz`), `cycles=6`, `decay_ratio=1.020` (`>=0.85` self-sustained).
- Unconfined literature range at `Re=100`: `Cd ~ 1.4–2.1`, `St ~ 0.14–0.16` (blockage `D/H=12.5%` shifts `St` slightly upward). Legacy Phase 14 (`48×24`, `CentralDeferred(0.85)`, `dt=0.20 s`) damped to `Cl_amp=0.0045`, `St=0.1241`.

---

## 4. `NACA 4-Digit` `C-grid` Airfoil & `k-ω SST` Residual Audit (`SecondaryTheory`)

### 4.1 Laminar `Re = 500` (`36×20×14` `C-grid`, anti-symmetry error `0.001%` `Cl`, `0.000%` `Cd`, `dCl/dα=3.1914 rad⁻¹` vs `2π=6.2832`)

| Airfoil | `α [deg]` | `iters` / `conv` / `mass` | `Cl` | `Cd` (`Cd_p` / `Cd_v`) | `Cm,c/4` | `L/D` |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| `NACA 0012` | `0.0°` | `329` / `true` / `2.88e-13` | `0.00000` | `0.20717` (`0.07019` / `0.13698`) | `0.00000` | `0.000` |
| `NACA 0012` | `+4.0°` | `355` / `true` / `8.28e-14` | `+0.23090` | `0.21957` (`0.08583` / `0.13375`) | `-0.00273` | `+1.052` |
| `NACA 0012` | `-4.0°` | `352` / `true` / `5.34e-14` | `-0.23091` | `0.21957` (`0.08583` / `0.13375`) | `+0.00273` | `-1.052` |
| `NACA 2412` | `0.0°` | `333` / `true` / `8.12e-14` | `+0.06217` | `0.21003` (`0.07344` / `0.13659`) | `-0.02379` | `+0.296` |

### 4.2 Smoothed `C-grid` Quality Trade-Off (4-pass unit-normal smoothing, `gauss = 8.88e-16`)

- `NACA 0012`: `max_no` `67.13° → 37.69°`, `max_sk` `→ 0.4727`, `max_ar = 124.70`
- `NACA 2412`: `max_no` `71.52° → 38.83°`, `max_sk` `→ 0.4871`, `max_ar = 124.70`
- `NACA 4412`: `max_no` `76.04° → 39.92°`, `max_sk` `→ 0.5822`, `max_ar = 124.70`
- Pre-smoothing `max_sk` ranged `0.3742–0.3882`; post-smoothing stays below the `0.7` warning threshold.

### 4.3 `NACA 2412 k-ω SST` (`Re = 100,000`, raw uncensored audit)

| Case | Cells / `max_no` / `max_sk` | `iters` / `conv` / `mass` | `y+` | `Cl` | `Cd` (`Cd_p` / `Cd_v`) | `Cm,c/4` | `L/D` |
| --- | --- | --- | --- | ---: | --- | ---: | ---: |
| `α = 0°` | `2464` / `33.80°` / `0.4056` | `617` / `true` / `3.42e-12` | `[24.70, 53.44]` | `+0.23684` | `0.02776` (`0.02152` / `0.00624`) | `-0.05255` | `8.531` |
| `α = 4°` | `3264` / `33.78°` / `0.4519` | `1200` / `false` / `4.95e-15` | `[9.63, 53.00]` | `+0.56652` | `0.03293` (`0.02587` / `0.00706`) | `-0.03834` | `17.204` |

Residual breakdown for `α = 4°` (`AIRFOIL_RES`):
- `1200` iters: `res_u=4.362e-11`, `res_v=3.313e-10`, `res_p=1.377e-7`, `res_k=2.258e-4`, `res_w=2.500e-1`
- `2000` iters: `res_u=1.977e-11`, `res_v=2.799e-10`, `res_p=1.737e-7`, `res_k=2.085e-4`, `res_w=2.500e-1`
- `3000` iters: `res_u=5.145e-11`, `res_v=7.608e-10`, `res_p=5.909e-7`, `res_k=3.881e-2`, `res_w=2.500e-1`

**Root cause (Phase 24 empirical diagnosis, correcting Phase 22/23 hypothesis):**
Running `OK_DIAG_W` on `iter = 1198..1200` disproved the earlier wall-cell `ω` row-override hypothesis:
- Worst residual cells are **`cell=3263` (`wall=false`, `x=11.5589, y=9.1355`)** and **`cell=3262` (`wall=false`, `x=9.0214, y=9.1355`)** at the **farfield/outlet outer corner** of the `C-grid`, where `k = K_MIN = 1.0000e-15`.
- `w_prev` at `cell=3263` decays cleanly as `2.110650e5 → 1.266396e5 → 7.598431e4` (exact ratio `0.600000 = 1 - urf_turb`, `airfoil_cmd.rs:146` sets `urf_turb = 0.4`).
- At `turbulence_sst.rs:922` (`diag += beta * rho * w_prev * vol`) + `turbulence_sst.rs:924` (`apply_implicit_relaxation(&w_prev, urf_turb, None)`) + `ok-linalg/src/lib.rs:140-156` (`fvm_scaled_residual`), when quadratic destruction `a_P` dominates `rhs ≈ 0`, Patankar relaxation produces the exact algebraic plateau `|r|/ref = urf_turb / (2 - urf_turb) = 0.4 / 1.6 = 0.250000` (`2.499977e-1 → 2.499962e-1 → 2.499935e-1`).
- Default `turbulence_sst.rs` is preserved untouched to avoid regressing frozen `phase4`/`phase16`/`phase20`/`phase21` and `BFS`.

---

## 5. Monolithic Conjugate Heat Transfer (`CHT`) & Offline Materials DB

Materials DB (`SecondaryReference` — *Incropera / Çengel*):
- 6 SI Fluids: `water_20c`, `air_300k`, `air_100c`, `engine_oil_40c`, `ethylene_glycol_20c`, `water_glycol_50_50_20c`
- 6 SI Solids: `aluminum_6061` (`k ≈ 167`), `copper_pure` (`401`), `carbon_steel` (`52`), `stainless_304` (`15`), `glass_soda_lime` (`1.05`), `polyurethane_foam` (`0.026`)

| CHT Preset | Materials | `Q_in [W]` | `Q_out / Q_exact [W]` | `T_int [K]` | `dT_solid [K]` | `R_err` / `e_imb` | `flux_jump` | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `composite-wall` | `steel` + `foam` | `51.97401` | `51.97401` | `399.9500` | `0.0500` | `R_err=4.79e-9%` / `4.72e-11` | `2.52e-12` | `PASS` |
| `cylindrical-pipe` (`Axi`) | `steel` + `foam` | `28.77700` | `28.77700` | `379.9839` | `0.0161` | `R_err=1.48e-8%` / `1.47e-10` | `6.16e-12` | `PASS` |
| `channel-slab` | `water_20c` + `aluminum_6061` | `5646.3856` | `5646.3856` | `358.309` | `1.691` | `e_imb=6.68e-12` (`Nu=32.389`) | `9.20e-13` | `PASS` |
| `channel-slab` | `water_20c` + `polyurethane_foam` | `31.0367` | `31.0367` | `300.311` | `59.689` | `e_imb=1.28e-12` (`Nu=33.328`) | `4.15e-13` | `PASS` |

---

## 6. Compressible Euler Gas Dynamics (`AnalyticalEuler`)

### 6.1 1D `Sod Shock Tube` (`t_end = 0.20`, `γ = 1.4`, vs Exact Riemann Solver)

| Scheme | `N` | `steps` | `ρ L1_rel` | `u L1_rel` | `p L1_rel` | `M L1_rel` | `(mass, mom, E)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Rusanov + O1` | `200` | — | `2.9858%` | `5.8394%` | `2.6173%` | `8.2731%` | `(1.18e-15, 4.16e-16, 3.39e-15)` |
| `HLLC + MUSCL` | `100` | `96` | `0.9572%` | `2.4515%` | `0.7681%` | `3.0103%` | `(1.38e-15, 1.39e-16, 1.61e-15)` |
| `HLLC + MUSCL` | `200` | `194` | `0.5115%` | `1.2413%` | `0.3835%` | `1.6025%` | `(9.87e-16, 6.94e-16, 3.07e-15)` |
| `HLLC + MUSCL` | `400` | `390` | `0.2849%` | `0.6461%` | `0.1945%` | `0.8709%` | `(1.20e-14, 6.94e-16, 1.07e-14)` |

### 6.2 Quasi-1D `De Laval` Nozzle (`A(x) = 1.0 + 1.2·((x−1.5)/1.5)²`, `L = 3.0 m`, quiescent `max |u| = 8.599e-14`)

| Regime | `N` | `steps` / `conv` | `m_dot` (vs exact) | `x_s` (vs exact) | `p02/p01` (vs RH) | `M` / `p` Error |
| --- | ---: | --- | --- | --- | --- | --- |
| `nozzle-subsonic` (`pb/p0=0.97`) | `120` | `40000` / `false` | `182.6433` vs `183.0523` (`0.223%`) | — | — | `L2: 0.286% / 0.071%` |
| `nozzle-supersonic` | `120` | `2400` / `true` | `235.3459` vs `236.4239` (`0.456%`) | — | — | `L2: 0.072% / 0.059%` |
| `nozzle-shock` (`pb/p0=0.65`) | `160` | `6400` / `true` | `236.4154` vs `236.4239` (`0.004%`) | `2.6250` vs `2.6248` | `0.72061` vs `0.72514` | `L2: 0.595% / 0.125%` |
| `nozzle-shock` CLI (`pb/p0=0.65`) | `200` | `7400` / `true` | `236.4185` vs `236.4239` (`0.002%`) | `2.6250` vs `2.6248` | `0.72151` vs `0.72514` | `L1: ρ=0.016%, u=0.037%, p=0.019%, M=0.060%` (`mass=6.29e-6, mom=0.00e0, E=1.44e-3`) |
| `nozzle-shock` CLI (`pb/p0=0.65`) | `400` | `40000` / `false` | `236.5720` vs `236.4239` (`0.063%`) | `2.6250` vs `2.6248` | `0.72344` vs `0.72514` | `L1: ρ=0.036%, u=0.024%, p=0.011%, M=0.048%` (`mass=1.26e-3, mom=0.00e0, E=2.16e-3`) |

Note on `energy_cons_err` (Phase 24 audit): `compressible.rs:1244-1246` defines `E = |T0_out - T0_in| / T0_in` (stagnation temperature drift across the shock cell and area source term, not integral flux error). On `N=200 → 400`, `p02/p01` moves closer to the Rankine-Hugoniot value (`0.72151 → 0.72344` vs `0.72514`) and `u/p/M L1` shrink, while explicit local-time-stepping `SSP-RK2` reaches `max_steps=40000` before slow acoustic waves fully damp (same mechanism on `nozzle-subsonic N=120`: `rho_L1=0.038%, u_L1=0.265%, p_L1=0.054%, M_L1=0.274%, mass=3.04e-6, E=1.52e-3`). `compressible.rs` was kept untouched in Phase 24 (`phase22` remains `SKIPPED_UNCHANGED`).

---

## 7. Applied Multiphysics (`AnalyticalMultiphysics`, Phase 24)

| Preset | Mesh / Regime | Key Accuracy Metrics | Conservation / Balance | Bounded / Status |
| --- | --- | --- | --- | --- |
| `species-1d` (`Pe = 1.0`) | `N = 64`, Power-Law FVM | `L2_rel = 0.000%` | `cons = 1.83e-15` | `bounded = true` (`PASS`) |
| `species-1d` (`Pe = 20.0`) | `N = 64` (coarse `16` also bounded) | `L2_rel = 0.086%`, `Linf = 4.435e-4` | `cons = 6.05e-17` | `bounded = true` (`PASS`) |
| `species-2d` (channel plume) | `24×14` (`336` cells, `D = 1e-3`) | `conv = true` | `mass_err = 1.273e-12` (`< 1e-6`) | `bounded = true` (`PASS`) |
| `porous-darcy` (`C_F = 0.00`) | `K = 1.0e-6 m²`, `U = 0.002..0.1 m/s` | `max_rel_err = 9.095e-13` | Invalid `K<=0` / `C_F<0` rejected | `PASS` (`< 0.5%`) |
| `porous-darcy` (`C_F = 0.55`) | `K = 1.0e-6 m²`, Forchheimer regime | `max_rel_err = 1.501e-13`, `Linf = 5.002e-11` | Implicit positive diagonal | `PASS` (`< 0.5%`) |
| `porous-channel` (baffle) | `30×16`, `K = 1e-4`, `C_F = 0.55` | `dP_porous = 15.067` vs `dP_clear = 3.342 Pa` | `u_porous = 0.348 < u_open = 2.058 m/s` | Flow diversion `PASS` |
| `taylor-couette` (`O-grid`) | `16×48` (`768` cells, `ω = 2.0 rad/s`) | `v_theta L2_rel = 1.01%`, `Linf = 6.954e-4` | `torque_imb = 2.72%` | `conv = true` (`PASS`) |
| `mrf-solid-body` (`O-grid`) | `16×48` (`768` cells, `ω = 5.0 rad/s`) | `p(r) L2_rel = 0.069%` | `force_imb = 3.164e-2` | `conv = true` (`PASS`) |

MRF fix note (Phase 24): in `solve_mrf_solid_body`, boundary Neumann condition `grad(p)·S_f = S_MRF·S_f` cancels identically between LHS and RHS in the finite-volume Gauss divergence form. Removing the redundant boundary `-flux_s` subtraction enforced global compatibility `sum(rhs) == 0` and dropped `p(r) L2_rel` from `2657.838%` to `0.069%`.

---

## 8. Six Bundled Offline Coursework Labs (`examples/lab_manual/`)

- **Lab 01 (`Poiseuille 2D`, `50×20`):** `iters=103`, `mass=8.33e-16`, `u_max/U=1.4926`, `f_dev=4.7761` vs `96/Re_Dh=4.8000` (`err=0.50%`).
- **Lab 02 (`Axisymmetric Pipe`, `60×24`):** `iters=605`, `mass=3.19e-14`, `u_max/U=1.9966`, `f_dev=3.1944` vs `64/Re_D=3.2000` (`err=0.17%`), `Nu_dev=4.3697` vs `48/11=4.3636` (`err=0.14%`).
- **Lab 03 (`De Vahl Davis`, `Ra=1e3..1e6`):** `Nu=1.1190 / 2.2644 / 4.5203 / 8.8275` (`0.09% / 0.95% / 0.03% / 0.31%`).
- **Lab 04 (Internal `ΔP` & `K_L,total = ΔP/(0.5·ρ·U²)` at `Re_Dh=20`):** `Diffuser` `ΔP=1.3240`, `K_L,total=2.6481`; `90° Elbow` `ΔP=9.8960`, `K_L,total=19.7921` (`f·L_tot/D_h ≈ 19.54` friction + `~0.25` bend); `CD Nozzle` `ΔP=5.5618`, `K_L,total=11.1236`.
- **Lab 05 (`BFS ER=1.125 O2(Venkat)+DevIn`):** `N=24` `iters=1109, conv=true, xr/H=6.0480 (3.67%)`; `N=36` `iters=2003, conv=true, xr/H=6.3376 (0.94%)` (`OutOfTolerance` vs `10%` `Cf`/`Cp`).
- **Lab 06 (`Channel+Block Re=100`, `88×48`):** `Cd_mean=1.8230`, `Cl_amp=0.1985`, `St=0.1613`, `cycles=6`, `decay_ratio=1.020` (`SecondaryLitRange`).

---

## 9. Phase 26 Competitive Engineering Domains & Debt Resolutions (`v1.0.0-rc9`)

### 9.1 Finned Heat Sink `2D CHT` & `R_th` vs `W_pump` Pareto Front (`heatsink.rs`)
- Body-fitted monolithic harmonic-mean 2D CHT (`24` designs: `Al 6061` vs `Copper Pure` × `n_fins={2,4,6}` × `h_fin={8,14} mm` × `U_in={0.025, 0.055} m/s` in `water_20c`, `q_base''=25 kW/m²`).
- Conservation: `e_imb = 2.55e-15 .. 3.44e-13` (`< 1e-6`), `flux_jump = 1.90e-13 .. 2.02e-11` (`< 1e-10`).
- Physical ranking: Copper strictly lowers `R_th` and `T_base_max` relative to Aluminum at identical `W_pump` (e.g. `6 fins, 14 mm, 0.055 m/s`: Copper `R_th=0.012231 K/W, T_max=330.58 K` vs Aluminum `R_th=0.013441 K/W, T_max=333.60 K`); `6` non-dominated Pareto designs extracted.

### 9.2 One-Click `Celik (2008) / Roache GCI` (`gci-auto`, `16,24,36`, `r_21 = r_32 = 1.5000`)
- `poiseuille` (`f_dev`, exact `4.8000`): `p = 1.9847`, `φ_ext = 4.800057`, `GCI_fine = 0.1944%`, `GCI_coarse = 0.4355%`, `AR = 1.0019` (`PASS`).
- `pipe_axisym` (`f_dev`, exact `3.2000`): `p = 2.2091`, `φ_ext = 3.199618`, `GCI_fine = 0.0814%`, `GCI_coarse = 0.1997%`, `AR = 1.0009` (`PASS`).

### 9.3 2D Compressible Euler (`euler2d.rs`, `HLLC + MUSCL minmod`, `AnalyticalEuler`)
- **Oblique Shock Wedge (`M=2.0, θ=10°`, `100×50`):** `β=39.327°` vs `39.314°` (`0.033%`), `M_2=1.6392` vs `1.6405` (`0.081%`), `p_2/p_1=1.7067` vs `1.7066` (`0.010%`), `T_2/T_1=1.1707` vs `1.1702` (`0.047%`), `ρ_2/ρ_1=1.4579` vs `1.4584` (`0.037%`), `p_02/p_01=0.98279` vs `0.98464` (`0.188%`).
- **Oblique Shock Wedge (`M=3.0, θ=15°`, `100×50`):** `β=32.261°` vs `32.240°` (`0.065%`), `M_2=2.2541` vs `2.2549` (`0.035%`), `p_2/p_1=2.8220` vs `2.8216` (`0.015%`).
- **Regular Shock Reflection (`M=2.9, θ=10.94°`, `120×50`):** `x_imp=1.8212` vs `1.8041` (`0.952%`), `M_3=1.9452` vs `1.9424` (`0.144%`), `p_3/p_1=4.1043` vs `4.1074` (`0.077%`), `T_3/T_1=1.5266` vs `1.5285` (`0.128%`), `ρ_3/ρ_1=2.6885` vs `2.6872` (`0.051%`), `p_03/p_01=0.93359` vs `0.93026` (`0.358%`).

### 9.4 Wall-Resolved NASA TMR `2DZP` (`y+ < 1`) & Closed Scientific Debts
- **Wall-Resolved Flat Plate (`72×68, r=1.155`, `Re_unit=5e6`):** `iters=3962`, `conv=true`, `mass=1.56e-15`, `y+=[0.190, 0.294]`; `Cf=0.002743` vs FUN3D `0.002717` (`0.93%`); `Cf(x)` `L2_rel=1.72%`; full `U+(log10 y+)` over `334` points (`y+=[0.273, 42035.9]`): `RMSE=0.2743`, `L2_rel=1.39%`, `L_inf=0.4361` (`CodeToCodeParity`).
- **`NACA 2412 k-ω SST` farfield `inletOutlet` fix:** `Re=100,000, α=4°` now converges (`iters=691`, `conv=true`, `res_w=1.063e-7`, `Cl=0.56657`, `Cd=0.03293`); `Re=500,000` polar (`max_iters=2000`) converges cleanly at `α=-4°, 0°, 2°, 4°` (`conv=true`, `res_w=9.92e-9..3.16e-7`) and honestly reports trailing-edge separation (`conv=false`) at `α=6°, 8°`.
- **`De Laval` Jameson 4-Stage RK + IRS:** `nozzle-subsonic N=120` (`9500` steps, `conv=true`, `m_dot err=0.222%`), `nozzle-shock N=200` (`1800` steps, `conv=true`, `E=1.44e-3`, `p02/p01=0.72151`) and `N=400` (`3800` steps, `conv=true`, `E=7.19e-4`, `p02/p01=0.72332`, `mass=1.57e-6`).
- **`MRF Solid-Body` 2nd-order Neumann Green-Gauss gradient:** `p(r) L2_rel=0.069%`, `force_imb` reduced from `3.164e-2` to `5.892e-3` (`0.589% < 1%`).

---

## 10. Phase 27 Flagship `v1.0.0` (Student Edition) Verification Summary

### 10.1 Supersonic 2D Euler Extensions (`euler2d.rs`, `HLLC + MUSCL + SSP-RK2`, `AnalyticalEuler`)
- **Prandtl–Meyer Expansion Fan (`M=2.0, θ=10°`, `100×50`):**
  - `M_2 = 2.3773` vs exact `2.3849` (`0.320%`), `p_2/p_1 = 0.5481` vs `0.5480` (`0.023%`), `T_2/T_1 = 0.8450` vs `0.8421` (`0.340%`), `ρ_2/ρ_1 = 0.6487` vs `0.6507` (`0.315%`), `μ_2 = 24.876°` vs `24.791°` (`0.34%`), `μ_1 = 30.484°` vs `30.000°` (`1.61%`, finite MUSCL fan leading-edge width).
- **Supersonic Symmetric Diamond Airfoil (`M=2.0, t/c=0.10`, `120×60`, vs Exact 4-Region Shock-Expansion Theory):**
  - `α = 0.00°`: `Cl = 0.00000` (exact `0.00000`, `0.00%`), `Cd_wave = 0.02299` (exact `0.02320`, `0.88%`).
  - `α = 2.00°`: `Cl = 0.08222` (exact `0.08209`, `0.15%`), `Cd_wave = 0.02594` (exact `0.02614`, `0.77%`), `L/D = 3.169` (exact `3.140`).
  - `α = 4.00°`: `Cl = 0.16471` (exact `0.16450`, `0.13%`), `Cd_wave = 0.03483` (exact `0.03503`, `0.56%`), `L/D = 4.729` (exact `4.697`), upper-front `M_1u = 1.9377` (`0.037%`), `p_1u/p_1 = 1.1006` (`0.033%`).

### 10.2 Incropera Double-Pipe Concentric Heat Exchanger (`heat_exchanger.rs`, `AnalyticalHeatExchanger`)
- Coupled axisymmetric FVM with exact cylindrical wall conduction resistance `R_wall = ln(r_o/r_i)/(2π k_w L)` (`water_20c` hot/cold, `copper_pure` wall, `L = 10 m`, `m_dot_h = 0.10 kg/s`, `m_dot_c = 0.15 kg/s`, `NTU = 0.8516`):
  - **Parallel-Flow:** `T_h,out = 330.433 K`, `T_c,out = 314.712 K`, `Q = 12365.0 W`, `LMTD = 34.719 K`, `ε = 0.45488` vs exact `0.45488` (`0.0005%`), `e_imb = 1.78e-13`.
  - **Counter-Flow:** `T_h,out = 327.749 K`, `T_c,out = 316.501 K`, `Q = 13487.3 W`, `LMTD = 37.870 K`, `ε = 0.49617` vs exact `0.49617` (`0.0000%`), `e_imb = 1.10e-13`.
  - Numerical proof: `Counter-Flow` beats `Parallel-Flow` by **`+9.08%`** effectiveness at identical geometry and flow rates.

### 10.3 Phase 26 Scientific & Visual Gap Resolutions
- **Finned Heat Sink `T_bulk_out` (`heatsink.rs`):** Identified two physical causes of the Phase 26 `300.72 K` vs `300.75 K` (`3.8%`) discrepancy: (1) upstream Dirichlet conduction bleed at `i=0` (replaced by Danckwerts pure advective inflow), and (2) mild recirculation backflow behind the last fin at the outlet (`u < 0` on bottom cells) diluting `sum(max(m_out, 0))` relative to net throughput `sum(m_out) = ρ U_in H_ch`. Computing `T_bulk_out = T_in + Q_out_net / (m_net * c_p)` restores exact First-Law consistency **`T_bulk_out = 300.7486 K`** (`< 0.01%` match with `T_in + Q_base / (ρ c_p V_dot)`), `e_imb = 4.07e-14`, `flux_jump = 3.50e-13`, with explicit **`per unit depth (1 m)`** documentation.
- **NACA 2412 `k-ω SST` at `Re = 500,000` (`--wall-resolved`):** With `beta >= 5.5`, `n_normal >= 36`, and conservative SST relaxation (`urf_u=0.30, urf_p=0.15, urf_turb=0.30`), `α = 4°, 6°, 8°` all reach **`conv=true`** in `862–910` iterations (`Cl = 0.6185 / 0.8007 / 0.9807`, `L/D = 11.02 / 11.45 / 11.05`, `res_w < 5e-7`, `mass < 1.4e-11`). Any unconverged point on coarser settings emits bold **`UNCONVERGED / NOT FOR DESIGN`** warnings across CLI, CSV, and HTML.
- **ComputeGovernor & Real Hardware Benchmarks (`docs/BENCHMARKS.md`):** Calibrated `Eco / Balanced / Performance` routing (`2t / 9t / 12t` on 12-core Intel + `Quadro P600 Vulkan`), honest `25k / 100k / 250k` linear benchmarks, and runtime adaptive GPU→CPU `f64 AMG` fallback.
- **Preset Boundary Names, Smooth Contours, V&V Overlay & Clean-Room PNGs:** `Lid-Driven Cavity` patches renamed cleanly to `wall_left`, `wall_right`, `wall_bottom`, `wall_top (moving lid)` (zero `inlet`/`outlet`); `De Vahl Davis` uses `wall_hot`/`wall_cold`; `Pipe Axisym` uses `axis`/`wall`/`inlet`/`outlet`; true nodal-averaged bilinear `Smooth` contours remove blocky cells on `Cavity 16×16`; 10 clean `1280×720` showcase PNGs generated via pure-Rust DEFLATE encoder (`assets/showcase/`).
