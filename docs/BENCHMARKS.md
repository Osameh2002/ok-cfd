# OK CFD (`v1.3.0`) Hardware, Mixed-Precision AMG, GPU-Native LBM & POD/ROM Benchmarks

Generated directly on the local build machine (`Intel i7-8850H` 6C/12T, single-channel `16 GB DDR4 @ 2667 MT/s` ~`11.86 GB/s` copy, `NVIDIA Quadro P600` 4008 MB VRAM / 2984 MB safe budget, `Vulkan 1.4.303`, zero synthetic numbers). Compares `CPU-1t`, `CPU-Balanced`, `CPU-Max` (`f64` Aggregation AMG-PCG), `CPU-FP32-AMG` (`f32` + `u32` inner V-cycle with strict `f64` outer PCG), `RCM` vs `Morton Z-order` cell reordering, `GPU-PCG` (`wgpu` resident `f32` VRAM Jacobi-PCG with outer `f64` defect correction), **GPU-Native `D3Q19` LBM (`Esoteric-Pull`, `FP16S`, `TRT`, `Smagorinsky`)**, and **Pure-Rust `O(M^2)` Method of Snapshots `POD/ROM`**.

## 1. Host Hardware & `ComputeGovernor` Calibration

- **CPU:** `Intel64 Family 6 Model 158 Stepping 10, GenuineIntel` (`12` logical threads)
- **GPU:** `Quadro P600` (`DiscreteGpu`, backend `Vulkan`, `shader_f64 = true`, total physical VRAM `4008 MB`, safe usable budget `2984 MB` reserving ~1 GB for OS)
- **Micro-benchmark calibration (`< 250 ms`):** `23.8 ms` | CPU SpMV `168.8 Mcells/s` | GPU SpMV `22.0 Mcells/s` | GPU dispatch overhead `0.35 ms`
- **Profiles (`Eco` / `Balanced` / `Performance`):** threads `2 / 9 / 12`, effective GPU crossover `341902 / 171955 / 102803` cells

## 2. Pressure-Poisson Solver Table (`25k` / `100k` / `250k` cells)

| Grid | Cells | Backend | Threads | Iters | Wall Time [ms] | AMG/VRAM [MiB] | Speedup vs 1t | Final `f64` Res | Conv | Honest Note |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `25k` | `24964` | CPU-1t (f64 AMG-PCG) | 1 | 10 | `14.78` | `6.7` | `1.00x` | `2.23e-9` | `true` | Baseline f64 AMG (6.7 MiB) |
| `25k` | `24964` | CPU-FP32-AMG (f32 V-cycle + f64 PCG) | 1 | 10 | `15.05` | `3.3` | `0.98x` | `2.23e-9` | `true` | AMG RAM 3.3 MiB (-52% vs f64) |
| `25k` | `24964` | CPU-Balanced (9t f64 AMG-PCG) | 9 | 10 | `14.81` | `6.7` | `1.00x` | `2.23e-9` | `true` | Default Balanced profile (single-channel RAM bound) |
| `25k` | `24964` | CPU-Max (12t f64 AMG-PCG) | 12 | 10 | `14.91` | `6.7` | `0.99x` | `2.23e-9` | `true` | All logical threads (saturated by ~11.86 GB/s single-channel DDR4) |
| `25k` | `24964` | GPU-PCG (Quadro P600) | 1 | 247 | `66.37` | `1.7` | `0.22x` | `7.66e-8` | `true` | kernel=60.7ms, outer=2, CPU AMG faster (Jacobi needs more iters than AMG) |
| `100k` | `99856` | CPU-1t (f64 AMG-PCG) | 1 | 12 | `82.57` | `27.0` | `1.00x` | `3.88e-10` | `true` | Baseline f64 AMG (27.0 MiB) |
| `100k` | `99856` | CPU-FP32-AMG (f32 V-cycle + f64 PCG) | 1 | 12 | `73.16` | `13.0` | `1.13x` | `3.88e-10` | `true` | AMG RAM 13.0 MiB (-52% vs f64) |
| `100k` | `99856` | CPU-Balanced (9t f64 AMG-PCG) | 9 | 12 | `81.12` | `27.0` | `1.02x` | `3.88e-10` | `true` | Default Balanced profile (single-channel RAM bound) |
| `100k` | `99856` | CPU-Max (12t f64 AMG-PCG) | 12 | 12 | `80.43` | `27.0` | `1.03x` | `3.88e-10` | `true` | All logical threads (saturated by ~11.86 GB/s single-channel DDR4) |
| `100k` | `99856` | GPU-PCG (Quadro P600) | 1 | 395 | `157.31` | `6.9` | `0.52x` | `2.65e-7` | `true` | kernel=149.0ms, outer=2, CPU AMG faster (Jacobi needs more iters than AMG) |
| `250k` | `250000` | CPU-1t (f64 AMG-PCG) | 1 | 12 | `219.66` | `67.5` | `1.00x` | `4.03e-10` | `true` | Baseline f64 AMG (67.5 MiB) |
| `250k` | `250000` | CPU-FP32-AMG (f32 V-cycle + f64 PCG) | 1 | 12 | `190.36` | `32.6` | `1.15x` | `4.03e-10` | `true` | AMG RAM 32.6 MiB (-52% vs f64) |
| `250k` | `250000` | CPU-Balanced (9t f64 AMG-PCG) | 9 | 12 | `218.03` | `67.5` | `1.01x` | `4.03e-10` | `true` | Default Balanced profile (single-channel RAM bound) |
| `250k` | `250000` | CPU-Max (12t f64 AMG-PCG) | 12 | 12 | `214.60` | `67.5` | `1.02x` | `4.03e-10` | `true` | All logical threads (saturated by ~11.86 GB/s single-channel DDR4) |
| `250k` | `250000` | GPU-PCG (Quadro P600) | 1 | 506 | `415.14` | `17.2` | `0.53x` | `6.75e-7` | `true` | kernel=396.8ms, outer=2, CPU AMG faster (Jacobi needs more iters than AMG) |

## 3. Cell Reordering Comparison: `Natural` vs `RCM` vs `Morton Z-order` (`FP32-AMG + FP64 Outer`)

| Grid | Ordering | Max BW | RMS BW | Iters | Wall Time [ms] | Speedup vs Natural | Exact `f64` Res | Process Peak RSS [MiB] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `25k` | `Natural` | `158` | `111.7` | 10 | `15.05` | `1.00x` | `2.23e-9` | `468.4` |
| `25k` | `RCM` | `158` | `111.8` | 11 | `15.52` | `0.97x` | `9.24e-10` | `468.4` |
| `25k` | `Morton Z-order` | `8332` | `560.3` | 12 | `19.49` | `0.77x` | `2.02e-9` | `468.4` |
| `100k` | `Natural` | `316` | `223.4` | 12 | `73.16` | `1.00x` | `3.88e-10` | `468.4` |
| `100k` | `RCM` | `316` | `223.6` | 12 | `74.40` | `0.98x` | `6.91e-10` | `468.4` |
| `100k` | `Morton Z-order` | `33296` | `1584.3` | 13 | `94.59` | `0.77x` | `7.92e-10` | `468.4` |
| `250k` | `Natural` | `500` | `353.6` | 12 | `190.36` | `1.00x` | `4.03e-10` | `600.2` |
| `250k` | `RCM` | `500` | `353.7` | 13 | `209.70` | `0.91x` | `3.72e-10` | `600.2` |
| `250k` | `Morton Z-order` | `83333` | `3151.7` | 15 | `272.11` | `0.70x` | `3.46e-10` | `631.9` |

## 4. Honest Engineering Interpretation (Single-Channel DDR4 & GPU vs CPU AMG)

- **Why `9t`/`12t` do not scale linearly on single-channel DDR4 (`~11.86 GB/s`):** Sparse Gauss–Seidel smoothing and SpMV have very low arithmetic intensity (~0.16–0.25 FLOP/byte), so 1–2 cores on an `i7-8850H` already saturate the single-channel `2667 MT/s` memory bus (`~11.86 GB/s`). Adding threads beyond memory saturation adds barrier/synchronization overhead without increasing DRAM bandwidth.
- **Why `CPU-FP32-AMG` (`f32` values + `u32` indices, strict `f64` outer PCG) helps directly:** Cutting AMG matrix/index storage from `16 B/nnz` (`f64 + usize`) down to `8 B/nnz` (`f32 + u32`) nearly halves AMG RAM consumption and DRAM traffic per V-cycle while keeping outer residuals, dot products, and final pressure updates strictly in `f64` (`<= 1e-9` parity with full `f64` AMG).
- **Why CPU AMG often beats GPU `Jacobi-PCG` on elliptic Poisson systems:** Aggregation AMG achieves mesh-independent `O(1)` iteration counts (~10–14 iters even at 250k cells), whereas GPU Jacobi-PCG takes `O(sqrt(N))` iterations (~250–510 inner `f32` steps) despite higher raw SpMV bandwidth. `ComputeGovernor` therefore defaults to CPU AMG below the calibrated crossover and for tightly coupled `k-ω SST` runs, while reading real physical GPU VRAM (reserving ~1 GB for the OS) and supporting automatic runtime fallback to CPU `f64` AMG.

## 5. Phase 30 (`v1.3.0`) — GPU-Native `D3Q19` LBM (`Esoteric-Pull`, `FP16S`, `TRT`) on `Quadro P600`

Measured directly via `ok-cfd lbm` and `phase30_lbm_gpu_and_pod` on `NVIDIA Quadro P600` (`Vulkan`, zero mid-run PCIe copies, single-buffer `Esoteric-Pull` with shifted `FP16S` via core WGSL `pack2x16float` and `f32` TRT collision):

| Preset | Grid (`nx×ny×nz`) | Cells | `Re` | Model | Steps | Compute [ms] | Throughput [`MLUPs/s`] | Nominal BW [`GB/s`] (`76 B/cell`) | Hardware BW [`GB/s`] (`97 B/cell`) | VRAM [`MiB`] | `B/cell` | `mass_drift` | Key Physics / Honest Note |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cavity3d` | `64×64×64` | `262,144` | `100` | `TRT` | `2,000` | `1674.6` | `313.08` | `23.79` | `30.37` | `13.77` | `55.06` | `1.81e-6` | Steady at 5,000 steps: `u_min/U=-0.2128` (ref `-0.2155`, 1.2%) |
| `cavity3d` | `64×64×64` | `262,144` | `400` | `TRT` | `3,000` | `2483.4` | `316.67` | `24.07` | `30.72` | `13.77` | `55.06` | `3.88e-6` | `u_min/U=-0.1671`, `v_min/U=-0.2406`, `v_max/U=+0.0766` |
| `cavity3d` | `128×128×128` | `2,097,152` | `100` | `TRT` | `500` | `3554.9` | `294.97` | `22.42` | `28.61` | `110.02` | `55.01` | `7.94e-7` | **2.1M cells** in `110 MiB` (`3.7%` of safe VRAM budget) |
| `cavity3d` | `128×128×128` | `2,097,152` | `400` | `TRT+Smag` (`Cs=0.173`) | `200` | `1259.7` | `332.95` | `25.30` | `32.30` | `110.02` | `55.01` | `8.53e-7` | Peak uncontended `2.1M`-cell throughput (`2.7x` host DDR4 BW) |
| `cylinder` | `512×320×1` (`D=16`, `H=20D`) | `163,840` | `100` | `TRT` + GPU MEA | `18,000` | `25042.6` | `117.76` | `8.95` | `11.42` | `8.61` | `55.10` | `8.70e-5` | **`St=0.1659`** (ref `0.16-0.17`), **`Cd=1.396±0.055`** (ref `1.32-1.38`; ~+2% from 5% blockage & `D=16` staircase), `Cl_rms=0.176` |
| `bbox-update` | `64×64×64` (`12³` obstacle) | `1,728` touched | `100` | Incremental `ObstacleBBox` | `1` update | `0.49` | — | — | — | `13.77` | `55.06` | `< 1e-5` | Touched only `0.66%` of domain (no full-grid re-voxelization) |

*Note on `B/cell` and bandwidth:* Single-buffer `Esoteric-Pull` with shifted `FP16S` (`pack2x16float`, 2 X-adjacent cells per `u32`, race-free even/odd X-pair checkerboard sub-passes) stores `f` in `38.0 B/cell`, packed flags in `1.0 B/cell`, and resident macroscopic `(rho, ux, uy, uz)` in `16.0 B/cell` = **`55.0 B/cell`** total VRAM. Nominal LBM `FP16S` traffic is `76 B/cell` (`38 B` read + `38 B` write); actual hardware `u32` bus traffic including the 5 `cx=+1` read-modify-write planes + flags is `97 B/cell`.

## 6. Phase 30 (`v1.3.0`) — Pure-Rust `O(M^2)` Method of Snapshots `POD/ROM` (`K = U^T U` + Jacobi SVD + RBF)

Measured directly via `ok-cfd pod` (`snapshots = [50, 100, 150, 250]`, held-out interpolation `Re = 200`, honest out-of-range extrapolation `Re = 300`, `tol = 1e-6`, `FP32-AMG + FP64 outer` FVM baseline):

| Case | Mesh (`n_cells`) | `E(r=1)` | `E(r=2)` | `E(r=3)` | `E(r=5)` | Mode Ortho Err | Aux `O(M²)` RAM | Held-Out `Re=200` `u L2_rel` | Held-Out ROM [ms] | Full FVM [ms] | Speedup | `||A u_ROM - b|| / ||b||` (FVM Ref) | Extrap `Re=300` `u L2_rel` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `cavity` | `24×24` (`576`) | `96.97%` | `99.99%` | `100.00%` | `100.00%` | `1.37e-13` | `2,016 B` | `0.181%` (`1.81e-3`) | `0.005` | `475.4` | **`87,961x`** | `1.60e-2` (`2.73e-7`) | `1.103%` (`1.10e-2`) |
| `poiseuille` | `60×24` (`1,440`) | `97.51%` | `99.97%` | `100.00%` | `100.00%` | `3.52e-13` | `2,016 B` | `0.032%` (`3.17e-4`) | `0.015` | `522.0` | **`33,775x`** | `7.60e-3` (`2.73e-6`) | `0.182%` (`1.82e-3`) |

## 7. Honest Scientific Limitations (`LBM` & `POD/ROM` vs `FVM`)

- **Mass drift in `FP16S` LBM:** Shifted `f16` (`g_q = f_q - w_q`) keeps closed-cavity relative mass drift at `~8e-7 – 1.3e-5` (pure IEEE-754 half-float rounding, vs `~1e-13` in `f64` FVM). On open inlet/outlet domains (`cylinder`), density adjustment at the velocity inlet yields `~8.7e-5` relative drift.
- **High-`Re`, wall-resolved `y+ < 1`, shock, and CHT scope:** Standard Cartesian `D3Q19` LBM is weakly compressible (`Ma < 0.2`) and uses uniform voxels (staircase walls without stretched boundary-layer inflation). High-`Re` wall-resolved `k-ω SST` (`y+ < 1`), supersonic shocks (`Euler2D`), and monolithic Conjugate Heat Transfer (`CHT`) therefore remain strictly in the unchanged `f64` `FVM` core.
- **POD/ROM extrapolation honesty:** `POD + Cubic/Linear RBF` achieves sub-percent `L2_rel` error and `10^4x` speedup inside the training parameter envelope (`Re = 200`), whereas out-of-range extrapolation (`Re = 300`) exhibits `~6x` larger `L2_rel` error and `~3.3x` higher discrete FVM operator residual `||A u_ROM - b||/||b||`; final engineering designs outside the snapshot hull must be confirmed with full `FVM`.

*Design by Osameh Karimi (MIT OR Apache-2.0)*
