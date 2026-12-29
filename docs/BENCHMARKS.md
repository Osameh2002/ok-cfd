# OK CFD (`v1.1.0`) Hardware, Mixed-Precision AMG & Reordering Benchmarks

Generated directly by `ok-cfd bench` on the local build machine (zero synthetic numbers). Compares `CPU-1t`, `CPU-Balanced`, `CPU-Max` (`f64` Aggregation AMG-PCG), `CPU-FP32-AMG` (`f32` + `u32` inner V-cycle with strict `f64` outer PCG), `RCM` vs `Morton Z-order` cell reordering, and `GPU-PCG` (`wgpu` resident `f32` VRAM Jacobi-PCG with outer `f64` defect correction) on canonical 2D SPD pressure-Poisson systems (`rel_tol = 1e-6`).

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

*Design by Osameh Karimi (MIT OR Apache-2.0)*
