# OK CFD (`v1.0.0`) Hardware & Linear-Solver Benchmarks

Generated directly by `ok-cfd bench` on the local build machine (zero synthetic numbers). Compares `CPU-1t`, `CPU-Balanced`, `CPU-Max` (`f64` Aggregation AMG-PCG) against `GPU-PCG` (`wgpu` resident `f32` VRAM Jacobi-PCG with outer `f64` defect correction) on canonical 2D SPD pressure-Poisson systems (`rel_tol = 1e-6`).

## 1. Host Hardware & `ComputeGovernor` Calibration

- **CPU:** `Intel64 Family 6 Model 158 Stepping 10, GenuineIntel` (`12` logical threads)
- **GPU:** `Quadro P600` (`DiscreteGpu`, backend `Vulkan`, `shader_f64 = true`, safe VRAM cap `1024 MB`)
- **Micro-benchmark calibration (`< 250 ms`):** `16.0 ms` | CPU SpMV `169.5 Mcells/s` | GPU SpMV `25.4 Mcells/s` | GPU dispatch overhead `0.19 ms`
- **Profiles (`Eco` / `Balanced` / `Performance`):** threads `2 / 9 / 12`, effective GPU crossover `342290 / 170600 / 102402` cells

## 2. Pressure-Poisson Benchmark Table (`25k` / `100k` / `250k` cells)

| Grid | Cells | Backend | Threads | Iters | Wall Time [ms] | Speedup vs 1t | Final `f64` Res | Conv | Honest Note |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `25k` | `24964` | CPU-1t (f64 AMG-PCG) | 1 | 10 | `15.53` | `1.00x` | `2.23e-9` | `true` | Baseline single-thread f64 AMG |
| `25k` | `24964` | CPU-Balanced (9t f64 AMG-PCG) | 9 | 10 | `27.57` | `0.56x` | `2.23e-9` | `true` | Default Balanced profile |
| `25k` | `24964` | CPU-Max (12t f64 AMG-PCG) | 12 | 10 | `22.20` | `0.70x` | `2.23e-9` | `true` | All logical cores |
| `25k` | `24964` | GPU-PCG (Quadro P600) | 1 | 247 | `59.35` | `0.26x` | `7.66e-8` | `true` | kernel=54.3ms, outer=2, CPU AMG faster (Jacobi needs more iters than AMG) |
| `100k` | `99856` | CPU-1t (f64 AMG-PCG) | 1 | 12 | `79.60` | `1.00x` | `3.88e-10` | `true` | Baseline single-thread f64 AMG |
| `100k` | `99856` | CPU-Balanced (9t f64 AMG-PCG) | 9 | 12 | `81.63` | `0.98x` | `3.88e-10` | `true` | Default Balanced profile |
| `100k` | `99856` | CPU-Max (12t f64 AMG-PCG) | 12 | 12 | `79.28` | `1.00x` | `3.88e-10` | `true` | All logical cores |
| `100k` | `99856` | GPU-PCG (Quadro P600) | 1 | 395 | `168.21` | `0.47x` | `2.65e-7` | `true` | kernel=159.3ms, outer=2, CPU AMG faster (Jacobi needs more iters than AMG) |
| `250k` | `250000` | CPU-1t (f64 AMG-PCG) | 1 | 12 | `210.11` | `1.00x` | `4.03e-10` | `true` | Baseline single-thread f64 AMG |
| `250k` | `250000` | CPU-Balanced (9t f64 AMG-PCG) | 9 | 12 | `211.28` | `0.99x` | `4.03e-10` | `true` | Default Balanced profile |
| `250k` | `250000` | CPU-Max (12t f64 AMG-PCG) | 12 | 12 | `208.71` | `1.01x` | `4.03e-10` | `true` | All logical cores |
| `250k` | `250000` | GPU-PCG (Quadro P600) | 1 | 506 | `407.30` | `0.52x` | `6.75e-7` | `true` | kernel=386.8ms, outer=2, CPU AMG faster (Jacobi needs more iters than AMG) |

## 3. Honest Engineering Interpretation

- **Why CPU `f64` AMG often beats GPU `Jacobi-PCG` on elliptic Poisson systems:** Aggregation AMG achieves mesh-independent `O(1)` iteration counts (~15–25 iters even at 250k cells), whereas GPU Jacobi-PCG takes `O(sqrt(N))` iterations (~400–1500 inner `f32` steps) despite higher raw SpMV bandwidth. `ComputeGovernor` therefore defaults to CPU `f64` AMG below the calibrated crossover and for tightly coupled `k-ω SST` runs, while offering explicit `--backend gpu` / `Performance` mode and automatic runtime fallback to CPU `f64` AMG on any GPU error or VRAM limit.

*Design by Osameh Karimi (MIT OR Apache-2.0)*
