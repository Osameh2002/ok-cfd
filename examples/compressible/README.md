# Compressible Gas Dynamics Examples (`examples/compressible/`)

Offline examples for `ok-cfd compressible` (`AnalyticalEuler`):

- `sod_shock_tube.json`: 1D Sod Shock Tube (`HLLC` / `Rusanov`, `O1` / `MUSCL+SSP-RK2`, exact Riemann solver).
- `cd_nozzle_normal_shock.json`: Quasi-1D De Laval converging-diverging nozzle with stationary normal shock (`pb/p0 = 0.65`, exact isentropic + Rankine–Hugoniot comparison).

## Quick Commands
```powershell
.\ok-cfd.exe compressible --preset sod --flux hllc --scheme muscl --n 200 --out-dir out_sod
.\ok-cfd.exe compressible --preset nozzle-shock --flux hllc --scheme muscl --n 200 --pb-ratio 0.65 --out-dir out_nozzle
```

## نمونه دستورات فارسی
```powershell
.\ok-cfd.exe compressible --preset sod --flux hllc --scheme muscl --n 200 --out-dir out_sod
.\ok-cfd.exe compressible --preset nozzle-shock --flux hllc --scheme muscl --n 200 --pb-ratio 0.65 --out-dir out_nozzle
```
