# Finned Heat Sink 2D CHT, Pareto Optimization & Double-Pipe Heat Exchanger (`examples/heatsink/`)

1. **Finned Heat Sink 2D CHT (`ok-cfd heatsink`):** Monolithic harmonic-mean 2D Conjugate Heat Transfer (`CHT`) on a body-fitted finned channel (`1..=10` rectangular fins, `u = 0` inside base plate and fins, exact harmonic-mean conductivity across all solid–fluid interfaces, Danckwerts advective inflow so `T_bulk_out - T_in == Q_base / (ρ c_p V_dot)` to `< 0.1%`).
   - **2D Depth Convention:** All extensive thermal/hydraulic quantities (`Q_base`, `W_pump`, `V_dot`, and `R_th = (T_base_max - T_in) / Q_base`) are strictly defined **per unit depth (`1 m`)** into the 2D plane.
2. **Double-Pipe Concentric Heat Exchanger (`ok-cfd hx`):** Coupled 2D axisymmetric *Incropera* `Parallel-Flow` vs `Counter-Flow` double-pipe heat exchanger using `materials.rs` and exact cylindrical wall resistance `ln(r_o/r_i)/(2π k_w L)`, validated directly against `LMTD` and `ε-NTU`.

## Quick CLI Runs

```powershell
# 1. Single finned heat sink design point (Aluminum 6061 + Liquid Water 20C, per unit depth 1 m)
ok-cfd heatsink --solid aluminum_6061 --fluid water_20c --n-fins 4 --h-fin 0.012 --u-in 0.04 --out-dir tmp/hs_single

# 2. Full Pareto front sweep (Aluminum 6061 vs Pure Copper across n_fins x h_fin x U_in)
ok-cfd heatsink --pareto --fluid water_20c --q-base 25000 --out-dir tmp/hs_pareto

# 3. Double-pipe heat exchanger (Parallel-Flow vs Counter-Flow, Incropera LMTD & epsilon-NTU)
ok-cfd hx --mode both --hot water_20c --cold water_20c --wall copper_pure --out-dir tmp/hx_compare
```

Outputs:
- `heatsink_pareto.csv`, `heatsink_field.csv`, `heatsink_report_{fa,en}.html` (all powers/resistances per unit depth `1 m`).
- `hx_profile.csv`, `hx_summary.json`, `hx_report_{fa,en}.html` (`T_h(x)`, `T_w(x)`, `T_c(x)` dual-curve `<svg>`).

*Design by Osameh Karimi (MIT OR Apache-2.0)*
