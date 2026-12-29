# Finned Heat Sink 2D CHT & Pareto Optimization (`examples/heatsink/`)

Monolithic harmonic-mean 2D Conjugate Heat Transfer (`CHT`) on a body-fitted finned channel (`1..=10` rectangular fins, `u = 0` inside base plate and fins, exact harmonic-mean conductivity across all solid–fluid interfaces).

## Quick CLI Run

```powershell
# Single design point (Aluminum 6061 + Liquid Water 20C)
ok-cfd heatsink --solid aluminum_6061 --fluid water_20c --n-fins 4 --h-fin 0.012 --u-in 0.04 --out-dir tmp/hs_single

# Full Pareto front sweep (Aluminum 6061 vs Pure Copper across n_fins x h_fin x U_in)
ok-cfd heatsink --pareto --fluid water_20c --q-base 25000 --out-dir tmp/hs_pareto
```

Outputs:
- `heatsink_pareto.csv`: all evaluated designs with `R_th [K/W]`, `W_pump [W]`, `T_base_max`, `T_bulk_out`, `ΔP`, `Nu_avg`, `e_imb`, `flux_jump`, and `is_pareto` flag.
- `heatsink_field.csv`: 2D solid + fluid `(x, y, is_solid, u, v, p, T)` field snapshot.
- `heatsink_report_fa.html` & `heatsink_report_en.html`: 100% offline reports with embedded `<svg>` Pareto front (`R_th` vs `W_pump`), base temperature profile `T_base(x)`, and Aluminum vs Copper comparison table.

*Design by Osameh Karimi (MIT OR Apache-2.0)*
