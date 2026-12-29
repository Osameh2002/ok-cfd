# Applied Multiphysics Examples (`examples/multiphysics/`)

Offline reference configs matching `ok-cfd multiphysics --preset <name>`:

- `species_pe20.json` — 1D passive scalar advection-diffusion (`Pe = 20`, bounded Power-Law vs exact Peclet curve).
- `porous_darcy_forchheimer.json` — Porous bed resistance (`K = 1e-6 m²`, `C_F = 0.55`, implicit diagonal).
- `taylor_couette.json` — Concentric rotating inner cylinder (`360° O-grid`, `v_θ(r)` and wall torque balance).

Run from CLI:
```powershell
ok-cfd multiphysics --preset species-1d --out-dir tmp\multi_species
ok-cfd multiphysics --preset porous-darcy --out-dir tmp\multi_porous
ok-cfd multiphysics --preset taylor-couette --out-dir tmp\multi_tc
ok-cfd multiphysics --preset mrf-solid-body --out-dir tmp\multi_mrf
```

## راهنمای فارسی
این پوشه شامل نمونه‌های آمادهٔ چندفیزیکی (`انتقال گونه`، `محیط متخلخل` و `دیواره دوار Taylor-Couette`) است. فایل‌های `examples/lab_manual/` بدون هیچ تغییری حفظ شده‌اند.
