# NACA 4-Digit Airfoil Examples (`examples/airfoil/`)

Standalone starter configurations for **OK (`ok-cfd` `v1.0.0-rc3`)** C-grid airfoil polar sweeps (`SecondaryTheory` — zero fabricated experimental wind-tunnel tables).

## CLI Quick Start
```powershell
# Symmetric NACA 0012 laminar polar (-4..+6 deg)
.\ok-cfd.exe airfoil --naca 0012 --polar -4,0,2,4,6 --re 500 --model laminar --out-dir .\airfoil_0012

# Cambered NACA 2412 turbulent k-omega SST polar
.\ok-cfd.exe airfoil --naca 2412 --polar 0,2,4,6 --re 5e5 --model sst --out-dir .\airfoil_2412
```

## راهنمای کوتاه فارسی
- **`naca0012_laminar.json`**: ایرفویل متقارن `NACA 0012` در رژیم آرام (بررسی تقارن `Cl(0°) ≈ 0` و پاد-تقارن `Cl(+4°) ≈ -Cl(-4°)`).
- **`naca2412_sst.json`**: ایرفویل منحنی `NACA 2412` با مدل آشفتگی `k-ω SST` (بررسی اثر انحنا و برآی مثبت در `α = 0°`).
- تمام گزارش‌های خروجی (`airfoil_polar.csv`, `airfoil_cp.csv`, `airfoil_report_{fa,en}.html`) کاملاً آفلاین هستند.
