# Conjugate Heat Transfer (`CHT`) Examples (`examples/cht/`)

Offline coursework starters for **OK (`ok-cfd` `v1.0.0-rc4`)** monolithic harmonic-mean CHT (`SecondaryReference` textbook material database — *Incropera / Çengel*).

## CLI Quick Start
```powershell
.\ok-cfd.exe cht --preset composite-wall --solid carbon_steel --insulation polyurethane_foam --out-dir .\cht_wall
.\ok-cfd.exe cht --preset cylindrical-pipe --solid carbon_steel --insulation polyurethane_foam --out-dir .\cht_pipe
.\ok-cfd.exe cht --preset channel-slab --fluid water_20c --solid aluminum_6061 --out-dir .\cht_slab
```

## راهنمای کوتاه فارسی
- **`channel_slab_aluminum_water.json`**: جریان آرام آب مایع ۲۰°C روی اسلب جامد آلومینیوم ۶۰۶۱ با کوپل مونولیتیک و رسانایی میانگین همساز.
- **`cylindrical_pipe_insulated.json`**: لولهٔ فولادی عایق‌شده با فوم پلی‌یورتان (مقایسه با مقاومت استوانه‌ای تحلیلی).
- گزارش‌های خروجی (`cht_summary.json`, `cht_profile.csv`, `cht_report_{fa,en}.html`) کاملاً آفلاین هستند.
