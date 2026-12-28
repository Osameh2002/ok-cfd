# Student Templates / قالب‌های آمادهٔ دانشجویی (`ok-cfd`)

Clean-Room, offline starter templates for mechanical engineering coursework with **`ok-cfd` (`v0.9.5-beta`)**.

## Included Files
| File | Description |
| --- | --- |
| `01_pipe_channel_laminar.json` | 2D laminar channel flow (water, `rho=1000`, `mu=0.001`) referencing `../cases/meshes/poiseuille_2d_medium.msh`. Ready for both `ok-cfd validate` and `ok-cfd run`. |
| `02_heated_cavity_natural_convection.json` | Boussinesq natural convection starter (`Ra=1e4`, `Pr=0.71`, hot `inlet` wall `301 K`, cold `outlet` wall `300 K`). For a true square cavity run, use the built-in **De Vahl Davis** preset in the GUI or replace `mesh_path` with a square `.msh` generated from `04_custom_gmsh_starter.geo` (`L = H = 1.0`). |
| `03_backward_step_turbulent.json` | `TurbulentKOmegaSst` schema starter (`Re_H=36000`). Validate directly with `ok-cfd validate`; to run the full Backward-Facing Step geometry with `k-omega SST`, use the GUI **BFS** preset or `ok-cfd validate-tier2 --run-bfs`. |
| `04_custom_gmsh_starter.geo` | Parameterized Clean-Room 2D structured quad Gmsh geometry script with `inlet`, `outlet`, `bottom_wall`, `top_wall`, and `fluid` physical groups. |

## Quick Commands (EN)
```powershell
# Validate any template JSON
.\dist\current\ok-cfd.exe validate examples\student_templates\01_pipe_channel_laminar.json

# Run laminar channel and export VTU + Excel CSV + offline printable HTML report
.\dist\current\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --out out\channel.vtu --csv out\channel.csv --report-html out\channel_report.html

# Export a custom 2D mesh from Gmsh (ASCII v4.1)
gmsh examples\student_templates\04_custom_gmsh_starter.geo -2 -format msh41 -o custom_channel.msh
```

## راهنمای سریع فارسی
1. در نرم‌افزار **`OK CFD`** می‌توانید با دکمهٔ **`باز کردن کیس`** فایل‌های `.json` را باز کنید یا با **`بارگذاری فایل .msh`** مش دوبعدی Gmsh v4.1 خود را وارد کرده و شرایط مرزی (`Inlet` / `Outlet` / `Wall` / `Symmetry`) و خواص سیال (`rho`, `mu`, `cp`, `k`) را مستقیم در **ویرایشگر شرایط مرزی** تنظیم و حل کنید.
2. پس از حل، با دکمه‌های **`خروجی CSV`** (برای Excel/Origin/Python همراه با فایل پروفیل `_profile.csv`) و **`گزارش HTML`** (گزارش خودکفا و کاملاً آفلاین برای تبدیل به PDF با `Ctrl+P`) نتایج آمادهٔ تحویل پروژه را دریافت کنید.
3. فایل `04_custom_gmsh_starter.geo` یک الگوی ساده و پارامتریک برای Gmsh است؛ ابعاد `L` و `H` و تعداد سلول‌ها (`nx`, `ny`) را ویرایش کنید و با `-format msh41` خروجی بگیرید.
4. نکتهٔ علمی: فایل `03_backward_step_turbulent.json` یک قالب استاندارد `CaseSpec` برای اعتبارسنجی اسکیما و ویرایش پارامترهاست؛ برای هندسهٔ واقعی پلهٔ پس‌رو با `k-ω SST` از پریست **`BFS`** در GUI یا دستور `validate-tier2 --run-bfs` استفاده کنید.
