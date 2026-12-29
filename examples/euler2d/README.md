# 2D Compressible Euler Gas Dynamics (`examples/euler2d/`)

Conservative 2D finite-volume Euler solver (`U = [ρ, ρu, ρv, E]`, rotated `HLLC`/`Rusanov` flux, `MUSCL` TVD `minmod`/`vanLeer`, `SSP-RK2` local time stepping, positivity protection `ρ, p > 0`) compared directly against exact `θ-β-M` and 3-region Rankine–Hugoniot theory (`AnalyticalEuler`).

## Quick CLI Runs

```powershell
# 1. Supersonic compression wedge (M=2.0, theta=10 deg)
ok-cfd euler2d --preset wedge --mach 2.0 --theta 10.0 --nx 100 --ny 50 --flux hllc --out-dir tmp/euler2d_wedge

# 2. Regular oblique shock reflection (M=2.9, theta=10.94 deg)
ok-cfd euler2d --preset shock-reflection --mach 2.9 --theta 10.94 --nx 120 --ny 50 --flux hllc --out-dir tmp/euler2d_reflection
```

Outputs:
- `euler2d_field.csv`: 2D cell-centered `(x, y, rho, u, v, p, temp_k, mach, p_over_pinf)` ready for visualization.
- `euler2d_summary.json`: exact vs simulated quantitative metrics.
- `euler2d_report_fa.html` & `euler2d_report_en.html`: 100% offline reports with `<svg>` 2D Mach and pressure-ratio contour maps and `θ-β-M` comparison table.

*Design by Osameh Karimi (MIT OR Apache-2.0)*
