---
trigger: glob
globs: "*.rs, Cargo.toml, docs/*.md"
---

# Clean-Room CFD & Verification/Validation Rules

## 1. SI Units Only
- All physical properties, geometry dimensions, boundary conditions, and source terms must use SI units (`m`, `kg`, `s`, `K`, `Pa`, `W`, `J`).
- Fluid properties (`rho`, `mu`, `cp`, `k`) must be finite (`is_finite()`) and strictly positive (`> 0.0`).
- Under-relaxation factors (`urf`) must be finite and satisfy `0.0 < urf <= 1.0`.

## 2. ASME V&V 20 / Celik et al. (2008) / Roache GCI
- For 3-grid convergence studies (fine `1`, medium `2`, coarse `3`):
  - Representative cell size: $h = (V / N)^{1/3}$
  - Grid refinement factors: $r_{21} = h_2 / h_1 \ge 1.3$ and $r_{32} = h_3 / h_2 \ge 1.3$.
  - Solution differences: $\varepsilon_{21} = \phi_2 - \phi_1$, $\varepsilon_{32} = \phi_3 - \phi_2$.
  - If $\varepsilon_{21} / \varepsilon_{32} \le 0$ (oscillatory / non-monotonic) or either difference is zero/non-finite, classify convergence explicitly as `Unknown` rather than fabricating an order.
  - Observed order $p$ is solved via fixed-point iteration on Celik's implicit equation with $s = \mathrm{sign}(\varepsilon_{32} / \varepsilon_{21})$.
  - Extrapolated value: $\phi_{\text{ext}}^{21} = (r_{21}^p \phi_1 - \phi_2) / (r_{21}^p - 1)$.
  - Fine-grid convergence index: $GCI_{\text{fine}}^{21} = F_s |\phi_1 - \phi_2| / (\max(|\phi_1|, \epsilon) (r_{21}^p - 1))$ with safety factor $F_s = 1.25$.

## 3. Verification vs. Validation Distinction
- **`verified`**: Mathematical and implementation correctness demonstrated against exact analytical solutions, Method of Manufactured Solutions (MMS), conservation balances (`f64`), and grid-convergence (GCI) studies.
- **`validated`**: Quantitative agreement against trusted physical experiments or peer-reviewed benchmark datasets (e.g., De Vahl Davis 1983, Ghia et al. 1982, NASA TMR).
- Never report a case as `validated` solely because residuals converged (`TerminationReason::Converged`) or matched an analytical formula.

## 4. Clean-Room Legal Boundary
- Implementations must be written independently from public literature (*Moukalled/Darwish/Mangani*, *Ferziger & Perić*, *Versteeg & Malalasekera*, *Jasak* thesis, *ASME V&V 20*).
- Do not inspect, copy, translate, or port OpenFOAM (GPL-3.0) or commercial solver source/dictionary code.
- Any dependency added to `Cargo.toml` must carry a permissive license compatible with `MIT OR Apache-2.0`. Zero `GPL`, `LGPL`, or `AGPL` dependencies are permitted.
