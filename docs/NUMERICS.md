# OK (`ok-cfd`) Numerical Formulations (Clean-Room Reference)

All mathematical formulations in OK (`ok-cfd`) are derived independently from public scientific literature:
- Moukalled, F., Darwish, M., & Mangani, L. (2016), *The Finite Volume Method in Computational Fluid Dynamics*
- Ferziger, J. H., & Perić, M., *Computational Methods for Fluid Dynamics*
- Versteeg, H. K., & Malalasekera, W., *An Introduction to Computational Fluid Dynamics*
- Jasak, H. (1996), *Error Analysis and Estimation for the Finite Volume Method with Applications to Fluid Flows* (PhD thesis)
- Menter, F. R., Kuntz, M., & Langtry, R. (2003), *Ten Years of Industrial Experience with the SST Turbulence Model*
- Celik, I. B., et al. (2008), *Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications*

No source code or configuration files are copied or translated from OpenFOAM or ANSYS.

## 1. Weighted Least Squares (WLS) Gradient Reconstruction
For each cell $P$ with centroid $\mathbf{x}_P$ and neighbor cells (and boundary face centers) $N \in \mathcal{N}(P)$ with displacement $\mathbf{d}_{PN} = \mathbf{x}_N - \mathbf{x}_P$:
$$
\min_{\nabla \phi_P} \sum_{N \in \mathcal{N}(P)} w_{PN}^2 \left( \nabla \phi_P \cdot \mathbf{d}_{PN} - (\phi_N - \phi_P) \right)^2
$$
- Typical geometric weight: $w_{PN} = 1 / \|\mathbf{d}_{PN}\|$ (or $1 / \|\mathbf{d}_{PN}\|^2$ for high aspect-ratio boundary layers).
- The $3\times 3$ (or $2\times 2$) normal matrix $\mathbf{G}_P = \sum w_{PN}^2 \mathbf{d}_{PN} \otimes \mathbf{d}_{PN}$ is precomputed once per static mesh; degenerate/high-aspect-ratio cells use QR or SVD-guarded inversion to prevent ill-conditioning.

## 2. Slope / Gradient Limiters
To maintain boundedness during convective face reconstruction $\phi_f = \phi_P + \psi_P (\nabla \phi_P \cdot \mathbf{r}_{Pf})$:

Let $\phi_P^{\min} = \min_{N \in \mathcal{N}(P)} (\phi_P, \phi_N)$, $\phi_P^{\max} = \max_{N \in \mathcal{N}(P)} (\phi_P, \phi_N)$, and $\Delta_f = \nabla \phi_P \cdot \mathbf{r}_{Pf}$.
- **Barth–Jespersen Limiter:**
  $$
  \psi_{Pf} = \begin{cases}
  \min\!\left(1, \dfrac{\phi_P^{\max} - \phi_P}{\Delta_f}\right), & \Delta_f > 0 \\[6pt]
  \min\!\left(1, \dfrac{\phi_P^{\min} - \phi_P}{\Delta_f}\right), & \Delta_f < 0 \\[6pt]
  1, & \Delta_f = 0
  \end{cases}, \qquad \psi_P = \min_f \psi_{Pf}.
  $$
- **Venkatakrishnan Smooth Limiter:** Replaces $\min(1, y)$ with the differentiable function
  $$
  \Phi(y) = \frac{y^2 + 2y}{y^2 + y + 2}
  $$
  (or the dimensionalized form with threshold $\varepsilon_P^2 = (K h_P)^3$ to prevent limiting tiny oscillations in uniform regions and improve steady-state convergence).

## 3. Over-Relaxed Non-Orthogonal Diffusion Decomposition
For an internal face $f$ between owner $P$ and neighbor $N$ with surface area vector $\mathbf{S}_f$ (pointing $P \to N$) and center-to-center vector $\mathbf{d}_f = \mathbf{x}_N - \mathbf{x}_P$:
$$
\mathbf{S}_f = \mathbf{E}_f + \mathbf{T}_f
$$
Under the **over-relaxed** approach (preferred for robustness on skewed/non-orthogonal meshes):
$$
\mathbf{E}_f = \frac{\|\mathbf{S}_f\|^2}{\mathbf{d}_f \cdot \mathbf{S}_f} \, \mathbf{d}_f, \qquad \mathbf{T}_f = \mathbf{S}_f - \mathbf{E}_f.
$$
The diffusive flux splits into:
- **Implicit orthogonal part:** $\Gamma_f \|\mathbf{E}_f\| \dfrac{\phi_N - \phi_P}{\|\mathbf{d}_f\|}$ (enters the LDU matrix coefficients with guaranteed positive diagonal dominance).
- **Explicit non-orthogonal cross-diffusion part:** $\Gamma_f (\overline{\nabla \phi})_f \cdot \mathbf{T}_f$ (treated as deferred correction on the RHS; optionally bounded/under-relaxed on severe non-orthogonality $\theta_f > 70^\circ$).

## 4. Rhie–Chow Momentum Interpolation (Collocated Grids)
To prevent odd–even pressure–velocity decoupling on collocated cell centers, the face normal velocity / mass flux combines interpolated momentum-equation velocities with the compact face pressure gradient difference:
$$
\mathbf{u}_f = \overline{\mathbf{u}}_f - \overline{D}_f \left( (\nabla p)_f^{\text{compact}} - \overline{(\nabla p)}_f \right)
$$
where $D_P = V_P / a_P^u$ is the cell momentum diagonal inverse, $\overline{(\cdot)}_f$ denotes distance-weighted face interpolation (plus skewness correction when needed), and $(\nabla p)_f^{\text{compact}}$ uses the direct owner–neighbor difference along $\mathbf{d}_f$ (plus non-orthogonal correction). For transient runs or under-relaxation consistency, the face interpolation incorporates the transient storage and URF correction terms.

## 5. Pressure–Velocity Coupling Algorithms
- **SIMPLE (steady):** Solves momentum predictor with lagged pressure $p^*$, solves pressure-correction equation using $D_P = V_P / a_P^u$, corrects fluxes and velocities, updates pressure with under-relaxation $p^{n+1} = p^* + \alpha_p p'$.
- **SIMPLEC (steady):** Uses the consistent diagonal coefficient $a_P^{\text{SIMPLEC}} = a_P - \sum_{nb} a_{nb}$ in $D_P$, often allowing larger $\alpha_p$ (closer to `1.0`) on well-behaved meshes.
- **PISO (transient):** Performs one momentum predictor followed by multiple pressure-correction loops (typically 2–3) within each time step, updating explicit neighbor velocity contributions (`H(u)`) without under-relaxing pressure corrections at small Courant numbers.
- **PIMPLE (transient / large $\Delta t$):** Merges outer SIMPLE-style nonlinear iterations around an inner PISO loop, permitting larger CFL numbers and strong coupling (e.g., Boussinesq buoyancy and turbulence).

## 6. Turbulence Modeling: $k-\omega$ SST (Menter et al., 2003)
- Transport equations solved in conservative FVM form for turbulent kinetic energy $k$ and specific dissipation rate $\omega$ with eddy viscosity:
  $$
  \nu_t = \frac{a_1 k}{\max(a_1 \omega, \; S F_2)}
  $$
  where $a_1 = 0.31$, $S = \sqrt{2 S_{ij} S_{ij}}$ is the strain-rate magnitude, and $F_2$ is the second blending function.
- Production limiter: $\tilde{P}_k = \min(P_k, 10 \beta^* k \omega)$ (with $\beta^* = 0.09$) to suppress spurious turbulence buildup in stagnation regions.
- Blending function $F_1$ smoothly transitions between the $k-\omega$ inner layer ($F_1 = 1$) and transformed $k-\varepsilon$ free-stream formulation ($F_1 = 0$) using wall distance $y$ computed once from mesh topology.
- **$y^+$-Insensitive Wall Functions:** Smoothly blend viscous sublayer expressions ($\omega_{\text{vis}} = \frac{6\nu}{\beta_1 y^2}$, $u^+_{\text{vis}} = y^+$) and logarithmic layer expressions ($\omega_{\text{log}} = \frac{\sqrt{k}}{\beta^{*1/4}\kappa y}$, $u^+_{\text{log}} = \frac{1}{\kappa}\ln(E y^+)$) via $\omega_w = \sqrt{\omega_{\text{vis}}^2 + \omega_{\text{log}}^2}$ and blended shear-velocity estimators so predictions degrade gracefully across the buffer layer ($5 < y^+ < 30$).

## 7. Grid Convergence Index (GCI — Implemented in `ok-core::gci`)
Implemented per Celik et al. (2008) / Roache using safety factor $F_s = 1.25$ and minimum refinement factor $r_{21}, r_{32} \ge 1.3$ over representative spacing $h = (V / N)^{1/3}$. Non-monotonic / oscillatory triplets return `ConvergenceType::Unknown` honestly without fabricating an order.
