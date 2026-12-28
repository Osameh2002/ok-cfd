//! Engineering force integration (`Cd`, `Cl`, `St`), internal-flow pressure drop / Darcy
//! friction factor (`ΔP`, `f`), and constant-heat-flux local `h(x)` / `Nu(x)` extractors.

use ok_fvm::ScalarField;
use ok_mesh::Mesh;

use crate::FlowSolution;

/// Instantaneous aerodynamic forces and dimensionless coefficients on an obstacle patch
/// (unit extrusion depth `z = 1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleForces {
    pub fx_pressure: f64,
    pub fy_pressure: f64,
    pub fx_viscous: f64,
    pub fy_viscous: f64,
    pub fx_total: f64,
    pub fy_total: f64,
    pub cd: f64,
    pub cl: f64,
}

/// One time-series sample of integrated drag and lift on an obstacle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceSample {
    pub t: f64,
    pub cd: f64,
    pub cl: f64,
    pub fx: f64,
    pub fy: f64,
}

/// Summary statistics from a transient vortex-shedding force history.
#[derive(Debug, Clone, PartialEq)]
pub struct VortexMetrics {
    pub cd_mean: f64,
    pub cl_mean: f64,
    pub cl_amp: f64,
    pub strouhal: Option<f64>,
    pub n_cycles: usize,
    /// Stability indicator: `Cl_amp(last half of analysis window) / Cl_amp(first half)`.
    /// Values `>= 0.85` indicate a self-sustained limit cycle (not decaying).
    pub decay_ratio: Option<f64>,
    pub status_note: String,
}

/// Internal-flow pressure drop and Darcy friction factor (`D_h = 2H` for 2D parallel plates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DarcyMetrics {
    pub p_in_avg: f64,
    pub p_out_avg: f64,
    pub delta_p: f64,
    pub u_mean: f64,
    pub length: f64,
    pub d_h: f64,
    pub re_dh: f64,
    pub f_darcy: f64,
    pub f_laminar_plates: f64,
}

/// Local wall convection result for a constant-heat-flux (`q'' [W/m^2]`) channel wall.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalConvectionSample {
    pub x: f64,
    pub t_wall: f64,
    pub t_bulk: f64,
    pub h: f64,
    pub nu: f64,
}

/// Integrate pressure + viscous shear force exerted **by the fluid onto `patch_name`**
/// (remember `mesh.face_areas_*` points outward from fluid into the solid patch).
#[must_use]
pub fn compute_patch_forces(
    mesh: &Mesh,
    patch_name: &str,
    rho: f64,
    mu: f64,
    u_ref: f64,
    d_char: f64,
    sol: &FlowSolution,
) -> Option<ObstacleForces> {
    let patch = mesh.patches.iter().find(|p| p.name == patch_name)?;
    let mut fx_p = 0.0_f64;
    let mut fy_p = 0.0_f64;
    let mut fx_v = 0.0_f64;
    let mut fy_v = 0.0_f64;

    for f in patch.start..patch.end {
        let c = mesh.owner[f];
        let sx = mesh.face_areas_x[f];
        let sy = mesh.face_areas_y[f];
        let area = mesh.face_area_mag[f].max(1e-30);
        let nx = sx / area;
        let ny = sy / area;
        let nz = mesh.face_areas_z[f] / area;

        // Pressure force exerted by fluid on solid face: +p * S_f (S_f points into solid).
        let p_c = sol.pressure.values[c];
        fx_p += p_c * sx;
        fy_p += p_c * sy;

        // Viscous shear traction exerted by fluid on stationary solid: mu * u_tangential / d_n.
        let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
            + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
            + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
            .abs()
            .max(1e-30);
        let ux = sol.velocity.x[c];
        let uy = sol.velocity.y[c];
        let un = ux * nx + uy * ny;
        let tx = ux - un * nx;
        let ty = uy - un * ny;
        let coeff = mu * area / dn;
        fx_v += coeff * tx;
        fy_v += coeff * ty;
    }

    let fx_total = fx_p + fx_v;
    let fy_total = fy_p + fy_v;
    let q_area = 0.5 * rho * u_ref * u_ref * d_char;
    let (cd, cl) = if q_area > 1e-30 {
        (fx_total / q_area, fy_total / q_area)
    } else {
        (0.0, 0.0)
    };
    Some(ObstacleForces {
        fx_pressure: fx_p,
        fy_pressure: fy_p,
        fx_viscous: fx_v,
        fy_viscous: fy_v,
        fx_total,
        fy_total,
        cd,
        cl,
    })
}

/// Analyze a time series of `(t, Cd, Cl)` samples (discarding `transient_frac` at the start)
/// to compute `Cd_mean`, `Cl_mean`, `Cl_amp`, and Strouhal number `St = f * D / U_ref` via
/// linearly interpolated upward zero crossings of `Cl(t) - Cl_mean`.
#[must_use]
pub fn compute_strouhal_and_metrics(
    samples: &[ForceSample],
    d_char: f64,
    u_ref: f64,
    transient_frac: f64,
) -> VortexMetrics {
    if samples.len() < 4 || d_char <= 0.0 || u_ref <= 0.0 {
        return VortexMetrics {
            cd_mean: samples.last().map_or(0.0, |s| s.cd),
            cl_mean: samples.last().map_or(0.0, |s| s.cl),
            cl_amp: 0.0,
            strouhal: None,
            n_cycles: 0,
            decay_ratio: None,
            status_note: "Insufficient samples to compute Strouhal number.".to_owned(),
        };
    }

    let skip = ((samples.len() as f64) * transient_frac.clamp(0.0, 0.8)).floor() as usize;
    let win = &samples[skip.min(samples.len() - 2)..];
    let n = win.len() as f64;
    let cd_mean = win.iter().map(|s| s.cd).sum::<f64>() / n;
    let cl_mean = win.iter().map(|s| s.cl).sum::<f64>() / n;
    let cl_min = win.iter().map(|s| s.cl).fold(f64::INFINITY, f64::min);
    let cl_max = win.iter().map(|s| s.cl).fold(f64::NEG_INFINITY, f64::max);
    let cl_amp = 0.5 * (cl_max - cl_min);
    let decay_ratio = if win.len() >= 12 {
        let mid = win.len() / 2;
        let first_half = &win[..mid];
        let last_half = &win[mid..];
        let a1 = 0.5
            * (first_half
                .iter()
                .map(|s| s.cl)
                .fold(f64::NEG_INFINITY, f64::max)
                - first_half
                    .iter()
                    .map(|s| s.cl)
                    .fold(f64::INFINITY, f64::min));
        let a2 = 0.5
            * (last_half
                .iter()
                .map(|s| s.cl)
                .fold(f64::NEG_INFINITY, f64::max)
                - last_half.iter().map(|s| s.cl).fold(f64::INFINITY, f64::min));
        if a1 > 1e-12 {
            Some(a2 / a1)
        } else {
            None
        }
    } else {
        None
    };

    if cl_amp < 1e-6 {
        return VortexMetrics {
            cd_mean,
            cl_mean,
            cl_amp,
            strouhal: None,
            n_cycles: 0,
            decay_ratio,
            status_note:
                "Simulation window too short or flow steady: no sustained Cl oscillation developed yet."
                    .to_owned(),
        };
    }

    let mut crossings = Vec::new();
    for w in win.windows(2) {
        let y0 = w[0].cl - cl_mean;
        let y1 = w[1].cl - cl_mean;
        if y0 < 0.0 && y1 >= 0.0 && (y1 - y0).abs() > 1e-18 {
            let t_cross = w[0].t + (-y0 / (y1 - y0)) * (w[1].t - w[0].t);
            crossings.push(t_cross);
        }
    }

    if crossings.len() >= 2 {
        let mut sum_dt = 0.0_f64;
        for w in crossings.windows(2) {
            sum_dt += w[1] - w[0];
        }
        let n_cycles = crossings.len() - 1;
        let period = sum_dt / n_cycles as f64;
        if period > 1e-15 && period.is_finite() {
            let freq = 1.0 / period;
            let st = freq * d_char / u_ref;
            let dr_note =
                decay_ratio.map_or_else(String::new, |dr| format!(", decay_ratio={dr:.3}"));
            return VortexMetrics {
                cd_mean,
                cl_mean,
                cl_amp,
                strouhal: Some(st),
                n_cycles,
                decay_ratio,
                status_note: format!(
                    "Detected {n_cycles} shedding cycle(s); T={period:.4} s, f={freq:.4} Hz{dr_note}."
                ),
            };
        }
    }

    VortexMetrics {
        cd_mean,
        cl_mean,
        cl_amp,
        strouhal: None,
        n_cycles: 0,
        decay_ratio,
        status_note:
            "Oscillation visible, but window too short for >= 2 upward zero-crossings to extract St."
                .to_owned(),
    }
}

/// Compute area-weighted pressure drop `ΔP = p_in_avg - p_out_avg` and Darcy friction factor
/// `f = ΔP * D_h / (0.5 * rho * u_mean^2 * L)` on an internal channel/duct mesh.
#[must_use]
pub fn compute_pressure_drop_and_darcy_f(
    mesh: &Mesh,
    sol: &FlowSolution,
    rho: f64,
    mu: f64,
    d_h: f64,
) -> Option<DarcyMetrics> {
    let inlet = mesh.patches.iter().find(|p| p.name == "inlet")?;
    let outlet = mesh.patches.iter().find(|p| p.name == "outlet")?;

    let mut a_in = 0.0_f64;
    let mut p_in_num = 0.0_f64;
    let mut m_in = 0.0_f64;
    let mut x_in_sum = 0.0_f64;
    for f in inlet.start..inlet.end {
        let a = mesh.face_area_mag[f];
        a_in += a;
        p_in_num += sol.pressure.values[mesh.owner[f]] * a;
        m_in += (-sol.mass_flux[f]).max(0.0);
        x_in_sum += mesh.face_centers_x[f] * a;
    }

    let mut a_out = 0.0_f64;
    let mut p_out_num = 0.0_f64;
    let mut x_out_sum = 0.0_f64;
    for f in outlet.start..outlet.end {
        let a = mesh.face_area_mag[f];
        a_out += a;
        p_out_num += sol.pressure.values[mesh.owner[f]] * a;
        x_out_sum += mesh.face_centers_x[f] * a;
    }

    if a_in <= 1e-30 || a_out <= 1e-30 {
        return None;
    }
    let p_in_avg = p_in_num / a_in;
    let p_out_avg = p_out_num / a_out;
    let delta_p = p_in_avg - p_out_avg;
    let u_mean = if m_in > 1e-30 {
        m_in / (rho * a_in)
    } else {
        let mut u_sum = 0.0_f64;
        for f in inlet.start..inlet.end {
            let c = mesh.owner[f];
            let um = (sol.velocity.x[c].powi(2) + sol.velocity.y[c].powi(2)).sqrt();
            u_sum += um * mesh.face_area_mag[f];
        }
        u_sum / a_in
    };
    let length = ((x_out_sum / a_out) - (x_in_sum / a_in)).abs();
    if u_mean <= 1e-15 || length <= 1e-15 || d_h <= 1e-15 || mu <= 1e-30 {
        return None;
    }
    let re_dh = rho * u_mean * d_h / mu;
    let f_darcy = delta_p * d_h / (0.5 * rho * u_mean * u_mean * length);
    let f_laminar_plates = if mesh.axisym.is_some() {
        64.0 / re_dh
    } else {
        96.0 / re_dh
    };
    Some(DarcyMetrics {
        p_in_avg,
        p_out_avg,
        delta_p,
        u_mean,
        length,
        d_h,
        re_dh,
        f_darcy,
        f_laminar_plates,
    })
}

/// Compute net full `2*pi`-revolved inlet and outlet mass flow rates (`kg/s`) on an axisymmetric
/// 1-radian wedge mesh: `m_in = 2*pi * sum_in (-mass_flux[f])`, `m_out = 2*pi * sum_out mass_flux[f]`
/// (signed net flux so local diffuser outlet backflow is accounted for accurately).
#[must_use]
pub fn compute_axisym_mass_flow_rates(mesh: &Mesh, sol: &FlowSolution) -> Option<(f64, f64)> {
    let inlet = mesh.patches.iter().find(|p| p.name == "inlet")?;
    let outlet = mesh.patches.iter().find(|p| p.name == "outlet")?;
    let mut m_in = 0.0_f64;
    for &mf in &sol.mass_flux[inlet.start..inlet.end] {
        m_in += -mf;
    }
    let mut m_out = 0.0_f64;
    for &mf in &sol.mass_flux[outlet.start..outlet.end] {
        m_out += mf;
    }
    let two_pi = std::f64::consts::TAU;
    Some((m_in * two_pi, m_out * two_pi))
}

/// Extract local convection coefficient `h(x)` and Nusselt number `Nu(x) = h(x) * D_h / k`
/// along a constant-heat-flux (`q'' [W/m^2]`) channel wall using the exact mass-flux-weighted
/// cross-sectional bulk fluid temperature `T_bulk(x)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_local_h_and_nu_heat_flux(
    mesh: &Mesh,
    wall_patch_name: &str,
    q_flux_w_m2: f64,
    k_cond: f64,
    d_h: f64,
    sol: &FlowSolution,
    t_field: &ScalarField,
) -> Vec<LocalConvectionSample> {
    let Some(wall) = mesh.patches.iter().find(|p| p.name == wall_patch_name) else {
        return Vec::new();
    };
    if q_flux_w_m2.abs() <= 1e-30 || k_cond <= 1e-30 || d_h <= 1e-30 {
        return Vec::new();
    }

    // Collect distinct axial wall face centers and estimate column half-width.
    let mut xs: Vec<f64> = (wall.start..wall.end)
        .map(|f| mesh.face_centers_x[f])
        .collect();
    xs.sort_by(f64::total_cmp);
    let mut min_dx = f64::INFINITY;
    for w in xs.windows(2) {
        let gap = w[1] - w[0];
        if gap > 1e-12 && gap < min_dx {
            min_dx = gap;
        }
    }
    let x_tol = if min_dx.is_finite() {
        0.49 * min_dx
    } else {
        1e-6
    };

    let mut out = Vec::with_capacity(wall.face_count());
    for f in wall.start..wall.end {
        let xf = mesh.face_centers_x[f];
        let c = mesh.owner[f];
        let area = mesh.face_area_mag[f].max(1e-30);
        let nx = mesh.face_areas_x[f] / area;
        let ny = mesh.face_areas_y[f] / area;
        let nz = mesh.face_areas_z[f] / area;
        let dn = ((xf - mesh.cell_centers_x[c]) * nx
            + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
            + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
            .abs()
            .max(1e-30);

        // Wall temperature from Fourier's law: q'' = k * (T_w - T_P) / d_n => T_w = T_P + q''*d_n/k
        let t_wall = t_field.values[c] + q_flux_w_m2 * dn / k_cond;

        // Cross-sectional bulk mean temperature weighted by |u_x| * cell_volume (proxy for u * dy)
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for ci in 0..mesh.n_cells {
            if (mesh.cell_centers_x[ci] - xf).abs() <= x_tol {
                let w = sol.velocity.x[ci].max(0.0) * mesh.cell_volumes[ci];
                num += w * t_field.values[ci];
                den += w;
            }
        }
        if den <= 1e-30 {
            continue;
        }
        let t_bulk = num / den;
        let dt = t_wall - t_bulk;
        if dt.abs() <= 1e-12 {
            continue;
        }
        let h = q_flux_w_m2 / dt;
        let nu = h * d_h / k_cond;
        if h.is_finite() && nu.is_finite() {
            out.push(LocalConvectionSample {
                x: xf,
                t_wall,
                t_bulk,
                h,
                nu,
            });
        }
    }
    out.sort_by(|a, b| a.x.total_cmp(&b.x));
    out
}

/// One airfoil surface distribution sample (`upper` or `lower`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirfoilSurfaceSample {
    pub x_over_c: f64,
    pub y_over_c: f64,
    pub is_upper: bool,
    pub cp: f64,
    pub cf: f64,
}

/// Wind-axis aerodynamic force/moment decomposition and surface distributions on `airfoil`.
#[derive(Debug, Clone, PartialEq)]
pub struct AirfoilAeroMetrics {
    pub aoa_deg: f64,
    pub fx_pressure: f64,
    pub fy_pressure: f64,
    pub fx_viscous: f64,
    pub fy_viscous: f64,
    pub cl: f64,
    pub cd: f64,
    pub cd_pressure: f64,
    pub cd_viscous: f64,
    /// Quarter-chord pitching moment coefficient about `(0.25*c, 0)` (nose-up positive).
    pub cm_c4: f64,
    /// Lift-to-drag ratio `Cl / Cd` (`None` if `Cd <= 1e-12`).
    pub l_over_d: Option<f64>,
    pub surface_samples: Vec<AirfoilSurfaceSample>,
}

/// Integrate pressure + viscous forces on patch `patch_name` (default `"airfoil"`), project
/// onto wind axes at angle of attack `aoa_deg`, compute quarter-chord pitching moment `Cm,c/4`
/// (standard aerospace **nose-up positive** convention: `M_z = (r_x) F_y - (r_y) F_x` reversed
/// so CCW pitching moment about LE-to-TE `+x` gives positive nose-up moment:
/// `M_nose_up = -((x - 0.25*c) * F_y - y * F_x)`), and extract `Cp(x/c)` + `Cf(x/c)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_airfoil_wind_axis_metrics(
    mesh: &Mesh,
    patch_name: &str,
    rho: f64,
    mu: f64,
    u_inf: f64,
    chord: f64,
    aoa_deg: f64,
    sol: &FlowSolution,
    p_inf: f64,
    mu_eff_cell: Option<&[f64]>,
) -> Option<AirfoilAeroMetrics> {
    let patch = mesh.patches.iter().find(|p| p.name == patch_name)?;
    let q_inf = (0.5 * rho * u_inf * u_inf).max(1e-30);
    let ref_area = chord.max(1e-12); // unit extrusion depth `z = 1.0`
    let alpha = aoa_deg.to_radians();
    let ca = alpha.cos();
    let sa = alpha.sin();
    let x_c4 = 0.25 * chord;

    let mut fx_p = 0.0_f64;
    let mut fy_p = 0.0_f64;
    let mut fx_v = 0.0_f64;
    let mut fy_v = 0.0_f64;
    let mut m_nose_up = 0.0_f64;
    let mut samples = Vec::with_capacity(patch.face_count());

    for f in patch.start..patch.end {
        let c = mesh.owner[f];
        let sx = mesh.face_areas_x[f];
        let sy = mesh.face_areas_y[f];
        let area = mesh.face_area_mag[f].max(1e-30);
        let nx = sx / area;
        let ny = sy / area;
        let nz = mesh.face_areas_z[f] / area;

        // Pressure force exerted by fluid onto solid wall face: +p * S_f (S_f points into body).
        let p_gauge = sol.pressure.values[c] - p_inf;
        let dfx_p = p_gauge * sx;
        let dfy_p = p_gauge * sy;
        fx_p += dfx_p;
        fy_p += dfy_p;

        let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
            + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
            + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
            .abs()
            .max(1e-30);
        let ux = sol.velocity.x[c];
        let uy = sol.velocity.y[c];
        let un = ux * nx + uy * ny;
        let tx = ux - un * nx;
        let ty = uy - un * ny;
        let mu_f = mu_eff_cell
            .and_then(|arr| arr.get(c).copied())
            .unwrap_or(mu);
        let coeff = mu_f * area / dn;
        let dfx_v = coeff * tx;
        let dfy_v = coeff * ty;
        fx_v += dfx_v;
        fy_v += dfy_v;

        let rx = mesh.face_centers_x[f] - x_c4;
        let ry = mesh.face_centers_y[f];
        let dfx = dfx_p + dfx_v;
        let dfy = dfy_p + dfy_v;
        // Nose-up positive about quarter-chord: upward force (+y) ahead of c/4 (rx < 0) => +M.
        m_nose_up += ry * dfx - rx * dfy;

        // Tangential skin friction coefficient aligned with local chord direction.
        let t_mag = (tx * tx + ty * ty).sqrt();
        let tau_w = mu_f * t_mag / dn;
        let sign_cf = if tx >= 0.0 { 1.0 } else { -1.0 };
        let is_upper = ny < 0.0; // S_f points INTO airfoil: upper face normal points downward (-y).
        samples.push(AirfoilSurfaceSample {
            x_over_c: mesh.face_centers_x[f] / ref_area,
            y_over_c: mesh.face_centers_y[f] / ref_area,
            is_upper,
            cp: p_gauge / q_inf,
            cf: sign_cf * tau_w / q_inf,
        });
    }
    samples.sort_by(|a, b| {
        b.is_upper
            .cmp(&a.is_upper)
            .then_with(|| a.x_over_c.total_cmp(&b.x_over_c))
    });

    let fd_p = fx_p * ca + fy_p * sa;
    let fd_v = fx_v * ca + fy_v * sa;
    let fx_tot = fx_p + fx_v;
    let fy_tot = fy_p + fy_v;
    let fl = -fx_tot * sa + fy_tot * ca;
    let cd_p = fd_p / (q_inf * ref_area);
    let cd_v = fd_v / (q_inf * ref_area);
    let cd = cd_p + cd_v;
    let cl = fl / (q_inf * ref_area);
    let cm_c4 = m_nose_up / (q_inf * ref_area * ref_area);
    let l_over_d = if cd > 1e-12 { Some(cl / cd) } else { None };

    Some(AirfoilAeroMetrics {
        aoa_deg,
        fx_pressure: fx_p,
        fy_pressure: fy_p,
        fx_viscous: fx_v,
        fy_viscous: fy_v,
        cl,
        cd,
        cd_pressure: cd_p,
        cd_viscous: cd_v,
        cm_c4,
        l_over_d,
        surface_samples: samples,
    })
}
