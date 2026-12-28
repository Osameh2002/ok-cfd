//! Single-source `XY` analytical profile extractor feeding `_profile.csv`, GUI `XY Plots`,
//! and embedded inline `<svg>` charts inside offline printable `HTML` reports so all three
//! outputs share **bit-for-bit identical** numerical coordinates and values.

use ok_mesh::Mesh;

/// Supported engineering `XY` line plot families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XyPlotKind {
    /// Streamwise velocity `u(y)` along the vertical centerline (`x ≈ x_mid`).
    VelocityUY,
    /// Pressure `p(x)` along the horizontal centerline (`y ≈ y_mid`).
    PressureX,
    /// Dimensionless pressure coefficient `Cp(x)` along the bottom wall (or centerline).
    CpX,
    /// Skin-friction coefficient `Cf(x)` along the bottom wall (when turbulence/BFS/FP active).
    CfX,
    /// Local Nusselt number `Nu(y)` along a heated vertical wall (or `Nu(x)` along heated floor).
    NuX,
    /// Transient obstacle drag coefficient time series `Cd(t)`.
    DragCdT,
    /// Transient obstacle lift coefficient time series `Cl(t)`.
    LiftClT,
}

/// One extracted 1D `XY` curve ready for CSV verification, GUI rendering, and HTML `<svg>`.
#[derive(Debug, Clone, PartialEq)]
pub struct XyCurve {
    pub kind: XyPlotKind,
    pub id: &'static str,
    pub title_en: &'static str,
    pub title_fa: &'static str,
    pub x_label: &'static str,
    pub y_label: &'static str,
    /// Strictly finite `[x, y]` sample pairs sorted ascending by `x`.
    pub points: Vec<[f64; 2]>,
}

/// Optional physical metadata unlocking `Cp(x)`, `Cf(x)`, and local `Nu` curves.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProfileExtractContext<'a> {
    pub rho: f64,
    pub mu: f64,
    pub u_ref: f64,
    pub k_cond: f64,
    /// Hot wall temperature (when known) for local `Nu` calculation.
    pub wall_t_hot: Option<f64>,
    /// Cold wall / reference temperature for `dT = max(T_hot - T_cold, 1e-12)`.
    pub wall_t_cold: Option<f64>,
    /// Optional pre-extracted solver `Cf(x)` curve (e.g. from `SstSolver`).
    pub cf_curve: Option<&'a [[f64; 2]]>,
    /// Optional pre-extracted local `Nu` curve.
    pub nu_curve: Option<&'a [[f64; 2]]>,
}

/// Canonical cell/face selection reused identically by `_profile.csv` and `extract_xy_profiles`.
#[derive(Debug, Clone)]
pub struct ProfileSelection {
    /// Cell IDs along `y ≈ y_mid`, sorted ascending by `x`.
    pub centerline_x: Vec<usize>,
    /// Cell IDs along `x ≈ x_mid`, sorted ascending by `y`.
    pub centerline_y: Vec<usize>,
    /// `(face_x, owner_cell_id)` along `bottom_wall`/`wall_bottom`, sorted ascending by `face_x`.
    pub bottom_wall: Vec<(f64, usize)>,
}

/// Select canonical centerline and bottom-wall cell/face indices from any finalized [`Mesh`].
#[must_use]
pub fn select_centerline_and_wall(mesh: &Mesh) -> ProfileSelection {
    let nc = mesh.n_cells;
    if nc == 0 {
        return ProfileSelection {
            centerline_x: Vec::new(),
            centerline_y: Vec::new(),
            bottom_wall: Vec::new(),
        };
    }

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for c in 0..nc {
        x_min = x_min.min(mesh.cell_centers_x[c]);
        x_max = x_max.max(mesh.cell_centers_x[c]);
        y_min = y_min.min(mesh.cell_centers_y[c]);
        y_max = y_max.max(mesh.cell_centers_y[c]);
    }
    let x_mid = 0.5 * (x_min + x_max);
    let y_mid = 0.5 * (y_min + y_max);

    let best_dx = (0..nc)
        .map(|c| (mesh.cell_centers_x[c] - x_mid).abs())
        .fold(f64::INFINITY, f64::min);
    let best_dy = (0..nc)
        .map(|c| (mesh.cell_centers_y[c] - y_mid).abs())
        .fold(f64::INFINITY, f64::min);
    let x_band = (best_dx + 1e-6 * (x_max - x_min).max(1.0)).max(1e-9);
    let y_band = (best_dy + 1e-6 * (y_max - y_min).max(1.0)).max(1e-9);

    let mut centerline_x: Vec<usize> = (0..nc)
        .filter(|&c| (mesh.cell_centers_y[c] - y_mid).abs() <= y_band)
        .collect();
    centerline_x.sort_by(|&a, &b| mesh.cell_centers_x[a].total_cmp(&mesh.cell_centers_x[b]));

    let mut centerline_y: Vec<usize> = (0..nc)
        .filter(|&c| (mesh.cell_centers_x[c] - x_mid).abs() <= x_band)
        .collect();
    centerline_y.sort_by(|&a, &b| mesh.cell_centers_y[a].total_cmp(&mesh.cell_centers_y[b]));

    let mut bottom_wall: Vec<(f64, usize)> = Vec::new();
    for patch in &mesh.patches {
        let low = patch.name.to_ascii_lowercase();
        if low == "bottom_wall" || low == "wall_bottom" || low == "wall_outer" {
            for f in patch.start..patch.end {
                bottom_wall.push((mesh.face_centers_x[f], mesh.owner[f]));
            }
        }
    }
    bottom_wall.sort_by(|a, b| a.0.total_cmp(&b.0));

    ProfileSelection {
        centerline_x,
        centerline_y,
        bottom_wall,
    }
}

/// Extract all applicable single-source `XY` curves for a solved snapshot.
#[must_use]
pub fn extract_xy_profiles(
    mesh: &Mesh,
    ux: &[f64],
    uy: &[f64],
    p: &[f64],
    temp: Option<&[f64]>,
    ctx: Option<&ProfileExtractContext<'_>>,
) -> Vec<XyCurve> {
    let nc = mesh.n_cells;
    if nc == 0 || ux.len() != nc || uy.len() != nc || p.len() != nc {
        return Vec::new();
    }
    let sel = select_centerline_and_wall(mesh);
    let mut curves = Vec::new();

    // 1. u(y) along vertical centerline
    let uy_pts: Vec<[f64; 2]> = sel
        .centerline_y
        .iter()
        .map(|&c| [mesh.cell_centers_y[c], ux[c]])
        .filter(|&[x, y]| x.is_finite() && y.is_finite())
        .collect();
    if uy_pts.len() >= 2 {
        curves.push(XyCurve {
            kind: XyPlotKind::VelocityUY,
            id: "u_y",
            title_en: "Centerline Velocity u(y)",
            title_fa: "سرعت خط مرکزی u(y)",
            x_label: "y [m]",
            y_label: "u [m/s]",
            points: uy_pts,
        });
    }

    // 2. p(x) along horizontal centerline
    let px_pts: Vec<[f64; 2]> = sel
        .centerline_x
        .iter()
        .map(|&c| [mesh.cell_centers_x[c], p[c]])
        .filter(|&[x, y]| x.is_finite() && y.is_finite())
        .collect();
    if px_pts.len() >= 2 {
        curves.push(XyCurve {
            kind: XyPlotKind::PressureX,
            id: "p_x",
            title_en: "Centerline Pressure p(x)",
            title_fa: "فشار خط مرکزی p(x)",
            x_label: "x [m]",
            y_label: "p [Pa]",
            points: px_pts,
        });
    }

    // 3. Cp(x) along bottom wall (fallback to horizontal centerline)
    let rho = ctx.map_or(1.0, |c| if c.rho > 0.0 { c.rho } else { 1.0 });
    let u_max = ux
        .iter()
        .zip(uy.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(0.0_f64, f64::max);
    let u_ref = ctx
        .map_or(u_max, |c| if c.u_ref > 1e-12 { c.u_ref } else { u_max })
        .max(1e-6);
    let q_dyn = 0.5 * rho * u_ref * u_ref;
    let cp_raw: Vec<[f64; 2]> = if sel.bottom_wall.len() >= 2 {
        sel.bottom_wall
            .iter()
            .map(|&(xf, c)| [xf, p[c]])
            .filter(|&[x, y]| x.is_finite() && y.is_finite())
            .collect()
    } else {
        sel.centerline_x
            .iter()
            .map(|&c| [mesh.cell_centers_x[c], p[c]])
            .filter(|&[x, y]| x.is_finite() && y.is_finite())
            .collect()
    };
    if cp_raw.len() >= 2 && q_dyn > 0.0 {
        let p_ref = cp_raw[0][1];
        let cp_pts: Vec<[f64; 2]> = cp_raw
            .into_iter()
            .map(|[x, pv]| [x, (pv - p_ref) / q_dyn])
            .collect();
        curves.push(XyCurve {
            kind: XyPlotKind::CpX,
            id: "cp_x",
            title_en: "Wall/Centerline Cp(x)",
            title_fa: "ضریب فشار Cp(x)",
            x_label: "x [m]",
            y_label: "Cp [-]",
            points: cp_pts,
        });
    }

    // 4. Cf(x) along bottom wall when provided by turbulence solver
    if let Some(cf_in) = ctx.and_then(|c| c.cf_curve) {
        let mut pts: Vec<[f64; 2]> = cf_in
            .iter()
            .copied()
            .filter(|&[x, y]| x.is_finite() && y.is_finite())
            .collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if pts.len() >= 2 {
            curves.push(XyCurve {
                kind: XyPlotKind::CfX,
                id: "cf_x",
                title_en: "Skin Friction Cf(x)",
                title_fa: "ضریب اصطکاک دیواره Cf(x)",
                x_label: "x/H or x [m]",
                y_label: "Cf [-]",
                points: pts,
            });
        }
    }

    // 5. Local Nu along heated wall (explicit curve or auto-derived for thermal cases)
    if let Some(nu_in) = ctx.and_then(|c| c.nu_curve) {
        let mut pts: Vec<[f64; 2]> = nu_in
            .iter()
            .copied()
            .filter(|&[x, y]| x.is_finite() && y.is_finite())
            .collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if pts.len() >= 2 {
            curves.push(XyCurve {
                kind: XyPlotKind::NuX,
                id: "nu_x",
                title_en: "Local Nusselt Nu",
                title_fa: "عدد ناسلت محلی Nu",
                x_label: "s [m]",
                y_label: "Nu [-]",
                points: pts,
            });
        }
    } else if let Some(t_vals) = temp {
        if t_vals.len() == nc {
            let t_min = t_vals.iter().copied().fold(f64::INFINITY, f64::min);
            let t_max = t_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let t_hot = ctx.and_then(|c| c.wall_t_hot).unwrap_or(t_max);
            let t_cold = ctx.and_then(|c| c.wall_t_cold).unwrap_or(t_min);
            let dt = (t_hot - t_cold).abs();
            if dt > 1e-9 {
                if let Some(hot_patch) = mesh
                    .patches
                    .iter()
                    .find(|pt| pt.name == "inlet" && pt.face_count() >= 2)
                {
                    let mut y_lo = f64::INFINITY;
                    let mut y_hi = f64::NEG_INFINITY;
                    for &fy in mesh
                        .face_centers_y
                        .iter()
                        .take(hot_patch.end)
                        .skip(hot_patch.start)
                    {
                        y_lo = y_lo.min(fy);
                        y_hi = y_hi.max(fy);
                    }
                    let l_char = (y_hi - y_lo).max(1e-9);
                    let mut pts = Vec::with_capacity(hot_patch.face_count());
                    for f in hot_patch.start..hot_patch.end {
                        let c = mesh.owner[f];
                        let area = mesh.face_area_mag[f].max(1e-30);
                        let nx = mesh.face_areas_x[f] / area;
                        let ny = mesh.face_areas_y[f] / area;
                        let nz = mesh.face_areas_z[f] / area;
                        let dn = ((mesh.face_centers_x[f] - mesh.cell_centers_x[c]) * nx
                            + (mesh.face_centers_y[f] - mesh.cell_centers_y[c]) * ny
                            + (mesh.face_centers_z[f] - mesh.cell_centers_z[c]) * nz)
                            .abs()
                            .max(1e-30);
                        let nu_loc = l_char * (t_hot - t_vals[c]) / (dn * dt);
                        if nu_loc.is_finite() {
                            pts.push([mesh.face_centers_y[f], nu_loc]);
                        }
                    }
                    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    if pts.len() >= 2 {
                        curves.push(XyCurve {
                            kind: XyPlotKind::NuX,
                            id: "nu_x",
                            title_en: "Local Nusselt Nu(y) on Hot Wall",
                            title_fa: "عدد ناسلت محلی Nu(y) روی دیواره گرم",
                            x_label: "y [m]",
                            y_label: "Nu [-]",
                            points: pts,
                        });
                    }
                }
            }
        }
    }

    curves
}
