//! Clean-Room engineering post-processing engine (zero extra dependencies):
//! - Derived cell fields: vorticity `omega_z = dv/dx - du/dy` (WLS gradient) & dynamic pressure `q = 0.5*rho*|u|^2`
//! - Discrete contour bands (`Smooth` vs `8` / `12` / `16` isobands with isoline edges)
//! - Fast spatial-grid **RK2 (Midpoint)** `Streamlines` with smart inlet + interior/recirculation seeding
//! - Custom **`Cut-Line / Rake`** sampler (`10..=200` points), `XY` curve converter, CSV exporter, and offline `<svg>` / HTML emitter.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use egui::{Color32, Painter, Pos2, Rect, Stroke};
use ok_core::CoreError;
use ok_fvm::WlsGradient;
use ok_io::{ReportLang, XyCurve, XyPlotKind};
use ok_mesh::Mesh;

use crate::ui::theme::Palette;
use crate::viewport::{cell_2d_ring_pub, point_in_poly_pub, FieldSnapshot, ViewTransform};

/// Contour rendering style (`Smooth` continuous vs discrete `Bands(8 | 12 | 16)` with isolines).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContourStyle {
    #[default]
    Smooth,
    Bands(usize),
}

impl ContourStyle {
    #[must_use]
    pub const fn band_count(self) -> Option<usize> {
        match self {
            Self::Smooth => None,
            Self::Bands(n) => Some(n),
        }
    }

    #[must_use]
    pub const fn is_smooth(self) -> bool {
        matches!(self, Self::Smooth)
    }
}

/// Compute 2D out-of-plane vorticity `omega_z = dv/dx - du/dy` [1/s] using `ok-fvm` WLS gradients.
#[must_use]
pub fn compute_vorticity_z(mesh: &Mesh, ux: &[f64], uy: &[f64]) -> Vec<f64> {
    let nc = mesh.n_cells;
    if nc == 0 || ux.len() != nc || uy.len() != nc {
        return vec![0.0; nc];
    }
    let mask = vec![false; mesh.patches.len()];
    let wls = WlsGradient::new(mesh, &mask);
    let mut dux = vec![0.0_f64; nc];
    let mut duy = vec![0.0_f64; nc];
    let mut duz = vec![0.0_f64; nc];
    let mut dvx = vec![0.0_f64; nc];
    let mut dvy = vec![0.0_f64; nc];
    let mut dvz = vec![0.0_f64; nc];
    wls.compute_with_mode(mesh, ux, |_| None, &mut dux, &mut duy, &mut duz, false);
    wls.compute_with_mode(mesh, uy, |_| None, &mut dvx, &mut dvy, &mut dvz, false);
    (0..nc)
        .map(|c| {
            let w = dvx[c] - duy[c];
            if w.is_finite() {
                w
            } else {
                0.0
            }
        })
        .collect()
}

/// Compute dynamic pressure `q = 0.5 * rho * (u^2 + v^2)` [Pa].
#[must_use]
pub fn compute_dynamic_pressure(ux: &[f64], uy: &[f64], rho: f64) -> Vec<f64> {
    let r = if rho.is_finite() && rho > 0.0 {
        rho
    } else {
        1.0
    };
    ux.iter()
        .zip(uy.iter())
        .map(|(&u, &v)| {
            let q = 0.5 * r * (u * u + v * v);
            if q.is_finite() {
                q
            } else {
                0.0
            }
        })
        .collect()
}

/// Uniform 2D acceleration grid indexing cell polygons for fast streamline & rake lookup.
pub struct SpatialGrid2D {
    x_min: f64,
    y_min: f64,
    dx: f64,
    dy: f64,
    nx: usize,
    ny: usize,
    buckets: Vec<Vec<usize>>,
    rings: Vec<Vec<(f64, f64)>>,
}

impl SpatialGrid2D {
    #[must_use]
    pub fn build(snap: &FieldSnapshot) -> Self {
        let m = &snap.mesh;
        let nc = m.n_cells;
        let side = ((nc as f64).sqrt().ceil() as usize).clamp(8, 48);
        let nx = side;
        let ny = side;
        let x_span = (snap.x_max - snap.x_min).max(1e-9);
        let y_span = (snap.y_max - snap.y_min).max(1e-9);
        let dx = x_span / nx as f64;
        let dy = y_span / ny as f64;
        let mut buckets = vec![Vec::new(); nx * ny];
        let mut rings = Vec::with_capacity(nc);

        for c in 0..nc {
            let ring = cell_2d_ring_pub(m, c);
            let mut bx0 = f64::INFINITY;
            let mut bx1 = f64::NEG_INFINITY;
            let mut by0 = f64::INFINITY;
            let mut by1 = f64::NEG_INFINITY;
            for &(x, y) in &ring {
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
            if bx0.is_finite() {
                let ix0 =
                    (((bx0 - snap.x_min) / dx).floor() as isize).clamp(0, nx as isize - 1) as usize;
                let ix1 =
                    (((bx1 - snap.x_min) / dx).floor() as isize).clamp(0, nx as isize - 1) as usize;
                let iy0 =
                    (((by0 - snap.y_min) / dy).floor() as isize).clamp(0, ny as isize - 1) as usize;
                let iy1 =
                    (((by1 - snap.y_min) / dy).floor() as isize).clamp(0, ny as isize - 1) as usize;
                for iy in iy0..=iy1 {
                    for ix in ix0..=ix1 {
                        buckets[iy * nx + ix].push(c);
                    }
                }
            }
            rings.push(ring);
        }

        Self {
            x_min: snap.x_min,
            y_min: snap.y_min,
            dx,
            dy,
            nx,
            ny,
            buckets,
            rings,
        }
    }

    /// Find enclosing fluid cell ID (returns `None` outside mesh or inside solid cutouts).
    #[must_use]
    pub fn find_cell(&self, wx: f64, wy: f64) -> Option<usize> {
        if !wx.is_finite() || !wy.is_finite() {
            return None;
        }
        if wx < self.x_min || wy < self.y_min {
            return None;
        }
        let ix = ((wx - self.x_min) / self.dx).floor() as isize;
        let iy = ((wy - self.y_min) / self.dy).floor() as isize;
        if ix < 0 || iy < 0 || ix >= self.nx as isize || iy >= self.ny as isize {
            return None;
        }
        let bucket = &self.buckets[iy as usize * self.nx + ix as usize];
        bucket
            .iter()
            .find(|&&c| point_in_poly_pub(wx, wy, &self.rings[c]))
            .copied()
    }

    /// Smooth IDW velocity interpolation inside fluid domain (respects cutouts & walls).
    #[must_use]
    pub fn sample_velocity(&self, snap: &FieldSnapshot, wx: f64, wy: f64) -> Option<(f64, f64)> {
        let home = self.find_cell(wx, wy)?;
        let ix = (((wx - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1);
        let iy = (((wy - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1);
        let mut sw = 0.0_f64;
        let mut su = 0.0_f64;
        let mut sv = 0.0_f64;
        let r2_max = (1.6 * self.dx.max(self.dy)).powi(2);

        let mut seen_home = false;
        for jy in (iy - 1).max(0)..=(iy + 1).min(self.ny as isize - 1) {
            for jx in (ix - 1).max(0)..=(ix + 1).min(self.nx as isize - 1) {
                for &c in &self.buckets[jy as usize * self.nx + jx as usize] {
                    if c == home {
                        if seen_home {
                            continue;
                        }
                        seen_home = true;
                    }
                    let d2 = (wx - snap.mesh.cell_centers_x[c]).powi(2)
                        + (wy - snap.mesh.cell_centers_y[c]).powi(2);
                    if d2 > r2_max && c != home {
                        continue;
                    }
                    let w = 1.0 / (d2 + 1e-12);
                    sw += w;
                    su += w * snap.ux[c];
                    sv += w * snap.uy[c];
                }
            }
        }
        if sw <= 0.0 {
            Some((snap.ux[home], snap.uy[home]))
        } else {
            let u = su / sw;
            let v = sv / sw;
            if u.is_finite() && v.is_finite() {
                Some((u, v))
            } else {
                None
            }
        }
    }
}

fn has_inlet_patch(mesh: &Mesh) -> bool {
    mesh.patches.iter().any(|p| {
        let low = p.name.to_ascii_lowercase();
        (low.contains("inlet") || low.contains("inflow")) && p.end > p.start
    })
}

/// Trace smooth 2D streamlines with **RK2 (Midpoint)** integration and smart seeding.
///
/// Open flows seed perpendicular to the inlet plus wake/recirculation interior points;
/// closed cavities seed an interior grid both forward and backward to show full eddies.
#[must_use]
pub fn trace_streamlines(snap: &FieldSnapshot, max_lines: usize) -> Vec<Vec<(f64, f64)>> {
    let m = &snap.mesh;
    if m.n_cells == 0 || snap.ux.len() != m.n_cells || snap.uy.len() != m.n_cells {
        return Vec::new();
    }
    let u_max = snap
        .ux
        .iter()
        .zip(snap.uy.iter())
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .fold(0.0_f64, f64::max);
    if !u_max.is_finite() || u_max <= 1e-12 {
        return Vec::new();
    }

    let grid = SpatialGrid2D::build(snap);
    let lx = (snap.x_max - snap.x_min).max(1e-9);
    let ly = (snap.y_max - snap.y_min).max(1e-9);
    let h_est = ((lx * ly) / (m.n_cells.max(1) as f64)).sqrt();
    let ds = (0.45 * h_est).clamp(lx.min(ly) * 0.004, lx.max(ly) * 0.03);
    let v_stop = 1e-5 * u_max;
    let max_steps = 260_usize;

    let mut seeds: Vec<(f64, f64, bool)> = Vec::new();
    if has_inlet_patch(m) {
        // Perpendicular inlet rake (12 evenly spaced points slightly inside inlet edge)
        let n_in = 12_usize.min(max_lines.max(4));
        for k in 0..n_in {
            let fy = (k as f64 + 0.5) / n_in as f64;
            let sy = snap.y_min + fy * ly;
            let sx = snap.x_min + 0.015 * lx;
            if grid.find_cell(sx, sy).is_some() {
                seeds.push((sx, sy, false));
            }
        }
        // Wake / recirculation zone seeds (captures BFS eddy and obstacle wake!)
        for ix in 0..4 {
            for iy in 0..3 {
                let sx = snap.x_min + (0.20 + 0.22 * ix as f64) * lx;
                let sy = snap.y_min + (0.14 + 0.36 * iy as f64) * ly;
                if grid.find_cell(sx, sy).is_some() {
                    seeds.push((sx, sy, true));
                }
            }
        }
    } else {
        // Closed cavity / De Vahl Davis: uniform interior bidirectional seeding
        for iy in 0..5 {
            for ix in 0..5 {
                let sx = snap.x_min + (ix as f64 + 0.5) / 5.0 * lx;
                let sy = snap.y_min + (iy as f64 + 0.5) / 5.0 * ly;
                if grid.find_cell(sx, sy).is_some() {
                    seeds.push((sx, sy, true));
                }
            }
        }
    }

    let trace_dir = |x0: f64, y0: f64, sign: f64| -> Vec<(f64, f64)> {
        let mut pts = Vec::with_capacity(64);
        let mut x = x0;
        let mut y = y0;
        pts.push((x, y));
        for _ in 0..max_steps {
            let Some((u1, v1)) = grid.sample_velocity(snap, x, y) else {
                break;
            };
            let s1 = (u1 * u1 + v1 * v1).sqrt();
            if !s1.is_finite() || s1 < v_stop {
                break;
            }
            let mx = x + sign * 0.5 * ds * (u1 / s1);
            let my = y + sign * 0.5 * ds * (v1 / s1);
            let Some((u2, v2)) = grid.sample_velocity(snap, mx, my) else {
                break;
            };
            let s2 = (u2 * u2 + v2 * v2).sqrt();
            if !s2.is_finite() || s2 < v_stop {
                break;
            }
            let nx = x + sign * ds * (u2 / s2);
            let ny = y + sign * ds * (v2 / s2);
            if !nx.is_finite() || !ny.is_finite() || grid.find_cell(nx, ny).is_none() {
                break;
            }
            let step2 = (nx - x).powi(2) + (ny - y).powi(2);
            if step2 < (0.05 * ds).powi(2) {
                break;
            }
            pts.push((nx, ny));
            x = nx;
            y = ny;
        }
        pts
    };

    let mut lines = Vec::new();
    for (sx, sy, bidir) in seeds {
        if lines.len() >= max_lines {
            break;
        }
        let fwd = trace_dir(sx, sy, 1.0);
        let combined = if bidir {
            let mut bwd = trace_dir(sx, sy, -1.0);
            bwd.reverse();
            if !bwd.is_empty() {
                bwd.pop();
            }
            bwd.extend(fwd);
            bwd
        } else {
            fwd
        };
        if combined.len() >= 3 {
            lines.push(combined);
        }
    }
    lines
}

/// Paint computed streamlines onto the CAD viewport with theme-aware contrast and subtle arrowheads.
pub fn paint_streamlines(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    lines: &[Vec<(f64, f64)>],
    pal: &Palette,
) {
    let col = if pal.mode.is_dark() {
        Color32::from_rgba_unmultiplied(248, 250, 252, 200)
    } else {
        Color32::from_rgba_unmultiplied(15, 23, 42, 195)
    };
    let stroke = Stroke::new(1.3_f32, col);
    for line in lines {
        if line.len() < 2 {
            continue;
        }
        let pts: Vec<Pos2> = line
            .iter()
            .map(|&(x, y)| transform.world_to_screen(canvas_rect, x, y))
            .collect();
        painter.add(egui::Shape::line(pts.clone(), stroke));
        // Add tiny direction chevron near the midpoint for readability.
        let mid = pts.len() / 2;
        if mid >= 1 && mid < pts.len() {
            let a = pts[mid - 1];
            let b = pts[mid];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len = (dx * dx + dy * dy).sqrt();
            if len > 2.0 {
                let ux = dx / len;
                let uy = dy / len;
                let head = 5.0_f32;
                let wing = 2.6_f32;
                let p1 = Pos2::new(b.x - head * ux - wing * uy, b.y - head * uy + wing * ux);
                let p2 = Pos2::new(b.x - head * ux + wing * uy, b.y - head * uy - wing * ux);
                painter.line_segment([b, p1], stroke);
                painter.line_segment([b, p2], stroke);
            }
        }
    }
}

/// Quick presets for the `Cut-Line / Rake` sampling tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutLinePreset {
    HorizontalCenter,
    VerticalCenter,
    BehindStepXH3,
}

/// User-editable specification for a 2D cut-line rake.
#[derive(Debug, Clone, PartialEq)]
pub struct CutLineSpec {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
    pub n_samples: usize,
    pub active: bool,
}

impl Default for CutLineSpec {
    fn default() -> Self {
        Self {
            x1: 0.5,
            y1: 0.0,
            x2: 0.5,
            y2: 0.1,
            n_samples: 50,
            active: false,
        }
    }
}

impl CutLineSpec {
    /// Configure coordinates from a quick preset matching the active snapshot bounds.
    pub fn apply_preset(&mut self, preset: CutLinePreset, snap: &FieldSnapshot) {
        let lx = (snap.x_max - snap.x_min).max(1e-9);
        let ly = (snap.y_max - snap.y_min).max(1e-9);
        match preset {
            CutLinePreset::HorizontalCenter => {
                let ym = 0.5 * (snap.y_min + snap.y_max);
                self.x1 = snap.x_min + 0.01 * lx;
                self.x2 = snap.x_max - 0.01 * lx;
                self.y1 = ym;
                self.y2 = ym;
            }
            CutLinePreset::VerticalCenter => {
                let xm = 0.5 * (snap.x_min + snap.x_max);
                self.x1 = xm;
                self.x2 = xm;
                self.y1 = snap.y_min + 0.01 * ly;
                self.y2 = snap.y_max - 0.01 * ly;
            }
            CutLinePreset::BehindStepXH3 => {
                // On BFS (step at x=0, H=1 -> x=3.0 lies in [x_min, x_max]); otherwise 35% of Lx.
                let x = if snap.x_min < 0.0 && snap.x_max > 3.0 {
                    3.0
                } else {
                    snap.x_min + 0.35 * lx
                };
                self.x1 = x;
                self.x2 = x;
                self.y1 = snap.y_min + 0.01 * ly;
                self.y2 = snap.y_max - 0.01 * ly;
            }
        }
        self.n_samples = self.n_samples.clamp(10, 200);
        self.active = true;
    }
}

/// One sampled point along a cut-line rake.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutLineSample {
    pub s: f64,
    pub x: f64,
    pub y: f64,
    pub u: f64,
    pub v: f64,
    pub u_mag: f64,
    pub p: f64,
    pub t: Option<f64>,
    pub omega_z: f64,
    pub q_dyn: f64,
}

/// Result of sampling a cut-line rake over a solved [`FieldSnapshot`].
#[derive(Debug, Clone)]
pub struct CutLineResult {
    pub spec: CutLineSpec,
    pub samples: Vec<CutLineSample>,
}

/// Sample `u, v, |u|, p, T, omega_z, q` along `(x1, y1) -> (x2, y2)` (`10..=200` points).
#[must_use]
pub fn sample_cut_line(snap: &FieldSnapshot, spec: &CutLineSpec, rho: f64) -> CutLineResult {
    let n = spec.n_samples.clamp(10, 200);
    let mut clamped = spec.clone();
    clamped.n_samples = n;
    let m = &snap.mesh;
    if m.n_cells == 0 || snap.ux.len() != m.n_cells || snap.uy.len() != m.n_cells {
        return CutLineResult {
            spec: clamped,
            samples: Vec::new(),
        };
    }

    let grid = SpatialGrid2D::build(snap);
    let omega = compute_vorticity_z(m, &snap.ux, &snap.uy);
    let q_arr = compute_dynamic_pressure(&snap.ux, &snap.uy, rho);
    let tot_len = ((spec.x2 - spec.x1).powi(2) + (spec.y2 - spec.y1).powi(2)).sqrt();

    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let frac = if n > 1 {
            i as f64 / (n - 1) as f64
        } else {
            0.0
        };
        let x = spec.x1 + frac * (spec.x2 - spec.x1);
        let y = spec.y1 + frac * (spec.y2 - spec.y1);
        let Some(c) = grid.find_cell(x, y) else {
            continue;
        };
        let (u, v) = grid
            .sample_velocity(snap, x, y)
            .unwrap_or((snap.ux[c], snap.uy[c]));
        let u_mag = (u * u + v * v).sqrt();
        let p = snap.p.get(c).copied().unwrap_or(0.0);
        let t = snap.t.as_ref().and_then(|tv| tv.get(c).copied());
        let wz = omega.get(c).copied().unwrap_or(0.0);
        let qd = q_arr.get(c).copied().unwrap_or(0.0);
        if u_mag.is_finite() && p.is_finite() && wz.is_finite() && qd.is_finite() {
            samples.push(CutLineSample {
                s: frac * tot_len,
                x,
                y,
                u,
                v,
                u_mag,
                p,
                t,
                omega_z: wz,
                q_dyn: qd,
            });
        }
    }

    CutLineResult {
        spec: clamped,
        samples,
    }
}

/// Convert sampled cut-line fields into `XY` curves ready for the `XY Plots` tab.
#[must_use]
pub fn cutline_to_xy_curves(res: &CutLineResult) -> Vec<XyCurve> {
    if res.samples.len() < 2 {
        return Vec::new();
    }
    let mut out = vec![
        XyCurve {
            kind: XyPlotKind::VelocityUY,
            id: "rake_u_mag",
            title_en: "Cut-Line |u|(s)",
            title_fa: "برش خطی سرعت |u|(s)",
            x_label: "s [m]",
            y_label: "|u| [m/s]",
            points: res.samples.iter().map(|p| [p.s, p.u_mag]).collect(),
        },
        XyCurve {
            kind: XyPlotKind::PressureX,
            id: "rake_p",
            title_en: "Cut-Line p(s)",
            title_fa: "برش خطی فشار p(s)",
            x_label: "s [m]",
            y_label: "p [Pa]",
            points: res.samples.iter().map(|p| [p.s, p.p]).collect(),
        },
        XyCurve {
            kind: XyPlotKind::CpX,
            id: "rake_omega_z",
            title_en: "Cut-Line omega_z(s)",
            title_fa: "برش خطی چرخندگی omega_z(s)",
            x_label: "s [m]",
            y_label: "omega_z [1/s]",
            points: res.samples.iter().map(|p| [p.s, p.omega_z]).collect(),
        },
    ];
    if res.samples.iter().all(|s| s.t.is_some()) {
        out.push(XyCurve {
            kind: XyPlotKind::NuX,
            id: "rake_T",
            title_en: "Cut-Line T(s)",
            title_fa: "برش خطی دما T(s)",
            x_label: "s [m]",
            y_label: "T [K]",
            points: res
                .samples
                .iter()
                .filter_map(|p| p.t.map(|tv| [p.s, tv]))
                .collect(),
        });
    }
    out
}

/// Export sampled cut-line data to `_cutline.csv`.
pub fn write_cutline_csv(res: &CutLineResult, output_path: &Path) -> Result<PathBuf, CoreError> {
    if res.samples.is_empty() {
        return Err(CoreError::Validation(
            "Cut-line produced zero interior fluid samples / خط برش داخل دامنه سیال هیچ نقطه‌ای ندارد."
                .to_owned(),
        ));
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let has_t = res.samples.iter().any(|s| s.t.is_some());
    let f = File::create(output_path)?;
    let mut w = BufWriter::new(f);
    if has_t {
        writeln!(w, "s,x,y,u,v,u_mag,p,T,omega_z,q_dyn")?;
        for p in &res.samples {
            let tv = p.t.unwrap_or(0.0);
            writeln!(
                w,
                "{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}",
                p.s, p.x, p.y, p.u, p.v, p.u_mag, p.p, tv, p.omega_z, p.q_dyn
            )?;
        }
    } else {
        writeln!(w, "s,x,y,u,v,u_mag,p,omega_z,q_dyn")?;
        for p in &res.samples {
            writeln!(
                w,
                "{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}",
                p.s, p.x, p.y, p.u, p.v, p.u_mag, p.p, p.omega_z, p.q_dyn
            )?;
        }
    }
    w.flush()?;
    Ok(output_path.to_path_buf())
}

fn fmt_compact(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 || (1e-2..1e4).contains(&a) {
        format!("{v:.3}")
    } else {
        format!("{v:.2e}")
    }
}

/// Render an offline inline `<svg>` chart for `|u|(s)` and `omega_z(s)` along a cut-line rake.
#[must_use]
pub fn render_cutline_svg(res: &CutLineResult) -> String {
    let w = 640.0_f64;
    let h = 210.0_f64;
    let ml = 60.0_f64;
    let mr = 20.0_f64;
    let mt = 24.0_f64;
    let mb = 38.0_f64;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    if res.samples.len() < 2 {
        return "<svg width=\"640\" height=\"60\"><text x=\"16\" y=\"34\" font-family=\"monospace\" font-size=\"11\">Insufficient cut-line points</text></svg>".to_owned();
    }
    let s_min = res.samples.first().map_or(0.0, |p| p.s);
    let s_max = res.samples.last().map_or(1.0, |p| p.s);
    let ds = (s_max - s_min).max(1e-12);
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for p in &res.samples {
        y_min = y_min.min(p.u_mag);
        y_max = y_max.max(p.u_mag);
    }
    let y_span = (y_max - y_min).max(1e-12);
    let y_lo = y_min - 0.05 * y_span;
    let y_hi = y_max + 0.05 * y_span;
    let span = (y_hi - y_lo).max(1e-12);

    let mut poly = String::new();
    for (i, p) in res.samples.iter().enumerate() {
        let px = ml + ((p.s - s_min) / ds) * pw;
        let py = mt + (1.0 - (p.u_mag - y_lo) / span) * ph;
        if i > 0 {
            poly.push(' ');
        }
        let _ = write!(poly, "{px:.1},{py:.1}");
    }
    let mut svg = format!(
        r##"<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px">"##
    );
    let _ = write!(
        svg,
        r##"<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#64748b" stroke-width="1.2"/>"##
    );
    let _ = write!(
        svg,
        r##"<polyline fill="none" stroke="#0b63ce" stroke-width="2.1" points="{poly}"/>"##
    );
    let _ = write!(
        svg,
        r##"<text x="{ml}" y="16" font-family="sans-serif" font-size="11" font-weight="600" fill="#0b63ce">Cut-Line |u|(s) [m/s] (n={})</text>"##,
        res.samples.len()
    );
    let _ = write!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10" fill="#334155">s [m] ({s_min:.3} .. {s_max:.3})</text>"##,
        ml + 0.5 * pw,
        h - 10.0
    );
    let _ = write!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{}</text>"##,
        ml - 6.0,
        mt + 8.0,
        fmt_compact(y_hi)
    );
    let _ = write!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-family="monospace" font-size="9.5" fill="#475569">{}</text></svg>"##,
        ml - 6.0,
        mt + ph,
        fmt_compact(y_lo)
    );
    svg
}

/// Write a standalone 100% offline printable HTML snippet containing the cut-line `<svg>` and table.
pub fn write_cutline_html(
    res: &CutLineResult,
    lang: ReportLang,
    output_path: &Path,
) -> Result<PathBuf, CoreError> {
    let (dir, hlang, title) = match lang {
        ReportLang::Fa => ("rtl", "fa", "گزارش برش خطی (Cut-Line / Rake)"),
        ReportLang::En => ("ltr", "en", "Cut-Line / Rake Report"),
    };
    let svg = render_cutline_svg(res);
    let mut rows = String::new();
    for p in &res.samples {
        let _ = writeln!(
            rows,
            r#"<tr><td class="num">{:.4}</td><td class="num">{:.4}</td><td class="num">{:.4}</td><td class="num">{:.4}</td><td class="num">{:.4}</td><td class="num">{:.3e}</td><td class="num">{:.3e}</td><td class="num">{:.3e}</td></tr>"#,
            p.s, p.x, p.y, p.u, p.v, p.p, p.omega_z, p.q_dyn
        );
    }
    let html = format!(
        r#"<!DOCTYPE html>
<html lang="{hlang}" dir="{dir}"><head><meta charset="utf-8"/><title>{title}</title>
<style>body{{font-family:"Vazirmatn","IRANSansX","Segoe UI","Tahoma",sans-serif;margin:20px;color:#1e293b}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{border:1px solid #cbd5e1;padding:4px 6px;text-align:center}}.num{{font-family:monospace;direction:ltr}}</style>
</head><body><h1>{title}</h1><div dir="ltr">{svg}</div><table><tr><th>s</th><th>x</th><th>y</th><th>u</th><th>v</th><th>p</th><th>omega_z</th><th>q_dyn</th></tr>{rows}</table></body></html>"#
    );
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(output_path, html)?;
    Ok(output_path.to_path_buf())
}

/// Overlay the active cut-line rake on the CAD viewport.
pub fn paint_cut_line(
    painter: &Painter,
    canvas_rect: Rect,
    transform: &ViewTransform,
    spec: &CutLineSpec,
    pal: &Palette,
) {
    if !spec.active {
        return;
    }
    let p1 = transform.world_to_screen(canvas_rect, spec.x1, spec.y1);
    let p2 = transform.world_to_screen(canvas_rect, spec.x2, spec.y2);
    let col = pal.accent_cyan;
    painter.line_segment([p1, p2], Stroke::new(2.2_f32, col));
    painter.circle_filled(p1, 4.0, col);
    painter.circle_filled(p2, 4.0, pal.warning);
    painter.text(
        p1 + egui::Vec2::new(6.0, -6.0),
        egui::Align2::LEFT_BOTTOM,
        "A",
        egui::FontId::monospace(10.0),
        col,
    );
    painter.text(
        p2 + egui::Vec2::new(6.0, -6.0),
        egui::Align2::LEFT_BOTTOM,
        "B",
        egui::FontId::monospace(10.0),
        pal.warning,
    );
}
