//! Headless Clean-Room `1280×720` Publication Showcase PNG Generator (`ok-cfd render-showcase`).
//!
//! Renders **10 clean `1280×720` lossless PNG images** directly from live `ok-solver` physics
//! computations (zero OS taskbar, zero Windows watermark, subtle title + legend + `Design by
//! Osameh Karimi` credit, pure-Rust PNG encoder with zero new dependencies):
//!  1. `01_poiseuille_smooth.png`          (CAD Dark, Smooth bilinear + streamlines)
//!  2. `02_cavity_re100_smooth_vectors.png` (Engineering Light, Cavity 16×16 Smooth + scaled vectors)
//!  3. `03_de_vahl_davis_ra1e5_temp.png`   (De Vahl Davis Ra=1e5 temperature + isotherms + streamlines)
//!  4. `04_bfs_er1125_sst.png`             (BFS ER=1.125 k-ω SST shear layer + recirculation + streamlines)
//!  5. `05_naca2412_airfoil_cgrid.png`     (NACA 2412 C-grid pressure/velocity contour)
//!  6. `06_delaval_normal_shock.png`       (De Laval M(x) & p/p0(x) vs exact analytical shock)
//!  7. `07_euler2d_oblique_wedge.png`      (2D Euler Oblique Shock Wedge M=2.0 θ=10° + exact θ-β-M ray)
//!  8. `08_euler2d_shock_reflection.png`   (2D Euler 3-Region Regular Shock Reflection M=2.9)
//!  9. `09_heatsink_pareto_cht.png`        (2D Finned Heat Sink CHT map + Pareto Front Al vs Cu)
//! 10. `10_tmr_flatplate_uplus.png`        (Wall-resolved y+<1 SST u+(log10 y+) vs NASA TMR raw data)

use std::collections::HashMap;
use std::path::Path;
use std::process::ExitCode;

use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_io::{PngColormap, RasterCanvas};
use ok_linalg::Preconditioner;
use ok_mesh::{
    generate_bfs_2d, generate_naca_cgrid_2d, generate_rect_2d, generate_rect_2d_stretched,
    AirfoilCGridParams, Mesh,
};
use ok_solver::{
    run_heatsink_pareto_sweep, solve_de_laval_nozzle, solve_euler2d, BoussinesqConfig,
    CompressiblePreset, Euler2dConfig, FluxScheme, HeatSinkParams, IdealGas, ReconScheme,
    SimpleConfig, SimpleSolver, SstConfig, SstSolver,
};

const W: usize = 1280;
const H: usize = 720;

const DARK_BG: [u8; 4] = [15, 20, 30, 255];
const DARK_PANEL: [u8; 4] = [22, 28, 40, 255];
const DARK_TEXT: [u8; 4] = [240, 244, 250, 255];
const DARK_SUB: [u8; 4] = [158, 173, 198, 255];
const DARK_BORDER: [u8; 4] = [50, 62, 84, 255];

const LIGHT_BG: [u8; 4] = [243, 246, 250, 255];
const LIGHT_PANEL: [u8; 4] = [255, 255, 255, 255];
const LIGHT_TEXT: [u8; 4] = [17, 24, 39, 255];
const LIGHT_SUB: [u8; 4] = [74, 88, 114, 255];
const LIGHT_BORDER: [u8; 4] = [196, 208, 224, 255];

struct Theme {
    bg: [u8; 4],
    panel: [u8; 4],
    text: [u8; 4],
    sub: [u8; 4],
    border: [u8; 4],
    stream: [u8; 4],
    vec: [u8; 4],
}

const THEME_DARK: Theme = Theme {
    bg: DARK_BG,
    panel: DARK_PANEL,
    text: DARK_TEXT,
    sub: DARK_SUB,
    border: DARK_BORDER,
    stream: [248, 250, 255, 195],
    vec: [245, 250, 255, 215],
};

const THEME_LIGHT: Theme = Theme {
    bg: LIGHT_BG,
    panel: LIGHT_PANEL,
    text: LIGHT_TEXT,
    sub: LIGHT_SUB,
    border: LIGHT_BORDER,
    stream: [22, 32, 52, 195],
    vec: [18, 26, 44, 230],
};

fn init_frame(title: &str, subtitle: &str, th: &Theme) -> RasterCanvas {
    let mut c = RasterCanvas::new(W, H, th.bg);
    c.fill_rect(28, 16, W as i32 - 56, 64, th.panel);
    c.fill_rect(28, 16, 5, 64, [56, 189, 248, 255]);
    c.fill_rect(28, 16, 5, 22, [245, 158, 11, 255]);
    c.stroke_rect(28, 16, W as i32 - 56, 64, 1, th.border);
    c.draw_text(46, 26, title, 2, th.text);
    c.draw_text(46, 52, subtitle, 2, th.sub);
    c.draw_text(
        44,
        H as i32 - 26,
        "OK CFD v1.2.0 (Student Edition)  |  Clean-Room Rust  |  MIT OR Apache-2.0",
        2,
        th.sub,
    );
    c.draw_text(
        W as i32 - 332,
        H as i32 - 26,
        "Design by Osameh Karimi",
        2,
        th.text,
    );
    c
}

#[inline]
fn nkey(x: f64, y: f64) -> (i64, i64) {
    ((x * 1e6).round() as i64, (y * 1e6).round() as i64)
}

/// Extract ordered 2D cell corner polygon `(x, y)` directly from `Mesh` cell-to-node topology.
fn mesh_cell_ring(m: &Mesh, c: usize) -> Vec<(f64, f64)> {
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(8);
    let mut seen: Vec<(i64, i64)> = Vec::with_capacity(8);
    let ns = m.cell_node_offsets[c];
    let ne = m.cell_node_offsets[c + 1];
    for &nid in &m.cell_nodes[ns..ne] {
        let x = m.nodes_x[nid];
        let y = m.nodes_y[nid];
        let k = nkey(x, y);
        if !seen.contains(&k) {
            seen.push(k);
            pts.push((x, y));
        }
    }
    let cx = m.cell_centers_x[c];
    let cy = m.cell_centers_y[c];
    pts.sort_by(|a, b| {
        let aa = (a.1 - cy).atan2(a.0 - cx);
        let ab = (b.1 - cy).atan2(b.0 - cx);
        aa.total_cmp(&ab)
    });
    pts
}

struct PlotBox {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl PlotBox {
    fn map(&self, wx: f64, wy: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> (f64, f64) {
        let fx = (wx - x0) / (x1 - x0).max(1e-12);
        let fy = (wy - y0) / (y1 - y0).max(1e-12);
        (
            self.x as f64 + fx * self.w as f64,
            self.y as f64 + (1.0 - fy) * self.h as f64,
        )
    }
}

/// Render true nodal-averaged smooth contours of a `Mesh` scalar field inside `pbox`.
#[allow(clippy::too_many_arguments)]
fn render_mesh_smooth(
    canvas: &mut RasterCanvas,
    pbox: &PlotBox,
    mesh: &Mesh,
    vals: &[f64],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    cmap: PngColormap,
    label: &str,
    th: &Theme,
) -> (f64, f64, HashMap<(i64, i64), f64>) {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || (vmax - vmin).abs() < 1e-15 {
        vmin = 0.0;
        vmax = 1.0;
    }

    let mut sum_wv: HashMap<(i64, i64), (f64, f64)> = HashMap::with_capacity(mesh.n_nodes());
    let mut rings: Vec<Vec<(f64, f64)>> = Vec::with_capacity(mesh.n_cells);
    for (c, &v) in vals.iter().enumerate().take(mesh.n_cells) {
        let ring = mesh_cell_ring(mesh, c);
        let cx = mesh.cell_centers_x[c];
        let cy = mesh.cell_centers_y[c];
        for &(vx, vy) in &ring {
            let d = ((vx - cx).powi(2) + (vy - cy).powi(2)).sqrt().max(1e-12);
            let w = 1.0 / d;
            let e = sum_wv.entry(nkey(vx, vy)).or_insert((0.0, 0.0));
            e.0 += w * v;
            e.1 += w;
        }
        rings.push(ring);
    }
    let mut nodal: HashMap<(i64, i64), f64> = HashMap::with_capacity(sum_wv.len());
    for (k, (swv, sw)) in sum_wv {
        nodal.insert(k, swv / sw.max(1e-30));
    }

    let inv = 1.0 / (vmax - vmin).max(1e-15);
    for (c, ring) in rings.iter().enumerate() {
        if ring.len() < 3 {
            continue;
        }
        let (cxp, cyp) = pbox.map(
            mesh.cell_centers_x[c],
            mesh.cell_centers_y[c],
            x0,
            x1,
            y0,
            y1,
        );
        let mut pts = Vec::with_capacity(ring.len());
        let mut sum_t = 0.0_f64;
        for &(vx, vy) in ring {
            let (px, py) = pbox.map(vx, vy, x0, x1, y0, y1);
            let nv = nodal.get(&nkey(vx, vy)).copied().unwrap_or(vals[c]);
            let t = ((nv - vmin) * inv).clamp(0.0, 1.0);
            sum_t += t;
            pts.push((px, py, t));
        }
        let ct = 0.5 * (sum_t / pts.len() as f64 + ((vals[c] - vmin) * inv).clamp(0.0, 1.0));
        let center = (cxp, cyp, ct);
        for i in 0..pts.len() {
            canvas.fill_smooth_triangle_clipped(
                center,
                pts[i],
                pts[(i + 1) % pts.len()],
                cmap,
                pbox.x as usize,
                pbox.y as usize,
                (pbox.x + pbox.w) as usize,
                (pbox.y + pbox.h) as usize,
            );
        }
    }
    canvas.stroke_rect(pbox.x, pbox.y, pbox.w, pbox.h, 2, th.border);
    canvas.draw_colorbar(
        pbox.x + pbox.w + 26,
        pbox.y + 30,
        24,
        pbox.h - 60,
        vmin,
        vmax,
        label,
        cmap,
        th.text,
        th.border,
    );
    (vmin, vmax, nodal)
}

/// Trace and draw clean RK2 streamlines on a 2D mesh inside `pbox`.
#[allow(clippy::too_many_arguments)]
fn draw_mesh_streamlines(
    canvas: &mut RasterCanvas,
    pbox: &PlotBox,
    mesh: &Mesh,
    ux: &[f64],
    uy: &[f64],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    seeds: &[(f64, f64)],
    ds: f64,
    steps: usize,
    col: [u8; 4],
) {
    let sample_uv = |qx: f64, qy: f64| -> Option<(f64, f64)> {
        if qx < x0 || qx > x1 || qy < y0 || qy > y1 {
            return None;
        }
        let mut best_c = 0_usize;
        let mut best_d2 = f64::INFINITY;
        for c in 0..mesh.n_cells {
            let d2 = (mesh.cell_centers_x[c] - qx).powi(2) + (mesh.cell_centers_y[c] - qy).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_c = c;
            }
        }
        if best_d2 > 4.0 * mesh.cell_volumes[best_c].max(1e-8) {
            return None;
        }
        Some((ux[best_c], uy[best_c]))
    };

    for &(sx, sy) in seeds {
        for dir in [-1.0_f64, 1.0_f64] {
            let mut x = sx;
            let mut y = sy;
            for _ in 0..steps {
                let Some((u0, v0)) = sample_uv(x, y) else {
                    break;
                };
                let m0 = (u0 * u0 + v0 * v0).sqrt();
                if m0 < 1e-6 {
                    break;
                }
                let xm = x + 0.5 * dir * ds * u0 / m0;
                let ym = y + 0.5 * dir * ds * v0 / m0;
                let Some((u1, v1)) = sample_uv(xm, ym) else {
                    break;
                };
                let m1 = (u1 * u1 + v1 * v1).sqrt();
                if m1 < 1e-6 {
                    break;
                }
                let xn = x + dir * ds * u1 / m1;
                let yn = y + dir * ds * v1 / m1;
                if xn < x0 || xn > x1 || yn < y0 || yn > y1 {
                    break;
                }
                let (px0, py0) = pbox.map(x, y, x0, x1, y0, y1);
                let (px1, py1) = pbox.map(xn, yn, x0, x1, y0, y1);
                canvas.draw_line(px0, py0, px1, py1, 1.7, col);
                x = xn;
                y = yn;
            }
        }
    }
}

/// Draw crisp Marching-Triangles isotherms directly from nodal values.
#[allow(clippy::too_many_arguments)]
fn draw_isolines_raster(
    canvas: &mut RasterCanvas,
    pbox: &PlotBox,
    mesh: &Mesh,
    vals: &[f64],
    nodal: &HashMap<(i64, i64), f64>,
    vmin: f64,
    vmax: f64,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    n_levels: usize,
    col: [u8; 4],
) {
    for k in 1..=n_levels {
        let iso = vmin + (k as f64 / (n_levels + 1) as f64) * (vmax - vmin);
        for (c, &cv) in vals.iter().enumerate().take(mesh.n_cells) {
            let ring = mesh_cell_ring(mesh, c);
            if ring.len() < 3 {
                continue;
            }
            let cx = mesh.cell_centers_x[c];
            let cy = mesh.cell_centers_y[c];
            let pts: Vec<(f64, f64, f64)> = ring
                .iter()
                .map(|&(wx, wy)| (wx, wy, nodal.get(&nkey(wx, wy)).copied().unwrap_or(cv)))
                .collect();
            let avg = pts.iter().map(|p| p.2).sum::<f64>() / pts.len() as f64;
            let ctr = (cx, cy, 0.5 * (avg + cv));
            for i in 0..pts.len() {
                let tri = [ctr, pts[i], pts[(i + 1) % pts.len()]];
                let mut hits = [(0.0, 0.0); 3];
                let mut nh = 0;
                for e in 0..3 {
                    let a = tri[e];
                    let b = tri[(e + 1) % 3];
                    if (a.2 <= iso && b.2 > iso) || (b.2 <= iso && a.2 > iso) {
                        let t = (iso - a.2) / (b.2 - a.2);
                        hits[nh] = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
                        nh += 1;
                    }
                }
                if nh >= 2 {
                    let (ax, ay) = pbox.map(hits[0].0, hits[0].1, x0, x1, y0, y1);
                    let (bx, by) = pbox.map(hits[1].0, hits[1].1, x0, x1, y0, y1);
                    canvas.draw_line(ax, ay, bx, by, 1.4, col);
                }
            }
        }
    }
}

fn render_01_poiseuille(out_dir: &Path) -> Result<(), String> {
    let mesh = generate_rect_2d(40, 20, 1.0, 0.1).map_err(|e| e.to_string())?;
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1.0,
        k: 1.0,
        max_iterations: 1200,
        residual_tolerance: 1e-6,
        urf_u: 0.7,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [1.0, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _) =
        SimpleSolver::solve_with_precond(&mesh, &bcs, &cfg, Preconditioner::Amg, "sh01", "sh01")
            .map_err(|e| e.to_string())?;
    let umag: Vec<f64> = sol
        .velocity
        .x
        .iter()
        .zip(&sol.velocity.y)
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .collect();
    let mut c = init_frame(
        "01. 2D Poiseuille Channel Flow - Smooth Bilinear Contour & Streamlines",
        &format!(
            "CAD Dark | 40x20 mesh | SIMPLE+AMG | iters={} | mass imb={:.2e} | exact u_max=1.500 m/s",
            rep.iterations, rep.mass_imbalance
        ),
        &THEME_DARK,
    );
    let pbox = PlotBox {
        x: 60,
        y: 165,
        w: 980,
        h: 420,
    };
    render_mesh_smooth(
        &mut c,
        &pbox,
        &mesh,
        &umag,
        0.0,
        1.0,
        0.0,
        0.1,
        PngColormap::Turbo,
        "|u| [m/s]",
        &THEME_DARK,
    );
    let seeds: Vec<(f64, f64)> = (1..=9).map(|k| (0.05, 0.1 * k as f64 / 10.0)).collect();
    draw_mesh_streamlines(
        &mut c,
        &pbox,
        &mesh,
        &sol.velocity.x,
        &sol.velocity.y,
        0.0,
        1.0,
        0.0,
        0.1,
        &seeds,
        0.012,
        110,
        THEME_DARK.stream,
    );
    c.save_png(&out_dir.join("01_poiseuille_smooth.png"))
        .map_err(|e| e.to_string())
}

fn render_02_cavity(out_dir: &Path) -> Result<(), String> {
    let n = 16_usize;
    let mesh = generate_rect_2d(n, n, 1.0, 1.0).map_err(|e| e.to_string())?;
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &mesh.patches {
        if p.name == "wall_top" {
            vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
        } else if p.name == "front_and_back" {
            vb.push(VelocityBc::Symmetry);
        } else {
            vb.push(VelocityBc::Fixed([0.0; 3]));
        }
        pb.push(PressureBc::ZeroGradient);
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu: 0.01,
        cp: 1.0,
        k: 1.0,
        max_iterations: 2000,
        residual_tolerance: 1e-6,
        urf_u: 0.65,
        urf_p: 0.3,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [0.0; 3],
        initial_pressure: 0.0,
        initial_temperature: 300.0,
        log_every: None,
    };
    let (sol, rep, _) =
        SimpleSolver::solve_with_precond(&mesh, &bcs, &cfg, Preconditioner::Amg, "sh02", "sh02")
            .map_err(|e| e.to_string())?;
    let umag: Vec<f64> = sol
        .velocity
        .x
        .iter()
        .zip(&sol.velocity.y)
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .collect();
    let u_max = umag.iter().copied().fold(1e-9, f64::max);
    let mut c = init_frame(
        "02. Lid-Driven Cavity (Re = 100, 16x16) - Smooth Contours & Vectors",
        &format!(
            "Engineering Light | Bilinear nodal contours | U_lid = 1.0 m/s | iters={}",
            rep.iterations
        ),
        &THEME_LIGHT,
    );
    let pbox = PlotBox {
        x: 340,
        y: 112,
        w: 540,
        h: 540,
    };
    render_mesh_smooth(
        &mut c,
        &pbox,
        &mesh,
        &umag,
        0.0,
        1.0,
        0.0,
        1.0,
        PngColormap::Viridis,
        "|u| [m/s]",
        &THEME_LIGHT,
    );
    // Draw clean scaled velocity vectors with 28% minimum floor so corner eddies stay clearly readable!
    for j in 0..n {
        for i in 0..n {
            let cid = j * n + i;
            let u = sol.velocity.x[cid];
            let v = sol.velocity.y[cid];
            let m = (u * u + v * v).sqrt();
            if m < 1e-4 {
                continue;
            }
            let (px, py) = pbox.map(
                mesh.cell_centers_x[cid],
                mesh.cell_centers_y[cid],
                0.0,
                1.0,
                0.0,
                1.0,
            );
            let frac = 0.28 + 0.72 * (m / u_max).clamp(0.0, 1.0);
            let len = frac * 26.0;
            let dx = (u / m) * len;
            let dy = -(v / m) * len;
            c.draw_arrow(
                px - 0.35 * dx,
                py - 0.35 * dy,
                px + 0.65 * dx,
                py + 0.65 * dy,
                1.6,
                THEME_LIGHT.vec,
            );
        }
    }
    // Crisp boundary condition summary card (zero clipped or debug strings)
    c.fill_rect(42, 130, 268, 152, THEME_LIGHT.panel);
    c.stroke_rect(42, 130, 268, 152, 1, THEME_LIGHT.border);
    c.draw_text(56, 146, "Boundary Conditions", 2, THEME_LIGHT.text);
    c.draw_text(56, 178, "Top lid: U = 1.0 m/s", 2, [11, 99, 206, 255]);
    c.draw_text(56, 206, "Left wall: no-slip", 2, THEME_LIGHT.sub);
    c.draw_text(56, 232, "Right wall: no-slip", 2, THEME_LIGHT.sub);
    c.draw_text(56, 258, "Bottom wall: no-slip", 2, THEME_LIGHT.sub);
    c.save_png(&out_dir.join("02_cavity_re100_smooth_vectors.png"))
        .map_err(|e| e.to_string())
}

fn render_03_de_vahl_davis(out_dir: &Path) -> Result<(), String> {
    let n = 36_usize;
    let ra = 1e5_f64;
    let pr = 0.71_f64;
    let mu = (pr / ra).sqrt();
    let k = 1.0 / (ra * pr).sqrt();
    let mesh = generate_rect_2d_stretched(n, n, 1.0, 1.0, 1.5).map_err(|e| e.to_string())?;
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                tb.push(ThermalBc::FixedTemperature(1.0));
            }
            "outlet" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                tb.push(ThermalBc::FixedTemperature(0.0));
            }
            "front_and_back" => {
                vb.push(VelocityBc::Symmetry);
                tb.push(ThermalBc::Adiabatic);
            }
            _ => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                tb.push(ThermalBc::Adiabatic);
            }
        }
        pb.push(PressureBc::ZeroGradient);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SimpleConfig {
        rho: 1.0,
        mu,
        cp: 1.0,
        k,
        max_iterations: 3500,
        residual_tolerance: 1e-6,
        urf_u: 0.5,
        urf_p: 0.25,
        urf_t: 0.85,
        convection_scheme: ConvectionScheme::CentralDeferred(1.0),
        solve_energy: true,
        boussinesq: Some(BoussinesqConfig {
            gravity: [0.0, -1.0, 0.0],
            beta: 1.0,
            t_ref: 0.5,
        }),
        solve_z_momentum: false,
        initial_velocity: [0.0; 3],
        initial_pressure: 0.0,
        initial_temperature: 0.5,
        log_every: None,
    };
    let (sol, rep, _) =
        SimpleSolver::solve_with_precond(&mesh, &bcs, &cfg, Preconditioner::Amg, "sh03", "sh03")
            .map_err(|e| e.to_string())?;
    let tvals = sol
        .temperature
        .as_ref()
        .map(|t| t.values.as_slice())
        .unwrap_or(&[]);
    let nu_hot = sol
        .temperature
        .as_ref()
        .and_then(|tf| SimpleSolver::patch_heat_flux(&mesh, "inlet", k, 1.0, tf))
        .map_or(0.0, |q| q / k);
    let mut c = init_frame(
        "03. De Vahl Davis Natural Convection (Ra = 1e5, Pr = 0.71)",
        &format!(
            "Coolwarm palette | 36x36 stretched | Nu_hot = {nu_hot:.3} (ref 4.519) | iters={}",
            rep.iterations
        ),
        &THEME_DARK,
    );
    let pbox = PlotBox {
        x: 340,
        y: 112,
        w: 540,
        h: 540,
    };
    let (vmin, vmax, nodal) = render_mesh_smooth(
        &mut c,
        &pbox,
        &mesh,
        tvals,
        0.0,
        1.0,
        0.0,
        1.0,
        PngColormap::Coolwarm,
        "T* [-]",
        &THEME_DARK,
    );
    draw_isolines_raster(
        &mut c,
        &pbox,
        &mesh,
        tvals,
        &nodal,
        vmin,
        vmax,
        0.0,
        1.0,
        0.0,
        1.0,
        7,
        [20, 26, 38, 190],
    );
    let seeds = vec![
        (0.25, 0.50),
        (0.35, 0.50),
        (0.50, 0.25),
        (0.50, 0.75),
        (0.65, 0.50),
        (0.75, 0.50),
    ];
    draw_mesh_streamlines(
        &mut c,
        &pbox,
        &mesh,
        &sol.velocity.x,
        &sol.velocity.y,
        0.0,
        1.0,
        0.0,
        1.0,
        &seeds,
        0.015,
        140,
        [255, 255, 255, 165],
    );
    c.fill_rect(42, 260, 268, 146, THEME_DARK.panel);
    c.stroke_rect(42, 260, 268, 146, 1, THEME_DARK.border);
    c.draw_text(56, 276, "Thermal Boundaries", 2, THEME_DARK.text);
    c.draw_text(56, 308, "Left: T_hot = 1.0", 2, [248, 113, 113, 255]);
    c.draw_text(56, 336, "Right: T_cold = 0.0", 2, [147, 197, 253, 255]);
    c.draw_text(56, 364, "Top/Bot: adiabatic", 2, THEME_DARK.sub);
    c.save_png(&out_dir.join("03_de_vahl_davis_ra1e5_temp.png"))
        .map_err(|e| e.to_string())
}

fn render_04_bfs_sst(out_dir: &Path) -> Result<(), String> {
    let mesh =
        generate_bfs_2d(1.0, 8.0, 4.0, 16.0, 8, 44, 16, 16, 1.3).map_err(|e| e.to_string())?;
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "front_and_back" => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
            _ => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SstConfig {
        rho: 1.0,
        mu: 1.0 / 36000.0,
        k_inlet: 1.5 * (0.03_f64).powi(2),
        omega_inlet: 5.0,
        max_iterations: 900,
        residual_tolerance: 1e-4,
        urf_u: 0.45,
        urf_p: 0.2,
        urf_turb: 0.4,
        initial_velocity: [1.0, 0.0, 0.0],
        wall_patches: vec![
            "wall_bottom".to_owned(),
            "wall_step".to_owned(),
            "wall_top".to_owned(),
        ],
        log_every: None,
    };
    let (sol, rep) = SstSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        ConvectionScheme::Upwind,
        ConvectionScheme::Upwind,
        Preconditioner::Amg,
        "sh04",
        "sh04",
    )
    .map_err(|e| e.to_string())?;
    let xr = SstSolver::bfs_reattachment_x(&mesh, &sol).unwrap_or(0.0);
    let mut c = init_frame(
        "04. Backward-Facing Step (ER = 1.125, Re_H = 36,000) - k-omega SST",
        &format!(
            "Isothermal (Re-scaled mu) | x_r/H = {xr:.2} (Driver & Seegmiller 6.28) | iters={}",
            rep.iterations
        ),
        &THEME_DARK,
    );
    let pbox = PlotBox {
        x: 56,
        y: 135,
        w: 985,
        h: 480,
    };
    render_mesh_smooth(
        &mut c,
        &pbox,
        &mesh,
        &sol.flow.velocity.x,
        -4.0,
        16.0,
        0.0,
        9.0,
        PngColormap::Turbo,
        "u [m/s]",
        &THEME_DARK,
    );
    let mut seeds: Vec<(f64, f64)> = (1..=10)
        .map(|k| (-3.0, 1.2 + 7.4 * k as f64 / 11.0))
        .collect();
    // Seed directly inside the recirculation zone behind the step!
    seeds.extend([(1.5, 0.45), (2.5, 0.55), (3.5, 0.40), (4.5, 0.35)]);
    draw_mesh_streamlines(
        &mut c,
        &pbox,
        &mesh,
        &sol.flow.velocity.x,
        &sol.flow.velocity.y,
        -4.0,
        16.0,
        0.0,
        9.0,
        &seeds,
        0.18,
        140,
        THEME_DARK.stream,
    );
    c.save_png(&out_dir.join("04_bfs_er1125_sst.png"))
        .map_err(|e| e.to_string())
}

fn render_05_naca2412(out_dir: &Path) -> Result<(), String> {
    let params = AirfoilCGridParams {
        naca_code: "2412".to_owned(),
        chord: 1.0,
        n_chord: 44,
        n_normal: 24,
        n_wake: 18,
        farfield_radius: 8.0,
        wake_length: 10.0,
        stretch_beta: 4.0,
    };
    let (mesh, _) = generate_naca_cgrid_2d(&params).map_err(|e| e.to_string())?;
    let aoa_rad = 4.0_f64.to_radians();
    let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
    for p in &mesh.patches {
        match p.name.as_str() {
            "airfoil" => {
                vb.push(VelocityBc::Fixed([0.0; 3]));
                pb.push(PressureBc::ZeroGradient);
            }
            "farfield" => {
                vb.push(VelocityBc::Fixed([aoa_rad.cos(), aoa_rad.sin(), 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            _ => {
                vb.push(VelocityBc::Symmetry);
                pb.push(PressureBc::ZeroGradient);
            }
        }
        tb.push(ThermalBc::Adiabatic);
    }
    let bcs = BoundarySet {
        velocity: vb,
        pressure: pb,
        thermal: tb,
    };
    let cfg = SstConfig {
        rho: 1.0,
        mu: 1.0 / 500_000.0,
        k_inlet: 1.5 * 0.01_f64.powi(2),
        omega_inlet: 5.0,
        max_iterations: 900,
        residual_tolerance: 1e-5,
        urf_u: 0.40,
        urf_p: 0.20,
        urf_turb: 0.35,
        initial_velocity: [aoa_rad.cos(), aoa_rad.sin(), 0.0],
        wall_patches: vec!["airfoil".to_owned()],
        log_every: None,
    };
    let (sol, rep) = SstSolver::solve_with_options(
        &mesh,
        &bcs,
        &cfg,
        ConvectionScheme::Upwind,
        ConvectionScheme::Upwind,
        Preconditioner::Amg,
        "sh05",
        "sh05",
    )
    .map_err(|e| e.to_string())?;
    let umag: Vec<f64> = sol
        .flow
        .velocity
        .x
        .iter()
        .zip(&sol.flow.velocity.y)
        .map(|(&u, &v)| (u * u + v * v).sqrt())
        .collect();
    let mut c = init_frame(
        "05. NACA 2412 Airfoil on Body-Fitted C-Grid (Re = 500k, AoA = 4 deg)",
        &format!(
            "k-omega SST velocity magnitude | cells={} | conv={} | iters={}",
            mesh.n_cells, rep.converged, rep.iterations
        ),
        &THEME_DARK,
    );
    let pbox = PlotBox {
        x: 60,
        y: 112,
        w: 980,
        h: 540,
    };
    render_mesh_smooth(
        &mut c,
        &pbox,
        &mesh,
        &umag,
        -0.55,
        1.75,
        -0.65,
        0.65,
        PngColormap::Plasma,
        "|u|/U_inf",
        &THEME_DARK,
    );
    c.stroke_rect(pbox.x, pbox.y, pbox.w, pbox.h, 2, THEME_DARK.border);
    c.save_png(&out_dir.join("05_naca2412_airfoil_cgrid.png"))
        .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn draw_xy_axes(
    c: &mut RasterCanvas,
    pbox: &PlotBox,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    xlabel: &str,
    ylabel: &str,
    th: &Theme,
) {
    c.fill_rect(pbox.x, pbox.y, pbox.w, pbox.h, th.panel);
    for k in 0..=4 {
        let f = k as f64 / 4.0;
        let gy = pbox.y as f64 + (1.0 - f) * pbox.h as f64;
        c.draw_line(
            pbox.x as f64,
            gy,
            (pbox.x + pbox.w) as f64,
            gy,
            1.0,
            [th.border[0], th.border[1], th.border[2], 90],
        );
        let yv = y0 + f * (y1 - y0);
        let y_lbl = fmt_axis_tick(yv, (y1 - y0).abs());
        c.draw_text(pbox.x - 78, gy as i32 - 7, &y_lbl, 2, th.sub);
        let gx = pbox.x as f64 + f * pbox.w as f64;
        c.draw_line(
            gx,
            pbox.y as f64,
            gx,
            (pbox.y + pbox.h) as f64,
            1.0,
            [th.border[0], th.border[1], th.border[2], 90],
        );
        let xv = x0 + f * (x1 - x0);
        let x_lbl = fmt_axis_tick(xv, (x1 - x0).abs());
        c.draw_text(gx as i32 - 22, pbox.y + pbox.h + 10, &x_lbl, 2, th.sub);
    }
    c.stroke_rect(pbox.x, pbox.y, pbox.w, pbox.h, 2, th.border);
    c.draw_text(
        pbox.x + pbox.w / 2 - (xlabel.len() as i32 * 6),
        pbox.y + pbox.h + 32,
        xlabel,
        2,
        th.text,
    );
    c.draw_text(pbox.x + 12, pbox.y + 10, ylabel, 2, th.text);
}

fn fmt_axis_tick(v: f64, span: f64) -> String {
    if v.abs() < 1e-9 * span.max(1.0) {
        "0".to_owned()
    } else if span < 0.05 {
        format!("{v:.4}")
    } else if span < 0.5 {
        format!("{v:.3}")
    } else if span < 10.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.1}")
    }
}

fn render_06_delaval(out_dir: &Path) -> Result<(), String> {
    let gas = IdealGas::default();
    let res = solve_de_laval_nozzle(
        gas,
        CompressiblePreset::NozzleShock,
        FluxScheme::Hllc,
        ReconScheme::Muscl,
        200,
        None,
    )
    .map_err(|e| e.to_string())?;
    let p0_err_pct = match (res.p02_over_p01_num, res.p02_over_p01_exact) {
        (Some(s), Some(e)) => 100.0 * (s - e).abs() / e.abs().max(1e-12),
        _ => 0.0,
    };
    let mut c = init_frame(
        "06. Quasi-1D De Laval Nozzle Normal Shock (N = 200, HLLC + MUSCL)",
        &format!(
            "Jameson RK4 + IRS | conv={} | steps={} | p02/p01 err={p0_err_pct:.3}%",
            res.converged, res.steps
        ),
        &THEME_DARK,
    );
    let left_box = PlotBox {
        x: 100,
        y: 120,
        w: 500,
        h: 500,
    };
    let right_box = PlotBox {
        x: 720,
        y: 120,
        w: 500,
        h: 500,
    };
    draw_xy_axes(
        &mut c,
        &left_box,
        0.0,
        3.0,
        0.0,
        2.5,
        "x [m]",
        "Mach Number M(x) [-]",
        &THEME_DARK,
    );
    draw_xy_axes(
        &mut c,
        &right_box,
        0.0,
        3.0,
        0.0,
        1.0,
        "x [m]",
        "Static Pressure Ratio p / p0 [-]",
        &THEME_DARK,
    );

    let p0 = 101_325.0_f64;
    for w in res.samples.windows(2) {
        let (ax0, ay0) = left_box.map(w[0].x, w[0].exact_mach, 0.0, 3.0, 0.0, 2.5);
        let (ax1, ay1) = left_box.map(w[1].x, w[1].exact_mach, 0.0, 3.0, 0.0, 2.5);
        c.draw_line(ax0, ay0, ax1, ay1, 3.0, [250, 204, 21, 255]);
        let (sx0, sy0) = left_box.map(w[0].x, w[0].mach, 0.0, 3.0, 0.0, 2.5);
        let (sx1, sy1) = left_box.map(w[1].x, w[1].mach, 0.0, 3.0, 0.0, 2.5);
        c.draw_line(sx0, sy0, sx1, sy1, 2.4, [56, 189, 248, 255]);

        let (px0, py0) = right_box.map(w[0].x, w[0].exact_p / p0, 0.0, 3.0, 0.0, 1.0);
        let (px1, py1) = right_box.map(w[1].x, w[1].exact_p / p0, 0.0, 3.0, 0.0, 1.0);
        c.draw_line(px0, py0, px1, py1, 3.0, [250, 204, 21, 255]);
        let (qx0, qy0) = right_box.map(w[0].x, w[0].p / p0, 0.0, 3.0, 0.0, 1.0);
        let (qx1, qy1) = right_box.map(w[1].x, w[1].p / p0, 0.0, 3.0, 0.0, 1.0);
        c.draw_line(qx0, qy0, qx1, qy1, 2.4, [244, 63, 94, 255]);
    }
    c.draw_text(
        left_box.x + 210,
        left_box.y + 38,
        "Amber: Exact | Cyan: FVM",
        2,
        THEME_DARK.text,
    );
    c.draw_text(
        right_box.x + 210,
        right_box.y + 38,
        "Amber: Exact | Red: FVM",
        2,
        THEME_DARK.text,
    );
    c.save_png(&out_dir.join("06_delaval_normal_shock.png"))
        .map_err(|e| e.to_string())
}

fn render_euler2d_field_png(
    res: &ok_solver::Euler2dResult,
    title: &str,
    subtitle: &str,
    cmap: PngColormap,
    draw_wedge_ray: bool,
    out_path: &Path,
) -> Result<(), String> {
    let mut c = init_frame(title, subtitle, &THEME_DARK);
    let pbox = PlotBox {
        x: 60,
        y: 112,
        w: 980,
        h: 540,
    };
    let nx = res.config.nx;
    let ny = res.config.ny;
    let vmin = res.mach_min;
    let vmax = res.mach_max;
    let inv = 1.0 / (vmax - vmin).max(1e-12);
    let y0 = res.domain_y_min;
    let y1 = res.domain_ly;

    // Smooth vertex triangulation on the structured (nx x ny) cell center lattice
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let c00 = &res.cells[j * nx + i];
            let c10 = &res.cells[j * nx + i + 1];
            let c11 = &res.cells[(j + 1) * nx + i + 1];
            let c01 = &res.cells[(j + 1) * nx + i];
            let pt = |cell: &ok_solver::Euler2dCell| {
                let (px, py) = pbox.map(cell.x, cell.y, 0.0, res.domain_lx, y0, y1);
                (px, py, ((cell.mach - vmin) * inv).clamp(0.0, 1.0))
            };
            let p00 = pt(c00);
            let p10 = pt(c10);
            let p11 = pt(c11);
            let p01 = pt(c01);
            c.fill_smooth_triangle(p00, p10, p11, cmap);
            c.fill_smooth_triangle(p00, p11, p01, cmap);
        }
    }
    if draw_wedge_ray {
        if let Some(b) = res.beta_deg {
            // Overlay exact theta-beta-M shock ray in crisp white!
            let xw = 0.25_f64;
            let x_end = res.domain_lx;
            let y_end = ((x_end - xw) * b.exact.to_radians().tan()).min(y1);
            let (ax, ay) = pbox.map(xw, 0.0, 0.0, res.domain_lx, y0, y1);
            let (bx, by) = pbox.map(x_end, y_end, 0.0, res.domain_lx, y0, y1);
            c.draw_line(ax, ay, bx, by, 3.0, [255, 255, 255, 245]);
            c.draw_text(
                (0.5 * (ax + bx)) as i32 - 80,
                (0.5 * (ay + by)) as i32 - 30,
                &format!("Exact beta = {:.2} deg", b.exact),
                2,
                [255, 255, 255, 255],
            );
        }
    }
    c.stroke_rect(pbox.x, pbox.y, pbox.w, pbox.h, 2, THEME_DARK.border);
    c.draw_colorbar(
        pbox.x + pbox.w + 26,
        pbox.y + 30,
        24,
        pbox.h - 60,
        vmin,
        vmax,
        "Mach M [-]",
        cmap,
        THEME_DARK.text,
        THEME_DARK.border,
    );
    c.save_png(out_path).map_err(|e| e.to_string())
}

fn render_07_08_euler2d(out_dir: &Path) -> Result<(), String> {
    let w_res = solve_euler2d(&Euler2dConfig::wedge_default()).map_err(|e| e.to_string())?;
    let b = w_res.beta_deg.unwrap();
    render_euler2d_field_png(
        &w_res,
        "07. 2D Euler Supersonic Oblique Shock Wedge (M = 2.0, theta = 10 deg)",
        &format!(
            "HLLC+MUSCL | beta={:.2} deg (exact {:.2}, {:.2}%) | M2={:.4} ({:.2}%) | White: theta-beta-M",
            b.sim, b.exact, b.err_pct, w_res.mach_down.sim, w_res.mach_down.err_pct
        ),
        PngColormap::Turbo,
        true,
        &out_dir.join("07_euler2d_oblique_wedge.png"),
    )?;

    let r_res =
        solve_euler2d(&Euler2dConfig::shock_reflection_default()).map_err(|e| e.to_string())?;
    let xi = r_res.x_imp.unwrap();
    render_euler2d_field_png(
        &r_res,
        "08. 2D Euler 3-Region Regular Shock Reflection (M = 2.9, theta = 10.94 deg)",
        &format!(
            "HLLC+MUSCL | x_imp={:.3} m (err {:.2}%) | M3={:.4} ({:.2}%) | p3/p1={:.3} ({:.2}%)",
            xi.sim,
            xi.err_pct,
            r_res.mach_down.sim,
            r_res.mach_down.err_pct,
            r_res.p_ratio.sim,
            r_res.p_ratio.err_pct
        ),
        PngColormap::Plasma,
        false,
        &out_dir.join("08_euler2d_shock_reflection.png"),
    )
}

fn render_09_heatsink_pareto(out_dir: &Path) -> Result<(), String> {
    let base = HeatSinkParams::default();
    let rep = run_heatsink_pareto_sweep(
        &base,
        &["aluminum_6061", "copper_pure"],
        &[2, 4, 6],
        &[0.008, 0.012],
        &[0.025, 0.055],
    )
    .map_err(|e| e.to_string())?;
    let hs = &rep.representative_result;

    let mut c = init_frame(
        "09. Finned Heat Sink 2D CHT & Pareto Front (Al 6061 vs Copper, per 1 m depth)",
        &format!(
            "Harmonic-mean CHT | e_imb={:.2e} | flux jump={:.2e} | {} designs, {} Pareto optimal",
            hs.energy_imbalance,
            hs.flux_jump_rel,
            rep.points.len(),
            rep.pareto_indices.len()
        ),
        &THEME_DARK,
    );

    // Left panel: 2D solid+fluid temperature contour map with crisp solid-fin separation
    let lbox = PlotBox {
        x: 46,
        y: 135,
        w: 465,
        h: 470,
    };
    let lx = hs.params.channel_length;
    let ly = hs.params.t_base + hs.params.channel_height;
    let tmin = hs
        .cells
        .iter()
        .map(|p| p.temp_k)
        .fold(f64::INFINITY, f64::min);
    let tmax = hs
        .cells
        .iter()
        .map(|p| p.temp_k)
        .fold(f64::NEG_INFINITY, f64::max);
    let inv = 1.0 / (tmax - tmin).max(1e-9);
    for cell in &hs.cells {
        let (x0p, y1p) = lbox.map(
            cell.x - 0.5 * cell.dx,
            cell.y - 0.5 * cell.dy,
            0.0,
            lx,
            0.0,
            ly,
        );
        let (x1p, y0p) = lbox.map(
            cell.x + 0.5 * cell.dx,
            cell.y + 0.5 * cell.dy,
            0.0,
            lx,
            0.0,
            ly,
        );
        let col = PngColormap::Turbo.sample(((cell.temp_k - tmin) * inv).clamp(0.0, 1.0));
        let rx = x0p.floor() as i32;
        let ry = y0p.floor() as i32;
        let rw = (x1p - x0p).ceil().max(1.0) as i32;
        let rh = (y1p - y0p).ceil().max(1.0) as i32;
        c.fill_rect(rx, ry, rw, rh, col);
        if cell.is_solid {
            // Subtle metallic hatch dots distinguishing solid fins & base from fluid domain
            if (rx + ry) % 8 < 2 {
                c.fill_rect(rx + rw / 2, ry + rh / 2, 2, 2, [245, 248, 255, 130]);
            }
        }
    }
    // Crisp white solid-fluid interface border along top of base plate
    let (_, y_base_px) = lbox.map(0.0, hs.params.t_base, 0.0, lx, 0.0, ly);
    c.draw_line(
        lbox.x as f64,
        y_base_px,
        (lbox.x + lbox.w) as f64,
        y_base_px,
        1.8,
        [248, 250, 252, 220],
    );
    c.stroke_rect(lbox.x, lbox.y, lbox.w, lbox.h, 2, THEME_DARK.border);
    c.draw_text(
        lbox.x + 8,
        lbox.y - 24,
        "2D CHT Temperature T(x,y) [K] (hatched = solid)",
        2,
        THEME_DARK.text,
    );
    c.draw_colorbar(
        lbox.x + lbox.w + 14,
        lbox.y + 30,
        18,
        lbox.h - 60,
        tmin,
        tmax,
        "T [K]",
        PngColormap::Turbo,
        THEME_DARK.text,
        THEME_DARK.border,
    );

    // Right panel: Pareto Front R_th [K/W] vs W_pump [mW/m]
    let rbox = PlotBox {
        x: 795,
        y: 135,
        w: 445,
        h: 470,
    };
    let wmin = 0.0_f64;
    let wmax_mw = rep
        .points
        .iter()
        .map(|p| p.w_pump_w * 1000.0)
        .fold(1.0_f64, f64::max)
        * 1.12;
    let rmin = rep
        .points
        .iter()
        .map(|p| p.r_th_k_per_w)
        .fold(f64::INFINITY, f64::min)
        * 0.90;
    let rmax = rep
        .points
        .iter()
        .map(|p| p.r_th_k_per_w)
        .fold(0.001_f64, f64::max)
        * 1.08;
    draw_xy_axes(
        &mut c,
        &rbox,
        wmin,
        wmax_mw,
        rmin,
        rmax,
        "W_pump [mW/m]",
        "R_th [K/W] (Blue=Al, Amber=Cu)",
        &THEME_DARK,
    );
    // Pareto frontier polyline
    for w in rep.pareto_indices.windows(2) {
        let a = &rep.points[w[0]];
        let b = &rep.points[w[1]];
        let (x0, y0) = rbox.map(
            a.w_pump_w * 1000.0,
            a.r_th_k_per_w,
            wmin,
            wmax_mw,
            rmin,
            rmax,
        );
        let (x1, y1) = rbox.map(
            b.w_pump_w * 1000.0,
            b.r_th_k_per_w,
            wmin,
            wmax_mw,
            rmin,
            rmax,
        );
        c.draw_line(x0, y0, x1, y1, 2.6, [34, 197, 94, 255]);
    }
    for p in &rep.points {
        let (px, py) = rbox.map(
            p.w_pump_w * 1000.0,
            p.r_th_k_per_w,
            wmin,
            wmax_mw,
            rmin,
            rmax,
        );
        let col = if p.solid_id.contains("copper") {
            [245, 158, 11, 255]
        } else {
            [59, 130, 246, 255]
        };
        if p.is_pareto {
            c.draw_circle(px as i32, py as i32, 9, [34, 197, 94, 255]);
            c.draw_circle(px as i32, py as i32, 6, col);
        } else {
            c.draw_circle(px as i32, py as i32, 5, col);
        }
    }
    c.save_png(&out_dir.join("09_heatsink_pareto_cht.png"))
        .map_err(|e| e.to_string())
}

fn render_10_tmr_uplus(out_dir: &Path) -> Result<(), String> {
    // Reuse exact Phase 26 wall-resolved y+_1 < 1.0 NASA TMR 2DZP turbulent flat-plate solver.
    let fp = crate::validation_cmd::solve_flat_plate_sst_resolved(
        crate::validation_cmd::TMR_FLATPLATE_RE_PER_UNIT_LEN,
        crate::validation_cmd::TMR_FLATPLATE_X_REF,
    )?;
    // Note: `fp.u_plus_profile` already stores `[log10(y+), u+]`!
    let mut sim_pts: Vec<(f64, f64)> = fp
        .u_plus_profile
        .iter()
        .filter(|p| (-1.0..=3.6).contains(&p[0]) && p[1].is_finite() && p[1] >= 0.0)
        .map(|p| (p[0], p[1]))
        .collect();
    sim_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let y1_plus = fp.y_plus_min;

    // Load locked NASA TMR raw data file
    let mut tmr_pts: Vec<(f64, f64)> = Vec::new();
    let raw_p = Path::new("validation/datasets/raw/FlatPlate__SST__flatplate_u+y+_sstv.dat");
    if let Ok(raw) = std::fs::read_to_string(raw_p) {
        for line in raw.lines() {
            let s = line.trim();
            if s.is_empty()
                || s.starts_with('#')
                || s.starts_with("TITLE")
                || s.starts_with("VARIABLES")
                || s.starts_with("ZONE")
            {
                continue;
            }
            let cols: Vec<&str> = s.split_whitespace().collect();
            if cols.len() >= 2 {
                if let (Ok(x), Ok(y)) = (cols[0].parse::<f64>(), cols[1].parse::<f64>()) {
                    if (-1.0..=3.6).contains(&x) && (0.0..=32.0).contains(&y) {
                        tmr_pts.push((x, y));
                    }
                }
            }
        }
    }

    let mut c = init_frame(
        "10. NASA TMR 2DZP Flat Plate (Re/L = 5e6, y+_1 < 1) - u+(log10 y+)",
        &format!(
            "Wall-resolved k-omega SST (y+_1 = {y1_plus:.2}) | Cyan: OK-CFD SST | Red: NASA TMR Raw (n={})",
            tmr_pts.len()
        ),
        &THEME_DARK,
    );
    let pbox = PlotBox {
        x: 110,
        y: 118,
        w: 1100,
        h: 515,
    };
    draw_xy_axes(
        &mut c,
        &pbox,
        -1.0,
        3.6,
        0.0,
        30.0,
        "log10(y+)",
        "u+ = u / u_tau  (sublayer u+ = y+, log-law 2.44 ln(y+) + 5.0)",
        &THEME_DARK,
    );
    // Plot analytical viscous sublayer (u+ = y+, y+ <= 11) and log-law (y+ >= 15) in muted gray
    let mut prev_sub: Option<(f64, f64)> = None;
    for k in 0..=60 {
        let lp = -1.0 + 2.05 * (k as f64 / 60.0);
        let yp = 10.0_f64.powf(lp);
        if yp <= 12.0 {
            let pt = pbox.map(lp, yp, -1.0, 3.6, 0.0, 30.0);
            if let Some(pr) = prev_sub {
                c.draw_line(pr.0, pr.1, pt.0, pt.1, 1.5, [148, 163, 184, 160]);
            }
            prev_sub = Some(pt);
        }
    }
    let mut prev_log: Option<(f64, f64)> = None;
    for k in 0..=60 {
        let lp = 1.15 + 2.4 * (k as f64 / 60.0);
        let yp = 10.0_f64.powf(lp);
        let up = (1.0 / 0.41) * yp.ln() + 5.0;
        let pt = pbox.map(lp, up, -1.0, 3.6, 0.0, 30.0);
        if let Some(pr) = prev_log {
            c.draw_line(pr.0, pr.1, pt.0, pt.1, 1.5, [148, 163, 184, 160]);
        }
        prev_log = Some(pt);
    }

    // Plot locked NASA TMR raw points (red circles)
    let step = (tmr_pts.len() / 90).max(1);
    for &(lxv, upv) in tmr_pts.iter().step_by(step) {
        let (px, py) = pbox.map(lxv, upv, -1.0, 3.6, 0.0, 30.0);
        c.draw_circle(px as i32, py as i32, 4, [239, 68, 68, 240]);
    }
    // Plot OK-CFD wall-resolved SST profile (thick cyan line)
    for w in sim_pts.windows(2) {
        let (x0, y0) = pbox.map(w[0].0, w[0].1, -1.0, 3.6, 0.0, 30.0);
        let (x1, y1) = pbox.map(w[1].0, w[1].1, -1.0, 3.6, 0.0, 30.0);
        c.draw_line(x0, y0, x1, y1, 3.2, [56, 189, 248, 255]);
    }
    c.draw_text(
        pbox.x + 28,
        pbox.y + 44,
        "Cyan line: OK-CFD wall-resolved SST (y+ < 1)",
        2,
        [56, 189, 248, 255],
    );
    c.draw_text(
        pbox.x + 28,
        pbox.y + 68,
        "Red dots:  NASA TMR raw data (2DZP SST-V)",
        2,
        [239, 68, 68, 255],
    );
    c.draw_text(
        pbox.x + 28,
        pbox.y + 92,
        "Gray line: analytical sublayer & log-law",
        2,
        THEME_DARK.sub,
    );
    c.save_png(&out_dir.join("10_tmr_flatplate_uplus.png"))
        .map_err(|e| e.to_string())
}

/// CLI entrypoint for `ok-cfd render-showcase --out-dir assets/showcase/`.
pub fn run_showcase_command(out_dir: &Path) -> ExitCode {
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        eprintln!("FAILED: cannot create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }
    type ShowcaseJob = (&'static str, fn(&Path) -> Result<(), String>);
    let jobs: [ShowcaseJob; 9] = [
        ("01_poiseuille_smooth.png", render_01_poiseuille),
        ("02_cavity_re100_smooth_vectors.png", render_02_cavity),
        ("03_de_vahl_davis_ra1e5_temp.png", render_03_de_vahl_davis),
        ("04_bfs_er1125_sst.png", render_04_bfs_sst),
        ("05_naca2412_airfoil_cgrid.png", render_05_naca2412),
        ("06_delaval_normal_shock.png", render_06_delaval),
        ("07+08_euler2d_wedge_and_reflection", render_07_08_euler2d),
        ("09_heatsink_pareto_cht.png", render_09_heatsink_pareto),
        ("10_tmr_flatplate_uplus.png", render_10_tmr_uplus),
    ];
    for (name, func) in jobs {
        let t0 = std::time::Instant::now();
        if let Err(e) = func(out_dir) {
            eprintln!("FAILED rendering {name}: {e}");
            return ExitCode::FAILURE;
        }
        println!(
            "SHOWCASE_RENDERED {name} ({:.0} ms)",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    let expected = [
        "01_poiseuille_smooth.png",
        "02_cavity_re100_smooth_vectors.png",
        "03_de_vahl_davis_ra1e5_temp.png",
        "04_bfs_er1125_sst.png",
        "05_naca2412_airfoil_cgrid.png",
        "06_delaval_normal_shock.png",
        "07_euler2d_oblique_wedge.png",
        "08_euler2d_shock_reflection.png",
        "09_heatsink_pareto_cht.png",
        "10_tmr_flatplate_uplus.png",
    ];
    for fname in expected {
        let p = out_dir.join(fname);
        let bytes = match std::fs::read(&p) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("FAILED reading {}: {e}", p.display());
                return ExitCode::FAILURE;
            }
        };
        let Some((w, h)) = ok_io::inspect_png_header(&bytes) else {
            eprintln!("FAILED invalid PNG header in {}", p.display());
            return ExitCode::FAILURE;
        };
        if w != 1280 || h != 720 {
            eprintln!("FAILED wrong PNG size in {}: {w}x{h}", p.display());
            return ExitCode::FAILURE;
        }
        println!("SHOWCASE_PNG {} {}x{} bytes={}", fname, w, h, bytes.len());
    }
    println!("SHOWCASE_DONE=PASS (count=10)");
    ExitCode::SUCCESS
}
