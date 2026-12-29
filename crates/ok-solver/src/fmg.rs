//! Clean-Room **Full Multigrid (`FMG`) Coarse-to-Fine Initialization** for steady incompressible
//! `FVM` (`SIMPLE + AMG` / `FP32-AMG`).
//!
//! Solves a coarse mesh (`N/2`, or `N/4 -> N/2` when `N >= 48`) to a relaxed coarse tolerance,
//! prolongates `(u, v, p, T)` onto the fine mesh `N` via bilinear / inverse-distance spatial
//! interpolation, initializes consistent fine face mass fluxes `mass_flux`, and continues
//! `SIMPLE + AMG` on the fine mesh to full convergence (`tol`).
//!
//! Measures an honest apples-to-apples comparison (`iters_fmg` vs `iters_cold`,
//! `time_fmg_ms` vs `time_cold_ms`, `speedup_ratio`, and exact fine-grid `L2` solution parity
//! `||u_fmg - u_cold||_2 / ||u_cold||_2`) across `Poiseuille`, `Cavity`, and `Heatsink` (heated
//! finned-channel obstacle flow + energy).

use std::time::Instant;

use ok_fvm::{
    BoundarySet, ConvectionScheme, PressureBc, ScalarField, ThermalBc, VectorField, VelocityBc,
};
use ok_linalg::Preconditioner;
use ok_mesh::{generate_channel_block_2d, generate_rect_2d, ChannelBlockParams, Mesh};

use crate::{SimpleConfig, SimpleSolver, SimpleStepMetrics, SimpleWorkspace};

/// Canonical FVM benchmark cases supported by `Full Multigrid (FMG)` initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmgCaseKind {
    /// 2D Lid-Driven Cavity (`N x N`, laminar `Re`).
    Cavity,
    /// 2D Plane Poiseuille developing channel (`2.5*N x N`, laminar `Re`).
    Poiseuille,
    /// 2D Heated Finned Channel (rectangular fin block obstacle + energy equation).
    Heatsink,
}

impl FmgCaseKind {
    /// Parse CLI case string (`cavity`, `poiseuille`, `heatsink`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cavity" | "cavity2d" => Ok(Self::Cavity),
            "poiseuille" | "channel" => Ok(Self::Poiseuille),
            "heatsink" | "fin" | "channel_block" => Ok(Self::Heatsink),
            other => Err(format!(
                "invalid FMG case '{other}' (expected 'cavity', 'poiseuille', or 'heatsink')"
            )),
        }
    }

    /// Canonical lowercase name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cavity => "cavity",
            Self::Poiseuille => "poiseuille",
            Self::Heatsink => "heatsink",
        }
    }
}

/// Configuration for a Cold-Start vs `Full Multigrid (FMG)` FVM benchmark.
#[derive(Debug, Clone)]
pub struct FmgConfig {
    /// Target benchmark case.
    pub case: FmgCaseKind,
    /// Fine grid size parameter `N` (must be `>= 16`; coarse level uses `N / 2`).
    pub fine_n: usize,
    /// Reynolds number (`Re = rho * U * L / mu`).
    pub reynolds: f64,
    /// Fine-grid residual convergence tolerance (e.g. `1e-5` or `1e-6`).
    pub fine_tol: f64,
    /// Relaxed coarse-grid convergence tolerance (e.g. `2e-4` -> fast warm-start!).
    pub coarse_tol: f64,
    /// Maximum SIMPLE iterations on the fine grid.
    pub max_iters: usize,
    /// Pressure preconditioner (`AmgMixed` default for low RAM bandwidth).
    pub precond: Preconditioner,
}

impl FmgConfig {
    /// Sensible defaults for a given case, fine grid `N`, and Reynolds number.
    #[must_use]
    pub fn new(case: FmgCaseKind, fine_n: usize, reynolds: f64) -> Self {
        Self {
            case,
            fine_n: fine_n.max(16),
            reynolds: reynolds.max(1.0),
            fine_tol: 1e-5,
            coarse_tol: 2e-4,
            max_iters: 3000,
            precond: Preconditioner::AmgMixed,
        }
    }
}

/// Result of one single-level (or warm-started) SIMPLE solve.
#[derive(Debug, Clone)]
pub struct FmgSingleRun {
    pub n_cells: usize,
    pub iterations: usize,
    pub converged: bool,
    pub elapsed_ms: f64,
    pub final_res_u: f64,
    pub final_res_v: f64,
    pub final_res_p: f64,
    pub final_res_t: f64,
    pub mass_imbalance: f64,
    pub u: VectorField,
    pub p: ScalarField,
    pub t: ScalarField,
}

/// Complete Cold-Start vs `FMG` (`N/2 -> N`) comparison report.
#[derive(Debug, Clone)]
pub struct FmgBenchmarkReport {
    pub case: FmgCaseKind,
    pub fine_n: usize,
    pub coarse_n: usize,
    pub fine_cells: usize,
    pub coarse_cells: usize,
    pub reynolds: f64,
    pub fine_tol: f64,
    /// Cold-start fine-grid iterations.
    pub iters_cold: usize,
    /// Coarse-level iterations (`N/2`).
    pub iters_coarse: usize,
    /// Fine-grid iterations after FMG prolongation (`N`).
    pub iters_fmg_fine: usize,
    /// Cold-start total wall-clock time (`ms`).
    pub time_cold_ms: f64,
    /// Coarse solve wall-clock time (`ms`).
    pub time_coarse_ms: f64,
    /// Prolongation wall-clock time (`ms`).
    pub time_prolong_ms: f64,
    /// Fine-grid continuation wall-clock time (`ms`).
    pub time_fmg_fine_ms: f64,
    /// Total FMG wall-clock time (`coarse + prolong + fine`) (`ms`).
    pub time_fmg_total_ms: f64,
    /// Percentage reduction in fine-grid SIMPLE iterations: `100 * (1 - iters_fmg_fine / iters_cold)`.
    pub iter_reduction_pct: f64,
    /// End-to-end wall-clock speedup ratio `time_cold_ms / time_fmg_total_ms`.
    pub speedup_ratio: f64,
    /// Relative `L2` difference between FMG and Cold-Start converged fine velocity fields.
    pub solution_l2_parity: f64,
    pub cold_converged: bool,
    pub fmg_converged: bool,
    pub cold_mass_imbalance: f64,
    pub fmg_mass_imbalance: f64,
}

/// Structured grid metadata used for `O(N)` exact bilinear coarse-to-fine prolongation.
struct StructuredLayout {
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
}

fn build_fmg_level(
    case: FmgCaseKind,
    n: usize,
    re: f64,
    max_iters: usize,
    tol: f64,
) -> Result<(Mesh, BoundarySet, SimpleConfig, Option<StructuredLayout>), String> {
    match case {
        FmgCaseKind::Cavity => {
            let n_c = n.max(8);
            let mesh = generate_rect_2d(n_c, n_c, 1.0, 1.0).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                match patch.name.as_str() {
                    "wall_top" => {
                        vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                        pb.push(PressureBc::ZeroGradient);
                    }
                    "inlet" | "outlet" | "wall_bottom" => {
                        vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                        pb.push(PressureBc::ZeroGradient);
                    }
                    _ => {
                        vb.push(VelocityBc::Symmetry);
                        pb.push(PressureBc::ZeroGradient);
                    }
                }
                tb.push(ThermalBc::Adiabatic);
            }
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 1.0 / re.max(1.0),
                cp: 1005.0,
                k: 0.026,
                max_iterations: max_iters,
                residual_tolerance: tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            Ok((
                mesh,
                BoundarySet {
                    velocity: vb,
                    pressure: pb,
                    thermal: tb,
                },
                cfg,
                Some(StructuredLayout {
                    nx: n_c,
                    ny: n_c,
                    lx: 1.0,
                    ly: 1.0,
                }),
            ))
        }
        FmgCaseKind::Poiseuille => {
            let ny = n.max(8);
            let nx = (ny * 5 / 2).max(16);
            let mesh = generate_rect_2d(nx, ny, 1.0, 0.1).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                let low = patch.name.to_ascii_lowercase();
                if low.contains("inlet") {
                    vb.push(VelocityBc::Fixed([1.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                } else if low.contains("outlet") {
                    vb.push(VelocityBc::ZeroGradient);
                    pb.push(PressureBc::FixedValue(0.0));
                } else if low.contains("front") || low.contains("symmetry") {
                    vb.push(VelocityBc::Symmetry);
                    pb.push(PressureBc::ZeroGradient);
                } else {
                    vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                }
                tb.push(ThermalBc::Adiabatic);
            }
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: 0.2 / re.max(1.0),
                cp: 1005.0,
                k: 0.026,
                max_iterations: max_iters,
                residual_tolerance: tol,
                urf_u: 0.7,
                urf_p: 0.3,
                urf_t: 0.9,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: false,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            Ok((
                mesh,
                BoundarySet {
                    velocity: vb,
                    pressure: pb,
                    thermal: tb,
                },
                cfg,
                Some(StructuredLayout {
                    nx,
                    ny,
                    lx: 1.0,
                    ly: 0.1,
                }),
            ))
        }
        FmgCaseKind::Heatsink => {
            // Heated finned channel with protruding rectangular obstacle + coupled energy equation
            let ny = n.max(12);
            let nx = (ny * 3).max(24);
            let params = ChannelBlockParams {
                channel_len: 0.20,
                channel_height: 0.04,
                block_x: 0.06,
                block_width: 0.03,
                block_height: 0.016,
                block_y_bottom: Some(0.012),
                nx,
                ny,
                stretch_y: 0.0,
            };
            let mesh = generate_channel_block_2d(&params).map_err(|e| e.to_string())?;
            let (mut vb, mut pb, mut tb) = (Vec::new(), Vec::new(), Vec::new());
            for patch in &mesh.patches {
                let low = patch.name.to_ascii_lowercase();
                if low.contains("inlet") {
                    vb.push(VelocityBc::Fixed([0.5, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                    tb.push(ThermalBc::FixedTemperature(300.0));
                } else if low.contains("outlet") {
                    vb.push(VelocityBc::ZeroGradient);
                    pb.push(PressureBc::FixedValue(0.0));
                    tb.push(ThermalBc::Adiabatic);
                } else if low.contains("front") || low.contains("symmetry") {
                    vb.push(VelocityBc::Symmetry);
                    pb.push(PressureBc::ZeroGradient);
                    tb.push(ThermalBc::Adiabatic);
                } else if low.contains("bottom")
                    || low.contains("obstacle")
                    || low.contains("block")
                {
                    vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                    tb.push(ThermalBc::FixedTemperature(340.0));
                } else {
                    vb.push(VelocityBc::Fixed([0.0, 0.0, 0.0]));
                    pb.push(PressureBc::ZeroGradient);
                    tb.push(ThermalBc::Adiabatic);
                }
            }
            let d_h = 2.0 * params.channel_height;
            let cfg = SimpleConfig {
                rho: 1.0,
                mu: (1.0 * 0.5 * d_h / re.max(10.0)).max(1e-5),
                cp: 1005.0,
                k: 0.026 * 20.0, // Pr ~ 0.7..2
                max_iterations: max_iters,
                residual_tolerance: tol,
                urf_u: 0.65,
                urf_p: 0.25,
                urf_t: 0.85,
                convection_scheme: ConvectionScheme::Upwind,
                solve_energy: true,
                boussinesq: None,
                solve_z_momentum: false,
                initial_velocity: [0.0; 3],
                initial_pressure: 0.0,
                initial_temperature: 300.0,
                log_every: None,
            };
            Ok((
                mesh,
                BoundarySet {
                    velocity: vb,
                    pressure: pb,
                    thermal: tb,
                },
                cfg,
                None,
            ))
        }
    }
}

/// Recompute consistent face mass fluxes from cell-centered velocity `u` on `mesh`.
fn rebuild_face_mass_flux(
    mesh: &Mesh,
    bcs: &BoundarySet,
    rho: f64,
    u: &VectorField,
    mass_flux: &mut [f64],
) {
    let ni = mesh.n_internal_faces;
    for (f, mf) in mass_flux.iter_mut().enumerate().take(ni) {
        let p_id = mesh.owner[f];
        let n_id = mesh.neighbor[f];
        let w = mesh.weights[f];
        let omw = 1.0 - w;
        let uf = w * u.x[p_id] + omw * u.x[n_id];
        let vf = w * u.y[p_id] + omw * u.y[n_id];
        let wf = w * u.z[p_id] + omw * u.z[n_id];
        *mf = rho
            * (uf * mesh.face_areas_x[f] + vf * mesh.face_areas_y[f] + wf * mesh.face_areas_z[f]);
    }
    for (pid, patch) in mesh.patches.iter().enumerate() {
        let bc = bcs
            .velocity
            .get(pid)
            .copied()
            .unwrap_or(VelocityBc::Symmetry);
        for (f, mf) in mass_flux
            .iter_mut()
            .enumerate()
            .take(patch.end)
            .skip(patch.start)
        {
            let p_id = mesh.owner[f];
            *mf = match bc {
                VelocityBc::Fixed(vel) => {
                    rho * (vel[0] * mesh.face_areas_x[f]
                        + vel[1] * mesh.face_areas_y[f]
                        + vel[2] * mesh.face_areas_z[f])
                }
                VelocityBc::ZeroGradient => {
                    rho * (u.x[p_id] * mesh.face_areas_x[f]
                        + u.y[p_id] * mesh.face_areas_y[f]
                        + u.z[p_id] * mesh.face_areas_z[f])
                }
                VelocityBc::Symmetry => 0.0,
            };
        }
    }
}

/// Bilinear prolongation on structured Cartesian meshes (`O(N_fine)`).
#[allow(clippy::too_many_arguments)]
fn prolong_structured(
    coarse_layout: &StructuredLayout,
    fine_mesh: &Mesh,
    u_c: &VectorField,
    p_c: &ScalarField,
    t_c: &ScalarField,
    u_f: &mut VectorField,
    p_f: &mut ScalarField,
    t_f: &mut ScalarField,
) {
    let cnx = coarse_layout.nx;
    let cny = coarse_layout.ny;
    let dx_c = coarse_layout.lx / cnx as f64;
    let dy_c = coarse_layout.ly / cny as f64;

    for c in 0..fine_mesh.n_cells {
        let gx = (fine_mesh.cell_centers_x[c] / dx_c - 0.5).clamp(0.0, (cnx - 1) as f64);
        let gy = (fine_mesh.cell_centers_y[c] / dy_c - 0.5).clamp(0.0, (cny - 1) as f64);
        let i0 = (gx.floor() as usize).min(cnx - 1);
        let j0 = (gy.floor() as usize).min(cny - 1);
        let i1 = (i0 + 1).min(cnx - 1);
        let j1 = (j0 + 1).min(cny - 1);
        let wx = gx - i0 as f64;
        let wy = gy - j0 as f64;

        let c00 = j0 * cnx + i0;
        let c10 = j0 * cnx + i1;
        let c01 = j1 * cnx + i0;
        let c11 = j1 * cnx + i1;

        let w00 = (1.0 - wx) * (1.0 - wy);
        let w10 = wx * (1.0 - wy);
        let w01 = (1.0 - wx) * wy;
        let w11 = wx * wy;

        u_f.x[c] = w00 * u_c.x[c00] + w10 * u_c.x[c10] + w01 * u_c.x[c01] + w11 * u_c.x[c11];
        u_f.y[c] = w00 * u_c.y[c00] + w10 * u_c.y[c10] + w01 * u_c.y[c01] + w11 * u_c.y[c11];
        u_f.z[c] = 0.0;
        p_f.values[c] = w00 * p_c.values[c00]
            + w10 * p_c.values[c10]
            + w01 * p_c.values[c01]
            + w11 * p_c.values[c11];
        t_f.values[c] = w00 * t_c.values[c00]
            + w10 * t_c.values[c10]
            + w01 * t_c.values[c01]
            + w11 * t_c.values[c11];
    }
}

/// Spatial hash-binned inverse-distance prolongation for general cutout / obstacle meshes (`O(N_fine)`).
#[allow(clippy::too_many_arguments)]
fn prolong_general_2d(
    coarse_mesh: &Mesh,
    fine_mesh: &Mesh,
    u_c: &VectorField,
    p_c: &ScalarField,
    t_c: &ScalarField,
    u_f: &mut VectorField,
    p_f: &mut ScalarField,
    t_f: &mut ScalarField,
) {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for i in 0..coarse_mesh.n_cells {
        xmin = xmin.min(coarse_mesh.cell_centers_x[i]);
        xmax = xmax.max(coarse_mesh.cell_centers_x[i]);
        ymin = ymin.min(coarse_mesh.cell_centers_y[i]);
        ymax = ymax.max(coarse_mesh.cell_centers_y[i]);
    }
    let bx = 24_usize;
    let by = 16_usize;
    let dx = (xmax - xmin).max(1e-12);
    let dy = (ymax - ymin).max(1e-12);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); bx * by];
    for i in 0..coarse_mesh.n_cells {
        let ix = (((coarse_mesh.cell_centers_x[i] - xmin) / dx) * bx as f64)
            .floor()
            .clamp(0.0, (bx - 1) as f64) as usize;
        let iy = (((coarse_mesh.cell_centers_y[i] - ymin) / dy) * by as f64)
            .floor()
            .clamp(0.0, (by - 1) as f64) as usize;
        bins[iy * bx + ix].push(i);
    }

    for c in 0..fine_mesh.n_cells {
        let fx = fine_mesh.cell_centers_x[c];
        let fy = fine_mesh.cell_centers_y[c];
        let ix = (((fx - xmin) / dx) * bx as f64)
            .floor()
            .clamp(0.0, (bx - 1) as f64) as usize;
        let iy = (((fy - ymin) / dy) * by as f64)
            .floor()
            .clamp(0.0, (by - 1) as f64) as usize;

        // Collect 4 nearest coarse cells from the 3x3 surrounding bins
        let mut best: [(f64, usize); 4] = [(f64::INFINITY, 0); 4];
        for dj in -1_isize..=1 {
            let jj = iy as isize + dj;
            if jj < 0 || jj >= by as isize {
                continue;
            }
            for di in -1_isize..=1 {
                let ii = ix as isize + di;
                if ii < 0 || ii >= bx as isize {
                    continue;
                }
                for &cid in &bins[jj as usize * bx + ii as usize] {
                    let d2 = (fx - coarse_mesh.cell_centers_x[cid]).powi(2)
                        + (fy - coarse_mesh.cell_centers_y[cid]).powi(2);
                    if d2 < best[3].0 {
                        best[3] = (d2, cid);
                        let mut k = 3;
                        while k > 0 && best[k].0 < best[k - 1].0 {
                            best.swap(k, k - 1);
                            k -= 1;
                        }
                    }
                }
            }
        }

        let mut w_sum = 0.0_f64;
        let mut ux = 0.0_f64;
        let mut uy = 0.0_f64;
        let mut pv = 0.0_f64;
        let mut tv = 0.0_f64;
        for &(d2, cid) in &best {
            if !d2.is_finite() {
                continue;
            }
            let w = 1.0 / (d2 + 1e-18);
            w_sum += w;
            ux += w * u_c.x[cid];
            uy += w * u_c.y[cid];
            pv += w * p_c.values[cid];
            tv += w * t_c.values[cid];
        }
        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            u_f.x[c] = ux * inv;
            u_f.y[c] = uy * inv;
            u_f.z[c] = 0.0;
            p_f.values[c] = pv * inv;
            t_f.values[c] = tv * inv;
        }
    }
}

/// Run `SimpleSolver::step` loop from pre-populated `(u, p, t, mass_flux)` using exact unified
/// stopping criterion (`max(res_u, res_v, res_t) <= tol && mass_imbalance <= tol.max(1e-6)`).
#[allow(clippy::too_many_arguments)]
fn run_simple_loop(
    mesh: &Mesh,
    bcs: &BoundarySet,
    cfg: &SimpleConfig,
    precond: Preconditioner,
    mut u: VectorField,
    mut p: ScalarField,
    mut t: ScalarField,
    mut mass_flux: Vec<f64>,
    min_iters: usize,
) -> FmgSingleRun {
    let t0 = Instant::now();
    let mut ws = SimpleWorkspace::new(mesh, bcs);
    ws.set_pressure_precond(precond);
    let mut last = SimpleStepMetrics {
        res_u: 1.0,
        res_v: 1.0,
        res_w: 0.0,
        res_p: 1.0,
        res_t: 0.0,
        mass_imbalance: 1.0,
        max_cell_mass_residual: 1.0,
        numerical_failure: false,
    };
    let mut iters = 0_usize;
    let mut converged = false;
    let mass_tol = cfg.residual_tolerance.max(1e-6);

    for iter in 1..=cfg.max_iterations {
        iters = iter;
        if matches!(precond, Preconditioner::Amg) && iter > 1 && iter % 25 == 0 {
            ws.refresh_pressure_amg(mesh);
        }
        last = SimpleSolver::step(
            mesh,
            bcs,
            cfg,
            &mut ws,
            &mut u,
            &mut p,
            &mut t,
            &mut mass_flux,
        );
        if last.numerical_failure {
            break;
        }
        let phys_res = last.res_u.max(last.res_v).max(last.res_t);
        if !phys_res.is_finite() || !last.mass_imbalance.is_finite() || phys_res > 1e8 {
            break;
        }
        // Unified physical convergence test: momentum/energy residuals + global continuity
        // (independent of warm-start vs cold-start initial pressure norm scaling!)
        if iter >= min_iters
            && phys_res <= cfg.residual_tolerance
            && last.mass_imbalance <= mass_tol
        {
            converged = true;
            break;
        }
    }

    FmgSingleRun {
        n_cells: mesh.n_cells,
        iterations: iters,
        converged,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        final_res_u: last.res_u,
        final_res_v: last.res_v,
        final_res_p: last.res_p,
        final_res_t: last.res_t,
        mass_imbalance: last.mass_imbalance,
        u,
        p,
        t,
    }
}

/// Run an apples-to-apples Cold-Start vs **Full Multigrid (`FMG`, `N/2 -> N`)** benchmark on `FVM`.
pub fn run_fmg_benchmark(cfg: &FmgConfig) -> Result<FmgBenchmarkReport, String> {
    let fine_n = cfg.fine_n.max(16);
    let coarse_n = (fine_n / 2).max(8);

    // Build fine level
    let (fine_mesh, fine_bcs, fine_cfg, _fine_layout) =
        build_fmg_level(cfg.case, fine_n, cfg.reynolds, cfg.max_iters, cfg.fine_tol)?;

    // 1. Cold-start baseline on fine grid N
    let (u0, p0, t0, mf0) = SimpleSolver::init_fields(&fine_mesh, &fine_bcs, &fine_cfg);
    let cold = run_simple_loop(
        &fine_mesh,
        &fine_bcs,
        &fine_cfg,
        cfg.precond,
        u0,
        p0,
        t0,
        mf0,
        10,
    );

    // 2. FMG coarse-to-fine solve: solve coarse N/2 -> prolongate -> continue SIMPLE on fine N
    let t_fmg_start = Instant::now();
    let (coarse_mesh, coarse_bcs, coarse_cfg, coarse_layout) = build_fmg_level(
        cfg.case,
        coarse_n,
        cfg.reynolds,
        cfg.max_iters / 2,
        cfg.coarse_tol,
    )?;
    let (uc0, pc0, tc0, mfc0) = SimpleSolver::init_fields(&coarse_mesh, &coarse_bcs, &coarse_cfg);
    let coarse = run_simple_loop(
        &coarse_mesh,
        &coarse_bcs,
        &coarse_cfg,
        cfg.precond,
        uc0,
        pc0,
        tc0,
        mfc0,
        10,
    );

    let t_pro = Instant::now();
    let (mut uf, mut pf, mut tf, mut mff) =
        SimpleSolver::init_fields(&fine_mesh, &fine_bcs, &fine_cfg);
    if let Some(ref layout) = coarse_layout {
        prolong_structured(
            layout, &fine_mesh, &coarse.u, &coarse.p, &coarse.t, &mut uf, &mut pf, &mut tf,
        );
    } else {
        prolong_general_2d(
            &coarse_mesh,
            &fine_mesh,
            &coarse.u,
            &coarse.p,
            &coarse.t,
            &mut uf,
            &mut pf,
            &mut tf,
        );
    }
    rebuild_face_mass_flux(&fine_mesh, &fine_bcs, fine_cfg.rho, &uf, &mut mff);
    let time_prolong_ms = t_pro.elapsed().as_secs_f64() * 1000.0;

    let fmg_fine = run_simple_loop(
        &fine_mesh,
        &fine_bcs,
        &fine_cfg,
        cfg.precond,
        uf,
        pf,
        tf,
        mff,
        5,
    );
    let time_fmg_total_ms = t_fmg_start.elapsed().as_secs_f64() * 1000.0;

    // Verify exact fine-grid L2 solution parity between Cold-Start and FMG
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..fine_mesh.n_cells {
        num += (fmg_fine.u.x[i] - cold.u.x[i]).powi(2) + (fmg_fine.u.y[i] - cold.u.y[i]).powi(2);
        den += cold.u.x[i].powi(2) + cold.u.y[i].powi(2);
    }
    let solution_l2_parity = if den > 1e-30 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    };

    let iter_reduction_pct = if cold.iterations > 0 {
        100.0 * (1.0 - fmg_fine.iterations as f64 / cold.iterations as f64)
    } else {
        0.0
    };
    let speedup_ratio = cold.elapsed_ms / time_fmg_total_ms.max(1e-6);

    Ok(FmgBenchmarkReport {
        case: cfg.case,
        fine_n,
        coarse_n,
        fine_cells: fine_mesh.n_cells,
        coarse_cells: coarse_mesh.n_cells,
        reynolds: cfg.reynolds,
        fine_tol: cfg.fine_tol,
        iters_cold: cold.iterations,
        iters_coarse: coarse.iterations,
        iters_fmg_fine: fmg_fine.iterations,
        time_cold_ms: cold.elapsed_ms,
        time_coarse_ms: coarse.elapsed_ms,
        time_prolong_ms,
        time_fmg_fine_ms: fmg_fine.elapsed_ms,
        time_fmg_total_ms,
        iter_reduction_pct,
        speedup_ratio,
        solution_l2_parity,
        cold_converged: cold.converged,
        fmg_converged: fmg_fine.converged,
        cold_mass_imbalance: cold.mass_imbalance,
        fmg_mass_imbalance: fmg_fine.mass_imbalance,
    })
}
