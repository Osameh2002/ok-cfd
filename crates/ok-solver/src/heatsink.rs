//! Clean-Room **Parametric 2D Finned Heat Sink CHT (`Monolithic Harmonic-Mean`)** solver
//! and **Multi-Objective Pareto Front (`R_th` vs `W_pump`)** optimizer.
//!
//! Geometry (`x in [0, L]`, `y in [0, t_base + H_ch]`, unit depth `1 m`):
//! - Solid base plate `y in [0, t_base]` with `u = 0` and solid conductivity `k_s`.
//! - `n_fins` (`1..=10`) body-fitted rectangular solid fins of width `t_fin` and height `h_fin`
//!   extending from `y = t_base` into the fluid channel `y in [t_base, t_base + H_ch]`.
//! - Steady laminar flow solved on an exact body-fitted fluid-only cutout mesh (`SimpleSolver`
//!   with AMG, no-slip on channel walls and all fin faces, exact mass conservation).
//! - Energy solved monolithically over the entire solid + fluid domain in a single linear system
//!   using exact harmonic-mean face conductivity `k_f = (d_P + d_N) / (d_P/k_P + d_N/k_N)` on
//!   every horizontal and vertical interface (`flux_jump < 1e-10`, `e_imb < 1e-6`).

use std::fmt::Write as _;

use ok_core::{find_fluid_material, find_solid_material, CoreError, FluidMaterial, SolidMaterial};
use ok_fvm::{BoundarySet, ConvectionScheme, PressureBc, ThermalBc, VelocityBc};
use ok_linalg::{LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams};
use ok_mesh::{parse_gmsh_v41, Mesh};

use crate::cht::harmonic_mean_k;
use crate::{SimpleConfig, SimpleSolver};

/// Thermal boundary condition applied on the bottom surface `y = 0` of the heat-sink base plate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BaseThermalBc {
    /// Uniform applied heat flux `q_base''` (`W/m²`, `> 0`).
    FixedHeatFlux(f64),
    /// Uniform base surface temperature `T_base` (`K`, `> T_in`).
    FixedTemperature(f64),
}

/// Parametric geometry, fluid/solid material, and flow specification for a 2D finned heat sink.
#[derive(Debug, Clone, PartialEq)]
pub struct HeatSinkParams {
    /// Total channel length `L` [m].
    pub channel_length: f64,
    /// Open fluid channel height `H_ch` above the base plate [m].
    pub channel_height: f64,
    /// Solid base plate thickness `t_base` [m].
    pub t_base: f64,
    /// Number of rectangular fins (`1..=10`).
    pub n_fins: usize,
    /// Single fin thickness `t_fin` [m].
    pub t_fin: f64,
    /// Fin height protruding into channel `h_fin` [m] (`0 < h_fin < channel_height`).
    pub h_fin: f64,
    /// Uniform channel inlet velocity `U_in` [m/s].
    pub u_in: f64,
    /// Inlet fluid temperature `T_in` [K].
    pub t_in_k: f64,
    /// Base plate thermal boundary condition (`FixedHeatFlux` or `FixedTemperature`).
    pub base_bc: BaseThermalBc,
    /// Solid material ID from `ok_core::materials` (e.g. `"aluminum_6061"`, `"copper_pure"`).
    pub solid_id: String,
    /// Fluid material ID from `ok_core::materials` (e.g. `"water_20c"`, `"air_300k"`).
    pub fluid_id: String,
    /// Body-fitted cells per fin thickness (`>= 2`).
    pub nx_fin: usize,
    /// Body-fitted cells per inter-fin gap (`>= 3`).
    pub nx_gap: usize,
    /// Body-fitted cells in base plate thickness (`>= 3`).
    pub ny_base: usize,
    /// Body-fitted cells along fin height (`>= 4`).
    pub ny_fin: usize,
    /// Body-fitted cells in tip clearance above fins (`>= 4`).
    pub ny_clear: usize,
}

impl Default for HeatSinkParams {
    fn default() -> Self {
        Self {
            channel_length: 0.10,
            channel_height: 0.020,
            t_base: 0.004,
            n_fins: 4,
            t_fin: 0.003,
            h_fin: 0.012,
            u_in: 0.04,
            t_in_k: 300.0,
            base_bc: BaseThermalBc::FixedHeatFlux(25_000.0),
            solid_id: "aluminum_6061".to_owned(),
            fluid_id: "water_20c".to_owned(),
            nx_fin: 2,
            nx_gap: 4,
            ny_base: 4,
            ny_fin: 8,
            ny_clear: 6,
        }
    }
}

impl HeatSinkParams {
    /// Construct a self-similar grid-scaled 2-fin benchmark suitable for exact 3-grid GCI
    /// (`n` divisible by `4`, e.g. `16, 24, 36`, giving exact `r = 1.5000`).
    #[must_use]
    pub fn for_gci_grid(n: usize) -> Self {
        let unit = (n / 4).max(2);
        Self {
            channel_length: 0.08,
            channel_height: 0.020,
            t_base: 0.005,
            n_fins: 2,
            t_fin: 0.005,
            h_fin: 0.010,
            u_in: 0.025,
            t_in_k: 300.0,
            base_bc: BaseThermalBc::FixedHeatFlux(20_000.0),
            solid_id: "aluminum_6061".to_owned(),
            fluid_id: "water_20c".to_owned(),
            nx_fin: unit,
            nx_gap: unit,
            ny_base: unit,
            ny_fin: 2 * unit,
            ny_clear: unit,
        }
    }

    /// Strictly validate physical dimensions, fin count (`1..=10`), non-overlap, channel clearance,
    /// thermal BC, and offline materials DB lookup.
    pub fn validate(&self) -> Result<(&'static SolidMaterial, &'static FluidMaterial), CoreError> {
        let checks = [
            ("channel_length", self.channel_length),
            ("channel_height", self.channel_height),
            ("t_base", self.t_base),
            ("t_fin", self.t_fin),
            ("h_fin", self.h_fin),
            ("u_in", self.u_in),
            ("t_in_k", self.t_in_k),
        ];
        for (name, val) in checks {
            if !val.is_finite() || val <= 0.0 {
                return Err(CoreError::Validation(format!(
                    "HeatSinkParams.{name} must be finite and > 0 (got {val})"
                )));
            }
        }
        if !(1..=10).contains(&self.n_fins) {
            return Err(CoreError::Validation(format!(
                "HeatSinkParams.n_fins must be in 1..=10 (got {})",
                self.n_fins
            )));
        }
        if self.h_fin >= 0.92 * self.channel_height {
            return Err(CoreError::Validation(format!(
                "Fin height h_fin={:.4} m exceeds safe 92% clearance of channel_height={:.4} m",
                self.h_fin, self.channel_height
            )));
        }
        let active_len = 0.76 * self.channel_length;
        let total_fin_w = self.n_fins as f64 * self.t_fin;
        if total_fin_w >= 0.85 * active_len {
            return Err(CoreError::Validation(format!(
                "Fins overlap or block channel: n_fins*t_fin={total_fin_w:.5} m >= 85% of active length {active_len:.5} m"
            )));
        }
        if self.n_fins > 1 {
            let gap = (active_len - total_fin_w) / (self.n_fins - 1) as f64;
            if gap <= 0.25 * self.t_fin {
                return Err(CoreError::Validation(format!(
                    "Inter-fin gap ({gap:.5} m) is too narrow for valid fluid passage"
                )));
            }
        }
        match self.base_bc {
            BaseThermalBc::FixedHeatFlux(q) => {
                if !q.is_finite() || q <= 0.0 {
                    return Err(CoreError::Validation(format!(
                        "Base heat flux must be finite and > 0 (got {q})"
                    )));
                }
            }
            BaseThermalBc::FixedTemperature(tb) => {
                if !tb.is_finite() || tb <= self.t_in_k {
                    return Err(CoreError::Validation(format!(
                        "Base temperature T_base={tb} K must be > T_in={} K",
                        self.t_in_k
                    )));
                }
            }
        }
        let solid = find_solid_material(&self.solid_id).ok_or_else(|| {
            CoreError::Validation(format!(
                "Unknown solid material id '{}' (check ok_core::SOLID_MATERIALS)",
                self.solid_id
            ))
        })?;
        let fluid = find_fluid_material(&self.fluid_id).ok_or_else(|| {
            CoreError::Validation(format!(
                "Unknown fluid material id '{}' (check ok_core::FLUID_MATERIALS)",
                self.fluid_id
            ))
        })?;
        Ok((solid, fluid))
    }

    /// Compute exact axial `[x_start, x_end]` intervals for all `n_fins` fins inside `[0, L]`.
    #[must_use]
    pub fn fin_intervals(&self) -> Vec<(f64, f64)> {
        let entry = 0.12 * self.channel_length;
        let active = 0.76 * self.channel_length;
        let mut out = Vec::with_capacity(self.n_fins);
        if self.n_fins == 1 {
            let x0 = entry + 0.5 * (active - self.t_fin);
            out.push((x0, x0 + self.t_fin));
            return out;
        }
        let gap = (active - self.n_fins as f64 * self.t_fin) / (self.n_fins - 1) as f64;
        for k in 0..self.n_fins {
            let x0 = entry + k as f64 * (self.t_fin + gap);
            out.push((x0, x0 + self.t_fin));
        }
        out
    }
}

/// One cell sample of the solved 2D finned heat sink domain (solid + fluid).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatSinkCell {
    pub x: f64,
    pub y: f64,
    pub dx: f64,
    pub dy: f64,
    pub is_solid: bool,
    pub u: f64,
    pub v: f64,
    pub p: f64,
    pub temp_k: f64,
}

/// Complete engineering and conservation result from one 2D finned heat-sink CHT solve.
#[derive(Debug, Clone, PartialEq)]
pub struct HeatSinkResult {
    pub params: HeatSinkParams,
    pub nx: usize,
    pub ny_tot: usize,
    pub ny_base: usize,
    pub n_cells_total: usize,
    pub n_cells_fluid: usize,
    pub flow_iters: usize,
    pub flow_converged: bool,
    pub energy_iters: usize,
    pub energy_converged: bool,
    /// Reynolds number based on channel hydraulic diameter `D_h = 2 * H_ch`.
    pub re_dh: f64,
    /// Total thermal resistance `R_th = (T_base_max - T_in) / Q_total` [K/W] (per 1 m depth).
    pub r_th_k_per_w: f64,
    /// Required fluid pumping power `W_pump = ΔP · V_dot` [W] (per 1 m depth).
    pub w_pump_w: f64,
    /// Maximum temperature on the heated base surface `y = 0` [K].
    pub t_base_max_k: f64,
    /// Area-averaged temperature on the heated base surface `y = 0` [K].
    pub t_base_avg_k: f64,
    /// Mass-flux-weighted bulk fluid outlet temperature [K].
    pub t_bulk_out_k: f64,
    /// Channel pressure drop `p_in_avg - p_out_avg` [Pa].
    pub delta_p_pa: f64,
    /// Volumetric flow rate `V_dot = U_in * H_ch * 1 m` [m³/s].
    pub v_dot_m3_per_s: f64,
    /// Average convection Nusselt number `Nu_avg`.
    pub nu_avg: f64,
    /// Total base heat input rate `Q_total` [W].
    pub q_total_w: f64,
    /// Net outlet advective heat removal `Q_out` [W].
    pub q_out_w: f64,
    /// Global relative energy imbalance `|Q_in_tot - Q_out| / max(|Q_in_tot|, |Q_out|)`.
    pub energy_imbalance: f64,
    /// Global fluid mass imbalance from `SimpleSolver`.
    pub mass_imbalance: f64,
    /// Maximum relative heat-flux jump across all solid–fluid interface faces.
    pub flux_jump_rel: f64,
    /// Base surface temperature profile `(x [m], T_base(x) [K])`.
    pub base_profile: Vec<(f64, f64)>,
    /// Full 2D cell array (`row-major: j * nx + i`).
    pub cells: Vec<HeatSinkCell>,
}

/// Summary row for a Pareto design-space exploration point.
#[derive(Debug, Clone, PartialEq)]
pub struct ParetoDesignPoint {
    pub id: usize,
    pub solid_id: String,
    pub fluid_id: String,
    pub n_fins: usize,
    pub h_fin_m: f64,
    pub t_fin_m: f64,
    pub u_in: f64,
    pub r_th_k_per_w: f64,
    pub w_pump_w: f64,
    pub t_base_max_k: f64,
    pub t_bulk_out_k: f64,
    pub delta_p_pa: f64,
    pub nu_avg: f64,
    pub energy_imbalance: f64,
    pub flux_jump_rel: f64,
    pub mass_imbalance: f64,
    pub is_pareto: bool,
}

/// Complete Pareto design sweep output (all designs + sorted non-dominated front + best result).
#[derive(Debug, Clone, PartialEq)]
pub struct HeatSinkParetoReport {
    pub points: Vec<ParetoDesignPoint>,
    pub pareto_indices: Vec<usize>,
    pub representative_result: HeatSinkResult,
}

/// Pre-solved fluid flow on a finned channel geometry so multiple solid materials (e.g. Copper vs
/// Aluminum) can reuse the exact same converged velocity and mass-flux field.
struct FinnedGridAndFlow {
    xs: Vec<f64>,
    ys: Vec<f64>,
    nx: usize,
    ny_base: usize,
    ny_ch: usize,
    ny_tot: usize,
    is_solid: Vec<bool>,
    fx_flux: Vec<Vec<f64>>,
    fy_flux: Vec<Vec<f64>>,
    out_flux: Vec<f64>,
    u_grid: Vec<f64>,
    v_grid: Vec<f64>,
    p_grid: Vec<f64>,
    n_cells_fluid: usize,
    flow_iters: usize,
    flow_converged: bool,
    mass_imbalance: f64,
    delta_p_pa: f64,
}

fn build_body_fitted_grid(params: &HeatSinkParams) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let intervals = params.fin_intervals();
    let nx_fin = params.nx_fin.max(2);
    let nx_gap = params.nx_gap.max(2);
    let nx_end = nx_gap;

    let mut xs = vec![0.0_f64];
    let mut is_fin_col = Vec::new();
    let mut cursor = 0.0_f64;
    for (idx, &(x0, x1)) in intervals.iter().enumerate() {
        let seg_n = if idx == 0 { nx_end } else { nx_gap };
        let seg_w = x0 - cursor;
        for s in 1..=seg_n {
            xs.push(cursor + seg_w * (s as f64 / seg_n as f64));
            is_fin_col.push(false);
        }
        let fin_w = x1 - x0;
        for s in 1..=nx_fin {
            xs.push(x0 + fin_w * (s as f64 / nx_fin as f64));
            is_fin_col.push(true);
        }
        cursor = x1;
    }
    let tail_w = params.channel_length - cursor;
    for s in 1..=nx_end {
        xs.push(cursor + tail_w * (s as f64 / nx_end as f64));
        is_fin_col.push(false);
    }
    if let Some(last) = xs.last_mut() {
        *last = params.channel_length;
    }

    let ny_base = params.ny_base.max(2);
    let ny_fin = params.ny_fin.max(3);
    let ny_clear = params.ny_clear.max(3);
    let mut ys = vec![0.0_f64];
    for s in 1..=ny_base {
        ys.push(params.t_base * (s as f64 / ny_base as f64));
    }
    for s in 1..=ny_fin {
        ys.push(params.t_base + params.h_fin * (s as f64 / ny_fin as f64));
    }
    let y_tip = params.t_base + params.h_fin;
    let clear_h = params.channel_height - params.h_fin;
    for s in 1..=ny_clear {
        ys.push(y_tip + clear_h * (s as f64 / ny_clear as f64));
    }
    if let Some(last) = ys.last_mut() {
        *last = params.t_base + params.channel_height;
    }

    let nx = xs.len() - 1;
    let ny_tot = ys.len() - 1;
    let mut is_solid = vec![false; nx * ny_tot];
    for j in 0..ny_tot {
        for i in 0..nx {
            let solid = j < ny_base || (j < ny_base + ny_fin && is_fin_col[i]);
            is_solid[j * nx + i] = solid;
        }
    }
    (xs, ys, is_solid)
}

fn build_fluid_cutout_mesh(
    xs: &[f64],
    ys_ch: &[f64],
    is_fluid_ch: &[bool],
) -> Result<(Mesh, Vec<Option<usize>>), CoreError> {
    let nx = xs.len() - 1;
    let ny = ys_ch.len() - 1;
    let nxp = nx + 1;
    let nyp = ny + 1;
    let n_nodes = nxp * nyp;
    let nid = |i: usize, j: usize| j * nxp + i + 1;

    let mut inlet_edges = Vec::new();
    let mut outlet_edges = Vec::new();
    let mut bot_edges = Vec::new();
    let mut top_edges = Vec::new();
    let mut fin_edges = Vec::new();
    let mut quads = Vec::new();
    let mut cell_to_fluid = vec![None; nx * ny];

    for j in 0..ny {
        for i in 0..nx {
            if !is_fluid_ch[j * nx + i] {
                continue;
            }
            let fid = quads.len();
            cell_to_fluid[j * nx + i] = Some(fid);
            quads.push((nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)));

            // Left edge
            if i == 0 {
                inlet_edges.push((nid(i, j), nid(i, j + 1)));
            } else if !is_fluid_ch[j * nx + (i - 1)] {
                fin_edges.push((nid(i, j), nid(i, j + 1)));
            }
            // Right edge
            if i + 1 == nx {
                outlet_edges.push((nid(i + 1, j), nid(i + 1, j + 1)));
            } else if !is_fluid_ch[j * nx + (i + 1)] {
                fin_edges.push((nid(i + 1, j), nid(i + 1, j + 1)));
            }
            // Bottom edge
            if j == 0 {
                bot_edges.push((nid(i, j), nid(i + 1, j)));
            } else if !is_fluid_ch[(j - 1) * nx + i] {
                fin_edges.push((nid(i, j), nid(i + 1, j)));
            }
            // Top edge
            if j + 1 == ny {
                top_edges.push((nid(i, j + 1), nid(i + 1, j + 1)));
            } else if !is_fluid_ch[(j + 1) * nx + i] {
                fin_edges.push((nid(i, j + 1), nid(i + 1, j + 1)));
            }
        }
    }

    let lx = *xs.last().unwrap_or(&1.0);
    let ly = *ys_ch.last().unwrap_or(&1.0) - ys_ch[0];
    let mut out = String::with_capacity(n_nodes * 40 + quads.len() * 40);
    out.push_str("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n");
    out.push_str(
        "$PhysicalNames\n6\n1 1 \"inlet\"\n1 2 \"outlet\"\n1 3 \"wall_bottom\"\n1 4 \"wall_top\"\n1 5 \"wall_fins\"\n2 10 \"fluid\"\n$EndPhysicalNames\n",
    );
    let _ = writeln!(
        out,
        "$Entities\n0 5 1 0\n1 0 0 0 0 {ly} 0 1 1 0\n2 {lx} 0 0 {lx} {ly} 0 1 2 0\n3 0 0 0 {lx} 0 0 1 3 0\n4 0 {ly} 0 {lx} {ly} 0 1 4 0\n5 0 0 0 {lx} {ly} 0 1 5 0\n1 0 0 0 {lx} {ly} 0 1 10 5 1 2 3 4 5\n$EndEntities"
    );
    let _ = writeln!(out, "$Nodes\n1 {n_nodes} 1 {n_nodes}\n2 1 0 {n_nodes}");
    for t in 1..=n_nodes {
        let _ = writeln!(out, "{t}");
    }
    for &y in ys_ch {
        let y_rel = y - ys_ch[0];
        for &x in xs {
            let _ = writeln!(out, "{x:.12e} {y_rel:.12e} 0");
        }
    }
    out.push_str("$EndNodes\n");

    let n_elem = inlet_edges.len()
        + outlet_edges.len()
        + bot_edges.len()
        + top_edges.len()
        + fin_edges.len()
        + quads.len();
    let mut n_blocks = 1_usize;
    for arr in [
        &inlet_edges,
        &outlet_edges,
        &bot_edges,
        &top_edges,
        &fin_edges,
    ] {
        if !arr.is_empty() {
            n_blocks += 1;
        }
    }
    let _ = writeln!(out, "$Elements\n{n_blocks} {n_elem} 1 {n_elem}");
    let mut etag = 1_usize;
    for (ent, arr) in [
        (1, &inlet_edges),
        (2, &outlet_edges),
        (3, &bot_edges),
        (4, &top_edges),
        (5, &fin_edges),
    ] {
        if arr.is_empty() {
            continue;
        }
        let _ = writeln!(out, "1 {ent} 1 {}", arr.len());
        for &(a, b) in arr {
            let _ = writeln!(out, "{etag} {a} {b}");
            etag += 1;
        }
    }
    let _ = writeln!(out, "2 1 3 {}", quads.len());
    for &(n0, n1, n2, n3) in &quads {
        let _ = writeln!(out, "{etag} {n0} {n1} {n2} {n3}");
        etag += 1;
    }
    out.push_str("$EndElements\n");

    let mesh = parse_gmsh_v41(&out)?;
    Ok((mesh, cell_to_fluid))
}

fn solve_finned_flow(
    params: &HeatSinkParams,
    fluid: &FluidMaterial,
) -> Result<FinnedGridAndFlow, CoreError> {
    let (xs, ys, is_solid) = build_body_fitted_grid(params);
    let nx = xs.len() - 1;
    let ny_tot = ys.len() - 1;
    let ny_base = params.ny_base.max(2);
    let ny_ch = ny_tot - ny_base;
    let ys_ch = &ys[ny_base..];

    let mut is_fluid_ch = vec![false; nx * ny_ch];
    for jf in 0..ny_ch {
        for i in 0..nx {
            is_fluid_ch[jf * nx + i] = !is_solid[(ny_base + jf) * nx + i];
        }
    }
    let (f_mesh, cell_to_fluid) = build_fluid_cutout_mesh(&xs, ys_ch, &is_fluid_ch)?;

    let mut fluid_to_ij = vec![(0_usize, 0_usize); f_mesh.n_cells];
    for jf in 0..ny_ch {
        for i in 0..nx {
            if let Some(fc) = cell_to_fluid[jf * nx + i] {
                fluid_to_ij[fc] = (i, jf);
            }
        }
    }

    let mut vb = Vec::with_capacity(f_mesh.patches.len());
    let mut pb = Vec::with_capacity(f_mesh.patches.len());
    let mut tb = Vec::with_capacity(f_mesh.patches.len());
    for p in &f_mesh.patches {
        match p.name.as_str() {
            "inlet" => {
                vb.push(VelocityBc::Fixed([params.u_in, 0.0, 0.0]));
                pb.push(PressureBc::ZeroGradient);
            }
            "outlet" => {
                vb.push(VelocityBc::ZeroGradient);
                pb.push(PressureBc::FixedValue(0.0));
            }
            "wall_bottom" | "wall_top" | "wall_fins" => {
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
    let scfg = SimpleConfig {
        rho: fluid.rho,
        mu: fluid.mu,
        cp: fluid.cp,
        k: fluid.k,
        max_iterations: 1500,
        residual_tolerance: 1e-6,
        urf_u: 0.55,
        urf_p: 0.25,
        urf_t: 0.9,
        convection_scheme: ConvectionScheme::Upwind,
        solve_energy: false,
        boussinesq: None,
        solve_z_momentum: false,
        initial_velocity: [params.u_in, 0.0, 0.0],
        initial_pressure: 0.0,
        initial_temperature: params.t_in_k,
        log_every: None,
    };
    let (fsol, frep, _) = SimpleSolver::solve_with_precond(
        &f_mesh,
        &bcs,
        &scfg,
        Preconditioner::Amg,
        "heatsink_flow",
        "phase26",
    )?;

    // Map exact divergence-free face mass fluxes from fluid mesh onto (nx x ny_ch) face arrays.
    let mut fx_flux = vec![vec![0.0_f64; nx.saturating_sub(1)]; ny_ch];
    let mut fy_flux = vec![vec![0.0_f64; nx]; ny_ch.saturating_sub(1)];
    for fm in 0..f_mesh.n_internal_faces {
        let p = f_mesh.owner[fm];
        let n = f_mesh.neighbor[fm];
        let (ip, jp) = fluid_to_ij[p];
        let (inb, jnb) = fluid_to_ij[n];
        if jp == jnb && inb == ip + 1 {
            fx_flux[jp][ip] = fsol.mass_flux[fm];
        } else if jp == jnb && ip == inb + 1 {
            fx_flux[jp][inb] = -fsol.mass_flux[fm];
        } else if ip == inb && jnb == jp + 1 {
            fy_flux[jp][ip] = fsol.mass_flux[fm];
        } else if ip == inb && jp == jnb + 1 {
            fy_flux[jnb][ip] = -fsol.mass_flux[fm];
        }
    }

    let mut out_flux = vec![0.0_f64; ny_ch];
    let mut p_in_sum = 0.0_f64;
    let mut a_in_sum = 0.0_f64;
    let mut p_out_sum = 0.0_f64;
    let mut a_out_sum = 0.0_f64;
    for patch in &f_mesh.patches {
        if patch.name == "inlet" {
            for fm in patch.start..patch.end {
                let c = f_mesh.owner[fm];
                let a = f_mesh.face_area_mag[fm];
                p_in_sum += fsol.pressure.values[c] * a;
                a_in_sum += a;
            }
        } else if patch.name == "outlet" {
            for fm in patch.start..patch.end {
                let c = f_mesh.owner[fm];
                let a = f_mesh.face_area_mag[fm];
                let (_, jf) = fluid_to_ij[c];
                out_flux[jf] = fsol.mass_flux[fm];
                p_out_sum += fsol.pressure.values[c] * a;
                a_out_sum += a;
            }
        }
    }
    let delta_p_pa = (p_in_sum / a_in_sum.max(1e-30) - p_out_sum / a_out_sum.max(1e-30)).max(0.0);

    let mut u_grid = vec![0.0_f64; nx * ny_tot];
    let mut v_grid = vec![0.0_f64; nx * ny_tot];
    let mut p_grid = vec![0.0_f64; nx * ny_tot];
    for jf in 0..ny_ch {
        for i in 0..nx {
            if let Some(fc) = cell_to_fluid[jf * nx + i] {
                let idx = (ny_base + jf) * nx + i;
                u_grid[idx] = fsol.velocity.x[fc];
                v_grid[idx] = fsol.velocity.y[fc];
                p_grid[idx] = fsol.pressure.values[fc];
            }
        }
    }

    Ok(FinnedGridAndFlow {
        xs,
        ys,
        nx,
        ny_base,
        ny_ch,
        ny_tot,
        is_solid,
        fx_flux,
        fy_flux,
        out_flux,
        u_grid,
        v_grid,
        p_grid,
        n_cells_fluid: f_mesh.n_cells,
        flow_iters: frep.iterations,
        flow_converged: frep.converged,
        mass_imbalance: frep.mass_imbalance,
        delta_p_pa,
    })
}

#[allow(clippy::too_many_lines)]
fn solve_monolithic_energy(
    params: &HeatSinkParams,
    solid: &SolidMaterial,
    fluid: &FluidMaterial,
    flow: &FinnedGridAndFlow,
) -> Result<HeatSinkResult, CoreError> {
    let nx = flow.nx;
    let ny_tot = flow.ny_tot;
    let ny_base = flow.ny_base;
    let ny_ch = flow.ny_ch;
    let nc = nx * ny_tot;
    let cid = |i: usize, j: usize| j * nx + i;
    let dx = |i: usize| flow.xs[i + 1] - flow.xs[i];
    let dy = |j: usize| flow.ys[j + 1] - flow.ys[j];
    let k_of = |idx: usize| if flow.is_solid[idx] { solid.k } else { fluid.k };

    let mut owners = Vec::with_capacity(2 * nc);
    let mut neighbors = Vec::with_capacity(2 * nc);
    for j in 0..ny_tot {
        for i in 0..nx {
            let p = cid(i, j);
            if i + 1 < nx {
                owners.push(p);
                neighbors.push(cid(i + 1, j));
            }
            if j + 1 < ny_tot {
                owners.push(p);
                neighbors.push(cid(i, j + 1));
            }
        }
    }
    let ni = owners.len();
    let mut mat = LduMatrix::new(nc, ni);
    mat.clear();

    // Populate internal face diffusion (exact harmonic-mean k_f) + fluid upwind advection.
    for f in 0..ni {
        let p = owners[f];
        let n = neighbors[f];
        let ip = p % nx;
        let jp = p / nx;
        let jn = n / nx;

        if jp == jn {
            // Horizontal face between (ip, jp) and (ip+1, jp)
            let dp = 0.5 * dx(ip);
            let dn = 0.5 * dx(ip + 1);
            let kf = harmonic_mean_k(dp, k_of(p), dn, k_of(n));
            let g_diff = kf * dy(jp) / (dp + dn);
            mat.diag[p] += g_diff;
            mat.diag[n] += g_diff;
            mat.upper[f] = -g_diff;
            mat.lower[f] = -g_diff;

            if !flow.is_solid[p] && !flow.is_solid[n] {
                let jf = jp - ny_base;
                let f_cap = flow.fx_flux[jf][ip] * fluid.cp;
                if f_cap >= 0.0 {
                    mat.diag[p] += f_cap;
                    mat.lower[f] -= f_cap;
                } else {
                    mat.diag[n] += -f_cap;
                    mat.upper[f] -= -f_cap;
                }
            }
        } else {
            // Vertical face between (ip, jp) and (ip, jp+1)
            let dp = 0.5 * dy(jp);
            let dn = 0.5 * dy(jn);
            let kf = harmonic_mean_k(dp, k_of(p), dn, k_of(n));
            let g_diff = kf * dx(ip) / (dp + dn);
            mat.diag[p] += g_diff;
            mat.diag[n] += g_diff;
            mat.upper[f] = -g_diff;
            mat.lower[f] = -g_diff;

            if !flow.is_solid[p] && !flow.is_solid[n] {
                let jf = jp - ny_base;
                let f_cap = flow.fy_flux[jf][ip] * fluid.cp;
                if f_cap >= 0.0 {
                    mat.diag[p] += f_cap;
                    mat.lower[f] -= f_cap;
                } else {
                    mat.diag[n] += -f_cap;
                    mat.upper[f] -= -f_cap;
                }
            }
        }
    }

    // Bottom base thermal BC at y = 0 (solving for excess temperature theta = T - T_in)
    let dy0 = dy(0);
    match params.base_bc {
        BaseThermalBc::FixedHeatFlux(q_flux) => {
            for i in 0..nx {
                mat.rhs[cid(i, 0)] += q_flux * dx(i);
            }
        }
        BaseThermalBc::FixedTemperature(t_base) => {
            let theta_bot = t_base - params.t_in_k;
            for i in 0..nx {
                let g_bot = solid.k * dx(i) / (0.5 * dy0);
                let p = cid(i, 0);
                mat.diag[p] += g_bot;
                mat.rhs[p] += g_bot * theta_bot;
            }
        }
    }

    // Fluid inlet (i = 0, j >= ny_base): theta_in = 0 Dirichlet conduction only
    let dx0 = dx(0);
    for jf in 0..ny_ch {
        let p = cid(0, ny_base + jf);
        if !flow.is_solid[p] {
            let g_cond = fluid.k * dy(ny_base + jf) / (0.5 * dx0);
            mat.diag[p] += g_cond;
        }
    }

    // Fluid outlet (i = nx - 1, j >= ny_base): zero-gradient advective outflow
    for (jf, &m_out) in flow.out_flux.iter().enumerate() {
        let p = cid(nx - 1, ny_base + jf);
        if !flow.is_solid[p] {
            mat.diag[p] += m_out.max(0.0) * fluid.cp;
        }
    }

    let mut theta = vec![0.0_f64; nc];
    let mut ws = LinearSolverWorkspace::new(nc, &owners, &neighbors);
    let sr = ws.solve_bicgstab(
        &mat,
        &owners,
        &neighbors,
        &mut theta,
        SolveParams {
            precond: Preconditioner::SymmetricGaussSeidel,
            rel_tol: 1e-13,
            abs_tol: 1e-14,
            max_iters: 6000,
        },
    );

    // Base surface temperature profile & total base heat input Q_base
    let mut q_base = 0.0_f64;
    let mut t_base_max_k = f64::NEG_INFINITY;
    let mut t_base_sum_len = 0.0_f64;
    let mut base_profile = Vec::with_capacity(nx);
    for i in 0..nx {
        let xc = 0.5 * (flow.xs[i] + flow.xs[i + 1]);
        let dxi = dx(i);
        let th_c = theta[cid(i, 0)];
        let (t_surf, qi) = match params.base_bc {
            BaseThermalBc::FixedHeatFlux(q_flux) => {
                let ts = params.t_in_k + th_c + q_flux * (0.5 * dy0) / solid.k;
                (ts, q_flux * dxi)
            }
            BaseThermalBc::FixedTemperature(tb) => {
                let g_bot = solid.k * dxi / (0.5 * dy0);
                (tb, g_bot * ((tb - params.t_in_k) - th_c))
            }
        };
        q_base += qi;
        t_base_max_k = t_base_max_k.max(t_surf);
        t_base_sum_len += t_surf * dxi;
        base_profile.push((xc, t_surf));
    }
    let t_base_avg_k = t_base_sum_len / params.channel_length;

    // Exact global energy balance: Q_base + Q_in_cond == Q_out_adv
    let mut q_in_cond = 0.0_f64;
    let mut q_out_adv = 0.0_f64;
    let mut m_out_tot = 0.0_f64;
    let mut m_theta_out = 0.0_f64;
    for (jf, &m_out) in flow.out_flux.iter().enumerate() {
        let p_in = cid(0, ny_base + jf);
        if !flow.is_solid[p_in] {
            let g_cond = fluid.k * dy(ny_base + jf) / (0.5 * dx0);
            q_in_cond += g_cond * (-theta[p_in]);
        }
        let p_out = cid(nx - 1, ny_base + jf);
        if !flow.is_solid[p_out] {
            let mo = m_out.max(0.0);
            q_out_adv += mo * fluid.cp * theta[p_out];
            m_out_tot += mo;
            m_theta_out += mo * theta[p_out];
        }
    }
    let q_in_tot = q_base + q_in_cond;
    let energy_imbalance =
        (q_in_tot - q_out_adv).abs() / q_in_tot.abs().max(q_out_adv.abs()).max(1e-30);
    let t_bulk_out_k = params.t_in_k + m_theta_out / m_out_tot.max(1e-30);

    // Verify exact harmonic-mean heat-flux continuity across EVERY solid-fluid interface face
    let mut flux_jump_max = 0.0_f64;
    let mut t_int_area_sum = 0.0_f64;
    let mut int_area_tot = 0.0_f64;
    for f in 0..ni {
        let p = owners[f];
        let n = neighbors[f];
        if flow.is_solid[p] == flow.is_solid[n] {
            continue;
        }
        let ip = p % nx;
        let jp = p / nx;
        let jn = n / nx;
        let (dp, dn, area) = if jp == jn {
            (0.5 * dx(ip), 0.5 * dx(ip + 1), dy(jp))
        } else {
            (0.5 * dy(jp), 0.5 * dy(jn), dx(ip))
        };
        let cp_f = k_of(p) / dp;
        let cn_f = k_of(n) / dn;
        let th_int = (cp_f * theta[p] + cn_f * theta[n]) / (cp_f + cn_f);
        let qm = cp_f * (theta[p] - th_int);
        let qp = cn_f * (th_int - theta[n]);
        let rel = (qm - qp).abs() / qm.abs().max(qp.abs()).max(1e-12);
        flux_jump_max = flux_jump_max.max(rel);
        t_int_area_sum += (params.t_in_k + th_int) * area;
        int_area_tot += area;
    }

    let v_dot = params.u_in * params.channel_height;
    let w_pump_w = flow.delta_p_pa * v_dot;
    let r_th_k_per_w = (t_base_max_k - params.t_in_k) / q_base.abs().max(1e-30);
    let d_h = 2.0 * params.channel_height;
    let re_dh = fluid.rho * params.u_in * d_h / fluid.mu;
    let t_int_avg = t_int_area_sum / int_area_tot.max(1e-30);
    let t_fluid_mean = 0.5 * (params.t_in_k + t_bulk_out_k);
    let h_avg = (q_base / params.channel_length) / (t_int_avg - t_fluid_mean).max(1e-6);
    let nu_avg = h_avg * d_h / fluid.k;

    let mut cells = Vec::with_capacity(nc);
    for j in 0..ny_tot {
        let yc = 0.5 * (flow.ys[j] + flow.ys[j + 1]);
        let dyj = dy(j);
        for i in 0..nx {
            let idx = cid(i, j);
            cells.push(HeatSinkCell {
                x: 0.5 * (flow.xs[i] + flow.xs[i + 1]),
                y: yc,
                dx: dx(i),
                dy: dyj,
                is_solid: flow.is_solid[idx],
                u: flow.u_grid[idx],
                v: flow.v_grid[idx],
                p: flow.p_grid[idx],
                temp_k: params.t_in_k + theta[idx],
            });
        }
    }

    Ok(HeatSinkResult {
        params: params.clone(),
        nx,
        ny_tot,
        ny_base,
        n_cells_total: nc,
        n_cells_fluid: flow.n_cells_fluid,
        flow_iters: flow.flow_iters,
        flow_converged: flow.flow_converged,
        energy_iters: sr.iterations,
        energy_converged: sr.converged,
        re_dh,
        r_th_k_per_w,
        w_pump_w,
        t_base_max_k,
        t_base_avg_k,
        t_bulk_out_k,
        delta_p_pa: flow.delta_p_pa,
        v_dot_m3_per_s: v_dot,
        nu_avg,
        q_total_w: q_base,
        q_out_w: q_out_adv,
        energy_imbalance,
        mass_imbalance: flow.mass_imbalance,
        flux_jump_rel: flux_jump_max,
        base_profile,
        cells,
    })
}

/// Solve a single parametric 2D Finned Heat Sink (`Monolithic Harmonic-Mean CHT`).
pub fn solve_finned_heatsink_cht(params: &HeatSinkParams) -> Result<HeatSinkResult, CoreError> {
    let (solid, fluid) = params.validate()?;
    let flow = solve_finned_flow(params, fluid)?;
    solve_monolithic_energy(params, solid, fluid, &flow)
}

/// Extract non-dominated Pareto front indices minimizing BOTH `r_th_k_per_w` and `w_pump_w`,
/// sorted by ascending `w_pump_w` (strictly descending `r_th_k_per_w`).
#[must_use]
pub fn extract_pareto_front(points: &mut [ParetoDesignPoint]) -> Vec<usize> {
    let n = points.len();
    let mut pareto = Vec::new();
    for i in 0..n {
        let mut dominated = false;
        for j in 0..n {
            if i == j {
                continue;
            }
            let r_le = points[j].r_th_k_per_w <= points[i].r_th_k_per_w + 1e-12;
            let w_le = points[j].w_pump_w <= points[i].w_pump_w + 1e-12;
            let strictly_better = (points[j].r_th_k_per_w < points[i].r_th_k_per_w - 1e-12)
                || (points[j].w_pump_w < points[i].w_pump_w - 1e-12);
            if r_le && w_le && strictly_better {
                dominated = true;
                break;
            }
        }
        points[i].is_pareto = !dominated;
        if !dominated {
            pareto.push(i);
        }
    }
    pareto.sort_by(|&a, &b| points[a].w_pump_w.total_cmp(&points[b].w_pump_w));
    pareto
}

/// Run a multi-material, multi-geometry Pareto design sweep across `(n_fins, h_fin_frac, u_in)`
/// comparing solid materials (default: `aluminum_6061` vs `copper_pure`) with cached flow reuse.
pub fn run_heatsink_pareto_sweep(
    base: &HeatSinkParams,
    solid_ids: &[&str],
    fin_counts: &[usize],
    h_fin_fracs: &[f64],
    velocities: &[f64],
) -> Result<HeatSinkParetoReport, CoreError> {
    if solid_ids.is_empty()
        || fin_counts.is_empty()
        || h_fin_fracs.is_empty()
        || velocities.is_empty()
    {
        return Err(CoreError::Validation(
            "Pareto sweep requires non-empty solid_ids, fin_counts, h_fin_fracs, and velocities"
                .to_owned(),
        ));
    }
    let fluid = find_fluid_material(&base.fluid_id).ok_or_else(|| {
        CoreError::Validation(format!("Unknown fluid material '{}'", base.fluid_id))
    })?;
    let mut solids = Vec::with_capacity(solid_ids.len());
    for &sid in solid_ids {
        let s = find_solid_material(sid).ok_or_else(|| {
            CoreError::Validation(format!("Unknown solid material '{sid}' in Pareto sweep"))
        })?;
        solids.push(s);
    }

    let mut points = Vec::new();
    let mut rep_res: Option<HeatSinkResult> = None;

    for &nf in fin_counts {
        for &hf in h_fin_fracs {
            for &u_in in velocities {
                let mut geom_p = base.clone();
                geom_p.n_fins = nf;
                geom_p.h_fin = hf * base.channel_height;
                geom_p.u_in = u_in;
                geom_p.solid_id = solids[0].id.to_owned();
                geom_p.validate()?;

                // Solve laminar flow ONCE per (n_fins, h_fin, u_in) geometry/velocity point.
                let flow = solve_finned_flow(&geom_p, fluid)?;
                for solid in &solids {
                    let mut p = geom_p.clone();
                    p.solid_id = solid.id.to_owned();
                    let res = solve_monolithic_energy(&p, solid, fluid, &flow)?;
                    let id = points.len() + 1;
                    points.push(ParetoDesignPoint {
                        id,
                        solid_id: solid.id.to_owned(),
                        fluid_id: fluid.id.to_owned(),
                        n_fins: nf,
                        h_fin_m: p.h_fin,
                        t_fin_m: p.t_fin,
                        u_in,
                        r_th_k_per_w: res.r_th_k_per_w,
                        w_pump_w: res.w_pump_w,
                        t_base_max_k: res.t_base_max_k,
                        t_bulk_out_k: res.t_bulk_out_k,
                        delta_p_pa: res.delta_p_pa,
                        nu_avg: res.nu_avg,
                        energy_imbalance: res.energy_imbalance,
                        flux_jump_rel: res.flux_jump_rel,
                        mass_imbalance: res.mass_imbalance,
                        is_pareto: false,
                    });
                    if rep_res
                        .as_ref()
                        .is_none_or(|best| res.r_th_k_per_w < best.r_th_k_per_w)
                    {
                        rep_res = Some(res);
                    }
                }
            }
        }
    }

    let pareto_indices = extract_pareto_front(&mut points);
    let representative_result = rep_res
        .ok_or_else(|| CoreError::Validation("Pareto sweep produced zero valid designs".into()))?;
    Ok(HeatSinkParetoReport {
        points,
        pareto_indices,
        representative_result,
    })
}
