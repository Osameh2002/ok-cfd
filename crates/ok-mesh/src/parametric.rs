//! Clean-Room internal parametric 2D geometry & mesh generators (extruded unit slab `z in [0, 1]`)
//! so students can build quality FVM meshes directly in `ok-cfd` without external Gmsh setup:
//! 1. **Nozzle / Diffuser 2D** (smooth mapped-quad, optional converging-diverging throat)
//! 2. **90° Elbow / Bend 2D** (single seamless curvilinear grid with strictly positive Jacobian)
//! 3. **Channel + Rectangular Block 2D** (body-fitted grid cutout with named `obstacle` patch)
//! 4. **Parametric Backward-Facing Step (BFS) 2D** (arbitrary `ER = (H_in + H) / H_in`, including
//!    exact `ER = 1.125` preset matching Driver & Seegmiller 1985)

use ok_core::CoreError;

use crate::geometry::finalize_mesh_geometry;
use crate::structured::generate_bfs_2d;
use crate::{BoundaryPatch, CellKind, Mesh};

/// Symmetric hyperbolic-tangent 1D clustering across `[0, length]`.
fn tanh_coords(n: usize, length: f64, beta: f64) -> Vec<f64> {
    if beta <= 1e-12 {
        return (0..=n).map(|i| length * i as f64 / n as f64).collect();
    }
    let denom = beta.tanh();
    (0..=n)
        .map(|i| {
            let xi = i as f64 / n as f64;
            0.5 * length * (1.0 + (beta * (2.0 * xi - 1.0)).tanh() / denom)
        })
        .collect()
}

/// Parameters for a smooth 2D Nozzle / Diffuser (or converging-diverging nozzle when
/// `throat_height` is `Some`). Symmetric about `y = 0` (`y in [-h(x)/2, +h(x)/2]`).
#[derive(Debug, Clone, PartialEq)]
pub struct NozzleDiffuserParams {
    /// Axial length `L` (`m`), `> 0`.
    pub length: f64,
    /// Inlet channel height `H_in` (`m`), `> 0`.
    pub inlet_height: f64,
    /// Outlet channel height `H_out` (`m`), `> 0`.
    pub outlet_height: f64,
    /// Optional intermediate throat height `H_throat` (`m`), `> 0` for converging-diverging shape.
    pub throat_height: Option<f64>,
    /// Axial fraction `x_t / L in (0.1, 0.9)` where the throat sits (default `0.45`).
    pub throat_frac: f64,
    /// Streamwise cell count (`>= 2`).
    pub nx: usize,
    /// Cross-stream cell count (`>= 2`).
    pub ny: usize,
    /// Wall clustering parameter `beta in [0, 5]`.
    pub stretch_y: f64,
}

impl Default for NozzleDiffuserParams {
    fn default() -> Self {
        Self {
            length: 1.0,
            inlet_height: 0.2,
            outlet_height: 0.35,
            throat_height: None,
            throat_frac: 0.45,
            nx: 32,
            ny: 16,
            stretch_y: 0.0,
        }
    }
}

/// Parameters for a 90° smooth circular bend / elbow connecting a horizontal inlet arm (`+x`)
/// to a vertical outlet arm (`+y`).
#[derive(Debug, Clone, PartialEq)]
pub struct Elbow90Params {
    /// Inner bend radius `R_in` (`m`), `> 0`.
    pub inner_radius: f64,
    /// Constant channel width `W` (`m`), `> 0`.
    pub channel_width: f64,
    /// Straight horizontal inlet length `L_in` (`m`), `> 0`.
    pub inlet_len: f64,
    /// Straight vertical outlet length `L_out` (`m`), `> 0`.
    pub outlet_len: f64,
    /// Cells along inlet arm (`>= 2`).
    pub n_in: usize,
    /// Cells around 90° arc (`>= 4`).
    pub n_bend: usize,
    /// Cells along outlet arm (`>= 2`).
    pub n_out: usize,
    /// Cells across channel width (`>= 2`).
    pub n_width: usize,
    /// Cross-channel wall clustering `beta in [0, 5]`.
    pub stretch_y: f64,
}

impl Default for Elbow90Params {
    fn default() -> Self {
        Self {
            inner_radius: 0.15,
            channel_width: 0.10,
            inlet_len: 0.25,
            outlet_len: 0.25,
            n_in: 12,
            n_bend: 16,
            n_out: 12,
            n_width: 12,
            stretch_y: 0.0,
        }
    }
}

/// Parameters for a 2D channel containing an aligned rectangular solid block (`obstacle` patch).
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelBlockParams {
    /// Total channel length `L` (`m`), `> 0`.
    pub channel_len: f64,
    /// Total channel height `H` (`m`), `> 0`.
    pub channel_height: f64,
    /// X coordinate of the block's upstream face (`0 < block_x`).
    pub block_x: f64,
    /// Block width along X (`> 0`, `block_x + block_width < channel_len`).
    pub block_width: f64,
    /// Block height along Y (`> 0`, centered vertically unless `block_y_bottom` is given).
    pub block_height: f64,
    /// Optional explicit bottom Y of the block (`None` = vertically centered).
    pub block_y_bottom: Option<f64>,
    /// Target cell count along X (`>= 6`).
    pub nx: usize,
    /// Target cell count along Y (`>= 6`).
    pub ny: usize,
    /// Wall clustering parameter applied inside vertical segments (`beta in [0, 4]`).
    pub stretch_y: f64,
}

impl Default for ChannelBlockParams {
    fn default() -> Self {
        Self {
            channel_len: 1.0,
            channel_height: 0.25,
            block_x: 0.25,
            block_width: 0.08,
            block_height: 0.08,
            block_y_bottom: None,
            nx: 40,
            ny: 18,
            stretch_y: 0.0,
        }
    }
}

/// Parameters for a parametric 2D Backward-Facing Step (`ER = (H_in + H) / H_in`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricBfsParams {
    /// Step height `H` (`m`), `> 0`.
    pub step_height: f64,
    /// Upstream channel height `H_in` (`m`), `> 0` (`ER = (H_in + H) / H_in`).
    pub inlet_height: f64,
    /// Upstream channel length `L_up` (`m`), `> 0`.
    pub upstream_len: f64,
    /// Downstream channel length `L_down` (`m`), `> 0`.
    pub downstream_len: f64,
    /// Upstream axial cells (`>= 2`).
    pub nx_up: usize,
    /// Downstream axial cells (`>= 4`).
    pub nx_down: usize,
    /// Vertical cells across step height (`>= 2`).
    pub ny_step: usize,
    /// Vertical cells across inlet channel (`>= 2`).
    pub ny_inlet: usize,
    /// Vertical tanh wall clustering `beta in [0, 5]`.
    pub stretch_y: f64,
}

impl ParametricBfsParams {
    /// Expansion ratio `ER = (H_in + H) / H_in`.
    #[must_use]
    pub fn expansion_ratio(&self) -> f64 {
        (self.inlet_height + self.step_height) / self.inlet_height.max(1e-30)
    }

    /// Driver & Seegmiller (1985) matched geometry preset:
    /// `H = 1.0`, `H_in = 8.0` -> **`ER = 1.125`** exact, spanning `x/H in [-9.0, 40.0]`
    /// to cover all experimental `cf.exp.dat` (`[-3.956, 35.994]`) and `cp.expnew.dat`
    /// (`[-8.5, 37.5]`) stations.
    #[must_use]
    pub fn driver_seegmiller_er1125(n_base: usize) -> Self {
        let n = n_base.max(8);
        Self {
            step_height: 1.0,
            inlet_height: 8.0,
            upstream_len: 9.0,
            downstream_len: 40.0,
            nx_up: (n / 2).max(6),
            nx_down: (n * 4).max(48),
            ny_step: n,
            ny_inlet: (n * 2).max(24),
            stretch_y: 1.4,
        }
    }

    /// Compact GUI-friendly `ER = 1.125` preset (`x/H in [-4.0, 26.0]`) for interactive laptop solves.
    #[must_use]
    pub fn compact_er1125(n_base: usize) -> Self {
        let n = n_base.max(8);
        Self {
            step_height: 1.0,
            inlet_height: 8.0,
            upstream_len: 4.0,
            downstream_len: 26.0,
            nx_up: (n / 2).max(4),
            nx_down: 3 * n,
            ny_step: n,
            ny_inlet: (n + n / 2).max(12),
            stretch_y: 1.2,
        }
    }
}

impl Default for ParametricBfsParams {
    fn default() -> Self {
        Self::compact_er1125(12)
    }
}

/// Generate a smooth extruded-2D Nozzle / Diffuser mesh (`inlet`, `outlet`, `wall_bottom`,
/// `wall_top`, `front_and_back`).
pub fn generate_nozzle_diffuser_2d(p: &NozzleDiffuserParams) -> Result<Mesh, CoreError> {
    if p.nx < 2 || p.ny < 2 {
        return Err(CoreError::Validation(
            "Nozzle/Diffuser requires nx >= 2 and ny >= 2".to_owned(),
        ));
    }
    if !p.length.is_finite()
        || !p.inlet_height.is_finite()
        || !p.outlet_height.is_finite()
        || p.length <= 0.0
        || p.inlet_height <= 0.0
        || p.outlet_height <= 0.0
    {
        return Err(CoreError::Validation(
            "Nozzle/Diffuser length and heights must be finite and > 0".to_owned(),
        ));
    }
    if !p.stretch_y.is_finite() || p.stretch_y < 0.0 || p.stretch_y > 5.0 {
        return Err(CoreError::Validation(
            "Nozzle/Diffuser stretch_y must lie in [0, 5]".to_owned(),
        ));
    }
    if let Some(ht) = p.throat_height {
        if !ht.is_finite() || ht <= 0.0 {
            return Err(CoreError::Validation(
                "Nozzle/Diffuser throat_height must be finite and > 0".to_owned(),
            ));
        }
    }
    if !p.throat_frac.is_finite() || p.throat_frac <= 0.1 || p.throat_frac >= 0.9 {
        return Err(CoreError::Validation(
            "Nozzle/Diffuser throat_frac must lie strictly inside (0.1, 0.9)".to_owned(),
        ));
    }

    let eta = tanh_coords(p.ny, 1.0, p.stretch_y);
    let height_at = |xi: f64| -> f64 {
        match p.throat_height {
            None => {
                let s = 0.5 * (1.0 - (std::f64::consts::PI * xi).cos());
                p.inlet_height + (p.outlet_height - p.inlet_height) * s
            }
            Some(ht) => {
                if xi <= p.throat_frac {
                    let u = (xi / p.throat_frac).clamp(0.0, 1.0);
                    let s = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                    p.inlet_height + (ht - p.inlet_height) * s
                } else {
                    let u = ((xi - p.throat_frac) / (1.0 - p.throat_frac)).clamp(0.0, 1.0);
                    let s = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                    ht + (p.outlet_height - ht) * s
                }
            }
        }
    };

    let nxp = p.nx + 1;
    let nyp = p.ny + 1;
    let mut nodes_x = Vec::with_capacity(nxp * nyp * 2);
    let mut nodes_y = Vec::with_capacity(nxp * nyp * 2);
    let mut nodes_z = Vec::with_capacity(nxp * nyp * 2);
    for k in 0..2 {
        let z = k as f64;
        for &ej in &eta {
            for i in 0..nxp {
                let xi = i as f64 / p.nx as f64;
                let h = height_at(xi);
                nodes_x.push(p.length * xi);
                nodes_y.push((ej - 0.5) * h);
                nodes_z.push(z);
            }
        }
    }

    build_structured_curvilinear_2d(
        p.nx,
        p.ny,
        nodes_x,
        nodes_y,
        nodes_z,
        ["inlet", "outlet", "wall_bottom", "wall_top"],
    )
}

/// Generate a seamless single-block extruded-2D 90° Elbow / Bend mesh (`inlet`, `outlet`,
/// `wall_outer`, `wall_inner`, `front_and_back`) with strictly positive cell volumes everywhere.
pub fn generate_elbow_90_2d(p: &Elbow90Params) -> Result<Mesh, CoreError> {
    if p.n_in < 2 || p.n_bend < 4 || p.n_out < 2 || p.n_width < 2 {
        return Err(CoreError::Validation(
            "90° Elbow requires n_in >= 2, n_bend >= 4, n_out >= 2, n_width >= 2".to_owned(),
        ));
    }
    if !p.inner_radius.is_finite()
        || !p.channel_width.is_finite()
        || !p.inlet_len.is_finite()
        || !p.outlet_len.is_finite()
        || p.inner_radius <= 0.0
        || p.channel_width <= 0.0
        || p.inlet_len <= 0.0
        || p.outlet_len <= 0.0
    {
        return Err(CoreError::Validation(
            "90° Elbow radii, width, and arm lengths must be finite and > 0".to_owned(),
        ));
    }
    if !p.stretch_y.is_finite() || p.stretch_y < 0.0 || p.stretch_y > 5.0 {
        return Err(CoreError::Validation(
            "90° Elbow stretch_y must lie in [0, 5]".to_owned(),
        ));
    }

    let r_coords = tanh_coords(p.n_width, p.channel_width, p.stretch_y);
    let yc = p.inner_radius + p.channel_width;
    let nx = p.n_in + p.n_bend + p.n_out;
    let ny = p.n_width;
    let nxp = nx + 1;
    let nyp = ny + 1;

    let mut nodes_x = Vec::with_capacity(nxp * nyp * 2);
    let mut nodes_y = Vec::with_capacity(nxp * nyp * 2);
    let mut nodes_z = Vec::with_capacity(nxp * nyp * 2);

    for k in 0..2 {
        let z = k as f64;
        for &r in &r_coords {
            let rad = p.inner_radius + (p.channel_width - r);
            for i in 0..nxp {
                let (x, y) = if i <= p.n_in {
                    let s = p.inlet_len * i as f64 / p.n_in as f64;
                    (-p.inlet_len + s, r)
                } else if i <= p.n_in + p.n_bend {
                    let ib = i - p.n_in;
                    let theta = -0.5 * std::f64::consts::PI
                        + (0.5 * std::f64::consts::PI) * (ib as f64 / p.n_bend as f64);
                    (rad * theta.cos(), yc + rad * theta.sin())
                } else {
                    let io = i - (p.n_in + p.n_bend);
                    let t = p.outlet_len * io as f64 / p.n_out as f64;
                    (rad, yc + t)
                };
                nodes_x.push(x);
                nodes_y.push(y);
                nodes_z.push(z);
            }
        }
    }

    build_structured_curvilinear_2d(
        nx,
        ny,
        nodes_x,
        nodes_y,
        nodes_z,
        ["inlet", "outlet", "wall_outer", "wall_inner"],
    )
}

/// Generate a 2D extruded channel with an aligned rectangular solid obstacle cut out cleanly.
/// Patches: `inlet`, `outlet`, `wall_bottom`, `wall_top`, `obstacle`, `front_and_back`.
#[allow(clippy::too_many_lines)]
pub fn generate_channel_block_2d(p: &ChannelBlockParams) -> Result<Mesh, CoreError> {
    if p.nx < 6 || p.ny < 6 {
        return Err(CoreError::Validation(
            "Channel+Block requires nx >= 6 and ny >= 6".to_owned(),
        ));
    }
    if !p.channel_len.is_finite()
        || !p.channel_height.is_finite()
        || !p.block_x.is_finite()
        || !p.block_width.is_finite()
        || !p.block_height.is_finite()
        || p.channel_len <= 0.0
        || p.channel_height <= 0.0
        || p.block_width <= 0.0
        || p.block_height <= 0.0
    {
        return Err(CoreError::Validation(
            "Channel+Block dimensions must be finite and strictly positive".to_owned(),
        ));
    }
    if !p.stretch_y.is_finite() || p.stretch_y < 0.0 || p.stretch_y > 4.0 {
        return Err(CoreError::Validation(
            "Channel+Block stretch_y must lie in [0, 4]".to_owned(),
        ));
    }

    let y0 = p
        .block_y_bottom
        .unwrap_or(0.5 * (p.channel_height - p.block_height));
    if !y0.is_finite() {
        return Err(CoreError::Validation(
            "Channel+Block block_y_bottom must be finite".to_owned(),
        ));
    }
    let x0 = p.block_x;
    let x1 = x0 + p.block_width;
    let y1 = y0 + p.block_height;
    let eps = 1e-9;
    if x0 <= eps || x1 >= p.channel_len - eps || y0 <= eps || y1 >= p.channel_height - eps {
        return Err(CoreError::Validation(
            "Obstacle lies outside or touches channel walls / مانع بیرون از محدوده کانال یا مماس بر دیواره است."
                .to_owned(),
        ));
    }

    // Build exact segment-aligned grid lines so the obstacle sits precisely on cell boundaries.
    let seg_counts = |a: f64, b: f64, c: f64, total_n: usize| -> (usize, usize, usize) {
        let len = a + b + c;
        let min_each = 2_usize;
        let mut n1 = ((total_n as f64 * (a / len)).round() as usize).max(min_each);
        let mut n2 = ((total_n as f64 * (b / len)).round() as usize).max(min_each);
        let mut n3 = total_n.saturating_sub(n1 + n2).max(min_each);
        while n1 + n2 + n3 > total_n && (n1 > min_each || n2 > min_each || n3 > min_each) {
            if n3 >= n1 && n3 >= n2 && n3 > min_each {
                n3 -= 1;
            } else if n1 >= n2 && n1 > min_each {
                n1 -= 1;
            } else if n2 > min_each {
                n2 -= 1;
            }
        }
        (n1, n2, n3)
    };

    let (nx1, nx2, nx3) = seg_counts(x0, p.block_width, p.channel_len - x1, p.nx);
    let (ny1, ny2, ny3) = seg_counts(y0, p.block_height, p.channel_height - y1, p.ny);

    let mut xs = Vec::with_capacity(nx1 + nx2 + nx3 + 1);
    for i in 0..nx1 {
        xs.push(x0 * i as f64 / nx1 as f64);
    }
    for i in 0..nx2 {
        xs.push(x0 + p.block_width * i as f64 / nx2 as f64);
    }
    for i in 0..=nx3 {
        xs.push(x1 + (p.channel_len - x1) * i as f64 / nx3 as f64);
    }

    let mut ys = Vec::with_capacity(ny1 + ny2 + ny3 + 1);
    let ys1 = tanh_coords(ny1, y0, p.stretch_y);
    let ys2 = tanh_coords(ny2, p.block_height, 0.0);
    let ys3 = tanh_coords(ny3, p.channel_height - y1, p.stretch_y);
    ys.extend_from_slice(&ys1[..ny1]);
    for &yv in &ys2[..ny2] {
        ys.push(y0 + yv);
    }
    for &yv in &ys3 {
        ys.push(y1 + yv);
    }

    let nx_tot = nx1 + nx2 + nx3;
    let ny_tot = ny1 + ny2 + ny3;
    let nxp = nx_tot + 1;
    let nyp = ny_tot + 1;
    let bx_s = nx1;
    let bx_e = nx1 + nx2;
    let by_s = ny1;
    let by_e = ny1 + ny2;

    let mut node_map = vec![usize::MAX; nxp * nyp * 2];
    let mut nodes_x = Vec::new();
    let mut nodes_y = Vec::new();
    let mut nodes_z = Vec::new();
    let mut get_node = |i: usize, j: usize, k: usize| -> usize {
        let key = (k * nyp + j) * nxp + i;
        if node_map[key] == usize::MAX {
            let id = nodes_x.len();
            node_map[key] = id;
            nodes_x.push(xs[i]);
            nodes_y.push(ys[j]);
            nodes_z.push(k as f64);
        }
        node_map[key]
    };

    let mut cell_map = vec![usize::MAX; nx_tot * ny_tot];
    let mut n_cells = 0_usize;
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if i >= bx_s && i < bx_e && j >= by_s && j < by_e {
                continue;
            }
            cell_map[j * nx_tot + i] = n_cells;
            n_cells += 1;
        }
    }

    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(n_cells * 8);
    let cell_kinds = vec![CellKind::Hexahedron; n_cells];
    cell_node_offsets.push(0);

    for j in 0..ny_tot {
        for i in 0..nx_tot {
            if cell_map[j * nx_tot + i] == usize::MAX {
                continue;
            }
            cell_nodes.push(get_node(i, j, 0));
            cell_nodes.push(get_node(i + 1, j, 0));
            cell_nodes.push(get_node(i + 1, j + 1, 0));
            cell_nodes.push(get_node(i, j + 1, 0));
            cell_nodes.push(get_node(i, j, 1));
            cell_nodes.push(get_node(i + 1, j, 1));
            cell_nodes.push(get_node(i + 1, j + 1, 1));
            cell_nodes.push(get_node(i, j + 1, 1));
            cell_node_offsets.push(cell_nodes.len());
        }
    }

    let mut face_node_offsets = Vec::new();
    let mut face_nodes = Vec::new();
    let mut owner = Vec::new();
    let mut neighbor = Vec::new();
    face_node_offsets.push(0);

    for j in 0..ny_tot {
        for i in 0..nx_tot {
            let p_id = cell_map[j * nx_tot + i];
            if p_id == usize::MAX {
                continue;
            }
            if i + 1 < nx_tot {
                let n_id = cell_map[j * nx_tot + (i + 1)];
                if n_id != usize::MAX {
                    owner.push(p_id);
                    neighbor.push(n_id);
                    face_nodes.push(get_node(i + 1, j, 0));
                    face_nodes.push(get_node(i + 1, j + 1, 0));
                    face_nodes.push(get_node(i + 1, j + 1, 1));
                    face_nodes.push(get_node(i + 1, j, 1));
                    face_node_offsets.push(face_nodes.len());
                }
            }
            if j + 1 < ny_tot {
                let n_id = cell_map[(j + 1) * nx_tot + i];
                if n_id != usize::MAX {
                    owner.push(p_id);
                    neighbor.push(n_id);
                    face_nodes.push(get_node(i, j + 1, 0));
                    face_nodes.push(get_node(i, j + 1, 1));
                    face_nodes.push(get_node(i + 1, j + 1, 1));
                    face_nodes.push(get_node(i + 1, j + 1, 0));
                    face_node_offsets.push(face_nodes.len());
                }
            }
        }
    }
    let n_internal_faces = owner.len();
    let mut patches = Vec::with_capacity(6);

    // inlet (x = 0)
    let start = owner.len();
    for j in 0..ny_tot {
        owner.push(cell_map[j * nx_tot]);
        face_nodes.push(get_node(0, j, 0));
        face_nodes.push(get_node(0, j, 1));
        face_nodes.push(get_node(0, j + 1, 1));
        face_nodes.push(get_node(0, j + 1, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "inlet".to_owned(),
        start,
        end: owner.len(),
    });

    // outlet (x = L)
    let start = owner.len();
    for j in 0..ny_tot {
        owner.push(cell_map[j * nx_tot + (nx_tot - 1)]);
        face_nodes.push(get_node(nx_tot, j, 0));
        face_nodes.push(get_node(nx_tot, j + 1, 0));
        face_nodes.push(get_node(nx_tot, j + 1, 1));
        face_nodes.push(get_node(nx_tot, j, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "outlet".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_bottom (y = 0)
    let start = owner.len();
    for (i, &c) in cell_map.iter().enumerate().take(nx_tot) {
        owner.push(c);
        face_nodes.push(get_node(i, 0, 0));
        face_nodes.push(get_node(i + 1, 0, 0));
        face_nodes.push(get_node(i + 1, 0, 1));
        face_nodes.push(get_node(i, 0, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "wall_bottom".to_owned(),
        start,
        end: owner.len(),
    });

    // wall_top (y = H)
    let start = owner.len();
    for i in 0..nx_tot {
        owner.push(cell_map[(ny_tot - 1) * nx_tot + i]);
        face_nodes.push(get_node(i, ny_tot, 0));
        face_nodes.push(get_node(i, ny_tot, 1));
        face_nodes.push(get_node(i + 1, ny_tot, 1));
        face_nodes.push(get_node(i + 1, ny_tot, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "wall_top".to_owned(),
        start,
        end: owner.len(),
    });

    // obstacle (all 4 sides of the removed block, outward normals pointing into obstacle)
    let start = owner.len();
    // Left face (i = bx_s - 1 faces +x into block)
    for j in by_s..by_e {
        owner.push(cell_map[j * nx_tot + (bx_s - 1)]);
        face_nodes.push(get_node(bx_s, j, 0));
        face_nodes.push(get_node(bx_s, j + 1, 0));
        face_nodes.push(get_node(bx_s, j + 1, 1));
        face_nodes.push(get_node(bx_s, j, 1));
        face_node_offsets.push(face_nodes.len());
    }
    // Right face (i = bx_e faces -x into block)
    for j in by_s..by_e {
        owner.push(cell_map[j * nx_tot + bx_e]);
        face_nodes.push(get_node(bx_e, j, 0));
        face_nodes.push(get_node(bx_e, j, 1));
        face_nodes.push(get_node(bx_e, j + 1, 1));
        face_nodes.push(get_node(bx_e, j + 1, 0));
        face_node_offsets.push(face_nodes.len());
    }
    // Bottom face (j = by_s - 1 faces +y into block)
    for i in bx_s..bx_e {
        owner.push(cell_map[(by_s - 1) * nx_tot + i]);
        face_nodes.push(get_node(i, by_s, 0));
        face_nodes.push(get_node(i, by_s, 1));
        face_nodes.push(get_node(i + 1, by_s, 1));
        face_nodes.push(get_node(i + 1, by_s, 0));
        face_node_offsets.push(face_nodes.len());
    }
    // Top face (j = by_e faces -y into block)
    for i in bx_s..bx_e {
        owner.push(cell_map[by_e * nx_tot + i]);
        face_nodes.push(get_node(i, by_e, 0));
        face_nodes.push(get_node(i + 1, by_e, 0));
        face_nodes.push(get_node(i + 1, by_e, 1));
        face_nodes.push(get_node(i, by_e, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "obstacle".to_owned(),
        start,
        end: owner.len(),
    });

    // front_and_back (z = 0, z = 1)
    let start = owner.len();
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            let p_id = cell_map[j * nx_tot + i];
            if p_id == usize::MAX {
                continue;
            }
            owner.push(p_id);
            face_nodes.push(get_node(i, j, 0));
            face_nodes.push(get_node(i, j + 1, 0));
            face_nodes.push(get_node(i + 1, j + 1, 0));
            face_nodes.push(get_node(i + 1, j, 0));
            face_node_offsets.push(face_nodes.len());
        }
    }
    for j in 0..ny_tot {
        for i in 0..nx_tot {
            let p_id = cell_map[j * nx_tot + i];
            if p_id == usize::MAX {
                continue;
            }
            owner.push(p_id);
            face_nodes.push(get_node(i, j, 1));
            face_nodes.push(get_node(i + 1, j, 1));
            face_nodes.push(get_node(i + 1, j + 1, 1));
            face_nodes.push(get_node(i, j + 1, 1));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "front_and_back".to_owned(),
        start,
        end: owner.len(),
    });

    finalize_built_mesh(
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        n_internal_faces,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_node_offsets,
        face_nodes,
        owner,
        neighbor,
        patches,
    )
}

/// Generate a parametric 2D Backward-Facing Step mesh with arbitrary expansion ratio
/// `ER = (H_in + H) / H_in`.
pub fn generate_parametric_bfs_2d(p: &ParametricBfsParams) -> Result<Mesh, CoreError> {
    if !p.step_height.is_finite()
        || !p.inlet_height.is_finite()
        || !p.upstream_len.is_finite()
        || !p.downstream_len.is_finite()
        || !p.stretch_y.is_finite()
    {
        return Err(CoreError::Validation(
            "Parametric BFS dimensions must be finite".to_owned(),
        ));
    }
    if p.step_height <= 0.0 || p.inlet_height <= 0.0 {
        return Err(CoreError::Validation(
            "Parametric BFS requires ER > 1 (step_height > 0 and inlet_height > 0) / نسبت انبساط ER باید بزرگ‌تر از 1 باشد."
                .to_owned(),
        ));
    }
    if p.upstream_len <= 0.0 || p.downstream_len <= 0.0 {
        return Err(CoreError::Validation(
            "Parametric BFS upstream_len and downstream_len must be > 0".to_owned(),
        ));
    }
    if p.stretch_y < 0.0 || p.stretch_y > 5.0 {
        return Err(CoreError::Validation(
            "Parametric BFS stretch_y must lie in [0, 5]".to_owned(),
        ));
    }
    generate_bfs_2d(
        p.step_height,
        p.inlet_height,
        p.upstream_len,
        p.downstream_len,
        p.nx_up,
        p.nx_down,
        p.ny_step,
        p.ny_inlet,
        p.stretch_y,
    )
}

/// Shared zero-HashMap builder for any single-block curvilinear `(nx x ny)` extruded 2D grid.
fn build_structured_curvilinear_2d(
    nx: usize,
    ny: usize,
    nodes_x: Vec<f64>,
    nodes_y: Vec<f64>,
    nodes_z: Vec<f64>,
    side_names: [&str; 4],
) -> Result<Mesh, CoreError> {
    let nxp = nx + 1;
    let nyp = ny + 1;
    let n_cells = nx * ny;
    let nid = |i: usize, j: usize, k: usize| -> usize { (k * nyp + j) * nxp + i };
    let cid = |i: usize, j: usize| -> usize { j * nx + i };

    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(n_cells * 8);
    let cell_kinds = vec![CellKind::Hexahedron; n_cells];
    cell_node_offsets.push(0);

    for j in 0..ny {
        for i in 0..nx {
            cell_nodes.push(nid(i, j, 0));
            cell_nodes.push(nid(i + 1, j, 0));
            cell_nodes.push(nid(i + 1, j + 1, 0));
            cell_nodes.push(nid(i, j + 1, 0));
            cell_nodes.push(nid(i, j, 1));
            cell_nodes.push(nid(i + 1, j, 1));
            cell_nodes.push(nid(i + 1, j + 1, 1));
            cell_nodes.push(nid(i, j + 1, 1));
            cell_node_offsets.push(cell_nodes.len());
        }
    }

    let n_internal_faces = (nx - 1) * ny + nx * (ny - 1);
    let n_boundary_faces = 2 * (nx + ny) + 2 * n_cells;
    let n_faces = n_internal_faces + n_boundary_faces;

    let mut face_node_offsets = Vec::with_capacity(n_faces + 1);
    let mut face_nodes = Vec::with_capacity(n_faces * 4);
    let mut owner = Vec::with_capacity(n_faces);
    let mut neighbor = Vec::with_capacity(n_internal_faces);
    face_node_offsets.push(0);

    for j in 0..ny {
        for i in 0..nx {
            let p_id = cid(i, j);
            if i + 1 < nx {
                owner.push(p_id);
                neighbor.push(p_id + 1);
                face_nodes.push(nid(i + 1, j, 0));
                face_nodes.push(nid(i + 1, j + 1, 0));
                face_nodes.push(nid(i + 1, j + 1, 1));
                face_nodes.push(nid(i + 1, j, 1));
                face_node_offsets.push(face_nodes.len());
            }
            if j + 1 < ny {
                owner.push(p_id);
                neighbor.push(p_id + nx);
                face_nodes.push(nid(i, j + 1, 0));
                face_nodes.push(nid(i, j + 1, 1));
                face_nodes.push(nid(i + 1, j + 1, 1));
                face_nodes.push(nid(i + 1, j + 1, 0));
                face_node_offsets.push(face_nodes.len());
            }
        }
    }

    let mut patches = Vec::with_capacity(5);
    // side 0: i = 0 (inlet)
    let start = owner.len();
    for j in 0..ny {
        owner.push(cid(0, j));
        face_nodes.push(nid(0, j, 0));
        face_nodes.push(nid(0, j, 1));
        face_nodes.push(nid(0, j + 1, 1));
        face_nodes.push(nid(0, j + 1, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: side_names[0].to_owned(),
        start,
        end: owner.len(),
    });

    // side 1: i = nx (outlet)
    let start = owner.len();
    for j in 0..ny {
        owner.push(cid(nx - 1, j));
        face_nodes.push(nid(nx, j, 0));
        face_nodes.push(nid(nx, j + 1, 0));
        face_nodes.push(nid(nx, j + 1, 1));
        face_nodes.push(nid(nx, j, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: side_names[1].to_owned(),
        start,
        end: owner.len(),
    });

    // side 2: j = 0 (bottom / outer)
    let start = owner.len();
    for i in 0..nx {
        owner.push(cid(i, 0));
        face_nodes.push(nid(i, 0, 0));
        face_nodes.push(nid(i + 1, 0, 0));
        face_nodes.push(nid(i + 1, 0, 1));
        face_nodes.push(nid(i, 0, 1));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: side_names[2].to_owned(),
        start,
        end: owner.len(),
    });

    // side 3: j = ny (top / inner)
    let start = owner.len();
    for i in 0..nx {
        owner.push(cid(i, ny - 1));
        face_nodes.push(nid(i, ny, 0));
        face_nodes.push(nid(i, ny, 1));
        face_nodes.push(nid(i + 1, ny, 1));
        face_nodes.push(nid(i + 1, ny, 0));
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: side_names[3].to_owned(),
        start,
        end: owner.len(),
    });

    // front_and_back
    let start = owner.len();
    for j in 0..ny {
        for i in 0..nx {
            owner.push(cid(i, j));
            face_nodes.push(nid(i, j, 0));
            face_nodes.push(nid(i, j + 1, 0));
            face_nodes.push(nid(i + 1, j + 1, 0));
            face_nodes.push(nid(i + 1, j, 0));
            face_node_offsets.push(face_nodes.len());
        }
    }
    for j in 0..ny {
        for i in 0..nx {
            owner.push(cid(i, j));
            face_nodes.push(nid(i, j, 1));
            face_nodes.push(nid(i + 1, j, 1));
            face_nodes.push(nid(i + 1, j + 1, 1));
            face_nodes.push(nid(i, j + 1, 1));
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "front_and_back".to_owned(),
        start,
        end: owner.len(),
    });

    finalize_built_mesh(
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        n_internal_faces,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_node_offsets,
        face_nodes,
        owner,
        neighbor,
        patches,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_built_mesh(
    nodes_x: Vec<f64>,
    nodes_y: Vec<f64>,
    nodes_z: Vec<f64>,
    n_cells: usize,
    n_internal_faces: usize,
    cell_node_offsets: Vec<usize>,
    cell_nodes: Vec<usize>,
    cell_kinds: Vec<CellKind>,
    face_node_offsets: Vec<usize>,
    mut face_nodes: Vec<usize>,
    owner: Vec<usize>,
    neighbor: Vec<usize>,
    patches: Vec<BoundaryPatch>,
) -> Result<Mesh, CoreError> {
    let n_boundary_faces = owner.len() - n_internal_faces;
    let geom = finalize_mesh_geometry(
        &nodes_x,
        &nodes_y,
        &nodes_z,
        n_cells,
        n_internal_faces,
        &cell_node_offsets,
        &cell_nodes,
        &face_node_offsets,
        &mut face_nodes,
        &owner,
        &neighbor,
    )?;
    let mesh = Mesh {
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        n_internal_faces,
        n_boundary_faces,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_node_offsets,
        face_nodes,
        owner,
        neighbor,
        patches,
        cell_centers_x: geom.cell_centers_x,
        cell_centers_y: geom.cell_centers_y,
        cell_centers_z: geom.cell_centers_z,
        cell_volumes: geom.cell_volumes,
        face_centers_x: geom.face_centers_x,
        face_centers_y: geom.face_centers_y,
        face_centers_z: geom.face_centers_z,
        face_areas_x: geom.face_areas_x,
        face_areas_y: geom.face_areas_y,
        face_areas_z: geom.face_areas_z,
        face_area_mag: geom.face_area_mag,
        d_pn_x: geom.d_pn_x,
        d_pn_y: geom.d_pn_y,
        d_pn_z: geom.d_pn_z,
        weights: geom.weights,
        axisym: None,
    };
    mesh.verify_topology_invariants()?;
    Ok(mesh)
}
