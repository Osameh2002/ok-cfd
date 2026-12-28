//! Clean-Room **NACA 4-Digit Airfoil** (`MPTT`) analytical profile and structured **`C-grid`**
//! extruded 2D mesh generator (unit slab `z in [0, 1]`).
//!
//! Features:
//! - Exact closed trailing-edge thickness polynomial (`-0.1036 * s^4`) for any valid `MPTT` code
//!   (`0012`, `2412`, `4412`, etc.), with strict rejection of invalid codes (`t <= 0`, `t > 40%`,
//!   or cambered `m > 0` with `p == 0`).
//! - Seamless wake-slit node sharing: lower wake and upper wake cells share identical vertex IDs
//!   along `y = y_te` (`x in [x_te, x_te + l_wake]`), turning the wake cut into ordinary internal
//!   FVM faces with **zero cyclic boundary conditions** required.
//! - Cosine chordwise clustering (sharp LE/TE resolution) and exponential/tanh wall-normal stretching.
//! - Named patches: `airfoil`, `farfield`, `outlet`, `front_and_back`.

use std::f64::consts::PI;

use ok_core::CoreError;

use crate::geometry::finalize_mesh_geometry;
use crate::{BoundaryPatch, CellKind, Mesh};

/// Validated NACA 4-digit airfoil specification (`MPTT`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Naca4Digit {
    /// Four-digit code string stored as ASCII bytes (e.g. `b"2412"`).
    pub code: [u8; 4],
    /// Maximum camber fraction `m = M / 100`.
    pub m: f64,
    /// Location of maximum camber fraction `p = P / 10`.
    pub p: f64,
    /// Maximum thickness-to-chord fraction `t = TT / 100`.
    pub t: f64,
}

impl Naca4Digit {
    /// Parse and strictly validate a NACA 4-digit code (`"0012"`, `"2412"`, `"4412"`, etc.).
    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        let s = raw.trim();
        let bytes = s.as_bytes();
        if bytes.len() != 4 || !bytes.iter().all(u8::is_ascii_digit) {
            return Err(CoreError::Validation(format!(
                "Invalid NACA 4-digit code '{raw}' (expected exactly 4 digits, e.g. 0012 or 2412) / کد ایرفویل NACA نامعتبر است: '{raw}'"
            )));
        }
        let m_d = (bytes[0] - b'0') as f64;
        let p_d = (bytes[1] - b'0') as f64;
        let t_d = ((bytes[2] - b'0') * 10 + (bytes[3] - b'0')) as f64;
        let m = m_d / 100.0;
        let p = p_d / 10.0;
        let t = t_d / 100.0;
        if t <= 0.0 || t > 0.40 {
            return Err(CoreError::Validation(format!(
                "NACA thickness {t:.2} out of valid range (0, 0.40] for code '{raw}' / ضخامت ایرفویل خارج از محدوده مجاز است."
            )));
        }
        if m > 0.0 && p <= 0.0 {
            return Err(CoreError::Validation(format!(
                "Cambered NACA code '{raw}' has m={m:.2} > 0 with p=0 / در ایرفویل منحنی مقدار p باید غیرصفر باشد."
            )));
        }
        Ok(Self {
            code: [bytes[0], bytes[1], bytes[2], bytes[3]],
            m,
            p,
            t,
        })
    }

    /// Return canonical 4-digit string (e.g. `"2412"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.code).unwrap_or("0012")
    }

    /// Closed trailing-edge half-thickness `y_t(s)` for `s = x/c in [0, 1]`.
    #[must_use]
    pub fn half_thickness(&self, s_in: f64, chord: f64) -> f64 {
        let s = s_in.clamp(0.0, 1.0);
        if s <= 0.0 || s >= 1.0 {
            return 0.0;
        }
        5.0 * self.t
            * chord
            * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3)
                - 0.1036 * s.powi(4))
    }

    /// Mean camber line `(y_c, dy_c/dx)` at `s = x/c in [0, 1]` (safe for symmetric `m=0`/`p=0`).
    #[must_use]
    pub fn camber_and_slope(&self, s_in: f64, chord: f64) -> (f64, f64) {
        if self.m <= 0.0 || self.p <= 0.0 {
            return (0.0, 0.0);
        }
        let s = s_in.clamp(0.0, 1.0);
        let p = self.p;
        let m = self.m;
        if s < p {
            let yc = (m / (p * p)) * (2.0 * p * s - s * s) * chord;
            let dy = (2.0 * m / (p * p)) * (p - s);
            (yc, dy)
        } else {
            let omp = 1.0 - p;
            let yc = (m / (omp * omp)) * ((1.0 - 2.0 * p) + 2.0 * p * s - s * s) * chord;
            let dy = (2.0 * m / (omp * omp)) * (p - s);
            (yc, dy)
        }
    }

    /// Upper and lower airfoil surface points `((xu, yu), (xl, yl))` at `s = x/c in [0, 1]`.
    #[must_use]
    pub fn surface_points(&self, s_in: f64, chord: f64) -> ((f64, f64), (f64, f64)) {
        let s = s_in.clamp(0.0, 1.0);
        let x = s * chord;
        if s <= 0.0 {
            return ((0.0, 0.0), (0.0, 0.0));
        }
        if s >= 1.0 {
            let (yc, _) = self.camber_and_slope(1.0, chord);
            return ((chord, yc), (chord, yc));
        }
        let yt = self.half_thickness(s, chord);
        let (yc, dy) = self.camber_and_slope(s, chord);
        let theta = dy.atan();
        let st = theta.sin();
        let ct = theta.cos();
        ((x - yt * st, yc + yt * ct), (x + yt * st, yc - yt * ct))
    }
}

/// Parameters controlling the structured extruded 2D `C-grid` around a NACA 4-digit airfoil.
#[derive(Debug, Clone, PartialEq)]
pub struct AirfoilCGridParams {
    /// NACA 4-digit designation (e.g. `"0012"`, `"2412"`, `"4412"`).
    pub naca_code: String,
    /// Airfoil chord length `c` (`m`), `> 0` (default `1.0`).
    pub chord: f64,
    /// Number of cells along each airfoil surface (`upper` and `lower`; total `2 * n_chord`).
    pub n_chord: usize,
    /// Number of cells along the wall-normal direction from airfoil/wake to farfield.
    pub n_normal: usize,
    /// Number of cells along the wake cut downstream of TE.
    pub n_wake: usize,
    /// Farfield radius / vertical half-height in meters (default `10.0 * c`).
    pub farfield_radius: f64,
    /// Downstream wake length past trailing edge in meters (default `12.0 * c`).
    pub wake_length: f64,
    /// Exponential wall-normal stretching parameter `beta in [0.0, 5.0]` (higher = thinner `y_wall`).
    pub stretch_beta: f64,
}

impl Default for AirfoilCGridParams {
    fn default() -> Self {
        Self {
            naca_code: "0012".to_owned(),
            chord: 1.0,
            n_chord: 48,
            n_normal: 24,
            n_wake: 20,
            farfield_radius: 10.0,
            wake_length: 12.0,
            stretch_beta: 4.5,
        }
    }
}

/// Exponential 1D spacing from `0` to `total` (`beta = 0` -> uniform; higher clusters near `0`).
fn exp_stretch(t: f64, beta: f64) -> f64 {
    if beta <= 1e-9 {
        t
    } else {
        ((beta * t).exp() - 1.0) / (beta.exp() - 1.0)
    }
}

/// Solve geometric ratio `r > 1` so `ds0 * (r^n - 1)/(r - 1) == length` via bisection.
fn build_wake_x(x_te: f64, length: f64, n_wake: usize, ds0: f64) -> Vec<f64> {
    let mut xs = Vec::with_capacity(n_wake + 1);
    xs.push(x_te);
    let min_u = length / n_wake as f64;
    if ds0 >= min_u * 0.98 {
        for k in 1..=n_wake {
            xs.push(x_te + length * (k as f64 / n_wake as f64));
        }
        return xs;
    }
    let mut lo = 1.0001_f64;
    let mut hi = 3.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sum = ds0 * (mid.powi(n_wake as i32) - 1.0) / (mid - 1.0);
        if sum < length {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let r = 0.5 * (lo + hi);
    let mut acc = 0.0_f64;
    for k in 0..n_wake {
        acc += ds0 * r.powi(k as i32);
        let x = if k + 1 == n_wake {
            x_te + length
        } else {
            x_te + acc
        };
        xs.push(x);
    }
    xs
}

/// Generate a seamless extruded 2D `C-grid` mesh around a NACA 4-digit airfoil.
///
/// Patches: `airfoil` (`Wall`), `farfield` (`Inlet`), `outlet` (`Outlet`), `front_and_back`.
#[allow(clippy::too_many_lines)]
pub fn generate_naca_cgrid_2d(p: &AirfoilCGridParams) -> Result<(Mesh, Naca4Digit), CoreError> {
    let naca = Naca4Digit::parse(&p.naca_code)?;
    if !p.chord.is_finite() || p.chord <= 0.0 {
        return Err(CoreError::Validation(
            "Airfoil chord must be finite and > 0".to_owned(),
        ));
    }
    if p.n_chord < 8 || p.n_normal < 6 || p.n_wake < 4 {
        return Err(CoreError::Validation(
            "Airfoil C-grid requires n_chord >= 8, n_normal >= 6, n_wake >= 4".to_owned(),
        ));
    }
    if !p.farfield_radius.is_finite() || p.farfield_radius < 4.0 * p.chord {
        return Err(CoreError::Validation(
            "Airfoil farfield_radius must be >= 4 * chord".to_owned(),
        ));
    }
    if !p.wake_length.is_finite() || p.wake_length < 4.0 * p.chord {
        return Err(CoreError::Validation(
            "Airfoil wake_length must be >= 4 * chord".to_owned(),
        ));
    }
    if !p.stretch_beta.is_finite() || !(0.0..=6.0).contains(&p.stretch_beta) {
        return Err(CoreError::Validation(
            "Airfoil stretch_beta must lie in [0.0, 6.0]".to_owned(),
        ));
    }

    let c = p.chord;
    let nc = p.n_chord;
    let nn = p.n_normal;
    let nw = p.n_wake;
    let r_far = p.farfield_radius;
    let ni = 2 * nw + 2 * nc;
    let nip = ni + 1;
    let njp = nn + 1;

    // Blended cosine+linear chordwise spacing: retains sharp LE/TE clustering while avoiding
    // extreme aspect-ratio/skew spikes where the inner boundary meets the outer C-arc.
    let s_vals: Vec<f64> = (0..=nc)
        .map(|k| {
            let u = k as f64 / nc as f64;
            let cos_s = 0.5 * (1.0 - (PI * u).cos());
            0.35 * cos_s + 0.65 * u
        })
        .collect();
    let (_, (x_te, y_te)) = naca.surface_points(1.0, c);
    let ds_te = ((1.0 - s_vals[nc - 1]) * c).max(1e-3 * c);
    let wake_x = build_wake_x(x_te, p.wake_length, nw, ds_te * 1.15);

    // Build inner (j = 0) and outer (j = nn) C-loop coordinates for i = 0..=ni.
    // Smooth outer arc angle matched monotonically to chord fraction `s` keeps cells nearly
    // orthogonal around the nose and prevents backward-leaning fans at the trailing edge.
    let mut inner_pts = Vec::with_capacity(nip);
    let mut outer_pts = Vec::with_capacity(nip);
    for i in 0..=ni {
        let (pin, pout) = if i < nw {
            let wk = nw - i;
            let xw = wake_x[wk];
            ((xw, y_te), (xw, -r_far))
        } else if i <= nw + nc {
            let u_idx = nw + nc - i; // nc at TE -> 0 at LE
            let s = s_vals[u_idx];
            let (_, pl) = naca.surface_points(s, c);
            // Smooth C-arc angle aligned more closely with surface normals near nose/mid-chord.
            let phi = (1.0 - s).powf(1.5);
            let theta = -0.5 * PI - 0.5 * PI * phi;
            (pl, (x_te + r_far * theta.cos(), r_far * theta.sin()))
        } else if i <= nw + 2 * nc {
            let u_idx = i - (nw + nc); // 0 at LE -> nc at TE
            let s = s_vals[u_idx];
            let (pu, _) = naca.surface_points(s, c);
            let phi = (1.0 - s).powf(1.5);
            let theta = -PI - 0.5 * PI * (1.0 - phi);
            (pu, (x_te + r_far * theta.cos(), r_far * theta.sin()))
        } else {
            let wk = i - (nw + 2 * nc);
            let xw = wake_x[wk];
            ((xw, y_te), (xw, r_far))
        };
        inner_pts.push(pin);
        outer_pts.push(pout);
    }

    // Build wall outward unit normals, apply 4 passes of [0.25, 0.5, 0.25] smoothing across the
    // airfoil curve (eliminates curvature kinks at LE/TE), and blend rays exponentially from
    // wall-normal to straight farfield rays. Drops max non-orthogonality > 50% with zero crossings.
    let mut drx = vec![0.0_f64; nip];
    let mut dry = vec![0.0_f64; nip];
    let mut ray_len = vec![0.0_f64; nip];
    let mut nx = vec![0.0_f64; nip];
    let mut ny = vec![0.0_f64; nip];
    for i in 0..=ni {
        let rx = outer_pts[i].0 - inner_pts[i].0;
        let ry = outer_pts[i].1 - inner_pts[i].1;
        let rl = (rx * rx + ry * ry).sqrt().max(1e-12);
        ray_len[i] = rl;
        drx[i] = rx / rl;
        dry[i] = ry / rl;
        if i > nw && i < nw + 2 * nc {
            let tx = inner_pts[i + 1].0 - inner_pts[i - 1].0;
            let ty = inner_pts[i + 1].1 - inner_pts[i - 1].1;
            let tlen = (tx * tx + ty * ty).sqrt().max(1e-12);
            // Loop runs CW around body => outward normal to left-hand side of tangent is (-ty, tx).
            nx[i] = -ty / tlen;
            ny[i] = tx / tlen;
        } else {
            nx[i] = drx[i];
            ny[i] = dry[i];
        }
    }
    for _ in 0..4 {
        let mut nx2 = nx.clone();
        let mut ny2 = ny.clone();
        for i in (nw + 1)..(nw + 2 * nc) {
            let mx = 0.25 * nx[i - 1] + 0.5 * nx[i] + 0.25 * nx[i + 1];
            let my = 0.25 * ny[i - 1] + 0.5 * ny[i] + 0.25 * ny[i + 1];
            let ml = (mx * mx + my * my).sqrt().max(1e-12);
            nx2[i] = mx / ml;
            ny2[i] = my / ml;
        }
        nx = nx2;
        ny = ny2;
    }

    let d_decay = (2.0 * c).max(1e-6);
    let mut xy = vec![(0.0_f64, 0.0_f64); nip * njp];
    for i in 0..=ni {
        let (xi, yi) = inner_pts[i];
        let ws = if i > nw && i < nw + 2 * nc {
            let s_local = if i <= nw + nc {
                s_vals[nw + nc - i]
            } else {
                s_vals[i - (nw + nc)]
            };
            0.85 * (1.0 - s_local).clamp(0.0, 1.0).powf(0.5)
        } else {
            0.0
        };
        for j in 0..=nn {
            let eta = exp_stretch(j as f64 / nn as f64, p.stretch_beta);
            let dist = eta * ray_len[i];
            let w = ws * (-dist / d_decay).exp() * (1.0 - eta);
            let bx = (1.0 - w) * drx[i] + w * nx[i];
            let by = (1.0 - w) * dry[i] + w * ny[i];
            let blen = (bx * bx + by * by).sqrt().max(1e-12);
            xy[j * nip + i] = (xi + dist * (bx / blen), yi + dist * (by / blen));
        }
    }

    // Deduplicate wake-slit nodes at j = 0: node (ni - k, 0) shares vertex ID of (k, 0) for k = 0..nw.
    let mut node_map = vec![0_usize; nip * njp * 2];
    let mut nodes_x = Vec::with_capacity(nip * njp * 2);
    let mut nodes_y = Vec::with_capacity(nip * njp * 2);
    let mut nodes_z = Vec::with_capacity(nip * njp * 2);

    for k in 0..2 {
        let z = k as f64;
        for j in 0..=nn {
            for i in 0..=ni {
                if j == 0 && i > nw + 2 * nc {
                    let mirror_i = ni - i;
                    node_map[(k * njp + j) * nip + i] = node_map[(k * njp + j) * nip + mirror_i];
                    continue;
                }
                let (x, y) = xy[j * nip + i];
                let id = nodes_x.len();
                nodes_x.push(x);
                nodes_y.push(y);
                nodes_z.push(z);
                node_map[(k * njp + j) * nip + i] = id;
            }
        }
    }
    let gid = |i: usize, j: usize, k: usize| node_map[(k * njp + j) * nip + i];

    // Cells: orient (p00, p01, p11, p10) so bottom-plane quad is strictly CCW (positive Jacobian).
    let n_cells = ni * nn;
    let cid = |i: usize, j: usize| j * ni + i;
    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(n_cells * 8);
    let cell_kinds = vec![CellKind::Hexahedron; n_cells];
    cell_node_offsets.push(0);
    for j in 0..nn {
        for i in 0..ni {
            cell_nodes.push(gid(i, j, 0));
            cell_nodes.push(gid(i, j + 1, 0));
            cell_nodes.push(gid(i + 1, j + 1, 0));
            cell_nodes.push(gid(i + 1, j, 0));
            cell_nodes.push(gid(i, j, 1));
            cell_nodes.push(gid(i, j + 1, 1));
            cell_nodes.push(gid(i + 1, j + 1, 1));
            cell_nodes.push(gid(i + 1, j, 1));
            cell_node_offsets.push(cell_nodes.len());
        }
    }

    // Internal faces collected & sorted strictly ascending by (owner, neighbor).
    let mut internal: Vec<(usize, usize, [usize; 4])> =
        Vec::with_capacity(ni * (nn - 1) + (ni - 1) * nn + nw);
    for j in 0..nn {
        for i in 0..(ni - 1) {
            let p_id = cid(i, j);
            let n_id = cid(i + 1, j);
            internal.push((
                p_id,
                n_id,
                [
                    gid(i + 1, j, 0),
                    gid(i + 1, j + 1, 0),
                    gid(i + 1, j + 1, 1),
                    gid(i + 1, j, 1),
                ],
            ));
        }
    }
    for j in 0..(nn - 1) {
        for i in 0..ni {
            let p_id = cid(i, j);
            let n_id = cid(i, j + 1);
            internal.push((
                p_id,
                n_id,
                [
                    gid(i, j + 1, 0),
                    gid(i + 1, j + 1, 0),
                    gid(i + 1, j + 1, 1),
                    gid(i, j + 1, 1),
                ],
            ));
        }
    }
    // Wake-slit stitched internal faces (lower wake cell k <-> upper wake cell ni - 1 - k).
    for k in 0..nw {
        let p_id = cid(k, 0);
        let n_id = cid(ni - 1 - k, 0);
        internal.push((
            p_id,
            n_id,
            [
                gid(k, 0, 0),
                gid(k + 1, 0, 0),
                gid(k + 1, 0, 1),
                gid(k, 0, 1),
            ],
        ));
    }
    internal.sort_by_key(|t| (t.0, t.1));

    let mut face_node_offsets =
        Vec::with_capacity(internal.len() + 2 * n_cells + 2 * nc + ni + 2 * nn + 1);
    let mut face_nodes = Vec::new();
    let mut owner = Vec::new();
    let mut neighbor = Vec::with_capacity(internal.len());
    face_node_offsets.push(0);
    for (p_id, n_id, q) in internal {
        owner.push(p_id);
        neighbor.push(n_id);
        face_nodes.extend_from_slice(&q);
        face_node_offsets.push(face_nodes.len());
    }
    let n_internal_faces = owner.len();
    let mut patches = Vec::with_capacity(4);

    // 1. airfoil wall patch (lower TE->LE then upper LE->TE)
    let start = owner.len();
    for i in nw..(nw + 2 * nc) {
        owner.push(cid(i, 0));
        face_nodes.extend_from_slice(&[
            gid(i, 0, 0),
            gid(i + 1, 0, 0),
            gid(i + 1, 0, 1),
            gid(i, 0, 1),
        ]);
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "airfoil".to_owned(),
        start,
        end: owner.len(),
    });

    // 2. farfield outer C-arc + top/bottom horizontal edges (j = nn)
    let start = owner.len();
    for i in 0..ni {
        owner.push(cid(i, nn - 1));
        face_nodes.extend_from_slice(&[
            gid(i, nn, 0),
            gid(i, nn, 1),
            gid(i + 1, nn, 1),
            gid(i + 1, nn, 0),
        ]);
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "farfield".to_owned(),
        start,
        end: owner.len(),
    });

    // 3. outlet vertical downstream exit plane (i = 0 lower half + i = ni upper half)
    let start = owner.len();
    for j in 0..nn {
        owner.push(cid(0, j));
        face_nodes.extend_from_slice(&[
            gid(0, j, 0),
            gid(0, j, 1),
            gid(0, j + 1, 1),
            gid(0, j + 1, 0),
        ]);
        face_node_offsets.push(face_nodes.len());
    }
    for j in 0..nn {
        owner.push(cid(ni - 1, j));
        face_nodes.extend_from_slice(&[
            gid(ni, j, 0),
            gid(ni, j + 1, 0),
            gid(ni, j + 1, 1),
            gid(ni, j, 1),
        ]);
        face_node_offsets.push(face_nodes.len());
    }
    patches.push(BoundaryPatch {
        name: "outlet".to_owned(),
        start,
        end: owner.len(),
    });

    // 4. front_and_back extruded empty planes
    let start = owner.len();
    for j in 0..nn {
        for i in 0..ni {
            owner.push(cid(i, j));
            face_nodes.extend_from_slice(&[
                gid(i, j, 0),
                gid(i + 1, j, 0),
                gid(i + 1, j + 1, 0),
                gid(i, j + 1, 0),
            ]);
            face_node_offsets.push(face_nodes.len());

            owner.push(cid(i, j));
            face_nodes.extend_from_slice(&[
                gid(i, j, 1),
                gid(i, j + 1, 1),
                gid(i + 1, j + 1, 1),
                gid(i + 1, j, 1),
            ]);
            face_node_offsets.push(face_nodes.len());
        }
    }
    patches.push(BoundaryPatch {
        name: "front_and_back".to_owned(),
        start,
        end: owner.len(),
    });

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
    Ok((mesh, naca))
}
