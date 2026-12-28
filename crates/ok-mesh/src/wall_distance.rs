//! Exact Euclidean wall distance computed via a flat index-based BVH tree over wall faces.
//!
//! Each polygon face is decomposed into fan triangles and tested using exact point-to-triangle
//! closest-point projection (no heap allocation during query traversal).

use ok_core::CoreError;
use rayon::prelude::*;

use crate::Mesh;

/// Default cell count above which BVH wall-distance queries execute across `rayon` threads.
pub const WALL_DIST_PARALLEL_THRESHOLD: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: [f64; 3],
    max: [f64; 3],
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    fn expand_point(&mut self, p: [f64; 3]) {
        for k in 0..3 {
            if p[k] < self.min[k] {
                self.min[k] = p[k];
            }
            if p[k] > self.max[k] {
                self.max[k] = p[k];
            }
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    fn center(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    fn dist_sq_to_point(&self, p: [f64; 3]) -> f64 {
        let mut d2 = 0.0_f64;
        for k in 0..3 {
            if p[k] < self.min[k] {
                let d = self.min[k] - p[k];
                d2 += d * d;
            } else if p[k] > self.max[k] {
                let d = p[k] - self.max[k];
                d2 += d * d;
            }
        }
        d2
    }
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Aabb,
    /// If `count > 0`, leaf covering `faces[start..start + count]`.
    start: usize,
    count: usize,
    left: usize,
    right: usize,
}

/// Flat binary BVH over wall boundary faces for exact `f64` wall-distance queries.
#[derive(Debug, Clone)]
pub struct WallDistanceBvh {
    nodes: Vec<BvhNode>,
    faces: Vec<usize>,
}

impl WallDistanceBvh {
    /// Build a BVH over all boundary faces belonging to patches listed in `wall_patch_names`.
    pub fn build(mesh: &Mesh, wall_patch_names: &[&str]) -> Result<Self, CoreError> {
        let mut faces = Vec::new();
        for patch in &mesh.patches {
            if wall_patch_names.contains(&patch.name.as_str()) {
                for f in patch.start..patch.end {
                    faces.push(f);
                }
            }
        }
        if faces.is_empty() {
            return Err(CoreError::Validation(
                "WallDistanceBvh: no matching wall boundary faces found".to_owned(),
            ));
        }

        let face_boxes: Vec<Aabb> = faces.iter().map(|&f| face_aabb(mesh, f)).collect();
        let face_centers: Vec<[f64; 3]> = face_boxes.iter().map(Aabb::center).collect();
        let mut order: Vec<usize> = (0..faces.len()).collect();
        let mut nodes = Vec::with_capacity(faces.len() * 2);

        build_node(
            &mut nodes,
            &mut order,
            0,
            faces.len(),
            &face_boxes,
            &face_centers,
        );

        let reordered_faces: Vec<usize> = order.into_iter().map(|i| faces[i]).collect();
        Ok(Self {
            nodes,
            faces: reordered_faces,
        })
    }

    /// Return exact minimum Euclidean distance from point `p` to any indexed wall face.
    #[must_use]
    pub fn query_point(&self, mesh: &Mesh, p: [f64; 3]) -> f64 {
        let mut best_sq = f64::INFINITY;
        let mut stack = [0_usize; 128];
        let mut sp = 1_usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            let node = self.nodes[node_idx];
            if node.bounds.dist_sq_to_point(p) >= best_sq {
                continue;
            }
            if node.count > 0 {
                for &f in &self.faces[node.start..node.start + node.count] {
                    let d2 = point_to_face_dist_sq(mesh, f, p);
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
            } else {
                let dl = self.nodes[node.left].bounds.dist_sq_to_point(p);
                let dr = self.nodes[node.right].bounds.dist_sq_to_point(p);
                // Push farther child first so closer child is popped first for tighter pruning.
                if dl < dr {
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = node.right;
                        sp += 1;
                    }
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = node.left;
                        sp += 1;
                    }
                } else {
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = node.left;
                        sp += 1;
                    }
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = node.right;
                        sp += 1;
                    }
                }
            }
        }
        best_sq.sqrt()
    }

    /// Compute exact wall distance for every cell center in `mesh`
    /// (automatically parallelized via `rayon` when `mesh.n_cells >= WALL_DIST_PARALLEL_THRESHOLD`).
    #[must_use]
    pub fn compute_all_cell_distances(&self, mesh: &Mesh) -> Vec<f64> {
        self.compute_all_cell_distances_with_mode(
            mesh,
            mesh.n_cells >= WALL_DIST_PARALLEL_THRESHOLD,
        )
    }

    /// Compute exact wall distance for every cell center with explicit serial/parallel selection.
    ///
    /// Parallel and serial paths produce bit-for-bit identical distances (zero write sharing).
    #[must_use]
    pub fn compute_all_cell_distances_with_mode(&self, mesh: &Mesh, parallel: bool) -> Vec<f64> {
        if parallel {
            (0..mesh.n_cells)
                .into_par_iter()
                .map(|c| {
                    let p = [
                        mesh.cell_centers_x[c],
                        mesh.cell_centers_y[c],
                        mesh.cell_centers_z[c],
                    ];
                    self.query_point(mesh, p)
                })
                .collect()
        } else {
            let mut dists = Vec::with_capacity(mesh.n_cells);
            for c in 0..mesh.n_cells {
                let p = [
                    mesh.cell_centers_x[c],
                    mesh.cell_centers_y[c],
                    mesh.cell_centers_z[c],
                ];
                dists.push(self.query_point(mesh, p));
            }
            dists
        }
    }
}

/// Convenience helper computing exact cell wall distances via BVH.
pub fn compute_wall_distances_bvh(
    mesh: &Mesh,
    wall_patch_names: &[&str],
) -> Result<Vec<f64>, CoreError> {
    let bvh = WallDistanceBvh::build(mesh, wall_patch_names)?;
    Ok(bvh.compute_all_cell_distances(mesh))
}

/// Convenience helper computing exact cell wall distances via BVH with explicit parallel flag.
pub fn compute_wall_distances_bvh_with_mode(
    mesh: &Mesh,
    wall_patch_names: &[&str],
    parallel: bool,
) -> Result<Vec<f64>, CoreError> {
    let bvh = WallDistanceBvh::build(mesh, wall_patch_names)?;
    Ok(bvh.compute_all_cell_distances_with_mode(mesh, parallel))
}

/// Direct brute-force reference wall-distance calculation (used for BVH verification).
pub fn compute_wall_distances_brute_force(
    mesh: &Mesh,
    wall_patch_names: &[&str],
) -> Result<Vec<f64>, CoreError> {
    let mut faces = Vec::new();
    for patch in &mesh.patches {
        if wall_patch_names.contains(&patch.name.as_str()) {
            for f in patch.start..patch.end {
                faces.push(f);
            }
        }
    }
    if faces.is_empty() {
        return Err(CoreError::Validation(
            "brute-force wall distance: no matching wall boundary faces found".to_owned(),
        ));
    }

    let mut dists = Vec::with_capacity(mesh.n_cells);
    for c in 0..mesh.n_cells {
        let p = [
            mesh.cell_centers_x[c],
            mesh.cell_centers_y[c],
            mesh.cell_centers_z[c],
        ];
        let mut best_sq = f64::INFINITY;
        for &f in &faces {
            let d2 = point_to_face_dist_sq(mesh, f, p);
            if d2 < best_sq {
                best_sq = d2;
            }
        }
        dists.push(best_sq.sqrt());
    }
    Ok(dists)
}

fn face_aabb(mesh: &Mesh, f: usize) -> Aabb {
    let mut box_f = Aabb::empty();
    for &nid in mesh.face_node_ids(f) {
        box_f.expand_point([mesh.nodes_x[nid], mesh.nodes_y[nid], mesh.nodes_z[nid]]);
    }
    box_f
}

fn build_node(
    nodes: &mut Vec<BvhNode>,
    order: &mut [usize],
    start: usize,
    end: usize,
    boxes: &[Aabb],
    centers: &[[f64; 3]],
) -> usize {
    let node_idx = nodes.len();
    let mut bounds = Aabb::empty();
    let mut cbounds = Aabb::empty();
    for &fi in &order[start..end] {
        bounds = bounds.merge(boxes[fi]);
        cbounds.expand_point(centers[fi]);
    }
    let count = end - start;
    if count <= 4 {
        nodes.push(BvhNode {
            bounds,
            start,
            count,
            left: 0,
            right: 0,
        });
        return node_idx;
    }

    // Split along longest centroid extent.
    let ext = [
        cbounds.max[0] - cbounds.min[0],
        cbounds.max[1] - cbounds.min[1],
        cbounds.max[2] - cbounds.min[2],
    ];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        centers[a][axis]
            .partial_cmp(&centers[b][axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    nodes.push(BvhNode {
        bounds,
        start: 0,
        count: 0,
        left: 0,
        right: 0,
    });
    let left = build_node(nodes, order, start, mid, boxes, centers);
    let right = build_node(nodes, order, mid, end, boxes, centers);
    nodes[node_idx].left = left;
    nodes[node_idx].right = right;
    node_idx
}

fn point_to_face_dist_sq(mesh: &Mesh, f: usize, p: [f64; 3]) -> f64 {
    let nids = mesh.face_node_ids(f);
    let a = [
        mesh.nodes_x[nids[0]],
        mesh.nodes_y[nids[0]],
        mesh.nodes_z[nids[0]],
    ];
    let mut best_sq = f64::INFINITY;
    for i in 1..(nids.len() - 1) {
        let b = [
            mesh.nodes_x[nids[i]],
            mesh.nodes_y[nids[i]],
            mesh.nodes_z[nids[i]],
        ];
        let c = [
            mesh.nodes_x[nids[i + 1]],
            mesh.nodes_y[nids[i + 1]],
            mesh.nodes_z[nids[i + 1]],
        ];
        let d2 = point_to_triangle_dist_sq(p, a, b, c);
        if d2 < best_sq {
            best_sq = d2;
        }
    }
    best_sq
}

/// Exact Ericson (2004) closest-point-on-triangle squared distance.
fn point_to_triangle_dist_sq(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let sub = |u: [f64; 3], v: [f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let dist_sq = |u: [f64; 3], v: [f64; 3]| {
        let d = sub(u, v);
        dot(d, d)
    };

    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dist_sq(p, a);
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dist_sq(p, b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        return dist_sq(p, q);
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dist_sq(p, c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        return dist_sq(p, q);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        return dist_sq(p, q);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + v * ab[0] + w * ac[0],
        a[1] + v * ab[1] + w * ac[1],
        a[2] + v * ab[2] + w * ac[2],
    ];
    dist_sq(p, q)
}
