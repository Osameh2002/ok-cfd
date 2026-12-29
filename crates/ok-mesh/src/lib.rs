//! Unstructured polyhedral/extruded-2D mesh topology, geometry, Gmsh v4.1 parser,
//! structured generators, CSR sparsity builder, and quality diagnostics.
//!
//! All coordinates, vectors, volumes, areas, and metrics use `f64` in contiguous SoA layout
//! with Owner–Neighbor LDU internal face indexing (`owner[f] < neighbor[f]`, sorted).

pub mod airfoil;
pub mod axisymmetric;
pub mod csr;
pub mod geometry;
pub mod gmsh;
pub mod ogrid;
pub mod parametric;
pub mod quality;
pub mod structured;
pub mod wall_distance;

pub use airfoil::{generate_naca_cgrid_2d, AirfoilCGridParams, Naca4Digit};
pub use axisymmetric::{
    generate_nozzle_axisymmetric_2d, generate_pipe_axisymmetric_2d, is_axis_patch_name,
    is_empty_2d_plane, to_axisymmetric_1rad, AxisymMeta, CoordinateSystem,
};
pub use csr::CsrPattern;
pub use gmsh::parse_gmsh_v41;
pub use ogrid::generate_annular_ogrid_2d;
pub use parametric::{
    generate_channel_block_2d, generate_elbow_90_2d, generate_nozzle_diffuser_2d,
    generate_parametric_bfs_2d, ChannelBlockParams, Elbow90Params, NozzleDiffuserParams,
    ParametricBfsParams,
};
pub use quality::{
    compute_cell_quality_map, inspect_quality, CellQualityMap, MeshQualityReport,
    MeshQualityStatus, MESH_AR_WARN, MESH_NON_ORTH_WARN_DEG, MESH_SKEW_WARN,
};
pub use structured::{
    generate_bfs_2d, generate_box_3d, generate_rect_2d, generate_rect_2d_stretched,
    generate_skewed_rect_2d,
};
pub use wall_distance::{
    compute_wall_distances_brute_force, compute_wall_distances_bvh,
    compute_wall_distances_bvh_with_mode, WallDistanceBvh, WALL_DIST_PARALLEL_THRESHOLD,
};

use ok_core::CoreError;

/// VTK element type codes used for both internal representation and `.vtu` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CellKind {
    /// VTK_TRIANGLE (5)
    Triangle = 5,
    /// VTK_QUAD (9)
    Quad = 9,
    /// VTK_TETRA (10)
    Tetra = 10,
    /// VTK_HEXAHEDRON (12)
    Hexahedron = 12,
    /// VTK_WEDGE (13) — extruded 2D triangle
    Wedge = 13,
}

impl CellKind {
    /// Numeric VTK cell type identifier.
    #[must_use]
    pub const fn vtk_type(self) -> u8 {
        self as u8
    }
}

/// Named contiguous range of boundary faces.
///
/// `start..end` indexes directly into the mesh's global face arrays
/// (guaranteed `mesh.n_internal_faces <= start <= end <= mesh.n_faces()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryPatch {
    /// Physical boundary patch name.
    pub name: String,
    /// Inclusive start global face index.
    pub start: usize,
    /// Exclusive end global face index.
    pub end: usize,
}

impl BoundaryPatch {
    /// Number of boundary faces in this patch.
    #[must_use]
    pub const fn face_count(&self) -> usize {
        self.end - self.start
    }
}

/// Read-only view of Owner–Neighbor mesh topology for downstream crates (`ok-fvm`, `ok-io`).
pub trait MeshTopology {
    /// Total number of control volumes (cells).
    fn cell_count(&self) -> usize;

    /// Total number of internal faces separating owner and neighbor cells.
    fn internal_face_count(&self) -> usize;

    /// Total number of boundary faces across all patches.
    fn boundary_face_count(&self) -> usize;

    /// Cell volumes in cubic meters (`m^3`), stored as a contiguous SoA slice.
    fn cell_volumes(&self) -> &[f64];

    /// Owner cell indices for internal faces (`0..internal_face_count()`).
    fn owners(&self) -> &[usize];

    /// Neighbor cell indices for internal faces (`0..internal_face_count()`).
    fn neighbors(&self) -> &[usize];
}

/// Contiguous Structure-of-Arrays (SoA) finite-volume mesh with Owner–Neighbor LDU addressing.
#[derive(Debug, Clone)]
pub struct Mesh {
    /// Node X coordinates (`m`).
    pub nodes_x: Vec<f64>,
    /// Node Y coordinates (`m`).
    pub nodes_y: Vec<f64>,
    /// Node Z coordinates (`m`).
    pub nodes_z: Vec<f64>,

    /// Total cell count.
    pub n_cells: usize,
    /// Internal face count (`faces[0..n_internal_faces]`).
    pub n_internal_faces: usize,
    /// Boundary face count (`faces[n_internal_faces..n_internal_faces + n_boundary_faces]`).
    pub n_boundary_faces: usize,

    /// CSR-style offsets into `cell_nodes` (`len == n_cells + 1`).
    pub cell_node_offsets: Vec<usize>,
    /// Flat vertex indices per cell in VTK ordering.
    pub cell_nodes: Vec<usize>,
    /// VTK cell type for each cell (`len == n_cells`).
    pub cell_kinds: Vec<CellKind>,

    /// CSR-style offsets into `face_nodes` (`len == n_faces + 1`).
    pub face_node_offsets: Vec<usize>,
    /// Flat vertex indices per face.
    pub face_nodes: Vec<usize>,

    /// Owner cell index for every face (`len == n_faces`).
    /// For internal faces `f < n_internal_faces`, strictly `owner[f] < neighbor[f]`
    /// and sorted ascending by `(owner[f], neighbor[f])`.
    pub owner: Vec<usize>,
    /// Neighbor cell index for internal faces (`len == n_internal_faces`).
    pub neighbor: Vec<usize>,

    /// Named contiguous boundary patches covering `n_internal_faces..n_faces`.
    pub patches: Vec<BoundaryPatch>,

    /// Cell centroid coordinates (`m`, SoA, `len == n_cells`).
    pub cell_centers_x: Vec<f64>,
    /// Cell centroid Y coordinates (`m`).
    pub cell_centers_y: Vec<f64>,
    /// Cell centroid Z coordinates (`m`).
    pub cell_centers_z: Vec<f64>,
    /// Cell volumes (`m^3`, strictly positive, `len == n_cells`).
    pub cell_volumes: Vec<f64>,

    /// Face centroid coordinates (`m`, SoA, `len == n_faces`).
    pub face_centers_x: Vec<f64>,
    /// Face centroid Y coordinates (`m`).
    pub face_centers_y: Vec<f64>,
    /// Face centroid Z coordinates (`m`).
    pub face_centers_z: Vec<f64>,
    /// Face area vector X component (`m^2`, `len == n_faces`).
    /// Points owner → neighbor on internal faces and outward on boundary faces.
    pub face_areas_x: Vec<f64>,
    /// Face area vector Y component (`m^2`).
    pub face_areas_y: Vec<f64>,
    /// Face area vector Z component (`m^2`).
    pub face_areas_z: Vec<f64>,
    /// Face area magnitude `|S_f|` (`m^2`, `len == n_faces`).
    pub face_area_mag: Vec<f64>,

    /// Center-to-center vector `d_PN = C_N - C_P` for internal faces (`len == n_internal_faces`).
    pub d_pn_x: Vec<f64>,
    /// Center-to-center Y component (`m`).
    pub d_pn_y: Vec<f64>,
    /// Center-to-center Z component (`m`).
    pub d_pn_z: Vec<f64>,
    /// Linear interpolation weight `g_f in (0, 1)` for internal faces (`len == n_internal_faces`).
    /// Satisfies `phi_f = g_f * phi_P + (1 - g_f) * phi_N`.
    pub weights: Vec<f64>,
    /// Optional 1-radian axisymmetric wedge metadata (`None` for standard Cartesian meshes).
    pub axisym: Option<AxisymMeta>,
}

impl Mesh {
    /// Total node count.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.nodes_x.len()
    }

    /// Total face count (`n_internal_faces + n_boundary_faces`).
    #[must_use]
    pub const fn n_faces(&self) -> usize {
        self.n_internal_faces + self.n_boundary_faces
    }

    /// Node indices for cell `c`.
    #[must_use]
    pub fn cell_node_ids(&self, c: usize) -> &[usize] {
        let s = self.cell_node_offsets[c];
        let e = self.cell_node_offsets[c + 1];
        &self.cell_nodes[s..e]
    }

    /// Node indices for face `f`.
    #[must_use]
    pub fn face_node_ids(&self, f: usize) -> &[usize] {
        let s = self.face_node_offsets[f];
        let e = self.face_node_offsets[f + 1];
        &self.face_nodes[s..e]
    }

    /// Owner indices for boundary faces (`n_internal_faces..n_faces`).
    #[must_use]
    pub fn boundary_owners(&self) -> &[usize] {
        &self.owner[self.n_internal_faces..]
    }

    /// Build the one-time symmetric CSR sparsity pattern mapped from Owner–Neighbor LDU indices.
    pub fn build_csr_pattern(&self) -> CsrPattern {
        csr::build_csr_pattern(
            self.n_cells,
            &self.owner[..self.n_internal_faces],
            &self.neighbor,
        )
    }

    /// Compute full mesh quality diagnostics including Gauss divergence closure error.
    pub fn inspect_quality(&self) -> MeshQualityReport {
        quality::inspect_quality(self)
    }

    /// Compute per-cell non-orthogonality, skewness, and aspect-ratio distributions for CAD heatmap display.
    #[must_use]
    pub fn cell_quality_map(&self) -> CellQualityMap {
        quality::compute_cell_quality_map(self)
    }

    /// Verify strict Owner–Neighbor invariants (useful in tests and after parsing).
    pub fn verify_topology_invariants(&self) -> Result<(), CoreError> {
        if self.n_cells == 0 {
            return Err(CoreError::Validation("mesh has zero cells".to_owned()));
        }
        if self.neighbor.len() != self.n_internal_faces {
            return Err(CoreError::Validation(
                "neighbor.len() != n_internal_faces".to_owned(),
            ));
        }
        if self.owner.len() != self.n_faces() {
            return Err(CoreError::Validation("owner.len() != n_faces".to_owned()));
        }
        for f in 0..self.n_internal_faces {
            let p = self.owner[f];
            let n = self.neighbor[f];
            if p >= self.n_cells || n >= self.n_cells {
                return Err(CoreError::Validation(format!(
                    "internal face {f} references out-of-range cell ({p}, {n})"
                )));
            }
            if p >= n {
                return Err(CoreError::Validation(format!(
                    "internal face {f} violates owner < neighbor ({p} >= {n})"
                )));
            }
            if f > 0 && (self.owner[f - 1], self.neighbor[f - 1]) > (p, n) {
                return Err(CoreError::Validation(format!(
                    "internal faces not sorted at {f}"
                )));
            }
        }
        for (idx, v) in self.cell_volumes.iter().enumerate() {
            if !v.is_finite() || *v <= 0.0 {
                return Err(CoreError::Validation(format!(
                    "cell {idx} has non-positive or non-finite volume {v}"
                )));
            }
        }
        Ok(())
    }
}

impl MeshTopology for Mesh {
    fn cell_count(&self) -> usize {
        self.n_cells
    }

    fn internal_face_count(&self) -> usize {
        self.n_internal_faces
    }

    fn boundary_face_count(&self) -> usize {
        self.n_boundary_faces
    }

    fn cell_volumes(&self) -> &[f64] {
        &self.cell_volumes
    }

    fn owners(&self) -> &[usize] {
        &self.owner[..self.n_internal_faces]
    }

    fn neighbors(&self) -> &[usize] {
        &self.neighbor
    }
}
