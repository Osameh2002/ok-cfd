//! Clean-Room ASCII Gmsh `.msh` v4.1 parser.
//!
//! Supports:
//! - 2D surface meshes (`Triangle` type 2, `Quad` type 3) extruded to unit thickness `z in [0, 1]`
//!   (`Wedge` / `Hexahedron`), with 1D `Line` (type 1) Physical Group boundary names.
//! - 3D volume meshes (`Tetra` type 4, `Hexahedron` type 5), with 2D `Triangle` / `Quad`
//!   Physical Group boundary names.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use ok_core::CoreError;

use crate::geometry::{cross, dot, finalize_mesh_geometry, sub};
use crate::{BoundaryPatch, CellKind, Mesh};

/// Parse an ASCII Gmsh `.msh` v4.1 file from disk into a finalized SoA/LDU [`Mesh`].
pub fn parse_gmsh_v41_file(path: &Path) -> Result<Mesh, CoreError> {
    let text = fs::read_to_string(path)?;
    parse_gmsh_v41(&text)
}

/// Parse an ASCII Gmsh `.msh` v4.1 string into a finalized SoA/LDU [`Mesh`].
#[allow(clippy::too_many_lines)]
pub fn parse_gmsh_v41(content: &str) -> Result<Mesh, CoreError> {
    let sections = split_sections(content)?;

    // 1. Validate $MeshFormat
    let fmt_lines = sections
        .get("MeshFormat")
        .ok_or_else(|| CoreError::Validation("Gmsh file missing $MeshFormat section".to_owned()))?;
    let fmt_toks: Vec<&str> = fmt_lines
        .first()
        .ok_or_else(|| CoreError::Validation("empty $MeshFormat section".to_owned()))?
        .split_whitespace()
        .collect();
    if fmt_toks.len() < 3 {
        return Err(CoreError::Validation(
            "invalid $MeshFormat header (expected version file_type data_size)".to_owned(),
        ));
    }
    if fmt_toks[0] != "4.1" {
        return Err(CoreError::Validation(format!(
            "unsupported Gmsh format version '{}' (expected '4.1')",
            fmt_toks[0]
        )));
    }
    if fmt_toks[1] != "0" {
        return Err(CoreError::Validation(
            "only ASCII Gmsh v4.1 (file-type 0) is supported".to_owned(),
        ));
    }

    // 2. Parse optional $PhysicalNames: (dim, phys_tag) -> name
    let mut physical_names: HashMap<(i32, i32), String> = HashMap::new();
    if let Some(lines) = sections.get("PhysicalNames") {
        let mut iter = lines.iter().flat_map(|l| l.split_whitespace());
        let count: usize = next_parse(&mut iter, "PhysicalNames count")?;
        for _ in 0..count {
            let dim: i32 = next_parse(&mut iter, "PhysicalNames dim")?;
            let tag: i32 = next_parse(&mut iter, "PhysicalNames tag")?;
            let raw_name = iter
                .next()
                .ok_or_else(|| CoreError::Validation("missing PhysicalNames name".to_owned()))?;
            let name = raw_name.trim_matches('"').to_owned();
            physical_names.insert((dim, tag), name);
        }
    }

    // 3. Parse optional $Entities: (dim, entity_tag) -> first physical tag
    let mut entity_phys: HashMap<(i32, i32), i32> = HashMap::new();
    if let Some(lines) = sections.get("Entities") {
        let mut iter = lines.iter().flat_map(|l| l.split_whitespace());
        let num_pts: usize = next_parse(&mut iter, "Entities numPoints")?;
        let num_curves: usize = next_parse(&mut iter, "Entities numCurves")?;
        let num_surfs: usize = next_parse(&mut iter, "Entities numSurfaces")?;
        let num_vols: usize = next_parse(&mut iter, "Entities numVolumes")?;

        for _ in 0..num_pts {
            let tag: i32 = next_parse(&mut iter, "point entity tag")?;
            skip_n(&mut iter, 3)?; // x y z
            let n_phys: usize = next_parse(&mut iter, "point numPhysicalTags")?;
            if let Some(first_phys) = read_phys_tags(&mut iter, n_phys)? {
                entity_phys.insert((0, tag), first_phys);
            }
        }
        for (dim, count) in [(1, num_curves), (2, num_surfs), (3, num_vols)] {
            for _ in 0..count {
                let tag: i32 = next_parse(&mut iter, "entity tag")?;
                skip_n(&mut iter, 6)?; // bounding box min/max
                let n_phys: usize = next_parse(&mut iter, "entity numPhysicalTags")?;
                if let Some(first_phys) = read_phys_tags(&mut iter, n_phys)? {
                    entity_phys.insert((dim, tag), first_phys);
                }
                let n_bound: usize = next_parse(&mut iter, "entity numBounding")?;
                skip_n(&mut iter, n_bound)?;
            }
        }
    }

    // 4. Parse $Nodes
    let node_lines = sections
        .get("Nodes")
        .ok_or_else(|| CoreError::Validation("Gmsh file missing $Nodes section".to_owned()))?;
    let mut node_iter = node_lines.iter().flat_map(|l| l.split_whitespace());
    let num_node_blocks: usize = next_parse(&mut node_iter, "Nodes numEntityBlocks")?;
    let num_nodes: usize = next_parse(&mut node_iter, "Nodes numNodes")?;
    let _min_node_tag: usize = next_parse(&mut node_iter, "Nodes minNodeTag")?;
    let _max_node_tag: usize = next_parse(&mut node_iter, "Nodes maxNodeTag")?;

    let mut tag_to_idx: HashMap<usize, usize> = HashMap::with_capacity(num_nodes);
    let mut raw_x = Vec::with_capacity(num_nodes);
    let mut raw_y = Vec::with_capacity(num_nodes);
    let mut raw_z = Vec::with_capacity(num_nodes);

    for _ in 0..num_node_blocks {
        let _entity_dim: i32 = next_parse(&mut node_iter, "node block dim")?;
        let _entity_tag: i32 = next_parse(&mut node_iter, "node block tag")?;
        let parametric: i32 = next_parse(&mut node_iter, "node block parametric")?;
        if parametric != 0 {
            return Err(CoreError::Validation(
                "parametric Gmsh node blocks are not supported".to_owned(),
            ));
        }
        let count: usize = next_parse(&mut node_iter, "numNodesInBlock")?;
        let mut tags = Vec::with_capacity(count);
        for _ in 0..count {
            let tag: usize = next_parse(&mut node_iter, "node tag")?;
            tags.push(tag);
        }
        for tag in tags {
            let x: f64 = next_parse(&mut node_iter, "node x")?;
            let y: f64 = next_parse(&mut node_iter, "node y")?;
            let z: f64 = next_parse(&mut node_iter, "node z")?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(CoreError::Validation(format!(
                    "non-finite coordinate at Gmsh node tag {tag}"
                )));
            }
            let idx = raw_x.len();
            tag_to_idx.insert(tag, idx);
            raw_x.push(x);
            raw_y.push(y);
            raw_z.push(z);
        }
    }

    // 5. Parse $Elements
    let elem_lines = sections
        .get("Elements")
        .ok_or_else(|| CoreError::Validation("Gmsh file missing $Elements section".to_owned()))?;
    let mut elem_iter = elem_lines.iter().flat_map(|l| l.split_whitespace());
    let num_elem_blocks: usize = next_parse(&mut elem_iter, "Elements numEntityBlocks")?;
    let _num_elems: usize = next_parse(&mut elem_iter, "Elements numElements")?;
    let _min_elem_tag: usize = next_parse(&mut elem_iter, "Elements minElementTag")?;
    let _max_elem_tag: usize = next_parse(&mut elem_iter, "Elements maxElementTag")?;

    let mut lines_1d: Vec<([usize; 2], String)> = Vec::new();
    let mut tris_2d: Vec<[usize; 3]> = Vec::new();
    let mut quads_2d: Vec<[usize; 4]> = Vec::new();
    let mut tris_2d_named: Vec<([usize; 3], String)> = Vec::new();
    let mut quads_2d_named: Vec<([usize; 4], String)> = Vec::new();
    let mut tets_3d: Vec<[usize; 4]> = Vec::new();
    let mut hexes_3d: Vec<[usize; 8]> = Vec::new();

    for _ in 0..num_elem_blocks {
        let entity_dim: i32 = next_parse(&mut elem_iter, "element block dim")?;
        let entity_tag: i32 = next_parse(&mut elem_iter, "element block tag")?;
        let elem_type: i32 = next_parse(&mut elem_iter, "element type")?;
        let count: usize = next_parse(&mut elem_iter, "numElementsInBlock")?;

        let patch_name = entity_phys
            .get(&(entity_dim, entity_tag))
            .and_then(|ptag| physical_names.get(&(entity_dim, *ptag)))
            .cloned()
            .unwrap_or_else(|| format!("entity_{entity_dim}_{entity_tag}"));

        match elem_type {
            1 => {
                // 2-node line
                for _ in 0..count {
                    let _etag: usize = next_parse(&mut elem_iter, "elem tag")?;
                    let a = map_node(&mut elem_iter, &tag_to_idx)?;
                    let b = map_node(&mut elem_iter, &tag_to_idx)?;
                    lines_1d.push(([a, b], patch_name.clone()));
                }
            }
            2 => {
                // 3-node triangle
                for _ in 0..count {
                    let _etag: usize = next_parse(&mut elem_iter, "elem tag")?;
                    let tri = [
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                    ];
                    tris_2d.push(tri);
                    tris_2d_named.push((tri, patch_name.clone()));
                }
            }
            3 => {
                // 4-node quad
                for _ in 0..count {
                    let _etag: usize = next_parse(&mut elem_iter, "elem tag")?;
                    let quad = [
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                    ];
                    quads_2d.push(quad);
                    quads_2d_named.push((quad, patch_name.clone()));
                }
            }
            4 => {
                // 4-node tetrahedron
                for _ in 0..count {
                    let _etag: usize = next_parse(&mut elem_iter, "elem tag")?;
                    tets_3d.push([
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                    ]);
                }
            }
            5 => {
                // 8-node hexahedron
                for _ in 0..count {
                    let _etag: usize = next_parse(&mut elem_iter, "elem tag")?;
                    hexes_3d.push([
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                        map_node(&mut elem_iter, &tag_to_idx)?,
                    ]);
                }
            }
            15 => {
                // 1-node point element (ignored for FVM volume/face topology)
                for _ in 0..count {
                    skip_n(&mut elem_iter, 2)?;
                }
            }
            other => {
                return Err(CoreError::Validation(format!(
                    "unsupported Gmsh element type {other}"
                )));
            }
        }
    }

    if !tets_3d.is_empty() || !hexes_3d.is_empty() {
        build_unstructured_3d(
            raw_x,
            raw_y,
            raw_z,
            tets_3d,
            hexes_3d,
            tris_2d_named,
            quads_2d_named,
        )
    } else if !tris_2d.is_empty() || !quads_2d.is_empty() {
        build_extruded_2d(raw_x, raw_y, tris_2d, quads_2d, lines_1d)
    } else {
        Err(CoreError::Validation(
            "Gmsh file contains no 2D (tri/quad) or 3D (tet/hex) elements".to_owned(),
        ))
    }
}

/// Canonical sorted vertex key for deduplicating internal vs boundary faces (up to 4 nodes).
fn face_key(nodes: &[usize]) -> [usize; 4] {
    let mut key = [usize::MAX; 4];
    for (i, &n) in nodes.iter().enumerate() {
        key[i] = n;
    }
    key.sort_unstable();
    key
}

fn edge_key(a: usize, b: usize) -> [usize; 2] {
    if a < b {
        [a, b]
    } else {
        [b, a]
    }
}

#[allow(clippy::too_many_lines)]
fn build_extruded_2d(
    base_x: Vec<f64>,
    base_y: Vec<f64>,
    tris_2d: Vec<[usize; 3]>,
    quads_2d: Vec<[usize; 4]>,
    lines_1d: Vec<([usize; 2], String)>,
) -> Result<Mesh, CoreError> {
    let n_base = base_x.len();
    let mut nodes_x = Vec::with_capacity(n_base * 2);
    let mut nodes_y = Vec::with_capacity(n_base * 2);
    let mut nodes_z = Vec::with_capacity(n_base * 2);

    // Layer z = 0
    nodes_x.extend_from_slice(&base_x);
    nodes_y.extend_from_slice(&base_y);
    nodes_z.resize(n_base, 0.0);
    // Layer z = 1 (unit thickness extrusion)
    nodes_x.extend_from_slice(&base_x);
    nodes_y.extend_from_slice(&base_y);
    nodes_z.resize(n_base * 2, 1.0);

    let mut edge_to_patch: HashMap<[usize; 2], String> = HashMap::with_capacity(lines_1d.len());
    for ([a, b], pname) in lines_1d {
        edge_to_patch.insert(edge_key(a, b), pname);
    }

    let n_cells = quads_2d.len() + tris_2d.len();
    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(quads_2d.len() * 8 + tris_2d.len() * 6);
    let mut cell_kinds = Vec::with_capacity(n_cells);
    cell_node_offsets.push(0);

    // Accumulate candidate faces keyed by canonical vertex set.
    let mut face_map: HashMap<[usize; 4], (Vec<usize>, usize, Option<usize>)> = HashMap::new();
    let mut boundary_edge_names: HashMap<[usize; 4], String> = HashMap::new();

    let mut register_face = |cell_idx: usize, verts: Vec<usize>, patch_hint: Option<String>| {
        let key = face_key(&verts);
        if let Some(entry) = face_map.get_mut(&key) {
            entry.2 = Some(cell_idx);
        } else {
            if let Some(name) = patch_hint {
                boundary_edge_names.insert(key, name);
            }
            face_map.insert(key, (verts, cell_idx, None));
        }
    };

    for q in quads_2d {
        let mut q = q;
        let area2 = polygon_signed_area2(&base_x, &base_y, &q);
        if area2 < 0.0 {
            q.reverse();
        }
        let cell_idx = cell_kinds.len();
        cell_kinds.push(CellKind::Hexahedron);
        // Bottom CCW (z=0), top CCW (z=1)
        for &v in &q {
            cell_nodes.push(v);
        }
        for &v in &q {
            cell_nodes.push(v + n_base);
        }
        cell_node_offsets.push(cell_nodes.len());

        let [a, b, c, d] = q;
        register_face(
            cell_idx,
            vec![a, d, c, b],
            Some("front_and_back".to_owned()),
        );
        register_face(
            cell_idx,
            vec![a + n_base, b + n_base, c + n_base, d + n_base],
            Some("front_and_back".to_owned()),
        );
        for (u, v) in [(a, b), (b, c), (c, d), (d, a)] {
            let hint = edge_to_patch.get(&edge_key(u, v)).cloned();
            register_face(cell_idx, vec![u, v, v + n_base, u + n_base], hint);
        }
    }

    for t in tris_2d {
        let mut t = t;
        let area2 = polygon_signed_area2(&base_x, &base_y, &t);
        if area2 < 0.0 {
            t.swap(1, 2);
        }
        let cell_idx = cell_kinds.len();
        cell_kinds.push(CellKind::Wedge);
        // VTK_WEDGE: bottom triangle (0,1,2), top triangle (3,4,5)
        for &v in &t {
            cell_nodes.push(v);
        }
        for &v in &t {
            cell_nodes.push(v + n_base);
        }
        cell_node_offsets.push(cell_nodes.len());

        let [a, b, c] = t;
        register_face(cell_idx, vec![a, c, b], Some("front_and_back".to_owned()));
        register_face(
            cell_idx,
            vec![a + n_base, b + n_base, c + n_base],
            Some("front_and_back".to_owned()),
        );
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let hint = edge_to_patch.get(&edge_key(u, v)).cloned();
            register_face(cell_idx, vec![u, v, v + n_base, u + n_base], hint);
        }
    }

    assemble_from_face_map(
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_map,
        boundary_edge_names,
    )
}

#[allow(clippy::too_many_lines)]
fn build_unstructured_3d(
    nodes_x: Vec<f64>,
    nodes_y: Vec<f64>,
    nodes_z: Vec<f64>,
    tets: Vec<[usize; 4]>,
    hexes: Vec<[usize; 8]>,
    tris_named: Vec<([usize; 3], String)>,
    quads_named: Vec<([usize; 4], String)>,
) -> Result<Mesh, CoreError> {
    let mut boundary_names: HashMap<[usize; 4], String> =
        HashMap::with_capacity(tris_named.len() + quads_named.len());
    for (tri, name) in tris_named {
        boundary_names.insert(face_key(&tri), name);
    }
    for (quad, name) in quads_named {
        boundary_names.insert(face_key(&quad), name);
    }

    let n_cells = tets.len() + hexes.len();
    let mut cell_node_offsets = Vec::with_capacity(n_cells + 1);
    let mut cell_nodes = Vec::with_capacity(tets.len() * 4 + hexes.len() * 8);
    let mut cell_kinds = Vec::with_capacity(n_cells);
    cell_node_offsets.push(0);

    let mut face_map: HashMap<[usize; 4], (Vec<usize>, usize, Option<usize>)> = HashMap::new();
    let mut register_face = |cell_idx: usize, verts: Vec<usize>| {
        let key = face_key(&verts);
        if let Some(entry) = face_map.get_mut(&key) {
            entry.2 = Some(cell_idx);
        } else {
            face_map.insert(key, (verts, cell_idx, None));
        }
    };

    for h in hexes {
        let cell_idx = cell_kinds.len();
        cell_kinds.push(CellKind::Hexahedron);
        cell_nodes.extend_from_slice(&h);
        cell_node_offsets.push(cell_nodes.len());

        register_face(cell_idx, vec![h[0], h[3], h[2], h[1]]);
        register_face(cell_idx, vec![h[4], h[5], h[6], h[7]]);
        register_face(cell_idx, vec![h[0], h[1], h[5], h[4]]);
        register_face(cell_idx, vec![h[1], h[2], h[6], h[5]]);
        register_face(cell_idx, vec![h[2], h[3], h[7], h[6]]);
        register_face(cell_idx, vec![h[3], h[0], h[4], h[7]]);
    }

    for mut t in tets {
        let p0 = [nodes_x[t[0]], nodes_y[t[0]], nodes_z[t[0]]];
        let p1 = [nodes_x[t[1]], nodes_y[t[1]], nodes_z[t[1]]];
        let p2 = [nodes_x[t[2]], nodes_y[t[2]], nodes_z[t[2]]];
        let p3 = [nodes_x[t[3]], nodes_y[t[3]], nodes_z[t[3]]];
        if dot(cross(sub(p1, p0), sub(p2, p0)), sub(p3, p0)) < 0.0 {
            t.swap(1, 2);
        }
        let cell_idx = cell_kinds.len();
        cell_kinds.push(CellKind::Tetra);
        cell_nodes.extend_from_slice(&t);
        cell_node_offsets.push(cell_nodes.len());

        register_face(cell_idx, vec![t[0], t[2], t[1]]);
        register_face(cell_idx, vec![t[0], t[1], t[3]]);
        register_face(cell_idx, vec![t[1], t[2], t[3]]);
        register_face(cell_idx, vec![t[2], t[0], t[3]]);
    }

    assemble_from_face_map(
        nodes_x,
        nodes_y,
        nodes_z,
        n_cells,
        cell_node_offsets,
        cell_nodes,
        cell_kinds,
        face_map,
        boundary_names,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_from_face_map(
    nodes_x: Vec<f64>,
    nodes_y: Vec<f64>,
    nodes_z: Vec<f64>,
    n_cells: usize,
    cell_node_offsets: Vec<usize>,
    cell_nodes: Vec<usize>,
    cell_kinds: Vec<CellKind>,
    face_map: HashMap<[usize; 4], (Vec<usize>, usize, Option<usize>)>,
    boundary_names: HashMap<[usize; 4], String>,
) -> Result<Mesh, CoreError> {
    let mut internal: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    let mut grouped_boundary: BTreeMap<String, Vec<(usize, Vec<usize>)>> = BTreeMap::new();

    for (key, (verts, c0, opt_c1)) in face_map {
        if let Some(c1) = opt_c1 {
            let (p, n) = if c0 < c1 { (c0, c1) } else { (c1, c0) };
            internal.push((p, n, verts));
        } else {
            let pname = boundary_names
                .get(&key)
                .cloned()
                .unwrap_or_else(|| "default_boundary".to_owned());
            grouped_boundary.entry(pname).or_default().push((c0, verts));
        }
    }

    internal.sort_by_key(|(p, n, _)| (*p, *n));
    let n_internal_faces = internal.len();
    let n_boundary_faces: usize = grouped_boundary.values().map(Vec::len).sum();
    let n_faces = n_internal_faces + n_boundary_faces;

    let mut face_node_offsets = Vec::with_capacity(n_faces + 1);
    let mut face_nodes = Vec::with_capacity(n_faces * 4);
    let mut owner = Vec::with_capacity(n_faces);
    let mut neighbor = Vec::with_capacity(n_internal_faces);
    face_node_offsets.push(0);

    for (p, n, verts) in internal {
        owner.push(p);
        neighbor.push(n);
        face_nodes.extend_from_slice(&verts);
        face_node_offsets.push(face_nodes.len());
    }

    let mut patches = Vec::with_capacity(grouped_boundary.len());
    for (pname, entries) in grouped_boundary {
        let start = owner.len();
        for (p, verts) in entries {
            owner.push(p);
            face_nodes.extend_from_slice(&verts);
            face_node_offsets.push(face_nodes.len());
        }
        patches.push(BoundaryPatch {
            name: pname,
            start,
            end: owner.len(),
        });
    }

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

fn polygon_signed_area2(xs: &[f64], ys: &[f64], verts: &[usize]) -> f64 {
    let mut s = 0.0_f64;
    let k = verts.len();
    for i in 0..k {
        let a = verts[i];
        let b = verts[(i + 1) % k];
        s += xs[a] * ys[b] - xs[b] * ys[a];
    }
    s
}

fn split_sections(content: &str) -> Result<HashMap<String, Vec<&str>>, CoreError> {
    let mut map: HashMap<String, Vec<&str>> = HashMap::new();
    let mut current: Option<String> = None;
    let mut buf: Vec<&str> = Vec::new();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(name) = line.strip_prefix('$') {
            if let Some(end_name) = name.strip_prefix("End") {
                if current.as_deref() == Some(end_name) {
                    map.insert(end_name.to_owned(), std::mem::take(&mut buf));
                    current = None;
                } else {
                    return Err(CoreError::Validation(format!(
                        "mismatched Gmsh section end '$End{end_name}'"
                    )));
                }
            } else {
                current = Some(name.to_owned());
                buf.clear();
            }
        } else if current.is_some() {
            buf.push(line);
        }
    }

    if let Some(open) = current {
        return Err(CoreError::Validation(format!(
            "unclosed Gmsh section '${open}'"
        )));
    }
    Ok(map)
}

fn next_parse<'a, T, I>(iter: &mut I, label: &str) -> Result<T, CoreError>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
    I: Iterator<Item = &'a str>,
{
    let tok = iter
        .next()
        .ok_or_else(|| CoreError::Validation(format!("unexpected EOF while reading {label}")))?;
    tok.parse::<T>()
        .map_err(|e| CoreError::Validation(format!("failed to parse {label} from '{tok}': {e}")))
}

fn skip_n<'a, I>(iter: &mut I, count: usize) -> Result<(), CoreError>
where
    I: Iterator<Item = &'a str>,
{
    for _ in 0..count {
        if iter.next().is_none() {
            return Err(CoreError::Validation(
                "unexpected EOF while skipping Gmsh tokens".to_owned(),
            ));
        }
    }
    Ok(())
}

fn read_phys_tags<'a, I>(iter: &mut I, count: usize) -> Result<Option<i32>, CoreError>
where
    I: Iterator<Item = &'a str>,
{
    let mut first = None;
    for i in 0..count {
        let t: i32 = next_parse(iter, "physical tag")?;
        if i == 0 {
            first = Some(t);
        }
    }
    Ok(first)
}

fn map_node<'a, I>(iter: &mut I, tag_to_idx: &HashMap<usize, usize>) -> Result<usize, CoreError>
where
    I: Iterator<Item = &'a str>,
{
    let tag: usize = next_parse(iter, "element node tag")?;
    tag_to_idx
        .get(&tag)
        .copied()
        .ok_or_else(|| CoreError::Validation(format!("element references unknown node tag {tag}")))
}
