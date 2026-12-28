//! FROZEN Phase 1 (`V0.1`) mesh & I/O contract tests — do NOT weaken or delete assertions.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use ok_io::{write_vtu, CellField};
use ok_mesh::gmsh::parse_gmsh_v41_file;
use ok_mesh::{generate_box_3d, generate_rect_2d, MeshQualityStatus, MeshTopology};

fn channel_msh_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/meshes/channel_2d.msh")
}

fn tmp_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp")
}

#[test]
fn structured_2d_exact_topology_geometry_and_closure() {
    let (nx, ny, lx, ly) = (20_usize, 10_usize, 2.0_f64, 0.5_f64);
    let mesh = generate_rect_2d(nx, ny, lx, ly).expect("generate_rect_2d");
    mesh.verify_topology_invariants().expect("invariants");

    assert_eq!(mesh.cell_count(), nx * ny);
    assert_eq!(mesh.internal_face_count(), (nx - 1) * ny + nx * (ny - 1));
    assert_eq!(mesh.boundary_face_count(), 2 * (nx + ny) + 2 * nx * ny);
    assert_eq!(mesh.patches.len(), 5);

    let report = mesh.inspect_quality();
    let exact_vol = lx * ly * 1.0;
    assert!(
        (report.total_volume - exact_vol).abs() < 1e-12,
        "volume mismatch: {} vs {exact_vol}",
        report.total_volume
    );
    assert!(
        report.max_gauss_closure_error < 1e-12,
        "gauss closure error: {}",
        report.max_gauss_closure_error
    );
    assert!(
        report.max_non_orthogonality_deg < 1e-10,
        "non-orthogonality: {}",
        report.max_non_orthogonality_deg
    );
    assert!(
        report.max_skewness < 1e-10,
        "skewness: {}",
        report.max_skewness
    );
    assert!(report.min_s_dot_d > 0.0);
    assert_eq!(report.status, MeshQualityStatus::Pass);

    for &w in &mesh.weights {
        assert!(
            (w - 0.5).abs() < 1e-12,
            "uniform weight must be 0.5, got {w}"
        );
    }

    let csr = mesh.build_csr_pattern();
    assert_eq!(csr.n_rows, mesh.n_cells);
    assert_eq!(csr.nnz, mesh.n_cells + 2 * mesh.n_internal_faces);
    for c in 0..csr.n_rows {
        let s = csr.row_ptr[c];
        let e = csr.row_ptr[c + 1];
        for i in (s + 1)..e {
            assert!(csr.col_idx[i - 1] < csr.col_idx[i], "CSR row {c} unsorted");
        }
        assert_eq!(csr.col_idx[csr.diag_idx[c]], c);
    }
    for f in 0..mesh.n_internal_faces {
        assert_eq!(csr.col_idx[csr.upper_idx[f]], mesh.neighbor[f]);
        assert_eq!(csr.col_idx[csr.lower_idx[f]], mesh.owner[f]);
    }
}

#[test]
fn structured_3d_exact_topology_geometry_and_closure() {
    let (nx, ny, nz, lx, ly, lz) = (6_usize, 5_usize, 4_usize, 1.5_f64, 1.0_f64, 0.8_f64);
    let mesh = generate_box_3d(nx, ny, nz, lx, ly, lz).expect("generate_box_3d");
    mesh.verify_topology_invariants().expect("invariants");

    assert_eq!(mesh.cell_count(), nx * ny * nz);
    assert_eq!(
        mesh.internal_face_count(),
        (nx - 1) * ny * nz + nx * (ny - 1) * nz + nx * ny * (nz - 1)
    );
    assert_eq!(
        mesh.boundary_face_count(),
        2 * (nx * ny + nx * nz + ny * nz)
    );
    assert_eq!(mesh.patches.len(), 6);

    let report = mesh.inspect_quality();
    let exact_vol = lx * ly * lz;
    assert!(
        (report.total_volume - exact_vol).abs() < 1e-12,
        "3D volume mismatch: {} vs {exact_vol}",
        report.total_volume
    );
    assert!(
        report.max_gauss_closure_error < 1e-12,
        "3D gauss closure error: {}",
        report.max_gauss_closure_error
    );
    assert!(report.max_non_orthogonality_deg < 1e-10);
    assert!(report.max_skewness < 1e-10);
    assert!(report.min_s_dot_d > 0.0);
    assert_eq!(report.status, MeshQualityStatus::Pass);
}

#[test]
fn gmsh_v41_hybrid_channel_parses_with_physical_groups() {
    let path = channel_msh_path();
    let mesh = parse_gmsh_v41_file(&path).expect("parse channel_2d.msh");
    mesh.verify_topology_invariants().expect("invariants");

    assert_eq!(
        mesh.n_cells, 12,
        "4 quads + 8 triangles extruded = 12 cells"
    );
    assert_eq!(mesh.n_internal_faces, 14);
    assert_eq!(mesh.n_boundary_faces, 36);

    let mut patch_counts: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    for p in &mesh.patches {
        patch_counts.insert(p.name.as_str(), p.face_count());
    }
    assert_eq!(patch_counts.get("inlet"), Some(&2));
    assert_eq!(patch_counts.get("outlet"), Some(&2));
    assert_eq!(patch_counts.get("wall_bottom"), Some(&4));
    assert_eq!(patch_counts.get("wall_top"), Some(&4));
    assert_eq!(patch_counts.get("front_and_back"), Some(&24));

    let report = mesh.inspect_quality();
    assert!((report.total_volume - 0.2).abs() < 1e-12);
    assert!(report.min_cell_volume > 0.0);
    assert!(report.max_gauss_closure_error < 1e-12);
    assert!(report.min_s_dot_d > 0.0);
    assert_eq!(report.status, MeshQualityStatus::Pass);
}

#[test]
fn vtu_export_produces_valid_paraview_xml_and_cleans_up() {
    let mesh = generate_rect_2d(8, 4, 1.0, 0.2).expect("mesh");
    let ux: Vec<f64> = mesh
        .cell_centers_y
        .iter()
        .map(|y| {
            let eta = y / 0.2;
            4.0 * eta * (1.0 - eta)
        })
        .collect();
    let uy = vec![0.0_f64; mesh.n_cells];
    let uz = vec![0.0_f64; mesh.n_cells];

    let out_path = tmp_dir().join("test_out.vtu");
    let fields = [
        CellField::Scalar {
            name: "cell_volume",
            values: &mesh.cell_volumes,
        },
        CellField::Vector {
            name: "velocity",
            x: &ux,
            y: &uy,
            z: &uz,
        },
    ];
    write_vtu(&mesh, &fields, &out_path).expect("write_vtu");

    let xml = fs::read_to_string(&out_path).expect("read vtu");
    assert!(xml.contains("<VTKFile type=\"UnstructuredGrid\""));
    assert!(xml.contains("<UnstructuredGrid>"));
    assert!(xml.contains(&format!("NumberOfPoints=\"{}\"", mesh.n_nodes())));
    assert!(xml.contains(&format!("NumberOfCells=\"{}\"", mesh.n_cells)));
    assert!(xml.contains("Name=\"velocity\""));
    assert!(xml.contains("Name=\"cell_volume\""));
    assert!(xml.contains("</VTKFile>"));

    let _ = fs::remove_file(&out_path);
}

#[test]
fn cli_inspect_mesh_and_export_vtu_succeed() {
    let bin = env!("CARGO_BIN_EXE_ok-cfd");
    let msh = channel_msh_path();

    let inspect_out = Command::new(bin)
        .args(["inspect-mesh", msh.to_str().expect("utf8")])
        .output()
        .expect("run ok-cfd inspect-mesh");
    assert!(
        inspect_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&inspect_out.stdout);
    assert!(stdout.contains("n_cells: 12"));
    assert!(stdout.contains("status: PASS"));

    let out_vtu = tmp_dir().join("cli_test_poiseuille.vtu");
    let export_out = Command::new(bin)
        .args([
            "export-vtu",
            "--nx",
            "10",
            "--ny",
            "5",
            "--lx",
            "1.0",
            "--ly",
            "0.2",
            "--out",
            out_vtu.to_str().expect("utf8"),
        ])
        .output()
        .expect("run ok-cfd export-vtu");
    assert!(
        export_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&export_out.stderr)
    );
    let xml = fs::read_to_string(&out_vtu).expect("read cli vtu");
    assert!(xml.contains("NumberOfCells=\"50\""));
    assert!(xml.contains("Name=\"velocity\""));
    let _ = fs::remove_file(&out_vtu);
}

#[test]
fn benchmark_100k_cells_build_and_quality() {
    let t0 = Instant::now();
    let mesh = generate_rect_2d(400, 250, 4.0, 2.5).expect("100k mesh");
    let report = mesh.inspect_quality();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(mesh.n_cells, 100_000);
    assert!((report.total_volume - 10.0).abs() < 1e-10);
    assert!(report.max_gauss_closure_error < 1e-12);
    assert!(report.max_non_orthogonality_deg < 1e-10);
    assert!(report.max_skewness < 1e-10);
    assert_eq!(report.status, MeshQualityStatus::Pass);

    println!("benchmark_100k_cells elapsed_ms={elapsed_ms:.3}");
    if !cfg!(debug_assertions) {
        assert!(
            elapsed_ms < 3000.0,
            "release 100k mesh benchmark exceeded 3000 ms: {elapsed_ms:.3} ms"
        );
    }
}
