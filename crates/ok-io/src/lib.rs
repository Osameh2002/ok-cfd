//! Clean-Room ParaView XML UnstructuredGrid (`.vtu`), collection (`.pvd`), CSV, and offline
//! printable HTML report writers.

pub mod compare;
pub mod compression;
pub mod export;
pub mod gci_report;
pub mod okscript;
pub mod png_export;
pub mod profiles;
pub mod project;
pub mod sweep;

pub use compare::{
    compare_case_files, render_compare_html, write_compare_outputs, CompareReport, CompareRow,
    CompareSide,
};
pub use compression::{
    base64_encode, load_compressed_snapshot, save_compressed_snapshot,
    write_structured_grid_vtu_compressed, write_structured_grid_vtu_compressed_with_temp,
    write_vtu_binary_compressed, zlib_compress_fast, zlib_decompress, CompressionCodec,
};
pub use export::{
    forces_csv_path, profile_csv_path, render_offline_html_report,
    render_offline_html_report_with_xy, write_csv_with_profile, write_forces_csv,
    write_offline_html_report, write_offline_html_report_with_xy, HtmlReportData, ReportGciInfo,
    ReportLang, ResidualPoint,
};
pub use gci_report::{
    build_gci_auto_report, render_gci_auto_html, render_gci_convergence_svg,
    write_gci_auto_outputs, GciAutoPaths, GciAutoReport, GciGridLevel,
};
pub use okscript::{load_okscript_file, parse_okscript, ScriptCommandKind, ScriptStep};
pub use png_export::{
    adler32, crc32, encode_png_rgba, inspect_png_header, write_png_rgba, PngColormap, RasterCanvas,
};
pub use profiles::{
    extract_xy_profiles, select_centerline_and_wall, ProfileExtractContext, ProfileSelection,
    XyCurve, XyPlotKind,
};
pub use project::{
    load_okproj, save_okproj, OkProject, ProjectCaseSpec, ProjectFluid, ProjectPatchBc,
    ProjectResults, ProjectSolverSettings, ProjectXyCurve, OKPROJ_APP_TARGET,
    OKPROJ_SCHEMA_VERSION,
};
pub use sweep::{
    parse_sweep_values, render_sweep_html_report, write_sweep_csv, write_sweep_outputs,
    SweepCaseKind, SweepParamKind, SweepRow, SweepSpec,
};

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use ok_core::CoreError;
use ok_mesh::Mesh;

/// Cell-centered data array exported inside `<CellData>`.
#[derive(Debug, Clone, Copy)]
pub enum CellField<'a> {
    /// One `f64` scalar value per cell.
    Scalar {
        /// Field name displayed in ParaView.
        name: &'a str,
        /// Slice of length `mesh.n_cells`.
        values: &'a [f64],
    },
    /// Three-component SoA `f64` vector field per cell.
    Vector {
        /// Field name displayed in ParaView.
        name: &'a str,
        /// X component slice of length `mesh.n_cells`.
        x: &'a [f64],
        /// Y component slice of length `mesh.n_cells`.
        y: &'a [f64],
        /// Z component slice of length `mesh.n_cells`.
        z: &'a [f64],
    },
}

/// Write a [`Mesh`] and associated cell-centered fields to an ASCII ParaView `.vtu` file.
pub fn write_vtu(
    mesh: &Mesh,
    fields: &[CellField<'_>],
    output_path: &Path,
) -> Result<(), CoreError> {
    // Validate field lengths and finiteness before creating/truncating output file.
    for field in fields {
        match field {
            CellField::Scalar { name, values } => {
                if values.len() != mesh.n_cells {
                    return Err(CoreError::Validation(format!(
                        "scalar field '{name}' length {} != n_cells {}",
                        values.len(),
                        mesh.n_cells
                    )));
                }
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::Validation(format!(
                        "scalar field '{name}' contains non-finite values"
                    )));
                }
            }
            CellField::Vector { name, x, y, z } => {
                if x.len() != mesh.n_cells || y.len() != mesh.n_cells || z.len() != mesh.n_cells {
                    return Err(CoreError::Validation(format!(
                        "vector field '{name}' component lengths ({}, {}, {}) != n_cells {}",
                        x.len(),
                        y.len(),
                        z.len(),
                        mesh.n_cells
                    )));
                }
                if x.iter()
                    .chain(y.iter())
                    .chain(z.iter())
                    .any(|v| !v.is_finite())
                {
                    return Err(CoreError::Validation(format!(
                        "vector field '{name}' contains non-finite values"
                    )));
                }
            }
        }
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let file = File::create(output_path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);

    writeln!(w, r#"<?xml version="1.0"?>"#)?;
    writeln!(
        w,
        r#"<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">"#
    )?;
    writeln!(w, "  <UnstructuredGrid>")?;
    writeln!(
        w,
        r#"    <Piece NumberOfPoints="{}" NumberOfCells="{}">"#,
        mesh.n_nodes(),
        mesh.n_cells
    )?;

    // Points
    writeln!(w, "      <Points>")?;
    writeln!(
        w,
        r#"        <DataArray type="Float64" NumberOfComponents="3" format="ascii">"#
    )?;
    for i in 0..mesh.n_nodes() {
        writeln!(
            w,
            "          {:.15e} {:.15e} {:.15e}",
            mesh.nodes_x[i], mesh.nodes_y[i], mesh.nodes_z[i]
        )?;
    }
    writeln!(w, "        </DataArray>")?;
    writeln!(w, "      </Points>")?;

    // Cells
    writeln!(w, "      <Cells>")?;
    writeln!(
        w,
        r#"        <DataArray type="Int64" Name="connectivity" format="ascii">"#
    )?;
    for c in 0..mesh.n_cells {
        let nodes = mesh.cell_node_ids(c);
        write!(w, "         ")?;
        for &nid in nodes {
            write!(w, " {nid}")?;
        }
        writeln!(w)?;
    }
    writeln!(w, "        </DataArray>")?;

    writeln!(
        w,
        r#"        <DataArray type="Int64" Name="offsets" format="ascii">"#
    )?;
    for c in 0..mesh.n_cells {
        writeln!(w, "          {}", mesh.cell_node_offsets[c + 1])?;
    }
    writeln!(w, "        </DataArray>")?;

    writeln!(
        w,
        r#"        <DataArray type="UInt8" Name="types" format="ascii">"#
    )?;
    for &kind in &mesh.cell_kinds {
        writeln!(w, "          {}", kind.vtk_type())?;
    }
    writeln!(w, "        </DataArray>")?;
    writeln!(w, "      </Cells>")?;

    // CellData
    writeln!(w, "      <CellData>")?;
    for field in fields {
        match field {
            CellField::Scalar { name, values } => {
                let esc = xml_escape(name);
                writeln!(
                    w,
                    r#"        <DataArray type="Float64" Name="{esc}" format="ascii">"#
                )?;
                for &v in *values {
                    writeln!(w, "          {v:.15e}")?;
                }
                writeln!(w, "        </DataArray>")?;
            }
            CellField::Vector { name, x, y, z } => {
                let esc = xml_escape(name);
                writeln!(
                    w,
                    r#"        <DataArray type="Float64" Name="{esc}" NumberOfComponents="3" format="ascii">"#
                )?;
                for i in 0..mesh.n_cells {
                    writeln!(w, "          {:.15e} {:.15e} {:.15e}", x[i], y[i], z[i])?;
                }
                writeln!(w, "        </DataArray>")?;
            }
        }
    }
    writeln!(w, "      </CellData>")?;

    writeln!(w, "    </Piece>")?;
    writeln!(w, "  </UnstructuredGrid>")?;
    writeln!(w, "</VTKFile>")?;
    w.flush()?;
    Ok(())
}

fn xml_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Write a ParaView Collection (`.pvd`) file linking a time series of `.vtu` snapshots.
///
/// Each entry is `(time_seconds, relative_or_absolute_vtu_path)`.
pub fn write_pvd(entries: &[(f64, &str)], output_path: &Path) -> Result<(), CoreError> {
    if entries.is_empty() {
        return Err(CoreError::Validation(
            "PVD collection requires at least one dataset entry".to_owned(),
        ));
    }
    for (idx, &(t, file)) in entries.iter().enumerate() {
        if !t.is_finite() {
            return Err(CoreError::Validation(format!(
                "PVD entry {idx} has non-finite timestamp {t}"
            )));
        }
        if file.trim().is_empty() {
            return Err(CoreError::Validation(format!(
                "PVD entry {idx} has empty file path"
            )));
        }
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let file = File::create(output_path)?;
    let mut w = BufWriter::new(file);
    writeln!(w, r#"<?xml version="1.0"?>"#)?;
    writeln!(
        w,
        r#"<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">"#
    )?;
    writeln!(w, "  <Collection>")?;
    for &(t, vtu_ref) in entries {
        let esc = xml_escape(vtu_ref);
        writeln!(
            w,
            r#"    <DataSet timestep="{t:.12e}" group="" part="0" file="{esc}"/>"#
        )?;
    }
    writeln!(w, "  </Collection>")?;
    writeln!(w, "</VTKFile>")?;
    w.flush()?;
    Ok(())
}
