//! Live NASA TMR Raw Experimental / Benchmark Data Overlay for `XY & Polar Plots`.
//!
//! Reads ONLY locked raw primary data files from `validation/datasets/raw/`:
//! - `cf.exp.dat` (Driver & Seegmiller BFS skin friction `Cf(x/H)`)
//! - `cp.expnew.dat` (Driver & Seegmiller BFS wall pressure `Cp(x/H)`)
//! - `FlatPlate__SST__flatplate_u+y+_sstv.dat` (NASA TMR 2DZP `u+(log10 y+)`)
//!
//! Zero fabricated points — returns `None` if raw files are absent.

use std::path::{Path, PathBuf};

/// Locked NASA TMR raw dataset available for live XY plot overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TmrOverlayKind {
    #[default]
    None,
    BfsCfExp,
    BfsCpExp,
    FlatPlateUPlus,
}

impl TmrOverlayKind {
    pub const ALL: [Self; 4] = [
        Self::None,
        Self::BfsCfExp,
        Self::BfsCpExp,
        Self::FlatPlateUPlus,
    ];

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::None => "Off",
            Self::BfsCfExp => "BFS Cf (NASA TMR Raw)",
            Self::BfsCpExp => "BFS Cp (NASA TMR Raw)",
            Self::FlatPlateUPlus => "FlatPlate u+(y+) (NASA TMR Raw)",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::None => "خاموش",
            Self::BfsCfExp => "Cf پله (داده خام NASA TMR)",
            Self::BfsCpExp => "Cp پله (داده خام NASA TMR)",
            Self::FlatPlateUPlus => "u+(y+) صفحه تخت (NASA TMR)",
        }
    }
}

/// Parsed raw experimental / code-to-code reference series for live chart overlay.
#[derive(Debug, Clone, PartialEq)]
pub struct TmrOverlaySeries {
    pub kind: TmrOverlayKind,
    pub label: String,
    pub source_file: String,
    pub points: Vec<[f64; 2]>,
}

/// Resolve `validation/datasets/raw/<filename>` from cwd, exe dir, or repo parent dirs.
#[must_use]
pub fn locate_tmr_raw_file(filename: &str) -> Option<PathBuf> {
    let rel = Path::new("validation")
        .join("datasets")
        .join("raw")
        .join(filename);
    if rel.is_file() {
        return Some(rel);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().take(8) {
            let cand = anc.join(&rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors().take(4) {
            let cand = anc.join(&rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Parse two whitespace-separated numeric columns `(col_x, col_y)` skipping comment/header lines.
fn parse_numeric_pairs(raw: &str, col_x: usize, col_y: usize) -> Vec<[f64; 2]> {
    let mut pts = Vec::new();
    for line in raw.lines() {
        let s = line.trim();
        let upper = s.to_ascii_uppercase();
        if s.is_empty()
            || s.starts_with('#')
            || upper.starts_with("TITLE")
            || upper.starts_with("VARIABLES")
            || upper.starts_with("ZONE")
            || s.starts_with('"')
        {
            continue;
        }
        let cols: Vec<&str> = s.split_whitespace().collect();
        if cols.len() <= col_x.max(col_y) {
            continue;
        }
        if let (Ok(x), Ok(y)) = (cols[col_x].parse::<f64>(), cols[col_y].parse::<f64>()) {
            if x.is_finite() && y.is_finite() {
                pts.push([x, y]);
            }
        }
    }
    pts
}

/// Load a locked NASA TMR raw dataset for live overlay on `XY & Polar Plots`.
#[must_use]
pub fn load_tmr_overlay_dataset(kind: TmrOverlayKind) -> Option<TmrOverlaySeries> {
    let (candidates, label, cx, cy): (&[&str], &str, usize, usize) = match kind {
        TmrOverlayKind::None => return None,
        TmrOverlayKind::BfsCfExp => (
            &["Backstep_validation__cf.exp.dat", "cf.exp.dat"],
            "NASA TMR Raw Data — Driver & Seegmiller Cf(x/H)",
            0,
            1,
        ),
        TmrOverlayKind::BfsCpExp => (
            &["Backstep_validation__cp.expnew.dat", "cp.expnew.dat"],
            "NASA TMR Raw Data — Driver & Seegmiller Cp(x/H)",
            0,
            1,
        ),
        TmrOverlayKind::FlatPlateUPlus => (
            &["FlatPlate__SST__flatplate_u+y+_sstv.dat"],
            "NASA TMR Raw Data — 2DZP SST u+(log10 y+)",
            0,
            1,
        ),
    };
    let (fname, path) = candidates
        .iter()
        .find_map(|&f| locate_tmr_raw_file(f).map(|p| (f, p)))?;
    let raw = std::fs::read_to_string(&path).ok()?;
    let points = parse_numeric_pairs(&raw, cx, cy);
    if points.is_empty() {
        return None;
    }
    Some(TmrOverlaySeries {
        kind,
        label: label.to_owned(),
        source_file: fname.to_owned(),
        points,
    })
}
