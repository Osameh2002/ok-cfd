//! Clean-Room **GPU-Native Lattice Boltzmann Method (`D3Q19`, `Esoteric-Pull`, `FP16S`, `TRT`,
//! optional `Smagorinsky` LES)** resident on `wgpu / WGSL` with zero per-step PCIe copies,
//! bounding-box obstacle updates, and an identical CPU fallback.
//!
//! ## Architecture Highlights
//! - **Lattice:** `D3Q19` with opposite-pair ordering `(1,2), (3,4), ..., (17,18)` (`c_{2k} = -c_{2k-1}`).
//! - **Single-Buffer `Esoteric-Pull` + `FP16S` (`pack2x16float`):**
//!   Shifted distributions `g_q = f_q - w_q` are stored in IEEE-754 half-precision (`f16`) via core
//!   WGSL `pack2x16float` / `unpack2x16float` (no optional `shader-f16` extension required), packing
//!   two X-adjacent cells `(2g, 2g+1)` per `u32` in SoA plane order (`38 B/cell` single buffer!).
//!   Each timestep executes two race-free checkerboard sub-passes (`even g` then `odd g`) inside
//!   one GPU command encoder; all collision arithmetic runs in `f32`.
//! - **Total Resident VRAM Footprint:**
//!   `38 B/cell` (`f_buf` FP16S single-buffer) + `1 B/cell` (packed `flags_buf`) + `16 B/cell`
//!   (`macro_buf` `rho, ux, uy, uz`) = **`55.0 B/cell`** (plus tiny `< 64 KiB` uniforms & force log).
//! - **Collision:** Two-Relaxation-Time (`TRT`, magic parameter `Lambda = 1/4`) for low-viscosity
//!   stability, plus optional local Smagorinsky subgrid eddy viscosity (`C_s = 0.173`).
//! - **Obstacles & Forces:** Incremental `ObstacleBBox` flag + equilibrium refresh avoids full-domain
//!   re-voxelization; GPU-side obstacle bounding-box Momentum Exchange Algorithm (MEA) records
//!   `Fx(t), Fy(t)` into a GPU ring buffer with zero mid-run PCIe readbacks.
//! - **Honest Scope:** Best suited for weakly compressible (`Ma < 0.2`) transient/vortex/3D cavity
//!   flows; wall-resolved `y+ < 1` boundary layers, supersonic shocks, and CHT remain in `FVM`.

use std::time::Instant;

/// Cell flag: fluid interior.
pub const FLAG_FLUID: u8 = 0;
/// Cell flag: stationary no-slip solid wall (full-way bounce-back).
pub const FLAG_WALL: u8 = 1;
/// Cell flag: moving lid wall (`y = ny - 1`) with Ladd momentum exchange `(u_lid, 0, 0)`.
pub const FLAG_LID: u8 = 2;
/// Cell flag: velocity inlet (`x = 0`, zero-gradient density + prescribed `(u_in, 0, 0)`).
pub const FLAG_INLET: u8 = 3;
/// Cell flag: pressure outlet (`x = nx - 1`, `rho = 1.0` + local velocity).
pub const FLAG_OUTLET: u8 = 4;
/// Cell flag: stationary solid obstacle whose hydrodynamic force `(Fx, Fy, Fz)` is integrated via MEA.
pub const FLAG_OBSTACLE: u8 = 5;

/// Canonical D3Q19 discrete velocity vectors `c_q = (cx, cy, cz)`.
/// Opposite pairs are strictly `(2k-1, 2k)` for `k = 1..=9`.
pub const D3Q19_C: [[i32; 3]; 19] = [
    [0, 0, 0],   // 0
    [1, 0, 0],   // 1  (+x)
    [-1, 0, 0],  // 2  (-x)
    [0, 1, 0],   // 3  (+y)
    [0, -1, 0],  // 4  (-y)
    [0, 0, 1],   // 5  (+z)
    [0, 0, -1],  // 6  (-z)
    [1, 1, 0],   // 7  (+x+y)
    [-1, -1, 0], // 8  (-x-y)
    [1, -1, 0],  // 9  (+x-y)
    [-1, 1, 0],  // 10 (-x+y)
    [1, 0, 1],   // 11 (+x+z)
    [-1, 0, -1], // 12 (-x-z)
    [1, 0, -1],  // 13 (+x-z)
    [-1, 0, 1],  // 14 (-x+z)
    [0, 1, 1],   // 15 (+y+z)
    [0, -1, -1], // 16 (-y-z)
    [0, 1, -1],  // 17 (+y-z)
    [0, -1, 1],  // 18 (-y+z)
];

/// Canonical D3Q19 lattice weights `w_q`.
pub const D3Q19_W: [f32; 19] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

/// Built-in LBM validation / benchmark presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbmPreset {
    /// 3D Lid-Driven Cavity (`N x N x N`, moving top lid `y = ny - 1`, no-slip on other 5 walls).
    Cavity3D,
    /// Cross-flow past a circular cylinder (`Re = 100`, Karman vortex street `Cd` & `St`).
    Cylinder,
    /// 3D Differentially Heated Cavity (`De Vahl Davis 3D`, `D3Q19 + D3Q7` Boussinesq, `Pr = 0.71`).
    DeVahlDavis3D,
}

impl LbmPreset {
    /// Parse CLI preset name (`"cavity3d"`, `"cylinder"`, or `"dvd3d"`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cavity3d" | "cavity-3d" | "cavity" => Ok(Self::Cavity3D),
            "cylinder" | "cylinder2d" | "cylinder-2d" | "cylinder3d" => Ok(Self::Cylinder),
            "dvd3d" | "de-vahl-davis-3d" | "devahldavis3d" | "dvd" => Ok(Self::DeVahlDavis3D),
            other => Err(format!(
                "invalid LBM preset '{other}' (expected 'cavity3d', 'cylinder', or 'dvd3d')"
            )),
        }
    }

    /// Canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cavity3D => "cavity3d",
            Self::Cylinder => "cylinder",
            Self::DeVahlDavis3D => "dvd3d",
        }
    }
}

/// Axis-aligned integer voxel bounding box `[x0..x1) x [y0..y1) x [z0..z1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ObstacleBBox {
    pub x0: usize,
    pub y0: usize,
    pub z0: usize,
    pub x1: usize,
    pub y1: usize,
    pub z1: usize,
}

impl ObstacleBBox {
    /// Construct a clamped bounding box inside `(nx, ny, nz)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        x0: usize,
        y0: usize,
        z0: usize,
        x1: usize,
        y1: usize,
        z1: usize,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        Self {
            x0: x0.min(nx),
            y0: y0.min(ny),
            z0: z0.min(nz),
            x1: x1.min(nx),
            y1: y1.min(ny),
            z1: z1.min(nz),
        }
    }

    /// Total voxels inside this bounding box.
    #[must_use]
    pub const fn volume(&self) -> usize {
        self.x1.saturating_sub(self.x0)
            * self.y1.saturating_sub(self.y0)
            * self.z1.saturating_sub(self.z0)
    }

    /// Bounding union of two boxes (ignoring empty boxes).
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if self.volume() == 0 {
            return other;
        }
        if other.volume() == 0 {
            return self;
        }
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            z0: self.z0.min(other.z0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
            z1: self.z1.max(other.z1),
        }
    }
}

/// Configuration for a `D3Q19` LBM simulation.
#[derive(Debug, Clone)]
pub struct LbmConfig {
    /// Preset geometry & boundary setup.
    pub preset: LbmPreset,
    /// Grid resolution along X (automatically rounded up to multiple of 4, `>= 8`).
    pub nx: usize,
    /// Grid resolution along Y (`>= 8`).
    pub ny: usize,
    /// Grid resolution along Z (`>= 1`; `1` gives exact periodic 2D inside D3Q19).
    pub nz: usize,
    /// Reynolds number (`Re = U_char * L_char / nu`).
    pub reynolds: f64,
    /// Characteristic lattice velocity `U_char` (`<= 0.12` recommended for `Ma < 0.21`).
    pub u_char: f32,
    /// Number of LBM collision-streaming timesteps to execute.
    pub steps: usize,
    /// Enable local Smagorinsky LES model (`C_s = 0.173`).
    pub smagorinsky: bool,
    /// Smagorinsky constant (default `0.173`).
    pub smagorinsky_cs: f32,
    /// Force GPU or CPU execution (`false` = try GPU first, fall back cleanly to CPU).
    pub force_cpu: bool,
    /// Cylinder diameter in lattice cells (used for `LbmPreset::Cylinder`).
    pub cyl_diameter: f32,
    /// Cylinder center `(cx, cy)` in lattice coordinates (used for `LbmPreset::Cylinder`).
    pub cyl_center: [f32; 2],
    /// Force sampling interval in steps for `LbmPreset::Cylinder` (`0` = auto).
    pub force_sample_stride: usize,
    /// Timesteps batched per GPU `queue.submit` to stay far below Windows TDR timeout.
    pub chunk_steps: usize,
    /// Rayleigh number for `LbmPreset::DeVahlDavis3D` (`Ra = g*beta*dT*L^3 / (nu*alpha)`).
    pub rayleigh: f64,
    /// Prandtl number for `LbmPreset::DeVahlDavis3D` (default `0.71` for air).
    pub prandtl: f64,
}

impl LbmConfig {
    /// Construct a canonical `3D Lid-Driven Cavity` configuration (`n x n x n`, `Re = 100` or `400`).
    #[must_use]
    pub fn cavity_3d(n: usize, reynolds: f64, steps: usize) -> Self {
        let n_aligned = n.max(8).div_ceil(4) * 4;
        // Keep Ma = u_lid * sqrt(3) <= 0.17 and tau >= 0.525 for high accuracy & TRT stability.
        let u_char = if reynolds >= 300.0 {
            0.08_f32
        } else {
            0.06_f32
        };
        Self {
            preset: LbmPreset::Cavity3D,
            nx: n_aligned,
            ny: n_aligned,
            nz: n_aligned,
            reynolds,
            u_char,
            steps: steps.max(1),
            smagorinsky: false,
            smagorinsky_cs: 0.173,
            force_cpu: false,
            cyl_diameter: 0.0,
            cyl_center: [0.0, 0.0],
            force_sample_stride: 0,
            chunk_steps: if n_aligned >= 128 { 16 } else { 64 },
            rayleigh: 0.0,
            prandtl: 0.71,
        }
    }

    /// Construct a classic `Re = 100` circular cylinder cross-flow configuration (`Cd`, `St`).
    ///
    /// Uses low blockage (`H = 20 D`, `L = 32 D`, `B = 5%`) with periodic Y boundaries and a tiny
    /// `0.5`-cell vertical offset to trigger natural Karman vortex shedding while matching
    /// unconfined 2D cylinder reference values (`Cd ~ 1.32-1.38`, `St ~ 0.16-0.17`).
    #[must_use]
    pub fn cylinder(n: usize, reynolds: f64, steps: usize) -> Self {
        let d = if n >= 100 {
            20.0_f32
        } else if n >= 48 {
            16.0_f32
        } else {
            12.0_f32
        };
        let nx = ((d * 32.0).round() as usize).max(192).div_ceil(4) * 4;
        let ny = ((d * 20.0).round() as usize).max(120).div_ceil(4) * 4;
        let nz = 1_usize; // Exact 2D periodic slice inside D3Q19
        let cx = d * 6.0;
        let cy = 0.5 * ny as f32 + 0.5;
        let u_char = 0.075_f32;
        Self {
            preset: LbmPreset::Cylinder,
            nx,
            ny,
            nz,
            reynolds,
            u_char,
            steps: steps.max(1),
            smagorinsky: false,
            smagorinsky_cs: 0.173,
            force_cpu: false,
            cyl_diameter: d,
            cyl_center: [cx, cy],
            force_sample_stride: 20,
            chunk_steps: 64,
            rayleigh: 0.0,
            prandtl: 0.71,
        }
    }

    /// Construct a 3D Differentially Heated Cavity (`De Vahl Davis 3D`, `D3Q19 + D3Q7` Boussinesq)
    /// configuration (`n x n x n`, `Pr = 0.71`, e.g. `Ra = 1e4` or `1e5`).
    ///
    /// `u_char` stores the free-fall velocity scale `U_b = sqrt(g * beta * dT * L)`; physical peak
    /// velocity in a cubic cavity is `~0.22 * U_b` (~`0.05-0.07`, `Ma ~ 0.10`, strictly incompressible),
    /// allowing `4,000-6,000` steps on `64^3` to reach converged thermal steady state cleanly.
    #[must_use]
    pub fn dvd_3d(n: usize, rayleigh: f64, steps: usize) -> Self {
        let n_aligned = n.max(12).div_ceil(4) * 4;
        let u_b = if rayleigh >= 5.0e4 {
            0.30_f32
        } else {
            0.22_f32
        };
        Self {
            preset: LbmPreset::DeVahlDavis3D,
            nx: n_aligned,
            ny: n_aligned,
            nz: n_aligned,
            reynolds: rayleigh.max(100.0),
            u_char: u_b,
            steps: steps.max(1),
            smagorinsky: false,
            smagorinsky_cs: 0.173,
            force_cpu: false,
            cyl_diameter: 0.0,
            cyl_center: [0.0, 0.0],
            force_sample_stride: 0,
            chunk_steps: if n_aligned >= 128 { 16 } else { 64 },
            rayleigh: rayleigh.max(100.0),
            prandtl: 0.71,
        }
    }

    /// Lattice kinematic viscosity `nu = U_char * L_char / Re` (or Boussinesq `nu` for `dvd3d`).
    #[must_use]
    pub fn lattice_nu(&self) -> f32 {
        if self.preset == LbmPreset::DeVahlDavis3D {
            return crate::lbm_thermal::compute_thermal_params(self).nu;
        }
        let l_char = match self.preset {
            LbmPreset::Cavity3D => (self.ny.saturating_sub(2)).max(2) as f64,
            LbmPreset::Cylinder => f64::from(self.cyl_diameter.max(4.0)),
            LbmPreset::DeVahlDavis3D => (self.nx.saturating_sub(2)).max(2) as f64,
        };
        ((f64::from(self.u_char) * l_char) / self.reynolds.max(1.0)) as f32
    }

    /// Relaxation time `tau = 3 * nu + 0.5`.
    #[must_use]
    pub fn tau(&self) -> f32 {
        3.0 * self.lattice_nu() + 0.5
    }

    /// Total lattice cells `nx * ny * nz`.
    #[must_use]
    pub const fn n_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Validate dimensions and stability parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.nx < 8 || !self.nx.is_multiple_of(4) {
            return Err(format!(
                "LBM nx must be a multiple of 4 and >= 8, got {}",
                self.nx
            ));
        }
        if self.ny < 8 || self.nz == 0 {
            return Err(format!(
                "LBM invalid grid {}x{}x{}",
                self.nx, self.ny, self.nz
            ));
        }
        if !self.reynolds.is_finite() || self.reynolds <= 0.0 {
            return Err(format!("LBM Reynolds must be > 0, got {}", self.reynolds));
        }
        let max_u_char = if self.preset == LbmPreset::DeVahlDavis3D {
            0.40
        } else {
            0.25
        };
        if !self.u_char.is_finite() || self.u_char <= 0.0 || self.u_char >= max_u_char {
            return Err(format!(
                "LBM lattice velocity u_char must be in (0, {max_u_char}), got {}",
                self.u_char
            ));
        }
        if self.tau() <= 0.502 {
            return Err(format!(
                "LBM tau={:.5} too close to 0.5 (increase grid N, reduce Re, or lower u_char)",
                self.tau()
            ));
        }
        Ok(())
    }
}

/// Time-series hydrodynamic force sample recorded directly on GPU via MEA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbmForceSample {
    pub step: usize,
    pub fx: f64,
    pub fy: f64,
    pub cd: f64,
    pub cl: f64,
}

/// Extracted vortex-shedding and drag metrics for `LbmPreset::Cylinder`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbmCylinderMetrics {
    pub cd_mean: f64,
    pub cd_amp: f64,
    pub cl_mean: f64,
    pub cl_rms: f64,
    pub cl_amp: f64,
    pub strouhal: f64,
    pub shedding_period_steps: f64,
    pub shedding_cycles: usize,
}

/// Centerline velocity profile diagnostics for `LbmPreset::Cavity3D` (mid-plane `z = nz / 2`).
#[derive(Debug, Clone)]
pub struct LbmCavity3dMetrics {
    /// Normalized vertical centerline `u(y) / U_lid` at `(x = L/2, z = L/2)`.
    pub u_of_y: Vec<[f64; 2]>,
    /// Normalized horizontal centerline `v(x) / U_lid` at `(y = L/2, z = L/2)`.
    pub v_of_x: Vec<[f64; 2]>,
    /// Minimum normalized `u / U_lid` along vertical centerline.
    pub u_center_min: f64,
    /// Minimum normalized `v / U_lid` along horizontal centerline.
    pub v_center_min: f64,
    /// Maximum normalized `v / U_lid` along horizontal centerline.
    pub v_center_max: f64,
}

/// Complete telemetry & final-snapshot result from a `D3Q19` LBM run.
#[derive(Debug, Clone)]
pub struct LbmRunReport {
    /// Honest backend string (`wgpu-Vulkan (Quadro P600) ...` or `cpu-rayon-fallback`).
    pub backend: String,
    /// `true` if executed on GPU via `wgpu/WGSL`.
    pub used_gpu: bool,
    /// Exact storage architecture (`Single-Buffer Esoteric-Pull FP16S (pack2x16float)`).
    pub storage_scheme: String,
    /// Preset name.
    pub preset: LbmPreset,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub n_cells: usize,
    pub n_fluid_cells: usize,
    pub reynolds: f64,
    pub u_char: f32,
    pub tau: f32,
    pub smagorinsky: bool,
    pub steps: usize,
    /// Pure simulation stepping wall-clock time (`ms`, excluding one-time init & final VTU disk I/O).
    pub compute_ms: f64,
    /// Total end-to-end wall-clock time including init and single final readback (`ms`).
    pub total_ms: f64,
    /// Measured Million Lattice Updates Per Second (`n_cells * steps / (compute_ms * 1e3)`).
    pub mlups_per_s: f64,
    /// Nominal effective memory bandwidth (`GB/s`) assuming `76 B/cell` FP16S Esoteric-Pull (`38 B R + 38 B W`).
    pub effective_gb_per_s: f64,
    /// Actual hardware `u32` bus bandwidth (`GB/s`) accounting for `97 B/cell` (`5` split X-planes + `1 B` flags).
    pub hardware_gb_per_s: f64,
    /// Total allocated GPU VRAM (or CPU buffer RAM on fallback) in bytes.
    pub vram_bytes: u64,
    /// Total VRAM in MiB.
    pub vram_mib: f64,
    /// Exact resident bytes per lattice cell (`vram_bytes / n_cells`).
    pub bytes_per_cell: f64,
    /// Relative fluid mass drift `|M_final - M_init| / M_init`.
    pub mass_drift: f64,
    /// Maximum velocity magnitude in lattice units (`max |u|`).
    pub max_u_mag: f64,
    /// Mid-plane `z = nz / 2` velocity magnitude slice (`nx * ny`, `f32`) for GUI/visualization.
    pub midplane_umag: Vec<f32>,
    /// Optional mid-plane `z = nz / 2` temperature slice (`nx * ny`, `f32`) for thermal `dvd3d`.
    pub midplane_temp: Option<Vec<f32>>,
    /// Optional 3D cavity centerline diagnostics.
    pub cavity_metrics: Option<LbmCavity3dMetrics>,
    /// Optional cylinder `Cd`/`Cl`/`St` metrics.
    pub cylinder_metrics: Option<LbmCylinderMetrics>,
    /// Optional 3D natural-convection thermal metrics (`Nu_hot`, `energy_drift`).
    pub thermal_metrics: Option<crate::lbm_thermal::LbmThermalMetrics>,
    /// Time-series MEA force samples (non-empty for `Cylinder`).
    pub force_samples: Vec<LbmForceSample>,
    /// Final snapshot density `rho` (`n_cells`), read back once at end of solve.
    pub rho: Vec<f32>,
    /// Final snapshot velocity `ux` (`n_cells`).
    pub ux: Vec<f32>,
    /// Final snapshot velocity `uy` (`n_cells`).
    pub uy: Vec<f32>,
    /// Final snapshot velocity `uz` (`n_cells`).
    pub uz: Vec<f32>,
    /// Optional final snapshot temperature `T` (`n_cells`) for thermal `dvd3d`.
    pub temperature: Option<Vec<f32>>,
    /// Final cell flags (`n_cells`, `FLAG_*`).
    pub flags: Vec<u8>,
}

/// Summary returned by an incremental bounding-box obstacle update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBoxUpdateReport {
    /// Dirty bounding box refreshed on GPU/CPU.
    pub dirty_bbox: ObstacleBBox,
    /// Number of voxels touched inside `dirty_bbox`.
    pub voxels_updated: usize,
    /// Total domain voxels (`nx * ny * nz`).
    pub total_voxels: usize,
    /// Percentage of domain updated (`100 * voxels_updated / total_voxels`).
    pub domain_fraction_pct: f64,
    /// Elapsed time for incremental update (`ms`).
    pub elapsed_ms: f64,
}

/// Build the initial cell-flag array and obstacle bounding box for a preset configuration.
pub fn build_preset_flags(cfg: &LbmConfig) -> (Vec<u8>, ObstacleBBox) {
    let n_cells = cfg.n_cells();
    let mut flags = vec![FLAG_FLUID; n_cells];
    let mut obs_bbox = ObstacleBBox::default();

    match cfg.preset {
        LbmPreset::Cavity3D => {
            for z in 0..cfg.nz {
                for y in 0..cfg.ny {
                    for x in 0..cfg.nx {
                        let idx = x + cfg.nx * (y + cfg.ny * z);
                        if y == cfg.ny - 1 && x > 0 && x + 1 < cfg.nx && z > 0 && z + 1 < cfg.nz {
                            flags[idx] = FLAG_LID;
                        } else if x == 0
                            || x + 1 == cfg.nx
                            || y == 0
                            || y + 1 == cfg.ny
                            || z == 0
                            || z + 1 == cfg.nz
                        {
                            flags[idx] = FLAG_WALL;
                        }
                    }
                }
            }
        }
        LbmPreset::Cylinder => {
            let r = 0.5 * cfg.cyl_diameter;
            let r2 = r * r;
            let cx = cfg.cyl_center[0];
            let cy = cfg.cyl_center[1];
            let mut x0 = cfg.nx;
            let mut y0 = cfg.ny;
            let mut x1 = 0_usize;
            let mut y1 = 0_usize;
            for z in 0..cfg.nz {
                for y in 0..cfg.ny {
                    for x in 0..cfg.nx {
                        let idx = x + cfg.nx * (y + cfg.ny * z);
                        if x == 0 {
                            flags[idx] = FLAG_INLET;
                        } else if x + 1 == cfg.nx {
                            flags[idx] = FLAG_OUTLET;
                        } else {
                            let dx = x as f32 - cx;
                            let dy = y as f32 - cy;
                            if dx * dx + dy * dy <= r2 {
                                flags[idx] = FLAG_OBSTACLE;
                                x0 = x0.min(x);
                                y0 = y0.min(y);
                                x1 = x1.max(x + 1);
                                y1 = y1.max(y + 1);
                            }
                        }
                    }
                }
            }
            if x0 < x1 && y0 < y1 {
                obs_bbox = ObstacleBBox::new(
                    x0.saturating_sub(1),
                    y0.saturating_sub(1),
                    0,
                    (x1 + 1).min(cfg.nx),
                    (y1 + 1).min(cfg.ny),
                    cfg.nz,
                    cfg.nx,
                    cfg.ny,
                    cfg.nz,
                );
            }
        }
        LbmPreset::DeVahlDavis3D => {
            flags = crate::lbm_thermal::build_dvd3d_flags(cfg.nx, cfg.ny, cfg.nz);
        }
    }
    (flags, obs_bbox)
}

/// Pack 1 byte per cell into `u32` words (4 cells per `u32`, `1.0 B/cell`).
#[cfg(feature = "gpu")]
fn pack_flags_u32(flags: &[u8]) -> Vec<u32> {
    let words = flags.len().div_ceil(4);
    let mut out = vec![0_u32; words];
    for (i, &fl) in flags.iter().enumerate() {
        out[i >> 2] |= u32::from(fl) << ((i & 3) * 8);
    }
    out
}

/// Extract 3D cavity centerline profiles (`z = nz / 2`) normalized by `u_lid`.
fn extract_cavity3d_metrics(
    nx: usize,
    ny: usize,
    nz: usize,
    u_lid: f32,
    ux: &[f32],
    uy: &[f32],
) -> LbmCavity3dMetrics {
    let inv_u = 1.0 / f64::from(u_lid).max(1e-12);
    let k = nz / 2;
    let i_l = (nx - 1) / 2;
    let i_r = nx / 2;
    let mut u_of_y = Vec::with_capacity(ny.saturating_sub(2));
    let mut u_min = f64::INFINITY;
    let y_span = (ny.saturating_sub(2)).max(1) as f64;
    for j in 1..ny.saturating_sub(1) {
        let u = 0.5
            * (f64::from(ux[i_l + nx * (j + ny * k)]) + f64::from(ux[i_r + nx * (j + ny * k)]))
            * inv_u;
        let y_norm = (j as f64 - 0.5) / y_span;
        u_of_y.push([y_norm, u]);
        if u < u_min {
            u_min = u;
        }
    }

    let j_b = (ny - 1) / 2;
    let j_t = ny / 2;
    let mut v_of_x = Vec::with_capacity(nx.saturating_sub(2));
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let x_span = (nx.saturating_sub(2)).max(1) as f64;
    for i in 1..nx.saturating_sub(1) {
        let v = 0.5
            * (f64::from(uy[i + nx * (j_b + ny * k)]) + f64::from(uy[i + nx * (j_t + ny * k)]))
            * inv_u;
        let x_norm = (i as f64 - 0.5) / x_span;
        v_of_x.push([x_norm, v]);
        if v < v_min {
            v_min = v;
        }
        if v > v_max {
            v_max = v;
        }
    }

    LbmCavity3dMetrics {
        u_of_y,
        v_of_x,
        u_center_min: u_min,
        v_center_min: v_min,
        v_center_max: v_max,
    }
}

/// Extract `Cd`, `Cl`, and Strouhal number `St` from the saturated tail of MEA force history
/// using hysteresis-filtered zero crossings (eliminating transient startup noise) and exact
/// integer-cycle averaging for `Cd_mean` and `Cl_rms`.
fn extract_cylinder_metrics(
    samples: &[LbmForceSample],
    u_in: f32,
    diam: f32,
) -> Option<LbmCylinderMetrics> {
    if samples.len() < 12 {
        return None;
    }
    // Focus on the final 40% of the signal where Karman vortex shedding is saturated.
    let tail_start = (samples.len() * 3) / 5;
    let tail = &samples[tail_start..];
    if tail.len() < 8 {
        return None;
    }
    let n_tail = tail.len() as f64;
    let cl_mean_raw = tail.iter().map(|s| s.cl).sum::<f64>() / n_tail;
    let mut cl_min = f64::INFINITY;
    let mut cl_max = f64::NEG_INFINITY;
    for s in tail {
        cl_min = cl_min.min(s.cl);
        cl_max = cl_max.max(s.cl);
    }
    let cl_amp_raw = 0.5 * (cl_max - cl_min);
    // Hysteresis threshold prevents FP16 quantization jitter near 0 from creating false crossings
    let hyst = (0.25 * cl_amp_raw).max(1e-4);

    let mut crossings: Vec<(usize, f64)> = Vec::new();
    let mut armed_below = false;
    for i in 1..tail.len() {
        let prev = tail[i - 1].cl - cl_mean_raw;
        let curr = tail[i].cl - cl_mean_raw;
        if prev <= -hyst {
            armed_below = true;
        }
        if armed_below && prev <= 0.0 && curr > 0.0 && (curr - prev).abs() > 1e-12 {
            let frac = -prev / (curr - prev);
            let t_cross = tail[i - 1].step as f64 + frac * (tail[i].step - tail[i - 1].step) as f64;
            crossings.push((i, t_cross));
            armed_below = false;
        }
    }

    // Average Cd/Cl over exact complete cycles when >= 2 upward crossings exist, else full tail
    let avg_slice = if crossings.len() >= 2 {
        let i0 = crossings.first().unwrap().0;
        let i1 = crossings.last().unwrap().0;
        if i1 > i0 {
            &tail[i0..=i1]
        } else {
            tail
        }
    } else {
        tail
    };
    let n = avg_slice.len() as f64;
    let cd_mean = avg_slice.iter().map(|s| s.cd).sum::<f64>() / n;
    let cl_mean = avg_slice.iter().map(|s| s.cl).sum::<f64>() / n;
    let mut cd_min = f64::INFINITY;
    let mut cd_max = f64::NEG_INFINITY;
    let mut cl_min2 = f64::INFINITY;
    let mut cl_max2 = f64::NEG_INFINITY;
    let mut cl_sq = 0.0_f64;
    for s in avg_slice {
        cd_min = cd_min.min(s.cd);
        cd_max = cd_max.max(s.cd);
        cl_min2 = cl_min2.min(s.cl);
        cl_max2 = cl_max2.max(s.cl);
        cl_sq += (s.cl - cl_mean).powi(2);
    }
    let cd_amp = 0.5 * (cd_max - cd_min);
    let cl_amp = 0.5 * (cl_max2 - cl_min2);
    let cl_rms = (cl_sq / n).sqrt();

    let (period_steps, cycles) = if crossings.len() >= 2 {
        let total_dt = crossings.last().unwrap().1 - crossings.first().unwrap().1;
        let n_cyc = crossings.len() - 1;
        (total_dt / n_cyc as f64, n_cyc)
    } else {
        // Fallback: peak of discrete Fourier spectrum on detrended tail Cl(t)
        let dt = (tail[1].step.saturating_sub(tail[0].step)).max(1) as f64;
        let m = tail.len();
        let mut best_k = 0_usize;
        let mut best_pow = 0.0_f64;
        for k in 1..(m / 2) {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (j, s) in tail.iter().enumerate() {
                let ang = 2.0 * std::f64::consts::PI * (k * j) as f64 / m as f64;
                let v = s.cl - cl_mean_raw;
                re += v * ang.cos();
                im -= v * ang.sin();
            }
            let p = re * re + im * im;
            if p > best_pow {
                best_pow = p;
                best_k = k;
            }
        }
        if best_k > 0 {
            ((m as f64 * dt) / best_k as f64, best_k)
        } else {
            (0.0, 0)
        }
    };

    let strouhal = if period_steps > 1.0 {
        f64::from(diam) / (period_steps * f64::from(u_in).max(1e-12))
    } else {
        0.0
    };

    Some(LbmCylinderMetrics {
        cd_mean,
        cd_amp,
        cl_mean,
        cl_rms,
        cl_amp,
        strouhal,
        shedding_period_steps: period_steps,
        shedding_cycles: cycles,
    })
}

fn extract_midplane_umag(
    nx: usize,
    ny: usize,
    nz: usize,
    ux: &[f32],
    uy: &[f32],
    uz: &[f32],
) -> Vec<f32> {
    let k = nz / 2;
    let mut slice = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let idx = i + nx * (j + ny * k);
            slice.push((ux[idx] * ux[idx] + uy[idx] * uy[idx] + uz[idx] * uz[idx]).sqrt());
        }
    }
    slice
}

// ============================================================================
// WGSL Compute Shaders (Single-Buffer Esoteric-Pull + FP16S + TRT + Smagorinsky)
// ============================================================================

#[cfg(feature = "gpu")]
const LBM_INIT_BBOX_WGSL: &str = r#"
struct InitParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_pairs: u32,
    plane_words: u32,
    bx0: u32,
    by0: u32,
    bz0: u32,
    bx1: u32,
    by1: u32,
    bz1: u32,
    parity: u32,
    u_init_x: f32,
    u_init_y: f32,
    u_init_z: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> p: InitParams;
@group(0) @binding(1) var<storage, read> flags_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> f_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> macro_buf: array<vec4<f32>>;

fn read_flag(idx: u32) -> u32 {
    let word = flags_packed[idx >> 2u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn geq(w: f32, cx: f32, cy: f32, cz: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let cu = cx * ux + cy * uy + cz * uz;
    let uu = ux * ux + uy * uy + uz * uz;
    return w * (3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
}

fn write_pair(
    qp: u32, qm: u32, w: f32, cx: f32, cy: f32, cz: f32,
    idx: u32, u0x: f32, u0y: f32, u0z: f32, u1x: f32, u1y: f32, u1z: f32
) {
    let odd = (p.parity == 1u);
    let pw = p.plane_words;
    let slot_p = select(qp, qm, odd);
    let slot_m = select(qm, qp, odd);
    let vp0 = geq(w, cx, cy, cz, u0x, u0y, u0z);
    let vp1 = geq(w, cx, cy, cz, u1x, u1y, u1z);
    let vm0 = geq(w, -cx, -cy, -cz, u0x, u0y, u0z);
    let vm1 = geq(w, -cx, -cy, -cz, u1x, u1y, u1z);
    f_buf[slot_p * pw + idx] = pack2x16float(vec2<f32>(vp0, vp1));
    f_buf[slot_m * pw + idx] = pack2x16float(vec2<f32>(vm0, vm1));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g_start = p.bx0 >> 1u;
    let g_end = (p.bx1 + 1u) >> 1u;
    let g = g_start + gid.x;
    let y = p.by0 + gid.y;
    let z = p.bz0 + gid.z;
    if (g >= g_end || g >= p.n_pairs || y >= p.by1 || y >= p.ny || z >= p.bz1 || z >= p.nz) {
        return;
    }

    let x0 = 2u * g;
    let x1 = x0 + 1u;
    let c0 = x0 + p.nx * (y + p.ny * z);
    let c1 = x1 + p.nx * (y + p.ny * z);
    let fl0 = read_flag(c0);
    let fl1 = read_flag(c1);

    let is_fl0 = (fl0 == 0u || fl0 == 3u || fl0 == 4u);
    let is_fl1 = (fl1 == 0u || fl1 == 3u || fl1 == 4u);
    let u0x = select(0.0, p.u_init_x, is_fl0);
    let u0y = select(0.0, p.u_init_y, is_fl0);
    let u0z = select(0.0, p.u_init_z, is_fl0);
    let u1x = select(0.0, p.u_init_x, is_fl1);
    let u1y = select(0.0, p.u_init_y, is_fl1);
    let u1z = select(0.0, p.u_init_z, is_fl1);

    macro_buf[c0] = vec4<f32>(1.0, u0x, u0y, u0z);
    macro_buf[c1] = vec4<f32>(1.0, u1x, u1y, u1z);

    let idx = g + p.n_pairs * (y + p.ny * z);
    let W0: f32 = 1.0 / 3.0;
    let W1: f32 = 1.0 / 18.0;
    let W2: f32 = 1.0 / 36.0;

    let v0_0 = geq(W0, 0.0, 0.0, 0.0, u0x, u0y, u0z);
    let v0_1 = geq(W0, 0.0, 0.0, 0.0, u1x, u1y, u1z);
    f_buf[idx] = pack2x16float(vec2<f32>(v0_0, v0_1));

    write_pair(1u,  2u,  W1, 1.0,  0.0,  0.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(3u,  4u,  W1, 0.0,  1.0,  0.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(5u,  6u,  W1, 0.0,  0.0,  1.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(7u,  8u,  W2, 1.0,  1.0,  0.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(9u,  10u, W2, 1.0, -1.0,  0.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(11u, 12u, W2, 1.0,  0.0,  1.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(13u, 14u, W2, 1.0,  0.0, -1.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(15u, 16u, W2, 0.0,  1.0,  1.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
    write_pair(17u, 18u, W2, 0.0,  1.0, -1.0, idx, u0x, u0y, u0z, u1x, u1y, u1z);
}
"#;

#[cfg(feature = "gpu")]
const LBM_STEP_WGSL: &str = r#"
struct StepParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_pairs: u32,
    plane_words: u32,
    parity: u32,
    sub_pass: u32,
    write_macro: u32,
    tau0: f32,
    smag_c2_18: f32,
    u_bc_x: f32,
    _pad: f32,
}

struct Pop19 {
    g0: f32,
    g1: f32, g2: f32,
    g3: f32, g4: f32,
    g5: f32, g6: f32,
    g7: f32, g8: f32,
    g9: f32, g10: f32,
    g11: f32, g12: f32,
    g13: f32, g14: f32,
    g15: f32, g16: f32,
    g17: f32, g18: f32,
    mac: vec4<f32>,
}

@group(0) @binding(0) var<uniform> p: StepParams;
@group(0) @binding(1) var<storage, read> flags_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> f_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> macro_buf: array<vec4<f32>>;

fn read_flag(idx: u32) -> u32 {
    let word = flags_packed[idx >> 2u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn wrap_inc(v: u32, lim: u32) -> u32 {
    let nxt = v + 1u;
    return select(nxt, 0u, nxt >= lim);
}

fn wrap_dec(v: u32, lim: u32) -> u32 {
    return select(v - 1u, lim - 1u, v == 0u);
}

fn pair_idx(g: u32, y: u32, z: u32) -> u32 {
    return g + p.n_pairs * (y + p.ny * z);
}

fn trt_pair(gp: f32, gm: f32, ep: f32, em: f32, wp: f32, wm: f32) -> vec2<f32> {
    let d_plus  = wp * (0.5 * (gp + gm) - 0.5 * (ep + em));
    let d_minus = wm * (0.5 * (gp - gm) - 0.5 * (ep - em));
    return vec2<f32>(gp - d_plus - d_minus, gm - d_plus + d_minus);
}

fn collide_scalar(fl: u32, s: Pop19) -> Pop19 {
    let W0: f32 = 1.0 / 3.0;
    let W1: f32 = 1.0 / 18.0;
    let W2: f32 = 1.0 / 36.0;

    // Stationary solid wall or obstacle: exact full-way bounce-back
    if (fl == 1u || fl == 5u) {
        return Pop19(
            s.g0,
            s.g2, s.g1, s.g4, s.g3, s.g6, s.g5,
            s.g8, s.g7, s.g10, s.g9, s.g12, s.g11,
            s.g14, s.g13, s.g16, s.g15, s.g18, s.g17,
            vec4<f32>(1.0, 0.0, 0.0, 0.0)
        );
    }

    // Moving top lid (y = ny - 1): mass-neutral Ladd bounce-back
    if (fl == 2u) {
        let ladd = 6.0 * W2 * p.u_bc_x;
        return Pop19(
            s.g0,
            s.g2, s.g1, s.g4, s.g3, s.g6, s.g5,
            s.g8, s.g7 - ladd, s.g10 + ladd, s.g9, s.g12, s.g11,
            s.g14, s.g13, s.g16, s.g15, s.g18, s.g17,
            vec4<f32>(1.0, p.u_bc_x, 0.0, 0.0)
        );
    }

    let drho = s.g0 + s.g1 + s.g2 + s.g3 + s.g4 + s.g5 + s.g6
             + s.g7 + s.g8 + s.g9 + s.g10 + s.g11 + s.g12
             + s.g13 + s.g14 + s.g15 + s.g16 + s.g17 + s.g18;
    var rho = 1.0 + drho;
    let inv_rho = 1.0 / max(rho, 0.25);

    var ux = ((s.g1 - s.g2) + (s.g7 - s.g8) + (s.g9 - s.g10) + (s.g11 - s.g12) + (s.g13 - s.g14)) * inv_rho;
    var uy = ((s.g3 - s.g4) + (s.g7 - s.g8) - (s.g9 - s.g10) + (s.g15 - s.g16) + (s.g17 - s.g18)) * inv_rho;
    var uz = ((s.g5 - s.g6) + (s.g11 - s.g12) - (s.g13 - s.g14) + (s.g15 - s.g16) - (s.g17 - s.g18)) * inv_rho;

    if (fl == 3u) {
        ux = p.u_bc_x;
        uy = 0.0;
        uz = 0.0;
    } else if (fl == 4u) {
        rho = 1.0;
        ux = max(ux, 0.0);
    }

    let dr = rho - 1.0;
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);

    let e0  = W0 * (dr - rho * uu);
    let e1  = W1 * (dr + rho * ( 3.0 * ux + 4.5 * ux * ux - uu));
    let e2  = W1 * (dr + rho * (-3.0 * ux + 4.5 * ux * ux - uu));
    let e3  = W1 * (dr + rho * ( 3.0 * uy + 4.5 * uy * uy - uu));
    let e4  = W1 * (dr + rho * (-3.0 * uy + 4.5 * uy * uy - uu));
    let e5  = W1 * (dr + rho * ( 3.0 * uz + 4.5 * uz * uz - uu));
    let e6  = W1 * (dr + rho * (-3.0 * uz + 4.5 * uz * uz - uu));

    let c7  = ux + uy;
    let e7  = W2 * (dr + rho * ( 3.0 * c7 + 4.5 * c7 * c7 - uu));
    let e8  = W2 * (dr + rho * (-3.0 * c7 + 4.5 * c7 * c7 - uu));
    let c9  = ux - uy;
    let e9  = W2 * (dr + rho * ( 3.0 * c9 + 4.5 * c9 * c9 - uu));
    let e10 = W2 * (dr + rho * (-3.0 * c9 + 4.5 * c9 * c9 - uu));
    let c11 = ux + uz;
    let e11 = W2 * (dr + rho * ( 3.0 * c11 + 4.5 * c11 * c11 - uu));
    let e12 = W2 * (dr + rho * (-3.0 * c11 + 4.5 * c11 * c11 - uu));
    let c13 = ux - uz;
    let e13 = W2 * (dr + rho * ( 3.0 * c13 + 4.5 * c13 * c13 - uu));
    let e14 = W2 * (dr + rho * (-3.0 * c13 + 4.5 * c13 * c13 - uu));
    let c15 = uy + uz;
    let e15 = W2 * (dr + rho * ( 3.0 * c15 + 4.5 * c15 * c15 - uu));
    let e16 = W2 * (dr + rho * (-3.0 * c15 + 4.5 * c15 * c15 - uu));
    let c17 = uy - uz;
    let e17 = W2 * (dr + rho * ( 3.0 * c17 + 4.5 * c17 * c17 - uu));
    let e18 = W2 * (dr + rho * (-3.0 * c17 + 4.5 * c17 * c17 - uu));

    if (fl == 3u || fl == 4u) {
        return Pop19(
            e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, e16, e17, e18,
            vec4<f32>(rho, ux, uy, uz)
        );
    }

    var tau_eff = p.tau0;
    if (p.smag_c2_18 > 0.0) {
        let s1  = (s.g1  + s.g2)  - (e1  + e2);
        let s3  = (s.g3  + s.g4)  - (e3  + e4);
        let s5  = (s.g5  + s.g6)  - (e5  + e6);
        let s7  = (s.g7  + s.g8)  - (e7  + e8);
        let s9  = (s.g9  + s.g10) - (e9  + e10);
        let s11 = (s.g11 + s.g12) - (e11 + e12);
        let s13 = (s.g13 + s.g14) - (e13 + e14);
        let s15 = (s.g15 + s.g16) - (e15 + e16);
        let s17 = (s.g17 + s.g18) - (e17 + e18);
        let pxx = s1 + s7 + s9 + s11 + s13;
        let pyy = s3 + s7 + s9 + s15 + s17;
        let pzz = s5 + s11 + s13 + s15 + s17;
        let pxy = s7 - s9;
        let pxz = s11 - s13;
        let pyz = s15 - s17;
        let pi_mag = sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz));
        tau_eff = 0.5 * (p.tau0 + sqrt(p.tau0 * p.tau0 + p.smag_c2_18 * pi_mag * inv_rho));
    }

    let wp = 1.0 / tau_eff;
    let wm = clamp(2.0 - wp, 0.15, 1.95);

    let o0  = s.g0 - wp * (s.g0 - e0);
    let o12 = trt_pair(s.g1,  s.g2,  e1,  e2,  wp, wm);
    let o34 = trt_pair(s.g3,  s.g4,  e3,  e4,  wp, wm);
    let o56 = trt_pair(s.g5,  s.g6,  e5,  e6,  wp, wm);
    let o78 = trt_pair(s.g7,  s.g8,  e7,  e8,  wp, wm);
    let o9a = trt_pair(s.g9,  s.g10, e9,  e10, wp, wm);
    let obc = trt_pair(s.g11, s.g12, e11, e12, wp, wm);
    let ode = trt_pair(s.g13, s.g14, e13, e14, wp, wm);
    let ofg = trt_pair(s.g15, s.g16, e15, e16, wp, wm);
    let ohi = trt_pair(s.g17, s.g18, e17, e18, wp, wm);

    return Pop19(
        o0,
        o12.x, o12.y, o34.x, o34.y, o56.x, o56.y,
        o78.x, o78.y, o9a.x, o9a.y, obc.x, obc.y,
        ode.x, ode.y, ofg.x, ofg.y, ohi.x, ohi.y,
        vec4<f32>(rho, ux, uy, uz)
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = 2u * gid.x + p.sub_pass;
    let y = gid.y;
    let z = gid.z;
    if (g >= p.n_pairs || y >= p.ny || z >= p.nz) {
        return;
    }

    let pw = p.plane_words;
    let idx_here = pair_idx(g, y, z);
    let g_next = select(g + 1u, 0u, g + 1u >= p.n_pairs);
    let yp = wrap_inc(y, p.ny);
    let ym = wrap_dec(y, p.ny);
    let zp = wrap_inc(z, p.nz);
    let zm = wrap_dec(z, p.nz);

    let x0 = 2u * g;
    let x1 = x0 + 1u;
    let c0 = x0 + p.nx * (y + p.ny * z);
    let c1 = x1 + p.nx * (y + p.ny * z);
    let fl0 = read_flag(c0);
    let fl1 = read_flag(c1);

    let odd = (p.parity == 1u);

    let idx_yp    = pair_idx(g, yp, z);
    let idx_zp    = pair_idx(g, y, zp);
    let idx_yp_zp = pair_idx(g, yp, zp);
    let idx_yp_zm = pair_idx(g, yp, zm);

    let idx_x0_0  = idx_here;            let idx_x1_0  = pair_idx(g_next, y, z);
    let idx_x0_yp = idx_yp;              let idx_x1_yp = pair_idx(g_next, yp, z);
    let idx_x0_ym = pair_idx(g, ym, z);  let idx_x1_ym = pair_idx(g_next, ym, z);
    let idx_x0_zp = idx_zp;              let idx_x1_zp = pair_idx(g_next, y, zp);
    let idx_x0_zm = pair_idx(g, y, zm);  let idx_x1_zm = pair_idx(g_next, y, zm);

    // --- LOAD (Esoteric-Pull FP16S) ---
    let w0 = unpack2x16float(f_buf[idx_here]);

    let p1h = select(1u, 2u, odd);   let p1n = select(2u, 1u, odd);
    let v1  = unpack2x16float(f_buf[p1h * pw + idx_here]);
    let n1a = unpack2x16float(f_buf[p1n * pw + idx_x0_0]);
    let n1b = unpack2x16float(f_buf[p1n * pw + idx_x1_0]);

    let p3h = select(3u, 4u, odd);   let p3n = select(4u, 3u, odd);
    let v3  = unpack2x16float(f_buf[p3h * pw + idx_here]);
    let n3  = unpack2x16float(f_buf[p3n * pw + idx_yp]);

    let p5h = select(5u, 6u, odd);   let p5n = select(6u, 5u, odd);
    let v5  = unpack2x16float(f_buf[p5h * pw + idx_here]);
    let n5  = unpack2x16float(f_buf[p5n * pw + idx_zp]);

    let p7h = select(7u, 8u, odd);   let p7n = select(8u, 7u, odd);
    let v7  = unpack2x16float(f_buf[p7h * pw + idx_here]);
    let n7a = unpack2x16float(f_buf[p7n * pw + idx_x0_yp]);
    let n7b = unpack2x16float(f_buf[p7n * pw + idx_x1_yp]);

    let p9h = select(9u, 10u, odd);  let p9n = select(10u, 9u, odd);
    let v9  = unpack2x16float(f_buf[p9h * pw + idx_here]);
    let n9a = unpack2x16float(f_buf[p9n * pw + idx_x0_ym]);
    let n9b = unpack2x16float(f_buf[p9n * pw + idx_x1_ym]);

    let pbh = select(11u, 12u, odd); let pbn = select(12u, 11u, odd);
    let vb  = unpack2x16float(f_buf[pbh * pw + idx_here]);
    let nba = unpack2x16float(f_buf[pbn * pw + idx_x0_zp]);
    let nbb = unpack2x16float(f_buf[pbn * pw + idx_x1_zp]);

    let pdh = select(13u, 14u, odd); let pdn = select(14u, 13u, odd);
    let vd  = unpack2x16float(f_buf[pdh * pw + idx_here]);
    let nda = unpack2x16float(f_buf[pdn * pw + idx_x0_zm]);
    let ndb = unpack2x16float(f_buf[pdn * pw + idx_x1_zm]);

    let pfh = select(15u, 16u, odd); let pfn = select(16u, 15u, odd);
    let vf  = unpack2x16float(f_buf[pfh * pw + idx_here]);
    let nf  = unpack2x16float(f_buf[pfn * pw + idx_yp_zp]);

    let phh = select(17u, 18u, odd); let phn = select(18u, 17u, odd);
    let vh  = unpack2x16float(f_buf[phh * pw + idx_here]);
    let nh  = unpack2x16float(f_buf[phn * pw + idx_yp_zm]);

    let o0 = collide_scalar(fl0, Pop19(
        w0.x,
        v1.x, n1a.y, v3.x, n3.x, v5.x, n5.x,
        v7.x, n7a.y, v9.x, n9a.y, vb.x, nba.y,
        vd.x, nda.y, vf.x, nf.x, vh.x, nh.x,
        vec4<f32>(1.0, 0.0, 0.0, 0.0)
    ));
    let o1 = collide_scalar(fl1, Pop19(
        w0.y,
        v1.y, n1b.x, v3.y, n3.y, v5.y, n5.y,
        v7.y, n7b.x, v9.y, n9b.x, vb.y, nbb.x,
        vd.y, ndb.x, vf.y, nf.y, vh.y, nh.y,
        vec4<f32>(1.0, 0.0, 0.0, 0.0)
    ));

    if (p.write_macro != 0u) {
        macro_buf[c0] = o0.mac;
        macro_buf[c1] = o1.mac;
    }

    // --- STORE (Esoteric-Pull Swap into exact same slots) ---
    f_buf[idx_here] = pack2x16float(vec2<f32>(o0.g0, o1.g0));

    f_buf[p1h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g2, o1.g2));
    f_buf[p1n * pw + idx_x0_0]  = pack2x16float(vec2<f32>(n1a.x, o0.g1));
    f_buf[p1n * pw + idx_x1_0]  = pack2x16float(vec2<f32>(o1.g1, n1b.y));

    f_buf[p3h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g4, o1.g4));
    f_buf[p3n * pw + idx_yp]    = pack2x16float(vec2<f32>(o0.g3, o1.g3));

    f_buf[p5h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g6, o1.g6));
    f_buf[p5n * pw + idx_zp]    = pack2x16float(vec2<f32>(o0.g5, o1.g5));

    f_buf[p7h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g8, o1.g8));
    f_buf[p7n * pw + idx_x0_yp] = pack2x16float(vec2<f32>(n7a.x, o0.g7));
    f_buf[p7n * pw + idx_x1_yp] = pack2x16float(vec2<f32>(o1.g7, n7b.y));

    f_buf[p9h * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g10, o1.g10));
    f_buf[p9n * pw + idx_x0_ym] = pack2x16float(vec2<f32>(n9a.x, o0.g9));
    f_buf[p9n * pw + idx_x1_ym] = pack2x16float(vec2<f32>(o1.g9, n9b.y));

    f_buf[pbh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g12, o1.g12));
    f_buf[pbn * pw + idx_x0_zp] = pack2x16float(vec2<f32>(nba.x, o0.g11));
    f_buf[pbn * pw + idx_x1_zp] = pack2x16float(vec2<f32>(o1.g11, nbb.y));

    f_buf[pdh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g14, o1.g14));
    f_buf[pdn * pw + idx_x0_zm] = pack2x16float(vec2<f32>(nda.x, o0.g13));
    f_buf[pdn * pw + idx_x1_zm] = pack2x16float(vec2<f32>(o1.g13, ndb.y));

    f_buf[pfh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g16, o1.g16));
    f_buf[pfn * pw + idx_yp_zp] = pack2x16float(vec2<f32>(o0.g15, o1.g15));

    f_buf[phh * pw + idx_here]  = pack2x16float(vec2<f32>(o0.g18, o1.g18));
    f_buf[phn * pw + idx_yp_zm] = pack2x16float(vec2<f32>(o0.g17, o1.g17));
}
"#;

/// GPU-side Obstacle Bounding-Box Momentum Exchange Algorithm (MEA) force sampler.
#[cfg(feature = "gpu")]
const LBM_FORCE_MEA_WGSL: &str = r#"
struct ForceParams {
    nx: u32,
    ny: u32,
    nz: u32,
    n_pairs: u32,
    plane_words: u32,
    next_parity: u32,
    bx0: u32,
    by0: u32,
    bz0: u32,
    bx1: u32,
    by1: u32,
    bz1: u32,
    sample_slot: u32,
    step_num: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> p: ForceParams;
@group(0) @binding(1) var<storage, read> flags_packed: array<u32>;
@group(0) @binding(2) var<storage, read> f_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> force_history: array<vec4<f32>>;

var<workgroup> sfx: array<f32, 256>;
var<workgroup> sfy: array<f32, 256>;

fn read_flag(idx: u32) -> u32 {
    let word = flags_packed[idx >> 2u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

fn read_g_at(plane: u32, x: u32, y: u32, z: u32) -> f32 {
    let g = x >> 1u;
    let idx = g + p.n_pairs * (y + p.ny * z);
    let pair = unpack2x16float(f_buf[plane * p.plane_words + idx]);
    return select(pair.x, pair.y, (x & 1u) == 1u);
}

fn wrap_shift(v: u32, d: i32, lim: u32) -> u32 {
    return u32((i32(v) + d + i32(lim)) % i32(lim));
}

fn pair_force(x: u32, y: u32, z: u32, qp: u32, qm: u32, cx: i32, cy: i32, cz: i32, wq: f32, odd: bool) -> vec2<f32> {
    var fx: f32 = 0.0;
    var fy: f32 = 0.0;
    let xm = wrap_shift(x, -cx, p.nx);
    let ym = wrap_shift(y, -cy, p.ny);
    let zm = wrap_shift(z, -cz, p.nz);
    if (read_flag(xm + p.nx * (ym + p.ny * zm)) == 0u) {
        let ph = select(qp, qm, odd);
        let f_in = read_g_at(ph, x, y, z) + wq;
        fx = fx + 2.0 * f32(cx) * f_in;
        fy = fy + 2.0 * f32(cy) * f_in;
    }
    let xp = wrap_shift(x, cx, p.nx);
    let yp = wrap_shift(y, cy, p.ny);
    let zp = wrap_shift(z, cz, p.nz);
    if (read_flag(xp + p.nx * (yp + p.ny * zp)) == 0u) {
        let pn = select(qm, qp, odd);
        let f_in = read_g_at(pn, xp, yp, zp) + wq;
        fx = fx - 2.0 * f32(cx) * f_in;
        fy = fy - 2.0 * f32(cy) * f_in;
    }
    return vec2<f32>(fx, fy);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let bnx = p.bx1 - p.bx0;
    let bny = p.by1 - p.by0;
    let bnz = p.bz1 - p.bz0;
    let total = bnx * bny * bnz;
    let W1: f32 = 1.0 / 18.0;
    let W2: f32 = 1.0 / 36.0;
    let odd = (p.next_parity == 1u);
    var acc = vec2<f32>(0.0, 0.0);

    var t = lid.x;
    loop {
        if (t >= total) { break; }
        let lz = t / (bnx * bny);
        let rem = t - lz * (bnx * bny);
        let ly = rem / bnx;
        let lx = rem - ly * bnx;
        let x = p.bx0 + lx;
        let y = p.by0 + ly;
        let z = p.bz0 + lz;
        let c = x + p.nx * (y + p.ny * z);
        if (read_flag(c) == 5u) {
            acc = acc + pair_force(x, y, z, 1u,  2u,  1,  0,  0, W1, odd);
            acc = acc + pair_force(x, y, z, 3u,  4u,  0,  1,  0, W1, odd);
            acc = acc + pair_force(x, y, z, 5u,  6u,  0,  0,  1, W1, odd);
            acc = acc + pair_force(x, y, z, 7u,  8u,  1,  1,  0, W2, odd);
            acc = acc + pair_force(x, y, z, 9u,  10u, 1, -1,  0, W2, odd);
            acc = acc + pair_force(x, y, z, 11u, 12u, 1,  0,  1, W2, odd);
            acc = acc + pair_force(x, y, z, 13u, 14u, 1,  0, -1, W2, odd);
            acc = acc + pair_force(x, y, z, 15u, 16u, 0,  1,  1, W2, odd);
            acc = acc + pair_force(x, y, z, 17u, 18u, 0,  1, -1, W2, odd);
        }
        t = t + 256u;
    }

    sfx[lid.x] = acc.x;
    sfy[lid.x] = acc.y;
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) {
            sfx[lid.x] = sfx[lid.x] + sfx[lid.x + stride];
            sfy[lid.x] = sfy[lid.x] + sfy[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        force_history[p.sample_slot] = vec4<f32>(sfx[0], sfy[0], 0.0, f32(p.step_num));
    }
}
"#;

// ============================================================================
// Resident GPU Solver (wgpu / Vulkan / DX12)
// ============================================================================

#[cfg(feature = "gpu")]
mod gpu_impl {
    use std::sync::mpsc;
    use std::time::Instant;

    use ok_linalg::bytemuck;
    use ok_linalg::pollster;
    use ok_linalg::wgpu;

    use super::*;

    /// Resident GPU `D3Q19 Esoteric-Pull FP16S` solver holding persistent VRAM buffers.
    pub struct LbmGpuSession {
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_label: String,
        cfg: LbmConfig,
        flags_host: Vec<u8>,
        flags_words: Vec<u32>,
        obs_bbox: ObstacleBBox,
        step_count: usize,
        vram_bytes: u64,

        // Resident VRAM buffers
        flags_buf: wgpu::Buffer,
        f_buf: wgpu::Buffer,
        macro_buf: wgpu::Buffer,
        force_history_buf: wgpu::Buffer,
        max_force_samples: usize,

        // Pipelines & layouts
        init_pl: wgpu::ComputePipeline,
        init_bgl: wgpu::BindGroupLayout,
        step_pl: wgpu::ComputePipeline,
        step_bgs: [wgpu::BindGroup; 8], // [parity*2 + sub_pass + write_macro*4]
        force_pl: wgpu::ComputePipeline,
        force_bgl: wgpu::BindGroupLayout,
    }

    fn uniform_entry(binding: u32, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn build_pipeline(
        device: &wgpu::Device,
        label: &str,
        wgsl: &str,
        bgl: &wgpu::BindGroupLayout,
    ) -> wgpu::ComputePipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[bgl],
            push_constant_ranges: &[],
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    }

    fn step_uniform_bytes(
        cfg: &LbmConfig,
        parity: u32,
        sub_pass: u32,
        write_macro: u32,
    ) -> [u8; 48] {
        let n_pairs = (cfg.nx / 2) as u32;
        let plane_words = (n_pairs as usize * cfg.ny * cfg.nz) as u32;
        let smag_c2_18 = if cfg.smagorinsky {
            18.0 * cfg.smagorinsky_cs * cfg.smagorinsky_cs
        } else {
            0.0
        };
        let words: [u32; 12] = [
            cfg.nx as u32,
            cfg.ny as u32,
            cfg.nz as u32,
            n_pairs,
            plane_words,
            parity,
            sub_pass,
            write_macro,
            cfg.tau().to_bits(),
            smag_c2_18.to_bits(),
            cfg.u_char.to_bits(),
            0,
        ];
        let mut out = [0_u8; 48];
        out.copy_from_slice(bytemuck::cast_slice(&words));
        out
    }

    fn init_uniform_bytes(cfg: &LbmConfig, bbox: ObstacleBBox, parity: u32) -> [u8; 64] {
        let n_pairs = (cfg.nx / 2) as u32;
        let plane_words = (n_pairs as usize * cfg.ny * cfg.nz) as u32;
        let u_init_x = match cfg.preset {
            LbmPreset::Cavity3D | LbmPreset::DeVahlDavis3D => 0.0_f32,
            LbmPreset::Cylinder => cfg.u_char,
        };
        let words: [u32; 16] = [
            cfg.nx as u32,
            cfg.ny as u32,
            cfg.nz as u32,
            n_pairs,
            plane_words,
            bbox.x0 as u32,
            bbox.y0 as u32,
            bbox.z0 as u32,
            bbox.x1 as u32,
            bbox.y1 as u32,
            bbox.z1 as u32,
            parity,
            u_init_x.to_bits(),
            0.0_f32.to_bits(),
            0.0_f32.to_bits(),
            0,
        ];
        let mut out = [0_u8; 64];
        out.copy_from_slice(bytemuck::cast_slice(&words));
        out
    }

    fn force_uniform_words(
        cfg: &LbmConfig,
        bbox: ObstacleBBox,
        next_parity: u32,
        sample_slot: u32,
        step_num: u32,
    ) -> [u32; 16] {
        let n_pairs = (cfg.nx / 2) as u32;
        let plane_words = (n_pairs as usize * cfg.ny * cfg.nz) as u32;
        [
            cfg.nx as u32,
            cfg.ny as u32,
            cfg.nz as u32,
            n_pairs,
            plane_words,
            next_parity,
            bbox.x0 as u32,
            bbox.y0 as u32,
            bbox.z0 as u32,
            bbox.x1 as u32,
            bbox.y1 as u32,
            bbox.z1 as u32,
            sample_slot,
            step_num,
            0,
            0,
        ]
    }

    impl LbmGpuSession {
        /// Create a resident GPU LBM session, checking host VRAM safety budget before allocation.
        pub fn try_new(cfg: LbmConfig) -> Result<Self, String> {
            cfg.validate()?;
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
                ..Default::default()
            });
            let adapter =
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                }))
                .ok_or_else(|| "no compatible Vulkan/DX12 GPU adapter found".to_owned())?;

            let raw_info = adapter.get_info();
            let limits = adapter.limits();
            let total_vram =
                ok_linalg::detect_host_dedicated_vram_bytes(raw_info.vendor, raw_info.device)
                    .unwrap_or(0);
            let os_reserve = 1024_u64 * 1024 * 1024;
            let safe_budget = if total_vram > os_reserve {
                (total_vram - os_reserve).min(ok_linalg::gpu::SAFE_VRAM_BUDGET_BYTES)
            } else {
                1024_u64 * 1024 * 1024
            };

            let n_cells = cfg.n_cells();
            let f_bytes = (19_u64 * (n_cells as u64 / 2)) * 4; // 38 B/cell
            let flags_bytes = (n_cells.div_ceil(4) as u64) * 4; // 1 B/cell
            let macro_bytes = (n_cells as u64) * 16; // 16 B/cell
            let max_force_samples = 1024_usize;
            let force_bytes = (max_force_samples as u64) * 16;
            let vram_bytes = f_bytes + flags_bytes + macro_bytes + force_bytes;

            if f_bytes > u64::from(limits.max_storage_buffer_binding_size) {
                return Err(format!(
                    "LBM f_buf ({f_bytes} B) exceeds max_storage_buffer_binding_size ({})",
                    limits.max_storage_buffer_binding_size
                ));
            }
            if vram_bytes > safe_budget {
                return Err(format!(
                    "LBM VRAM requirement ({:.1} MiB) exceeds safe budget ({:.1} MiB)",
                    vram_bytes as f64 / (1024.0 * 1024.0),
                    safe_budget as f64 / (1024.0 * 1024.0)
                ));
            }

            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("ok-cfd-lbm-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|e| format!("GPU device request failed: {e}"))?;

            let (flags_host, obs_bbox) = build_preset_flags(&cfg);
            let flags_words = pack_flags_u32(&flags_host);

            let flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-flags"),
                size: flags_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&flags_buf, 0, bytemuck::cast_slice(&flags_words));

            let f_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-f-fp16s"),
                size: f_bytes.max(4),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let macro_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-macro"),
                size: macro_bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            let force_history_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-force-history"),
                size: force_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            let init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ok-lbm-init-bgl"),
                entries: &[
                    uniform_entry(0, false),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, false),
                ],
            });
            let init_pl = build_pipeline(&device, "ok-lbm-init", LBM_INIT_BBOX_WGSL, &init_bgl);

            let step_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ok-lbm-step-bgl"),
                entries: &[
                    uniform_entry(0, false),
                    storage_entry(1, true),
                    storage_entry(2, false),
                    storage_entry(3, false),
                ],
            });
            let step_pl = build_pipeline(&device, "ok-lbm-step", LBM_STEP_WGSL, &step_bgl);

            // Pre-build 8 static bind groups: [parity (0|1), sub_pass (0|1), write_macro (0|1)]
            let mut bgs_vec = Vec::with_capacity(8);
            for write_macro in 0..2_u32 {
                for parity in 0..2_u32 {
                    for sub_pass in 0..2_u32 {
                        let u_bytes = step_uniform_bytes(&cfg, parity, sub_pass, write_macro);
                        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("ok-lbm-step-u"),
                            size: u_bytes.len() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        queue.write_buffer(&u_buf, 0, &u_bytes);
                        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("ok-lbm-step-bg"),
                            layout: &step_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: u_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: flags_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: f_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: macro_buf.as_entire_binding(),
                                },
                            ],
                        });
                        bgs_vec.push(bg);
                    }
                }
            }
            let step_bgs: [wgpu::BindGroup; 8] = bgs_vec
                .try_into()
                .map_err(|_| "failed building LBM step bind groups".to_owned())?;

            let force_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ok-lbm-force-bgl"),
                entries: &[
                    uniform_entry(0, true),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                ],
            });
            let force_pl = build_pipeline(&device, "ok-lbm-force", LBM_FORCE_MEA_WGSL, &force_bgl);

            let adapter_label = format!(
                "wgpu-{:?} ({}) — D3Q19 Esoteric-Pull FP16S TRT{}",
                raw_info.backend,
                raw_info.name,
                if cfg.smagorinsky { "+Smagorinsky" } else { "" }
            );

            let session = Self {
                device,
                queue,
                adapter_label,
                cfg,
                flags_host,
                flags_words,
                obs_bbox,
                step_count: 0,
                vram_bytes,
                flags_buf,
                f_buf,
                macro_buf,
                force_history_buf,
                max_force_samples,
                init_pl,
                init_bgl,
                step_pl,
                step_bgs,
                force_pl,
                force_bgl,
            };

            // Initialize full lattice to equilibrium on GPU
            let full_box = ObstacleBBox::new(
                0,
                0,
                0,
                session.cfg.nx,
                session.cfg.ny,
                session.cfg.nz,
                session.cfg.nx,
                session.cfg.ny,
                session.cfg.nz,
            );
            session.dispatch_init_bbox(full_box);
            session.device.poll(wgpu::Maintain::Wait);
            Ok(session)
        }

        fn dispatch_init_bbox(&self, bbox: ObstacleBBox) {
            if bbox.volume() == 0 {
                return;
            }
            let u_bytes = init_uniform_bytes(&self.cfg, bbox, (self.step_count & 1) as u32);
            let u_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-init-u"),
                size: u_bytes.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&u_buf, 0, &u_bytes);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ok-lbm-init-bg"),
                layout: &self.init_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.flags_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.f_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.macro_buf.as_entire_binding(),
                    },
                ],
            });
            let g_start = bbox.x0 >> 1;
            let g_end = (bbox.x1 + 1) >> 1;
            let gx = g_end.saturating_sub(g_start).max(1);
            let gy = bbox.y1.saturating_sub(bbox.y0).max(1);
            let gz = bbox.z1.saturating_sub(bbox.z0).max(1);

            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ok-lbm-init-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ok-lbm-init-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.init_pl);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(
                    (gx as u32).div_ceil(8),
                    (gy as u32).div_ceil(8),
                    gz as u32,
                );
            }
            self.queue.submit(Some(enc.finish()));
        }

        /// Incrementally move/resize an obstacle by touching **only** the dirty bounding box
        /// (avoids full-domain re-voxelization on `64^3` / `128^3` grids).
        pub fn update_obstacle_bbox<F>(
            &mut self,
            new_bbox: ObstacleBBox,
            is_inside: F,
        ) -> BBoxUpdateReport
        where
            F: Fn(usize, usize, usize) -> bool,
        {
            let t0 = Instant::now();
            let dirty = self.obs_bbox.union(new_bbox);
            let nx = self.cfg.nx;
            let ny = self.cfg.ny;
            if dirty.volume() > 0 {
                let mut min_word = usize::MAX;
                let mut max_word = 0_usize;
                for z in dirty.z0..dirty.z1 {
                    for y in dirty.y0..dirty.y1 {
                        for x in dirty.x0..dirty.x1 {
                            let c = x + nx * (y + ny * z);
                            let cur = self.flags_host[c];
                            if cur == FLAG_INLET || cur == FLAG_OUTLET || cur == FLAG_LID {
                                continue;
                            }
                            let want = if is_inside(x, y, z) {
                                FLAG_OBSTACLE
                            } else if cur == FLAG_OBSTACLE {
                                FLAG_FLUID
                            } else {
                                cur
                            };
                            if want != cur {
                                self.flags_host[c] = want;
                                let w = c >> 2;
                                let shift = (c & 3) * 8;
                                self.flags_words[w] = (self.flags_words[w] & !(0xFF_u32 << shift))
                                    | (u32::from(want) << shift);
                                min_word = min_word.min(w);
                                max_word = max_word.max(w);
                            }
                        }
                    }
                }
                if min_word <= max_word {
                    self.queue.write_buffer(
                        &self.flags_buf,
                        (min_word * 4) as u64,
                        bytemuck::cast_slice(&self.flags_words[min_word..=max_word]),
                    );
                }
                self.dispatch_init_bbox(dirty);
                self.device.poll(wgpu::Maintain::Wait);
            }
            self.obs_bbox = new_bbox;
            let total_voxels = self.cfg.n_cells();
            let voxels_updated = dirty.volume();
            BBoxUpdateReport {
                dirty_bbox: dirty,
                voxels_updated,
                total_voxels,
                domain_fraction_pct: 100.0 * voxels_updated as f64 / total_voxels.max(1) as f64,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            }
        }

        /// Execute `steps` resident GPU collision-streaming updates with zero mid-run PCIe copies,
        /// then perform a single final macroscopic + force-history readback.
        #[allow(clippy::too_many_lines)]
        pub fn run_and_readback(mut self, total_start: Instant) -> Result<LbmRunReport, String> {
            let steps = self.cfg.steps;
            let half_pairs = (self.cfg.nx / 4) as u32;
            let wg_x = half_pairs.div_ceil(8);
            let wg_y = (self.cfg.ny as u32).div_ceil(8);
            let wg_z = self.cfg.nz as u32;
            let chunk = self.cfg.chunk_steps.clamp(4, 128);

            // Optional GPU MEA force sampling schedule (zero CPU sync during stepping!)
            let sample_stride = if self.cfg.preset == LbmPreset::Cylinder
                && self.obs_bbox.volume() > 0
                && self.cfg.force_sample_stride > 0
            {
                let auto_min = steps.div_ceil(self.max_force_samples).max(1);
                self.cfg.force_sample_stride.max(auto_min)
            } else {
                0
            };

            let mut force_slots: Vec<usize> = Vec::new();
            let force_ubuf_and_bg = if sample_stride > 0 {
                let mut s = sample_stride;
                while s <= steps && force_slots.len() < self.max_force_samples {
                    force_slots.push(s);
                    s += sample_stride;
                }
                let align = 256_usize;
                let mut dyn_bytes = vec![0_u8; force_slots.len().max(1) * align];
                for (slot, &step_num) in force_slots.iter().enumerate() {
                    let next_parity = (step_num & 1) as u32;
                    let words = force_uniform_words(
                        &self.cfg,
                        self.obs_bbox,
                        next_parity,
                        slot as u32,
                        step_num as u32,
                    );
                    let slice = &mut dyn_bytes[slot * align..slot * align + 64];
                    slice.copy_from_slice(bytemuck::cast_slice(&words));
                }
                let u_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ok-lbm-force-dyn-u"),
                    size: dyn_bytes.len() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&u_buf, 0, &dyn_bytes);
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ok-lbm-force-bg"),
                    layout: &self.force_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &u_buf,
                                offset: 0,
                                size: wgpu::BufferSize::new(64),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.flags_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.f_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: self.force_history_buf.as_entire_binding(),
                        },
                    ],
                });
                Some((u_buf, bg))
            } else {
                None
            };

            // Pure GPU compute timing (zero PCIe readbacks inside loop!)
            let t_compute = Instant::now();
            let mut next_force_idx = 0_usize;
            let mut done = 0_usize;
            while done < steps {
                let batch_end = (done + chunk).min(steps);
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ok-lbm-step-chunk"),
                    });
                for step_i in done..batch_end {
                    let parity = self.step_count & 1;
                    let is_last = step_i + 1 == steps;
                    let base = if is_last { 4 } else { 0 } + parity * 2;

                    // Sub-pass 0: even X-pairs (g = 0, 2, 4, ...)
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ok-lbm-sub0"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.step_pl);
                        pass.set_bind_group(0, &self.step_bgs[base], &[]);
                        pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                    }
                    // Sub-pass 1: odd X-pairs (g = 1, 3, 5, ...)
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("ok-lbm-sub1"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.step_pl);
                        pass.set_bind_group(0, &self.step_bgs[base + 1], &[]);
                        pass.dispatch_workgroups(wg_x, wg_y, wg_z);
                    }
                    self.step_count += 1;

                    // Optional GPU MEA force sampling directly in same command encoder
                    if let Some((_, ref f_bg)) = force_ubuf_and_bg {
                        if next_force_idx < force_slots.len()
                            && force_slots[next_force_idx] == step_i + 1
                        {
                            let dyn_off = (next_force_idx * 256) as u32;
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("ok-lbm-force-mea"),
                                timestamp_writes: None,
                            });
                            pass.set_pipeline(&self.force_pl);
                            pass.set_bind_group(0, f_bg, &[dyn_off]);
                            pass.dispatch_workgroups(1, 1, 1);
                            next_force_idx += 1;
                        }
                    }
                }
                self.queue.submit(Some(enc.finish()));
                self.device.poll(wgpu::Maintain::Wait);
                done = batch_end;
            }
            let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;

            // Single final readback of macroscopic fields + optional force history
            let n_cells = self.cfg.n_cells();
            let macro_bytes = (n_cells as u64) * 16;
            let macro_stage = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-macro-stage"),
                size: macro_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let force_read_bytes = (force_slots.len().max(1) as u64) * 16;
            let force_stage = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ok-lbm-force-stage"),
                size: force_read_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ok-lbm-readback"),
                });
            enc.copy_buffer_to_buffer(&self.macro_buf, 0, &macro_stage, 0, macro_bytes);
            if !force_slots.is_empty() {
                enc.copy_buffer_to_buffer(
                    &self.force_history_buf,
                    0,
                    &force_stage,
                    0,
                    (force_slots.len() as u64) * 16,
                );
            }
            self.queue.submit(Some(enc.finish()));

            let macro_raw = map_read_f32(&self.device, &macro_stage, n_cells * 4)?;
            let mut rho = Vec::with_capacity(n_cells);
            let mut ux = Vec::with_capacity(n_cells);
            let mut uy = Vec::with_capacity(n_cells);
            let mut uz = Vec::with_capacity(n_cells);
            let mut n_fluid = 0_usize;
            let mut mass_final = 0.0_f64;
            let mut max_u2 = 0.0_f64;
            for c in 0..n_cells {
                let r = macro_raw[4 * c];
                let u = macro_raw[4 * c + 1];
                let v = macro_raw[4 * c + 2];
                let w = macro_raw[4 * c + 3];
                rho.push(r);
                ux.push(u);
                uy.push(v);
                uz.push(w);
                if self.flags_host[c] == FLAG_FLUID {
                    n_fluid += 1;
                    mass_final += f64::from(r);
                    let u2 = f64::from(u) * f64::from(u)
                        + f64::from(v) * f64::from(v)
                        + f64::from(w) * f64::from(w);
                    if u2 > max_u2 {
                        max_u2 = u2;
                    }
                }
            }

            let mut force_samples = Vec::with_capacity(force_slots.len());
            if !force_slots.is_empty() {
                let f_raw = map_read_f32(&self.device, &force_stage, force_slots.len() * 4)?;
                let dyn_area = 0.5
                    * f64::from(self.cfg.u_char)
                    * f64::from(self.cfg.u_char)
                    * f64::from(self.cfg.cyl_diameter.max(1.0))
                    * self.cfg.nz as f64;
                for (i, &step_num) in force_slots.iter().enumerate() {
                    let fx = f64::from(f_raw[4 * i]);
                    let fy = f64::from(f_raw[4 * i + 1]);
                    force_samples.push(LbmForceSample {
                        step: step_num,
                        fx,
                        fy,
                        cd: fx / dyn_area.max(1e-12),
                        cl: fy / dyn_area.max(1e-12),
                    });
                }
            }

            let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
            let mlups = (n_cells as f64 * steps as f64) / (compute_ms.max(1e-6) * 1e3);
            // Nominal Esoteric-Pull FP16S: 38 B read + 38 B write = 76 B/cell
            let effective_gb_s = mlups * 76.0 / 1e3;
            // Hardware u32 transactions including 5 split cx=+1 RMW planes + 1 B flags = 97 B/cell
            let hardware_gb_s = mlups * 97.0 / 1e3;
            let mass_init = n_fluid as f64;
            let mass_drift = if mass_init > 0.0 {
                (mass_final - mass_init).abs() / mass_init
            } else {
                0.0
            };

            let midplane_umag =
                extract_midplane_umag(self.cfg.nx, self.cfg.ny, self.cfg.nz, &ux, &uy, &uz);
            let cavity_metrics = if self.cfg.preset == LbmPreset::Cavity3D {
                Some(extract_cavity3d_metrics(
                    self.cfg.nx,
                    self.cfg.ny,
                    self.cfg.nz,
                    self.cfg.u_char,
                    &ux,
                    &uy,
                ))
            } else {
                None
            };
            let cylinder_metrics = if self.cfg.preset == LbmPreset::Cylinder {
                extract_cylinder_metrics(&force_samples, self.cfg.u_char, self.cfg.cyl_diameter)
            } else {
                None
            };

            Ok(LbmRunReport {
                backend: self.adapter_label,
                used_gpu: true,
                storage_scheme: "Single-Buffer Esoteric-Pull FP16S (pack2x16float)".to_owned(),
                preset: self.cfg.preset,
                nx: self.cfg.nx,
                ny: self.cfg.ny,
                nz: self.cfg.nz,
                n_cells,
                n_fluid_cells: n_fluid,
                reynolds: self.cfg.reynolds,
                u_char: self.cfg.u_char,
                tau: self.cfg.tau(),
                smagorinsky: self.cfg.smagorinsky,
                steps,
                compute_ms,
                total_ms,
                mlups_per_s: mlups,
                effective_gb_per_s: effective_gb_s,
                hardware_gb_per_s: hardware_gb_s,
                vram_bytes: self.vram_bytes,
                vram_mib: self.vram_bytes as f64 / (1024.0 * 1024.0),
                bytes_per_cell: self.vram_bytes as f64 / n_cells as f64,
                mass_drift,
                max_u_mag: max_u2.sqrt(),
                midplane_umag,
                midplane_temp: None,
                cavity_metrics,
                cylinder_metrics,
                thermal_metrics: None,
                force_samples,
                rho,
                ux,
                uy,
                uz,
                temperature: None,
                flags: self.flags_host,
            })
        }
    }

    fn map_read_f32(
        device: &wgpu::Device,
        staging: &wgpu::Buffer,
        len: usize,
    ) -> Result<Vec<f32>, String> {
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        let res = rx
            .recv()
            .map_err(|e| format!("GPU LBM readback channel error: {e}"))?;
        res.map_err(|e| format!("GPU LBM buffer map failed: {e}"))?;
        let out = {
            let data = slice.get_mapped_range();
            let vals: &[f32] = bytemuck::cast_slice(&data);
            vals[..len].to_vec()
        };
        staging.unmap();
        Ok(out)
    }
}

#[cfg(feature = "gpu")]
pub use gpu_impl::LbmGpuSession;

// ============================================================================
// CPU Fallback (Exact Same D3Q19 Esoteric-Pull + TRT + Smagorinsky in f32)
// ============================================================================

#[inline]
fn wrap_cpu(v: usize, d: i32, lim: usize) -> usize {
    ((v as isize + d as isize + lim as isize) as usize) % lim
}

fn geq_cpu(q: usize, dr: f32, rho: f32, ux: f32, uy: f32, uz: f32) -> f32 {
    let cu = D3Q19_C[q][0] as f32 * ux + D3Q19_C[q][1] as f32 * uy + D3Q19_C[q][2] as f32 * uz;
    let uu = 1.5 * (ux * ux + uy * uy + uz * uz);
    D3Q19_W[q] * (dr + rho * (3.0 * cu + 4.5 * cu * cu - uu))
}

/// Clean CPU fallback implementing the exact same `D3Q19 Esoteric-Pull + TRT + Smagorinsky`
/// physics (used when `--backend cpu` or no Vulkan/DX12 GPU is available).
#[allow(clippy::too_many_lines)]
pub fn run_lbm_cpu_fallback(cfg: &LbmConfig, reason: &str) -> Result<LbmRunReport, String> {
    cfg.validate()?;
    let total_start = Instant::now();
    let nx = cfg.nx;
    let ny = cfg.ny;
    let nz = cfg.nz;
    let n_cells = cfg.n_cells();
    let (flags, obs_bbox) = build_preset_flags(cfg);

    let mut f = vec![0.0_f32; 19 * n_cells];
    let u_init_x = match cfg.preset {
        LbmPreset::Cavity3D | LbmPreset::DeVahlDavis3D => 0.0_f32,
        LbmPreset::Cylinder => cfg.u_char,
    };
    for c in 0..n_cells {
        let is_fl = flags[c] == FLAG_FLUID || flags[c] == FLAG_INLET || flags[c] == FLAG_OUTLET;
        let ux0 = if is_fl { u_init_x } else { 0.0 };
        for q in 0..19 {
            f[q * n_cells + c] = geq_cpu(q, 0.0, 1.0, ux0, 0.0, 0.0);
        }
    }

    let tau0 = cfg.tau();
    let smag_c2_18 = if cfg.smagorinsky {
        18.0 * cfg.smagorinsky_cs * cfg.smagorinsky_cs
    } else {
        0.0
    };
    let sample_stride = if cfg.preset == LbmPreset::Cylinder
        && obs_bbox.volume() > 0
        && cfg.force_sample_stride > 0
    {
        cfg.force_sample_stride.max(cfg.steps.div_ceil(1024).max(1))
    } else {
        0
    };
    let dyn_area = 0.5
        * f64::from(cfg.u_char)
        * f64::from(cfg.u_char)
        * f64::from(cfg.cyl_diameter.max(1.0))
        * nz as f64;

    let mut rho = vec![1.0_f32; n_cells];
    let mut ux = vec![0.0_f32; n_cells];
    let mut uy = vec![0.0_f32; n_cells];
    let mut uz = vec![0.0_f32; n_cells];
    let mut force_samples = Vec::new();

    let t_compute = Instant::now();
    for step in 0..cfg.steps {
        let odd = (step & 1) == 1;
        let is_last = step + 1 == cfg.steps;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let c = x + nx * (y + ny * z);
                    let fl = flags[c];
                    let mut g_in = [0.0_f32; 19];
                    let mut nbr_c = [0_usize; 9];
                    g_in[0] = f[c];
                    for (k, slot) in nbr_c.iter_mut().enumerate() {
                        let qp = 2 * k + 1;
                        let qm = qp + 1;
                        let ph = if odd { qm } else { qp };
                        let pn = if odd { qp } else { qm };
                        let xp = wrap_cpu(x, D3Q19_C[qp][0], nx);
                        let yp = wrap_cpu(y, D3Q19_C[qp][1], ny);
                        let zp = wrap_cpu(z, D3Q19_C[qp][2], nz);
                        let nc = xp + nx * (yp + ny * zp);
                        *slot = nc;
                        g_in[qp] = f[ph * n_cells + c];
                        g_in[qm] = f[pn * n_cells + nc];
                    }

                    let mut g_out = [0.0_f32; 19];
                    let mut r_v = 1.0_f32;
                    let mut ux_v = 0.0_f32;
                    let mut uy_v = 0.0_f32;
                    let mut uz_v = 0.0_f32;

                    if fl == FLAG_WALL || fl == FLAG_OBSTACLE {
                        g_out[0] = g_in[0];
                        for k in 0..9 {
                            let qp = 2 * k + 1;
                            let qm = qp + 1;
                            g_out[qp] = g_in[qm];
                            g_out[qm] = g_in[qp];
                        }
                    } else if fl == FLAG_LID {
                        g_out[0] = g_in[0];
                        for k in 0..9 {
                            let qp = 2 * k + 1;
                            let qm = qp + 1;
                            g_out[qp] = g_in[qm];
                            g_out[qm] = g_in[qp];
                        }
                        let ladd = 6.0 * D3Q19_W[7] * cfg.u_char;
                        g_out[8] = g_in[7] - ladd;
                        g_out[9] = g_in[10] + ladd;
                        ux_v = cfg.u_char;
                    } else {
                        let drho: f32 = g_in.iter().sum();
                        r_v = 1.0 + drho;
                        let inv_r = 1.0 / r_v.max(0.25);
                        ux_v = ((g_in[1] - g_in[2])
                            + (g_in[7] - g_in[8])
                            + (g_in[9] - g_in[10])
                            + (g_in[11] - g_in[12])
                            + (g_in[13] - g_in[14]))
                            * inv_r;
                        uy_v = ((g_in[3] - g_in[4]) + (g_in[7] - g_in[8]) - (g_in[9] - g_in[10])
                            + (g_in[15] - g_in[16])
                            + (g_in[17] - g_in[18]))
                            * inv_r;
                        uz_v = ((g_in[5] - g_in[6]) + (g_in[11] - g_in[12])
                            - (g_in[13] - g_in[14])
                            + (g_in[15] - g_in[16])
                            - (g_in[17] - g_in[18]))
                            * inv_r;
                        if fl == FLAG_INLET {
                            ux_v = cfg.u_char;
                            uy_v = 0.0;
                            uz_v = 0.0;
                        } else if fl == FLAG_OUTLET {
                            r_v = 1.0;
                            ux_v = ux_v.max(0.0);
                        }
                        let dr = r_v - 1.0;
                        let mut geq = [0.0_f32; 19];
                        for (q, slot) in geq.iter_mut().enumerate() {
                            *slot = geq_cpu(q, dr, r_v, ux_v, uy_v, uz_v);
                        }
                        if fl == FLAG_INLET || fl == FLAG_OUTLET {
                            g_out = geq;
                        } else {
                            let mut tau_eff = tau0;
                            if smag_c2_18 > 0.0 {
                                let s1 = (g_in[1] + g_in[2]) - (geq[1] + geq[2]);
                                let s3 = (g_in[3] + g_in[4]) - (geq[3] + geq[4]);
                                let s5 = (g_in[5] + g_in[6]) - (geq[5] + geq[6]);
                                let s7 = (g_in[7] + g_in[8]) - (geq[7] + geq[8]);
                                let s9 = (g_in[9] + g_in[10]) - (geq[9] + geq[10]);
                                let s11 = (g_in[11] + g_in[12]) - (geq[11] + geq[12]);
                                let s13 = (g_in[13] + g_in[14]) - (geq[13] + geq[14]);
                                let s15 = (g_in[15] + g_in[16]) - (geq[15] + geq[16]);
                                let s17 = (g_in[17] + g_in[18]) - (geq[17] + geq[18]);
                                let pxx = s1 + s7 + s9 + s11 + s13;
                                let pyy = s3 + s7 + s9 + s15 + s17;
                                let pzz = s5 + s11 + s13 + s15 + s17;
                                let pxy = s7 - s9;
                                let pxz = s11 - s13;
                                let pyz = s15 - s17;
                                let pi_mag = (pxx * pxx
                                    + pyy * pyy
                                    + pzz * pzz
                                    + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
                                    .sqrt();
                                tau_eff = 0.5
                                    * (tau0 + (tau0 * tau0 + smag_c2_18 * pi_mag * inv_r).sqrt());
                            }
                            let wp = 1.0 / tau_eff;
                            let wm = (2.0 - wp).clamp(0.15, 1.95);
                            g_out[0] = g_in[0] - wp * (g_in[0] - geq[0]);
                            for k in 0..9 {
                                let qp = 2 * k + 1;
                                let qm = qp + 1;
                                let g_plus = 0.5 * (g_in[qp] + g_in[qm]);
                                let g_minus = 0.5 * (g_in[qp] - g_in[qm]);
                                let e_plus = 0.5 * (geq[qp] + geq[qm]);
                                let e_minus = 0.5 * (geq[qp] - geq[qm]);
                                let dp = wp * (g_plus - e_plus);
                                let dm = wm * (g_minus - e_minus);
                                g_out[qp] = g_in[qp] - dp - dm;
                                g_out[qm] = g_in[qm] - dp + dm;
                            }
                        }
                    }

                    f[c] = g_out[0];
                    for k in 0..9 {
                        let qp = 2 * k + 1;
                        let qm = qp + 1;
                        let ph = if odd { qm } else { qp };
                        let pn = if odd { qp } else { qm };
                        f[ph * n_cells + c] = g_out[qm];
                        f[pn * n_cells + nbr_c[k]] = g_out[qp];
                    }
                    if is_last {
                        rho[c] = r_v;
                        ux[c] = ux_v;
                        uy[c] = uy_v;
                        uz[c] = uz_v;
                    }
                }
            }
        }

        if sample_stride > 0 && (step + 1).is_multiple_of(sample_stride) {
            let next_odd = ((step + 1) & 1) == 1;
            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            for z in obs_bbox.z0..obs_bbox.z1 {
                for y in obs_bbox.y0..obs_bbox.y1 {
                    for x in obs_bbox.x0..obs_bbox.x1 {
                        let c = x + nx * (y + ny * z);
                        if flags[c] != FLAG_OBSTACLE {
                            continue;
                        }
                        for k in 0..9 {
                            let qp = 2 * k + 1;
                            let qm = qp + 1;
                            let cx = D3Q19_C[qp][0];
                            let cy = D3Q19_C[qp][1];
                            let cz = D3Q19_C[qp][2];
                            let wq = D3Q19_W[qp];
                            let xm = wrap_cpu(x, -cx, nx);
                            let ym = wrap_cpu(y, -cy, ny);
                            let zm = wrap_cpu(z, -cz, nz);
                            if flags[xm + nx * (ym + ny * zm)] == FLAG_FLUID {
                                let ph = if next_odd { qm } else { qp };
                                let fin = f64::from(f[ph * n_cells + c] + wq);
                                fx += 2.0 * f64::from(cx) * fin;
                                fy += 2.0 * f64::from(cy) * fin;
                            }
                            let xp = wrap_cpu(x, cx, nx);
                            let yp = wrap_cpu(y, cy, ny);
                            let zp = wrap_cpu(z, cz, nz);
                            let nc = xp + nx * (yp + ny * zp);
                            if flags[nc] == FLAG_FLUID {
                                let pn = if next_odd { qp } else { qm };
                                let fin = f64::from(f[pn * n_cells + nc] + wq);
                                fx -= 2.0 * f64::from(cx) * fin;
                                fy -= 2.0 * f64::from(cy) * fin;
                            }
                        }
                    }
                }
            }
            force_samples.push(LbmForceSample {
                step: step + 1,
                fx,
                fy,
                cd: fx / dyn_area.max(1e-12),
                cl: fy / dyn_area.max(1e-12),
            });
        }
    }
    let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    let mut n_fluid = 0_usize;
    let mut mass_final = 0.0_f64;
    let mut max_u2 = 0.0_f64;
    for c in 0..n_cells {
        if flags[c] == FLAG_FLUID {
            n_fluid += 1;
            mass_final += f64::from(rho[c]);
            let u2 = f64::from(ux[c]).powi(2) + f64::from(uy[c]).powi(2) + f64::from(uz[c]).powi(2);
            if u2 > max_u2 {
                max_u2 = u2;
            }
        }
    }
    let mlups = (n_cells as f64 * cfg.steps as f64) / (compute_ms.max(1e-6) * 1e3);
    let mem_bytes = (19 * n_cells * 4 + n_cells + 4 * n_cells * 4) as u64;
    let mass_drift = if n_fluid > 0 {
        (mass_final - n_fluid as f64).abs() / n_fluid as f64
    } else {
        0.0
    };

    let midplane_umag = extract_midplane_umag(nx, ny, nz, &ux, &uy, &uz);
    let cavity_metrics = if cfg.preset == LbmPreset::Cavity3D {
        Some(extract_cavity3d_metrics(nx, ny, nz, cfg.u_char, &ux, &uy))
    } else {
        None
    };
    let cylinder_metrics = if cfg.preset == LbmPreset::Cylinder {
        extract_cylinder_metrics(&force_samples, cfg.u_char, cfg.cyl_diameter)
    } else {
        None
    };

    Ok(LbmRunReport {
        backend: format!("cpu-f32-fallback ({reason})"),
        used_gpu: false,
        storage_scheme: "Single-Buffer Esoteric-Pull FP32 (CPU fallback)".to_owned(),
        preset: cfg.preset,
        nx,
        ny,
        nz,
        n_cells,
        n_fluid_cells: n_fluid,
        reynolds: cfg.reynolds,
        u_char: cfg.u_char,
        tau: tau0,
        smagorinsky: cfg.smagorinsky,
        steps: cfg.steps,
        compute_ms,
        total_ms,
        mlups_per_s: mlups,
        effective_gb_per_s: mlups * 152.0 / 1e3,
        hardware_gb_per_s: mlups * 153.0 / 1e3,
        vram_bytes: mem_bytes,
        vram_mib: mem_bytes as f64 / (1024.0 * 1024.0),
        bytes_per_cell: mem_bytes as f64 / n_cells as f64,
        mass_drift,
        max_u_mag: max_u2.sqrt(),
        midplane_umag,
        midplane_temp: None,
        cavity_metrics,
        cylinder_metrics,
        thermal_metrics: None,
        force_samples,
        rho,
        ux,
        uy,
        uz,
        temperature: None,
        flags,
    })
}

/// Run a `D3Q19` LBM simulation on GPU (`wgpu` resident `Esoteric-Pull FP16S`) when available,
/// falling back cleanly and honestly to CPU if `--force-cpu` is set or GPU init fails.
pub fn run_lbm_simulation(cfg: &LbmConfig) -> Result<LbmRunReport, String> {
    cfg.validate()?;
    if cfg.preset == LbmPreset::DeVahlDavis3D {
        return crate::lbm_thermal::run_thermal_lbm_simulation(cfg);
    }
    if !cfg.force_cpu {
        #[cfg(feature = "gpu")]
        {
            let total_start = Instant::now();
            match LbmGpuSession::try_new(cfg.clone()) {
                Ok(session) => return session.run_and_readback(total_start),
                Err(err) => return run_lbm_cpu_fallback(cfg, &err),
            }
        }
    }
    run_lbm_cpu_fallback(
        cfg,
        if cfg.force_cpu {
            "user requested CPU"
        } else {
            "built without --features gpu"
        },
    )
}
