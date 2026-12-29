//! Command-line interface for OK (`ok-cfd`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

mod airfoil_cmd;
mod bench_cmd;
mod cht_cmd;
mod compressible_cmd;
mod euler2d_cmd;
mod fmg_cmd;
mod gci_auto_cmd;
mod gci_cmd;
mod heatsink_cmd;
mod hx_cmd;
mod lbm_cmd;
mod multiphysics_cmd;
mod pod_cmd;
mod script_cmd;
mod showcase_cmd;
mod sweep_cmd;
mod validation_cmd;

use clap::{Parser, Subcommand};
use ok_core::{sha256_hex, CaseSpec, RunVerdict, OK_LICENSE, OK_VERSION, SCHEMA_VERSION};
use ok_io::{
    extract_xy_profiles, write_csv_with_profile, write_offline_html_report_with_xy, write_vtu,
    CellField, HtmlReportData, ProfileExtractContext, ReportLang, ResidualPoint,
};
use ok_linalg::{configure_max_threads, ComputeBackend, PowerProfile, Preconditioner};
use ok_mesh::gmsh::parse_gmsh_v41_file;
use ok_mesh::{generate_rect_2d, Mesh, MeshQualityStatus};
use ok_solver::{BackendOptions, SimpleSolver, SolveProgress};

#[derive(Debug, Parser)]
#[command(
    name = "ok-cfd",
    version = OK_VERSION,
    about = "OK (ok-cfd): Unified Clean-Room CFD Engine (CPU + GPU + GUI + CLI + MCP)"
)]
struct Cli {
    /// Run headless GUI/GPU/I18N/AI-Hub smoke verification and exit without opening a window.
    #[arg(long, default_value_t = false)]
    smoke_test: bool,
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Strictly validate a CFD case JSON specification and emit its SHA256 digest.
    Validate {
        /// Path to the case JSON file.
        case_file: PathBuf,
    },
    /// Inspect mesh topology, boundary patches, volume, quality metrics, and Gauss closure.
    InspectMesh {
        /// Path to an ASCII Gmsh `.msh` v4.1 file.
        #[arg(conflicts_with = "structured_2d")]
        mesh_path: Option<PathBuf>,
        /// Generate and inspect a structured extruded 2D mesh: `<NX> <NY> <LX> <LY>`.
        #[arg(long, num_args = 4, value_names = ["NX", "NY", "LX", "LY"], allow_hyphen_values = false)]
        structured_2d: Option<Vec<String>>,
    },
    /// Export a mesh to ParaView `.vtu` with an analytical Poiseuille velocity field sample.
    ExportVtu {
        /// Path to an ASCII Gmsh `.msh` v4.1 file (mutually exclusive with --nx/--ny/--lx/--ly).
        #[arg(long, conflicts_with_all = ["nx", "ny", "lx", "ly"])]
        mesh: Option<PathBuf>,
        /// Structured 2D cell count along X.
        #[arg(long, requires_all = ["ny", "lx", "ly"])]
        nx: Option<usize>,
        /// Structured 2D cell count along Y.
        #[arg(long, requires_all = ["nx", "lx", "ly"])]
        ny: Option<usize>,
        /// Structured 2D domain length along X (`m`).
        #[arg(long, requires_all = ["nx", "ny", "ly"])]
        lx: Option<f64>,
        /// Structured 2D domain height along Y (`m`).
        #[arg(long, requires_all = ["nx", "ny", "lx"])]
        ly: Option<f64>,
        /// Destination `.vtu` file path.
        #[arg(long)]
        out: PathBuf,
    },
    /// Solve a validated CFD case with the steady SIMPLE solver and export `.vtu` results.
    Run {
        /// Path to the case JSON file.
        case_file: PathBuf,
        /// Destination ParaView `.vtu` file path for solved fields.
        #[arg(long)]
        out: PathBuf,
        /// Optional print interval for outer SIMPLE iterations.
        #[arg(long)]
        log_every: Option<usize>,
        /// Linear solver backend (`auto`, `cpu`, or `gpu`).
        #[arg(long, default_value = "auto")]
        backend: String,
        /// Prefer GPU-resident linear solvers for meshes above calibrated crossover and default `max-threads` to `2`.
        #[arg(long, default_value_t = false)]
        gpu_first: bool,
        /// Hardware power/performance profile (`eco`, `balanced`, or `perf`).
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Cap `rayon` CPU worker threads (keeps desktop responsive in GPU-First mode).
        #[arg(long)]
        max_threads: Option<usize>,
        /// Optional destination `.csv` path (writes `<path>` and companion `<stem>_profile.csv`).
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Optional destination self-contained offline printable `.html` report path.
        #[arg(long)]
        report_html: Option<PathBuf>,
        /// Language for `--report-html` (`en` or `fa`).
        #[arg(long, default_value = "en")]
        lang: String,
    },
    /// Run an automated 3-grid ASME V&V 20 / Roache GCI study and write JSON + Markdown reports.
    Gci {
        /// Benchmark case (`poiseuille`, `couette`, `de_vahl_davis`, `cavity`, `bfs`).
        #[arg(long)]
        case: String,
        /// Three systematic grid size parameters (`r >= 1.3` required).
        #[arg(long, num_args = 3, value_names = ["N1", "N2", "N3"])]
        grids: Vec<usize>,
        /// Target scalar metric (`dpdx`, `nu_hot`, `vortex_x`, `max_u`, `reattachment_length`).
        #[arg(long)]
        metric: String,
        /// Spatial dimension for representative spacing `h` (`2d` or `3d`; defaults to `2d`).
        #[arg(long)]
        dim: Option<String>,
        /// Optional convection scheme for SST/BFS (`upwind`, `bj`, `venkat`; defaults to `upwind`).
        #[arg(long)]
        scheme: Option<String>,
        /// Optional pressure preconditioner (`sgs`, `jacobi`, `amg`; defaults to `sgs`).
        #[arg(long)]
        precond: Option<String>,
        /// Optional dimensionless parameter (`Ra` for `de_vahl_davis`, `Re` for `cavity`/`bfs`).
        #[arg(long)]
        param: Option<f64>,
        /// Directory where `gci_report.json` and `gci_report.md` are written.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Run the pure-Rust JSON-RPC 2.0 MCP server over stdio jailed to `--workspace-root`.
    Mcp {
        /// Authorized root directory (defaults to current working directory).
        #[arg(long)]
        workspace_root: Option<PathBuf>,
    },
    /// Display GPU adapter info and `wgpu` compute capability (requires `--features gpu`).
    GpuInfo,
    /// Launch the bilingual 100% GPU-rendered desktop Studio GUI.
    Gui,
    /// Audit Tier 2 validation datasets (`validation/datasets/*.json`) and Tier 3 OpenFOAM availability.
    ValidateTier2 {
        /// Path to the `validation/` directory (defaults to `validation/` beside `ok-cfd.exe`, then cwd).
        #[arg(long)]
        validation_dir: Option<PathBuf>,
        /// Execute De Vahl Davis (`Ra=1e3..1e6`) comparison against `docs/VV_PLAN.md` secondary values.
        #[arg(long, default_value_t = false)]
        run_dvd: bool,
        /// De Vahl Davis mesh profile (`benchmark` uses stretched `64x64, beta=1.8` for `Ra>=1e5`; `uniform` strictly uses `--dvd-n`).
        #[arg(long, default_value = "benchmark")]
        dvd_profile: String,
        /// Alias flag enabling stretched boundary-layer meshes for De Vahl Davis `Ra>=1e5`.
        #[arg(long, default_value_t = false)]
        dvd_stretched: bool,
        /// Optional explicit mesh size `N` for De Vahl Davis (never silently overridden).
        #[arg(long)]
        dvd_n: Option<usize>,
        /// Optional explicit tanh stretching factor `beta` (`0.0` = uniform).
        #[arg(long)]
        dvd_beta: Option<f64>,
        /// Execute the turbulent flat-plate `k-omega SST` solver and compare `Cf_sim` against White/Schlichting and locked NASA TMR data (aligned at `Re_unit=5e6`).
        #[arg(long, default_value_t = false)]
        run_flatplate: bool,
        /// Execute the wall-resolved (`y+_1 <= 1.0`) NASA TMR 2DZP turbulent flat-plate `k-omega SST` solver (`Re_unit=5e6`) comparing full viscous-sublayer-to-log-law `u+(log10 y+)` directly against raw TMR `flatplate_u+y+_sstv.dat`.
        #[arg(long, default_value_t = false)]
        run_flatplate_resolved: bool,
        /// Execute the Backward-Facing Step `k-omega SST` solver (`Re_H=36000`) and compare `xr/H` against locked Driver & Seegmiller raw experimental data (`6.2787`).
        #[arg(long, default_value_t = false)]
        run_bfs: bool,
        /// Base grid parameter `N` for `--run-bfs`.
        #[arg(long, default_value_t = 18)]
        bfs_n: usize,
    },
    /// Run a sequential 1D parametric sweep and export CSV + offline FA/EN HTML reports.
    Sweep {
        /// Built-in case (`poiseuille`, `pipe_axisym`, `de_vahl_davis`, `cavity`, `bfs`, `diffuser`, `elbow_90`, `cd_nozzle`, `channel_block`).
        #[arg(long)]
        case: String,
        /// Swept parameter (`re`, `ra`, `u_in`, `q_flux`, or `n`).
        #[arg(long)]
        param: String,
        /// Comma-separated list of 2..=10 positive values (e.g. `1e3,1e4,1e5` or `12,16,20`).
        #[arg(long)]
        values: String,
        /// Output directory for `sweep_summary.csv`, `sweep_report_fa.html`, and `sweep_report_en.html`.
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional base mesh resolution `N`.
        #[arg(long, default_value_t = 16)]
        base_n: usize,
        /// Optional base Reynolds/Rayleigh parameter when sweeping another variable.
        #[arg(long, default_value_t = 100.0)]
        base_param: f64,
        /// Maximum iterations per sweep point.
        #[arg(long, default_value_t = 2000)]
        max_iters: usize,
        /// Residual tolerance per sweep point.
        #[arg(long, default_value_t = 1e-6)]
        tol: f64,
    },
    /// Generate a NACA 4-digit C-grid airfoil, run single-AoA or polar sweep, and export CSV + offline FA/EN HTML.
    Airfoil {
        /// NACA 4-digit code (e.g. `0012`, `2412`, `4412`).
        #[arg(long, default_value = "0012")]
        naca: String,
        /// Single angle of attack in degrees (ignored when `--polar` is supplied).
        #[arg(long, allow_hyphen_values = true)]
        aoa: Option<f64>,
        /// Comma-separated polar angle list (e.g. `-4,0,2,4,6`).
        #[arg(long, allow_hyphen_values = true)]
        polar: Option<String>,
        /// Chord Reynolds number `Re_c`.
        #[arg(long, default_value_t = 1000.0)]
        re: f64,
        /// Turbulence/flow model (`laminar` or `sst`).
        #[arg(long, default_value = "laminar")]
        model: String,
        /// Cells per airfoil side (`upper` and `lower`).
        #[arg(long, default_value_t = 48)]
        n_chord: usize,
        /// Wall-normal cell count from airfoil to farfield.
        #[arg(long, default_value_t = 24)]
        n_normal: usize,
        /// Downstream wake cell count.
        #[arg(long, default_value_t = 20)]
        n_wake: usize,
        /// Wall-normal exponential stretching factor `beta` (`0..=6`).
        #[arg(long, default_value_t = 4.5)]
        beta: f64,
        /// Use wall-resolved stretching (`beta>=5.5`, `n_normal>=36`) and conservative SST relaxation for high AoA.
        #[arg(long, default_value_t = false)]
        wall_resolved: bool,
        /// Output directory for `airfoil_polar.csv`, `airfoil_cp.csv`, and FA/EN HTML reports.
        #[arg(long)]
        out_dir: PathBuf,
        /// Maximum outer iterations per angle of attack.
        #[arg(long, default_value_t = 1200)]
        max_iters: usize,
        /// Convergence tolerance per angle of attack.
        #[arg(long, default_value_t = 1e-5)]
        tol: f64,
    },
    /// Run a monolithic Conjugate Heat Transfer (CHT) preset with harmonic-mean conductivity.
    Cht {
        /// Preset (`composite-wall`, `cylindrical-pipe`, or `channel-slab`).
        #[arg(long, default_value = "channel-slab")]
        preset: String,
        /// Fluid material ID from the offline materials DB.
        #[arg(long, default_value = "water_20c")]
        fluid: String,
        /// Solid material ID from the offline materials DB.
        #[arg(long, default_value = "aluminum_6061")]
        solid: String,
        /// Insulation material ID (for `composite-wall` and `cylindrical-pipe`).
        #[arg(long, default_value = "polyurethane_foam")]
        insulation: String,
        /// Output directory for `cht_summary.json`, `cht_profile.csv`, and FA/EN HTML reports.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Run a 1D/Quasi-1D Compressible Euler preset (`sod`, `nozzle-subsonic`, `nozzle-supersonic`, `nozzle-shock`).
    Compressible {
        /// Preset (`sod`, `nozzle-subsonic`, `nozzle-supersonic`, or `nozzle-shock`).
        #[arg(long, default_value = "sod")]
        preset: String,
        /// Riemann flux function (`hllc` or `rusanov`).
        #[arg(long, default_value = "hllc")]
        flux: String,
        /// Reconstruction scheme (`o1` or `muscl`).
        #[arg(long, default_value = "muscl")]
        scheme: String,
        /// Cell count (`N`).
        #[arg(long, default_value_t = 200)]
        n: usize,
        /// Specific heat ratio `gamma` (`> 1.0`).
        #[arg(long, default_value_t = 1.4)]
        gamma: f64,
        /// End time for `sod` shock tube (`0 < t_end <= 0.24`).
        #[arg(long, default_value_t = 0.2)]
        t_end: f64,
        /// Optional exit back-pressure ratio `p_b / p_0` for nozzle presets.
        #[arg(long)]
        pb_ratio: Option<f64>,
        /// Output directory for JSON, CSV, and FA/EN HTML reports.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Run an applied multiphysics preset (`species-1d`, `species-2d`, `porous-darcy`, `porous-channel`, `taylor-couette`, `mrf-solid-body`).
    Multiphysics {
        /// Preset name.
        #[arg(long, default_value = "species-1d")]
        preset: String,
        /// Output directory for JSON, CSV, and FA/EN HTML reports.
        #[arg(long, default_value = "tmp/multiphysics")]
        out_dir: PathBuf,
        /// Report language hint (`fa` or `en`; both HTML files are always exported).
        #[arg(long, default_value = "fa")]
        lang: String,
    },
    /// Execute a safe, allowlisted `.okscript` batch automation file (zero shell execution).
    Script {
        /// Path to the `.okscript` batch file.
        script_file: PathBuf,
    },
    /// Run a parametric 2D Finned Heat Sink CHT solve or multi-objective Pareto sweep (`R_th` vs `W_pump`).
    Heatsink {
        /// Execute a multi-material, multi-geometry Pareto front sweep (`Al 6061` vs `Copper`).
        #[arg(long, default_value_t = false)]
        pareto: bool,
        /// Solid material ID from offline materials DB (`aluminum_6061`, `copper_pure`, `carbon_steel`, `stainless_304`).
        #[arg(long, default_value = "aluminum_6061")]
        solid: String,
        /// Fluid material ID from offline materials DB (`water_20c`, `air_300k`, `ethylene_glycol_20c`).
        #[arg(long, default_value = "water_20c")]
        fluid: String,
        /// Number of rectangular fins (`1..=10`).
        #[arg(long, default_value_t = 4)]
        n_fins: usize,
        /// Fin height protruding into channel [m].
        #[arg(long, default_value_t = 0.012)]
        h_fin: f64,
        /// Single fin thickness [m].
        #[arg(long, default_value_t = 0.003)]
        t_fin: f64,
        /// Solid base plate thickness [m].
        #[arg(long, default_value_t = 0.004)]
        t_base: f64,
        /// Uniform channel inlet velocity [m/s].
        #[arg(long, default_value_t = 0.04)]
        u_in: f64,
        /// Applied base heat flux `q_base''` [W/m²] (ignored if `--t-base-k` is given).
        #[arg(long, default_value_t = 25000.0)]
        q_base: f64,
        /// Optional fixed base temperature `T_base` [K] instead of fixed heat flux.
        #[arg(long)]
        t_base_k: Option<f64>,
        /// Output directory for JSON, CSV, and offline FA/EN HTML reports.
        #[arg(long, default_value = "tmp/heatsink")]
        out_dir: PathBuf,
    },
    /// Run a one-click 3-grid Celik (2008) / Roache GCI study with Richardson extrapolation and offline SVG/HTML reports.
    GciAuto {
        /// Built-in benchmark (`poiseuille`, `pipe_axisym`, `cavity`, `de_vahl_davis`, `airfoil`, or `heatsink`).
        #[arg(long, default_value = "poiseuille")]
        case: String,
        /// Three comma-separated grid sizes (`r >= 1.3`, e.g. `16,24,36`).
        #[arg(long, default_value = "16,24,36")]
        grids: String,
        /// Output directory for `gci_auto.json`, `gci_auto.csv`, and FA/EN HTML reports.
        #[arg(long, default_value = "tmp/gci_auto")]
        out_dir: PathBuf,
        /// Report language hint (`fa` or `en`; both HTML reports are always exported).
        #[arg(long, default_value = "fa")]
        lang: String,
    },
    /// Run a 2D Compressible Euler gas-dynamics preset (`wedge`, `shock-reflection`, `expansion-fan`, `diamond-airfoil`).
    Euler2d {
        /// Preset (`wedge`, `shock-reflection`, `expansion-fan`, or `diamond-airfoil`).
        #[arg(long, default_value = "wedge")]
        preset: String,
        /// Freestream Mach number `M_inf` (`> 1.02`; defaults: `2.0` wedge/expansion/diamond, `2.9` reflection).
        #[arg(long)]
        mach: Option<f64>,
        /// Deflection angle `theta` [deg] (or AoA `alpha` [deg] for `diamond-airfoil`).
        #[arg(long, allow_hyphen_values = true)]
        theta: Option<f64>,
        /// Thickness ratio `t/c` for `diamond-airfoil` (default `0.10`).
        #[arg(long)]
        tc: Option<f64>,
        /// Comma-separated AoA polar list for `diamond-airfoil` (e.g. `0,2,4`).
        #[arg(long, allow_hyphen_values = true)]
        polar: Option<String>,
        /// Streamwise cells `nx`.
        #[arg(long)]
        nx: Option<usize>,
        /// Cross-stream cells `ny`.
        #[arg(long)]
        ny: Option<usize>,
        /// Riemann flux function (`hllc` or `rusanov`).
        #[arg(long, default_value = "hllc")]
        flux: String,
        /// Output directory for `euler2d_field.csv`, `euler2d_summary.json`, and FA/EN HTML reports.
        #[arg(long, default_value = "tmp/euler2d")]
        out_dir: PathBuf,
        /// Report language hint (`fa` or `en`; both HTML reports are always exported).
        #[arg(long, default_value = "fa")]
        lang: String,
    },
    /// Run an Incropera concentric Double-Pipe Heat Exchanger (`parallel`, `counter`, or `both`) validated against exact `LMTD` & `epsilon-NTU`.
    Hx {
        /// Flow arrangement (`parallel`, `counter`, or `both`).
        #[arg(long, default_value = "both")]
        mode: String,
        /// Hot fluid material ID from offline materials DB (`water_20c`, `engine_oil_40c`, etc.).
        #[arg(long, default_value = "water_20c")]
        hot: String,
        /// Cold fluid material ID from offline materials DB (`water_20c`, `air_300k`, etc.).
        #[arg(long, default_value = "water_20c")]
        cold: String,
        /// Inner-pipe wall solid material ID (`copper_pure`, `carbon_steel`, `stainless_304`, `aluminum_6061`).
        #[arg(long, default_value = "copper_pure")]
        wall: String,
        /// Exchanger length [m].
        #[arg(long, default_value_t = 10.0)]
        length: f64,
        /// Hot-stream mass flow rate [kg/s].
        #[arg(long, default_value_t = 0.10)]
        m_dot_hot: f64,
        /// Cold-stream mass flow rate [kg/s].
        #[arg(long, default_value_t = 0.15)]
        m_dot_cold: f64,
        /// Hot-stream inlet temperature [K].
        #[arg(long, default_value_t = 360.0)]
        t_hot_in: f64,
        /// Cold-stream inlet temperature [K].
        #[arg(long, default_value_t = 295.0)]
        t_cold_in: f64,
        /// Number of axial axisymmetric finite-volume stations.
        #[arg(long, default_value_t = 120)]
        nx: usize,
        /// Output directory for `hx_profile.csv`, `hx_summary.json`, and offline FA/EN HTML reports.
        #[arg(long, default_value = "tmp/hx")]
        out_dir: PathBuf,
        /// Report language hint (`fa` or `en`; both HTML reports are always exported).
        #[arg(long, default_value = "fa")]
        lang: String,
    },
    /// Run real CPU-1t / CPU-Balanced / CPU-Max / GPU-PCG linear benchmarks (`25k`, `100k`, `250k`) and write `docs/BENCHMARKS.md`.
    Bench {
        /// Destination Markdown report path (default: `docs/BENCHMARKS.md`).
        #[arg(long, default_value = "docs/BENCHMARKS.md")]
        out: PathBuf,
        /// Include `250k` cell matrix tier when host VRAM/RAM budget allows (default: `true`).
        #[arg(long, default_value_t = true)]
        include_250k: bool,
    },
    /// Render 10 clean 1280×720 publication showcase PNGs directly from live solver runs (zero OS watermark).
    RenderShowcase {
        /// Destination directory for the 10 showcase PNG files (default: `assets/showcase`).
        #[arg(long, default_value = "assets/showcase")]
        out_dir: PathBuf,
    },
    /// Run the GPU-Native `D3Q19` (+ thermal `D3Q7` Boussinesq) LBM auxiliary solver (`Esoteric-Pull`, `FP16S`, `TRT`, optional `Smagorinsky`) and export final compressed `.vtu`.
    Lbm {
        /// Built-in LBM preset (`cavity3d`, `cylinder`, or `dvd3d`).
        #[arg(long, default_value = "cavity3d")]
        preset: String,
        /// Grid size parameter `N` (`64` or `128` for 3D cavity/dvd3d; resolution scale for cylinder).
        #[arg(long, default_value_t = 64)]
        n: usize,
        /// Optional Reynolds number for `cavity3d`/`cylinder` (default: `100.0`).
        #[arg(long)]
        re: Option<f64>,
        /// Optional Rayleigh number for `dvd3d` natural convection (default: `1e5`).
        #[arg(long)]
        ra: Option<f64>,
        /// Number of collision-streaming timesteps.
        #[arg(long, default_value_t = 500)]
        steps: usize,
        /// Enable local Smagorinsky LES turbulence model (`C_s = 0.173`).
        #[arg(long, default_value_t = false)]
        smagorinsky: bool,
        /// Force CPU fallback instead of GPU `wgpu/WGSL`.
        #[arg(long, default_value_t = false)]
        cpu: bool,
        /// Skip writing final compressed `.vtu` file (benchmark telemetry only).
        #[arg(long, default_value_t = false)]
        no_vtu: bool,
        /// Destination directory for compressed `.vtu`, `lbm_summary.json`, and optional `lbm_forces.csv`.
        #[arg(long, default_value = "tmp/lbm")]
        out_dir: PathBuf,
    },
    /// Run a Full Multigrid (`FMG`, `N/2 -> N`) coarse-to-fine FVM initialization benchmark vs Cold-Start `SIMPLE/AMG`.
    Fmg {
        /// Built-in FVM case (`cavity`, `poiseuille`, or `heatsink`).
        #[arg(long, default_value = "cavity")]
        case: String,
        /// Fine mesh resolution `N` (coarse level runs on `N/2`).
        #[arg(long, default_value_t = 48)]
        n: usize,
        /// Reynolds number (`Re`).
        #[arg(long, default_value_t = 100.0)]
        re: f64,
        /// Fine-grid convergence tolerance.
        #[arg(long, default_value_t = 1e-5)]
        tol: f64,
        /// Optional output directory for `fmg_summary.json`.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Train a pure-Rust `O(M^2)` Method of Snapshots `POD/ROM` (`K = U^T U` + Jacobi SVD + RBF) and evaluate held-out & extrapolation accuracy.
    Pod {
        /// Built-in FVM case (`cavity`, `poiseuille`, or `heatsink`).
        #[arg(long, default_value = "cavity")]
        case: String,
        /// Base mesh resolution `N` (e.g. `24`).
        #[arg(long, default_value_t = 24)]
        n: usize,
        /// Comma-separated training snapshot parameters (e.g. `50,100,150,250`).
        #[arg(long, default_value = "50,100,150,250")]
        snapshots: String,
        /// Held-out evaluation parameter (e.g. `200`).
        #[arg(long, default_value_t = 200.0)]
        eval: f64,
        /// Optional out-of-range extrapolation check parameter (auto-selected if omitted).
        #[arg(long)]
        extrap: Option<f64>,
        /// Optional truncation mode count `r`.
        #[arg(long)]
        modes: Option<usize>,
        /// Maximum FVM SIMPLE iterations per snapshot solve.
        #[arg(long, default_value_t = 1200)]
        max_iters: usize,
        /// FVM residual convergence tolerance per snapshot.
        #[arg(long, default_value_t = 1e-6)]
        tol: f64,
        /// Output directory for `pod_summary.json` and offline FA/EN HTML reports with `<svg>` charts.
        #[arg(long, default_value = "tmp/pod")]
        out_dir: PathBuf,
    },
    /// Display engine version, Clean-Room license, and workspace module status.
    Version,
}

#[cfg(all(windows, feature = "gui"))]
fn detach_sole_console() {
    // Console subsystem keeps `ok-cfd.exe mcp` and PowerShell stdout capture 100% reliable.
    // On Explorer double-click (zero args, sole console owner), free the console so no empty
    // terminal window lingers behind the GUI.
    extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
    }
    unsafe {
        let mut pids = [0_u32; 2];
        if GetConsoleProcessList(pids.as_mut_ptr(), 2) == 1 {
            let _ = FreeConsole();
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if cli.smoke_test {
        #[cfg(feature = "gui")]
        {
            return match ok_gui::run_smoke_test() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("GUI_SMOKE=FAIL: {err}");
                    ExitCode::FAILURE
                }
            };
        }
        #[cfg(not(feature = "gui"))]
        {
            eprintln!("FAILED: binary built without --features gui");
            return ExitCode::FAILURE;
        }
    }
    let Some(command) = cli.command else {
        #[cfg(feature = "gui")]
        {
            #[cfg(windows)]
            detach_sole_console();
            return match ok_gui::run_gui() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("GUI error: {err}");
                    ExitCode::FAILURE
                }
            };
        }
        #[cfg(not(feature = "gui"))]
        {
            eprintln!("Usage: ok-cfd <COMMAND> (built without --features gui)");
            return ExitCode::FAILURE;
        }
    };
    match command {
        Commands::Validate { case_file } => match CaseSpec::from_json_file(&case_file) {
            Ok((spec, raw_bytes)) => {
                let digest = sha256_hex(&raw_bytes);
                let verdict = RunVerdict::validated_schema_only(
                    spec.case_name.clone(),
                    digest.clone(),
                    spec.schema_version.clone(),
                );
                println!("PASS");
                println!("case_name: {}", spec.case_name);
                println!("schema_version: {}", spec.schema_version);
                println!("flow_regime: {:?}", spec.flow_regime);
                println!("sha256: {digest}");
                println!("termination: {:?}", verdict.termination);
                println!("verification: {:?}", verdict.verification);
                println!("validation: {:?}", verdict.validation);
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("FAILED: {err}");
                ExitCode::FAILURE
            }
        },
        Commands::InspectMesh {
            mesh_path,
            structured_2d,
        } => run_inspect_mesh(mesh_path, structured_2d),
        Commands::ExportVtu {
            mesh,
            nx,
            ny,
            lx,
            ly,
            out,
        } => run_export_vtu(mesh, nx, ny, lx, ly, out),
        Commands::Run {
            case_file,
            out,
            log_every,
            backend,
            gpu_first,
            profile,
            max_threads,
            csv,
            report_html,
            lang,
        } => run_solve_case(
            case_file,
            out,
            log_every,
            backend,
            gpu_first,
            profile,
            max_threads,
            csv,
            report_html,
            lang,
        ),
        Commands::Gci {
            case,
            grids,
            metric,
            dim,
            scheme,
            precond,
            param,
            out_dir,
        } => gci_cmd::run_gci_command(case, grids, metric, dim, scheme, precond, param, out_dir),
        Commands::Mcp { workspace_root } => {
            let root = workspace_root
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let mut server = ok_mcp::OkMcpServer::new(root);
            match server.serve_stdio() {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("MCP server error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::GpuInfo => run_gpu_info(),
        Commands::Gui => {
            #[cfg(feature = "gui")]
            {
                match ok_gui::run_gui() {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(err) => {
                        eprintln!("GUI error: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
            #[cfg(not(feature = "gui"))]
            {
                eprintln!("FAILED: binary built without --features gui");
                ExitCode::FAILURE
            }
        }
        Commands::ValidateTier2 {
            validation_dir,
            run_dvd,
            dvd_profile,
            dvd_stretched,
            dvd_n,
            dvd_beta,
            run_flatplate,
            run_flatplate_resolved,
            run_bfs,
            bfs_n,
        } => validation_cmd::run_validate_tier2(
            validation_dir.unwrap_or_else(validation_cmd::resolve_default_validation_dir),
            run_dvd,
            dvd_profile,
            dvd_stretched,
            dvd_n,
            dvd_beta,
            run_flatplate,
            run_flatplate_resolved,
            run_bfs,
            bfs_n,
        ),
        Commands::Sweep {
            case,
            param,
            values,
            out_dir,
            base_n,
            base_param,
            max_iters,
            tol,
        } => sweep_cmd::run_sweep_command(
            &case, &param, &values, &out_dir, base_n, base_param, max_iters, tol,
        ),
        Commands::Airfoil {
            naca,
            aoa,
            polar,
            re,
            model,
            n_chord,
            n_normal,
            n_wake,
            beta,
            wall_resolved,
            out_dir,
            max_iters,
            tol,
        } => airfoil_cmd::run_airfoil_command(
            &naca,
            aoa,
            polar,
            re,
            &model,
            n_chord,
            n_normal,
            n_wake,
            beta,
            wall_resolved,
            &out_dir,
            max_iters,
            tol,
        ),
        Commands::Cht {
            preset,
            fluid,
            solid,
            insulation,
            out_dir,
        } => cht_cmd::run_cht_command(&preset, &fluid, &solid, &insulation, &out_dir),
        Commands::Compressible {
            preset,
            flux,
            scheme,
            n,
            gamma,
            t_end,
            pb_ratio,
            out_dir,
        } => compressible_cmd::run_compressible_command(
            &preset, &flux, &scheme, n, gamma, t_end, pb_ratio, &out_dir,
        ),
        Commands::Multiphysics {
            preset,
            out_dir,
            lang,
        } => multiphysics_cmd::run_multiphysics_command(&preset, &out_dir, &lang),
        Commands::Script { script_file } => script_cmd::run_script_command(&script_file),
        Commands::Heatsink {
            pareto,
            solid,
            fluid,
            n_fins,
            h_fin,
            t_fin,
            t_base,
            u_in,
            q_base,
            t_base_k,
            out_dir,
        } => heatsink_cmd::run_heatsink_command(
            pareto, &solid, &fluid, n_fins, h_fin, t_fin, t_base, u_in, q_base, t_base_k, &out_dir,
        ),
        Commands::GciAuto {
            case,
            grids,
            out_dir,
            lang,
        } => gci_auto_cmd::run_gci_auto_command(&case, &grids, &out_dir, &lang),
        Commands::Euler2d {
            preset,
            mach,
            theta,
            tc,
            polar,
            nx,
            ny,
            flux,
            out_dir,
            lang,
        } => euler2d_cmd::run_euler2d_command(
            &preset,
            mach,
            theta,
            tc,
            polar.as_deref(),
            nx,
            ny,
            &flux,
            &out_dir,
            &lang,
        ),
        Commands::Hx {
            mode,
            hot,
            cold,
            wall,
            length,
            m_dot_hot,
            m_dot_cold,
            t_hot_in,
            t_cold_in,
            nx,
            out_dir,
            lang,
        } => hx_cmd::run_hx_command(
            &mode, &hot, &cold, &wall, length, m_dot_hot, m_dot_cold, t_hot_in, t_cold_in, nx,
            &out_dir, &lang,
        ),
        Commands::Bench { out, include_250k } => bench_cmd::run_bench_command(&out, include_250k),
        Commands::RenderShowcase { out_dir } => showcase_cmd::run_showcase_command(&out_dir),
        Commands::Lbm {
            preset,
            n,
            re,
            ra,
            steps,
            smagorinsky,
            cpu,
            no_vtu,
            out_dir,
        } => lbm_cmd::run_lbm_command(
            &preset,
            n,
            re,
            ra,
            steps,
            smagorinsky,
            cpu,
            no_vtu,
            &out_dir,
        ),
        Commands::Fmg {
            case,
            n,
            re,
            tol,
            out_dir,
        } => fmg_cmd::run_fmg_command(&case, n, re, tol, out_dir.as_deref()),
        Commands::Pod {
            case,
            n,
            snapshots,
            eval,
            extrap,
            modes,
            max_iters,
            tol,
            out_dir,
        } => pod_cmd::run_pod_command(
            &case, n, &snapshots, eval, extrap, modes, max_iters, tol, &out_dir,
        ),
        Commands::Version => {
            println!("ok-cfd {OK_VERSION}");
            println!("license: {OK_LICENSE} (Clean-Room)");
            println!("schema_version: {SCHEMA_VERSION}");
            println!(
                "phase: 31 / v1.4.0 (Thermal D3Q7 GPU-LBM Boussinesq + FVM Full Multigrid FMG + Thermal VTU; builds on Phase 30 v1.3.0, Phase 29 v1.2.0, Phase 28 v1.1.0, Phase 27 v1.0.0, Phase 26 v1.0.0-rc9, Phase 25 v1.0.0-rc8, Phase 24 v1.0.0-rc7, Phase 23 v1.0.0-rc6, Phase 22 v1.0.0-rc5, Phase 21 v1.0.0-rc4, Phase 20 v1.0.0-rc3, Phase 19 v1.0.0-rc2, Phase 18 v1.0.0-rc1, Phase 7 v0.9.1)"
            );
            println!("release_target: v1.4.0 (supersedes release_target: v1.3.0; internal crate version 0.1.0 kept for frozen Phase 0 contract)");
            println!("repository: {}", ok_core::REPO_URL);
            println!("releases: {}", ok_core::PHASE31_RELEASE_URL);
            println!("modules:");
            println!("  ok-core   : implemented (schema, sha256, gci 2D/3D)");
            println!(
                "  ok-mesh   : implemented (SoA/LDU, CSR, 2D/3D/skewed/stretched/BFS, Gmsh v4.1, BVH+rayon)"
            );
            println!(
                "  ok-linalg : implemented (LDU, CSR+rayon, PCG, BiCGSTAB, Jacobi/SGS/AMG, FP32-AMG, RCM, optional wgpu)"
            );
            println!(
                "  ok-fvm    : implemented (WLS+rayon, Barth-Jespersen/Venkatakrishnan, Rhie-Chow)"
            );
            println!(
                "  ok-solver : implemented (SIMPLE+AMG, Boussinesq, PISO, PIMPLE, k-omega SST, GPU-LBM D3Q19 FP16S, POD/ROM)"
            );
            println!("  ok-io     : implemented (ParaView XML .vtu + zlib binary .vtu + .pvd)");
            println!("  ok-mcp    : implemented (JSON-RPC 2.0 stdio, 7 tools, sandbox guard)");
            println!(
                "  ok-cli    : implemented (validate, inspect-mesh, export-vtu, run, gci, lbm, pod, bench, mcp, gpu-info, version)"
            );
            println!("designed_by: Osameh Karimi");
            ExitCode::SUCCESS
        }
    }
}

fn run_gpu_info() -> ExitCode {
    #[cfg(feature = "gpu")]
    {
        match ok_linalg::gpu::GpuContext::try_init() {
            Ok(ctx) => {
                println!("gpu_status: AVAILABLE");
                println!("adapter_name: {}", ctx.info.name);
                println!("vendor_id: 0x{:04x}", ctx.info.vendor);
                println!("device_type: {}", ctx.info.device_type);
                println!("backend: {}", ctx.info.backend);
                println!("shader_f64: {}", ctx.info.supports_shader_f64);
                println!("max_buffer_size: {}", ctx.info.max_buffer_size);
                println!(
                    "max_storage_buffer_binding_size: {}",
                    ctx.info.max_storage_buffer_binding_size
                );
                println!(
                    "safe_vram_budget_bytes: {}",
                    ctx.info.safe_vram_budget_bytes
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                println!("gpu_status: BLOCKED ({err})");
                ExitCode::SUCCESS
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        println!("gpu_status: DISABLED (binary built without --features gpu)");
        ExitCode::SUCCESS
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_solve_case(
    case_file: PathBuf,
    out: PathBuf,
    log_every: Option<usize>,
    backend_raw: String,
    gpu_first: bool,
    profile_raw: String,
    max_threads: Option<usize>,
    csv_out: Option<PathBuf>,
    report_html_out: Option<PathBuf>,
    report_lang_raw: String,
) -> ExitCode {
    let t0 = Instant::now();
    let backend = match ComputeBackend::parse(&backend_raw) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut profile = match PowerProfile::parse(&profile_raw) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    if gpu_first && matches!(profile, PowerProfile::Balanced) {
        profile = PowerProfile::Performance;
    }
    let report_lang = match report_lang_raw.trim().to_ascii_lowercase().as_str() {
        "fa" | "persian" | "rtl" => ReportLang::Fa,
        _ => ReportLang::En,
    };
    let logical_cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    let effective_threads = max_threads.or(if gpu_first {
        Some(2)
    } else {
        Some(profile.recommended_threads(logical_cpus))
    });
    let (active_threads, thread_note) = configure_max_threads(effective_threads);
    println!(
        "[threads] rayon max_threads={active_threads} (profile={}, {thread_note})",
        profile.as_str()
    );

    let (spec, raw_bytes) = match CaseSpec::from_json_file(&case_file) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let digest = sha256_hex(&raw_bytes);

    let mesh_path = {
        let candidate = PathBuf::from(&spec.mesh_path);
        if candidate.is_absolute() || candidate.exists() {
            candidate
        } else if let Some(parent) = case_file.parent() {
            parent.join(&candidate)
        } else {
            candidate
        }
    };

    let mesh = match parse_gmsh_v41_file(&mesh_path) {
        Ok(m) => m,
        Err(err) => {
            eprintln!(
                "FAILED: could not load mesh '{}': {err}",
                mesh_path.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let (mut cfg, bcs) = match SimpleSolver::from_case_spec(&spec, &mesh) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    cfg.log_every = log_every;

    let backend_opts = BackendOptions {
        backend,
        gpu_first,
        max_threads: effective_threads,
    };
    let mut history: Vec<ResidualPoint> = Vec::new();
    let mut progress_cb = |p: SolveProgress| {
        if report_html_out.is_some()
            && (p.iter == 1 || p.iter % 5 == 0 || p.iter == cfg.max_iterations)
        {
            history.push(ResidualPoint {
                iter: p.iter,
                res_u: p.res_u,
                res_v: p.res_v,
                res_p: p.res_p,
                res_t: p.res_t,
                mass_imbalance: p.mass_imbalance,
            });
        }
    };
    let (sol, report, p_iters, backend_used) = match SimpleSolver::solve_with_profile(
        &mesh,
        &bcs,
        &cfg,
        Preconditioner::Amg,
        backend_opts,
        profile,
        None,
        if report_html_out.is_some() {
            Some(&mut progress_cb)
        } else {
            None
        },
        &spec.case_name,
        &digest,
    ) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    if report_html_out.is_some()
        && history
            .last()
            .is_none_or(|last| last.iter != report.iterations)
    {
        history.push(ResidualPoint {
            iter: report.iterations,
            res_u: report.res_u,
            res_v: report.res_v,
            res_p: report.res_p,
            res_t: report.res_t,
            mass_imbalance: report.mass_imbalance,
        });
    }
    println!("[backend] {backend_used} (pressure_iters={p_iters})");

    let mut fields: Vec<CellField<'_>> = vec![
        CellField::Vector {
            name: "velocity",
            x: &sol.velocity.x,
            y: &sol.velocity.y,
            z: &sol.velocity.z,
        },
        CellField::Scalar {
            name: "pressure",
            values: &sol.pressure.values,
        },
    ];
    if let Some(temp) = &sol.temperature {
        fields.push(CellField::Scalar {
            name: "temperature",
            values: &temp.values,
        });
    }

    if let Err(err) = write_vtu(&mesh, &fields, &out) {
        eprintln!("FAILED: {err}");
        return ExitCode::FAILURE;
    }

    if let Some(csv_path) = &csv_out {
        match write_csv_with_profile(
            &mesh,
            &sol.velocity.x,
            &sol.velocity.y,
            &sol.pressure.values,
            sol.temperature.as_ref().map(|t| t.values.as_slice()),
            csv_path,
        ) {
            Ok((main_p, prof_p)) => {
                println!("exported_csv: {}", main_p.display());
                println!("exported_csv_profile: {}", prof_p.display());
            }
            Err(err) => {
                eprintln!("FAILED: CSV export error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Some(html_path) = &report_html_out {
        let q = mesh.inspect_quality();
        let max_u = sol
            .velocity
            .x
            .iter()
            .zip(sol.velocity.y.iter())
            .map(|(&u, &v)| (u * u + v * v).sqrt())
            .fold(0.0_f64, f64::max);
        let bc_lines: Vec<String> = spec
            .boundaries
            .iter()
            .map(|b| format!("{} -> {:?}", b.patch_name, b.kind))
            .collect();
        let fluid_summary = format!(
            "rho={} kg/m^3, mu={} Pa.s, cp={} J/(kg.K), k={} W/(m.K)",
            spec.fluid.density_kg_m3,
            spec.fluid.dynamic_viscosity_pa_s,
            spec.fluid.specific_heat_j_kg_k,
            spec.fluid.thermal_conductivity_w_m_k
        );
        let report_data = HtmlReportData {
            lang: report_lang,
            release_label: "v1.0.0-rc1".to_owned(),
            internal_version: OK_VERSION.to_owned(),
            title: format!("CFD Report: {}", spec.case_name),
            case_name: spec.case_name.clone(),
            case_source: format!("{} (mesh: {})", case_file.display(), mesh_path.display()),
            case_sha256: digest.clone(),
            backend_used: backend_used.clone(),
            fluid_summary,
            bc_lines,
            mesh_n_cells: mesh.n_cells,
            mesh_n_nodes: mesh.n_nodes(),
            mesh_n_internal_faces: mesh.n_internal_faces,
            mesh_n_boundary_faces: mesh.n_boundary_faces,
            mesh_quality_status: q.status.as_str().to_owned(),
            mesh_max_non_orth_deg: q.max_non_orthogonality_deg,
            mesh_max_skewness: q.max_skewness,
            mesh_max_aspect_ratio: q.max_aspect_ratio,
            mesh_gauss_closure_err: q.max_gauss_closure_error,
            iterations: report.iterations,
            elapsed_ms,
            termination: format!("{:?}", report.termination),
            verification: format!("{:?}", report.verdict.verification),
            validation: format!("{:?}", report.verdict.validation),
            res_u: report.res_u,
            res_v: report.res_v,
            res_p: report.res_p,
            res_t: sol.temperature.as_ref().map(|_| report.res_t),
            tol_requested: cfg.residual_tolerance,
            tol_effective: cfg.residual_tolerance,
            mass_imbalance: report.mass_imbalance,
            max_u,
            qoi_summary: format!("cells={} max_u={max_u:.5}", mesh.n_cells),
            y_plus_min: None,
            y_plus_max: None,
            nu_value: None,
            xr_over_h: None,
            history,
            gci: None,
        };
        let prof_ctx = ProfileExtractContext {
            rho: spec.fluid.density_kg_m3,
            mu: spec.fluid.dynamic_viscosity_pa_s,
            u_ref: max_u,
            k_cond: spec.fluid.thermal_conductivity_w_m_k,
            wall_t_hot: None,
            wall_t_cold: None,
            cf_curve: None,
            nu_curve: None,
        };
        let xy_curves = extract_xy_profiles(
            &mesh,
            &sol.velocity.x,
            &sol.velocity.y,
            &sol.pressure.values,
            sol.temperature.as_ref().map(|t| t.values.as_slice()),
            Some(&prof_ctx),
        );
        match write_offline_html_report_with_xy(&report_data, &xy_curves, html_path) {
            Ok(p) => println!("exported_html_report: {}", p.display()),
            Err(err) => {
                eprintln!("FAILED: HTML report export error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    println!("case_name: {}", spec.case_name);
    println!("sha256: {digest}");
    println!("mesh: {}", mesh_path.display());
    println!("n_cells: {}", mesh.n_cells);
    println!("iterations: {}", report.iterations);
    println!("termination: {:?}", report.termination);
    println!("res_u: {:.6e}", report.res_u);
    println!("res_v: {:.6e}", report.res_v);
    println!("res_p: {:.6e}", report.res_p);
    println!("res_t: {:.6e}", report.res_t);
    println!("mass_imbalance: {:.6e}", report.mass_imbalance);
    println!(
        "max_cell_mass_residual: {:.6e}",
        report.max_cell_mass_residual
    );
    println!("verification: {:?}", report.verdict.verification);
    println!("validation: {:?}", report.verdict.validation);
    println!("status: {:?}", report.verdict.overall_status);
    println!("elapsed_ms: {elapsed_ms:.3}");
    println!("exported: {}", out.display());

    if matches!(
        report.termination,
        ok_core::TerminationReason::Converged | ok_core::TerminationReason::MaxIterationsReached
    ) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_inspect_mesh(mesh_path: Option<PathBuf>, structured_2d: Option<Vec<String>>) -> ExitCode {
    let t0 = Instant::now();
    let (source_label, mesh_res): (String, Result<Mesh, String>) = if let Some(args) = structured_2d
    {
        let parsed = (|| -> Result<(usize, usize, f64, f64), String> {
            let nx = args[0]
                .parse::<usize>()
                .map_err(|e| format!("invalid NX '{}': {e}", args[0]))?;
            let ny = args[1]
                .parse::<usize>()
                .map_err(|e| format!("invalid NY '{}': {e}", args[1]))?;
            let lx = args[2]
                .parse::<f64>()
                .map_err(|e| format!("invalid LX '{}': {e}", args[2]))?;
            let ly = args[3]
                .parse::<f64>()
                .map_err(|e| format!("invalid LY '{}': {e}", args[3]))?;
            Ok((nx, ny, lx, ly))
        })();
        match parsed {
            Ok((nx, ny, lx, ly)) => (
                format!("structured_2d ({nx} x {ny}, Lx={lx}, Ly={ly})"),
                generate_rect_2d(nx, ny, lx, ly).map_err(|e| e.to_string()),
            ),
            Err(msg) => {
                eprintln!("FAIL: {msg}");
                return ExitCode::FAILURE;
            }
        }
    } else if let Some(path) = mesh_path {
        (
            path.display().to_string(),
            parse_gmsh_v41_file(&path).map_err(|e| e.to_string()),
        )
    } else {
        eprintln!("FAIL: provide either <mesh_path> or --structured-2d <NX> <NY> <LX> <LY>");
        return ExitCode::FAILURE;
    };

    let mesh = match mesh_res {
        Ok(m) => m,
        Err(err) => {
            eprintln!("FAIL: {err}");
            return ExitCode::FAILURE;
        }
    };

    let report = mesh.inspect_quality();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("source: {source_label}");
    println!("n_nodes: {}", mesh.n_nodes());
    println!("n_cells: {}", mesh.n_cells);
    println!("n_internal_faces: {}", mesh.n_internal_faces);
    println!("n_boundary_faces: {}", mesh.n_boundary_faces);
    println!("patches:");
    for patch in &mesh.patches {
        println!(
            "  {} : {}..{} ({} faces)",
            patch.name,
            patch.start,
            patch.end,
            patch.face_count()
        );
    }
    println!("min_cell_volume: {:.12e}", report.min_cell_volume);
    println!("max_cell_volume: {:.12e}", report.max_cell_volume);
    println!("total_volume: {:.12e}", report.total_volume);
    println!(
        "max_non_orthogonality_deg: {:.6e}",
        report.max_non_orthogonality_deg
    );
    println!("max_skewness: {:.6e}", report.max_skewness);
    println!("max_aspect_ratio: {:.6}", report.max_aspect_ratio);
    println!(
        "max_gauss_closure_error: {:.6e}",
        report.max_gauss_closure_error
    );
    println!("min_s_dot_d: {:.12e}", report.min_s_dot_d);
    println!("elapsed_ms: {elapsed_ms:.3}");
    println!("status: {}", report.status.as_str());

    if report.status == MeshQualityStatus::Fail {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn run_export_vtu(
    mesh_path: Option<PathBuf>,
    nx: Option<usize>,
    ny: Option<usize>,
    lx: Option<f64>,
    ly: Option<f64>,
    out: PathBuf,
) -> ExitCode {
    let mesh = if let Some(path) = mesh_path {
        match parse_gmsh_v41_file(&path) {
            Ok(m) => m,
            Err(err) => {
                eprintln!("FAILED: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else if let (Some(nx), Some(ny), Some(lx), Some(ly)) = (nx, ny, lx, ly) {
        match generate_rect_2d(nx, ny, lx, ly) {
            Ok(m) => m,
            Err(err) => {
                eprintln!("FAILED: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        eprintln!("FAILED: specify either --mesh <path.msh> or --nx --ny --lx --ly");
        return ExitCode::FAILURE;
    };

    // Analytical planar Poiseuille sample field for visual verification in ParaView.
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    for i in 0..mesh.n_nodes() {
        y_min = y_min.min(mesh.nodes_y[i]);
        y_max = y_max.max(mesh.nodes_y[i]);
        x_min = x_min.min(mesh.nodes_x[i]);
        x_max = x_max.max(mesh.nodes_x[i]);
    }
    let height = (y_max - y_min).max(1e-12);
    let length = (x_max - x_min).max(1e-12);
    let u_max = 1.0_f64;

    let mut ux = Vec::with_capacity(mesh.n_cells);
    let uy = vec![0.0_f64; mesh.n_cells];
    let uz = vec![0.0_f64; mesh.n_cells];
    let mut pressure = Vec::with_capacity(mesh.n_cells);

    for c in 0..mesh.n_cells {
        let eta = ((mesh.cell_centers_y[c] - y_min) / height).clamp(0.0, 1.0);
        ux.push(4.0 * u_max * eta * (1.0 - eta));
        let xi = ((mesh.cell_centers_x[c] - x_min) / length).clamp(0.0, 1.0);
        pressure.push(1.0 - xi);
    }

    let fields = [
        CellField::Scalar {
            name: "cell_volume",
            values: &mesh.cell_volumes,
        },
        CellField::Scalar {
            name: "pressure",
            values: &pressure,
        },
        CellField::Vector {
            name: "velocity",
            x: &ux,
            y: &uy,
            z: &uz,
        },
    ];

    if let Err(err) = write_vtu(&mesh, &fields, &out) {
        eprintln!("FAILED: {err}");
        return ExitCode::FAILURE;
    }

    println!("PASS");
    println!("exported: {}", out.display());
    println!("n_cells: {}", mesh.n_cells);
    println!("n_points: {}", mesh.n_nodes());
    ExitCode::SUCCESS
}
