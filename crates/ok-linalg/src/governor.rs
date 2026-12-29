//! Clean-Room Hardware-Aware **`ComputeGovernor`** (`crates/ok-linalg/src/governor.rs`):
//!
//! Replaces static `n_cells < 50_000` routing with real hardware detection, 3 user power
//! profiles (`Eco`, `Balanced`, `Performance`), a `< 250 ms` SpMV/PCG calibration micro-benchmark
//! cached in `ok-cfd-workspace/hw_profile.json`, pre-solve RAM/VRAM estimation, transparent
//! `k-omega SST` policy, runtime GPU->CPU adaptive fallback, and live telemetry (`iter/s`,
//! `cells/s`, `ETA`, RAM). Zero external crates added (`Cargo.lock` unchanged).

use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::{
    ComputeBackend, CsrMatrix, LduMatrix, LinearSolverWorkspace, Preconditioner, SolveParams,
};

/// User-selectable hardware & acoustics compute profile (`--profile eco|balanced|perf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerProfile {
    /// Quiet/cool laptop mode: `max(1, cores/4..=2)` CPU threads, prefers quiet CPU execution.
    Eco,
    /// Default balanced mode: `max(1, cores*3/4)` threads, calibrated CPU/GPU auto routing.
    #[default]
    Balanced,
    /// Maximum throughput mode: all logical cores + aggressive GPU mixed-precision routing.
    Performance,
}

impl PowerProfile {
    pub const ALL: [Self; 3] = [Self::Eco, Self::Balanced, Self::Performance];

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eco" | "quiet" | "low" => Ok(Self::Eco),
            "balanced" | "bal" | "auto" | "default" => Ok(Self::Balanced),
            "perf" | "performance" | "max" | "high" => Ok(Self::Performance),
            other => Err(format!(
                "invalid compute profile '{other}' (expected 'eco', 'balanced', or 'perf')"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eco => "eco",
            Self::Balanced => "balanced",
            Self::Performance => "perf",
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Eco => "Eco / Quiet",
            Self::Balanced => "Balanced",
            Self::Performance => "Performance",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Eco => "اقتصادی",
            Self::Balanced => "متعادل",
            Self::Performance => "حداکثر توان",
        }
    }

    /// Compute recommended CPU thread count for this profile given `logical_cores`.
    #[must_use]
    pub fn recommended_threads(self, logical_cores: usize) -> usize {
        let cores = logical_cores.max(1);
        match self {
            Self::Eco => (cores / 4).clamp(1, 2),
            Self::Balanced => ((cores * 3) / 4).max(1),
            Self::Performance => cores,
        }
    }
}

/// Workload classification influencing safe backend routing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SolverWorkloadKind {
    #[default]
    LaminarSimple,
    TurbulentSst,
    TransientPimple,
    ConjugateHeat,
}

/// Detected host CPU and GPU hardware capabilities (honest live query, never fabricated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareSnapshot {
    pub cpu_name: String,
    pub logical_cores: usize,
    pub gpu_available: bool,
    pub gpu_name: String,
    pub gpu_device_type: String,
    pub gpu_backend: String,
    pub shader_f64: bool,
    pub total_vram_bytes: u64,
    pub safe_vram_budget_bytes: u64,
}

impl HardwareSnapshot {
    /// Detect real host CPU core count, CPU identifier, and optional `wgpu` GPU adapter metadata.
    #[must_use]
    pub fn detect() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cpu_name = std::env::var("PROCESSOR_IDENTIFIER")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{logical_cores}-thread CPU"));

        #[cfg(feature = "gpu")]
        {
            match crate::gpu::GpuContext::try_init() {
                Ok(ctx) => Self {
                    cpu_name,
                    logical_cores,
                    gpu_available: true,
                    gpu_name: ctx.info.name,
                    gpu_device_type: ctx.info.device_type,
                    gpu_backend: ctx.info.backend,
                    shader_f64: ctx.info.supports_shader_f64,
                    total_vram_bytes: ctx.info.total_vram_bytes,
                    safe_vram_budget_bytes: ctx.info.safe_vram_budget_bytes,
                },
                Err(_) => Self {
                    cpu_name,
                    logical_cores,
                    gpu_available: false,
                    gpu_name: "None (CPU fallback)".to_owned(),
                    gpu_device_type: "Cpu".to_owned(),
                    gpu_backend: "CPU".to_owned(),
                    shader_f64: false,
                    total_vram_bytes: 0,
                    safe_vram_budget_bytes: 0,
                },
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            Self {
                cpu_name,
                logical_cores,
                gpu_available: false,
                gpu_name: "Disabled (built without --features gpu)".to_owned(),
                gpu_device_type: "Cpu".to_owned(),
                gpu_backend: "CPU".to_owned(),
                shader_f64: false,
                total_vram_bytes: 0,
                safe_vram_budget_bytes: 0,
            }
        }
    }
}

/// Pre-solve host RAM and GPU VRAM footprint estimate preventing OOM before allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryEstimate {
    pub ram_bytes: u64,
    pub vram_bytes: u64,
    pub fits_vram: bool,
}

impl MemoryEstimate {
    /// Estimate total solver RAM (fields, LDU matrices, AMG hierarchy, gradients) and
    /// GPU resident CSR/Krylov VRAM footprint for `(n_cells, n_internal_faces)`.
    #[must_use]
    pub fn estimate(n_cells: usize, n_internal_faces: usize, safe_vram_budget: u64) -> Self {
        let nc = n_cells as u64;
        let nf = n_internal_faces.max(n_cells * 2) as u64;
        // CPU f64 fields + LDU + WLS + AMG (~2.2 KB/cell typical upper bound)
        let ram_bytes = nc
            .saturating_mul(1_600)
            .saturating_add(nf.saturating_mul(96));
        // GPU f32 CSR (nnz = nc + 2*nf: 8 bytes/nnz) + 10 f32 vectors (40 bytes/cell) + row_ptr
        let nnz = nc.saturating_add(nf.saturating_mul(2));
        let vram_bytes = nnz
            .saturating_mul(8)
            .saturating_add(nc.saturating_mul(56))
            .saturating_add(4 * 1024 * 1024);
        let safe_cap = (safe_vram_budget as f64 * 0.80) as u64;
        let fits_vram = safe_vram_budget > 0 && vram_bytes <= safe_cap;
        Self {
            ram_bytes,
            vram_bytes,
            fits_vram,
        }
    }
}

/// Empirical micro-benchmark calibration cached to `ok-cfd-workspace/hw_profile.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationProfile {
    pub schema_version: u32,
    pub profile: PowerProfile,
    pub hw: HardwareSnapshot,
    /// Measured CPU SpMV/PCG throughput in million cells/s.
    pub cpu_mcells_per_s: f64,
    /// Measured GPU SpMV/PCG throughput in million cells/s (`0.0` if no GPU).
    pub gpu_mcells_per_s: f64,
    /// Measured one-shot GPU dispatch + sync overhead [ms].
    pub gpu_overhead_ms: f64,
    /// Empirical cell count break-even where GPU beats CPU AMG (`usize::MAX` if CPU-only).
    pub crossover_cells: usize,
    /// Actual calibration wall-clock duration [ms].
    pub calibration_ms: f64,
    /// `true` when loaded from disk cache rather than freshly benchmarked.
    pub loaded_from_cache: bool,
}

impl CalibrationProfile {
    /// Run a fast (`< 250 ms`) empirical SpMV/PCG calibration micro-benchmark for `(hw, profile)`.
    #[must_use]
    pub fn calibrate(hw: HardwareSnapshot, profile: PowerProfile) -> Self {
        let t_start = Instant::now();
        // Build a compact 48x48 (2,304 cells) 5-point SPD Laplacian for fast < 250 ms calibration.
        let nx = 48_usize;
        let ny = 48_usize;
        let (mat, owners, neighbors) = build_laplacian_2d(nx, ny);
        let nc = mat.n_cells;
        let csr = CsrMatrix::from_ldu(&mat, &owners, &neighbors);

        // 1. CPU SpMV + PCG timing
        let x_in = vec![1.0_f64; nc];
        let mut y_out = vec![0.0_f64; nc];
        let reps_cpu = 24_usize;
        let t_cpu = Instant::now();
        for _ in 0..reps_cpu {
            csr.matvec(&x_in, &mut y_out);
        }
        let cpu_spmv_s = t_cpu.elapsed().as_secs_f64().max(1e-6);
        let cpu_mcells_per_s = (nc * reps_cpu) as f64 / (cpu_spmv_s * 1e6);

        // Quick CPU AMG-PCG sanity timing
        let mut ws = LinearSolverWorkspace::new(nc, &owners, &neighbors);
        ws.build_amg(&mat, &owners, &neighbors);
        let mut sol = vec![0.0_f64; nc];
        let t_amg = Instant::now();
        let _ = ws.solve_pcg(
            &mat,
            &owners,
            &neighbors,
            &mut sol,
            SolveParams {
                precond: Preconditioner::Amg,
                rel_tol: 1e-4,
                abs_tol: 1e-12,
                max_iters: 20,
            },
        );
        let cpu_amg_ms = t_amg.elapsed().as_secs_f64() * 1000.0;

        let cpu_micro_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        // 2. GPU micro-benchmark when GPU adapter is available (timed excluding one-time driver init)
        let (gpu_mcells_per_s, gpu_overhead_ms, gpu_micro_ms, crossover_cells) =
            calibrate_gpu_micro(&hw, &csr, nc, cpu_mcells_per_s, cpu_amg_ms);

        Self {
            schema_version: 1,
            profile,
            hw,
            cpu_mcells_per_s,
            gpu_mcells_per_s,
            gpu_overhead_ms,
            crossover_cells,
            calibration_ms: cpu_micro_ms + gpu_micro_ms,
            loaded_from_cache: false,
        }
    }

    /// Serialize cleanly to deterministic JSON (zero external serializer dependency).
    #[must_use]
    pub fn to_json(&self) -> String {
        let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
        let xover_str = if self.crossover_cells == usize::MAX {
            "null".to_owned()
        } else {
            self.crossover_cells.to_string()
        };
        format!(
            "{{\n  \"schema_version\": {},\n  \"profile\": \"{}\",\n  \"cpu_name\": \"{}\",\n  \"logical_cores\": {},\n  \"gpu_available\": {},\n  \"gpu_name\": \"{}\",\n  \"gpu_device_type\": \"{}\",\n  \"gpu_backend\": \"{}\",\n  \"shader_f64\": {},\n  \"total_vram_bytes\": {},\n  \"safe_vram_budget_bytes\": {},\n  \"cpu_mcells_per_s\": {:.4},\n  \"gpu_mcells_per_s\": {:.4},\n  \"gpu_overhead_ms\": {:.4},\n  \"crossover_cells\": {xover_str},\n  \"calibration_ms\": {:.2}\n}}\n",
            self.schema_version,
            self.profile.as_str(),
            esc(&self.hw.cpu_name),
            self.hw.logical_cores,
            self.hw.gpu_available,
            esc(&self.hw.gpu_name),
            esc(&self.hw.gpu_device_type),
            esc(&self.hw.gpu_backend),
            self.hw.shader_f64,
            self.hw.total_vram_bytes,
            self.hw.safe_vram_budget_bytes,
            self.cpu_mcells_per_s,
            self.gpu_mcells_per_s,
            self.gpu_overhead_ms,
            self.calibration_ms
        )
    }

    /// Parse cached `hw_profile.json` if hardware signature and schema match.
    #[must_use]
    pub fn from_json_if_matching(
        raw: &str,
        hw: &HardwareSnapshot,
        profile: PowerProfile,
    ) -> Option<Self> {
        let get_str = |key: &str| -> Option<String> {
            let pat = format!("\"{key}\": \"");
            let start = raw.find(&pat)? + pat.len();
            let rest = &raw[start..];
            let end = rest.find('"')?;
            Some(rest[..end].to_owned())
        };
        let get_num = |key: &str| -> Option<f64> {
            let pat = format!("\"{key}\": ");
            let start = raw.find(&pat)? + pat.len();
            let rest = raw[start..].trim_start();
            let end = rest.find([',', '\n', '\r', '}']).unwrap_or(rest.len());
            rest[..end].trim().parse::<f64>().ok()
        };

        if get_str("profile")? != profile.as_str() {
            return None;
        }
        if get_num("logical_cores")? as usize != hw.logical_cores {
            return None;
        }
        if get_str("gpu_name")? != hw.gpu_name {
            return None;
        }
        let cpu_mcells_per_s = get_num("cpu_mcells_per_s")?;
        let gpu_mcells_per_s = get_num("gpu_mcells_per_s")?;
        let gpu_overhead_ms = get_num("gpu_overhead_ms")?;
        let calibration_ms = get_num("calibration_ms").unwrap_or(0.0);
        let crossover_cells = get_num("crossover_cells")
            .map(|v| v.max(1.0) as usize)
            .unwrap_or(usize::MAX);

        Some(Self {
            schema_version: 1,
            profile,
            hw: hw.clone(),
            cpu_mcells_per_s,
            gpu_mcells_per_s,
            gpu_overhead_ms,
            crossover_cells,
            calibration_ms,
            loaded_from_cache: true,
        })
    }

    /// Load cached `hw_profile.json` or execute fresh `< 250 ms` calibration and save it.
    pub fn load_or_calibrate(
        cache_path: Option<&Path>,
        profile: PowerProfile,
        force_recalibrate: bool,
    ) -> Self {
        let hw = HardwareSnapshot::detect();
        if !force_recalibrate {
            if let Some(p) = cache_path {
                if let Ok(raw) = fs::read_to_string(p) {
                    if let Some(cached) = Self::from_json_if_matching(&raw, &hw, profile) {
                        return cached;
                    }
                }
            }
        }
        let fresh = Self::calibrate(hw, profile);
        if let Some(p) = cache_path {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(p, fresh.to_json());
        }
        fresh
    }
}

/// Complete transparent decision emitted by [`ComputeGovernor::decide`].
#[derive(Debug, Clone, PartialEq)]
pub struct GovernorDecision {
    pub profile: PowerProfile,
    pub selected_backend: ComputeBackend,
    pub recommended_threads: usize,
    pub effective_crossover_cells: usize,
    pub memory: MemoryEstimate,
    pub reason_en: String,
    pub reason_fa: String,
    pub fallback_triggered: bool,
}

/// Runtime live telemetry snapshot (`iter/s`, `cells/s`, `ETA`, RAM).
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeTelemetry {
    pub iters_per_sec: f64,
    pub cells_per_sec: f64,
    pub eta_secs: f64,
    pub ram_mb: f64,
    pub summary_en: String,
    pub summary_fa: String,
}

impl RuntimeTelemetry {
    #[must_use]
    pub fn compute(
        iter: usize,
        max_iters: usize,
        n_cells: usize,
        elapsed_secs: f64,
        decision: &GovernorDecision,
        gpu_name: &str,
    ) -> Self {
        let dt = elapsed_secs.max(1e-3);
        let iters_per_sec = iter as f64 / dt;
        let cells_per_sec = iters_per_sec * n_cells as f64;
        let rem = max_iters.saturating_sub(iter) as f64;
        let eta_secs = if iters_per_sec > 1e-6 {
            rem / iters_per_sec
        } else {
            0.0
        };
        let ram_mb = decision.memory.ram_bytes as f64 / (1024.0 * 1024.0);
        let xover = if decision.effective_crossover_cells == usize::MAX {
            "CPU-only".to_owned()
        } else {
            format!("{}k", decision.effective_crossover_cells / 1000)
        };
        let summary_en = format!(
            "{} ({}t) | {:.1} iter/s | {:.2}M cells/s | ETA {:.1}s | RAM ~{:.1} MB | GPU: {gpu_name} | xover={xover}",
            decision.profile.label_en(),
            decision.recommended_threads,
            iters_per_sec,
            cells_per_sec / 1e6,
            eta_secs,
            ram_mb
        );
        let summary_fa = format!(
            "پروفایل {} ({} ترد) | {:.1} iter/s | ETA {:.1}s | RAM ~{:.1} MB | نقطه سر‌به‌سر={xover}",
            decision.profile.label_fa(),
            decision.recommended_threads,
            iters_per_sec,
            eta_secs,
            ram_mb
        );
        Self {
            iters_per_sec,
            cells_per_sec,
            eta_secs,
            ram_mb,
            summary_en,
            summary_fa,
        }
    }
}

/// Hardware-aware scheduler orchestrating CPU threads, GPU crossover, VRAM safety, and fallback.
#[derive(Debug, Clone)]
pub struct ComputeGovernor {
    pub cal: CalibrationProfile,
    pub runtime_gpu_failed: bool,
    pub last_fallback_reason: Option<String>,
}

impl ComputeGovernor {
    /// Initialize governor from cached `hw_profile.json` (or run `< 250 ms` micro-benchmark).
    #[must_use]
    pub fn init(cache_path: Option<&Path>, profile: PowerProfile, force_recalibrate: bool) -> Self {
        Self {
            cal: CalibrationProfile::load_or_calibrate(cache_path, profile, force_recalibrate),
            runtime_gpu_failed: false,
            last_fallback_reason: None,
        }
    }

    /// Construct from an explicit calibration profile (useful for unit tests and simulations).
    #[must_use]
    pub fn from_calibration(cal: CalibrationProfile) -> Self {
        Self {
            cal,
            runtime_gpu_failed: false,
            last_fallback_reason: None,
        }
    }

    /// Effective profile-adjusted GPU crossover threshold.
    #[must_use]
    pub fn effective_crossover_cells(&self) -> usize {
        if self.cal.crossover_cells == usize::MAX || !self.cal.hw.gpu_available {
            return usize::MAX;
        }
        match self.cal.profile {
            PowerProfile::Eco => self.cal.crossover_cells.saturating_mul(2),
            PowerProfile::Balanced => self.cal.crossover_cells,
            PowerProfile::Performance => {
                ((self.cal.crossover_cells as f64 * 0.60) as usize).max(12_000)
            }
        }
    }

    /// Decide backend (`Cpu` vs `Gpu`), thread budget, and clear bilingual justification.
    #[must_use]
    pub fn decide(
        &self,
        requested: ComputeBackend,
        workload: SolverWorkloadKind,
        n_cells: usize,
        n_internal_faces: usize,
    ) -> GovernorDecision {
        let threads = self
            .cal
            .profile
            .recommended_threads(self.cal.hw.logical_cores);
        let memory = MemoryEstimate::estimate(
            n_cells,
            n_internal_faces,
            self.cal.hw.safe_vram_budget_bytes,
        );
        let eff_xover = self.effective_crossover_cells();

        if self.runtime_gpu_failed {
            let detail = self
                .last_fallback_reason
                .as_deref()
                .unwrap_or("runtime GPU error");
            return GovernorDecision {
                profile: self.cal.profile,
                selected_backend: ComputeBackend::Cpu,
                recommended_threads: threads,
                effective_crossover_cells: eff_xover,
                memory,
                reason_en: format!(
                    "CPU f64 AMG (Runtime Adaptive Fallback after GPU error: {detail})"
                ),
                reason_fa: format!("CPU f64 AMG (بازگشت ایمن پس از خطای GPU: {detail})"),
                fallback_triggered: true,
            };
        }

        if matches!(requested, ComputeBackend::Cpu) {
            return GovernorDecision {
                profile: self.cal.profile,
                selected_backend: ComputeBackend::Cpu,
                recommended_threads: threads,
                effective_crossover_cells: eff_xover,
                memory,
                reason_en: format!(
                    "CPU f64 AMG ({} profile, {threads} threads — user selected CPU)",
                    self.cal.profile.label_en()
                ),
                reason_fa: format!(
                    "CPU f64 AMG (پروفایل {}، {threads} ترد — انتخاب دستی CPU)",
                    self.cal.profile.label_fa()
                ),
                fallback_triggered: false,
            };
        }

        if !self.cal.hw.gpu_available {
            return GovernorDecision {
                profile: self.cal.profile,
                selected_backend: ComputeBackend::Cpu,
                recommended_threads: threads,
                effective_crossover_cells: eff_xover,
                memory,
                reason_en: format!("CPU f64 AMG (no wgpu GPU adapter; {threads} threads)"),
                reason_fa: format!("CPU f64 AMG (آداپتور GPU در دسترس نیست؛ {threads} ترد)"),
                fallback_triggered: matches!(requested, ComputeBackend::Gpu),
            };
        }

        if !memory.fits_vram {
            let need_mb = memory.vram_bytes as f64 / (1024.0 * 1024.0);
            let cap_mb = self.cal.hw.safe_vram_budget_bytes as f64 / (1024.0 * 1024.0);
            return GovernorDecision {
                profile: self.cal.profile,
                selected_backend: ComputeBackend::Cpu,
                recommended_threads: threads,
                effective_crossover_cells: eff_xover,
                memory,
                reason_en: format!(
                    "CPU f64 AMG (VRAM guard: need ~{need_mb:.0} MB > 80% of {cap_mb:.0} MB cap)"
                ),
                reason_fa: format!(
                    "CPU f64 AMG (محافظ VRAM: نیاز ~{need_mb:.0} MB فراتر از سقف ایمن {cap_mb:.0} MB)"
                ),
                fallback_triggered: true,
            };
        }

        if matches!(requested, ComputeBackend::Auto)
            && matches!(workload, SolverWorkloadKind::TurbulentSst)
        {
            return GovernorDecision {
                profile: self.cal.profile,
                selected_backend: ComputeBackend::Cpu,
                recommended_threads: threads,
                effective_crossover_cells: eff_xover,
                memory,
                reason_en: format!(
                    "CPU f64 AMG (k-ω SST policy in Auto keeps tight f64 coupling; {threads}t)"
                ),
                reason_fa: format!(
                    "مدل توربولانس k-ω SST: CPU f64 AMG (حالت خودکار روی دقت f64؛ {threads} ترد)"
                ),
                fallback_triggered: false,
            };
        }

        if matches!(requested, ComputeBackend::Gpu) || n_cells >= eff_xover {
            return GovernorDecision {
                profile: self.cal.profile,
                selected_backend: ComputeBackend::Gpu,
                recommended_threads: threads,
                effective_crossover_cells: eff_xover,
                memory,
                reason_en: format!(
                    "{} resident Jacobi-PCG f32+f64 ({}, n={n_cells} >= xover={eff_xover})",
                    self.cal.hw.gpu_name,
                    self.cal.profile.label_en()
                ),
                reason_fa: format!(
                    "GPU {} ({}، {n_cells} سلول >= نقطه سر‌به‌سر {eff_xover})",
                    self.cal.hw.gpu_name,
                    self.cal.profile.label_fa()
                ),
                fallback_triggered: false,
            };
        }

        let small_mesh_fa = if n_cells < 50_000 {
            format!("مش کوچک کمتر از 50,000 سلول؛ سر‌به‌سر کالیبره‌شده {eff_xover}")
        } else {
            format!("{n_cells} سلول کمتر از سر‌به‌سر کالیبره‌شده {eff_xover}")
        };
        GovernorDecision {
            profile: self.cal.profile,
            selected_backend: ComputeBackend::Cpu,
            recommended_threads: threads,
            effective_crossover_cells: eff_xover,
            memory,
            reason_en: format!(
                "CPU (f64, Amg) — auto/gpu-first threshold ({} {threads}t, n={n_cells} < calibrated xover={eff_xover})",
                self.cal.profile.label_en()
            ),
            reason_fa: format!(
                "CPU f64 AMG — پروفایل {} ({threads} ترد)؛ {small_mesh_fa}",
                self.cal.profile.label_fa()
            ),
            fallback_triggered: false,
        }
    }

    /// Record a live GPU runtime error (driver reset, OOM, or `NaN`), enabling automatic
    /// continuation on CPU `f64 AMG` and returning a clear bilingual log line for `ConsoleDock`.
    pub fn record_runtime_gpu_fallback(&mut self, err: &str) -> (String, String) {
        self.runtime_gpu_failed = true;
        self.last_fallback_reason = Some(err.to_owned());
        (
            format!(
                "Adaptive Fallback: GPU failed ({err}); continuing automatically on CPU f64 AMG."
            ),
            format!("بازگشت خودکار: خطای GPU ({err})؛ ادامهٔ حل بدون توقف روی CPU f64 AMG."),
        )
    }
}

/// Execute a closure inside a bounded local `rayon` thread pool of `threads` workers.
pub fn run_in_thread_pool<R: Send, F: FnOnce() -> R + Send>(threads: usize, f: F) -> R {
    if let Ok(pool) = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
    {
        pool.install(f)
    } else {
        f()
    }
}

/// Build a canonical 2D 5-point Dirichlet SPD Laplacian (`nx x ny`) for calibration & `ok-cfd bench`.
#[must_use]
pub fn build_laplacian_2d(nx: usize, ny: usize) -> (LduMatrix, Vec<usize>, Vec<usize>) {
    let nc = nx * ny;
    let mut owners = Vec::with_capacity(2 * nc);
    let mut neighbors = Vec::with_capacity(2 * nc);
    for j in 0..ny {
        for i in 0..nx {
            let p = j * nx + i;
            if i + 1 < nx {
                owners.push(p);
                neighbors.push(p + 1);
            }
            if j + 1 < ny {
                owners.push(p);
                neighbors.push(p + nx);
            }
        }
    }
    let ni = owners.len();
    let mut mat = LduMatrix::new(nc, ni);
    for f in 0..ni {
        let p = owners[f];
        let n = neighbors[f];
        mat.diag[p] += 1.0;
        mat.diag[n] += 1.0;
        mat.upper[f] = -1.0;
        mat.lower[f] = -1.0;
    }
    for j in 0..ny {
        for i in 0..nx {
            let p = j * nx + i;
            let on_bnd = i == 0 || i + 1 == nx || j == 0 || j + 1 == ny;
            if on_bnd {
                mat.diag[p] += 2.0;
            }
            let x = (i as f64 + 0.5) / nx as f64;
            let y = (j as f64 + 0.5) / ny as f64;
            mat.rhs[p] =
                (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin() / nc as f64;
        }
    }
    (mat, owners, neighbors)
}

#[cfg(feature = "gpu")]
fn calibrate_gpu_micro(
    hw: &HardwareSnapshot,
    csr: &CsrMatrix,
    nc: usize,
    cpu_mcells_per_s: f64,
    cpu_amg_ms: f64,
) -> (f64, f64, f64, usize) {
    if !hw.gpu_available {
        return (0.0, 0.0, 0.0, usize::MAX);
    }
    let Ok(ctx) = crate::gpu::GpuContext::try_init() else {
        return (0.0, 0.0, 0.0, usize::MAX);
    };
    let t_gpu_micro = Instant::now();
    let mut gpu_mcells_per_s = 0.0_f64;
    let mut gpu_overhead_ms = 0.0_f64;
    let mut crossover_cells = usize::MAX;
    if let Ok(gmat) = ctx.upload_csr(csr, 0.8) {
        let xf = vec![1.0_f32; nc];
        let mut yf = vec![0.0_f32; nc];
        let gpu_reps = 10_usize;
        if let Ok(timing) = ctx.spmv_timed(&gmat, &xf, &mut yf, gpu_reps) {
            gpu_overhead_ms = (timing.upload_ms + timing.readback_ms).max(0.05);
            let k_s = (timing.kernel_ms / 1000.0).max(1e-6);
            gpu_mcells_per_s = (nc * gpu_reps) as f64 / (k_s * 1e6);
            let ratio = (cpu_mcells_per_s / gpu_mcells_per_s.max(1e-3)).clamp(0.1, 4.0);
            let base_xover = if hw.gpu_device_type.contains("Discrete") {
                ((42_000.0 * ratio) + gpu_overhead_ms * 8_000.0 + cpu_amg_ms * 1_500.0) as usize
            } else {
                ((95_000.0 * ratio) + gpu_overhead_ms * 12_000.0) as usize
            };
            crossover_cells = base_xover.clamp(16_000, 220_000);
        }
    }
    let gpu_micro_ms = t_gpu_micro.elapsed().as_secs_f64() * 1000.0;
    (
        gpu_mcells_per_s,
        gpu_overhead_ms,
        gpu_micro_ms,
        crossover_cells,
    )
}

#[cfg(not(feature = "gpu"))]
fn calibrate_gpu_micro(
    _hw: &HardwareSnapshot,
    _csr: &CsrMatrix,
    _nc: usize,
    _cpu_mcells_per_s: f64,
    _cpu_amg_ms: f64,
) -> (f64, f64, f64, usize) {
    (0.0, 0.0, 0.0, usize::MAX)
}
