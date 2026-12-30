<p align="center">
  <img src="assets/ok-cfd-banner.svg" alt="OK · ok-cfd — Clean-Room, Single-Binary, Offline-First Rust CFD Workbench" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Osameh2002/ok-cfd/releases/latest"><img src="https://img.shields.io/badge/Download-Latest%20Release-16A34A?style=for-the-badge&logo=github&logoColor=white" alt="Download Latest Release" /></a>
  <a href="https://github.com/Osameh2002/ok-cfd/releases"><img src="https://img.shields.io/github/v/release/Osameh2002/ok-cfd?include_prereleases&style=for-the-badge&color=0EA5E9&label=Release" alt="Latest Release" /></a>
</p>

<p align="center">
  <a href="https://github.com/Osameh2002/ok-cfd/stargazers"><img src="https://img.shields.io/github/stars/Osameh2002/ok-cfd?style=flat-square&color=EAB308" alt="GitHub stars" /></a>
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22C55E?style=flat-square" alt="License MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/offline-100%25%20single%20binary-0284C7?style=flat-square" alt="100% Offline single binary" />
  <img src="https://img.shields.io/badge/language-Rust-F97316?style=flat-square&logo=rust&logoColor=white" alt="Written in Rust" />
</p>

**Computational fluid dynamics shouldn't require a license server, a multi-gigabyte install, or a workstation cluster.**

**OK (`ok-cfd`)** is a clean-room, single-binary CFD workbench written in Rust. It is built for mechanical engineering students, educators, and researchers who want fast, verifiable, offline-first simulation tools that run cleanly on everyday laptops—without vendor lock-in, copyleft friction, or slow downloads.

### Download & Run

1. **Download** the archive from the [**Latest Release**](https://github.com/Osameh2002/ok-cfd/releases/latest) (or browse all releases and pre-releases on the [**Releases page**](https://github.com/Osameh2002/ok-cfd/releases)), along with `SHA256SUMS.txt` if you want to verify integrity.
2. **Extract** the folder anywhere on your computer. The GUI workbench, CPU/GPU solvers, CLI, and MCP server all live inside one portable executable (`ok-cfd.exe`).
3. **Launch `ok-cfd.exe`** with a double-click to open the bilingual **EN / FA** Studio interface, or invoke it from a terminal for headless scripts and automation.

---

### See It in Action

<p align="center">
  <img src="assets/ok-cfd-cavity-en.png" alt="ok-cfd Studio English interface showing lid-driven cavity flow (Re = 100) velocity contour, vectors, and live log10 convergence plot" width="95%" />
  <br>
  <sub><i>Lid-driven cavity flow (<code>Re = 100</code>) in <b>ok-cfd Studio</b> — velocity magnitude contour, vector overlay, and live log<sub>10</sub> convergence.</i></sub>
</p>

<details>
<summary><b>More Studio Screenshots — Bilingual EN / FA &amp; Materials / CHT</b></summary>
<br>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/ok-cfd-materials-en.png" alt="ok-cfd Studio English interface showing Materials and conjugate heat transfer dialog over a De Vahl Davis mesh" width="100%" />
      <br><sub><b>English UI</b> — Materials &amp; CHT dialog over a De Vahl Davis mesh</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/ok-cfd-bfs-fa.png" alt="ok-cfd Studio Persian interface showing backward-facing step k-omega SST flow (Re = 10000) with Materials dialog and live convergence" width="100%" />
      <br><sub><b>Persian (فارسی) UI</b> — Backward-facing step <code>k-ω SST</code> (<code>Re = 10000</code>) with live convergence</sub>
    </td>
  </tr>
</table>

</details>

---

### Design Principles

- **Offline-first &amp; self-contained:** Everything runs locally from a single binary. Built-in parametric 2D geometry and mesh generators remove the need for external meshers on standard cases, while still accepting external `.msh` files when you need them.
- **Fast on everyday hardware:** Automatic CPU/GPU routing keeps smaller meshes on double-precision CPU solvers (`f64` with aggregation `AMG` and `rayon` parallelism) and offloads larger meshes to GPU-accelerated `wgpu` (`Vulkan` / `DX12`) solvers with safe VRAM limits.
- **Verifiable by default:** Analytical `XY` profiles, CSV exports, and offline printable HTML reports (with inline SVG plots) are generated from a single source of truth—no drifting spreadsheets or hand-copied numbers.
- **Honest about validation:** Benchmarks are reported transparently against primary public datasets (`NASA TMR` / literature) with strict tolerances and clear status labels (`PASS`, `CodeToCodeParity`, `OutOfTolerance`, `PENDING_PRIMARY_SOURCE`, or `BLOCKED`)—never inflated or hidden.
- **Bilingual &amp; automation-ready:** Full **English / Persian (`EN / FA`)** desktop workbench (`egui` + `wgpu`), paired with a scriptable CLI and a sandboxed pure-Rust `stdio` **MCP server** for AI-assisted engineering workflows.
- **Clean-room &amp; permissively licensed:** Written from scratch exclusively from public CFD textbooks and peer-reviewed papers under **`MIT OR Apache-2.0`**, with zero `GPL`/`LGPL`/`AGPL` dependencies and zero `tokio` in the dependency tree.

---

### Technical Reference

<details>
<summary><b>⚡ CLI, MCP &amp; Building from Source</b></summary>
<br>

#### Common CLI Commands

```powershell
# Launch the Studio desktop workbench (or double-click ok-cfd.exe)
.\ok-cfd.exe gui
.\ok-cfd.exe --smoke-test

# Run a case template with ParaView VTU, Excel-ready CSV, and offline HTML report
.\ok-cfd.exe run examples\student_templates\01_pipe_channel_laminar.json `
  --out tmp\channel.vtu --csv tmp\channel.csv --report-html tmp\channel_fa.html --lang fa

# Run benchmark validation and GCI audits
.\ok-cfd.exe validate-tier2 --run-bfs

# Start the sandboxed MCP stdio server
.\ok-cfd.exe mcp --workspace-root .\ok-cfd-workspace
```

Available subcommands include `gui`, `run`, `gci`, `validate-tier2`, `mcp`, `validate`, `inspect-mesh`, `export-vtu`, `gpu-info`, `version`, and `--smoke-test`. Double-clicking `ok-cfd.exe` without arguments opens the GUI directly without spawning an empty console window.

#### Building from Source

Requires a current Rust toolchain (`cargo`):

```bash
git clone https://github.com/Osameh2002/ok-cfd.git
cd ok-cfd
cargo build --release -p ok-cli
```

</details>

<details>
<summary><b>🧱 Architecture Overview</b></summary>
<br>

The workspace is split into focused Rust crates under `crates/`:

| Crate | Role |
| --- | --- |
| `crates/ok-core` | Strict `CaseSpec` schema, SI unit checks, `SHA-256` provenance, `GCI` uncertainty estimation, and benchmark comparators |
| `crates/ok-mesh` | SoA/LDU topology, Gmsh `.msh` parser, built-in parametric 2D meshers (`Nozzle/Diffuser`, `90° Elbow`, `Channel + Block`, `BFS`), and BVH wall distance |
| `crates/ok-linalg` | Sparse linear algebra (`PCG`, `BiCGSTAB`, Jacobi/SGS, aggregation `AMG`) and optional `wgpu` GPU-resident solvers |
| `crates/ok-fvm` | Collocated fields, weighted least-squares gradients, slope limiters (`Barth–Jespersen` / `Venkatakrishnan`), and Rhie–Chow flux |
| `crates/ok-solver` | Steady `SIMPLE`, buoyancy (`Boussinesq`), transient `PISO`/`PIMPLE`, `k-ω SST` turbulence, and wall/profile extractors |
| `crates/ok-io` | ParaView `.vtu`/`.pvd` export, CSV exports, single-source `XY` profile extractor, and offline printable HTML reports with inline SVG charts |
| `crates/ok-mcp` | Pure-Rust JSON-RPC 2.0 MCP server over `stdio` with workspace path sandboxing |
| `crates/ok-gui` | Bilingual (`EN` / `FA`) desktop Studio workbench built with `eframe`/`egui` and `wgpu` |
| `crates/ok-cli` | Unified executable entry point bundling the GUI, CLI, and MCP server |

</details>

<details>
<summary><b>🧪 Verification, Validation &amp; Security</b></summary>
<br>

- **Verification &amp; Benchmarks:** Rather than maintaining stale numbers in this README, live benchmark suites, reference data (`validation/datasets/`), and verification plans live directly in the repository (`docs/` and `validation/`). Run `ok-cfd validate-tier2` locally to reproduce current results against the tracked public-domain NASA TMR / TMBWG datasets.
- **Honest Status Labeling:** Benchmarks that do not meet strict tolerances, rely on secondary literature, or lack a local external solver (such as OpenFOAM) are reported transparently as `OutOfTolerance`, `PENDING_PRIMARY_SOURCE`, or `BLOCKED` inside solver output and reports.
- **Security &amp; RAM-Only API Keys:** Optional OpenAI-compatible API keys for the assistant hub stay strictly in RAM (masked input, redacted debug logs, never persisted to disk). See [SECURITY.md](SECURITY.md) for details.

</details>

<details>
<summary><b>⚖️ Clean-Room Policy &amp; Literature References</b></summary>
<br>

Dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)). No source code or configuration files are copied, translated, or ported from OpenFOAM (`GPL-3.0`) or commercial CFD solvers.

All mathematical formulations derive exclusively from public literature:
- *Moukalled, Darwish &amp; Mangani* — *The Finite Volume Method in Computational Fluid Dynamics*
- *Ferziger &amp; Perić* — *Computational Methods for Fluid Dynamics*
- *Versteeg &amp; Malalasekera* — *An Introduction to Computational Fluid Dynamics*
- *Jasak* (1996) — *Error Analysis and Estimation for the Finite Volume Method*
- *Vaněk, Mandel &amp; Brezina* (1996) — Smoothed Aggregation Algebraic Multigrid (`AMG`)
- *Menter, Kuntz &amp; Langtry* (2003) — `k-ω SST` turbulence model
- *Celik et al.* (2008) — Discretization Uncertainty Estimation (`GCI`)
- *ASME V&amp;V 20* — *Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*

</details>

<details>
<summary><b>🇮🇷 خلاصهٔ فارسی (<code>OK / ok-cfd</code>)</b></summary>
<br>

- **موتور CFD سبک، آفلاین و تک‌فایل با Rust:** مناسب دانشجویان، اساتید و پژوهشگران مهندسی مکانیک روی لپ‌تاپ‌های معمولی، بدون نیاز به سرور لایسنس یا نصب‌های سنگین.
- **دانلود همیشه به‌روز:** آخرین نسخه و فایل‌های اجرایی همراه با `SHA256SUMS.txt` را از [**صفحه Releases**](https://github.com/Osameh2002/ok-cfd/releases/latest) دریافت کنید.
- **امکانات اصلی:** مش‌سازهای پارامتریک دوبعدی داخلی (بدون نیاز به Gmsh)، محاسبات هوشمند `CPU (f64 / AMG)` و `GPU (wgpu)`، رابط کاربری دوزبانهٔ **فارسی و انگلیسی**، نمودارهای تحلیلی `XY` و گزارش‌های چاپی آفلاین `HTML`، به‌همراه CLI و سرور `MCP` برای اتوماسیون.
- **صداقت علمی و لایسنس آزاد:** پیاده‌سازی کاملاً Clean-Room بر اساس منابع دانشگاهی عمومی با لایسنس دوگانهٔ `MIT OR Apache-2.0` و گزارش‌دهی شفاف وضعیت راستی‌آزمایی بنچمارک‌ها.

</details>

---

<p align="center">
  <sub>Built by <a href="https://github.com/Osameh2002">Osameh Karimi (اسامه کریمی)</a> &middot; Issues, benchmarks, and ideas welcome · <a href="https://t.me/delovan2002">Telegram</a></sub>
</p>
