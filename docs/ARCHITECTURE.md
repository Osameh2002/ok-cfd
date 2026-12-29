# OK (`ok-cfd`) Architecture & Phase History (`v1.0.0-rc7`)

**License:** `MIT OR Apache-2.0` (strict Clean-Room)  
**Internal crate/binary version:** `0.1.0` (kept for frozen Phase 0 contract; `release_target: v1.0.0-rc7`)  
**Dependency constraints:** `COPYLEFT_HITS = 0`, `TOKIO_HITS = 0`

---

## 1. Workspace Crates (9 Crates)

| Crate | Responsibility | Key Modules / Features |
| --- | --- | --- |
| `crates/ok-core` | Strict `CaseSpec` (`deny_unknown_fields`), SI checks, `SHA256` provenance, `RunVerdict`, Celik (2008) GCI (`2D`/`3D`), Tier 2 comparator, raw NASA TMR parsers (`Cf`, `Cp`, `U+`/`y+`), anti-fabrication guards | `materials.rs` (`6` SI fluids + `6` SI solids, *Incropera / Çengel*) |
| `crates/ok-mesh` | SoA/LDU topology, CSR pattern, Gmsh v4.1 parser, `2D Axisymmetric` 1-radian wedge converter, 4 internal parametric 2D generators (`Nozzle/Diffuser`, `90° Elbow`, `Channel+Block`, `BFS ER=1.125`), smoothed `NACA 4-Digit C-grid`, seamless 360° concentric annular `O-grid`, in-plane 2D `aspect_ratio` fix, `CellQualityMap`, BVH wall distance (`rayon`) | `axisymmetric.rs`, `parametric.rs`, `airfoil.rs`, `ogrid.rs`, `quality.rs` |
| `crates/ok-linalg` | Preallocated Owner–Neighbor LDU & CSR sparse matrices, `PCG`, `BiCGSTAB`, Jacobi/SGS, Smoothed Aggregation `AMG`, optional `wgpu` `GpuResidentContext` (`Jacobi-PCG` + `BiCGSTAB` WGSL, 1 GiB safe VRAM cap) | Zero-alloc hot loops verified in `--release` |
| `crates/ok-fvm` | Collocated fields, WLS gradients (`rayon`), Barth–Jespersen & Venkatakrishnan limiters, Rhie–Chow flux | SoA storage |
| `crates/ok-solver` | Steady `SIMPLE` (`2D Planar` + `2D Axisymmetric` gauge-shifted radial pressure + `+μ V_P / r_P²`), `Boussinesq`, `cp`-scaled `FixedHeatFlux(q'')`, transient `PISO`/`PIMPLE` (`BDF2`, `solve_with_kick`), Menter (2003) `k-ω SST` (`O1`/`O2`, `DevelopedInletProfile`), wind-axis airfoil analyzer, monolithic harmonic-mean `CHT`, 1D/Quasi-1D Compressible Euler (`Rusanov`/`HLLC`, `O1`/`MUSCL+SSP-RK2`, exact Riemann solver), applied multiphysics (`Species`, `Darcy-Forchheimer`, `Taylor-Couette O-grid`, `MRF Solid-Body`) | `aerodynamics.rs`, `cht.rs`, `compressible.rs`, `multiphysics.rs` |
| `crates/ok-io` | ParaView `.vtu`/`.pvd`, CSV (`_profile.csv`, `_forces.csv`), single-source `XY` extractor, offline printable HTML (`dir="rtl"` FA / `dir="ltr"` EN, inline `<svg>`, zero `http://`/`https://`), versioned `.okproj` v1 with `SHA256`, parametric sweep engine | `profiles.rs`, `project.rs`, `sweep.rs` |
| `crates/ok-mcp` | Pure-Rust line-delimited JSON-RPC 2.0 MCP server over `stdio`, **exact 7 tools**, path sandbox guard | `validate_case`, `inspect_mesh`, `run_solver`, `solver_status`, `extract_qoi`, `run_gci_study`, `export_vtu` |
| `crates/ok-gui` | Unified `eframe`/`egui 0.31.1` + `wgpu 24.0.5` desktop studio (`CAD Dark` / `Engineering Light`, WCAG `>= 7:1`, fixed `LEFT` sidebar in EN/FA, single-pass `fa_bidi`), Clean-Room Fluent-style workflow shell | `ui/{icons,outline_tree,task_page,console_dock,welcome,ribbon,model_tree,status_bar,viewport_panel,charts,drawers,sweep_panel,airfoil_panel,materials_cht_panel,compressible_panel,multiphysics_panel,theme}.rs` |
| `crates/ok-cli` | Single binary `ok-cfd.exe` (`FreeConsole` on GUI double-click; console subsystem for CLI & MCP pipes), `windres` PE icon embedding | `validate`, `validate-tier2`, `inspect-mesh`, `export-vtu`, `run`, `multiphysics`, `compressible`, `cht`, `airfoil`, `sweep`, `gci`, `mcp`, `gpu-info`, `gui`, `version`, `--smoke-test` |

**Acyclic dependency flow:**
```text
ok-core -> ok-mesh -> ok-fvm -> ok-solver
   \          \         ^          /
    \          -> ok-io |         /
     -> ok-linalg ------+        /
                                v
               ok-mcp & ok-gui -> ok-cli
```

---

## 2. Memory, GPU & Security Design

- **Zero Heap Allocation in Hot Loops:** Solver loops (`PCG`, `BiCGSTAB`, `SIMPLE`, `AMG`) reuse preallocated LDU/CSR buffers (`target\release` tests verify `ALLOCS=0`).
- **Smart Backend Routing:** `--backend auto` runs CPU `f64` `AMG` below `n_cells = 50_000` (avoids GPU launch overhead) and routes `n_cells >= 50_000` to `GPU-Resident Jacobi-PCG` (`f32` VRAM storage + `f64` outer defect refinement). `--backend gpu` forces GPU for any mesh.
- **Double-Precision Conservation:** Global residuals, mass/energy balances, pressure anchoring, and GCI calculations remain strictly `f64`.
- **Single-Binary Subprocess Safety:** Double-clicking `ok-cfd.exe` detaches its console and opens the GUI; passing any subcommand keeps stdio intact for scripting and MCP pipes.
- **RAM-Only BYOK Hygiene:** Optional OpenAI-compatible API keys stay in RAM (`Debug` prints `<redacted>`, error bodies sanitized before truncation, never persisted to disk or provenance). Heavy MCP/BYOK tools require explicit user approval. Default MCP sandbox points to `ok-cfd-workspace`.

---

## 3. Clean-Room Fluent-Style UI Architecture (Phase 23)

Replaced the dense 3-row ribbon with a clean, familiar CFD workflow layout — 100% original Clean-Room code with zero external PNG/SVG icons or commercial trademarks:

- **`ui/ribbon.rs`:** Single-row Quick Access Header (`OK CFD` logo + release badge, `Open`, `Save`, `Labs`, `Fit View`, `Quick Start`, `AI`, theme `☀/☾`, `EN/فارسی`).
- **`ui/outline_tree.rs`:** Fixed `LEFT` 3-branch collapsible tree (`Setup / Solution / Results` with 11 focused nodes, syncing status dots from the preserved 6-node `ModelTree`).
- **`ui/task_page.rs`:** Focused single-node settings card below the tree; hides low-level solver knobs behind `Advanced Settings`; compact deduplicated `Smart Advisor`.
- **`ui/console_dock.rs`:** 3-tab bottom dock (`Residuals` | `XY & Polar Plots` | `Console` with timestamped bounded `400`-line ring buffer, `Clear`, and `Copy`).
- **`ui/welcome.rs`:** Dismissible 6-card Quick-Start overlay (`Pipe & Channel`, `Heated Cavity`, `Backward Step`, `NACA Airfoil`, `Conjugate Heat (CHT)`, `De Laval Nozzle`).
- **`ui/icons.rs`:** 36 layered, multi-color `egui::Painter` vector icons across 7 semantic color families (Engineering Blue, Flow Teal, Thermal Amber, Aero Purple, Ready Emerald, Alert Coral, Archive Gold) plus the redesigned `OK CFD` brand emblem.

---

## 4. Clean-Room Literature Sources

- *Moukalled, Darwish & Mangani* — *The Finite Volume Method in Computational Fluid Dynamics*
- *Ferziger & Perić* — *Computational Methods for Fluid Dynamics*
- *Versteeg & Malalasekera* — *An Introduction to Computational Fluid Dynamics*
- *Jasak* (1996) — PhD Thesis (*Error Analysis and Estimation for the Finite Volume Method*)
- *Vaněk, Mandel & Brezina* (1996) — Smoothed Aggregation AMG
- *Menter, Kuntz & Langtry* (2003) — `k-ω SST` (smooth all-`y+`)
- *Celik et al.* (2008) — `GCI` Discretization Uncertainty
- *ASME V&V 20* — Verification & Validation Standard

---

## 5. Offline Release History (Condensed)

- **Phases 0–6b:** Schema/GCI/SHA256 core, structured/Gmsh meshes, LDU/CSR + AMG + optional `wgpu`, SIMPLE/Boussinesq/PISO/PIMPLE, `k-ω SST`, `rayon` + GPU-resident PCG/BiCGSTAB.
- **Phases 7–11 (`v0.9.1`–`v1.0.0-rc1`):** Unified single binary, `fa_bidi` Persian shaping, AI/MCP Hub, Tier 2 raw NASA TMR datasets, `CodeToCodeParity` vs `Validated` separation.
- **Phases 12–16 (`v0.9.5-beta`–`v0.9.9-beta`):** Parametric 2D builder, custom `.msh` BC editor, CSV/offline HTML reports, `2D Axisymmetric` wedge solver, `q''` heat flux, self-sustained `von Kármán`, `BFS Venkatakrishnan+DevIn`.
- **Phases 17–19 (`v0.9.10-beta`–`v1.0.0-rc2`):** `.okproj` v1 format, 6 solved offline labs + handbooks, Mesh Quality Map, standalone `dist/` ZIP with `FULL_PACKAGE_SHA256.txt` and `docs/VV_PLAN.md`, in-plane 2D `aspect_ratio` fix, RK2 streamlines / contour bands / vorticity / cut-line rake / parametric sweep.
- **Phases 20–22 (`v1.0.0-rc3`–`v1.0.0-rc5`):** `NACA 4-Digit` smoothed `C-grid` airfoil & wind-axis polar, offline Materials DB (`6+6`), monolithic harmonic-mean `CHT`, 1D/Quasi-1D Compressible Euler (`Sod` `HLLC/MUSCL` + `De Laval` nozzle normal shock), `NACA 2412 SST α=4°` residual audit.
- **Phase 23 (`v1.0.0-rc6`):** Fluent-style Clean-Room UI (`OutlineTree`, `TaskPage`, `ConsoleDock`, `Welcome`), 36 multi-color vector icons, concise human `README.md`, `docs/VALIDATION.md`, and Two-Tier Fast Affected QA Gate in `AGENTS.md`.
- **Phase 24 (`v1.0.0-rc7`):** Applied multiphysics (`species-1d`/`2d`, `porous-darcy`/`channel`, `taylor-couette` on seamless `O-grid`, `mrf-solid-body`), `ok-cfd multiphysics` CLI & GUI drawer, `examples/multiphysics/`, and empirical line-level audits of `NACA 2412 SST α=4° res_w=0.2500` (farfield/outlet corner cells `3263`/`3262`) and `De Laval nozzle-shock N=200→400`.
