# OK (`ok-cfd`) Architecture Reference

**Status:** Phase 0 Baseline (Skeleton & Core Contract)
**License:** `MIT OR Apache-2.0` (strict Clean-Room)

## 1. Design Objectives
OK (`ok-cfd`) is a single-binary, lightweight, AI-native (CLI + MCP) finite-volume CFD engine implemented in Rust. It enforces deterministic provenance, zero heap allocations inside solver hot loops, `f64` conservation accounting, and strict separation of numerical verification from physical validation.

## 2. Workspace Crate Boundaries (8 Crates)

| Crate | Responsibility | Phase 0 Status | Allowed Dependencies |
| --- | --- | --- | --- |
| `ok-core` | Strict `CaseSpec` schema (`deny_unknown_fields`), SI validation, deterministic `SHA256` provenance, `RunVerdict`, Celik (2008) / Roache GCI engine, shared domain types | Implemented | `serde`, `serde_json`, `sha2`, `thiserror` |
| `ok-mesh` | Unstructured polyhedral/2D-extruded mesh topology, owner–neighbor addressing, geometric metrics (`V_P`, `C_P`, `C_f`, `S_f`, `d_f`, non-orthogonality, skewness), mesh quality checks | Trait skeleton | `ok-core` |
| `ok-linalg` | Preallocated Owner–Neighbor **LDU** sparse matrix, one-time LDU→CSR mapping, CG/BiCGSTAB/GMRES + Jacobi/ILU0/GAMG preconditioners, mixed-precision GPU trait boundary | Trait skeleton | `ok-core` |
| `ok-fvm` | SoA field storage, WLS gradients, Barth–Jespersen / Venkatakrishnan limiters, convection/diffusion operators, over-relaxed non-orthogonal correction, Rhie–Chow interpolation | Trait skeleton | `ok-core`, `ok-mesh`, `ok-linalg` |
| `ok-solver` | Pressure–velocity coupling (`SIMPLE`, `SIMPLEC`, `PISO`, `PIMPLE`), Boussinesq thermal coupling, $k-\omega$ SST turbulence model with $y^+$-insensitive wall functions, residual/conservation monitors | Trait skeleton | `ok-core`, `ok-mesh`, `ok-linalg`, `ok-fvm` |
| `ok-io` | Mesh import/export, ParaView XML `.vtu`/`.pvd` writers, checkpointing, deterministic summary JSON serialization | Trait skeleton | `ok-core`, `ok-mesh` |
| `ok-cli` | Single user-facing binary `ok-cfd` (`validate`, `version`; future `run`, `check-mesh`, `gci`, `export`) | Implemented | `ok-core`, `ok-io` (future), `clap`, `serde_json` |
| `ok-mcp` | AI-native Model Context Protocol (MCP) server exposing schema-validated CFD inspection, setup, execution, and V&V verdict tools | Trait skeleton | `ok-core` |

**Dependency flow is strictly acyclic:**
```text
ok-core -> ok-mesh -> ok-fvm -> ok-solver
   \          \         ^          /
    \          -> ok-io |         /
     -> ok-linalg ------+        /
                                v
                   ok-cli  &  ok-mcp
```

## 3. Memory Layout: SoA + Owner–Neighbor LDU (+ One-Time CSR Map)
- **Structure of Arrays (SoA):** Primary scalar/vector fields are stored as contiguous arrays (`p: Vec<f64>`, `u: Vec<f64>`, `v: Vec<f64>`, `w: Vec<f64>`, `t: Vec<f64>`), avoiding AoS cache-line waste during vectorized flux sweeps.
- **Mesh Geometry SoA:** Cell volumes, centroid coordinates, face area vectors, and interpolation weights occupy separate flat slices indexed by `cell_id` and `face_id`.
- **Owner–Neighbor LDU Matrix:**
  - `diag: Vec<f64>` of length $N_{\text{cells}}$
  - `lower: Vec<f64>` and `upper: Vec<f64>` of length $N_{\text{internal faces}}$
  - `owner: Vec<u32>` and `neighbor: Vec<u32>` (shared with `ok-mesh`, zero duplicate topology)
  - Symmetric matrices alias/omit `upper` storage; asymmetric matrices keep separate `lower`/`upper`.
  - Assembly and Gauss–Seidel/ILU sweeps operate directly on LDU with **zero heap allocation per iteration**.
- **One-Time LDU → CSR Mapping (Future GPU Phase):**
  - CSR arrays (`row_ptr`, `col_idx`, and permutation map `face_to_csr_lower`, `face_to_csr_upper`, `cell_to_csr_diag`) are constructed **once** after mesh load or topology change.
  - Per-iteration updates scatter updated coefficients in-place without regenerating sparsity patterns or reallocating buffers.

## 4. Mixed-Precision GPU Strategy (Future Phases)
- **Storage & Compute Split:** Matrix coefficients and Krylov search vectors may run in `f32` (or `bf16`/`fp32` where stable) on WebGPU/compute shaders to double memory bandwidth and cache capacity.
- **Double-Precision Outer Control (`f64`):** Global residual norms, mass/energy conservation balances, pressure-reference anchoring, outer fixed-point defect updates (`r = b - A x`), and GCI calculations remain strictly in **`f64`**.
- **Iterative Refinement:** Inner `f32` solves act as defect-correction steps inside an outer `f64` residual loop so accuracy degrades neither stability nor conservation.
- **Fallback Parity:** Every GPU kernel must have a deterministic CPU `f64` reference path tested against the same frozen tolerances.

## 5. Future Desktop GUI Strategy: `Tauri 2` + WebGPU
- **Why `Tauri 2`:** Reuses the OS WebView instead of bundling Chromium, keeping installer size small and linking Rust solver/control crates directly via typed IPC commands without a Python/Node runtime.
- **Why WebGPU:** Enables hardware-accelerated 2D/3D mesh inspection, contour/glyph post-processing, and live residual plots smoothly inside the cross-platform UI.
- **Bilingual Readiness (Future):** UI architecture supports RTL Persian (`fa`) and LTR English (`en`) layouts while keeping all solver internal identifiers, JSON schemas, and SI logs language-neutral.
- **Strict Separation:** GUI code is excluded from `ok-core`/`ok-solver` and will sit outside the headless CLI/MCP single binary when introduced.
