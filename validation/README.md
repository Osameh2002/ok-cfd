# OK (`ok-cfd`) Tier 2 Experimental & Benchmark Validation Framework

This directory defines the Clean-Room validation dataset registry and schema for **Tier 2** benchmarks in accordance with **ASME V&V 20** and the strict anti-fabrication rules of `ok-cfd`.

## Core Honesty Policy
1. **Zero fabricated tables:** No experimental or benchmark numerical profile may be typed from memory and labeled as primary raw data.
2. **Primary-source lock requirement:** A validation row may receive status **`Validated`** ONLY when:
   - `source_status == "LOCKED_PRIMARY"`,
   - `source_file` exists on disk and its computed lowercase `SHA256` matches `sha256` in the dataset JSON, and
   - quantitative comparison metrics (`L2`, `L_inf`, or percentage error on `Nu_avg`, `xr/H`, `Cf`) satisfy the dataset tolerance.
3. **Honest fallback labels:**
   - Datasets without a locked primary raw file on disk carry `source_status = "PENDING_PRIMARY_SOURCE"` and are ALWAYS reported by the comparator as **`Unproven (PENDING_PRIMARY_SOURCE)`**.
   - Datasets citing summary values already recorded in `docs/VV_PLAN.md` (without the primary journal PDF/table on disk) carry `source_status = "SECONDARY_BENCHMARK"` and are reported as **`Unproven (SECONDARY_BENCHMARK)`** alongside computed percentage errors.
4. **Tier 3 separation (OpenFOAM):** External cross-comparison against OpenFOAM (GPL-3.0) is strictly subprocess-isolated outside the binary. If neither OpenFOAM nor WSL is installed on the host, Tier 3 is reported as **`BLOCKED`**.

## Schema (`validation/schema.json` & `validation/datasets/*.json`)
Every dataset JSON file must include:
- `name`: Human-readable benchmark name
- `reference_citation`: Full bibliographic citation
- `doi_or_url`: Verified DOI or official benchmark archive URL
- `source_status`: `"LOCKED_PRIMARY" | "SECONDARY_BENCHMARK" | "PENDING_PRIMARY_SOURCE"`
- `source_file`: Optional relative path from repository root to the locked raw reference file (or `null` when pending)
- `sha256`: Lowercase 64-hex SHA256 digest of `source_file` (or `null` when no primary/local source file is locked)
- `re_or_ra`: Object specifying dimensionless parameter kind (`Re`, `Re_H`, `Re_L`, `Ra`, optional `Pr`) and values
- `quantities`: Array of target comparison quantities (e.g. `u_centerline_vs_y`, `v_centerline_vs_x`, `Cf_vs_Re_x`, `U_plus_vs_y_plus`, `xr_over_H`, `Nu_avg`)
- `license_note`: Copyright / redistribution / provenance guidance
- `scalar_refs`: Optional scalar reference points (`param`, `quantity`, `value`, `tolerance_pct`, `source_location`)
- `profiles`: Optional profile reference tables (`param`, `quantity`, `x_label`, `y_label`, `points`)

## Current Dataset Registry (`validation/datasets/`)
| Dataset | Parameter | Quantities | `source_status` | Comparator Verdict |
| --- | --- | --- | --- | --- |
| `ghia_1982_cavity.json` | `Re = 100, 400, 1000` | `u(y)`, `v(x)` centerline | `PENDING_PRIMARY_SOURCE` (paywalled JCP 1982) | `Unproven (PENDING_PRIMARY_SOURCE)` |
| `nasa_tmr_flatplate_2dzp.json` | `Re_L = 5e6` (`k-ω SST`) | `Cf(Re_x)`, `U+(y+)` | `PENDING_PRIMARY_SOURCE` (Phase 9 locked placeholder) | `Unproven (PENDING_PRIMARY_SOURCE)` |
| `driver_seegmiller_1985_bfs.json` | `Re_H = 36000` (`k-ω SST`) | `xr/H` | `PENDING_PRIMARY_SOURCE` (Phase 9 locked placeholder) | `Unproven (PENDING_PRIMARY_SOURCE)` |
| `de_vahl_davis_1983.json` | `Ra = 1e3..1e6`, `Pr = 0.71` | `Nu_avg` | `SECONDARY_BENCHMARK` (`docs/VV_PLAN.md`) | `Unproven (SECONDARY_BENCHMARK)` |
| `nasa_tmr_backstep_cf_exp_locked.json` | `Re_H = 36000` | `Cf(x/H)`, `xr/H` (`6.2787`) | `LOCKED_PRIMARY` (`raw/Backstep_validation__cf.exp.dat`) | Verified SHA256 (enables `Validated` within tolerance) |
| `nasa_tmr_flatplate_sstv_locked.json` | `Re_L = 5e6` (`L=2.0`) | `Cf(x=0.970084)` (`0.002717`) | `LOCKED_PRIMARY` (`raw/FlatPlate_validation__cf_incomp_results_sstv.dat`) | Verified SHA256 (enables `Validated` within tolerance) |

> Raw public NASA Langley TMR / TMBWG files downloaded on `2026-12-28` (~385 KB total, U.S. Government public domain / open archive) are tracked in Git under `validation/datasets/raw/` via the `.gitignore` exception `!validation/datasets/raw/*.dat`, with exact source URLs and SHA256 digests in `validation/datasets/raw/SHA256SUMS.txt`. The 4 Phase 9 dataset JSON files remain untouched to preserve `tests/frozen/phase9_validation_ai_hardening.rs`.

## Note on NASA TMR Location
The former NASA Langley TMR site (`turbmodels.larc.nasa.gov`) is maintained by the Turbulence Model Benchmarking Working Group (TMBWG) at `https://tmbwg.github.io/turbmodels/` (`https://github.com/TMBWG/turbmodels`).

## Comparator Implementation
The automated comparator lives in `crates/ok-core/src/validation.rs` (zero extra dependencies) and exposes:
- Dataset JSON loading and schema checks (`ValidationDataset::from_json_file`)
- Disk `SHA256` verification (`verify_dataset_source_hash`)
- Error metrics: RMS `L2`, relative `L2`, `L_inf`, and percentage error (`compute_error_metrics`, `compare_profile`, `percent_error`)
- Textbook secondary flat-plate sanity correlations (`schlichting_cf_turbulent`, `white_cf_turbulent`, `log_law_u_plus`), explicitly tagged as secondary analytical correlations (never `LOCKED_PRIMARY`)
- CLI command: `ok-cfd validate-tier2`
