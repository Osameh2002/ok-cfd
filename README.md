# OK (`ok-cfd`) — Unified Clean-Room AI-Native CFD Engine (`v0.9.1`)

**OK (`ok-cfd`)** is a single-binary, Clean-Room, AI-native (**GUI Studio + CLI + MCP + AI Hub**) Computational Fluid Dynamics (CFD) engine written in **Rust** (`f64` conservation core), dual-licensed under **`MIT OR Apache-2.0`**.

> **Release Status (`v0.9.1` / `v1.0.0-rc2` — Verification-Passed / External Validation Pending):** The internal Cargo/CLI version string intentionally remains **`0.1.0`** to preserve the frozen Phase 0 contract test (`tests/frozen/phase0_contract.rs` asserts `ok-cfd 0.1.0`).
>
> **One Unified Download (`ok-cfd.exe`):** `dist/v0.9.1/ok-cfd.exe` includes **CPU (`f64`, `AMG`, `rayon`) + GPU (`wgpu` Vulkan/DX12) + Bilingual Desktop GUI + CLI + MCP** in a single executable:
> - **Double-click (no arguments):** detaches its own empty console window (`FreeConsole`) and opens the **Unified CFD Studio** GUI.
> - **With subcommands (`run`, `gci`, `mcp`, `validate`, `inspect-mesh`, `export-vtu`, `gpu-info`, `version`, `--smoke-test`):** runs natively on the Windows console subsystem so `stdio` pipes for MCP agents and PowerShell/CMD output capture are 100% reliable.
> - **Smart Backend Routing:** In `--backend auto` (with or without `--gpu-first`), meshes with `n_cells < 50_000` run on fast **`CPU (f64, AMG)`** and meshes with `n_cells >= 50_000` run on **`GPU-Resident Jacobi-PCG` (`f32` VRAM + `f64` refinement)**. Pass `--backend gpu` to force GPU on any mesh. All fallbacks default to **`AMG`**.

---

## Clean-Room, Licensing & Key Security
- Dual-licensed under **`MIT OR Apache-2.0`** ([LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Strictly Clean-Room: zero code or configs copied from OpenFOAM (GPL-3.0) or commercial CFD solvers.
- **`COPYLEFT_HITS = 0`** across the unified binary dependency tree (zero `GPL`/`LGPL`/`AGPL`, zero `tokio`).
- **API Key Safety (BYOK Copilot):** Optional OpenAI-compatible API keys are stored **strictly in RAM** (masked password field, `Debug` prints `<redacted>`, never written to disk, logs, `.vtu`, `.json`, SHA256 provenance, or git). Heavy tools (`run_solver`, `run_gci_study`, `export_vtu`) always pause for **explicit user approval** in the UI before executing.

## What's New in `v0.9.1` (Phase 7)
1. **Single Unified Executable (`ok-cfd.exe`):** Eliminated the `ok-cfd-cpu.exe` vs `ok-cfd-gpu.exe` split; runtime auto-detection chooses `GPU (Vulkan/DX12)` or falls back cleanly to `CPU (f64, AMG)`.
2. **Fixed Layout + Natural Engineering Persian:** Switching between English and Persian **never mirrors panels or sliders** (sidebar always stays on the left). Fixed `fa_bidi.rs` so `100%` never reverses to `٪۰۰۱`, `U+200C` (ZWNJ) breaks letter joins cleanly with zero boxes/gaps, combining `هٔ`/`ۀ` never produces floating `ء`, and multi-word Latin phrases (`De Vahl Davis`, `Poiseuille 2D`) stay strictly LTR. All common labels (`Ready` → `آماده`, `Term` → `وضعیت حل`, `Verified` → `تأیید عددی`, `Validation` → `اعتبارسنجی تجربی`) are naturally localized.
3. **GCI Save Dialog, `Smooth` Contour & `Smart Advisor`:** Clicking **`GCI`** opens a native Save dialog (`rfd`) for the **active case**, writes both `.json` and `.md`, and displays clean text with zero `Some(...)` artifacts. Added `Smooth` (`Linear` vs `Nearest` cell view) toggle and one-click `Fast / Balanced / Accurate` presets plus backend explanation and `y+`/mass/tolerance warnings.
4. **AI & Agents Hub (`MCP Connect` + `BYOK Copilot`):** Offline MCP config generator (Claude Code, Cursor, VS Code, Antigravity, OpenCode, Roo Code) with workspace-root sandbox picker and one-click local MCP self-test (`7` tools), plus optional OpenAI-compatible BYOK copilot (`ureq` + Windows native TLS Schannel, supporting Ollama local without a key, OpenAI, Gemini, DeepSeek, OpenRouter, or Custom).

## Quick Start (`dist/v0.9.1/`)

```powershell
# Double-click ok-cfd.exe to open the Unified CFD Studio GUI, OR:
.\dist\v0.9.1\ok-cfd.exe gui
.\dist\v0.9.1\ok-cfd.exe --smoke-test

# CLI & GPU checks
.\dist\v0.9.1\ok-cfd.exe version
.\dist\v0.9.1\ok-cfd.exe gpu-info
.\dist\v0.9.1\ok-cfd.exe run examples/cases/poiseuille_2d.json --out out.vtu --backend auto --gpu-first --max-threads 2

# Force GPU-Resident Jacobi-PCG on any mesh
.\dist\v0.9.1\ok-cfd.exe run examples/cases/poiseuille_2d.json --out out_gpu.vtu --backend gpu --max-threads 2

# Start MCP stdio server (7 tools, sandboxed)
.\dist\v0.9.1\ok-cfd.exe mcp --workspace-root .
```

## خلاصهٔ فارسی (`OK / ok-cfd` — نسخهٔ `v0.9.1`)
- **یک نرم‌افزار واحد (`ok-cfd.exe`):** ادغام کامل `CPU (f64, AMG)` + `GPU (wgpu Vulkan/DX12)` + رابط گرافیکی دسکتاپ + `CLI` + `MCP` در یک فایل واحد (دابل‌کلیک = باز شدن GUI بدون پنجرهٔ کنسول اضافه؛ زیرفرمان‌ها = پایپ `stdio` کاملاً سالم).
- **فارسی روان و چیدمان ثابت:** با تغییر زبان، پنل تنظیمات همیشه در سمت چپ ثابت می‌ماند؛ باگ‌های `٪۰۰۱` و همزهٔ جداشده/نیم‌فاصله در `رشته‌های` و `پله پس‌رو` و برعکس شدن عبارات انگلیسی (`De Vahl Davis`) برطرف شدند و متن‌ها به فارسی مهندسی روان بازنویسی شدند.
- **رفع باگ GCI + مشاور هوشمند + نرم‌سازی کانتور:** دکمهٔ `GCI` دیالوگ ذخیره باز می‌کند، روی کیس فعال اجرا می‌شود و نتیجه را بدون `Some(...)` نمایش می‌دهد.
- **هاب هوشمند AI & Agents:** تب آفلاین `MCP Connect` (کپی JSON برای ۶ ابزار + تست محلی ۷ ابزار) و تب اختیاری `BYOK Copilot` (فقط در RAM، بدون `tokio`/GPL، با پشتیبانی Ollama محلی و تأیید صریح کاربر پیش از اجرای ابزارهای سنگین).
- **صداقت نسخه:** نسخهٔ داخلی باینری برای حفظ تست یخ‌زدهٔ فاز ۰ همچنان `0.1.0` است و تگ انتشار **`v0.9.1`** (`Verification-Passed / External Validation Pending`) خواهد بود.
