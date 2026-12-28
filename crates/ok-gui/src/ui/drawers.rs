//! Theme-aware PropertyManager cards (`Geometry Builder`, `Custom BC Editor`) and modal drawers
//! (`V&V Matrix`, `AI & Agents Hub`). Extracted cleanly out of `app.rs`.

use std::path::PathBuf;

use egui::{CornerRadius, Margin, RichText, Stroke};
use ok_core::{verify_dataset_source_hash, SourceStatus, ValidationDataset};

use crate::ai_hub::{
    build_mcp_config_json, is_broad_workspace_root, run_mcp_self_test, ByokProvider, McpClientKind,
    PendingToolCall, SecretKey,
};
use crate::fa_bidi;
use crate::i18n::Lang;
use crate::ui::theme::Palette;
use crate::worker::{
    is_empty_2d_patch, CustomBcKind, CustomFluidConfig, CustomPatchBc, LoadedMeshInfo,
    ParametricBuilderState, ParametricShape, WallThermalMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiTab {
    McpConnect,
    ByokCopilot,
}

#[derive(Debug, Clone)]
pub struct VvDatasetRow {
    pub name: String,
    pub source_status: String,
    pub sha_state: String,
    pub doi_or_url: String,
}

fn find_validation_root() -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(4);
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("validation"));
            candidates.push(dir.join("../../validation"));
        }
    }
    candidates.push(PathBuf::from("validation"));
    candidates.push(PathBuf::from(r"E:\ok-cfd\validation"));
    candidates.into_iter().find(|p| p.join("datasets").is_dir())
}

#[must_use]
pub fn load_vv_matrix() -> Vec<VvDatasetRow> {
    let Some(val_root) = find_validation_root() else {
        return Vec::new();
    };
    let repo_root = val_root
        .parent()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut paths: Vec<PathBuf> = std::fs::read_dir(val_root.join("datasets"))
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    paths.sort();

    let mut rows = Vec::new();
    for p in paths {
        if let Ok(ds) = ValidationDataset::from_json_file(&p) {
            let actual = verify_dataset_source_hash(&ds, &repo_root);
            let sha_state = match (&ds.sha256, &actual) {
                (Some(exp), Some(act)) if exp.eq_ignore_ascii_case(act) => "MATCH",
                (Some(_), Some(_)) => "MISMATCH",
                (Some(_), None) => "FILE_MISSING",
                (None, _) => "NOT_LOCKED",
            };
            let status_label = match ds.source_status {
                SourceStatus::LockedPrimary if sha_state == "MATCH" => "LOCKED_PRIMARY",
                SourceStatus::LockedPrimary => "LOCKED_PRIMARY (SHA MISMATCH)",
                SourceStatus::SecondaryBenchmark => "Unproven (SECONDARY_BENCHMARK)",
                SourceStatus::PendingPrimarySource => "Unproven (PENDING_PRIMARY_SOURCE)",
            };
            rows.push(VvDatasetRow {
                name: ds.name,
                source_status: status_label.to_owned(),
                sha_state: sha_state.to_owned(),
                doi_or_url: ds.doi_or_url,
            });
        }
    }
    rows
}

/// Format the Tier 3 footer inside the `V&V Matrix` window with proper Persian wrapping/BiDi.
#[must_use]
pub fn format_vv_tier3_footer(lang: Lang) -> String {
    lang.t_wrap(
        "Tier 3 (OpenFOAM): run `ok-cfd validate-tier2` to probe PATH/WSL (BLOCKED when absent).",
        "لایه Tier 3 (OpenFOAM): برای بررسی PATH و WSL از دستور ok-cfd validate-tier2 استفاده کنید (در صورت نبودن: BLOCKED).",
        60,
    )
}

/// Render the parametric 2D Geometry Builder PropertyManager card. Returns `true` when user
/// clicks a preset or `Build Mesh`.
pub fn draw_geometry_builder_card(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    geo_state: &mut ParametricBuilderState,
) -> bool {
    let mut trigger_build = false;
    egui::Frame::new()
        .fill(pal.card_bg)
        .stroke(Stroke::new(1.0_f32, pal.border))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.label(
                RichText::new(lang.t(
                    "Parametric 2D Builder (No Gmsh Needed)",
                    "سازنده هندسه 2D داخلی (بدون نیاز به Gmsh)",
                ))
                .small()
                .strong()
                .color(pal.accent_text),
            );
            ui.horizontal_wrapped(|ui| {
                let presets = [
                    (
                        ParametricShape::NozzleDiffuser,
                        lang.t("Diffuser", "دیفیوزر"),
                    ),
                    (ParametricShape::Elbow90, lang.t("90° Elbow", "زانویی 90°")),
                    (ParametricShape::ChannelBlock, lang.t("Block", "مانع")),
                    (ParametricShape::Bfs, lang.t("BFS ER=1.125", "پله ER=1.125")),
                ];
                for (shape, lbl) in presets {
                    if ui.selectable_label(geo_state.shape == shape, lbl).clicked() {
                        geo_state.shape = shape;
                        if shape == ParametricShape::Bfs {
                            geo_state.bfs = ok_mesh::ParametricBfsParams::compact_er1125(12);
                        }
                        trigger_build = true;
                    }
                }
            });
            ui.separator();
            match geo_state.shape {
                ParametricShape::NozzleDiffuser => {
                    let p = &mut geo_state.nozzle;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("L:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.length)
                                .speed(0.05)
                                .range(0.05..=20.0),
                        );
                        ui.label(RichText::new("H_in:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.inlet_height)
                                .speed(0.02)
                                .range(0.01..=10.0),
                        );
                        ui.label(RichText::new("H_out:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.outlet_height)
                                .speed(0.02)
                                .range(0.01..=10.0),
                        );
                    });
                    let mut cd = p.throat_height.is_some();
                    ui.checkbox(
                        &mut cd,
                        lang.t("Converging-Diverging Throat", "گلوگاه نازل-دیفیوزر"),
                    );
                    if cd {
                        let ht = p
                            .throat_height
                            .get_or_insert(0.5 * p.inlet_height.min(p.outlet_height));
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("H_throat:").small());
                            ui.add(egui::DragValue::new(ht).speed(0.01).range(0.01..=10.0));
                        });
                    } else {
                        p.throat_height = None;
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Nx:").small());
                        ui.add(egui::DragValue::new(&mut p.nx).range(4..=120));
                        ui.label(RichText::new("Ny:").small());
                        ui.add(egui::DragValue::new(&mut p.ny).range(4..=80));
                        ui.label(RichText::new("beta:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.stretch_y)
                                .speed(0.1)
                                .range(0.0..=4.0),
                        );
                    });
                }
                ParametricShape::Elbow90 => {
                    let p = &mut geo_state.elbow;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("R_in:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.inner_radius)
                                .speed(0.02)
                                .range(0.02..=10.0),
                        );
                        ui.label(RichText::new("W:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.channel_width)
                                .speed(0.02)
                                .range(0.02..=10.0),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("L_in:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.inlet_len)
                                .speed(0.02)
                                .range(0.02..=10.0),
                        );
                        ui.label(RichText::new("L_out:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.outlet_len)
                                .speed(0.02)
                                .range(0.02..=10.0),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("n_b:").small());
                        ui.add(egui::DragValue::new(&mut p.n_bend).range(4..=64));
                        ui.label(RichText::new("n_w:").small());
                        ui.add(egui::DragValue::new(&mut p.n_width).range(4..=48));
                    });
                }
                ParametricShape::ChannelBlock => {
                    let p = &mut geo_state.block;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("L:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.channel_len)
                                .speed(0.05)
                                .range(0.1..=20.0),
                        );
                        ui.label(RichText::new("H:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.channel_height)
                                .speed(0.02)
                                .range(0.05..=10.0),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("x_b:").small());
                        ui.add(egui::DragValue::new(&mut p.block_x).speed(0.02));
                        ui.label(RichText::new("w_b:").small());
                        ui.add(egui::DragValue::new(&mut p.block_width).speed(0.01));
                        ui.label(RichText::new("h_b:").small());
                        ui.add(egui::DragValue::new(&mut p.block_height).speed(0.01));
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Nx:").small());
                        ui.add(egui::DragValue::new(&mut p.nx).range(8..=120));
                        ui.label(RichText::new("Ny:").small());
                        ui.add(egui::DragValue::new(&mut p.ny).range(8..=80));
                    });
                }
                ParametricShape::Bfs => {
                    let p = &mut geo_state.bfs;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("H:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.step_height)
                                .speed(0.1)
                                .range(0.05..=10.0),
                        );
                        ui.label(RichText::new("H_in:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.inlet_height)
                                .speed(0.2)
                                .range(0.1..=20.0),
                        );
                    });
                    ui.label(
                        RichText::new(format!("ER = {:.4}", p.expansion_ratio()))
                            .monospace()
                            .small()
                            .color(pal.success),
                    );
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("L_up:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.upstream_len)
                                .speed(0.5)
                                .range(0.5..=20.0),
                        );
                        ui.label(RichText::new("L_dn:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.downstream_len)
                                .speed(1.0)
                                .range(2.0..=60.0),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("ny_s:").small());
                        ui.add(egui::DragValue::new(&mut p.ny_step).range(4..=48));
                        ui.label(RichText::new("beta:").small());
                        ui.add(
                            egui::DragValue::new(&mut p.stretch_y)
                                .speed(0.1)
                                .range(0.0..=4.0),
                        );
                    });
                }
            }
            if ui
                .button(RichText::new(lang.t("Build Mesh", "ساخت مش")).strong())
                .clicked()
            {
                trigger_build = true;
            }
        });
    trigger_build
}

/// Render the editable Custom BC & Fluid PropertyManager card. Highlights and scrolls to
/// `selected_patch` when picked directly on the CAD viewport!
pub fn draw_custom_bc_card(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    info: &LoadedMeshInfo,
    fluid: &mut CustomFluidConfig,
    patch_bcs: &mut [CustomPatchBc],
    selected_patch: &mut Option<String>,
) {
    let empty_patches: Vec<&str> = info
        .patches
        .iter()
        .map(String::as_str)
        .filter(|p| is_empty_2d_patch(p))
        .collect();

    egui::Frame::new()
        .fill(pal.card_bg)
        .stroke(Stroke::new(1.0_f32, pal.border))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.label(
                RichText::new(lang.t("Fluid & Boundary Conditions", "سیال و شرایط مرزی (.msh)"))
                    .small()
                    .strong()
                    .color(pal.accent_text),
            );
            ui.horizontal(|ui| {
                ui.label(RichText::new("rho:").small());
                ui.add(
                    egui::DragValue::new(&mut fluid.rho)
                        .speed(1.0)
                        .range(-1.0..=1e6),
                );
                ui.label(RichText::new("mu:").small());
                ui.add(
                    egui::DragValue::new(&mut fluid.mu)
                        .speed(1e-4)
                        .range(-1.0..=1e4)
                        .max_decimals(6),
                );
            });
            ui.checkbox(
                &mut fluid.solve_energy,
                lang.t("Solve Energy (T)", "حل انرژی (T)"),
            );
            if fluid.solve_energy {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("cp:").small());
                    ui.add(
                        egui::DragValue::new(&mut fluid.cp)
                            .speed(10.0)
                            .range(-1.0..=1e6),
                    );
                    ui.label(RichText::new("k:").small());
                    ui.add(
                        egui::DragValue::new(&mut fluid.k)
                            .speed(0.05)
                            .range(-1.0..=1e4),
                    );
                });
            }
            ui.separator();

            let solve_energy = fluid.solve_energy;
            for (idx, bc) in patch_bcs.iter_mut().enumerate() {
                let is_sel = selected_patch.as_deref() == Some(bc.patch_name.as_str());
                let row_stroke = if is_sel {
                    Stroke::new(1.5_f32, pal.accent_cyan)
                } else {
                    Stroke::new(0.6_f32, pal.border)
                };
                let row_fill = if is_sel {
                    pal.accent_soft
                } else {
                    pal.panel_bg
                };
                let row_resp = egui::Frame::new()
                    .fill(row_fill)
                    .stroke(row_stroke)
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::symmetric(5, 4))
                    .show(ui, |ui| {
                        ui.push_id(("custom_bc_row", idx), |ui| {
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(
                                        is_sel,
                                        RichText::new(&bc.patch_name)
                                            .monospace()
                                            .small()
                                            .strong()
                                            .color(if is_sel {
                                                pal.accent_cyan
                                            } else {
                                                pal.text_primary
                                            }),
                                    )
                                    .clicked()
                                {
                                    *selected_patch = Some(bc.patch_name.clone());
                                }
                                egui::ComboBox::from_id_salt(("bc_kind", idx))
                                    .width(86.0)
                                    .selected_text(bc.kind.label())
                                    .show_ui(ui, |ui| {
                                        for k in CustomBcKind::ALL {
                                            ui.selectable_value(&mut bc.kind, k, k.label());
                                        }
                                    });
                            });
                            match bc.kind {
                                CustomBcKind::Inlet => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("u:").small());
                                        ui.add(egui::DragValue::new(&mut bc.u).speed(0.01));
                                        ui.label(RichText::new("v:").small());
                                        ui.add(egui::DragValue::new(&mut bc.v).speed(0.01));
                                        if solve_energy {
                                            let tv = bc.temp_k.get_or_insert(293.15);
                                            ui.label(RichText::new("T[K]:").small());
                                            ui.add(egui::DragValue::new(tv).speed(1.0));
                                        }
                                    });
                                }
                                CustomBcKind::Outlet => {
                                    ui.horizontal(|ui| {
                                        ui.label(RichText::new("p [Pa]:").small());
                                        ui.add(
                                            egui::DragValue::new(&mut bc.gauge_pressure).speed(0.1),
                                        );
                                    });
                                }
                                CustomBcKind::Wall => {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(RichText::new("u_w:").small());
                                        ui.add(egui::DragValue::new(&mut bc.wall_u).speed(0.01));
                                        if solve_energy {
                                            egui::ComboBox::from_id_salt(("wall_tmode", idx))
                                                .width(106.0)
                                                .selected_text(match bc.wall_thermal_mode {
                                                    WallThermalMode::Adiabatic => {
                                                        lang.t("Adiabatic", "آدیاباتیک")
                                                    }
                                                    WallThermalMode::FixedTemp => {
                                                        lang.t("Fixed T", "دمای ثابت")
                                                    }
                                                    WallThermalMode::HeatFlux => {
                                                        lang.t("Heat Flux (q'')", "شار حرارتی ثابت")
                                                    }
                                                })
                                                .show_ui(ui, |ui| {
                                                    for m in WallThermalMode::ALL {
                                                        let lbl = match m {
                                                            WallThermalMode::Adiabatic => {
                                                                lang.t("Adiabatic", "آدیاباتیک")
                                                            }
                                                            WallThermalMode::FixedTemp => {
                                                                lang.t("Fixed T", "دمای ثابت")
                                                            }
                                                            WallThermalMode::HeatFlux => lang.t(
                                                                "Heat Flux (q'')",
                                                                "شار حرارتی ثابت",
                                                            ),
                                                        };
                                                        ui.selectable_value(
                                                            &mut bc.wall_thermal_mode,
                                                            m,
                                                            lbl,
                                                        );
                                                    }
                                                });
                                            bc.wall_is_fixed_temp =
                                                bc.wall_thermal_mode == WallThermalMode::FixedTemp;
                                            match bc.wall_thermal_mode {
                                                WallThermalMode::Adiabatic => {}
                                                WallThermalMode::FixedTemp => {
                                                    let tv = bc.temp_k.get_or_insert(300.0);
                                                    ui.label(RichText::new("T_w[K]:").small());
                                                    ui.add(egui::DragValue::new(tv).speed(1.0));
                                                }
                                                WallThermalMode::HeatFlux => {
                                                    ui.label(RichText::new("q''[W/m2]:").small());
                                                    ui.add(
                                                        egui::DragValue::new(
                                                            &mut bc.wall_heat_flux,
                                                        )
                                                        .speed(10.0),
                                                    );
                                                }
                                            }
                                        }
                                    });
                                }
                                CustomBcKind::Symmetry => {
                                    ui.label(
                                        RichText::new("zero-flux symmetry")
                                            .small()
                                            .color(pal.text_secondary),
                                    );
                                }
                                CustomBcKind::Axis => {
                                    ui.label(
                                        RichText::new(lang.t(
                                            "Axis (r=0: u_r=0, du_x/dr=0)",
                                            "محور تقارن (r=0: u_r=0)",
                                        ))
                                        .small()
                                        .color(pal.accent_text),
                                    );
                                }
                            }
                        });
                    })
                    .response;
                if is_sel {
                    row_resp.scroll_to_me(Some(egui::Align::Center));
                }
                ui.add_space(3.0);
            }

            if !empty_patches.is_empty() {
                ui.label(
                    RichText::new(lang.t(
                        &format!("Auto 2D empty (Symmetry): {}", empty_patches.join(", ")),
                        &format!(
                            "صفحات جانبی 2D (خودکار Symmetry): {}",
                            empty_patches.join(", ")
                        ),
                    ))
                    .small()
                    .color(pal.text_secondary),
                );
            }
        });
}

/// Render the `V&V Matrix` modal drawer.
pub fn draw_vv_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    open: &mut bool,
    entries: &mut Vec<VvDatasetRow>,
) {
    let mut is_open = *open;
    egui::Window::new(lang.t(
        "V&V Matrix (Tier 2 / Tier 3)",
        "ماتریس راستی‌آزمایی و اعتبارسنجی V&V",
    ))
    .open(&mut is_open)
    .default_width(620.0)
    .default_height(470.0)
    .min_width(480.0)
    .min_height(340.0)
    .show(ctx, |ui| {
        if ui.small_button(lang.t("Refresh", "بروزرسانی")).clicked() {
            *entries = load_vv_matrix();
        }
        ui.separator();
        if entries.is_empty() {
            ui.label(lang.t(
                "No validation/datasets/*.json found relative to working directory.",
                "فایل‌های validation/datasets/*.json یافت نشد.",
            ));
        } else {
            egui::ScrollArea::vertical()
                .id_salt("vv_matrix_scroll")
                .auto_shrink([false, false])
                .max_height(310.0)
                .show(ui, |ui| {
                    for (idx, row) in entries.iter().enumerate() {
                        ui.push_id(idx, |ui| {
                            ui.label(RichText::new(&row.name).strong().small());
                            let status_color = if row.source_status == "LOCKED_PRIMARY" {
                                pal.success
                            } else {
                                pal.warning
                            };
                            ui.label(
                                RichText::new(format!(
                                    "status={} | sha256={}",
                                    row.source_status, row.sha_state
                                ))
                                .monospace()
                                .small()
                                .color(status_color),
                            );
                            ui.label(
                                RichText::new(&row.doi_or_url)
                                    .small()
                                    .color(pal.text_secondary),
                            );
                            ui.add_space(4.0);
                            ui.separator();
                        });
                    }
                });
        }
        ui.add_space(6.0);
        ui.separator();
        ui.label(
            RichText::new(format_vv_tier3_footer(lang))
                .small()
                .color(pal.text_secondary),
        );
    });
    *open = is_open;
}

/// Mutable state view borrowed by the `AI & Agents Hub` drawer.
pub struct AiHubView<'a> {
    pub open: &'a mut bool,
    pub tab: &'a mut AiTab,
    pub exe_path: &'a str,
    pub mcp_workspace_root: &'a mut String,
    pub mcp_client: &'a mut McpClientKind,
    pub mcp_status: &'a mut String,
    pub byok_provider: &'a mut ByokProvider,
    pub byok_base_url: &'a mut String,
    pub byok_model: &'a mut String,
    pub byok_key: &'a mut SecretKey,
    pub byok_prompt: &'a mut String,
    pub byok_chat: &'a [(String, String)],
    pub byok_busy: bool,
    pub pending_tool: &'a mut Option<PendingToolCall>,
    pub ollama_status: &'a str,
    pub ollama_checking: bool,
}

/// Actions emitted by `AI & Agents Hub` back to `OkGuiApp`.
pub enum AiHubAction {
    None,
    SendMessage(String),
    ApprovePending,
    CheckOllama,
}

/// Render the `AI & Agents Hub` drawer (`MCP Connect` + RAM-only `BYOK Copilot`).
pub fn draw_ai_hub_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    view: &mut AiHubView<'_>,
) -> AiHubAction {
    let mut is_open = *view.open;
    let mut action = AiHubAction::None;

    egui::Window::new(lang.t("AI & Agents Hub", "دستیار AI و اتصال ایجنت"))
        .open(&mut is_open)
        .default_width(520.0)
        .default_height(460.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    view.tab,
                    AiTab::McpConnect,
                    lang.t("MCP Connect (Offline)", "اتصال ایجنت (MCP آفلاین)"),
                );
                ui.selectable_value(
                    view.tab,
                    AiTab::ByokCopilot,
                    lang.t("BYOK Copilot (RAM Key)", "دستیار داخلی AI (کلید در RAM)"),
                );
            });
            ui.separator();

            match *view.tab {
                AiTab::McpConnect => {
                    ui.label(lang.t(
                        "Authorized Workspace Root (Sandbox):",
                        "پوشه کاری مجاز (Sandbox):",
                    ));
                    ui.horizontal(|ui| {
                        ui.text_edit_singleline(view.mcp_workspace_root);
                        if ui.button(lang.t("Browse", "انتخاب")).clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                *view.mcp_workspace_root = dir.display().to_string();
                            }
                        }
                    });
                    if is_broad_workspace_root(view.mcp_workspace_root) {
                        ui.label(
                            RichText::new(lang.t_wrap(
                                "Warning: Broad folder selected (drive/user profile root). Prefer a dedicated ok-cfd-workspace subfolder.",
                                "هشدار: ریشه درایو یا پروفایل کاربر انتخاب شده است؛ یک زیرپوشه اختصاصی مثل ok-cfd-workspace توصیه می‌شود.",
                                58,
                            ))
                            .small()
                            .color(pal.warning),
                        );
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(lang.t("Binary:", "مسیر فایل اجرایی:"))
                                .small()
                                .color(pal.text_secondary),
                        );
                        ui.label(
                            RichText::new(view.exe_path)
                                .monospace()
                                .small()
                                .color(pal.text_primary),
                        );
                    });
                    ui.add_space(4.0);
                    ui.label(lang.t("Client Config Preset:", "قالب تنظیمات ایجنت:"));
                    ui.horizontal_wrapped(|ui| {
                        for c in McpClientKind::ALL {
                            ui.selectable_value(view.mcp_client, c, c.label());
                        }
                    });

                    match build_mcp_config_json(
                        *view.mcp_client,
                        view.exe_path,
                        view.mcp_workspace_root,
                    ) {
                        Ok(mut snippet) => {
                            ui.add(
                                egui::TextEdit::multiline(&mut snippet)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_rows(9)
                                    .desired_width(f32::INFINITY)
                                    .interactive(false),
                            );
                            ui.horizontal(|ui| {
                                if ui.button(lang.t("Copy JSON", "کپی JSON")).clicked() {
                                    ctx.copy_text(snippet);
                                    *view.mcp_status = lang
                                        .t("JSON copied to clipboard.", "تنظیمات JSON کپی شد.");
                                }
                                if ui
                                    .button(lang.t("Test Local MCP Server", "تست سریع سرور MCP"))
                                    .clicked()
                                {
                                    *view.mcp_status = match run_mcp_self_test(
                                        &PathBuf::from(view.exe_path),
                                        &PathBuf::from(&*view.mcp_workspace_root),
                                    ) {
                                        Ok(n) => format!("PASS: initialize + tools/list = {n} tools"),
                                        Err(e) => format!("FAIL: {e}"),
                                    };
                                }
                            });
                        }
                        Err(e) => {
                            ui.colored_label(pal.danger, e);
                        }
                    }
                    if !view.mcp_status.is_empty() {
                        ui.label(RichText::new(&*view.mcp_status).small().color(pal.success));
                    }
                }
                AiTab::ByokCopilot => {
                    ui.label(
                        RichText::new(lang.t(
                            "RAM-only key storage (never saved to disk, logs, exports, or git).",
                            "کلید API فقط در حافظه موقت RAM نگهداری می‌شود و هیچ‌جا ذخیره نمی‌شود.",
                        ))
                        .small()
                        .color(pal.warning),
                    );
                    let prev = *view.byok_provider;
                    egui::ComboBox::from_id_salt("byok_provider")
                        .selected_text(view.byok_provider.label())
                        .show_ui(ui, |ui| {
                            for p in ByokProvider::ALL {
                                ui.selectable_value(view.byok_provider, p, p.label());
                            }
                        });
                    if *view.byok_provider != prev {
                        *view.byok_base_url = view.byok_provider.default_base_url().to_owned();
                        *view.byok_model = view.byok_provider.default_model().to_owned();
                    }
                    ui.horizontal(|ui| {
                        ui.label("Base URL:");
                        ui.text_edit_singleline(view.byok_base_url);
                        if ui
                            .add_enabled(
                                !view.ollama_checking,
                                egui::Button::new(lang.t("Check Local Ollama", "بررسی Ollama محلی")),
                            )
                            .clicked()
                        {
                            action = AiHubAction::CheckOllama;
                        }
                    });
                    if view.ollama_checking {
                        ui.label(
                            RichText::new(lang.t("Checking 127.0.0.1:11434...", "در حال بررسی Ollama..."))
                                .small()
                                .color(pal.text_secondary),
                        );
                    } else if !view.ollama_status.is_empty() {
                        ui.label(RichText::new(view.ollama_status).small().color(pal.accent_text));
                    }
                    ui.horizontal(|ui| {
                        ui.label("Model:");
                        ui.text_edit_singleline(view.byok_model);
                    });
                    ui.horizontal(|ui| {
                        ui.label("API Key:");
                        ui.add(
                            egui::TextEdit::singleline(view.byok_key.as_mut_string())
                                .password(true)
                                .hint_text(if view.byok_provider.requires_key() {
                                    "RAM only"
                                } else {
                                    "Optional for local Ollama"
                                }),
                        );
                        if ui.small_button(lang.t("Clear", "پاک‌سازی")).clicked() {
                            view.byok_key.clear();
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        let prompts = [
                            (
                                lang.t("Analyze convergence", "تحلیل همگرایی فعلی"),
                                "Analyze the current simulation snapshot residuals, mass_imbalance, and validation status strictly without inventing numbers.",
                            ),
                            (
                                lang.t("Tighter settings", "پیشنهاد تنظیمات دقیق‌تر"),
                                "Suggest appropriate grid/iteration/tolerance adjustments for the current case.",
                            ),
                            (
                                lang.t("Ref & caveats", "مقایسه با مرجع و محدودیت‌ها"),
                                "Summarize reference comparisons and clearly note what remains Unproven.",
                            ),
                            (
                                lang.t("Run GCI study", "اجرای مطالعه GCI"),
                                "Run a 3-grid GCI study for the current case using run_gci_study.",
                            ),
                        ];
                        for (lbl, txt) in prompts {
                            if ui.small_button(lbl).clicked() {
                                action = AiHubAction::SendMessage(txt.to_owned());
                            }
                        }
                    });
                    if let Some(pending) = &*view.pending_tool {
                        let tool_name = pending.name.clone();
                        let args_preview = pending.arguments.to_string();
                        egui::Frame::new()
                            .fill(pal.card_bg)
                            .stroke(Stroke::new(1.0_f32, pal.warning))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::same(6))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(lang.t(
                                        &format!(
                                            "Approval required before running heavy tool `{tool_name}`:"
                                        ),
                                        &format!(
                                            "پیش از اجرای ابزار سنگین `{tool_name}` تأیید کنید:"
                                        ),
                                    ))
                                    .small()
                                    .strong(),
                                );
                                ui.label(RichText::new(args_preview).monospace().small());
                                ui.horizontal(|ui| {
                                    if ui
                                        .button(lang.t("Approve & Run", "تأیید و اجرا"))
                                        .clicked()
                                    {
                                        action = AiHubAction::ApprovePending;
                                    }
                                    if ui.button(lang.t("Cancel", "انصراف")).clicked() {
                                        *view.pending_tool = None;
                                    }
                                });
                            });
                    }
                    egui::ScrollArea::vertical()
                        .max_height(180.0)
                        .show(ui, |ui| {
                            for (role, text) in view.byok_chat {
                                let rendered = match lang {
                                    Lang::En => text.clone(),
                                    Lang::Fa => fa_bidi::wrap_and_shape_rtl(text, 56),
                                };
                                ui.label(RichText::new(format!("[{role}]")).strong().small());
                                ui.label(rendered);
                                ui.separator();
                            }
                            if view.byok_busy {
                                ui.label(
                                    lang.t("Contacting provider...", "در حال ارتباط با سرویس..."),
                                );
                            }
                        });
                    ui.horizontal(|ui| {
                        ui.text_edit_singleline(view.byok_prompt);
                        let send_ok = !view.byok_busy && !view.byok_prompt.trim().is_empty();
                        if ui
                            .add_enabled(send_ok, egui::Button::new(lang.t("Send", "ارسال")))
                            .clicked()
                        {
                            action = AiHubAction::SendMessage(view.byok_prompt.clone());
                        }
                    });
                }
            }
        });
    *view.open = is_open;
    action
}

/// Render the lightweight **`Lab Manual` / `آزمایشگاه‌ها`** drawer with 1-click loading for all
/// 6 solved offline coursework labs under `examples/lab_manual/`.
pub fn draw_lab_manual_drawer(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    open: &mut bool,
) -> Option<usize> {
    let mut is_open = *open;
    let mut selected_idx = None;
    let handbook_dir = crate::project_bridge::find_lab_manual_dir();

    egui::Window::new(lang.t(
        "Offline Lab Manual (6 Solved Labs)",
        "آزمایشگاه‌ها (6 تمرین حل‌شده آفلاین)",
    ))
    .open(&mut is_open)
    .default_width(560.0)
    .default_height(430.0)
    .show(ctx, |ui| {
        ui.label(
            RichText::new(lang.t(
                "100% offline coursework labs — click Load to configure the workbench immediately.",
                "آزمایشگاه‌های کاملاً آفلاین درسی — با یک کلیک تمرین داخل میزکار بارگذاری می‌شود.",
            ))
            .small()
            .color(pal.text_secondary),
        );
        if let Some(dir) = &handbook_dir {
            let fname = match lang {
                Lang::Fa => "lab_handbook_fa.html",
                Lang::En => "lab_handbook_en.html",
            };
            ui.label(
                RichText::new(format!("Printable handbook: {}", dir.join(fname).display()))
                    .monospace()
                    .small()
                    .color(pal.accent_text),
            );
        }
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("lab_manual_scroll")
            .show(ui, |ui| {
                for (idx, lab) in crate::project_bridge::BUILTIN_LABS.iter().enumerate() {
                    egui::Frame::new()
                        .fill(pal.card_bg)
                        .stroke(Stroke::new(0.8_f32, pal.border))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new(lang.t(lab.title_en, lab.title_fa))
                                            .strong()
                                            .small()
                                            .color(pal.text_primary),
                                    );
                                    ui.label(
                                        RichText::new(lang.t(lab.ref_en, lab.ref_fa))
                                            .monospace()
                                            .small()
                                            .color(pal.text_secondary),
                                    );
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.button(lang.t("Load Lab", "بارگذاری")).clicked()
                                        {
                                            selected_idx = Some(idx);
                                        }
                                    },
                                );
                            });
                        });
                    ui.add_space(4.0);
                }
            });
    });

    *open = is_open;
    selected_idx
}
