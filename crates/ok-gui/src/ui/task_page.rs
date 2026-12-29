//! Focused single-node Task Page rendered below the Outline Tree in the fixed `LEFT` panel.
//!
//! Displays **only** the concise controls relevant to the currently selected [`TaskPageKind`],
//! tucking low-level numerical knobs (`Precond`, `log10(Tol)`, `Threads`) behind a collapsible
//! `Advanced Settings` toggle and keeping the `Smart Advisor` direct and noise-free.

use egui::{CornerRadius, Margin, RichText, Stroke, Vec2};
use ok_linalg::{ComputeGovernor, PowerProfile, RuntimeTelemetry};
use ok_mesh::CoordinateSystem;

use crate::advisor::{
    backend_explanation_with_governor, format_live_telemetry, post_solve_warnings, preset_values,
    SolverPreset,
};
use crate::i18n::Lang;
use crate::ui::console_dock::ConsoleDockTab;
use crate::ui::drawers::{draw_custom_bc_card, draw_geometry_builder_card};
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::outline_tree::{OutlineNodeKind, TaskPageKind};
use crate::ui::theme::{icon_label_button, Palette};
use crate::viewport::FieldKind;
use crate::worker::{
    BackendChoice, CaseChoice, CustomFluidConfig, CustomPatchBc, LoadedMeshInfo,
    ParametricBuilderState, PrecondChoice, RunOutcome,
};

/// Actions emitted from the active Task Page back to `OkGuiApp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskPageAction {
    None,
    CaseChanged,
    PresetApplied,
    StretchChanged,
    CoordChanged,
    BuildParametricMesh,
    LoadMsh,
    OpenWelcome,
    SelectVortexTransient,
    StartSolve,
    StopSolve,
    StartVortex,
    FitView,
    FieldChanged,
    MeshQualityChanged,
    RunGci,
    SaveProject,
    ExportCsv,
    ExportHtml,
    ExportVtu,
    ExportPvd,
    ToggleVvDrawer,
    ToggleLabsDrawer,
    ToggleSweepDrawer,
    ToggleAirfoilDrawer,
    ToggleMatChtDrawer,
    ToggleCompressibleDrawer,
    ToggleMultiphysicsDrawer,
    ToggleHeatSinkDrawer,
    ToggleEuler2dDrawer,
    ToggleCompareDrawer,
    RunGciAuto,
    ToggleView3d,
    ToggleCutLine,
    PowerProfileChanged,
    RecalibrateGovernor,
    SelectDockTab(ConsoleDockTab),
}

impl TaskPageAction {
    /// Convert standard workbench actions directly into [`crate::ui::ribbon::RibbonAction`].
    #[must_use]
    pub const fn to_ribbon_action(self) -> Option<crate::ui::ribbon::RibbonAction> {
        use crate::ui::ribbon::RibbonAction as R;
        Some(match self {
            Self::CaseChanged => R::CaseChanged,
            Self::PresetApplied => R::PresetApplied,
            Self::StretchChanged => R::StretchChanged,
            Self::BuildParametricMesh => R::BuildParametricMesh,
            Self::LoadMsh => R::LoadMsh,
            Self::SelectVortexTransient => R::SelectVortexTransient,
            Self::StartSolve => R::StartSolve,
            Self::StopSolve => R::StopSolve,
            Self::StartVortex => R::StartVortex,
            Self::FitView => R::FitView,
            Self::FieldChanged => R::FieldChanged,
            Self::MeshQualityChanged => R::MeshQualityChanged,
            Self::RunGci => R::RunGci,
            Self::SaveProject => R::SaveCase,
            Self::ExportCsv => R::ExportCsv,
            Self::ExportHtml => R::ExportHtml,
            Self::ExportVtu => R::ExportVtu,
            Self::ExportPvd => R::ExportPvd,
            Self::ToggleVvDrawer => R::ToggleVvDrawer,
            Self::ToggleLabsDrawer => R::ToggleLabsDrawer,
            Self::ToggleSweepDrawer => R::ToggleSweepDrawer,
            Self::ToggleAirfoilDrawer => R::ToggleAirfoilDrawer,
            Self::ToggleMatChtDrawer => R::ToggleMatChtDrawer,
            Self::ToggleCompressibleDrawer => R::ToggleCompressibleDrawer,
            Self::ToggleMultiphysicsDrawer => R::ToggleMultiphysicsDrawer,
            Self::ToggleCompareDrawer => R::ToggleCompareDrawer,
            Self::ToggleView3d => R::ToggleView3d,
            Self::None
            | Self::CoordChanged
            | Self::OpenWelcome
            | Self::ToggleCutLine
            | Self::ToggleHeatSinkDrawer
            | Self::ToggleEuler2dDrawer
            | Self::RunGciAuto
            | Self::PowerProfileChanged
            | Self::RecalibrateGovernor
            | Self::SelectDockTab(_) => return None,
        })
    }
}

/// Mutable state borrowed by [`draw_task_page`].
pub struct TaskPageState<'a> {
    pub lang: Lang,
    pub pal: &'a Palette,
    pub active_node: OutlineNodeKind,
    pub case_choice: &'a mut CaseChoice,
    pub coord_system: &'a mut CoordinateSystem,
    pub geo_builder_open: &'a mut bool,
    pub geo_state: &'a mut ParametricBuilderState,
    pub loaded_mesh_info: Option<&'a LoadedMeshInfo>,
    pub custom_fluid: &'a mut CustomFluidConfig,
    pub custom_patch_bcs: &'a mut [CustomPatchBc],
    pub selected_patch: &'a mut Option<String>,
    pub grid_n: &'a mut usize,
    pub use_wall_stretch: &'a mut bool,
    pub mesh_stretch_beta: &'a mut f64,
    pub param_val: &'a mut f64,
    pub backend_choice: &'a mut BackendChoice,
    pub precond_choice: &'a mut PrecondChoice,
    pub max_threads: &'a mut usize,
    pub logical_cpus: usize,
    pub max_iterations: &'a mut usize,
    pub residual_tol_exp: &'a mut f64,
    pub advanced_open: &'a mut bool,
    pub running: bool,
    pub gci_running: bool,
    pub transient_selected: bool,
    pub has_snapshot: bool,
    pub has_temperature: bool,
    pub field_kind: &'a mut FieldKind,
    pub show_vectors: &'a mut bool,
    pub show_streamlines: &'a mut bool,
    pub show_wireframe: &'a mut bool,
    pub smooth_contour: &'a mut bool,
    pub cut_line_open: bool,
    pub mesh_cells: Option<usize>,
    pub mesh_quality: Option<&'a str>,
    pub mesh_non_orth_deg: Option<f64>,
    pub mesh_skewness: Option<&'a str>,
    pub mesh_quality_summary: Option<&'a str>,
    pub vortex_re: &'a mut f64,
    pub vortex_dt: &'a mut f64,
    pub vortex_steps: &'a mut usize,
    pub live_iter_label: &'a str,
    pub outcome: Option<&'a RunOutcome>,
    pub workbench_error: Option<&'a str>,
    pub advisor_expanded: bool,
    pub gpu_label: &'a str,
    pub governor: &'a mut ComputeGovernor,
    pub live_telemetry: Option<RuntimeTelemetry>,
}

/// Logical Persian labels rendered inside Task Pages (single-pass tested).
#[must_use]
pub fn task_page_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "صفحه وظیفه",
        "شروع حل",
        "توقف",
        "تنظیمات پیشرفته",
        "مشاور هوشمند",
        "سریع",
        "متعادل",
        "دقیق",
        "کشیدگی دیواره",
        "کیفیت مش",
        "بدون نقشه",
        "عدم تعامد",
        "کجی سلول",
        "نسبت منظر",
        "بانک مواد",
        "ایرفویل NACA",
        "انتقال حرارت مزدوج",
        "جریان تراکم‌پذیر",
        "جاروب پارامتریک",
        "آزمایشگاه‌ها",
        "خروجی CSV",
        "گزارش HTML",
        "پروفایل مصرف",
        "اقتصادی",
        "حداکثر توان",
        "کالیبراسیون مجدد",
    ]
}

/// Render ONLY the active node's Task Page plus the compact Smart Advisor card.
#[allow(clippy::too_many_lines)]
pub fn draw_task_page(ui: &mut egui::Ui, st: &mut TaskPageState<'_>) -> TaskPageAction {
    let l = st.lang;
    let pal = st.pal;
    let mut act = TaskPageAction::None;

    let tok = pal.tokens();
    egui::Frame::new()
        .fill(pal.card_bg)
        .stroke(Stroke::new(tok.stroke_normal, pal.border))
        .corner_radius(CornerRadius::same(tok.radius_lg))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            // Task Page Header with soft icon badge
            ui.horizontal(|ui| {
                let (badge_r, _) = ui.allocate_exact_size(Vec2::splat(26.0), egui::Sense::hover());
                ui.painter().rect_filled(
                    badge_r,
                    CornerRadius::same(tok.radius_md),
                    pal.accent_soft,
                );
                paint_icon_themed(
                    ui.painter(),
                    badge_r.shrink(4.0),
                    st.active_node.icon(),
                    pal,
                    true,
                );
                ui.add_space(4.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    ui.label(
                        RichText::new(l.t("Task Page", "صفحه وظیفه"))
                            .size(tok.font_caption)
                            .color(pal.text_secondary),
                    );
                    ui.label(
                        RichText::new(l.t(st.active_node.raw_en(), st.active_node.raw_fa()))
                            .strong()
                            .size(tok.font_section)
                            .color(pal.text_primary),
                    );
                });
            });
            ui.add_space(2.0);
            ui.separator();

            if let Some(err) = st.workbench_error {
                ui.label(
                    RichText::new(l.t_wrap(&format!("Notice: {err}"), &format!("خطا: {err}"), 34))
                        .small()
                        .color(pal.danger),
                );
                ui.add_space(4.0);
            }

            match st.active_node.task_page() {
                TaskPageKind::General => {
                    ui.label(
                        RichText::new(l.t("Active Case", "کیس فعال"))
                            .small()
                            .color(pal.text_secondary),
                    );
                    let prev_case = *st.case_choice;
                    egui::ComboBox::from_id_salt("tp_case_combo")
                        .width(ui.available_width().max(180.0))
                        .selected_text(match *st.case_choice {
                            CaseChoice::Poiseuille2D => l.case_label("poiseuille"),
                            CaseChoice::PipeAxisym => l.case_label("pipe_axisym"),
                            CaseChoice::Cavity => l.case_label("cavity"),
                            CaseChoice::DeVahlDavis => l.case_label("de_vahl_davis"),
                            CaseChoice::Bfs => l.case_label("bfs"),
                            CaseChoice::CustomFile => l.case_label("custom"),
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                st.case_choice,
                                CaseChoice::Poiseuille2D,
                                l.case_label("poiseuille"),
                            );
                            ui.selectable_value(
                                st.case_choice,
                                CaseChoice::PipeAxisym,
                                l.case_label("pipe_axisym"),
                            );
                            ui.selectable_value(
                                st.case_choice,
                                CaseChoice::Cavity,
                                l.case_label("cavity"),
                            );
                            ui.selectable_value(
                                st.case_choice,
                                CaseChoice::DeVahlDavis,
                                l.case_label("de_vahl_davis"),
                            );
                            ui.selectable_value(
                                st.case_choice,
                                CaseChoice::Bfs,
                                l.case_label("bfs"),
                            );
                            ui.selectable_value(
                                st.case_choice,
                                CaseChoice::CustomFile,
                                l.case_label("custom"),
                            );
                        });
                    if *st.case_choice != prev_case {
                        act = TaskPageAction::CaseChanged;
                    }

                    ui.add_space(4.0);
                    let prev_coord = *st.coord_system;
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(
                            st.coord_system,
                            CoordinateSystem::Planar2D,
                            l.t("Planar 2D", "مسطح (2D Planar)"),
                        );
                        ui.selectable_value(
                            st.coord_system,
                            CoordinateSystem::Axisymmetric2D,
                            l.t("Axisymmetric", "متقارن‌محوری"),
                        );
                    });
                    if *st.coord_system != prev_coord {
                        act = TaskPageAction::CoordChanged;
                    }

                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if icon_label_button(
                            ui,
                            IconKind::Geometry,
                            &l.t("Geometry Builder", "سازنده هندسه"),
                            *st.geo_builder_open,
                            true,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            *st.geo_builder_open = !*st.geo_builder_open;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Open,
                            &l.t("Load .msh", "بارگذاری فایل .msh"),
                            false,
                            true,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::LoadMsh;
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        if icon_label_button(
                            ui,
                            IconKind::Vortex,
                            &l.t("Vortex Shedding", "گردابه‌ریزی گذرا"),
                            st.transient_selected,
                            !st.running,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::SelectVortexTransient;
                        }
                        if ui.small_button(l.t("Quick Start", "شروع سریع")).clicked() {
                            act = TaskPageAction::OpenWelcome;
                        }
                    });

                    if *st.geo_builder_open {
                        ui.add_space(6.0);
                        if draw_geometry_builder_card(ui, l, pal, st.geo_state) {
                            act = TaskPageAction::BuildParametricMesh;
                        }
                    }
                }
                TaskPageKind::Models => {
                    ui.label(
                        RichText::new(l.t("Flow & Thermal Physics", "مدل جریان و انتقال حرارت"))
                            .small()
                            .color(pal.text_secondary),
                    );
                    if matches!(*st.case_choice, CaseChoice::Cavity) {
                        ui.add(
                            egui::DragValue::new(st.param_val)
                                .prefix("Re=")
                                .range(10.0..=10000.0),
                        );
                    } else if matches!(*st.case_choice, CaseChoice::DeVahlDavis) {
                        if *st.param_val < 500.0 {
                            *st.param_val = 1e4;
                        }
                        ui.add(
                            egui::DragValue::new(st.param_val)
                                .prefix("Ra=")
                                .range(1e3..=1e6),
                        );
                    } else if matches!(*st.case_choice, CaseChoice::Bfs) {
                        if *st.param_val < 1000.0 {
                            *st.param_val = 36000.0;
                        }
                        ui.add(
                            egui::DragValue::new(st.param_val)
                                .prefix("Re=")
                                .range(1000.0..=1e5),
                        );
                        ui.label(
                            RichText::new(l.t("Turbulence: k-ω SST", "آشفتگی: k-ω SST"))
                                .small()
                                .color(pal.accent_text),
                        );
                    } else if matches!(*st.case_choice, CaseChoice::PipeAxisym) {
                        ui.label(
                            RichText::new(l.t(
                                "Axisymmetric laminar: 64/Re_D, Nu_D=48/11",
                                "لوله متقارن‌محوری آرام: 64/Re_D و Nu_D=48/11",
                            ))
                            .small()
                            .color(pal.accent_text),
                        );
                    } else {
                        ui.checkbox(
                            &mut st.custom_fluid.solve_energy,
                            l.t("Solve Energy (T)", "حل انرژی (T)"),
                        );
                    }

                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(l.t("Specialized Modules", "ماژول‌های تخصصی"))
                            .small()
                            .color(pal.text_secondary),
                    );
                    if icon_label_button(
                        ui,
                        IconKind::Airfoil,
                        &l.t("NACA Airfoil", "ایرفویل NACA"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleAirfoilDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Cht,
                        &l.t("Conjugate Heat (CHT)", "انتقال حرارت مزدوج"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleMatChtDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Compressible,
                        &l.t("Compressible Gas", "جریان تراکم‌پذیر"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleCompressibleDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Physics,
                        &l.t("Multiphysics", "چندفیزیکی"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleMultiphysicsDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Cht,
                        &l.t("Heat Sink + Pareto", "هیت‌سینک پره‌دار"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleHeatSinkDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Compressible,
                        &l.t("2D Euler Shock", "اویلر دوبعدی"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleEuler2dDrawer;
                    }
                    if ui.button(l.t("Compare A / B", "مقایسه دو کیس")).clicked() {
                        act = TaskPageAction::ToggleCompareDrawer;
                    }
                }
                TaskPageKind::Materials => {
                    let is_iso_rescaled = matches!(
                        *st.case_choice,
                        CaseChoice::Bfs | CaseChoice::Cavity | CaseChoice::Poiseuille2D
                    );
                    if is_iso_rescaled {
                        ui.label(
                            RichText::new(l.t(
                                "Mode: Isothermal (Re-scaled μ)",
                                "حالت: هم‌دما — Isothermal (Re-scaled μ)",
                            ))
                            .small()
                            .strong()
                            .color(pal.accent_text),
                        );
                        let eff_mu = match *st.case_choice {
                            CaseChoice::Bfs | CaseChoice::Cavity => 1.0 / st.param_val.max(10.0),
                            _ => 0.01,
                        };
                        ui.label(
                            RichText::new(format!(
                                "ρ = 1.0 kg/m³\nμ_eff = {eff_mu:.4e} Pa·s (1/Re)\nEnergy eq: OFF (isothermal)"
                            ))
                            .monospace()
                            .small()
                            .color(pal.text_primary),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "ρ = {} kg/m³\nμ = {} Pa·s\ncp = {} J/(kg·K)\nk = {} W/(m·K)",
                                st.custom_fluid.rho,
                                st.custom_fluid.mu,
                                st.custom_fluid.cp,
                                st.custom_fluid.k
                            ))
                            .monospace()
                            .small()
                            .color(pal.text_primary),
                        );
                    }
                    ui.add_space(4.0);
                    if matches!(*st.case_choice, CaseChoice::CustomFile) {
                        ui.horizontal(|ui| {
                            ui.label("ρ:");
                            ui.add(egui::DragValue::new(&mut st.custom_fluid.rho).speed(0.5));
                            ui.label("μ:");
                            ui.add(
                                egui::DragValue::new(&mut st.custom_fluid.mu)
                                    .speed(1e-4)
                                    .max_decimals(6),
                            );
                        });
                    }
                    ui.add_space(4.0);
                    if icon_label_button(
                        ui,
                        IconKind::Materials,
                        &l.t("Open Materials DB", "بانک مواد"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleMatChtDrawer;
                    }
                }
                TaskPageKind::BoundaryConditions => {
                    let picked = st.selected_patch.as_deref().unwrap_or("—");
                    ui.label(
                        RichText::new(l.t(
                            &format!("Selected boundary: {picked}"),
                            &format!("مرز انتخاب‌شده: {picked}"),
                        ))
                        .small()
                        .strong()
                        .color(if st.selected_patch.is_some() {
                            pal.accent_cyan
                        } else {
                            pal.text_secondary
                        }),
                    );
                    ui.label(
                        RichText::new(l.t(
                            "Click any edge in the viewport to pick it directly.",
                            "روی لبه‌های مدل در بوم کلیک کنید.",
                        ))
                        .small()
                        .color(pal.text_secondary),
                    );
                    if let Some(info) = st.loaded_mesh_info {
                        ui.add_space(4.0);
                        draw_custom_bc_card(
                            ui,
                            l,
                            pal,
                            info,
                            st.custom_fluid,
                            st.custom_patch_bcs,
                            st.selected_patch,
                        );
                    }
                }
                TaskPageKind::MeshQuality => {
                    if !matches!(*st.case_choice, CaseChoice::CustomFile) {
                        ui.horizontal_wrapped(|ui| {
                            for (preset, en, fa) in [
                                (SolverPreset::Fast, "Fast", "سریع"),
                                (SolverPreset::Balanced, "Balanced", "متعادل"),
                                (SolverPreset::Accurate, "Accurate", "دقیق"),
                            ] {
                                if ui.button(l.t(en, fa)).clicked() {
                                    let (n, it, tol) = preset_values(*st.case_choice, preset);
                                    *st.grid_n = n;
                                    *st.max_iterations = it;
                                    *st.residual_tol_exp = tol;
                                    act = TaskPageAction::PresetApplied;
                                }
                            }
                        });
                        let prev_n = *st.grid_n;
                        ui.add(
                            egui::Slider::new(st.grid_n, 8..=64).text(l.t("Grid N", "ابعاد مش")),
                        );
                        if *st.grid_n != prev_n {
                            act = TaskPageAction::PresetApplied;
                        }
                        let prev_en = *st.use_wall_stretch;
                        let prev_beta = *st.mesh_stretch_beta;
                        ui.checkbox(st.use_wall_stretch, l.t("Wall β", "کشیدگی دیواره"));
                        ui.add_enabled(
                            *st.use_wall_stretch,
                            egui::Slider::new(st.mesh_stretch_beta, 1.0..=2.5)
                                .fixed_decimals(2)
                                .text("β"),
                        );
                        if *st.use_wall_stretch != prev_en
                            || (*st.mesh_stretch_beta - prev_beta).abs() > 1e-6
                        {
                            act = TaskPageAction::StretchChanged;
                        }
                    } else if icon_label_button(
                        ui,
                        IconKind::Mesh,
                        &l.t("Rebuild Mesh", "بازسازی مش"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::BuildParametricMesh;
                    }

                    ui.checkbox(st.show_wireframe, l.t("Show Mesh", "شبکه مش"));
                    ui.separator();
                    ui.label(
                        RichText::new(l.t("Quality Map", "کیفیت مش"))
                            .small()
                            .color(pal.text_secondary),
                    );
                    ui.horizontal_wrapped(|ui| {
                        for (mode_opt, en, fa) in [
                            (None, "Off", "بدون نقشه"),
                            (Some(FieldKind::MeshNonOrth), "Non-Orth", "عدم تعامد"),
                            (Some(FieldKind::MeshSkewness), "Skew", "کجی سلول"),
                            (Some(FieldKind::MeshAspectRatio), "AR", "نسبت منظر"),
                        ] {
                            let selected = match mode_opt {
                                None => !st.field_kind.is_mesh_quality(),
                                Some(k) => *st.field_kind == k,
                            };
                            if ui.selectable_label(selected, l.t(en, fa)).clicked() {
                                *st.field_kind = mode_opt.unwrap_or(FieldKind::VelocityMag);
                                act = TaskPageAction::MeshQualityChanged;
                            }
                        }
                    });
                    if let Some(cells) = st.mesh_cells {
                        let q_s = st.mesh_quality.unwrap_or("-");
                        let sk_s = st.mesh_skewness.unwrap_or("-");
                        let no_s = st
                            .mesh_non_orth_deg
                            .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}°"));
                        ui.label(
                            RichText::new(format!(
                                "cells={cells} | q={q_s}\nskew={sk_s} | non_orth={no_s}"
                            ))
                            .monospace()
                            .small()
                            .color(pal.accent_text),
                        );
                        if let Some(sum) = st.mesh_quality_summary {
                            ui.label(
                                RichText::new(sum)
                                    .monospace()
                                    .small()
                                    .color(pal.text_secondary),
                            );
                        }
                    }
                }
                TaskPageKind::MethodsControls => {
                    ui.label(
                        RichText::new(l.t("Compute Engine", "موتور محاسباتی"))
                            .small()
                            .color(pal.text_secondary),
                    );
                    let prev_bk = *st.backend_choice;
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(st.backend_choice, BackendChoice::Auto, "Auto");
                        ui.selectable_value(
                            st.backend_choice,
                            BackendChoice::GpuFirst,
                            "GPU-First",
                        );
                        ui.selectable_value(st.backend_choice, BackendChoice::Cpu, "CPU");
                    });
                    if *st.backend_choice == BackendChoice::GpuFirst
                        && prev_bk != BackendChoice::GpuFirst
                    {
                        *st.max_threads = 2;
                    }

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(l.t("Power Profile", "پروفایل مصرف"))
                            .small()
                            .color(pal.text_secondary),
                    );
                    let prev_prof = st.governor.cal.profile;
                    ui.horizontal_wrapped(|ui| {
                        for p in PowerProfile::ALL {
                            if ui
                                .selectable_label(
                                    st.governor.cal.profile == p,
                                    l.t(p.label_en(), p.label_fa()),
                                )
                                .clicked()
                            {
                                st.governor.cal.profile = p;
                                *st.max_threads = p.recommended_threads(st.logical_cpus);
                            }
                        }
                    });
                    if st.governor.cal.profile != prev_prof {
                        act = TaskPageAction::PowerProfileChanged;
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .small_button(l.t("Recalibrate", "کالیبراسیون مجدد"))
                            .clicked()
                        {
                            act = TaskPageAction::RecalibrateGovernor;
                        }
                        ui.label(
                            RichText::new(format!(
                                "xover={} | {:.1} ms",
                                st.governor.cal.crossover_cells,
                                st.governor.cal.calibration_ms
                            ))
                            .monospace()
                            .small()
                            .color(pal.text_secondary),
                        );
                    });

                    ui.add_space(4.0);
                    if icon_label_button(
                        ui,
                        IconKind::Settings,
                        &l.t("Advanced Settings", "تنظیمات پیشرفته"),
                        *st.advanced_open,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        *st.advanced_open = !*st.advanced_open;
                    }
                    if *st.advanced_open {
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(st.precond_choice, PrecondChoice::Amg, "AMG");
                            ui.selectable_value(
                                st.precond_choice,
                                PrecondChoice::GpuPcg,
                                "GPU-PCG",
                            );
                            ui.selectable_value(st.precond_choice, PrecondChoice::Sgs, "SGS");
                        });
                        ui.add(
                            egui::DragValue::new(st.max_iterations)
                                .prefix("iters=")
                                .range(50..=10000),
                        );
                        ui.add(
                            egui::Slider::new(st.residual_tol_exp, -9.0..=-3.0)
                                .text(l.t("Tolerance exp", "توان تلرانس")),
                        );
                        ui.add(
                            egui::Slider::new(st.max_threads, 1..=st.logical_cpus)
                                .text(l.t("CPU Threads", "ترد CPU")),
                        );
                    }
                }
                TaskPageKind::Initialization => {
                    ui.label(
                        RichText::new(l.t(
                            "Preview mesh & reset view before running.",
                            "پیش‌نمایش مش و بازنشانی نما پیش از حل.",
                        ))
                        .small()
                        .color(pal.text_secondary),
                    );
                    ui.horizontal_wrapped(|ui| {
                        if icon_label_button(
                            ui,
                            IconKind::Mesh,
                            &l.t("Reset Preview", "بازسازی مش"),
                            false,
                            true,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = if matches!(*st.case_choice, CaseChoice::CustomFile) {
                                TaskPageAction::BuildParametricMesh
                            } else {
                                TaskPageAction::PresetApplied
                            };
                        }
                        if icon_label_button(
                            ui,
                            IconKind::FitView,
                            &l.t("Fit View", "نمای کامل (F)"),
                            false,
                            st.has_snapshot,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::FitView;
                        }
                    });
                }
                TaskPageKind::RunCalculation => {
                    ui.horizontal(|ui| {
                        if icon_label_button(
                            ui,
                            IconKind::Play,
                            &l.t("Start Solve", "شروع حل"),
                            false,
                            !st.running,
                            pal,
                            Some(pal.badge_ok_bg),
                        )
                        .clicked()
                        {
                            act = TaskPageAction::StartSolve;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Stop,
                            &l.t("Stop", "توقف"),
                            false,
                            st.running,
                            pal,
                            Some(pal.badge_danger_bg),
                        )
                        .clicked()
                        {
                            act = TaskPageAction::StopSolve;
                        }
                    });
                    if st.running {
                        ui.label(
                            RichText::new(st.live_iter_label)
                                .monospace()
                                .small()
                                .color(pal.warning),
                        );
                    }
                    if st.transient_selected {
                        ui.separator();
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                egui::DragValue::new(st.vortex_re)
                                    .prefix("Re=")
                                    .speed(5.0)
                                    .range(10.0..=2000.0),
                            );
                            ui.add(
                                egui::DragValue::new(st.vortex_dt)
                                    .prefix("dt=")
                                    .speed(0.01)
                                    .range(0.01..=0.5),
                            );
                            ui.add(
                                egui::DragValue::new(st.vortex_steps)
                                    .prefix("steps=")
                                    .range(20..=2000),
                            );
                        });
                        if icon_label_button(
                            ui,
                            IconKind::Vortex,
                            &l.t("Run Vortex", "اجرای گردابه‌ریزی"),
                            false,
                            !st.running,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::StartVortex;
                        }
                    }
                    if let Some(o) = st.outcome {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!(
                                "{} | {} iters | mass={:.2e}",
                                o.termination, o.iterations, o.mass_imbalance
                            ))
                            .monospace()
                            .small()
                            .color(if o.converged {
                                pal.success
                            } else {
                                pal.warning
                            }),
                        );
                    }
                }
                TaskPageKind::Graphics => {
                    ui.horizontal_wrapped(|ui| {
                        for (fk, lbl) in [
                            (FieldKind::VelocityMag, "|u|"),
                            (FieldKind::Pressure, "p"),
                            (FieldKind::VorticityZ, "ω_z"),
                            (FieldKind::DynamicPressure, "q"),
                        ] {
                            if ui.selectable_label(*st.field_kind == fk, lbl).clicked() {
                                *st.field_kind = fk;
                                act = TaskPageAction::FieldChanged;
                            }
                        }
                        if ui
                            .add_enabled(
                                st.has_temperature,
                                egui::SelectableLabel::new(
                                    *st.field_kind == FieldKind::Temperature,
                                    "T",
                                ),
                            )
                            .clicked()
                        {
                            *st.field_kind = FieldKind::Temperature;
                            act = TaskPageAction::FieldChanged;
                        }
                    });
                    ui.checkbox(st.show_vectors, l.t("Vectors", "بردارهای سرعت"));
                    ui.checkbox(st.show_streamlines, l.t("Streamlines", "خطوط جریان"));
                    ui.checkbox(st.show_wireframe, l.t("Mesh Overlay", "شبکه مش"));
                    if ui
                        .checkbox(st.smooth_contour, l.t("Smooth Contour", "نرم‌سازی کانتور"))
                        .changed()
                    {
                        act = TaskPageAction::FieldChanged;
                    }
                    ui.separator();
                    if ui
                        .button(l.t("Toggle 2D / 3D View", "تغییر نمای 2D / سه‌بعدی"))
                        .clicked()
                    {
                        act = TaskPageAction::ToggleView3d;
                    }
                }
                TaskPageKind::PlotsCutLine => {
                    ui.horizontal_wrapped(|ui| {
                        if ui.button(l.t("Residuals", "همگرایی")).clicked() {
                            act = TaskPageAction::SelectDockTab(ConsoleDockTab::Residuals);
                        }
                        if ui.button(l.t("XY Plots", "نمودارهای XY")).clicked() {
                            act = TaskPageAction::SelectDockTab(ConsoleDockTab::XyPolar);
                        }
                        if ui.button(l.t("Console", "کنسول")).clicked() {
                            act = TaskPageAction::SelectDockTab(ConsoleDockTab::Console);
                        }
                    });
                    ui.separator();
                    if icon_label_button(
                        ui,
                        IconKind::CutLine,
                        &l.t("Cut-Line / Rake", "برش خطی"),
                        st.cut_line_open,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleCutLine;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Sweep,
                        &l.t("Parametric Sweep", "جاروب پارامتریک"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleSweepDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Airfoil,
                        &l.t("Airfoil Polar", "ایرفویل NACA"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleAirfoilDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Cht,
                        &l.t("CHT Tool", "انتقال حرارت مزدوج"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleMatChtDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Compressible,
                        &l.t("Compressible Gas", "جریان تراکم‌پذیر"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleCompressibleDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Physics,
                        &l.t("Multiphysics", "چندفیزیکی"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleMultiphysicsDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Cht,
                        &l.t("Heat Sink + Pareto", "هیت‌سینک پره‌دار"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleHeatSinkDrawer;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::Compressible,
                        &l.t("2D Euler Shock", "اویلر دوبعدی"),
                        false,
                        true,
                        pal,
                        None,
                    )
                    .clicked()
                    {
                        act = TaskPageAction::ToggleEuler2dDrawer;
                    }
                    if ui.button(l.t("Compare A / B", "مقایسه دو کیس")).clicked() {
                        act = TaskPageAction::ToggleCompareDrawer;
                    }
                }
                TaskPageKind::ReportsExport => {
                    ui.horizontal_wrapped(|ui| {
                        if icon_label_button(
                            ui,
                            IconKind::Save,
                            &l.t("Save .okproj", "ذخیره پروژه"),
                            false,
                            true,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::SaveProject;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Export,
                            &l.t("Export CSV", "خروجی CSV"),
                            false,
                            st.has_snapshot,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::ExportCsv;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Report,
                            &l.t("HTML Report", "گزارش HTML"),
                            false,
                            st.has_snapshot,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::ExportHtml;
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add_enabled(st.has_snapshot, egui::Button::new(".vtu"))
                            .clicked()
                        {
                            act = TaskPageAction::ExportVtu;
                        }
                        if ui
                            .add_enabled(st.has_snapshot, egui::Button::new(".pvd"))
                            .clicked()
                        {
                            act = TaskPageAction::ExportPvd;
                        }
                        if ui
                            .add_enabled(!st.gci_running, egui::Button::new("GCI"))
                            .clicked()
                        {
                            act = TaskPageAction::RunGci;
                        }
                    });
                    if ui
                        .add_enabled(
                            !st.gci_running,
                            egui::Button::new(
                                l.t("Auto 3-Grid GCI Study", "مطالعهٔ GCI خودکار (۳ مش)"),
                            ),
                        )
                        .clicked()
                    {
                        act = TaskPageAction::RunGciAuto;
                    }
                    ui.horizontal_wrapped(|ui| {
                        if icon_label_button(
                            ui,
                            IconKind::VvMatrix,
                            &l.t("V&V Matrix", "ماتریس V&V"),
                            false,
                            true,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::ToggleVvDrawer;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Book,
                            &l.t("Labs", "آزمایشگاه‌ها"),
                            false,
                            true,
                            pal,
                            None,
                        )
                        .clicked()
                        {
                            act = TaskPageAction::ToggleLabsDrawer;
                        }
                    });
                }
            }
        });

    // Concise, deduplicated Smart Advisor card
    if st.advisor_expanded {
        ui.add_space(6.0);
        let force_gpu = matches!(*st.precond_choice, PrecondChoice::GpuPcg)
            && !matches!(*st.backend_choice, BackendChoice::Cpu);
        let tol_val = 10.0_f64.powf(*st.residual_tol_exp);
        egui::Frame::new()
            .fill(pal.card_bg)
            .stroke(Stroke::new(0.9_f32, pal.border))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::same(7))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let ic_r = ui
                        .allocate_exact_size(Vec2::splat(15.0), egui::Sense::hover())
                        .0;
                    paint_icon_themed(ui.painter(), ic_r, IconKind::AiSpark, pal, true);
                    ui.label(
                        RichText::new(l.t("Smart Advisor", "مشاور هوشمند"))
                            .small()
                            .strong()
                            .color(pal.accent_text),
                    );
                });
                ui.label(
                    RichText::new(backend_explanation_with_governor(
                        l,
                        *st.case_choice,
                        *st.grid_n,
                        *st.backend_choice,
                        force_gpu,
                        st.governor,
                    ))
                    .small()
                    .color(pal.text_primary),
                );
                if let Some(tel) = &st.live_telemetry {
                    ui.label(
                        RichText::new(format_live_telemetry(l, tel, st.governor))
                            .monospace()
                            .small()
                            .color(pal.accent_text),
                    );
                }
                if let Some(o) = st.outcome {
                    let mut seen = Vec::new();
                    for w in post_solve_warnings(l, o, tol_val) {
                        if !seen.contains(&w) {
                            ui.label(RichText::new(&w).small().color(pal.warning));
                            seen.push(w);
                        }
                    }
                }
            });
    }

    ui.add_space(4.0);
    ui.label(
        RichText::new(format!("GPU: {}", st.gpu_label))
            .small()
            .color(pal.text_secondary),
    );

    act
}
