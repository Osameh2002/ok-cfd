//! Top Quick Access Toolbar + 5-tab SolidWorks/AutoCAD-style CommandManager Ribbon.

use egui::{Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, Vec2};

use crate::advisor::{preset_values, SolverPreset};
use crate::fa_bidi;
use crate::i18n::Lang;
use crate::ui::theme::{icon_label_button, paint_icon, IconKind, Palette, ThemeMode};
use crate::viewport::FieldKind;
use crate::worker::{BackendChoice, CaseChoice, PrecondChoice};
use ok_mesh::CoordinateSystem;

/// Ordered 5-step engineering workflow tabs in the Ribbon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RibbonTab {
    #[default]
    Geometry,
    Mesh,
    PhysicsBcs,
    Solve,
    ResultsReport,
}

impl RibbonTab {
    pub const ALL: [Self; 5] = [
        Self::Geometry,
        Self::Mesh,
        Self::PhysicsBcs,
        Self::Solve,
        Self::ResultsReport,
    ];

    #[must_use]
    pub const fn icon(self) -> IconKind {
        match self {
            Self::Geometry => IconKind::Geometry,
            Self::Mesh => IconKind::Mesh,
            Self::PhysicsBcs => IconKind::Physics,
            Self::Solve => IconKind::Play,
            Self::ResultsReport => IconKind::Results,
        }
    }

    #[must_use]
    pub const fn raw_en(self) -> &'static str {
        match self {
            Self::Geometry => "1. Geometry",
            Self::Mesh => "2. Mesh",
            Self::PhysicsBcs => "3. Physics & BCs",
            Self::Solve => "4. Solve",
            Self::ResultsReport => "5. Results & Report",
        }
    }

    #[must_use]
    pub const fn raw_fa(self) -> &'static str {
        match self {
            Self::Geometry => "1. هندسه",
            Self::Mesh => "2. مش",
            Self::PhysicsBcs => "3. فیزیک و مرزها",
            Self::Solve => "4. حل",
            Self::ResultsReport => "5. نتایج و گزارش",
        }
    }

    #[must_use]
    pub fn label(self, lang: Lang) -> String {
        lang.t(self.raw_en(), self.raw_fa())
    }
}

/// Logical Persian labels rendered inside the Quick Access Toolbar & Ribbon (single-pass tested).
#[must_use]
pub fn ribbon_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "1. هندسه",
        "2. مش",
        "3. فیزیک و مرزها",
        "4. حل",
        "5. نتایج و گزارش",
        "باز کردن",
        "ذخیره پروژه",
        "آزمایشگاه‌ها",
        "خطوط جریان",
        "کانتور گسسته",
        "چرخندگی",
        "برش خطی",
        "جاروب پارامتریک",
        "ایرفویل NACA",
        "زاویه حمله",
        "ضریب برآ",
        "ضریب پسا",
        "منحنی پلار",
        "گشتاور ربع وتری",
        "بانک مواد",
        "انتقال حرارت مزدوج",
        "فصل مشترک",
        "مقاومت حرارتی",
        "آلومینیوم",
        "مس",
        "فولاد ضدزنگ",
        "جریان تراکم‌پذیر",
        "لوله ضربه Sod",
        "نازل همگرا-واگرا",
        "موج ضربه‌ای قائم",
        "عدد ماخ",
        "فشار سکون",
        "نقشه کیفیت مش",
        "بررسی Ollama محلی",
        "کشیدگی دیواره",
        "بدون نقشه",
        "عدم تعامد",
        "کجی سلول",
        "نسبت منظر",
        "نمای کامل (F)",
        "ماتریس V&V",
        "دستیار AI",
        "تم روشن",
        "تم تیره",
        "سازنده هندسه",
        "بارگذاری فایل .msh",
        "سریع",
        "متعادل",
        "دقیق",
        "ابعاد مش (N)",
        "شبکه مش",
        "حل انرژی (T)",
        "شار حرارتی ثابت",
        "شروع حل",
        "توقف",
        "گردابه‌ریزی گذرا",
        "تنظیمات پیشرفته",
        "پیش‌شرط‌ساز",
        "توان تلرانس",
        "حداکثر تکرار",
        "حداکثر ترد CPU",
        "بردارهای سرعت",
        "نرم‌سازی کانتور",
        "نمودار همگرایی",
        "نمودارهای تحلیلی XY",
        "خروجی CSV",
        "گزارش HTML",
        "مسطح (2D Planar)",
        "متقارن‌محوری (2D Axisymmetric)",
        "محور تقارن",
        "لوله دایره‌ای (Hagen-Poiseuille)",
    ]
}

/// Actions emitted by the Quick Access Toolbar & Ribbon back to the thin `OkGuiApp` coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RibbonAction {
    None,
    OpenCase,
    SaveCase,
    LoadMsh,
    FitView,
    ToggleVvDrawer,
    ToggleLabsDrawer,
    ToggleSweepDrawer,
    ToggleAirfoilDrawer,
    ToggleMatChtDrawer,
    ToggleCompressibleDrawer,
    ToggleAiHub,
    ToggleTheme,
    ToggleLang,
    ToggleGeoBuilder,
    BuildParametricMesh,
    StartSolve,
    StopSolve,
    SelectVortexTransient,
    StartVortex,
    RunGci,
    ExportCsv,
    ExportHtml,
    ExportVtu,
    ExportPvd,
    SelectConvergenceTab,
    SelectXyTab,
    CaseChanged,
    FieldChanged,
    MeshQualityChanged,
    StretchChanged,
    PresetApplied,
}

/// Mutable UI parameters borrowed cleanly by the Ribbon renderer.
pub struct RibbonState<'a> {
    pub lang: Lang,
    pub theme: ThemeMode,
    pub release_label: &'static str,
    pub active_tab: &'a mut RibbonTab,
    pub case_choice: &'a mut CaseChoice,
    pub coord_system: &'a mut CoordinateSystem,
    pub geo_builder_open: &'a mut bool,
    pub grid_n: &'a mut usize,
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
    pub has_snapshot: bool,
    pub has_temperature: bool,
    pub field_kind: &'a mut FieldKind,
    pub show_vectors: &'a mut bool,
    pub show_wireframe: &'a mut bool,
    pub smooth_contour: &'a mut bool,
    pub convergence_tab_active: bool,
    pub vv_open: bool,
    pub labs_open: bool,
    pub sweep_open: bool,
    pub airfoil_open: bool,
    pub ai_open: bool,
    pub is_dirty: bool,
    pub transient_selected: bool,
    pub selected_patch: Option<&'a str>,
    pub mesh_cells: Option<usize>,
    pub mesh_quality: Option<&'a str>,
    pub mesh_non_orth_deg: Option<f64>,
    pub mesh_skewness: Option<f64>,
    pub mesh_quality_summary: Option<&'a str>,
    pub use_wall_stretch: &'a mut bool,
    pub mesh_stretch_beta: &'a mut f64,
    pub vortex_re: &'a mut f64,
    pub vortex_dt: &'a mut f64,
    pub vortex_steps: &'a mut usize,
    pub live_iter_label: &'a str,
}

/// Render the compact Quick Access Toolbar + 5-tab CommandManager Ribbon inside a top panel.
pub fn draw_ribbon(ctx: &egui::Context, state: &mut RibbonState<'_>) -> RibbonAction {
    let pal = Palette::for_mode(state.theme);
    let l = state.lang;
    let mut action = RibbonAction::None;

    let frame = egui::Frame::new()
        .fill(pal.ribbon_bg)
        .inner_margin(Margin::symmetric(8, 4))
        .stroke(Stroke::new(1.0_f32, pal.border));

    egui::TopBottomPanel::top("ok_cad_ribbon")
        .frame(frame)
        .show(ctx, |ui| {
            // Row 1 — Quick Access Toolbar (brand + common actions + right-pinned toggles)
            ui.horizontal(|ui| {
                let logo_rect = ui
                    .allocate_exact_size(Vec2::splat(22.0), egui::Sense::hover())
                    .0;
                paint_icon(ui.painter(), logo_rect, IconKind::OkLogo, pal.accent);
                ui.label(
                    RichText::new("OK CFD")
                        .strong()
                        .size(14.0)
                        .color(pal.text_primary),
                );
                egui::Frame::new()
                    .fill(pal.accent_soft)
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::symmetric(5, 1))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(state.release_label)
                                .monospace()
                                .small()
                                .color(pal.accent_text),
                        );
                    });

                ribbon_sep(ui, &pal, 18.0);

                if icon_label_button(
                    ui,
                    IconKind::Open,
                    &l.t("Open", "باز کردن"),
                    false,
                    true,
                    &pal,
                    None,
                )
                .on_hover_text(l.t(
                    "Open project/case (.okproj, .json, .msh) — Ctrl+O",
                    "باز کردن پروژه یا کیس (.okproj, .json, .msh) — Ctrl+O",
                ))
                .clicked()
                {
                    action = RibbonAction::OpenCase;
                }
                let save_lbl = if state.is_dirty {
                    l.t("Save (.okproj)*", "ذخیره پروژه*")
                } else {
                    l.t("Save (.okproj)", "ذخیره پروژه")
                };
                if icon_label_button(ui, IconKind::Save, &save_lbl, false, true, &pal, None)
                    .on_hover_text(l.t(
                        "Save unified project (.okproj) — Ctrl+S",
                        "ذخیره فایل پروژه (.okproj) — Ctrl+S",
                    ))
                    .clicked()
                {
                    action = RibbonAction::SaveCase;
                }
                if icon_label_button(
                    ui,
                    IconKind::Book,
                    &l.t("Labs", "آزمایشگاه‌ها"),
                    state.labs_open,
                    true,
                    &pal,
                    None,
                )
                .on_hover_text(l.t(
                    "6 Solved Offline Coursework Labs",
                    "6 آزمایشگاه حل‌شده آفلاین",
                ))
                .clicked()
                {
                    action = RibbonAction::ToggleLabsDrawer;
                }
                if icon_label_button(
                    ui,
                    IconKind::Results,
                    &l.t("Sweep", "جاروب پارامتریک"),
                    state.sweep_open,
                    true,
                    &pal,
                    None,
                )
                .on_hover_text(l.t(
                    "Parametric Sweep (CSV + FA/EN HTML)",
                    "جاروب پارامتریک (CSV + گزارش HTML)",
                ))
                .clicked()
                {
                    action = RibbonAction::ToggleSweepDrawer;
                }
                if icon_label_button(
                    ui,
                    IconKind::Geometry,
                    &l.t("Airfoil", "ایرفویل NACA"),
                    state.airfoil_open,
                    true,
                    &pal,
                    None,
                )
                .on_hover_text(l.t(
                    "NACA 4-Digit C-grid Airfoil Polar",
                    "ایرفویل NACA با مش C-grid و منحنی پلار",
                ))
                .clicked()
                {
                    action = RibbonAction::ToggleAirfoilDrawer;
                }
                if icon_label_button(
                    ui,
                    IconKind::FitView,
                    &l.t("Fit View (F)", "نمای کامل (F)"),
                    false,
                    state.has_snapshot,
                    &pal,
                    None,
                )
                .on_hover_text(l.t(
                    "Fit model to viewport (F or double-click canvas)",
                    "تنظیم خودکار نما روی مدل (کلید F یا دابل‌کلیک)",
                ))
                .clicked()
                {
                    action = RibbonAction::FitView;
                }

                if state.running {
                    ribbon_sep(ui, &pal, 18.0);
                    ui.label(
                        RichText::new(state.live_iter_label)
                            .monospace()
                            .small()
                            .color(pal.warning),
                    );
                }

                // Pinned right in both EN and FA (no layout mirroring).
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lang_lbl = match l {
                        Lang::En => fa_bidi::shape_rtl("فارسی"),
                        Lang::Fa => "EN".to_owned(),
                    };
                    if icon_label_button(ui, IconKind::Globe, &lang_lbl, false, true, &pal, None)
                        .clicked()
                    {
                        action = RibbonAction::ToggleLang;
                    }

                    let (theme_icon, theme_lbl) = match state.theme {
                        ThemeMode::CadDark => (IconKind::Sun, l.t("Light", "تم روشن")),
                        ThemeMode::EngineeringLight => (IconKind::Moon, l.t("Dark", "تم تیره")),
                    };
                    if icon_label_button(ui, theme_icon, &theme_lbl, false, true, &pal, None)
                        .on_hover_text(state.theme.toggle_tooltip(l))
                        .clicked()
                    {
                        action = RibbonAction::ToggleTheme;
                    }

                    if icon_label_button(
                        ui,
                        IconKind::AiSpark,
                        &l.t("AI Assistant", "دستیار AI"),
                        state.ai_open,
                        true,
                        &pal,
                        None,
                    )
                    .clicked()
                    {
                        action = RibbonAction::ToggleAiHub;
                    }
                    if icon_label_button(
                        ui,
                        IconKind::VvMatrix,
                        &l.t("V&V Matrix", "ماتریس V&V"),
                        state.vv_open,
                        true,
                        &pal,
                        None,
                    )
                    .clicked()
                    {
                        action = RibbonAction::ToggleVvDrawer;
                    }
                });
            });

            ui.add_space(3.0);
            let div_y = ui.cursor().top();
            ui.painter().line_segment(
                [
                    Pos2::new(ui.max_rect().left() - 8.0, div_y),
                    Pos2::new(ui.max_rect().right() + 8.0, div_y),
                ],
                Stroke::new(1.0_f32, pal.border),
            );
            ui.add_space(3.0);

            // Row 2 — 5 staged CommandManager tabs
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for tab in RibbonTab::ALL {
                    let is_active = *state.active_tab == tab;
                    let text_col = if is_active {
                        pal.accent_text
                    } else {
                        pal.text_secondary
                    };
                    let lbl = tab.label(l);
                    let galley = ui.painter().layout_no_wrap(
                        lbl,
                        egui::FontId::proportional(12.5),
                        text_col,
                    );
                    let w = galley.size().x + 36.0;
                    let h = 28.0_f32;
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click());
                    if ui.is_rect_visible(rect) {
                        let bg = if is_active {
                            pal.panel_bg
                        } else if resp.hovered() {
                            pal.accent_soft
                        } else {
                            Color32::TRANSPARENT
                        };
                        ui.painter().rect_filled(
                            rect,
                            CornerRadius {
                                nw: 4,
                                ne: 4,
                                sw: 0,
                                se: 0,
                            },
                            bg,
                        );
                        if is_active {
                            ui.painter().rect_stroke(
                                rect,
                                CornerRadius {
                                    nw: 4,
                                    ne: 4,
                                    sw: 0,
                                    se: 0,
                                },
                                Stroke::new(1.0_f32, pal.border),
                                egui::StrokeKind::Inside,
                            );
                            // Active accent underline bar
                            let bar = Rect::from_min_max(
                                Pos2::new(rect.left() + 2.0, rect.bottom() - 2.5),
                                Pos2::new(rect.right() - 2.0, rect.bottom()),
                            );
                            ui.painter().rect_filled(bar, 1.0, pal.accent);
                        }
                        let ic_rect = Rect::from_center_size(
                            Pos2::new(rect.left() + 14.0, rect.center().y),
                            Vec2::splat(14.0),
                        );
                        paint_icon(ui.painter(), ic_rect, tab.icon(), text_col);
                        ui.painter().galley(
                            Pos2::new(
                                ic_rect.right() + 6.0,
                                rect.center().y - galley.size().y * 0.5,
                            ),
                            galley,
                            text_col,
                        );
                    }
                    if resp.clicked() {
                        *state.active_tab = tab;
                    }
                }
            });

            // Row 3 — Active Ribbon tab command strip
            let strip_frame = egui::Frame::new()
                .fill(pal.panel_bg)
                .corner_radius(CornerRadius::same(3))
                .stroke(Stroke::new(1.0_f32, pal.border))
                .inner_margin(Margin::symmetric(8, 6));

            strip_frame.show(ui, |ui| {
                ui.set_min_height(34.0);
                ui.horizontal_wrapped(|ui| match *state.active_tab {
                    RibbonTab::Geometry => {
                        ui.label(
                            RichText::new(l.t("Preset:", "پریست:"))
                                .small()
                                .color(pal.text_secondary),
                        );
                        let prev_case = *state.case_choice;
                        egui::ComboBox::from_id_salt("ribbon_case_combo")
                            .width(205.0)
                            .selected_text(match *state.case_choice {
                                CaseChoice::Poiseuille2D => l.case_label("poiseuille"),
                                CaseChoice::PipeAxisym => l.case_label("pipe_axisym"),
                                CaseChoice::Cavity => l.case_label("cavity"),
                                CaseChoice::DeVahlDavis => l.case_label("de_vahl_davis"),
                                CaseChoice::Bfs => l.case_label("bfs"),
                                CaseChoice::CustomFile => l.case_label("custom"),
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    state.case_choice,
                                    CaseChoice::Poiseuille2D,
                                    l.case_label("poiseuille"),
                                );
                                ui.selectable_value(
                                    state.case_choice,
                                    CaseChoice::PipeAxisym,
                                    l.case_label("pipe_axisym"),
                                );
                                ui.selectable_value(
                                    state.case_choice,
                                    CaseChoice::Cavity,
                                    l.case_label("cavity"),
                                );
                                ui.selectable_value(
                                    state.case_choice,
                                    CaseChoice::DeVahlDavis,
                                    l.case_label("de_vahl_davis"),
                                );
                                ui.selectable_value(
                                    state.case_choice,
                                    CaseChoice::Bfs,
                                    l.case_label("bfs"),
                                );
                                ui.selectable_value(
                                    state.case_choice,
                                    CaseChoice::CustomFile,
                                    l.case_label("custom"),
                                );
                            });
                        if *state.case_choice != prev_case {
                            action = RibbonAction::CaseChanged;
                        }

                        ribbon_sep(ui, &pal, 24.0);

                        if icon_label_button(
                            ui,
                            IconKind::Geometry,
                            &l.t("Geometry Builder", "سازنده هندسه"),
                            *state.geo_builder_open,
                            true,
                            &pal,
                            None,
                        )
                        .clicked()
                        {
                            action = RibbonAction::ToggleGeoBuilder;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Open,
                            &l.t("Load .msh", "بارگذاری فایل .msh"),
                            false,
                            true,
                            &pal,
                            None,
                        )
                        .clicked()
                        {
                            action = RibbonAction::LoadMsh;
                        }

                        ribbon_sep(ui, &pal, 24.0);

                        if icon_label_button(
                            ui,
                            IconKind::Vortex,
                            &l.t("Vortex Shedding (Transient)", "گردابه‌ریزی گذرا"),
                            state.transient_selected,
                            !state.running,
                            &pal,
                            None,
                        )
                        .on_hover_text(l.t(
                            "Select transient von Kármán vortex shedding on Channel+Block",
                            "انتخاب حالت گذرای گردابه‌ریزی فون کارمان روی کانال با مانع",
                        ))
                        .clicked()
                        {
                            *state.active_tab = RibbonTab::Solve;
                            action = RibbonAction::SelectVortexTransient;
                        }
                    }
                    RibbonTab::Mesh => {
                        if !matches!(*state.case_choice, CaseChoice::CustomFile) {
                            for (preset, en, fa) in [
                                (SolverPreset::Fast, "Fast", "سریع"),
                                (SolverPreset::Balanced, "Balanced", "متعادل"),
                                (SolverPreset::Accurate, "Accurate", "دقیق"),
                            ] {
                                if ui.button(l.t(en, fa)).clicked() {
                                    let (n, it, tol) = preset_values(*state.case_choice, preset);
                                    *state.grid_n = n;
                                    *state.max_iterations = it;
                                    *state.residual_tol_exp = tol;
                                    action = RibbonAction::PresetApplied;
                                }
                            }
                            ribbon_sep(ui, &pal, 24.0);
                            let prev_n = *state.grid_n;
                            ui.add(
                                egui::Slider::new(state.grid_n, 8..=64)
                                    .text(l.t("Grid N", "ابعاد مش (N)")),
                            );
                            if *state.grid_n != prev_n {
                                action = RibbonAction::PresetApplied;
                            }
                            ribbon_sep(ui, &pal, 24.0);
                            let prev_en = *state.use_wall_stretch;
                            let prev_beta = *state.mesh_stretch_beta;
                            ui.checkbox(state.use_wall_stretch, l.t("Wall β", "کشیدگی دیواره"));
                            ui.add_enabled(
                                *state.use_wall_stretch,
                                egui::Slider::new(state.mesh_stretch_beta, 1.0..=2.5)
                                    .fixed_decimals(2)
                                    .text("β"),
                            );
                            if *state.use_wall_stretch != prev_en
                                || (*state.mesh_stretch_beta - prev_beta).abs() > 1e-6
                            {
                                action = RibbonAction::StretchChanged;
                            }
                        } else if icon_label_button(
                            ui,
                            IconKind::Mesh,
                            &l.t("Rebuild Mesh", "بازسازی مش"),
                            false,
                            true,
                            &pal,
                            None,
                        )
                        .clicked()
                        {
                            action = RibbonAction::BuildParametricMesh;
                        }

                        ribbon_sep(ui, &pal, 24.0);
                        ui.checkbox(state.show_wireframe, l.t("Wireframe", "شبکه مش"));

                        ribbon_sep(ui, &pal, 24.0);
                        ui.label(
                            RichText::new(l.t("Quality Map:", "نقشه کیفیت مش:"))
                                .small()
                                .color(pal.text_secondary),
                        );
                        for (mode_opt, en, fa) in [
                            (None, "Off", "بدون نقشه"),
                            (Some(FieldKind::MeshNonOrth), "Non-Orth [deg]", "عدم تعامد"),
                            (Some(FieldKind::MeshSkewness), "Skewness", "کجی سلول"),
                            (
                                Some(FieldKind::MeshAspectRatio),
                                "Aspect Ratio",
                                "نسبت منظر",
                            ),
                        ] {
                            let selected = match mode_opt {
                                None => !state.field_kind.is_mesh_quality(),
                                Some(k) => *state.field_kind == k,
                            };
                            if ui.selectable_label(selected, l.t(en, fa)).clicked() {
                                *state.field_kind = mode_opt.unwrap_or(FieldKind::VelocityMag);
                                action = RibbonAction::MeshQualityChanged;
                            }
                        }

                        if let Some(cells) = state.mesh_cells {
                            ribbon_sep(ui, &pal, 24.0);
                            let q_str = state.mesh_quality.unwrap_or("-");
                            let sk_str = state
                                .mesh_skewness
                                .map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
                            let no_str = state
                                .mesh_non_orth_deg
                                .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}°"));
                            ui.label(
                                RichText::new(format!(
                                    "cells={cells} | q={q_str} | skew={sk_str} | non_orth={no_str}"
                                ))
                                .monospace()
                                .small()
                                .color(pal.accent_text),
                            );
                            if let Some(summary) = state.mesh_quality_summary {
                                ui.label(
                                    RichText::new(summary)
                                        .monospace()
                                        .small()
                                        .color(pal.text_secondary),
                                );
                            }
                        }

                        ribbon_sep(ui, &pal, 24.0);
                        if ui
                            .add_enabled(!state.gci_running, egui::Button::new("GCI Study"))
                            .clicked()
                        {
                            action = RibbonAction::RunGci;
                        }
                    }
                    RibbonTab::PhysicsBcs => {
                        ui.selectable_value(
                            state.coord_system,
                            CoordinateSystem::Planar2D,
                            l.t("Planar 2D", "مسطح (2D Planar)"),
                        );
                        ui.selectable_value(
                            state.coord_system,
                            CoordinateSystem::Axisymmetric2D,
                            l.t("Axisymmetric 2D", "متقارن‌محوری (2D Axisymmetric)"),
                        );
                        if ui.button(l.t("Materials & CHT", "بانک مواد")).clicked() {
                            action = RibbonAction::ToggleMatChtDrawer;
                        }
                        ribbon_sep(ui, &pal, 24.0);
                        if matches!(*state.case_choice, CaseChoice::PipeAxisym) {
                            ui.label(
                                RichText::new(l.t(
                                    "Pipe Axi: 64/Re_D, Nu_D=48/11",
                                    "لوله متقارن‌محوری: 64/Re_D و Nu_D=48/11",
                                ))
                                .small()
                                .color(pal.accent_text),
                            );
                        } else if matches!(*state.case_choice, CaseChoice::Cavity) {
                            ui.add(
                                egui::DragValue::new(state.param_val)
                                    .prefix("Re=")
                                    .range(10.0..=10000.0),
                            );
                        } else if matches!(*state.case_choice, CaseChoice::DeVahlDavis) {
                            if *state.param_val < 500.0 {
                                *state.param_val = 1e4;
                            }
                            ui.add(
                                egui::DragValue::new(state.param_val)
                                    .prefix("Ra=")
                                    .range(1e3..=1e6),
                            );
                        } else if matches!(*state.case_choice, CaseChoice::Bfs) {
                            if *state.param_val < 1000.0 {
                                *state.param_val = 36000.0;
                            }
                            ui.add(
                                egui::DragValue::new(state.param_val)
                                    .prefix("Re=")
                                    .range(1000.0..=1e5),
                            );
                        } else {
                            ui.label(
                                RichText::new(l.t(
                                    "Edit rho, mu, cp, k & heat flux q'' in left inspector",
                                    "ویرایش rho, mu, cp, k و شار حرارتی q'' در پنل چپ",
                                ))
                                .small()
                                .color(pal.text_secondary),
                            );
                        }

                        ribbon_sep(ui, &pal, 24.0);
                        let picked = state.selected_patch.unwrap_or("—");
                        ui.label(
                            RichText::new(l.t(
                                &format!("Selected Boundary: {picked}"),
                                &format!("مرز انتخاب‌شده: {picked}"),
                            ))
                            .small()
                            .strong()
                            .color(
                                if state.selected_patch.is_some() {
                                    pal.accent_cyan
                                } else {
                                    pal.text_secondary
                                },
                            ),
                        );
                        ui.label(
                            RichText::new(l.t(
                                "(Click any edge on viewport to pick)",
                                "(روی لبه‌های مدل در بوم کلیک کنید)",
                            ))
                            .small()
                            .color(pal.text_secondary),
                        );
                    }
                    RibbonTab::Solve => {
                        if icon_label_button(
                            ui,
                            IconKind::Play,
                            &l.t("Start Solve", "شروع حل"),
                            false,
                            !state.running,
                            &pal,
                            Some(pal.accent),
                        )
                        .clicked()
                        {
                            action = RibbonAction::StartSolve;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Stop,
                            &l.t("Stop", "توقف"),
                            false,
                            state.running,
                            &pal,
                            Some(pal.badge_danger_bg),
                        )
                        .clicked()
                        {
                            action = RibbonAction::StopSolve;
                        }

                        ribbon_sep(ui, &pal, 24.0);
                        let prev_backend = *state.backend_choice;
                        ui.label(
                            RichText::new(l.t("Compute:", "موتور:"))
                                .small()
                                .color(pal.text_secondary),
                        );
                        ui.selectable_value(state.backend_choice, BackendChoice::Auto, "Auto");
                        ui.selectable_value(
                            state.backend_choice,
                            BackendChoice::GpuFirst,
                            "GPU-First",
                        );
                        ui.selectable_value(state.backend_choice, BackendChoice::Cpu, "CPU");
                        if *state.backend_choice == BackendChoice::GpuFirst
                            && prev_backend != BackendChoice::GpuFirst
                        {
                            *state.max_threads = 2;
                        }

                        ribbon_sep(ui, &pal, 24.0);
                        if icon_label_button(
                            ui,
                            IconKind::Settings,
                            &l.t("Advanced Settings", "تنظیمات پیشرفته"),
                            *state.advanced_open,
                            true,
                            &pal,
                            None,
                        )
                        .clicked()
                        {
                            *state.advanced_open = !*state.advanced_open;
                        }

                        if *state.advanced_open {
                            ribbon_sep(ui, &pal, 24.0);
                            ui.label(
                                RichText::new(l.t("Precond:", "پیش‌شرط‌ساز:"))
                                    .small()
                                    .color(pal.text_secondary),
                            );
                            ui.selectable_value(state.precond_choice, PrecondChoice::Amg, "AMG");
                            ui.selectable_value(
                                state.precond_choice,
                                PrecondChoice::GpuPcg,
                                "GPU-PCG",
                            );
                            ui.selectable_value(state.precond_choice, PrecondChoice::Sgs, "SGS");
                            ui.add(
                                egui::DragValue::new(state.max_iterations)
                                    .prefix("iters=")
                                    .range(50..=10000),
                            );
                            ui.add(
                                egui::Slider::new(state.residual_tol_exp, -9.0..=-3.0)
                                    .text(l.t("log10(Tol)", "توان تلرانس")),
                            );
                            ui.add(
                                egui::Slider::new(state.max_threads, 1..=state.logical_cpus)
                                    .text(l.t("Threads", "ترد CPU")),
                            );
                        }

                        ribbon_sep(ui, &pal, 24.0);
                        if ui
                            .button(l.t("Compressible Gas", "جریان تراکم‌پذیر"))
                            .clicked()
                        {
                            action = RibbonAction::ToggleCompressibleDrawer;
                        }

                        if state.transient_selected {
                            ribbon_sep(ui, &pal, 24.0);
                            ui.add(
                                egui::DragValue::new(state.vortex_re)
                                    .prefix("Re=")
                                    .speed(5.0)
                                    .range(10.0..=2000.0),
                            );
                            ui.add(
                                egui::DragValue::new(state.vortex_dt)
                                    .prefix("dt=")
                                    .speed(0.01)
                                    .range(0.01..=0.5),
                            );
                            ui.add(
                                egui::DragValue::new(state.vortex_steps)
                                    .prefix("steps=")
                                    .range(20..=2000),
                            );
                            if icon_label_button(
                                ui,
                                IconKind::Vortex,
                                &l.t("Run Vortex", "گردابه‌ریزی گذرا"),
                                false,
                                !state.running,
                                &pal,
                                None,
                            )
                            .clicked()
                            {
                                action = RibbonAction::StartVortex;
                            }
                        }
                    }
                    RibbonTab::ResultsReport => {
                        if ui
                            .selectable_label(*state.field_kind == FieldKind::VelocityMag, "|u|")
                            .clicked()
                        {
                            *state.field_kind = FieldKind::VelocityMag;
                            action = RibbonAction::FieldChanged;
                        }
                        if ui
                            .selectable_label(*state.field_kind == FieldKind::Pressure, "p")
                            .clicked()
                        {
                            *state.field_kind = FieldKind::Pressure;
                            action = RibbonAction::FieldChanged;
                        }
                        if ui
                            .add_enabled(
                                state.has_temperature,
                                egui::SelectableLabel::new(
                                    *state.field_kind == FieldKind::Temperature,
                                    "T",
                                ),
                            )
                            .clicked()
                        {
                            *state.field_kind = FieldKind::Temperature;
                            action = RibbonAction::FieldChanged;
                        }
                        ribbon_sep(ui, &pal, 24.0);
                        ui.checkbox(state.show_vectors, l.t("Vectors", "بردارهای سرعت"));
                        ui.checkbox(state.show_wireframe, l.t("Mesh", "شبکه مش"));
                        if ui
                            .checkbox(state.smooth_contour, l.t("Smooth", "نرم‌سازی کانتور"))
                            .changed()
                        {
                            action = RibbonAction::FieldChanged;
                        }
                        ribbon_sep(ui, &pal, 24.0);
                        if ui
                            .selectable_label(
                                state.convergence_tab_active,
                                l.t("Convergence", "نمودار همگرایی"),
                            )
                            .clicked()
                        {
                            action = RibbonAction::SelectConvergenceTab;
                        }
                        if ui
                            .selectable_label(
                                !state.convergence_tab_active,
                                l.t("XY Plots", "نمودارهای تحلیلی XY"),
                            )
                            .clicked()
                        {
                            action = RibbonAction::SelectXyTab;
                        }
                        ribbon_sep(ui, &pal, 24.0);
                        if ui
                            .add_enabled(!state.gci_running, egui::Button::new("GCI"))
                            .clicked()
                        {
                            action = RibbonAction::RunGci;
                        }
                        if ui.button(l.t("Sweep", "جاروب پارامتریک")).clicked() {
                            action = RibbonAction::ToggleSweepDrawer;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Export,
                            &l.t("Export CSV", "خروجی CSV"),
                            false,
                            state.has_snapshot,
                            &pal,
                            None,
                        )
                        .clicked()
                        {
                            action = RibbonAction::ExportCsv;
                        }
                        if icon_label_button(
                            ui,
                            IconKind::Report,
                            &l.t("HTML Report", "گزارش HTML"),
                            false,
                            state.has_snapshot,
                            &pal,
                            None,
                        )
                        .clicked()
                        {
                            action = RibbonAction::ExportHtml;
                        }
                        if ui
                            .add_enabled(state.has_snapshot, egui::Button::new(".vtu"))
                            .clicked()
                        {
                            action = RibbonAction::ExportVtu;
                        }
                        if ui
                            .add_enabled(state.has_snapshot, egui::Button::new(".pvd"))
                            .clicked()
                        {
                            action = RibbonAction::ExportPvd;
                        }
                    }
                });
            });
        });

    action
}

fn ribbon_sep(ui: &mut egui::Ui, pal: &Palette, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(6.0, height), egui::Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.center().x, rect.top() + 2.0),
            Pos2::new(rect.center().x, rect.bottom() - 2.0),
        ],
        Stroke::new(1.0_f32, pal.border),
    );
}
