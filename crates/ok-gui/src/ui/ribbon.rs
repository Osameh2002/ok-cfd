//! Decluttered single-row Quick Access Top Bar for the Fluent-style Clean-Room workspace.
//!
//! Workflow controls (`Geometry`, `Mesh`, `Materials`, `Physics`, `Solve`, `Results`) and
//! specialized drawers (`Airfoil`, `CHT`, `Compressible`, `Sweep`) live inside the left
//! [`crate::ui::outline_tree`] + [`crate::ui::task_page`], keeping the top header uncluttered.
//! Public symbols [`RibbonTab`], [`RibbonAction`], and [`ribbon_raw_fa_labels`] are preserved
//! for frozen tests (`phase15`..`phase22`).

use egui::{CornerRadius, Margin, Pos2, RichText, Stroke, Vec2};

use crate::fa_bidi;
use crate::i18n::Lang;
use crate::ui::icons::{paint_ok_brand_logo, IconKind};
use crate::ui::theme::{icon_label_button, Palette, ThemeMode};
use crate::viewport::FieldKind;
use crate::worker::{BackendChoice, CaseChoice, PrecondChoice};
use ok_mesh::CoordinateSystem;

/// Ordered 5-step engineering workflow tabs (mapped cleanly from the Outline Tree).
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

/// Logical Persian labels verified by single-pass `fa_bidi` regression tests (`phase15`..`phase22`).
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

/// Actions emitted by the Quick Access Header back to `OkGuiApp`.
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
    ToggleMultiphysicsDrawer,
    ToggleCompareDrawer,
    ToggleAboutModal,
    ToggleView3d,
    Undo,
    Redo,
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
    ToggleWelcome,
}

/// Mutable UI parameters borrowed cleanly by the Ribbon/Quick-Access header renderer.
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

/// Render the clean, uncluttered single-row Quick Access Header.
pub fn draw_ribbon(ctx: &egui::Context, state: &mut RibbonState<'_>) -> RibbonAction {
    let pal = Palette::for_mode(state.theme);
    let tok = pal.tokens();
    let l = state.lang;
    let mut action =
        crate::ui::welcome::take_welcome_pending_ribbon_action(ctx).unwrap_or(RibbonAction::None);

    let frame = egui::Frame::new()
        .fill(pal.ribbon_bg)
        .inner_margin(Margin::symmetric(12, 7))
        .stroke(Stroke::new(tok.stroke_normal, pal.border));

    egui::TopBottomPanel::top("ok_cad_ribbon")
        .frame(frame)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // Zone 1 (Left): Pixel-faithful OK emblem + title + version pill + Project file & Undo/Redo
                let logo_rect = ui
                    .allocate_exact_size(Vec2::splat(28.0), egui::Sense::hover())
                    .0;
                paint_ok_brand_logo(ui.painter(), logo_rect, pal.mode);
                ui.label(
                    RichText::new("OK CFD")
                        .strong()
                        .size(tok.font_title)
                        .color(pal.text_primary),
                );
                egui::Frame::new()
                    .fill(pal.accent_soft)
                    .stroke(Stroke::new(tok.stroke_hairline, pal.accent))
                    .corner_radius(CornerRadius::same(tok.radius_sm))
                    .inner_margin(Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(state.release_label)
                                .monospace()
                                .size(tok.font_caption)
                                .strong()
                                .color(pal.accent_text),
                        );
                    });

                ribbon_sep(ui, &pal, 22.0);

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
                    l.t("Save*", "ذخیره پروژه*")
                } else {
                    l.t("Save", "ذخیره پروژه")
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
                if ui
                    .small_button("↶")
                    .on_hover_text(l.t("Undo (Ctrl+Z)", "بازگشت (Ctrl+Z)"))
                    .clicked()
                {
                    action = RibbonAction::Undo;
                }
                if ui
                    .small_button("↷")
                    .on_hover_text(l.t("Redo (Ctrl+Y)", "تکرار (Ctrl+Y)"))
                    .clicked()
                {
                    action = RibbonAction::Redo;
                }

                ribbon_sep(ui, &pal, 22.0);

                // Zone 2 (Center): Landing / Labs / Active Step / 2D-3D View
                if icon_label_button(
                    ui,
                    IconKind::CheckOk,
                    &l.t("Quick Start", "شروع سریع"),
                    false,
                    true,
                    &pal,
                    None,
                )
                .clicked()
                {
                    action = RibbonAction::ToggleWelcome;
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
                    "10 Solved Offline Coursework Labs",
                    "۱۰ آزمایشگاه حل‌شده آفلاین",
                ))
                .clicked()
                {
                    action = RibbonAction::ToggleLabsDrawer;
                }

                egui::Frame::new()
                    .fill(tok.panel_header_bg)
                    .stroke(Stroke::new(tok.stroke_hairline, tok.divider))
                    .corner_radius(CornerRadius::same(tok.radius_sm))
                    .inner_margin(Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(state.active_tab.label(l))
                                .size(tok.font_caption)
                                .strong()
                                .color(pal.accent_text),
                        );
                    });

                if icon_label_button(
                    ui,
                    IconKind::FitView,
                    &l.t("Fit", "نمای کامل (F)"),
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
                if icon_label_button(
                    ui,
                    IconKind::Cube3d,
                    "3D",
                    false,
                    state.has_snapshot,
                    &pal,
                    None,
                )
                .on_hover_text(l.t("Toggle 3D Orbit & Slice View", "تغییر نمای سه‌بعدی و برش"))
                .clicked()
                {
                    action = RibbonAction::ToggleView3d;
                }

                if state.running {
                    ribbon_sep(ui, &pal, 20.0);
                    ui.label(
                        RichText::new(state.live_iter_label)
                            .monospace()
                            .size(tok.font_mono)
                            .color(pal.warning),
                    );
                }

                // Zone 3 (Right-pinned): AI, Theme, Language, About (fixed position in EN & FA)
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if ui
                        .small_button("About")
                        .on_hover_text(l.t("About OK CFD", "درباره OK CFD"))
                        .clicked()
                    {
                        action = RibbonAction::ToggleAboutModal;
                    }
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
                        "AI",
                        state.ai_open,
                        true,
                        &pal,
                        None,
                    )
                    .on_hover_text(l.t("AI & Agents Hub (MCP / Local Ollama)", "دستیار AI"))
                    .clicked()
                    {
                        action = RibbonAction::ToggleAiHub;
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
