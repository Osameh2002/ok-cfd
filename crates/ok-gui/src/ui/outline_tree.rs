//! Clean-Room Fluent-style collapsible Outline Tree fixed on `LEFT` in both `EN` & `FA`.
//!
//! Organizes the complete CFD workflow into 3 familiar branches (`Setup`, `Solution`, `Results`)
//! with 11 focused nodes that each open a dedicated [`TaskPageKind`] while preserving 100%
//! deterministic status compatibility with the existing 6-node `ModelTree`.

use egui::{Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::model_tree::{ModelTreeNode, ModelTreeNodeKind, NodeStatus};
use crate::ui::ribbon::RibbonTab;
use crate::ui::theme::{paint_status_glyph, Palette};

/// The 3 top-level collapsible workflow branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutlineBranch {
    Setup,
    Solution,
    Results,
}

impl OutlineBranch {
    pub const ALL: [Self; 3] = [Self::Setup, Self::Solution, Self::Results];

    #[must_use]
    pub const fn idx(self) -> usize {
        match self {
            Self::Setup => 0,
            Self::Solution => 1,
            Self::Results => 2,
        }
    }

    #[must_use]
    pub const fn raw_en(self) -> &'static str {
        match self {
            Self::Setup => "Setup",
            Self::Solution => "Solution",
            Self::Results => "Results",
        }
    }

    #[must_use]
    pub const fn raw_fa(self) -> &'static str {
        match self {
            Self::Setup => "تنظیمات",
            Self::Solution => "حل",
            Self::Results => "نتایج",
        }
    }

    #[must_use]
    pub const fn icon(self) -> IconKind {
        match self {
            Self::Setup => IconKind::Settings,
            Self::Solution => IconKind::Play,
            Self::Results => IconKind::Results,
        }
    }

    #[must_use]
    pub fn nodes(self) -> &'static [OutlineNodeKind] {
        match self {
            Self::Setup => &[
                OutlineNodeKind::General,
                OutlineNodeKind::Models,
                OutlineNodeKind::Materials,
                OutlineNodeKind::BoundaryConditions,
                OutlineNodeKind::MeshQuality,
            ],
            Self::Solution => &[
                OutlineNodeKind::MethodsControls,
                OutlineNodeKind::Initialization,
                OutlineNodeKind::RunCalculation,
            ],
            Self::Results => &[
                OutlineNodeKind::Graphics,
                OutlineNodeKind::PlotsCutLine,
                OutlineNodeKind::ReportsExport,
            ],
        }
    }
}

/// The 11 focused workflow nodes inside `Setup / Solution / Results`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum OutlineNodeKind {
    // Setup
    #[default]
    General,
    Models,
    Materials,
    BoundaryConditions,
    MeshQuality,
    // Solution
    MethodsControls,
    Initialization,
    RunCalculation,
    // Results
    Graphics,
    PlotsCutLine,
    ReportsExport,
}

/// Task page displayed directly below the Outline Tree for the selected node (1:1 mapping).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskPageKind {
    General,
    Models,
    Materials,
    BoundaryConditions,
    MeshQuality,
    MethodsControls,
    Initialization,
    RunCalculation,
    Graphics,
    PlotsCutLine,
    ReportsExport,
}

impl OutlineNodeKind {
    pub const ALL: [Self; 11] = [
        Self::General,
        Self::Models,
        Self::Materials,
        Self::BoundaryConditions,
        Self::MeshQuality,
        Self::MethodsControls,
        Self::Initialization,
        Self::RunCalculation,
        Self::Graphics,
        Self::PlotsCutLine,
        Self::ReportsExport,
    ];

    #[must_use]
    pub const fn branch(self) -> OutlineBranch {
        match self {
            Self::General
            | Self::Models
            | Self::Materials
            | Self::BoundaryConditions
            | Self::MeshQuality => OutlineBranch::Setup,
            Self::MethodsControls | Self::Initialization | Self::RunCalculation => {
                OutlineBranch::Solution
            }
            Self::Graphics | Self::PlotsCutLine | Self::ReportsExport => OutlineBranch::Results,
        }
    }

    #[must_use]
    pub const fn task_page(self) -> TaskPageKind {
        match self {
            Self::General => TaskPageKind::General,
            Self::Models => TaskPageKind::Models,
            Self::Materials => TaskPageKind::Materials,
            Self::BoundaryConditions => TaskPageKind::BoundaryConditions,
            Self::MeshQuality => TaskPageKind::MeshQuality,
            Self::MethodsControls => TaskPageKind::MethodsControls,
            Self::Initialization => TaskPageKind::Initialization,
            Self::RunCalculation => TaskPageKind::RunCalculation,
            Self::Graphics => TaskPageKind::Graphics,
            Self::PlotsCutLine => TaskPageKind::PlotsCutLine,
            Self::ReportsExport => TaskPageKind::ReportsExport,
        }
    }

    #[must_use]
    pub const fn legacy_ribbon_tab(self) -> RibbonTab {
        match self {
            Self::General => RibbonTab::Geometry,
            Self::MeshQuality => RibbonTab::Mesh,
            Self::Models | Self::Materials | Self::BoundaryConditions => RibbonTab::PhysicsBcs,
            Self::MethodsControls | Self::Initialization | Self::RunCalculation => RibbonTab::Solve,
            Self::Graphics | Self::PlotsCutLine | Self::ReportsExport => RibbonTab::ResultsReport,
        }
    }

    #[must_use]
    pub const fn icon(self) -> IconKind {
        match self {
            Self::General => IconKind::Geometry,
            Self::Models => IconKind::Physics,
            Self::Materials => IconKind::Materials,
            Self::BoundaryConditions => IconKind::Boundary,
            Self::MeshQuality => IconKind::Mesh,
            Self::MethodsControls => IconKind::Settings,
            Self::Initialization => IconKind::FitView,
            Self::RunCalculation => IconKind::Play,
            Self::Graphics => IconKind::Streamlines,
            Self::PlotsCutLine => IconKind::CutLine,
            Self::ReportsExport => IconKind::Report,
        }
    }

    #[must_use]
    pub const fn raw_en(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Models => "Models",
            Self::Materials => "Materials",
            Self::BoundaryConditions => "Boundary Conditions",
            Self::MeshQuality => "Mesh Quality",
            Self::MethodsControls => "Methods & Controls",
            Self::Initialization => "Initialization",
            Self::RunCalculation => "Run Calculation",
            Self::Graphics => "Graphics",
            Self::PlotsCutLine => "Plots & Cut-Line",
            Self::ReportsExport => "Reports & Export",
        }
    }

    #[must_use]
    pub const fn raw_fa(self) -> &'static str {
        match self {
            Self::General => "عمومی",
            Self::Models => "مدل‌های فیزیکی",
            Self::Materials => "مواد",
            Self::BoundaryConditions => "شرایط مرزی",
            Self::MeshQuality => "کیفیت مش",
            Self::MethodsControls => "روش‌های حل",
            Self::Initialization => "مقداردهی اولیه",
            Self::RunCalculation => "اجرای حل",
            Self::Graphics => "گرافیک و کانتور",
            Self::PlotsCutLine => "نمودارها و برش",
            Self::ReportsExport => "گزارش‌ها",
        }
    }

    /// Derive this node's status dot deterministically from the preserved 6-node `ModelTree`.
    #[must_use]
    pub fn status_from_model_tree(self, model_nodes: &[ModelTreeNode]) -> NodeStatus {
        let pick = |k: ModelTreeNodeKind| {
            model_nodes
                .iter()
                .find(|n| n.kind == k)
                .map_or(NodeStatus::NotRun, |n| n.status)
        };
        match self {
            Self::General => pick(ModelTreeNodeKind::Geometry),
            Self::Models | Self::Materials => pick(ModelTreeNodeKind::FluidPhysics),
            Self::BoundaryConditions => pick(ModelTreeNodeKind::BoundaryConditions),
            Self::MeshQuality => pick(ModelTreeNodeKind::Mesh),
            Self::MethodsControls => pick(ModelTreeNodeKind::SolverSettings),
            Self::Initialization => {
                let g = pick(ModelTreeNodeKind::Geometry);
                if matches!(g, NodeStatus::Ready | NodeStatus::Active) {
                    NodeStatus::Ready
                } else {
                    NodeStatus::NotRun
                }
            }
            Self::RunCalculation => {
                let s = pick(ModelTreeNodeKind::SolverSettings);
                let r = pick(ModelTreeNodeKind::Results);
                if r == NodeStatus::Active || s == NodeStatus::Active {
                    NodeStatus::Active
                } else {
                    r
                }
            }
            Self::Graphics | Self::PlotsCutLine | Self::ReportsExport => {
                pick(ModelTreeNodeKind::Results)
            }
        }
    }
}

/// Interactive state for the left Outline Tree.
#[derive(Debug, Clone)]
pub struct OutlineTreeState {
    pub branch_expanded: [bool; 3],
    pub selected: OutlineNodeKind,
}

impl Default for OutlineTreeState {
    fn default() -> Self {
        Self {
            branch_expanded: [true, true, true],
            selected: OutlineNodeKind::General,
        }
    }
}

impl OutlineTreeState {
    pub fn select(&mut self, node: OutlineNodeKind) {
        self.selected = node;
        self.branch_expanded[node.branch().idx()] = true;
    }

    #[must_use]
    pub fn active_task_page(&self) -> TaskPageKind {
        self.selected.task_page()
    }
}

/// Events emitted when clicking nodes or boundary patches in the Outline Tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutlineTreeEvent {
    None,
    SelectNode(OutlineNodeKind),
    SelectPatch(String),
}

/// Logical Persian labels rendered inside the Outline Tree (single-pass `fa_bidi` tested).
#[must_use]
pub fn outline_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "مرورگر مدل",
        "صفحه وظیفه",
        "تنظیمات",
        "حل",
        "نتایج",
        "عمومی",
        "مدل‌های فیزیکی",
        "مواد",
        "شرایط مرزی",
        "کیفیت مش",
        "روش‌های حل",
        "مقداردهی اولیه",
        "اجرای حل",
        "گرافیک و کانتور",
        "نمودارها و برش",
        "گزارش‌ها",
    ]
}

/// Compute aggregate branch status dot (worst active/warning state visible immediately).
#[must_use]
pub fn branch_status(branch: OutlineBranch, model_nodes: &[ModelTreeNode]) -> NodeStatus {
    let statuses: Vec<NodeStatus> = branch
        .nodes()
        .iter()
        .map(|n| n.status_from_model_tree(model_nodes))
        .collect();
    if statuses.contains(&NodeStatus::Active) {
        NodeStatus::Active
    } else if statuses.contains(&NodeStatus::Warning) {
        NodeStatus::Warning
    } else if statuses.iter().all(|s| *s == NodeStatus::Ready) {
        NodeStatus::Ready
    } else {
        NodeStatus::NotRun
    }
}

/// Render the 3-branch collapsible Outline Tree in the fixed `LEFT` panel.
pub fn draw_outline_tree(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    state: &mut OutlineTreeState,
    model_nodes: &[ModelTreeNode],
    patch_names: &[String],
    selected_patch: Option<&str>,
) -> OutlineTreeEvent {
    let tok = pal.tokens();
    let mut evt = OutlineTreeEvent::None;

    egui::Frame::new()
        .fill(tok.panel_header_bg)
        .stroke(Stroke::new(tok.stroke_hairline, tok.divider))
        .corner_radius(CornerRadius::same(tok.radius_sm))
        .inner_margin(Margin::symmetric(6, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let ic_r = ui
                    .allocate_exact_size(Vec2::splat(16.0), egui::Sense::hover())
                    .0;
                paint_icon_themed(ui.painter(), ic_r, IconKind::Geometry, pal, true);
                ui.label(
                    RichText::new(lang.t("Outline Tree", "مرورگر مدل"))
                        .strong()
                        .size(tok.font_section)
                        .color(pal.text_primary),
                );
            });
        });
    ui.add_space(tok.space_xs);

    for branch in OutlineBranch::ALL {
        let b_idx = branch.idx();
        let is_open = state.branch_expanded[b_idx];
        let b_status = branch_status(branch, model_nodes);
        let row_h = 24.0_f32;
        let (rect, resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), row_h), egui::Sense::click());
        if ui.is_rect_visible(rect) {
            let bg = if resp.hovered() {
                pal.accent_soft
            } else {
                pal.card_bg
            };
            ui.painter().rect_filled(rect, CornerRadius::same(3), bg);
            ui.painter().rect_stroke(
                rect,
                CornerRadius::same(3),
                Stroke::new(0.7_f32, pal.border),
                egui::StrokeKind::Inside,
            );
            let chev_rect = Rect::from_center_size(
                Pos2::new(rect.left() + 9.0, rect.center().y),
                Vec2::splat(10.0),
            );
            paint_icon_themed(
                ui.painter(),
                chev_rect,
                if is_open {
                    IconKind::ChevronDown
                } else {
                    IconKind::ChevronRight
                },
                pal,
                false,
            );
            let ic_rect = Rect::from_center_size(
                Pos2::new(rect.left() + 26.0, rect.center().y),
                Vec2::splat(15.0),
            );
            paint_icon_themed(ui.painter(), ic_rect, branch.icon(), pal, true);
            ui.painter().text(
                Pos2::new(ic_rect.right() + 7.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                lang.t(branch.raw_en(), branch.raw_fa()),
                egui::FontId::proportional(12.2),
                pal.text_primary,
            );
            paint_status_glyph(
                ui.painter(),
                Pos2::new(rect.right() - 10.0, rect.center().y),
                11.0,
                b_status.glyph(),
                pal,
            );
        }
        if resp.clicked() {
            state.branch_expanded[b_idx] = !state.branch_expanded[b_idx];
        }

        if is_open {
            for &node in branch.nodes() {
                let selected = state.selected == node;
                let st = node.status_from_model_tree(model_nodes);
                let nh = 24.0_f32;
                let (nrect, nresp) = ui
                    .allocate_exact_size(Vec2::new(ui.available_width(), nh), egui::Sense::click());
                if ui.is_rect_visible(nrect) {
                    let nbg = if selected {
                        Color32::from_rgba_unmultiplied(
                            pal.accent.r(),
                            pal.accent.g(),
                            pal.accent.b(),
                            if pal.mode.is_dark() { 44 } else { 28 },
                        )
                    } else if nresp.hovered() {
                        Color32::from_rgba_unmultiplied(
                            pal.accent.r(),
                            pal.accent.g(),
                            pal.accent.b(),
                            if pal.mode.is_dark() { 26 } else { 18 },
                        )
                    } else {
                        Color32::TRANSPARENT
                    };
                    ui.painter()
                        .rect_filled(nrect, CornerRadius::same(tok.radius_sm), nbg);
                    if selected {
                        let bar = Rect::from_min_max(
                            Pos2::new(nrect.left() + 2.0, nrect.top() + 3.0),
                            Pos2::new(nrect.left() + 5.0, nrect.bottom() - 3.0),
                        );
                        ui.painter().rect_filled(bar, 1.5, pal.accent_cyan);
                    }
                    paint_status_glyph(
                        ui.painter(),
                        Pos2::new(nrect.left() + 18.0, nrect.center().y),
                        10.5,
                        st.glyph(),
                        pal,
                    );
                    let ic_r = Rect::from_center_size(
                        Pos2::new(nrect.left() + 36.0, nrect.center().y),
                        Vec2::splat(14.0),
                    );
                    paint_icon_themed(ui.painter(), ic_r, node.icon(), pal, true);
                    ui.painter().text(
                        Pos2::new(ic_r.right() + 7.0, nrect.center().y),
                        egui::Align2::LEFT_CENTER,
                        lang.t(node.raw_en(), node.raw_fa()),
                        egui::FontId::proportional(11.6),
                        if selected {
                            pal.accent_text
                        } else {
                            pal.text_primary
                        },
                    );
                }
                if nresp.clicked() {
                    state.selected = node;
                    evt = OutlineTreeEvent::SelectNode(node);
                }

                // Inline boundary patch shortcuts when Boundary Conditions is selected
                if node == OutlineNodeKind::BoundaryConditions
                    && selected
                    && !patch_names.is_empty()
                {
                    egui::Frame::new()
                        .fill(pal.card_bg)
                        .corner_radius(CornerRadius::same(3))
                        .inner_margin(Margin::symmetric(12, 2))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                for pname in patch_names {
                                    let is_sel = selected_patch == Some(pname.as_str());
                                    if ui
                                        .selectable_label(
                                            is_sel,
                                            RichText::new(pname).monospace().small().color(
                                                if is_sel {
                                                    pal.accent_cyan
                                                } else {
                                                    pal.text_secondary
                                                },
                                            ),
                                        )
                                        .clicked()
                                    {
                                        evt = OutlineTreeEvent::SelectPatch(pname.clone());
                                    }
                                }
                            });
                        });
                }
            }
        }
        ui.add_space(2.0);
    }

    evt
}
