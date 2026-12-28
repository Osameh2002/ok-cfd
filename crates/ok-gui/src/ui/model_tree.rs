//! SolidWorks FeatureManager-style collapsible Model Tree fixed on `LEFT` in both `EN` & `FA`.

use egui::{Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::ribbon::RibbonTab;
use crate::ui::theme::{paint_icon, paint_status_glyph, IconKind, Palette, StatusGlyph};
use crate::worker::RunOutcome;

/// The 6 canonical engineering nodes in the left FeatureManager tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTreeNodeKind {
    Geometry,
    Mesh,
    FluidPhysics,
    BoundaryConditions,
    SolverSettings,
    Results,
}

impl ModelTreeNodeKind {
    pub const ALL: [Self; 6] = [
        Self::Geometry,
        Self::Mesh,
        Self::FluidPhysics,
        Self::BoundaryConditions,
        Self::SolverSettings,
        Self::Results,
    ];

    #[must_use]
    pub const fn icon(self) -> IconKind {
        match self {
            Self::Geometry => IconKind::Geometry,
            Self::Mesh => IconKind::Mesh,
            Self::FluidPhysics => IconKind::Physics,
            Self::BoundaryConditions => IconKind::Boundary,
            Self::SolverSettings => IconKind::Settings,
            Self::Results => IconKind::Results,
        }
    }

    #[must_use]
    pub const fn target_tab(self) -> RibbonTab {
        match self {
            Self::Geometry => RibbonTab::Geometry,
            Self::Mesh => RibbonTab::Mesh,
            Self::FluidPhysics | Self::BoundaryConditions => RibbonTab::PhysicsBcs,
            Self::SolverSettings => RibbonTab::Solve,
            Self::Results => RibbonTab::ResultsReport,
        }
    }

    #[must_use]
    pub const fn raw_en(self) -> &'static str {
        match self {
            Self::Geometry => "Geometry",
            Self::Mesh => "Mesh",
            Self::FluidPhysics => "Fluid & Physics",
            Self::BoundaryConditions => "Boundary Conditions",
            Self::SolverSettings => "Solver Settings",
            Self::Results => "Results",
        }
    }

    #[must_use]
    pub const fn raw_fa(self) -> &'static str {
        match self {
            Self::Geometry => "هندسه",
            Self::Mesh => "مش",
            Self::FluidPhysics => "سیال و فیزیک",
            Self::BoundaryConditions => "شرایط مرزی",
            Self::SolverSettings => "تنظیمات حل",
            Self::Results => "نتایج",
        }
    }
}

/// Engineering status computed deterministically for each Model Tree node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStatus {
    /// Not generated or not solved yet (`○` gray).
    NotRun,
    /// Valid & ready or converged (`✓` green).
    Ready,
    /// Attention needed, e.g. `y+ > 30`, loose `tol > 1e-5`, high non-orthogonality (`⚠` amber).
    Warning,
    /// Currently selected / solving (`●` blue).
    Active,
}

impl NodeStatus {
    #[must_use]
    pub const fn glyph(self) -> StatusGlyph {
        match self {
            Self::NotRun => StatusGlyph::NotRun,
            Self::Ready => StatusGlyph::Converged,
            Self::Warning => StatusGlyph::Warning,
            Self::Active => StatusGlyph::Active,
        }
    }

    #[must_use]
    pub const fn text_badge(self) -> &'static str {
        match self {
            Self::NotRun => "NotRun",
            Self::Ready => "Ready",
            Self::Warning => "Warning",
            Self::Active => "Active",
        }
    }
}

/// Pure data snapshot describing one Model Tree node (unit-testable without a GUI window).
#[derive(Debug, Clone)]
pub struct ModelTreeNode {
    pub kind: ModelTreeNodeKind,
    pub status: NodeStatus,
    pub detail: String,
}

/// Logical Persian strings rendered inside the Model Tree (single-pass tested).
#[must_use]
pub fn model_tree_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "درخت مدل",
        "هندسه",
        "مش",
        "سیال و فیزیک",
        "شرایط مرزی",
        "تنظیمات حل",
        "نتایج",
        "مشاور هوشمند",
        "آماده",
        "هشدار",
        "اجرا نشده",
        "فعال",
    ]
}

/// Inputs used to evaluate the 6 FeatureManager node statuses deterministically.
pub struct ModelTreeStatusInput<'a> {
    pub has_geometry: bool,
    pub geometry_summary: &'a str,
    pub mesh_cells: Option<usize>,
    pub mesh_max_non_orth_deg: Option<f64>,
    pub fluid_summary: &'a str,
    pub has_valid_fluid: bool,
    pub bc_count: usize,
    pub has_outlet_warning: bool,
    pub tol_value: f64,
    pub running: bool,
    pub outcome: Option<&'a RunOutcome>,
    pub active_tab: RibbonTab,
}

/// Compute exact deterministic statuses for all 6 Model Tree nodes (delegates to
/// [`compute_model_tree_nodes_with_skew`] with `None` skewness).
#[must_use]
pub fn compute_model_tree_nodes(inp: &ModelTreeStatusInput<'_>) -> Vec<ModelTreeNode> {
    compute_model_tree_nodes_with_skew(inp, None)
}

/// Compute exact deterministic statuses for all 6 Model Tree nodes, reflecting amber `Warning`
/// when `non_orth > 45°` OR `skewness > 0.7`.
#[must_use]
pub fn compute_model_tree_nodes_with_skew(
    inp: &ModelTreeStatusInput<'_>,
    mesh_max_skewness: Option<f64>,
) -> Vec<ModelTreeNode> {
    let geo_status = if inp.active_tab == RibbonTab::Geometry && !inp.has_geometry {
        NodeStatus::Active
    } else if inp.has_geometry {
        NodeStatus::Ready
    } else {
        NodeStatus::NotRun
    };

    let no_warn = inp.mesh_max_non_orth_deg.is_some_and(|v| v > 45.0);
    let sk_warn = mesh_max_skewness.is_some_and(|v| v > 0.7);
    let mesh_status = if no_warn || sk_warn {
        NodeStatus::Warning
    } else if inp.mesh_max_non_orth_deg.is_some() || inp.mesh_cells.is_some() {
        NodeStatus::Ready
    } else {
        NodeStatus::NotRun
    };

    let fluid_status = if !inp.has_valid_fluid {
        NodeStatus::Warning
    } else if inp.active_tab == RibbonTab::PhysicsBcs {
        NodeStatus::Active
    } else {
        NodeStatus::Ready
    };

    let bc_status = if inp.has_outlet_warning {
        NodeStatus::Warning
    } else if inp.bc_count > 0 {
        NodeStatus::Ready
    } else {
        NodeStatus::NotRun
    };

    let solver_status = if inp.running {
        NodeStatus::Active
    } else if inp.tol_value > 1e-5 {
        NodeStatus::Warning
    } else {
        NodeStatus::Ready
    };

    let results_status = if inp.running {
        NodeStatus::Active
    } else if let Some(o) = inp.outcome {
        let yplus_warn = o.y_plus_max.is_some_and(|y| y > 30.0);
        if !o.converged || o.mass_imbalance > 1e-6 || yplus_warn {
            NodeStatus::Warning
        } else {
            NodeStatus::Ready
        }
    } else {
        NodeStatus::NotRun
    };

    vec![
        ModelTreeNode {
            kind: ModelTreeNodeKind::Geometry,
            status: geo_status,
            detail: inp.geometry_summary.to_owned(),
        },
        ModelTreeNode {
            kind: ModelTreeNodeKind::Mesh,
            status: mesh_status,
            detail: inp
                .mesh_cells
                .map_or_else(|| "—".to_owned(), |c| format!("{c} cells")),
        },
        ModelTreeNode {
            kind: ModelTreeNodeKind::FluidPhysics,
            status: fluid_status,
            detail: inp
                .fluid_summary
                .replace(", ", "\n")
                .replace("W/(m.K)", "W/(m\u{00B7}K)"),
        },
        ModelTreeNode {
            kind: ModelTreeNodeKind::BoundaryConditions,
            status: bc_status,
            detail: if inp.bc_count > 0 {
                format!("{} patches", inp.bc_count)
            } else {
                "—".to_owned()
            },
        },
        ModelTreeNode {
            kind: ModelTreeNodeKind::SolverSettings,
            status: solver_status,
            detail: format!("tol={:.1e}", inp.tol_value),
        },
        ModelTreeNode {
            kind: ModelTreeNodeKind::Results,
            status: results_status,
            detail: inp.outcome.map_or_else(
                || "NotRun".to_owned(),
                |o| format!("{} iters | mass={:.1e}", o.iterations, o.mass_imbalance),
            ),
        },
    ]
}

/// Interactive click event returned from the Model Tree widget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelTreeEvent {
    None,
    SelectNode(ModelTreeNodeKind),
    SelectPatch(String),
}

/// Render the collapsible FeatureManager tree headers and optional child patch rows.
pub fn draw_model_tree(
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    nodes: &[ModelTreeNode],
    expanded: &mut [bool; 6],
    patch_names: &[String],
    selected_patch: Option<&str>,
) -> ModelTreeEvent {
    let mut evt = ModelTreeEvent::None;

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.t("Model Tree", "درخت مدل"))
                .strong()
                .size(13.0)
                .color(pal.text_primary),
        );
    });
    ui.separator();

    for (idx, node) in nodes.iter().enumerate() {
        let is_open = expanded.get(idx).copied().unwrap_or(false);
        let row_h = 26.0_f32;
        let avail_w = ui.available_width();
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail_w, row_h), egui::Sense::click());
        if ui.is_rect_visible(rect) {
            let bg = if resp.hovered() {
                pal.accent_soft
            } else {
                Color32::TRANSPARENT
            };
            ui.painter().rect_filled(rect, CornerRadius::same(3), bg);
            let chev_rect = Rect::from_center_size(
                Pos2::new(rect.left() + 9.0, rect.center().y),
                Vec2::splat(10.0),
            );
            paint_icon(
                ui.painter(),
                chev_rect,
                if is_open {
                    IconKind::ChevronDown
                } else {
                    IconKind::ChevronRight
                },
                pal.text_secondary,
            );
            paint_status_glyph(
                ui.painter(),
                Pos2::new(rect.left() + 25.0, rect.center().y),
                13.0,
                node.status.glyph(),
                pal,
            );
            let ic_rect = Rect::from_center_size(
                Pos2::new(rect.left() + 44.0, rect.center().y),
                Vec2::splat(14.0),
            );
            paint_icon(ui.painter(), ic_rect, node.kind.icon(), pal.accent_text);
            let lbl = lang.t(node.kind.raw_en(), node.kind.raw_fa());
            ui.painter().text(
                Pos2::new(ic_rect.right() + 7.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                lbl,
                egui::FontId::proportional(12.2),
                pal.text_primary,
            );
        }
        if resp.clicked() {
            if let Some(slot) = expanded.get_mut(idx) {
                *slot = !*slot;
            }
            evt = ModelTreeEvent::SelectNode(node.kind);
        }

        if is_open {
            egui::Frame::new()
                .fill(pal.card_bg)
                .corner_radius(CornerRadius::same(3))
                .stroke(Stroke::new(0.8_f32, pal.border))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(&node.detail)
                            .monospace()
                            .small()
                            .color(pal.text_secondary),
                    );
                    if node.kind == ModelTreeNodeKind::BoundaryConditions && !patch_names.is_empty()
                    {
                        ui.add_space(2.0);
                        for pname in patch_names {
                            let is_sel = selected_patch == Some(pname.as_str());
                            if ui
                                .selectable_label(
                                    is_sel,
                                    RichText::new(format!("  • {pname}"))
                                        .monospace()
                                        .small()
                                        .color(if is_sel {
                                            pal.accent_cyan
                                        } else {
                                            pal.text_primary
                                        }),
                                )
                                .clicked()
                            {
                                evt = ModelTreeEvent::SelectPatch(pname.clone());
                            }
                        }
                    }
                });
        }
    }

    evt
}
