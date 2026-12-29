//! Modular Fluent-style Clean-Room UI layer for `ok-gui` (`icons`, `outline_tree`,
//! `task_page`, `console_dock`, `welcome`, plus preserved `model_tree`/`ribbon`/`drawers`).

pub mod about_modal;
pub mod airfoil_panel;
pub mod charts;
pub mod compare_panel;
pub mod compressible_panel;
pub mod console_dock;
pub mod drawers;
pub mod euler2d_panel;
pub mod heatsink_panel;
pub mod icons;
pub mod lbm_panel;
pub mod materials_cht_panel;
pub mod model_tree;
pub mod multiphysics_panel;
pub mod outline_tree;
pub mod ribbon;
pub mod status_bar;
pub mod sweep_panel;
pub mod task_page;
pub mod theme;
pub mod view3d;
pub mod viewport_panel;
pub mod welcome;

/// Grouped floating coursework tool drawers (`Sweep`, `NACA Airfoil`, `Materials & CHT`,
/// `Compressible`, `Multiphysics`, `HeatSink`, `Euler2D`, `Compare`, `3D View`, `About`, `Undo`,
/// plus calibrated `ComputeGovernor` and live solve telemetry) keeping `OkGuiApp` compact.
pub struct ToolDrawers {
    pub sweep: sweep_panel::SweepDrawerState,
    pub airfoil: airfoil_panel::AirfoilDrawerState,
    pub mat_cht: materials_cht_panel::MaterialsChtState,
    pub compressible: compressible_panel::CompressibleDrawerState,
    pub multiphysics: multiphysics_panel::MultiphysicsDrawerState,
    pub heatsink: heatsink_panel::HeatSinkDrawerState,
    pub euler2d: euler2d_panel::Euler2dDrawerState,
    pub lbm: lbm_panel::LbmDrawerState,
    pub compare: compare_panel::CompareDrawerState,
    pub view3d: view3d::View3dState,
    pub about_open: bool,
    pub undo: crate::undo::UndoStack<crate::undo::CaseSnapshot>,
    pub governor: ok_linalg::ComputeGovernor,
    pub solve_start: Option<std::time::Instant>,
}

impl Default for ToolDrawers {
    fn default() -> Self {
        let cache = std::path::Path::new("ok-cfd-workspace").join("hw_profile.json");
        let governor = ok_linalg::ComputeGovernor::init(
            Some(&cache),
            ok_linalg::PowerProfile::Balanced,
            false,
        );
        Self {
            sweep: Default::default(),
            airfoil: Default::default(),
            mat_cht: Default::default(),
            compressible: Default::default(),
            multiphysics: Default::default(),
            heatsink: Default::default(),
            euler2d: Default::default(),
            lbm: Default::default(),
            compare: Default::default(),
            view3d: Default::default(),
            about_open: false,
            undo: Default::default(),
            governor,
            solve_start: None,
        }
    }
}

impl ToolDrawers {
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<crate::viewport::FieldSnapshot> {
        self.sweep.poll(ctx);
        self.mat_cht.poll(ctx);
        self.compressible.poll(ctx);
        self.multiphysics.poll(ctx);
        self.heatsink.poll(ctx);
        self.euler2d.poll(ctx);
        self.lbm.poll(ctx);
        self.airfoil.poll(ctx)
    }

    pub fn draw(
        &mut self,
        ctx: &egui::Context,
        lang: crate::i18n::Lang,
        pal: &Palette,
        workspace_root: &str,
        release_label: &str,
    ) -> materials_cht_panel::MaterialsChtAction {
        sweep_panel::draw_sweep_drawer(
            ctx,
            lang,
            pal,
            &mut self.sweep,
            workspace_root,
            release_label,
        );
        airfoil_panel::draw_airfoil_drawer(
            ctx,
            lang,
            pal,
            &mut self.airfoil,
            workspace_root,
            release_label,
        );
        compressible_panel::draw_compressible_drawer(
            ctx,
            lang,
            pal,
            &mut self.compressible,
            workspace_root,
            release_label,
        );
        multiphysics_panel::draw_multiphysics_drawer(
            ctx,
            lang,
            pal,
            &mut self.multiphysics,
            workspace_root,
            release_label,
        );
        heatsink_panel::draw_heatsink_drawer(
            ctx,
            lang,
            pal,
            &mut self.heatsink,
            workspace_root,
            release_label,
        );
        euler2d_panel::draw_euler2d_drawer(
            ctx,
            lang,
            pal,
            &mut self.euler2d,
            workspace_root,
            release_label,
        );
        lbm_panel::draw_lbm_drawer(ctx, lang, pal, &mut self.lbm, workspace_root, release_label);
        compare_panel::draw_compare_drawer(
            ctx,
            lang,
            pal,
            &mut self.compare,
            workspace_root,
            release_label,
        );
        about_modal::draw_about_modal(ctx, lang, pal, &mut self.about_open, release_label);
        materials_cht_panel::draw_materials_cht_drawer(
            ctx,
            lang,
            pal,
            &mut self.mat_cht,
            workspace_root,
            release_label,
        )
    }
}

pub use about_modal::{about_raw_fa_labels, draw_about_modal};
pub use charts::{
    compute_nice_ticks, draw_convergence_canvas, draw_multi_xy_canvas, draw_xy_plot_canvas,
    format_nice_tick, MultiChartSeries,
};
pub use compare_panel::compare_raw_fa_labels;
pub use console_dock::{
    console_dock_raw_fa_labels, draw_console_dock, ConsoleDockTab, ConsoleEntry, ConsoleLevel,
    ConsoleLog, MAX_CONSOLE_LINES,
};
pub use drawers::{draw_lab_manual_drawer, format_vv_tier3_footer};
pub use euler2d_panel::{draw_euler2d_drawer, euler2d_raw_fa_labels, Euler2dDrawerState};
pub use heatsink_panel::{draw_heatsink_drawer, heatsink_raw_fa_labels, HeatSinkDrawerState};
pub use icons::{paint_icon, paint_icon_mono, paint_icon_themed, paint_ok_brand_logo, IconFamily};
pub use lbm_panel::{draw_lbm_drawer, lbm_raw_fa_labels, LbmDrawerState, LbmDrawerTab};
pub use model_tree::{
    compute_model_tree_nodes, compute_model_tree_nodes_with_skew, model_tree_raw_fa_labels,
    ModelTreeNode, ModelTreeNodeKind, ModelTreeStatusInput, NodeStatus,
};
pub use multiphysics_panel::multiphysics_raw_fa_labels;
pub use outline_tree::{
    branch_status, draw_outline_tree, outline_raw_fa_labels, OutlineBranch, OutlineNodeKind,
    OutlineTreeEvent, OutlineTreeState, TaskPageKind,
};
pub use ribbon::{draw_ribbon, ribbon_raw_fa_labels, RibbonAction, RibbonState, RibbonTab};
pub use status_bar::{draw_status_bar, status_bar_raw_fa_labels, StatusBarInput};
pub use task_page::{draw_task_page, task_page_raw_fa_labels, TaskPageAction, TaskPageState};
pub use theme::{
    apply_theme, contrast_ratio, icon_label_button, paint_status_glyph, relative_luminance,
    DesignTokens, IconKind, Palette, StatusGlyph, ThemeMode,
};
pub use view3d::{
    draw_view3d_canvas, extract_slice_samples, view3d_raw_fa_labels, OrbitCamera, SliceAxis,
    SliceSample, View3dState,
};
pub use viewport_panel::{
    draw_interactive_viewport, format_stale_contour_banner, update_cursor_probe, ViewportAction,
    ViewportState,
};
pub use welcome::{
    draw_welcome_overlay, welcome_raw_fa_labels, WelcomeCard, WelcomePreset, WELCOME_CARDS,
};
