//! Modular SolidWorks / AutoCAD-style UI layer for `ok-gui`.

pub mod airfoil_panel;
pub mod charts;
pub mod compressible_panel;
pub mod drawers;
pub mod materials_cht_panel;
pub mod model_tree;
pub mod ribbon;
pub mod status_bar;
pub mod sweep_panel;
pub mod theme;
pub mod viewport_panel;

/// Grouped floating coursework tool drawers (`Sweep`, `NACA Airfoil`, `Materials & CHT`,
/// `Compressible Gas Dynamics`) to keep `OkGuiApp` concise and modular.
#[derive(Default)]
pub struct ToolDrawers {
    pub sweep: sweep_panel::SweepDrawerState,
    pub airfoil: airfoil_panel::AirfoilDrawerState,
    pub mat_cht: materials_cht_panel::MaterialsChtState,
    pub compressible: compressible_panel::CompressibleDrawerState,
}

impl ToolDrawers {
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<crate::viewport::FieldSnapshot> {
        self.sweep.poll(ctx);
        self.mat_cht.poll(ctx);
        self.compressible.poll(ctx);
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

pub use drawers::{draw_lab_manual_drawer, format_vv_tier3_footer};
pub use model_tree::{
    compute_model_tree_nodes, compute_model_tree_nodes_with_skew, model_tree_raw_fa_labels,
    ModelTreeNode, ModelTreeNodeKind, ModelTreeStatusInput, NodeStatus,
};
pub use ribbon::{ribbon_raw_fa_labels, RibbonAction, RibbonTab};
pub use status_bar::{status_bar_raw_fa_labels, StatusBarInput};
pub use theme::{
    apply_theme, contrast_ratio, icon_label_button, paint_icon, paint_status_glyph,
    relative_luminance, IconKind, Palette, StatusGlyph, ThemeMode,
};
pub use viewport_panel::{
    format_stale_contour_banner, update_cursor_probe, ViewportAction, ViewportState,
};
