//! Modular SolidWorks / AutoCAD-style UI layer for `ok-gui`.

pub mod airfoil_panel;
pub mod charts;
pub mod drawers;
pub mod materials_cht_panel;
pub mod model_tree;
pub mod ribbon;
pub mod status_bar;
pub mod sweep_panel;
pub mod theme;
pub mod viewport_panel;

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
