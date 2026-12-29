//! Library entry point for the bilingual, fixed-layout, 100% GPU-rendered OK (`ok-cfd`) Studio.

pub mod advisor;
pub mod ai_hub;
pub mod app;
pub mod colormaps;
pub mod fa_bidi;
pub mod i18n;
pub mod postproc;
pub mod project_bridge;
pub mod smoke;
pub mod smooth_contour;
pub mod ui;
pub mod undo;
pub mod viewport;
pub mod vv_overlay;
pub mod worker;
pub mod worker_parametric;

pub use app::{run_gui, run_smoke_test, OkGuiApp};
pub use egui;
