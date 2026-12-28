//! Library entry point for the bilingual, fixed-layout, 100% GPU-rendered OK (`ok-cfd`) Studio.

pub mod advisor;
pub mod ai_hub;
pub mod app;
pub mod fa_bidi;
pub mod i18n;
pub mod viewport;
pub mod worker;

pub use app::{run_gui, run_smoke_test, OkGuiApp};
