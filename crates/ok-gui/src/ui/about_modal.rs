//! Academic `About OK CFD` modal (`Design by Osameh Karimi`) rendered cleanly in both
//! `CAD Dark` and `Engineering Light` themes. Note: repository link appears ONLY inside
//! the interactive desktop modal — never inside offline exported HTML reports.

use egui::{CornerRadius, Margin, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::icons::paint_ok_brand_logo;
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside `About OK CFD` (`fa_bidi` single-pass tested).
#[must_use]
pub fn about_raw_fa_labels() -> Vec<&'static str> {
    vec!["درباره OK CFD", "طراحی: اسامه کریمی", "مجوز", "بستن"]
}

/// Draw the centered `About OK CFD` modal dialog.
pub fn draw_about_modal(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    open: &mut bool,
    release_label: &str,
) {
    if !*open {
        return;
    }
    let mut keep_open = *open;
    egui::Window::new(lang.t("About OK CFD", "درباره OK CFD"))
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .default_width(440.0)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let logo_r = ui
                    .allocate_exact_size(Vec2::splat(52.0), egui::Sense::hover())
                    .0;
                paint_ok_brand_logo(ui.painter(), logo_r, pal.mode);
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("OK CFD")
                            .strong()
                            .size(20.0)
                            .color(pal.text_primary),
                    );
                    ui.label(
                        RichText::new(format!("{release_label}  (binary 0.1.0)"))
                            .monospace()
                            .small()
                            .color(pal.accent_text),
                    );
                    ui.label(
                        RichText::new("Designed & Engineered by Osameh Karimi")
                            .strong()
                            .size(12.5)
                            .color(pal.text_primary),
                    );
                });
            });
            ui.add_space(6.0);
            ui.separator();
            egui::Frame::new()
                .fill(pal.card_bg)
                .stroke(Stroke::new(0.8_f32, pal.border))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(lang.t(
                            "License: MIT OR Apache-2.0 (100% Clean-Room Rust)",
                            "مجوز: MIT OR Apache-2.0 (توسعه کاملاً مستقل در Rust)",
                        ))
                        .small()
                        .color(pal.text_primary),
                    );
                    ui.label(
                        RichText::new("Release year: 2026 | Author: Osameh Karimi")
                            .small()
                            .color(pal.text_secondary),
                    );
                    ui.hyperlink_to(
                        "https://github.com/Osameh2002/ok-cfd",
                        "https://github.com/Osameh2002/ok-cfd",
                    );
                });
            ui.add_space(6.0);
            ui.label(
                RichText::new(lang.t(
                    "Scope: Educational CFD & prototyping workbench — NOT certified for safety-critical industrial design. Known honest gaps: BFS Cf/Cp OutOfTolerance (10% bar), Ghia (1982) PENDING_PRIMARY_SOURCE, OpenFOAM Tier 3 BLOCKED.",
                    "کاربرد: ابزار آموزشی و پیش‌نمونه‌سازی مهندسی (نه طراحی حساس صنعتی). شکاف‌های صادقانه فعلی: خطای منحنی BFS بالای 10% (OutOfTolerance)، داده Ghia 1982 در وضعیت PENDING_PRIMARY_SOURCE و مقایسه OpenFOAM در وضعیت BLOCKED.",
                ))
                .small()
                .color(pal.text_secondary),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(lang.t("Design by Osameh Karimi", "طراحی: اسامه کریمی"))
                    .small()
                    .color(pal.accent_text),
            );
        });
    *open = keep_open;
}
