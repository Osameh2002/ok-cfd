//! Academic `About OK CFD` modal (`Design by Osameh Karimi`) rendered cleanly in both
//! `CAD Dark` and `Engineering Light` themes. Note: repository link appears ONLY inside
//! the interactive desktop modal — never inside offline exported HTML reports.

use egui::{CornerRadius, Margin, RichText, Stroke, Vec2};
use ok_core::{AUTHOR_CREDIT, CURRENT_RELEASE_URL, DOCS_URL, ISSUES_URL, OK_LICENSE, REPO_URL};

use crate::i18n::Lang;
use crate::ui::icons::paint_ok_brand_logo;
use crate::ui::theme::Palette;

/// Logical Persian labels rendered inside `About OK CFD` (`fa_bidi` single-pass tested).
#[must_use]
pub fn about_raw_fa_labels() -> Vec<&'static str> {
    vec!["درباره OK CFD", "طراحی: اسامه کریمی", "مجوز", "بستن"]
}

/// Draw the centered `About OK CFD` modal dialog using unified single-source URLs and tokens.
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
    let tok = pal.tokens();
    let mut keep_open = *open;
    egui::Window::new(lang.t("About OK CFD", "درباره OK CFD"))
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .default_width(460.0)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let logo_r = ui
                    .allocate_exact_size(Vec2::splat(56.0), egui::Sense::hover())
                    .0;
                paint_ok_brand_logo(ui.painter(), logo_r, pal.mode);
                ui.add_space(8.0);
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("OK CFD")
                            .strong()
                            .size(tok.font_title + 4.0)
                            .color(pal.text_primary),
                    );
                    ui.label(
                        RichText::new(format!("{release_label}  (binary 0.1.0)"))
                            .monospace()
                            .size(tok.font_mono)
                            .color(pal.accent_text),
                    );
                    ui.label(
                        RichText::new("Designed & Engineered by Osameh Karimi")
                            .strong()
                            .size(tok.font_body)
                            .color(pal.text_primary),
                    );
                });
            });
            ui.add_space(tok.space_sm);
            ui.separator();
            egui::Frame::new()
                .fill(pal.card_bg)
                .stroke(Stroke::new(tok.stroke_hairline, pal.border))
                .corner_radius(CornerRadius::same(tok.radius_md))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(lang.t(
                            &format!("License: {OK_LICENSE} (100% Clean-Room Rust)"),
                            &format!("مجوز: {OK_LICENSE} (توسعه کاملاً مستقل در Rust)"),
                        ))
                        .size(tok.font_body)
                        .color(pal.text_primary),
                    );
                    ui.label(
                        RichText::new("Release year: 2026 | Author: Osameh Karimi (University of Zabol)")
                            .size(tok.font_caption)
                            .color(pal.text_secondary),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.hyperlink_to(lang.t("GitHub Repo", "مخزن GitHub"), REPO_URL);
                        ui.label(RichText::new("·").color(pal.border));
                        ui.hyperlink_to(lang.t("Releases", "انتشارها"), CURRENT_RELEASE_URL);
                        ui.label(RichText::new("·").color(pal.border));
                        ui.hyperlink_to(lang.t("Docs", "مستندات"), DOCS_URL);
                        ui.label(RichText::new("·").color(pal.border));
                        ui.hyperlink_to(lang.t("Issues", "گزارش خطا"), ISSUES_URL);
                    });
                });
            ui.add_space(tok.space_sm);
            ui.label(
                RichText::new(lang.t(
                    "Scope: Educational CFD & prototyping workbench — NOT certified for safety-critical industrial design. Known honest gaps: BFS Cf/Cp OutOfTolerance (10% bar), Ghia (1982) PENDING_PRIMARY_SOURCE, OpenFOAM Tier 3 BLOCKED.",
                    "کاربرد: ابزار آموزشی و پیش‌نمونه‌سازی مهندسی (نه طراحی حساس صنعتی). شکاف‌های صادقانه فعلی: خطای منحنی BFS بالای 10% (OutOfTolerance)، داده Ghia 1982 در وضعیت PENDING_PRIMARY_SOURCE و مقایسه OpenFOAM در وضعیت BLOCKED.",
                ))
                .size(tok.font_caption)
                .color(pal.text_secondary),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(lang.t(AUTHOR_CREDIT, "طراحی: اسامه کریمی"))
                    .size(tok.font_caption)
                    .color(pal.accent_text),
            );
        });
    *open = keep_open;
}
