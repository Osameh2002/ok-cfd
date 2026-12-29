//! Dismissible Quick-Start Welcome overlay displaying 6 visual icon cards for new users
//! before their first solve. Each card maps directly to a valid preset or built-in tool.

use egui::{Color32, CornerRadius, Margin, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, paint_ok_brand_logo, IconKind};
use crate::ui::theme::Palette;

/// Valid 1-click presets offered on the Welcome Quick-Start card grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WelcomePreset {
    PipeChannel,
    HeatedCavity,
    BackwardStep,
    NacaAirfoil,
    Cht,
    DeLavalNozzle,
}

/// Static descriptor for one Quick-Start card.
#[derive(Debug, Clone, Copy)]
pub struct WelcomeCard {
    pub preset: WelcomePreset,
    pub icon: IconKind,
    pub title_en: &'static str,
    pub title_fa: &'static str,
    pub sub_en: &'static str,
    pub sub_fa: &'static str,
}

/// The 6 canonical Quick-Start cards shown to first-time users.
pub const WELCOME_CARDS: [WelcomeCard; 6] = [
    WelcomeCard {
        preset: WelcomePreset::PipeChannel,
        icon: IconKind::Pipe,
        title_en: "Pipe & Channel",
        title_fa: "لوله و کانال",
        sub_en: "Poiseuille / 96/Re_Dh",
        sub_fa: "جریان آرام / 96/Re_Dh",
    },
    WelcomeCard {
        preset: WelcomePreset::HeatedCavity,
        icon: IconKind::Thermal,
        title_en: "Heated Cavity",
        title_fa: "حفره حرارتی",
        sub_en: "De Vahl Davis / Pr=0.71",
        sub_fa: "جابه‌جایی طبیعی / Ra=1e4",
    },
    WelcomeCard {
        preset: WelcomePreset::BackwardStep,
        icon: IconKind::Streamlines,
        title_en: "Backward Step",
        title_fa: "پله پس‌رو",
        sub_en: "BFS / k-ω SST",
        sub_fa: "توربولانس SST / BFS",
    },
    WelcomeCard {
        preset: WelcomePreset::NacaAirfoil,
        icon: IconKind::Airfoil,
        title_en: "NACA Airfoil",
        title_fa: "ایرفویل NACA",
        sub_en: "C-grid / Cl, Cd, Cp",
        sub_fa: "مش C-grid و پلار",
    },
    WelcomeCard {
        preset: WelcomePreset::Cht,
        icon: IconKind::Cht,
        title_en: "Conjugate Heat (CHT)",
        title_fa: "انتقال حرارت مزدوج CHT",
        sub_en: "Fluid + Solid / harmonic k",
        sub_fa: "سیال و جامد همساز",
    },
    WelcomeCard {
        preset: WelcomePreset::DeLavalNozzle,
        icon: IconKind::Compressible,
        title_en: "De Laval Nozzle",
        title_fa: "نازل تراکم‌پذیر De Laval",
        sub_en: "Quasi-1D / Normal Shock",
        sub_fa: "موج ضربه‌ای قائم",
    },
];

/// Logical Persian labels rendered in the Welcome overlay (`fa_bidi` single-pass tested).
#[must_use]
pub fn welcome_raw_fa_labels() -> Vec<&'static str> {
    let mut v = vec!["شروع سریع", "بستن", "یک نمونه برای شروع انتخاب کنید"];
    for c in WELCOME_CARDS {
        v.push(c.title_fa);
        v.push(c.sub_fa);
    }
    v
}

/// Consume a click on the Welcome overlay footer `Design by Osameh Karimi` credit link.
#[must_use]
pub fn take_welcome_about_click(ctx: &egui::Context) -> bool {
    let id = egui::Id::new("ok_welcome_about_clicked");
    let clicked = ctx.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    if clicked {
        ctx.data_mut(|d| d.insert_temp(id, false));
    }
    clicked
}

/// Draw the centered, dismissible Quick-Start Welcome overlay.
/// Returns `Some(WelcomePreset)` when a card is clicked.
pub fn draw_welcome_overlay(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    open: &mut bool,
) -> Option<WelcomePreset> {
    if !*open {
        return None;
    }
    let mut chosen = None;
    let mut keep_open = *open;

    egui::Area::new(egui::Id::new("ok_welcome_overlay"))
        .anchor(egui::Align2::CENTER_CENTER, Vec2::new(110.0, -45.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            let panel_bg = Color32::from_rgba_unmultiplied(
                pal.panel_bg.r(),
                pal.panel_bg.g(),
                pal.panel_bg.b(),
                245,
            );
            egui::Frame::new()
                .fill(panel_bg)
                .stroke(Stroke::new(1.2_f32, pal.border))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    let tok = pal.tokens();
                    ui.set_max_width(580.0);
                    ui.horizontal(|ui| {
                        let logo_r = ui
                            .allocate_exact_size(Vec2::splat(30.0), egui::Sense::hover())
                            .0;
                        paint_ok_brand_logo(ui.painter(), logo_r, pal.mode);
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(
                                    lang.t(
                                        "Quick Start — OK CFD v1.1.0",
                                        "شروع سریع — OK CFD v1.1.0",
                                    ),
                                )
                                .strong()
                                .size(tok.font_title)
                                .color(pal.text_primary),
                            );
                            ui.label(
                                RichText::new(lang.t(
                                    "Pick a case to prepare the workbench immediately",
                                    "یک نمونه برای شروع انتخاب کنید",
                                ))
                                .size(tok.font_caption)
                                .color(pal.text_secondary),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                            if ui.small_button(lang.t("Close ×", "بستن ×")).clicked() {
                                keep_open = false;
                            }
                        });
                    });

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    egui::Grid::new("ok_welcome_card_grid")
                        .num_columns(3)
                        .spacing(Vec2::new(8.0, 8.0))
                        .show(ui, |ui| {
                            for (idx, card) in WELCOME_CARDS.iter().enumerate() {
                                let (primary, _, tint) = card.icon.family().colors(pal.mode);
                                let card_size = Vec2::new(174.0, 68.0);
                                let (rect, resp) =
                                    ui.allocate_exact_size(card_size, egui::Sense::click());
                                if ui.is_rect_visible(rect) {
                                    let bg = if resp.hovered() { tint } else { pal.card_bg };
                                    let border = if resp.hovered() {
                                        Stroke::new(1.4_f32, primary)
                                    } else {
                                        Stroke::new(0.9_f32, pal.border)
                                    };
                                    ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
                                    ui.painter().rect_stroke(
                                        rect,
                                        CornerRadius::same(6),
                                        border,
                                        egui::StrokeKind::Inside,
                                    );
                                    let ic_rect = egui::Rect::from_center_size(
                                        egui::Pos2::new(rect.left() + 26.0, rect.center().y),
                                        Vec2::splat(30.0),
                                    );
                                    paint_icon_themed(ui.painter(), ic_rect, card.icon, pal, true);
                                    ui.painter().text(
                                        egui::Pos2::new(
                                            ic_rect.right() + 9.0,
                                            rect.center().y - 9.0,
                                        ),
                                        egui::Align2::LEFT_CENTER,
                                        lang.t(card.title_en, card.title_fa),
                                        egui::FontId::proportional(11.8),
                                        pal.text_primary,
                                    );
                                    ui.painter().text(
                                        egui::Pos2::new(
                                            ic_rect.right() + 9.0,
                                            rect.center().y + 10.0,
                                        ),
                                        egui::Align2::LEFT_CENTER,
                                        lang.t(card.sub_en, card.sub_fa),
                                        egui::FontId::proportional(9.8),
                                        pal.text_secondary,
                                    );
                                }
                                if resp.clicked() {
                                    chosen = Some(card.preset);
                                    keep_open = false;
                                }
                                if idx % 3 == 2 {
                                    ui.end_row();
                                }
                            }
                        });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Design by Osameh Karimi")
                                            .small()
                                            .color(pal.accent_text),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text(lang.t("About OK CFD", "درباره OK CFD"))
                                .clicked()
                            {
                                ctx.data_mut(|d| {
                                    d.insert_temp(egui::Id::new("ok_welcome_about_clicked"), true);
                                });
                            }
                        });
                    });
                });
        });

    *open = keep_open;
    chosen
}
