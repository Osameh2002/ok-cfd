//! Full-Canvas Flagship Landing Page (`Quick Start`) rendered cleanly over the central
//! workbench workspace before the user's first solve.
//!
//! Features a calm engineered dot-grid backdrop with subtle translucent CFD flow lines,
//! the pixel-faithful `OK CFD` emblem, `v1.2.0` release pill, direct `Open Case` /
//! `Coursework Labs (10)` / `Go to Workbench` actions, 6 equal-height scenario cards,
//! and clickable `Design by Osameh Karimi` attribution.

use egui::{Color32, CornerRadius, Margin, Pos2, Rect, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::icons::{paint_icon_themed, paint_ok_brand_logo, IconKind};
use crate::ui::ribbon::RibbonAction;
use crate::ui::theme::{icon_label_button, Palette};

/// Valid 1-click presets offered on the Landing Page Quick-Start card grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WelcomePreset {
    PipeChannel,
    HeatedCavity,
    BackwardStep,
    NacaAirfoil,
    Cht,
    DeLavalNozzle,
}

/// Static descriptor for one Quick-Start scenario card.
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
        sub_en: "Poiseuille · f = 96/Re_Dh",
        sub_fa: "جریان آرام · 96/Re_Dh",
    },
    WelcomeCard {
        preset: WelcomePreset::HeatedCavity,
        icon: IconKind::Thermal,
        title_en: "Heated Cavity",
        title_fa: "حفره حرارتی",
        sub_en: "De Vahl Davis · Ra = 1e4",
        sub_fa: "جابه‌جایی طبیعی · Ra=1e4",
    },
    WelcomeCard {
        preset: WelcomePreset::BackwardStep,
        icon: IconKind::Streamlines,
        title_en: "Backward Step",
        title_fa: "پله پس‌رو",
        sub_en: "Turbulent BFS · k-ω SST",
        sub_fa: "توربولانس SST · پله پس‌رو",
    },
    WelcomeCard {
        preset: WelcomePreset::NacaAirfoil,
        icon: IconKind::Airfoil,
        title_en: "NACA Airfoil",
        title_fa: "ایرفویل NACA",
        sub_en: "C-grid · Cl, Cd, Cp Polar",
        sub_fa: "مش C-grid و منحنی پلار",
    },
    WelcomeCard {
        preset: WelcomePreset::Cht,
        icon: IconKind::Cht,
        title_en: "Conjugate Heat (CHT)",
        title_fa: "انتقال حرارت مزدوج CHT",
        sub_en: "Fluid + Solid · Harmonic k",
        sub_fa: "سیال و جامد با رسانایی همساز",
    },
    WelcomeCard {
        preset: WelcomePreset::DeLavalNozzle,
        icon: IconKind::Compressible,
        title_en: "De Laval Nozzle",
        title_fa: "نازل تراکم‌پذیر De Laval",
        sub_en: "Quasi-1D · Normal Shock",
        sub_fa: "موج ضربه‌ای قائم مافوق‌صوت",
    },
];

/// Logical Persian labels rendered in the Landing Canvas (`fa_bidi` single-pass tested).
#[must_use]
pub fn welcome_raw_fa_labels() -> Vec<&'static str> {
    let mut v = vec![
        "شروع سریع",
        "بستن",
        "یک نمونه برای شروع انتخاب کنید",
        "باز کردن پروژه",
        "آزمایشگاه‌ها (10)",
        "ورود به میزکار خالی",
    ];
    for c in WELCOME_CARDS {
        v.push(c.title_fa);
        v.push(c.sub_fa);
    }
    v
}

/// Consume a click on the Landing Canvas footer `Design by Osameh Karimi` credit link.
#[must_use]
pub fn take_welcome_about_click(ctx: &egui::Context) -> bool {
    let id = egui::Id::new("ok_welcome_about_clicked");
    let clicked = ctx.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    if clicked {
        ctx.data_mut(|d| d.insert_temp(id, false));
    }
    clicked
}

/// Consume an optional `OpenCase` / `ToggleLabsDrawer` action triggered from the Landing Canvas.
#[must_use]
pub fn take_welcome_pending_ribbon_action(ctx: &egui::Context) -> Option<RibbonAction> {
    let id = egui::Id::new("ok_welcome_pending_ribbon_action");
    let act = ctx.data(|d| d.get_temp::<RibbonAction>(id));
    if act.is_some() {
        ctx.data_mut(|d| d.remove::<RibbonAction>(id));
    }
    act
}

fn queue_welcome_ribbon_action(ctx: &egui::Context, action: RibbonAction) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("ok_welcome_pending_ribbon_action"), action));
    ctx.request_repaint();
}

/// Paint subtle engineered dot-grid and sweeping translucent CFD streamlines on the landing backdrop.
fn paint_landing_backdrop(painter: &egui::Painter, rect: Rect, pal: &Palette) {
    painter.rect_filled(rect, CornerRadius::ZERO, pal.canvas_bg);

    // Soft top-left cyan glow & bottom-right thermal-amber glow (matching ok-cfd-banner.svg)
    let glow_cyan = if pal.mode.is_dark() {
        Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 14)
    } else {
        Color32::from_rgba_unmultiplied(0x02, 0x84, 0xC7, 12)
    };
    let glow_warm = if pal.mode.is_dark() {
        Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 11)
    } else {
        Color32::from_rgba_unmultiplied(0xEA, 0x58, 0x0C, 9)
    };
    painter.circle_filled(
        Pos2::new(
            rect.left() + rect.width() * 0.16,
            rect.top() + rect.height() * 0.24,
        ),
        rect.width().min(rect.height()) * 0.36,
        glow_cyan,
    );
    painter.circle_filled(
        Pos2::new(
            rect.right() - rect.width() * 0.14,
            rect.bottom() - rect.height() * 0.22,
        ),
        rect.width().min(rect.height()) * 0.32,
        glow_warm,
    );

    // Calm engineered dot grid
    let dot_col = if pal.mode.is_dark() {
        Color32::from_rgba_unmultiplied(203, 213, 225, 22)
    } else {
        Color32::from_rgba_unmultiplied(51, 65, 85, 24)
    };
    let step = 28.0_f32;
    let mut y = rect.top() + 18.0;
    while y < rect.bottom() - 8.0 {
        let mut x = rect.left() + 18.0;
        while x < rect.right() - 8.0 {
            painter.circle_filled(Pos2::new(x, y), 1.0, dot_col);
            x += step;
        }
        y += step;
    }

    // Two graceful background flow streamlines
    let s_cyan = Stroke::new(
        1.5_f32,
        if pal.mode.is_dark() {
            Color32::from_rgba_unmultiplied(0x22, 0xD3, 0xEE, 36)
        } else {
            Color32::from_rgba_unmultiplied(0x02, 0x84, 0xC7, 26)
        },
    );
    let s_amber = Stroke::new(
        1.3_f32,
        if pal.mode.is_dark() {
            Color32::from_rgba_unmultiplied(0xF5, 0x9E, 0x0B, 30)
        } else {
            Color32::from_rgba_unmultiplied(0xEA, 0x58, 0x0C, 22)
        },
    );
    let n_pts = 28_usize;
    let mut line1 = Vec::with_capacity(n_pts + 1);
    let mut line2 = Vec::with_capacity(n_pts + 1);
    for i in 0..=n_pts {
        let t = i as f32 / n_pts as f32;
        let x = rect.left() + t * rect.width();
        let y1 = rect.top() + rect.height() * (0.14 + 0.05 * (t * std::f32::consts::TAU).sin());
        let y2 = rect.bottom()
            - rect.height() * (0.14 + 0.045 * (t * std::f32::consts::TAU + 1.2).cos());
        line1.push(Pos2::new(x, y1));
        line2.push(Pos2::new(x, y2));
    }
    painter.add(egui::Shape::line(line1, s_cyan));
    painter.add(egui::Shape::line(line2, s_amber));
}

/// Draw the full-canvas Landing Page (`Quick Start`) covering the central workbench cleanly.
/// Returns `Some(WelcomePreset)` when one of the 6 quick-start scenario cards is clicked.
pub fn draw_welcome_overlay(
    ctx: &egui::Context,
    lang: Lang,
    pal: &Palette,
    open: &mut bool,
) -> Option<WelcomePreset> {
    if !*open {
        return None;
    }
    let tok = pal.tokens();
    let mut chosen = None;
    let mut keep_open = *open;

    // Fill the exact central workspace canvas (leaves fixed LEFT sidebar & top/bottom bars usable)
    let landing_rect = ctx
        .data(|d| d.get_temp::<Rect>(egui::Id::new("ok_central_canvas_rect")))
        .filter(|r| r.width() > 360.0 && r.height() > 260.0)
        .unwrap_or_else(|| ctx.screen_rect().shrink(12.0));

    egui::Area::new(egui::Id::new("ok_welcome_overlay"))
        .fixed_pos(landing_rect.min)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            ui.set_min_size(landing_rect.size());
            ui.set_max_size(landing_rect.size());
            paint_landing_backdrop(ui.painter(), landing_rect, pal);

            // Centered hero column inside the full-canvas backdrop
            let content_w = (landing_rect.width() - 48.0).clamp(520.0, 760.0);
            let pad_x = ((landing_rect.width() - content_w) * 0.5).max(16.0);
            let pad_y = ((landing_rect.height() - 455.0) * 0.42).clamp(16.0, 64.0);
            let inner_rect = Rect::from_min_size(
                Pos2::new(landing_rect.left() + pad_x, landing_rect.top() + pad_y),
                Vec2::new(content_w, (landing_rect.height() - pad_y - 16.0).max(320.0)),
            );

            ui.scope_builder(egui::UiBuilder::new().max_rect(inner_rect), |ui| {
                // Hero card container with crisp 1px border & subtle elevation
                egui::Frame::new()
                    .fill(if pal.mode.is_dark() {
                        Color32::from_rgba_unmultiplied(0x14, 0x1A, 0x26, 238)
                    } else {
                        Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, 244)
                    })
                    .stroke(Stroke::new(tok.stroke_normal, pal.border))
                    .corner_radius(CornerRadius::same(tok.radius_lg))
                    .inner_margin(Margin::same(22))
                    .show(ui, |ui| {
                        // 1. Hero Header: pixel-faithful OK icon + title + v1.2.0 pill + Dismiss
                        ui.horizontal(|ui| {
                            let logo_r = ui
                                .allocate_exact_size(Vec2::splat(56.0), egui::Sense::hover())
                                .0;
                            paint_ok_brand_logo(ui.painter(), logo_r, pal.mode);
                            ui.add_space(10.0);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("OK CFD")
                                            .strong()
                                            .size(22.0)
                                            .color(pal.text_primary),
                                    );
                                    egui::Frame::new()
                                        .fill(pal.accent_soft)
                                        .stroke(Stroke::new(tok.stroke_hairline, pal.accent))
                                        .corner_radius(CornerRadius::same(tok.radius_sm))
                                        .inner_margin(Margin::symmetric(7, 2))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(ok_core::CURRENT_RELEASE_TAG)
                                                    .monospace()
                                                    .size(tok.font_caption)
                                                    .strong()
                                                    .color(pal.accent_text),
                                            );
                                        });
                                });
                                ui.label(
                                    RichText::new(lang.t(
                                        "Clean-Room Offline Rust CFD Workbench · AMG · k-ω SST · 2D Euler · CHT",
                                        "میزکار کاملاً آفلاین دینامیک سیالات محاسباتی · AMG · توربولانس SST · اویلر دوبعدی · CHT",
                                    ))
                                    .size(tok.font_body)
                                    .color(pal.text_secondary),
                                );
                            });
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                                if ui
                                    .button(
                                        RichText::new(lang.t("Go to Workbench ×", "ورود به میزکار ×"))
                                            .size(tok.font_caption)
                                            .color(pal.text_secondary),
                                    )
                                    .clicked()
                                {
                                    keep_open = false;
                                }
                            });
                        });

                        ui.add_space(12.0);

                        // 2. Primary Action Strip: Open Case | Coursework Labs (10) | Start Empty
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            if icon_label_button(
                                ui,
                                IconKind::Open,
                                &lang.t("Open Case / Project", "باز کردن پروژه"),
                                false,
                                true,
                                pal,
                                Some(pal.accent),
                            )
                            .clicked()
                            {
                                queue_welcome_ribbon_action(ctx, RibbonAction::OpenCase);
                                keep_open = false;
                            }
                            if icon_label_button(
                                ui,
                                IconKind::Book,
                                &lang.t("Coursework Labs (10)", "آزمایشگاه‌ها (10)"),
                                false,
                                true,
                                pal,
                                None,
                            )
                            .clicked()
                            {
                                queue_welcome_ribbon_action(ctx, RibbonAction::ToggleLabsDrawer);
                                keep_open = false;
                            }
                            if icon_label_button(
                                ui,
                                IconKind::Geometry,
                                &lang.t("Start Empty Workbench", "ورود به میزکار خالی"),
                                false,
                                true,
                                pal,
                                None,
                            )
                            .clicked()
                            {
                                keep_open = false;
                            }
                        });

                        ui.add_space(12.0);
                        ui.separator();
                        ui.add_space(8.0);

                        ui.label(
                            RichText::new(lang.t(
                                "Quick Start — Pick a verified engineering case",
                                "شروع سریع — یک نمونه برای شروع انتخاب کنید",
                            ))
                            .strong()
                            .size(tok.font_section)
                            .color(pal.text_primary),
                        );
                        ui.add_space(8.0);

                        // 3. Six equal-height Quick-Start scenario cards (3x2 grid)
                        let inner_w = ui.available_width();
                        let gap = 10.0_f32;
                        let card_w = ((inner_w - gap * 2.0) / 3.0).clamp(155.0, 240.0);
                        let card_h = 84.0_f32;

                        egui::Grid::new("ok_welcome_card_grid")
                            .num_columns(3)
                            .spacing(Vec2::new(gap, gap))
                            .show(ui, |ui| {
                                for (idx, card) in WELCOME_CARDS.iter().enumerate() {
                                    let (primary, _, tint) = card.icon.family().colors(pal.mode);
                                    let (rect, resp) = ui.allocate_exact_size(
                                        Vec2::new(card_w, card_h),
                                        egui::Sense::click(),
                                    );
                                    if ui.is_rect_visible(rect) {
                                        let bg = if resp.hovered() {
                                            tint
                                        } else {
                                            pal.card_bg
                                        };
                                        let border = if resp.hovered() {
                                            Stroke::new(1.5_f32, primary)
                                        } else {
                                            Stroke::new(tok.stroke_hairline, pal.border)
                                        };
                                        ui.painter().rect_filled(
                                            rect,
                                            CornerRadius::same(tok.radius_md),
                                            bg,
                                        );
                                        // Crisp 3px colored top accent bar per physics family
                                        let accent_bar = Rect::from_min_max(
                                            Pos2::new(rect.left() + 8.0, rect.top() + 1.0),
                                            Pos2::new(rect.right() - 8.0, rect.top() + 3.5),
                                        );
                                        ui.painter().rect_filled(
                                            accent_bar,
                                            CornerRadius::same(2),
                                            if resp.hovered() {
                                                primary
                                            } else {
                                                Color32::from_rgba_unmultiplied(
                                                    primary.r(),
                                                    primary.g(),
                                                    primary.b(),
                                                    135,
                                                )
                                            },
                                        );
                                        ui.painter().rect_stroke(
                                            rect,
                                            CornerRadius::same(tok.radius_md),
                                            border,
                                            egui::StrokeKind::Inside,
                                        );
                                        let ic_rect = Rect::from_center_size(
                                            Pos2::new(rect.left() + 28.0, rect.center().y + 2.0),
                                            Vec2::splat(32.0),
                                        );
                                        paint_icon_themed(ui.painter(), ic_rect, card.icon, pal, true);
                                        ui.painter().text(
                                            Pos2::new(
                                                ic_rect.right() + 10.0,
                                                rect.center().y - 9.0,
                                            ),
                                            egui::Align2::LEFT_CENTER,
                                            lang.t(card.title_en, card.title_fa),
                                            egui::FontId::proportional(12.2),
                                            pal.text_primary,
                                        );
                                        ui.painter().text(
                                            Pos2::new(
                                                ic_rect.right() + 10.0,
                                                rect.center().y + 11.0,
                                            ),
                                            egui::Align2::LEFT_CENTER,
                                            lang.t(card.sub_en, card.sub_fa),
                                            egui::FontId::proportional(10.0),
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

                        ui.add_space(12.0);
                        ui.separator();
                        ui.add_space(6.0);

                        // 4. Clean Footer Strip
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(lang.t(
                                    "MIT OR Apache-2.0 · 100% Offline · 6 Foundational + 4 Extended Labs",
                                    "مجوز آزاد MIT OR Apache-2.0 · تمام‌آفلاین · ۱۰ آزمایشگاه دانشگاهی",
                                ))
                                .size(tok.font_caption)
                                .color(pal.text_secondary),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(ok_core::AUTHOR_CREDIT)
                                                .size(tok.font_caption)
                                                .color(pal.accent_text),
                                        )
                                        .frame(false),
                                    )
                                    .on_hover_text(lang.t("About OK CFD", "درباره OK CFD"))
                                    .clicked()
                                {
                                    ctx.data_mut(|d| {
                                        d.insert_temp(
                                            egui::Id::new("ok_welcome_about_clicked"),
                                            true,
                                        );
                                    });
                                }
                            });
                        });
                    });
            });
        });

    *open = keep_open;
    chosen
}
