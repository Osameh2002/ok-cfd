//! Fixed bottom Status Bar: execution progress bar, live Probe readout, cell count,
//! active CPU/GPU backend, SI units, and color-coded Verification / Validation badges.

use egui::{Color32, CornerRadius, Margin, RichText, Stroke, Vec2};

use crate::i18n::Lang;
use crate::ui::theme::{paint_icon_themed, IconKind, Palette};
use crate::viewport::ProbeSample;

/// Snapshot of information rendered in the bottom Status Bar.
pub struct StatusBarInput<'a> {
    pub status_text: &'a str,
    pub running: bool,
    pub progress_frac: f32,
    pub probe: Option<ProbeSample>,
    pub cursor_world: Option<(f64, f64)>,
    pub n_cells: Option<usize>,
    pub backend_label: &'a str,
    pub verification: &'a str,
    pub validation: &'a str,
    pub is_preview_only: bool,
}

/// Format the live iteration counter shown in the top bar, status line, and stale-contour banner.
#[must_use]
pub fn format_iter_label(cur_iter: usize, max_iters: usize) -> String {
    format!("iter {cur_iter} / {max_iters}")
}

/// Format the completed solve status line (shapes Persian **exactly once**, preventing double-shaping).
#[must_use]
pub fn format_finished_status(
    lang: Lang,
    termination_raw: &str,
    iterations: usize,
    elapsed_ms: f64,
) -> String {
    let en = format!(
        "{} | {} iters | {:.1} ms",
        Lang::termination_raw_en(termination_raw),
        iterations,
        elapsed_ms
    );
    let fa = format!(
        "{} | {} تکرار | {:.1} ms",
        Lang::termination_raw_fa(termination_raw),
        iterations,
        elapsed_ms
    );
    lang.t(&en, &fa)
}

/// Format requested vs effective tolerance so `Converged` never contradicts the slider value.
#[must_use]
pub fn format_tol_label(tol_req: f64, tol_eff: f64) -> String {
    if (tol_req - tol_eff).abs() <= 1e-12 * tol_req.abs().max(1.0) {
        format!("tol={tol_eff:.1e}")
    } else {
        format!("tol_req={tol_req:.1e} tol_eff={tol_eff:.1e}")
    }
}

/// Logical Persian labels rendered inside the Status Bar (single-pass tested).
#[must_use]
pub fn status_bar_raw_fa_labels() -> Vec<&'static str> {
    vec![
        "تأیید عددی",
        "اعتبارسنجی تجربی",
        "واحدها",
        "سلول",
        "1664 سلول",
        "پیش‌نمایش مش",
    ]
}

/// Format cell count with proper single-pass Persian BiDi (`1664 سلول` reads right-to-left cleanly).
#[must_use]
pub fn format_cell_count_label(lang: Lang, n_cells: usize) -> String {
    lang.t(&format!("{n_cells} cells"), &format!("{n_cells} سلول"))
}

/// Consume a click on the bottom-bar `Design by Osameh Karimi` credit link.
#[must_use]
pub fn take_status_about_click(ctx: &egui::Context) -> bool {
    let id = egui::Id::new("ok_status_about_clicked");
    let clicked = ctx.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    if clicked {
        ctx.data_mut(|d| d.insert_temp(id, false));
    }
    clicked
}

/// Draw the fixed bottom Status Bar spanning the full window width (slim, single-row, non-colliding).
pub fn draw_status_bar(ctx: &egui::Context, lang: Lang, pal: &Palette, inp: &StatusBarInput<'_>) {
    let tok = pal.tokens();
    let frame = egui::Frame::new()
        .fill(pal.status_bar_bg)
        .stroke(Stroke::new(tok.stroke_hairline, pal.border))
        .inner_margin(Margin::symmetric(10, 4));

    egui::TopBottomPanel::bottom("ok_status_bar")
        .exact_height(27.0)
        .frame(frame)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // Status dot + label + real progress bar while solving
                let dot_col = if inp.running {
                    pal.warning
                } else {
                    pal.success
                };
                let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                ui.painter().circle_filled(dot_r.center(), 3.2, dot_col);
                ui.label(
                    RichText::new(inp.status_text)
                        .size(tok.font_caption)
                        .strong()
                        .color(if inp.running {
                            pal.warning
                        } else {
                            pal.text_primary
                        }),
                );
                if inp.running {
                    let frac = inp.progress_frac.clamp(0.0, 1.0);
                    let bar = egui::ProgressBar::new(frac)
                        .desired_width(96.0)
                        .desired_height(11.0)
                        .show_percentage();
                    ui.add(bar);
                }

                status_sep(ui, pal);

                // Live Probe readout (x, y, |u|, p, T)
                let ic_rect = ui
                    .allocate_exact_size(Vec2::splat(13.0), egui::Sense::hover())
                    .0;
                paint_icon_themed(ui.painter(), ic_rect, IconKind::Probe, pal, false);
                if let Some(pr) = inp.probe {
                    if inp.is_preview_only {
                        ui.label(
                            RichText::new(format!(
                                "x={:.3} y={:.3} m ({})",
                                pr.cursor_x,
                                pr.cursor_y,
                                lang.t("mesh preview", "پیش‌نمایش مش")
                            ))
                            .monospace()
                            .size(tok.font_caption)
                            .color(pal.text_secondary),
                        );
                    } else {
                        let t_part = pr.t.map_or_else(String::new, |t| format!(" T={t:.1}K"));
                        ui.label(
                            RichText::new(format!(
                                "x={:.3} y={:.3} · |u|={:.3} p={:.2e}{t_part}",
                                pr.cell_x, pr.cell_y, pr.u_mag, pr.p
                            ))
                            .monospace()
                            .size(tok.font_caption)
                            .color(pal.text_primary),
                        );
                    }
                } else if let Some((wx, wy)) = inp.cursor_world {
                    ui.label(
                        RichText::new(format!("x={wx:.3} y={wy:.3} m"))
                            .monospace()
                            .size(tok.font_caption)
                            .color(pal.text_secondary),
                    );
                } else {
                    ui.label(
                        RichText::new("x=— y=— m")
                            .monospace()
                            .size(tok.font_caption)
                            .color(pal.text_secondary),
                    );
                }

                status_sep(ui, pal);

                // Cell count & backend (single-pass BiDi shaped: `1664 سلول`)
                if let Some(c) = inp.n_cells {
                    ui.label(
                        RichText::new(format_cell_count_label(lang, c))
                            .monospace()
                            .size(tok.font_caption)
                            .color(pal.text_secondary),
                    );
                    status_sep(ui, pal);
                }
                ui.label(
                    RichText::new(inp.backend_label)
                        .monospace()
                        .size(tok.font_caption)
                        .color(pal.accent_text),
                );

                // Pinned right: V/V compact pills + clickable Osameh Karimi credit
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Design by Osameh Karimi")
                                    .size(tok.font_caption)
                                    .color(pal.accent_text),
                            )
                            .frame(false),
                        )
                        .on_hover_text(lang.t("About OK CFD", "درباره OK CFD"))
                        .clicked()
                    {
                        ctx.data_mut(|d| {
                            d.insert_temp(egui::Id::new("ok_status_about_clicked"), true);
                        });
                    }
                    status_sep(ui, pal);
                    let valid_bg = if inp.validation == "Validated" {
                        pal.badge_ok_bg
                    } else {
                        pal.badge_warn_bg
                    };
                    let valid_fa_val = vv_status_raw_fa(inp.validation);
                    status_badge(
                        ui,
                        &lang.t(
                            &format!("Val: {}", inp.validation),
                            &format!("اعتبارسنجی: {valid_fa_val}"),
                        ),
                        valid_bg,
                    );
                    let verif_bg = if inp.verification == "Verified" {
                        pal.badge_verif_bg
                    } else {
                        pal.badge_neutral_bg
                    };
                    let verif_fa_val = vv_status_raw_fa(inp.verification);
                    status_badge(
                        ui,
                        &lang.t(
                            &format!("Ver: {}", inp.verification),
                            &format!("تأیید: {verif_fa_val}"),
                        ),
                        verif_bg,
                    );
                });
            });
        });
}

fn status_sep(ui: &mut egui::Ui, pal: &Palette) {
    ui.label(RichText::new("·").small().color(pal.border));
}

fn vv_status_raw_fa(raw: &str) -> &str {
    match raw {
        "Verified" => "تأییدشده",
        "Validated" => "معتبر",
        "Unproven" => "تأییدنشده",
        "OutOfTolerance" => "خارج از تلرانس",
        "SecondaryLitRange" => "محدوده مرجع ثانویه",
        other => other,
    }
}

fn status_badge(ui: &mut egui::Ui, text: &str, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.0).color(Color32::WHITE));
        });
}
