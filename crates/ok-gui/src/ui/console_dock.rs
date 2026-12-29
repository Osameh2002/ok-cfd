//! Bottom 3-tab dock (`Residuals` | `XY & Polar Plots` | `Console`) with a bounded
//! human-readable solver/event console log (zero unbounded memory growth).

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use egui::{CornerRadius, Margin, RichText, Stroke, Vec2};
use ok_io::XyCurve;
use ok_solver::SolveProgress;

use crate::fa_bidi;
use crate::i18n::Lang;
use crate::ui::charts::{draw_charts_panel, BottomChartTab};
use crate::ui::icons::{paint_icon_themed, IconKind};
use crate::ui::theme::Palette;

/// Hard cap on retained console lines so long sessions never grow memory unboundedly.
pub const MAX_CONSOLE_LINES: usize = 400;

/// Active tab in the bottom viewport dock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConsoleDockTab {
    #[default]
    Residuals,
    XyPolar,
    Console,
}

/// Severity tag for one human-readable console line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleLevel {
    Info,
    Param,
    Solver,
    Success,
    Warning,
    Error,
}

impl ConsoleLevel {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Param => "PARAM",
            Self::Solver => "SOLVE",
            Self::Success => "OK",
            Self::Warning => "WARN",
            Self::Error => "ERR",
        }
    }
}

/// One timestamped log entry stored inside [`ConsoleLog`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleEntry {
    pub timestamp: String,
    pub level: ConsoleLevel,
    pub message: String,
}

/// Bounded ring-buffer log displayed inside the `Console` tab.
#[derive(Debug, Clone)]
pub struct ConsoleLog {
    entries: VecDeque<ConsoleEntry>,
    cap: usize,
}

impl Default for ConsoleLog {
    fn default() -> Self {
        let mut log = Self::with_capacity(MAX_CONSOLE_LINES);
        log.push(
            ConsoleLevel::Info,
            "OK CFD ready — select a Quick Start card or Outline node.",
        );
        log
    }
}

impl ConsoleLog {
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    /// Format current UTC wall clock as `HH:MM:SS` without external time crates.
    #[must_use]
    pub fn current_hms() -> String {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
            % 86_400;
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        format!("{h:02}:{m:02}:{s:02}")
    }

    /// Push a line using the current wall-clock `HH:MM:SS` timestamp.
    pub fn push(&mut self, level: ConsoleLevel, message: impl Into<String>) {
        self.push_with_time(Self::current_hms(), level, message);
    }

    /// Push a line with an explicit timestamp (deterministic in unit tests).
    pub fn push_with_time(
        &mut self,
        timestamp: impl Into<String>,
        level: ConsoleLevel,
        message: impl Into<String>,
    ) {
        if self.entries.len() >= self.cap {
            let excess = self.entries.len() + 1 - self.cap;
            for _ in 0..excess {
                self.entries.pop_front();
            }
        }
        self.entries.push_back(ConsoleEntry {
            timestamp: timestamp.into(),
            level,
            message: message.into(),
        });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn entries(&self) -> &VecDeque<ConsoleEntry> {
        &self.entries
    }

    #[must_use]
    pub fn format_plain(&self) -> String {
        self.entries
            .iter()
            .map(|e| format!("[{}] [{}] {}", e.timestamp, e.level.tag(), e.message))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Logical Persian labels rendered inside the Console Dock.
#[must_use]
pub fn console_dock_raw_fa_labels() -> Vec<&'static str> {
    vec!["همگرایی", "نمودارهای XY", "کنسول", "پاک کردن", "کپی"]
}

/// Draw the 3-tab bottom dock (`Residuals` | `XY & Polar Plots` | `Console`).
#[allow(clippy::too_many_arguments)]
pub fn draw_console_dock(
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    lang: Lang,
    pal: &Palette,
    active_tab: &mut ConsoleDockTab,
    history: &[SolveProgress],
    xy_curves: &[XyCurve],
    selected_xy_id: &mut String,
    console: &mut ConsoleLog,
) {
    ui.horizontal_wrapped(|ui| {
        for (tab, icon, en, fa) in [
            (
                ConsoleDockTab::Residuals,
                IconKind::Results,
                "Residuals",
                "همگرایی",
            ),
            (
                ConsoleDockTab::XyPolar,
                IconKind::Sweep,
                "XY & Polar Plots",
                "نمودارهای XY",
            ),
            (
                ConsoleDockTab::Console,
                IconKind::Console,
                "Console",
                "کنسول",
            ),
        ] {
            let is_sel = *active_tab == tab;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                let ic_r = ui
                    .allocate_exact_size(Vec2::splat(14.0), egui::Sense::hover())
                    .0;
                paint_icon_themed(ui.painter(), ic_r, icon, pal, is_sel);
                let lbl = if tab == ConsoleDockTab::Console {
                    format!("{} ({})", lang.t(en, fa), console.len())
                } else {
                    lang.t(en, fa)
                };
                if ui.selectable_label(is_sel, lbl).clicked() {
                    *active_tab = tab;
                }
            });
        }

        if *active_tab == ConsoleDockTab::XyPolar {
            for c in xy_curves {
                if ui.selectable_label(*selected_xy_id == c.id, c.id).clicked() {
                    *selected_xy_id = c.id.to_owned();
                }
            }
        } else if *active_tab == ConsoleDockTab::Console {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(lang.t("Clear", "پاک کردن")).clicked() {
                    console.clear();
                }
                if ui.small_button(lang.t("Copy", "کپی")).clicked() {
                    ctx.copy_text(console.format_plain());
                }
            });
        }
    });

    match *active_tab {
        ConsoleDockTab::Residuals => {
            let mut chart_tab = BottomChartTab::Convergence;
            draw_charts_panel(
                ui,
                lang,
                pal,
                &mut chart_tab,
                history,
                xy_curves,
                selected_xy_id,
            );
        }
        ConsoleDockTab::XyPolar => {
            let mut chart_tab = BottomChartTab::XyPlots;
            draw_charts_panel(
                ui,
                lang,
                pal,
                &mut chart_tab,
                history,
                xy_curves,
                selected_xy_id,
            );
        }
        ConsoleDockTab::Console => {
            let avail_h = ui.available_height().max(110.0);
            egui::Frame::new()
                .fill(pal.plot_bg)
                .stroke(Stroke::new(1.0_f32, pal.border))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("ok_console_scroll")
                        .stick_to_bottom(true)
                        .max_height(avail_h)
                        .show(ui, |ui| {
                            if console.is_empty() {
                                ui.label(
                                    RichText::new(
                                        lang.t("No log entries yet.", "هنوز پیامی ثبت نشده است."),
                                    )
                                    .small()
                                    .color(pal.text_secondary),
                                );
                            }
                            for entry in console.entries() {
                                let tag_col = match entry.level {
                                    ConsoleLevel::Info => pal.accent_text,
                                    ConsoleLevel::Param => pal.accent_cyan,
                                    ConsoleLevel::Solver => pal.warning,
                                    ConsoleLevel::Success => pal.success,
                                    ConsoleLevel::Warning => pal.warning,
                                    ConsoleLevel::Error => pal.danger,
                                };
                                let msg_txt = match lang {
                                    Lang::En => entry.message.clone(),
                                    Lang::Fa => fa_bidi::shape_rtl(&entry.message),
                                };
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    ui.label(
                                        RichText::new(format!("[{}]", entry.timestamp))
                                            .monospace()
                                            .small()
                                            .color(pal.text_secondary),
                                    );
                                    ui.label(
                                        RichText::new(format!("[{}]", entry.level.tag()))
                                            .monospace()
                                            .small()
                                            .strong()
                                            .color(tag_col),
                                    );
                                    ui.label(
                                        RichText::new(msg_txt)
                                            .monospace()
                                            .small()
                                            .color(pal.text_primary),
                                    );
                                });
                            }
                        });
                });
        }
    }
}
