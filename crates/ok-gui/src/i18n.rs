//! Bilingual UI dictionary (`EN` and natural engineering `FA`) with **fixed layout**.
//!
//! Layout never mirrors on language switch: sidebar always stays on the left and the GPU
//! contour viewport / residual chart always stay on the right. Only strings change.

use crate::fa_bidi::{shape_rtl, wrap_and_shape_rtl};

/// Active UI language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    En,
    Fa,
}

/// Fixed sidebar side enforced for both English and Persian (no layout mirroring).
pub const FIXED_SIDEBAR_SIDE: &str = "LEFT";

/// Always returns `true` — switching language never flips panel placement.
#[must_use]
pub const fn sidebar_is_left(_lang: Lang) -> bool {
    true
}

impl Lang {
    pub fn toggle(&mut self) {
        *self = match self {
            Self::En => Self::Fa,
            Self::Fa => Self::En,
        };
    }

    /// Translate `(en, fa)` and shape Persian automatically for `egui`.
    #[must_use]
    pub fn t(self, en: &str, fa: &str) -> String {
        match self {
            Self::En => en.to_owned(),
            Self::Fa => shape_rtl(fa),
        }
    }

    /// Translate `(en, fa)`, wrapping Persian logically to `max_chars` **before** RTL shaping.
    #[must_use]
    pub fn t_wrap(self, en: &str, fa: &str, max_chars: usize) -> String {
        match self {
            Self::En => en.to_owned(),
            Self::Fa => wrap_and_shape_rtl(fa, max_chars),
        }
    }

    /// Unshaped English label for solver termination status.
    #[must_use]
    pub fn termination_raw_en(raw: &str) -> &str {
        match raw {
            "NotRun" => "NotRun",
            "Running" => "Running",
            "Converged" => "Converged",
            "Stopped" => "Stopped",
            "MaxIterationsReached" => "MaxIters",
            "NumericalFailure" => "NumericalFailure",
            "Diverged" => "Diverged",
            "MeshLoaded" => "MeshLoaded",
            other => other,
        }
    }

    /// Unshaped logical Persian label for solver termination status (never pre-shaped).
    #[must_use]
    pub fn termination_raw_fa(raw: &str) -> &str {
        match raw {
            "NotRun" => "اجرا نشده",
            "Running" => "در حال اجرا",
            "Converged" => "همگرا شده",
            "Stopped" => "متوقف شده",
            "MaxIterationsReached" => "سقف تکرار",
            "NumericalFailure" => "خطای عددی",
            "Diverged" => "واگرا شده",
            "MeshLoaded" => "مش بارگذاری شد",
            other => other,
        }
    }

    /// Localized label for solver termination status (shapes Persian exactly once).
    #[must_use]
    pub fn termination_label(self, raw: &str) -> String {
        self.t(Self::termination_raw_en(raw), Self::termination_raw_fa(raw))
    }

    /// Localized label for verification / validation status badges.
    #[must_use]
    pub fn vv_status_label(self, raw: &str) -> String {
        match raw {
            "Verified" => self.t("Verified", "تأیید شده"),
            "Unproven" => self.t("Unproven", "اثبات‌نشده"),
            "Validated" => self.t("Validated", "اعتبارسنجی شده"),
            other => other.to_owned(),
        }
    }

    /// Friendly case display name (keeps technical short ID intact for engineers).
    #[must_use]
    pub fn case_label(self, id: &str) -> String {
        match id {
            "poiseuille" => self.t(
                "Channel Flow (Poiseuille 2D)",
                "جریان داخل کانال (Poiseuille 2D)",
            ),
            "pipe_axisym" => self.t(
                "Circular Pipe (Hagen-Poiseuille)",
                "لوله دایره‌ای (Hagen-Poiseuille)",
            ),
            "cavity" => self.t("Lid-Driven Cavity (Cavity)", "حفره درب‌متحرک (Cavity)"),
            "de_vahl_davis" => self.t(
                "Thermal Cavity (De Vahl Davis)",
                "حفره حرارتی (De Vahl Davis)",
            ),
            "bfs" => self.t("Backward-Facing Step (BFS)", "پله پس‌رو (BFS)"),
            "custom" => self.t("Local .json / .msh File", "فایل محلی .json / .msh"),
            other => other.to_owned(),
        }
    }

    /// Common status label for idle state (never leaks raw `"Ready"` in Persian mode).
    #[must_use]
    pub fn ready(self) -> String {
        self.t("Ready", "آماده")
    }
}

#[cfg(test)]
mod tests {
    use super::{sidebar_is_left, Lang, FIXED_SIDEBAR_SIDE};

    #[test]
    fn layout_never_mirrors_between_en_and_fa() {
        assert_eq!(FIXED_SIDEBAR_SIDE, "LEFT");
        assert!(sidebar_is_left(Lang::En));
        assert!(sidebar_is_left(Lang::Fa));
    }

    #[test]
    fn common_labels_are_localized_in_persian() {
        let ready_fa = Lang::Fa.ready();
        assert_ne!(ready_fa, "Ready");
        assert!(ready_fa.chars().any(|c| (c as u32) >= 0x0600));

        let term_fa = Lang::Fa.termination_label("Converged");
        assert_ne!(term_fa, "Converged");
        assert!(term_fa.chars().any(|c| (c as u32) >= 0x0600));

        let notrun_fa = Lang::Fa.termination_label("NotRun");
        assert_ne!(notrun_fa, "NotRun");

        let dvd_fa = Lang::Fa.case_label("de_vahl_davis");
        assert!(dvd_fa.contains("De Vahl Davis"));
        assert!(!dvd_fa.contains("دو وال"));
    }
}
