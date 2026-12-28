//! Bilingual UI dictionary (`EN/LTR` and `FA/RTL`).

use crate::fa_bidi::shape_rtl;

/// Active UI language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    En,
    Fa,
}

impl Lang {
    #[must_use]
    pub const fn is_rtl(self) -> bool {
        matches!(self, Self::Fa)
    }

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
}
