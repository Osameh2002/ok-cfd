//! Clean-Room Scientific Colormaps (`Turbo`, `Viridis`, `Plasma`, `Coolwarm`)
//! plus sequential mesh-quality palette and manual min/max clamping.

use egui::Color32;

/// Publication-grade scientific color maps for scalar contour rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColormapKind {
    #[default]
    Turbo,
    Viridis,
    Plasma,
    Coolwarm,
}

impl ColormapKind {
    pub const ALL: [Self; 4] = [Self::Turbo, Self::Viridis, Self::Plasma, Self::Coolwarm];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turbo => "turbo",
            Self::Viridis => "viridis",
            Self::Plasma => "plasma",
            Self::Coolwarm => "coolwarm",
        }
    }

    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Turbo => "Turbo",
            Self::Viridis => "Viridis",
            Self::Plasma => "Plasma",
            Self::Coolwarm => "Coolwarm (Diverging)",
        }
    }

    #[must_use]
    pub const fn label_fa(self) -> &'static str {
        match self {
            Self::Turbo => "توربو (Turbo)",
            Self::Viridis => "ویریدیس (Viridis)",
            Self::Plasma => "پلاسما (Plasma)",
            Self::Coolwarm => "سرد-گرم (Coolwarm)",
        }
    }

    /// Sample RGBA color `[r, g, b, 255]` for normalized `t in [0, 1]`.
    #[must_use]
    pub fn sample_rgba(self, t: f64) -> [u8; 4] {
        let stops: &[(f64, u8, u8, u8)] = match self {
            Self::Turbo => &TURBO_STOPS,
            Self::Viridis => &VIRIDIS_STOPS,
            Self::Plasma => &PLASMA_STOPS,
            Self::Coolwarm => &COOLWARM_STOPS,
        };
        sample_stops(stops, t)
    }

    #[must_use]
    pub fn sample_color32(self, t: f64) -> Color32 {
        let [r, g, b, a] = self.sample_rgba(t);
        Color32::from_rgba_unmultiplied(r, g, b, a)
    }
}

const TURBO_STOPS: [(f64, u8, u8, u8); 9] = [
    (0.000, 48, 18, 59),
    (0.125, 68, 84, 196),
    (0.250, 42, 157, 244),
    (0.375, 27, 212, 198),
    (0.500, 98, 244, 114),
    (0.625, 196, 236, 52),
    (0.750, 253, 181, 36),
    (0.875, 238, 88, 20),
    (1.000, 122, 4, 3),
];

const VIRIDIS_STOPS: [(f64, u8, u8, u8); 9] = [
    (0.000, 68, 1, 84),
    (0.125, 72, 36, 117),
    (0.250, 65, 68, 135),
    (0.375, 53, 95, 141),
    (0.500, 42, 120, 142),
    (0.625, 33, 145, 140),
    (0.750, 68, 191, 112),
    (0.875, 165, 219, 54),
    (1.000, 253, 231, 37),
];

const PLASMA_STOPS: [(f64, u8, u8, u8); 9] = [
    (0.000, 13, 8, 135),
    (0.125, 70, 3, 159),
    (0.250, 114, 1, 168),
    (0.375, 156, 23, 158),
    (0.500, 189, 55, 134),
    (0.625, 216, 87, 107),
    (0.750, 237, 121, 83),
    (0.875, 251, 159, 58),
    (1.000, 240, 249, 33),
];

// Kenneth Moreland (2009) diverging Coolwarm palette — ideal for Cp, vorticity, and delta-T.
const COOLWARM_STOPS: [(f64, u8, u8, u8); 9] = [
    (0.000, 59, 76, 192),
    (0.125, 98, 130, 234),
    (0.250, 141, 176, 254),
    (0.375, 184, 208, 249),
    (0.500, 221, 221, 221),
    (0.625, 245, 196, 173),
    (0.750, 244, 154, 123),
    (0.875, 222, 96, 77),
    (1.000, 180, 4, 38),
];

fn sample_stops(stops: &[(f64, u8, u8, u8)], t: f64) -> [u8; 4] {
    let x = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    for w in stops.windows(2) {
        if x >= w[0].0 && x <= w[1].0 {
            let f = (x - w[0].0) / (w[1].0 - w[0].0).max(1e-12);
            let r = w[0].1 as f64 + f * (w[1].1 as f64 - w[0].1 as f64);
            let g = w[0].2 as f64 + f * (w[1].2 as f64 - w[0].2 as f64);
            let b = w[0].3 as f64 + f * (w[1].3 as f64 - w[0].3 as f64);
            return [r.round() as u8, g.round() as u8, b.round() as u8, 255];
        }
    }
    let last = stops[stops.len() - 1];
    [last.1, last.2, last.3, 255]
}

/// Optional manual scalar range lock (`None` = auto min/max from active field).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ScalarRangeLock {
    pub enabled: bool,
    pub min_val: f64,
    pub max_val: f64,
}

impl ScalarRangeLock {
    #[must_use]
    pub fn resolve(self, auto_min: f64, auto_max: f64) -> (f64, f64) {
        if self.enabled
            && self.min_val.is_finite()
            && self.max_val.is_finite()
            && self.max_val > self.min_val + 1e-15
        {
            (self.min_val, self.max_val)
        } else {
            (auto_min, auto_max)
        }
    }
}
