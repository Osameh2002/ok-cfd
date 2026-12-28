//! Offline engineering materials database (standard SI textbook reference values from
//! *Incropera & DeWitt* / *Çengel & Ghajar* — honestly labeled `SecondaryReference`).

/// Reference provenance tag for textbook material tables.
pub const MATERIAL_SOURCE_STATUS: &str = "SecondaryReference";

/// Engineering fluid properties at a stated reference temperature (SI units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluidMaterial {
    pub id: &'static str,
    pub name_en: &'static str,
    pub name_fa: &'static str,
    pub ref_temp_c: f64,
    pub valid_range_c: &'static str,
    pub rho: f64,
    pub mu: f64,
    pub cp: f64,
    pub k: f64,
    pub source_note: &'static str,
}

impl FluidMaterial {
    /// Kinematic viscosity `nu = mu / rho` [m²/s].
    #[must_use]
    pub fn nu(&self) -> f64 {
        self.mu / self.rho
    }

    /// Thermal diffusivity `alpha = k / (rho * cp)` [m²/s].
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.k / (self.rho * self.cp)
    }

    /// Prandtl number `Pr = mu * cp / k` [-].
    #[must_use]
    pub fn prandtl(&self) -> f64 {
        self.mu * self.cp / self.k
    }
}

/// Engineering solid properties at a stated reference temperature (SI units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolidMaterial {
    pub id: &'static str,
    pub name_en: &'static str,
    pub name_fa: &'static str,
    pub ref_temp_c: f64,
    pub rho: f64,
    pub cp: f64,
    pub k: f64,
    pub source_note: &'static str,
}

impl SolidMaterial {
    /// Thermal diffusivity `alpha = k / (rho * cp)` [m²/s].
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.k / (self.rho * self.cp)
    }
}

/// 6 standard engineering fluids (`SecondaryReference`, *Incropera / Çengel*).
pub const FLUID_MATERIALS: [FluidMaterial; 6] = [
    FluidMaterial {
        id: "water_20c",
        name_en: "Liquid Water (20°C)",
        name_fa: "آب مایع (20°C)",
        ref_temp_c: 20.0,
        valid_range_c: "5..60°C (1 atm)",
        rho: 998.2,
        mu: 1.002e-3,
        cp: 4182.0,
        k: 0.598,
        source_note: "SecondaryReference: Incropera Table A.6 (293 K)",
    },
    FluidMaterial {
        id: "air_300k",
        name_en: "Dry Air (300 K, 1 atm)",
        name_fa: "هوای خشک (300 K)",
        ref_temp_c: 26.85,
        valid_range_c: "0..60°C (1 atm)",
        rho: 1.177,
        mu: 1.846e-5,
        cp: 1005.0,
        k: 0.0262,
        source_note: "SecondaryReference: Incropera Table A.4 (300 K)",
    },
    FluidMaterial {
        id: "air_100c",
        name_en: "Dry Air (100°C, 1 atm)",
        name_fa: "هوای خشک (100°C)",
        ref_temp_c: 100.0,
        valid_range_c: "60..150°C (1 atm)",
        rho: 0.946,
        mu: 2.181e-5,
        cp: 1009.0,
        k: 0.0314,
        source_note: "SecondaryReference: Incropera Table A.4 (373 K)",
    },
    FluidMaterial {
        id: "engine_oil_40c",
        name_en: "Engine Oil (40°C)",
        name_fa: "روغن موتور (40°C)",
        ref_temp_c: 40.0,
        valid_range_c: "20..70°C",
        rho: 876.0,
        mu: 0.2177,
        cp: 1964.0,
        k: 0.144,
        source_note: "SecondaryReference: Incropera Table A.5 (313 K)",
    },
    FluidMaterial {
        id: "ethylene_glycol_20c",
        name_en: "Ethylene Glycol (20°C)",
        name_fa: "اتیلن گلیکول (20°C)",
        ref_temp_c: 20.0,
        valid_range_c: "0..60°C",
        rho: 1114.0,
        mu: 0.0157,
        cp: 2386.0,
        k: 0.252,
        source_note: "SecondaryReference: Incropera Table A.5 (293 K)",
    },
    FluidMaterial {
        id: "water_glycol_50_50_20c",
        name_en: "Water-Glycol 50/50 (20°C)",
        name_fa: "آب-گلیکول 50/50 (20°C)",
        ref_temp_c: 20.0,
        valid_range_c: "-20..60°C",
        rho: 1075.0,
        mu: 0.0041,
        cp: 3285.0,
        k: 0.415,
        source_note: "SecondaryReference: Çengel / ASHRAE 50% mass glycol",
    },
];

/// 6 standard engineering solids (`SecondaryReference`, *Incropera / Çengel*).
pub const SOLID_MATERIALS: [SolidMaterial; 6] = [
    SolidMaterial {
        id: "aluminum_6061",
        name_en: "Aluminum 6061",
        name_fa: "آلومینیوم 6061",
        ref_temp_c: 25.0,
        rho: 2700.0,
        cp: 896.0,
        k: 167.0,
        source_note: "SecondaryReference: Incropera Table A.1 (300 K)",
    },
    SolidMaterial {
        id: "copper_pure",
        name_en: "Copper (Pure)",
        name_fa: "مس خالص",
        ref_temp_c: 25.0,
        rho: 8960.0,
        cp: 385.0,
        k: 401.0,
        source_note: "SecondaryReference: Incropera Table A.1 (300 K)",
    },
    SolidMaterial {
        id: "carbon_steel",
        name_en: "Carbon Steel",
        name_fa: "فولاد کربنی",
        ref_temp_c: 25.0,
        rho: 7850.0,
        cp: 434.0,
        k: 52.0,
        source_note: "SecondaryReference: Incropera Table A.1 (300 K)",
    },
    SolidMaterial {
        id: "stainless_304",
        name_en: "Stainless Steel 304",
        name_fa: "فولاد ضدزنگ 304",
        ref_temp_c: 25.0,
        rho: 8000.0,
        cp: 500.0,
        k: 15.0,
        source_note: "SecondaryReference: Incropera Table A.1 (300 K)",
    },
    SolidMaterial {
        id: "glass_soda_lime",
        name_en: "Glass (Soda-Lime)",
        name_fa: "شیشه سودا-لایم",
        ref_temp_c: 25.0,
        rho: 2500.0,
        cp: 840.0,
        k: 1.05,
        source_note: "SecondaryReference: Çengel Appendix Table A-5",
    },
    SolidMaterial {
        id: "polyurethane_foam",
        name_en: "Polyurethane Foam",
        name_fa: "فوم پلی‌یورتان",
        ref_temp_c: 25.0,
        rho: 40.0,
        cp: 1400.0,
        k: 0.026,
        source_note: "SecondaryReference: Incropera Table A.3 (300 K)",
    },
];

/// Look up an engineering fluid by exact ID (case-insensitive).
#[must_use]
pub fn find_fluid_material(id: &str) -> Option<&'static FluidMaterial> {
    let key = id.trim().to_ascii_lowercase();
    FLUID_MATERIALS.iter().find(|m| m.id == key)
}

/// Look up an engineering solid by exact ID (case-insensitive).
#[must_use]
pub fn find_solid_material(id: &str) -> Option<&'static SolidMaterial> {
    let key = id.trim().to_ascii_lowercase();
    SOLID_MATERIALS.iter().find(|m| m.id == key)
}
