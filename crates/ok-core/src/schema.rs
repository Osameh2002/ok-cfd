//! Strict SI-unit CFD case specification schema.
//!
//! Every struct and tagged enum uses `#[serde(deny_unknown_fields)]` so misspelled or
//! unsupported keys are rejected deterministically.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Supported Phase 0 `CaseSpec` schema version.
pub const SCHEMA_VERSION: &str = "1.0";

/// Flow physics regime selected for a simulation case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlowRegime {
    /// Steady or transient laminar incompressible flow.
    LaminarIncompressible,
    /// Natural/mixed convection using the Boussinesq approximation.
    ThermalBoussinesq,
    /// RANS turbulence using Menter's (2003) `k-omega` SST model.
    TurbulentKOmegaSst,
}

/// Fluid thermophysical properties in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidProperties {
    /// Density $\rho$ (`kg/m^3`), must be finite and `> 0`.
    pub density_kg_m3: f64,
    /// Dynamic viscosity $\mu$ (`Pa·s`), must be finite and `> 0`.
    pub dynamic_viscosity_pa_s: f64,
    /// Specific heat capacity at constant pressure $c_p$ (`J/(kg·K)`), must be finite and `> 0`.
    pub specific_heat_j_kg_k: f64,
    /// Thermal conductivity $k$ (`W/(m·K)`), must be finite and `> 0`.
    pub thermal_conductivity_w_m_k: f64,
}

impl FluidProperties {
    /// Validate that all thermophysical properties are finite and strictly positive.
    pub fn validate(&self) -> Result<(), CoreError> {
        check_positive_finite("fluid.density_kg_m3", self.density_kg_m3)?;
        check_positive_finite("fluid.dynamic_viscosity_pa_s", self.dynamic_viscosity_pa_s)?;
        check_positive_finite("fluid.specific_heat_j_kg_k", self.specific_heat_j_kg_k)?;
        check_positive_finite(
            "fluid.thermal_conductivity_w_m_k",
            self.thermal_conductivity_w_m_k,
        )?;
        Ok(())
    }
}

/// Boundary condition type tagged by `type` in JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum BoundaryKind {
    /// Prescribed inlet velocity vector in `m/s` and optional inlet temperature in `K`.
    VelocityInlet {
        /// Inlet velocity vector `[u, v, w]` in `m/s`.
        velocity_m_s: [f64; 3],
        /// Optional static temperature in Kelvin (`> 0` if set).
        #[serde(default)]
        temperature_k: Option<f64>,
    },
    /// Prescribed outlet gauge pressure in `Pa` and optional backflow temperature in `K`.
    PressureOutlet {
        /// Gauge pressure in `Pa`.
        gauge_pressure_pa: f64,
        /// Optional backflow temperature in Kelvin (`> 0` if set).
        #[serde(default)]
        temperature_k: Option<f64>,
    },
    /// Stationary or moving no-slip solid wall with optional thermal condition.
    NoSlipWall {
        /// Optional prescribed tangential wall velocity `[u, v, w]` in `m/s` (defaults to zero).
        #[serde(default)]
        velocity_m_s: Option<[f64; 3]>,
        /// Optional prescribed wall temperature in Kelvin (`> 0` if set).
        #[serde(default)]
        temperature_k: Option<f64>,
        /// Optional prescribed inward heat flux in `W/m^2`.
        #[serde(default)]
        heat_flux_w_m2: Option<f64>,
    },
    /// Zero-flux symmetry plane.
    Symmetry,
}

/// Named mesh boundary patch paired with its physical condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundaryConditionSpec {
    /// Non-empty unique patch name matching the mesh definition.
    pub patch_name: String,
    /// Physical boundary condition applied to `patch_name`.
    pub kind: BoundaryKind,
}

impl BoundaryConditionSpec {
    /// Validate patch naming and SI bounds of the boundary condition values.
    pub fn validate(&self, index: usize) -> Result<(), CoreError> {
        if self.patch_name.trim().is_empty() {
            return Err(CoreError::Validation(format!(
                "boundaries[{index}].patch_name must not be empty"
            )));
        }
        match &self.kind {
            BoundaryKind::VelocityInlet {
                velocity_m_s,
                temperature_k,
            } => {
                for (comp, value) in velocity_m_s.iter().enumerate() {
                    check_finite(
                        &format!("boundaries[{index}].kind.velocity_m_s[{comp}]"),
                        *value,
                    )?;
                }
                if let Some(temp) = temperature_k {
                    check_positive_finite(
                        &format!("boundaries[{index}].kind.temperature_k"),
                        *temp,
                    )?;
                }
            }
            BoundaryKind::PressureOutlet {
                gauge_pressure_pa,
                temperature_k,
            } => {
                check_finite(
                    &format!("boundaries[{index}].kind.gauge_pressure_pa"),
                    *gauge_pressure_pa,
                )?;
                if let Some(temp) = temperature_k {
                    check_positive_finite(
                        &format!("boundaries[{index}].kind.temperature_k"),
                        *temp,
                    )?;
                }
            }
            BoundaryKind::NoSlipWall {
                velocity_m_s,
                temperature_k,
                heat_flux_w_m2,
            } => {
                if let Some(vel) = velocity_m_s {
                    for (comp, value) in vel.iter().enumerate() {
                        check_finite(
                            &format!("boundaries[{index}].kind.velocity_m_s[{comp}]"),
                            *value,
                        )?;
                    }
                }
                if temperature_k.is_some() && heat_flux_w_m2.is_some() {
                    return Err(CoreError::Validation(format!(
                        "boundaries[{index}] NoSlipWall cannot specify both temperature_k and heat_flux_w_m2"
                    )));
                }
                if let Some(temp) = temperature_k {
                    check_positive_finite(
                        &format!("boundaries[{index}].kind.temperature_k"),
                        *temp,
                    )?;
                }
                if let Some(flux) = heat_flux_w_m2 {
                    check_finite(&format!("boundaries[{index}].kind.heat_flux_w_m2"), *flux)?;
                }
            }
            BoundaryKind::Symmetry => {}
        }
        Ok(())
    }
}

/// Numerical iteration and under-relaxation controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverConfig {
    /// Maximum outer iterations (`>= 1`).
    pub max_iterations: u64,
    /// Residual convergence tolerance in `(0, 1)`.
    pub residual_tolerance: f64,
    /// Momentum under-relaxation factor in `(0, 1]`.
    pub velocity_urf: f64,
    /// Pressure correction under-relaxation factor in `(0, 1]`.
    pub pressure_urf: f64,
    /// Optional energy under-relaxation factor in `(0, 1]`.
    #[serde(default)]
    pub energy_urf: Option<f64>,
    /// Optional turbulence (`k`/`omega`) under-relaxation factor in `(0, 1]`.
    #[serde(default)]
    pub turbulence_urf: Option<f64>,
    /// Optional gravity vector `[gx, gy, gz]` in `m/s^2` for Boussinesq buoyancy.
    #[serde(default)]
    pub gravity_m_s2: Option<[f64; 3]>,
    /// Optional thermal expansion coefficient `beta` (`1/K`) for Boussinesq buoyancy.
    #[serde(default)]
    pub thermal_expansion_1_k: Option<f64>,
    /// Optional reference temperature `T_ref` (`K`) for Boussinesq buoyancy.
    #[serde(default)]
    pub reference_temperature_k: Option<f64>,
}

impl SolverConfig {
    /// Validate iteration count, tolerance, and all under-relaxation factors.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.max_iterations == 0 {
            return Err(CoreError::Validation(
                "solver.max_iterations must be at least 1".to_owned(),
            ));
        }
        check_finite("solver.residual_tolerance", self.residual_tolerance)?;
        if self.residual_tolerance <= 0.0 || self.residual_tolerance >= 1.0 {
            return Err(CoreError::Validation(
                "solver.residual_tolerance must be strictly inside (0, 1)".to_owned(),
            ));
        }
        check_urf("solver.velocity_urf", self.velocity_urf)?;
        check_urf("solver.pressure_urf", self.pressure_urf)?;
        if let Some(urf) = self.energy_urf {
            check_urf("solver.energy_urf", urf)?;
        }
        if let Some(urf) = self.turbulence_urf {
            check_urf("solver.turbulence_urf", urf)?;
        }
        if let Some(g) = self.gravity_m_s2 {
            for (comp, value) in g.iter().enumerate() {
                check_finite(&format!("solver.gravity_m_s2[{comp}]"), *value)?;
            }
        }
        if let Some(beta) = self.thermal_expansion_1_k {
            check_positive_finite("solver.thermal_expansion_1_k", beta)?;
        }
        if let Some(t_ref) = self.reference_temperature_k {
            check_positive_finite("solver.reference_temperature_k", t_ref)?;
        }
        Ok(())
    }
}

/// Top-level validated CFD case specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseSpec {
    /// Schema contract version (must equal [`SCHEMA_VERSION`]).
    pub schema_version: String,
    /// Human-readable unique case identifier.
    pub case_name: String,
    /// Physics regime to simulate.
    pub flow_regime: FlowRegime,
    /// Thermophysical fluid properties in SI units.
    pub fluid: FluidProperties,
    /// Relative or absolute path to the mesh file (not loaded in Phase 0).
    pub mesh_path: String,
    /// Non-empty list of unique boundary condition patches.
    pub boundaries: Vec<BoundaryConditionSpec>,
    /// Iteration tolerances and under-relaxation factors.
    pub solver: SolverConfig,
}

impl CaseSpec {
    /// Parse a JSON string strictly and validate all SI and numerical invariants.
    pub fn from_json_str(json: &str) -> Result<Self, CoreError> {
        let spec: Self = serde_json::from_str(json)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Read a case file once, returning both the validated [`CaseSpec`] and the exact raw bytes
    /// (suitable for deterministic `SHA256` hashing).
    pub fn from_json_file(path: &Path) -> Result<(Self, Vec<u8>), CoreError> {
        let raw_bytes = fs::read(path)?;
        let spec: Self = serde_json::from_slice(&raw_bytes)?;
        spec.validate()?;
        Ok((spec, raw_bytes))
    }

    /// Validate all invariants on an in-memory [`CaseSpec`].
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(CoreError::Validation(format!(
                "unsupported schema_version '{}' (expected '{SCHEMA_VERSION}')",
                self.schema_version
            )));
        }
        if self.case_name.trim().is_empty() {
            return Err(CoreError::Validation(
                "case_name must not be empty".to_owned(),
            ));
        }
        if self.mesh_path.trim().is_empty() {
            return Err(CoreError::Validation(
                "mesh_path must not be empty".to_owned(),
            ));
        }
        self.fluid.validate()?;
        if self.boundaries.is_empty() {
            return Err(CoreError::Validation(
                "boundaries must contain at least one patch".to_owned(),
            ));
        }
        let mut seen_patches = HashSet::with_capacity(self.boundaries.len());
        for (idx, bc) in self.boundaries.iter().enumerate() {
            bc.validate(idx)?;
            if !seen_patches.insert(bc.patch_name.as_str()) {
                return Err(CoreError::Validation(format!(
                    "duplicate boundary patch name '{}'",
                    bc.patch_name
                )));
            }
        }
        self.solver.validate()?;
        Ok(())
    }
}

fn check_finite(field: &str, value: f64) -> Result<(), CoreError> {
    if !value.is_finite() {
        return Err(CoreError::Validation(format!(
            "{field} must be finite (got {value})"
        )));
    }
    Ok(())
}

fn check_positive_finite(field: &str, value: f64) -> Result<(), CoreError> {
    check_finite(field, value)?;
    if value <= 0.0 {
        return Err(CoreError::Validation(format!(
            "{field} must be strictly positive (got {value})"
        )));
    }
    Ok(())
}

fn check_urf(field: &str, value: f64) -> Result<(), CoreError> {
    check_finite(field, value)?;
    if value <= 0.0 || value > 1.0 {
        return Err(CoreError::Validation(format!(
            "{field} must lie in (0, 1] (got {value})"
        )));
    }
    Ok(())
}
