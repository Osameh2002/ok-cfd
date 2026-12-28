//! Contiguous SoA field storage and O(1) patch-indexed boundary condition definitions.

/// Cell-centered `f64` scalar field.
#[derive(Debug, Clone)]
pub struct ScalarField {
    /// Contiguous cell values (`len == n_cells`).
    pub values: Vec<f64>,
}

impl ScalarField {
    /// Allocate a scalar field initialized uniformly to `init`.
    #[must_use]
    pub fn new(n_cells: usize, init: f64) -> Self {
        Self {
            values: vec![init; n_cells],
        }
    }
}

/// Cell-centered `f64` 3-component SoA vector field.
#[derive(Debug, Clone)]
pub struct VectorField {
    /// X velocity component (`len == n_cells`).
    pub x: Vec<f64>,
    /// Y velocity component (`len == n_cells`).
    pub y: Vec<f64>,
    /// Z velocity component (`len == n_cells`).
    pub z: Vec<f64>,
}

impl VectorField {
    /// Allocate a vector field initialized uniformly to `[u, v, w]`.
    #[must_use]
    pub fn new(n_cells: usize, init: [f64; 3]) -> Self {
        Self {
            x: vec![init[0]; n_cells],
            y: vec![init[1]; n_cells],
            z: vec![init[2]; n_cells],
        }
    }
}

/// Velocity boundary condition attached to a mesh patch index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VelocityBc {
    /// Fixed velocity vector `[u, v, w]` (`VelocityInlet`, `NoSlipWall`, `MovingWall`).
    Fixed([f64; 3]),
    /// Zero normal gradient (`PressureOutlet`).
    ZeroGradient,
    /// Zero normal velocity and zero tangential shear (`Symmetry`, `front_and_back`).
    Symmetry,
}

/// Pressure / pressure-correction boundary condition attached to a mesh patch index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PressureBc {
    /// Zero normal gradient (`inlet`, walls, `symmetry`).
    ZeroGradient,
    /// Prescribed gauge pressure value in `Pa` (`PressureOutlet`).
    FixedValue(f64),
}

/// Thermal boundary condition attached to a mesh patch index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalBc {
    /// Prescribed wall or inlet temperature in `K`.
    FixedTemperature(f64),
    /// Zero normal heat flux (`AdiabaticWall`, outlet, symmetry).
    Adiabatic,
    /// Prescribed inward heat flux in `W/m^2`.
    FixedHeatFlux(f64),
}

/// Complete patch-indexed boundary condition bundle (parallel to `mesh.patches`).
#[derive(Debug, Clone)]
pub struct BoundarySet {
    /// Velocity BC per patch index.
    pub velocity: Vec<VelocityBc>,
    /// Pressure BC per patch index.
    pub pressure: Vec<PressureBc>,
    /// Thermal BC per patch index (optional when energy equation is disabled).
    pub thermal: Vec<ThermalBc>,
}

impl BoundarySet {
    /// Return `true` if at least one patch fixes pressure (e.g. `PressureOutlet`).
    #[must_use]
    pub fn has_fixed_pressure(&self) -> bool {
        self.pressure
            .iter()
            .any(|bc| matches!(bc, PressureBc::FixedValue(_)))
    }
}
