//! Bounded `Undo / Redo` history stack (`MAX_HISTORY = 32`) for `OkGuiApp` case configuration
//! snapshots (geometry, mesh size, coordinate system, fluid properties, solver settings).

use ok_mesh::CoordinateSystem;

use crate::worker::{BackendChoice, CaseChoice, CustomFluidConfig, PrecondChoice};

/// Maximum number of snapshots preserved in the undo stack.
pub const MAX_HISTORY: usize = 32;

/// Compact snapshot of editable case settings tracked by `Undo / Redo`.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseSnapshot {
    pub case_choice: CaseChoice,
    pub coord_system: CoordinateSystem,
    pub grid_n: usize,
    pub param_val: f64,
    pub use_wall_stretch: bool,
    pub mesh_stretch_beta: f64,
    pub fluid: CustomFluidConfig,
    pub backend_choice: BackendChoice,
    pub precond_choice: PrecondChoice,
    pub max_iterations: usize,
    pub residual_tol_exp: f64,
    pub label: String,
}

/// Bounded undo/redo ring-trimmed history stack.
#[derive(Debug, Clone)]
pub struct UndoStack<T> {
    undo_buf: Vec<T>,
    redo_buf: Vec<T>,
    max_len: usize,
}

impl<T> Default for UndoStack<T> {
    fn default() -> Self {
        Self {
            undo_buf: Vec::new(),
            redo_buf: Vec::new(),
            max_len: MAX_HISTORY,
        }
    }
}

impl<T: Clone + PartialEq> UndoStack<T> {
    /// Construct a new empty stack capped at `max_len` entries (`>= 1`).
    #[must_use]
    pub fn new(max_len: usize) -> Self {
        Self {
            undo_buf: Vec::new(),
            redo_buf: Vec::new(),
            max_len: max_len.max(1),
        }
    }

    /// Record a previous state before applying a new edit (clears the redo branch).
    pub fn push(&mut self, state: T) {
        if self.undo_buf.last() == Some(&state) {
            return;
        }
        if self.undo_buf.len() >= self.max_len {
            let overflow = self.undo_buf.len() + 1 - self.max_len;
            self.undo_buf.drain(0..overflow);
        }
        self.undo_buf.push(state);
        self.redo_buf.clear();
    }

    /// Pop the most recent undo entry, pushing `current` onto the redo stack.
    pub fn undo(&mut self, current: T) -> Option<T> {
        let prev = self.undo_buf.pop()?;
        if self.redo_buf.len() >= self.max_len {
            self.redo_buf.remove(0);
        }
        self.redo_buf.push(current);
        Some(prev)
    }

    /// Pop the most recent redo entry, pushing `current` back onto the undo stack.
    pub fn redo(&mut self, current: T) -> Option<T> {
        let next = self.redo_buf.pop()?;
        if self.undo_buf.len() >= self.max_len {
            self.undo_buf.remove(0);
        }
        self.undo_buf.push(current);
        Some(next)
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_buf.is_empty()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_buf.is_empty()
    }

    #[must_use]
    pub fn undo_len(&self) -> usize {
        self.undo_buf.len()
    }

    #[must_use]
    pub fn redo_len(&self) -> usize {
        self.redo_buf.len()
    }
}

/// Logical Persian labels for undo/redo controls (`fa_bidi` single-pass tested).
#[must_use]
pub fn undo_raw_fa_labels() -> Vec<&'static str> {
    vec!["بازگشت", "تکرار"]
}
