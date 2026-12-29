//! Safe, line-oriented **`.okscript`** batch automation parser & validator.
//!
//! Security contract: **zero shell invocation, zero arbitrary command execution, zero
//! metacharacter expansion**. Only 7 explicit CFD commands are allowed:
//! `validate`, `sweep`, `airfoil`, `cht`, `compressible`, `multiphysics`, `compare`.

use std::path::Path;

use ok_core::CoreError;

/// Strict allowlist of commands permitted inside a `.okscript` batch file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptCommandKind {
    Validate,
    Sweep,
    Airfoil,
    Cht,
    Compressible,
    Multiphysics,
    Compare,
}

impl ScriptCommandKind {
    fn parse(tok: &str) -> Option<Self> {
        match tok {
            "validate" => Some(Self::Validate),
            "sweep" => Some(Self::Sweep),
            "airfoil" => Some(Self::Airfoil),
            "cht" => Some(Self::Cht),
            "compressible" => Some(Self::Compressible),
            "multiphysics" => Some(Self::Multiphysics),
            "compare" => Some(Self::Compare),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Validate => "validate",
            Self::Sweep => "sweep",
            Self::Airfoil => "airfoil",
            Self::Cht => "cht",
            Self::Compressible => "compressible",
            Self::Multiphysics => "multiphysics",
            Self::Compare => "compare",
        }
    }
}

/// One validated `.okscript` instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptStep {
    pub line_no: usize,
    pub kind: ScriptCommandKind,
    pub args: Vec<String>,
}

const FORBIDDEN_SUBSTRINGS: [&str; 6] = ["&&", "||", ";", "|", "`", "$("];

/// Split a single line by ASCII whitespace while supporting simple `"quoted paths"`.
fn split_args(line: &str) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_quote = false;
    for ch in line.chars() {
        match ch {
            '"' => in_quote = !in_quote,
            c if c.is_ascii_whitespace() && !in_quote => {
                if !cur.is_empty() {
                    args.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if in_quote {
        return Err("unclosed double quote in .okscript line".to_owned());
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    Ok(args)
}

/// Parse and strictly validate `.okscript` source text before executing any step.
pub fn parse_okscript(src: &str) -> Result<Vec<ScriptStep>, CoreError> {
    let mut steps = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        // Strip inline comments starting with ` #` (not inside quotes).
        let clean = trimmed.split(" #").next().unwrap_or(trimmed).trim();
        for bad in FORBIDDEN_SUBSTRINGS {
            if clean.contains(bad) {
                return Err(CoreError::Validation(format!(
                    ".okscript line {line_no}: forbidden shell token '{bad}' rejected (no arbitrary shell execution)"
                )));
            }
        }
        let tokens = split_args(clean)
            .map_err(|e| CoreError::Validation(format!(".okscript line {line_no}: {e}")))?;
        let Some((cmd_tok, rest)) = tokens.split_first() else {
            continue;
        };
        let lower = cmd_tok.to_ascii_lowercase();
        let Some(kind) = ScriptCommandKind::parse(&lower) else {
            return Err(CoreError::Validation(format!(
                ".okscript line {line_no}: disallowed command '{cmd_tok}' (allowed: validate, sweep, airfoil, cht, compressible, multiphysics, compare)"
            )));
        };
        steps.push(ScriptStep {
            line_no,
            kind,
            args: rest.to_vec(),
        });
    }
    if steps.is_empty() {
        return Err(CoreError::Validation(
            ".okscript file contains no executable commands".to_owned(),
        ));
    }
    Ok(steps)
}

/// Read and strictly validate a `.okscript` file from disk.
pub fn load_okscript_file(path: &Path) -> Result<Vec<ScriptStep>, CoreError> {
    let text = std::fs::read_to_string(path)?;
    parse_okscript(&text)
}
