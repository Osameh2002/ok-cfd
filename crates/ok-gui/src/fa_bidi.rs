//! Clean-Room Persian/Arabic Presentation Forms-B reshaper & lightweight RTL BiDi orderer.
//!
//! `egui` renders glyphs left-to-right without HarfBuzz shaping. This zero-dependency helper
//! joins Persian/Arabic letters into contextual Presentation Forms-B codepoints (including
//! `لا/لآ/لأ/لإ` ligatures) and reorders mixed RTL/LTR runs so Persian UI text renders cleanly
//! and legibly with runtime system fonts (`Tahoma` / `Arial` / `Segoe UI`).

/// Contextual Unicode Arabic Presentation Forms-B glyphs `[isolated, final, initial, medial]`.
/// `None` for initial/medial means the letter is right-joining only (does not connect forward).
fn forms(c: char) -> Option<[char; 4]> {
    match c {
        'آ' => Some(['\u{FE81}', '\u{FE82}', '\u{FE81}', '\u{FE82}']),
        'أ' => Some(['\u{FE83}', '\u{FE84}', '\u{FE83}', '\u{FE84}']),
        'ؤ' => Some(['\u{FE85}', '\u{FE86}', '\u{FE85}', '\u{FE86}']),
        'إ' => Some(['\u{FE87}', '\u{FE88}', '\u{FE87}', '\u{FE88}']),
        'ئ' => Some(['\u{FE89}', '\u{FE8A}', '\u{FE8B}', '\u{FE8C}']),
        'ا' => Some(['\u{FE8D}', '\u{FE8E}', '\u{FE8D}', '\u{FE8E}']),
        'ب' => Some(['\u{FE8F}', '\u{FE90}', '\u{FE91}', '\u{FE92}']),
        'ة' => Some(['\u{FE93}', '\u{FE94}', '\u{FE93}', '\u{FE94}']),
        'ت' => Some(['\u{FE95}', '\u{FE96}', '\u{FE97}', '\u{FE98}']),
        'ث' => Some(['\u{FE99}', '\u{FE9A}', '\u{FE9B}', '\u{FE9C}']),
        'ج' => Some(['\u{FE9D}', '\u{FE9E}', '\u{FE9F}', '\u{FEA0}']),
        'ح' => Some(['\u{FEA1}', '\u{FEA2}', '\u{FEA3}', '\u{FEA4}']),
        'خ' => Some(['\u{FEA5}', '\u{FEA6}', '\u{FEA7}', '\u{FEA8}']),
        'د' => Some(['\u{FEA9}', '\u{FEAA}', '\u{FEA9}', '\u{FEAA}']),
        'ذ' => Some(['\u{FEAB}', '\u{FEAC}', '\u{FEAB}', '\u{FEAC}']),
        'ر' => Some(['\u{FEAD}', '\u{FEAE}', '\u{FEAD}', '\u{FEAE}']),
        'ز' => Some(['\u{FEAF}', '\u{FEB0}', '\u{FEAF}', '\u{FEB0}']),
        'س' => Some(['\u{FEB1}', '\u{FEB2}', '\u{FEB3}', '\u{FEB4}']),
        'ش' => Some(['\u{FEB5}', '\u{FEB6}', '\u{FEB7}', '\u{FEB8}']),
        'ص' => Some(['\u{FEB9}', '\u{FEBA}', '\u{FEBB}', '\u{FEBC}']),
        'ض' => Some(['\u{FEBD}', '\u{FEBE}', '\u{FEBF}', '\u{FEC0}']),
        'ط' => Some(['\u{FEC1}', '\u{FEC2}', '\u{FEC3}', '\u{FEC4}']),
        'ظ' => Some(['\u{FEC5}', '\u{FEC6}', '\u{FEC7}', '\u{FEC8}']),
        'ع' => Some(['\u{FEC9}', '\u{FECA}', '\u{FECB}', '\u{FECC}']),
        'غ' => Some(['\u{FECD}', '\u{FECE}', '\u{FECF}', '\u{FED0}']),
        'ف' => Some(['\u{FED1}', '\u{FED2}', '\u{FED3}', '\u{FED4}']),
        'ق' => Some(['\u{FED5}', '\u{FED6}', '\u{FED7}', '\u{FED8}']),
        'ك' => Some(['\u{FED9}', '\u{FEDA}', '\u{FEDB}', '\u{FEDC}']),
        'ل' => Some(['\u{FEDD}', '\u{FEDE}', '\u{FEDF}', '\u{FEE0}']),
        'م' => Some(['\u{FEE1}', '\u{FEE2}', '\u{FEE3}', '\u{FEE4}']),
        'ن' => Some(['\u{FEE5}', '\u{FEE6}', '\u{FEE7}', '\u{FEE8}']),
        'ه' => Some(['\u{FEE9}', '\u{FEEA}', '\u{FEEB}', '\u{FEEC}']),
        'و' => Some(['\u{FEED}', '\u{FEEE}', '\u{FEED}', '\u{FEEE}']),
        'ي' => Some(['\u{FEF1}', '\u{FEF2}', '\u{FEF3}', '\u{FEF4}']),
        // Persian-specific letters
        'پ' => Some(['\u{FB56}', '\u{FB57}', '\u{FB58}', '\u{FB59}']),
        'چ' => Some(['\u{FB7A}', '\u{FB7B}', '\u{FB7C}', '\u{FB7D}']),
        'ژ' => Some(['\u{FB8A}', '\u{FB8B}', '\u{FB8A}', '\u{FB8B}']),
        'ک' => Some(['\u{FB8E}', '\u{FB8F}', '\u{FB90}', '\u{FB91}']),
        'گ' => Some(['\u{FB92}', '\u{FB93}', '\u{FB94}', '\u{FB95}']),
        'ی' => Some(['\u{FBFC}', '\u{FBFD}', '\u{FBFE}', '\u{FBFF}']),
        _ => None,
    }
}

fn joins_left(c: char) -> bool {
    matches!(
        c,
        'ب' | 'پ'
            | 'ت'
            | 'ث'
            | 'ج'
            | 'چ'
            | 'ح'
            | 'خ'
            | 'س'
            | 'ش'
            | 'ص'
            | 'ض'
            | 'ط'
            | 'ظ'
            | 'ع'
            | 'غ'
            | 'ف'
            | 'ق'
            | 'ک'
            | 'ك'
            | 'گ'
            | 'ل'
            | 'م'
            | 'ن'
            | 'ه'
            | 'ی'
            | 'ي'
            | 'ئ'
    )
}

fn lam_alef_ligature(alef: char, join_prev: bool) -> Option<char> {
    let pair = match alef {
        'آ' => ('\u{FEF5}', '\u{FEF6}'),
        'أ' => ('\u{FEF7}', '\u{FEF8}'),
        'إ' => ('\u{FEF9}', '\u{FEFA}'),
        'ا' => ('\u{FEFB}', '\u{FEFC}'),
        _ => return None,
    };
    Some(if join_prev { pair.1 } else { pair.0 })
}

fn is_rtl_letter(c: char) -> bool {
    let cp = c as u32;
    (0x0600..=0x06FF).contains(&cp)
        || (0xFB50..=0xFDFF).contains(&cp)
        || (0xFE70..=0xFEFF).contains(&cp)
}

fn is_ltr_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+' | '/' | '|' | ':' | '%')
}

fn mirror_bracket(c: char) -> char {
    match c {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        _ => c,
    }
}

/// Shape Persian letters into contextual Presentation Forms-B and reorder lines RTL
/// while keeping embedded ASCII numbers, identifiers, and units readable LTR.
#[must_use]
pub fn shape_rtl(input: &str) -> String {
    input
        .lines()
        .map(shape_rtl_line)
        .collect::<Vec<_>>()
        .join("\n")
}

fn shape_rtl_line(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    if !chars.iter().any(|&c| is_rtl_letter(c)) {
        return line.to_owned();
    }

    // Step 1: Contextual shaping into Presentation Forms-B.
    let mut shaped: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let prev_joins = i > 0 && joins_left(chars[i - 1]);
        if c == 'ل' && i + 1 < chars.len() {
            if let Some(lig) = lam_alef_ligature(chars[i + 1], prev_joins) {
                shaped.push(lig);
                i += 2;
                continue;
            }
        }
        if let Some(f) = forms(c) {
            let next_joins = i + 1 < chars.len() && forms(chars[i + 1]).is_some();
            let can_left = joins_left(c) && next_joins;
            let glyph = match (prev_joins, can_left) {
                (false, false) => f[0],
                (true, false) => f[1],
                (false, true) => f[2],
                (true, true) => f[3],
            };
            shaped.push(glyph);
        } else {
            shaped.push(c);
        }
        i += 1;
    }

    // Step 2: Segment into LTR runs (numbers/ASCII words) vs RTL/neutral tokens and reverse order.
    let mut tokens: Vec<(bool, String)> = Vec::new();
    let mut j = 0;
    while j < shaped.len() {
        let c = shaped[j];
        if c.is_ascii_alphanumeric() {
            let start = j;
            while j < shaped.len() && is_ltr_token_char(shaped[j]) {
                j += 1;
            }
            // Trim trailing standalone punctuation like '.' or ':' so RTL sentence punctuation stays right.
            let mut end = j;
            while end > start && matches!(shaped[end - 1], ':' | '.') {
                end -= 1;
            }
            let s: String = shaped[start..end].iter().collect();
            tokens.push((true, s));
            j = end;
        } else if is_rtl_letter(c) {
            let start = j;
            while j < shaped.len() && is_rtl_letter(shaped[j]) {
                j += 1;
            }
            let s: String = shaped[start..j].iter().rev().collect();
            tokens.push((false, s));
        } else {
            tokens.push((false, mirror_bracket(c).to_string()));
            j += 1;
        }
    }

    tokens.reverse();
    let mut out = String::with_capacity(line.len() * 2);
    for (_, tok) in tokens {
        out.push_str(&tok);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::shape_rtl;

    #[test]
    fn shapes_persian_and_keeps_ascii_ltr() {
        let shaped = shape_rtl("سلام GPU 2D");
        assert!(!shaped.is_empty());
        assert!(shaped.contains("GPU"));
        assert!(shaped.contains("2D"));
        assert!(shaped != "سلام GPU 2D");
    }

    #[test]
    fn pure_ascii_unchanged() {
        assert_eq!(shape_rtl("ok-cfd v1.0"), "ok-cfd v1.0");
    }
}
