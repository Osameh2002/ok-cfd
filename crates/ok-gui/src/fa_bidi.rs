//! Clean-Room Persian/Arabic Presentation Forms-B reshaper & BiDi line orderer for `egui`.
//!
//! `egui` / `ab_glyph` lays out glyphs left-to-right without HarfBuzz shaping or GPOS mark
//! positioning. This zero-dependency module:
//! 1. Normalizes Persian/Arabic digits (`۰-۹`, `٠-٩`) to standard ASCII digits `0-9` and
//!    `٪` (`U+066A`) to `%` so percentages such as `100%` or `0.80%` never reverse to `٪۰۰۱`.
//! 2. Normalizes combining hamza (`هٔ` / `ۀ` → clean `ه`, `أ` → `أ`, `ؤ` → `ؤ`, `یٔ` → `ئ`)
//!    so `ab_glyph` never renders floating/detached hamza (`پله ء`).
//! 3. Treats ZWNJ (`U+200C`, zero-width non-joiner) as a **join-breaker** during contextual
//!    shaping and then strips it so words like `رشته‌های` and `پس‌رو` never show gaps or boxes.
//! 4. Keeps multi-word LTR runs (such as `De Vahl Davis`, `Poiseuille 2D`, `100% GPU (wgpu)`,
//!    `Re=100`, `24/36/54`) strictly in left-to-right order inside RTL Persian lines.

/// Contextual Unicode Arabic Presentation Forms-B glyphs `[isolated, final, initial, medial]`.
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
    (0x0620..=0x064A).contains(&cp)
        || (0x066E..=0x06D5).contains(&cp)
        || (0xFB50..=0xFDFF).contains(&cp)
        || (0xFE70..=0xFEFF).contains(&cp)
}

fn is_ltr_strong(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, 'ω' | 'Ω')
}

fn is_ltr_continue(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '.' | '_'
                | '-'
                | '+'
                | '/'
                | '\\'
                | '|'
                | ':'
                | '%'
                | '='
                | ','
                | '>'
                | '<'
                | '^'
                | 'ω'
                | 'Ω'
        )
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

/// Normalize digits (`۰-۹`/`٠-٩` → `0-9`), percent (`٪` → `%`), and combining hamza marks
/// while keeping `U+200C` (ZWNJ) as a temporary join-breaker for the shaper.
fn normalize_persian(input: &str) -> Vec<char> {
    let raw: Vec<char> = input.chars().collect();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let c = raw[i];
        // Precompose combining hamza above (U+0654) safely so ab_glyph never floats `ء`.
        if i + 1 < raw.len() && raw[i + 1] == '\u{0654}' {
            let mapped = match c {
                'ا' => Some('أ'),
                'و' => Some('ؤ'),
                'ی' | 'ي' => Some('ئ'),
                'ه' | 'ة' => Some('ه'), // avoid floating hamza above heh in ab_glyph
                _ => None,
            };
            if let Some(m) = mapped {
                out.push(m);
                i += 2;
                continue;
            }
        }
        // Normalize digits & percent sign so `۱۰۰٪` becomes `100%` (never reversed to `٪۰۰۱`).
        match c {
            '۰'..='۹' => out.push(char::from(b'0' + (c as u32 - '۰' as u32) as u8)),
            '٠'..='٩' => out.push(char::from(b'0' + (c as u32 - '٠' as u32) as u8)),
            '٪' => out.push('%'),
            // Heh with yeh above (ۀ): clean heh without floating mark.
            '\u{06C0}' | '\u{06C1}' => out.push('ه'),
            // Drop orphan combining hamza/diacritics/bidi controls that render as floating marks.
            '\u{0654}'
            | '\u{0655}'
            | '\u{064B}'..='\u{0653}'
            | '\u{200D}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}' => {}
            other => out.push(other),
        }
        i += 1;
    }
    out
}

/// Shape Persian letters into contextual Presentation Forms-B and reorder lines RTL
/// while keeping numbers, percentages (`100%`), and multi-word ASCII phrases strictly LTR.
#[must_use]
pub fn shape_rtl(input: &str) -> String {
    input
        .lines()
        .map(shape_rtl_line)
        .collect::<Vec<_>>()
        .join("\n")
}

fn shape_rtl_line(line: &str) -> String {
    let chars = normalize_persian(line);
    if !chars.iter().any(|&c| is_rtl_letter(c)) {
        return chars.into_iter().filter(|&c| c != '\u{200C}').collect();
    }

    // Step 1: Contextual shaping respecting U+200C (ZWNJ) as a zero-width join-breaker,
    // and stripping U+200C from the emitted glyph stream (zero gap, zero missing-glyph box).
    let mut shaped: Vec<char> = Vec::with_capacity(chars.len());
    let mut prev_joins = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\u{200C}' {
            // Break join without emitting a space or tofu glyph!
            prev_joins = false;
            i += 1;
            continue;
        }
        if c == 'ل' && i + 1 < chars.len() {
            if let Some(lig) = lam_alef_ligature(chars[i + 1], prev_joins) {
                shaped.push(lig);
                prev_joins = false;
                i += 2;
                continue;
            }
        }
        if let Some(f) = forms(c) {
            let next_is_letter = i + 1 < chars.len() && forms(chars[i + 1]).is_some();
            let can_left = joins_left(c) && next_is_letter;
            let glyph = match (prev_joins, can_left) {
                (false, false) => f[0],
                (true, false) => f[1],
                (false, true) => f[2],
                (true, true) => f[3],
            };
            shaped.push(glyph);
            prev_joins = can_left;
        } else {
            shaped.push(c);
            prev_joins = false;
        }
        i += 1;
    }

    // Step 2: Tokenize into RTL runs, multi-word LTR phrases, and neutral punctuation/spaces.
    // A multi-word LTR phrase keeps spaces between adjacent LTR tokens (e.g. "De Vahl Davis",
    // "Poiseuille 2D", "100% GPU", "p = 1.94").
    let mut tokens: Vec<(bool, String)> = Vec::new();
    let mut j = 0;
    while j < shaped.len() {
        let c = shaped[j];
        if is_ltr_strong(c)
            || (c == '-' && j + 1 < shaped.len() && shaped[j + 1].is_ascii_digit())
            || (c == '.' && j + 1 < shaped.len() && shaped[j + 1].is_ascii_alphanumeric())
        {
            let start = j;
            j += 1;
            while j < shaped.len() {
                let ch = shaped[j];
                if is_ltr_continue(ch) {
                    j += 1;
                } else if ch == ' ' {
                    // Look ahead: stay inside LTR phrase if next non-space token is LTR strong.
                    let mut k = j;
                    while k < shaped.len() && shaped[k] == ' ' {
                        k += 1;
                    }
                    if k < shaped.len()
                        && (is_ltr_strong(shaped[k])
                            || matches!(shaped[k], '=' | '|' | '+' | '-' | '/' | '(')
                                && has_ltr_ahead(&shaped, k))
                    {
                        j = k;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            // Trim trailing standalone punctuation like ':' or ',' or '.' so RTL punctuation stays right.
            let mut end = j;
            while end > start && matches!(shaped[end - 1], ':' | ',' | '.' | ' ' | '-' | '=' | '|')
            {
                // Keep trailing decimal/version? Only trimmed when standalone or before non-LTR.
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

fn has_ltr_ahead(chars: &[char], from: usize) -> bool {
    let mut k = from + 1;
    while k < chars.len() && chars[k] == ' ' {
        k += 1;
    }
    k < chars.len() && is_ltr_strong(chars[k])
}

/// Wrap logical text by word boundaries to `max_chars` per line FIRST, then shape each line
/// independently with [`shape_rtl`] so multi-line Persian paragraphs read naturally top-to-bottom.
#[must_use]
pub fn wrap_and_shape_rtl(input: &str, max_chars: usize) -> String {
    let limit = max_chars.max(12);
    let mut out_lines = Vec::new();
    for raw_line in input.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            out_lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut cur_len = 0_usize;
        for word in trimmed.split_whitespace() {
            let w_len = word.chars().count();
            if cur_len == 0 {
                current.push_str(word);
                cur_len = w_len;
            } else if cur_len + 1 + w_len <= limit {
                current.push(' ');
                current.push_str(word);
                cur_len += 1 + w_len;
            } else {
                out_lines.push(shape_rtl_line(&current));
                current.clear();
                current.push_str(word);
                cur_len = w_len;
            }
        }
        if !current.is_empty() {
            out_lines.push(shape_rtl_line(&current));
        }
    }
    out_lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::{shape_rtl, wrap_and_shape_rtl};

    #[test]
    fn shapes_persian_and_keeps_ascii_ltr() {
        let shaped = shape_rtl("سلام GPU 2D");
        assert!(!shaped.is_empty());
        assert!(shaped.contains("GPU 2D"));
        assert!(shaped != "سلام GPU 2D");
    }

    #[test]
    fn percent_and_digits_never_reverse() {
        let s1 = shape_rtl("رندر ۱۰۰٪ GPU (wgpu)");
        assert!(s1.contains("100%"), "expected 100%, got: {s1}");
        assert!(!s1.contains('٪'), "must not contain Persian percent: {s1}");
        assert!(!s1.contains("۰۰۱"), "must not reverse 100%: {s1}");

        let s2 = shape_rtl("خطای مش GCI = 0.80%");
        assert!(s2.contains("0.80%"), "expected 0.80%, got: {s2}");
        assert!(s2.contains("GCI = 0.80%"), "expected intact LTR expr: {s2}");
    }

    #[test]
    fn zwnj_and_heh_hamza_have_no_detached_marks_or_boxes() {
        let s1 = shape_rtl("پلهٔ پس‌رو (BFS)");
        assert!(!s1.contains('\u{200C}'), "ZWNJ leaked: {s1:?}");
        assert!(!s1.contains('\u{0654}'), "combining hamza leaked: {s1:?}");
        assert!(!s1.contains('ء'), "detached hamza leaked: {s1:?}");
        assert!(s1.contains("BFS"));

        let s2 = shape_rtl("رشته‌های CPU");
        assert!(!s2.contains('\u{200C}'), "ZWNJ leaked: {s2:?}");
        assert!(s2.contains("CPU"));

        let s3 = shape_rtl("حداکثر ترد CPU");
        assert!(s3.contains("CPU"));
    }

    #[test]
    fn multiword_latin_phrases_stay_ltr() {
        let s1 = shape_rtl("حفره حرارتی (De Vahl Davis)");
        assert!(s1.contains("De Vahl Davis"), "De Vahl Davis reversed: {s1}");
        let s2 = shape_rtl("جریان داخل کانال (Poiseuille 2D)");
        assert!(s2.contains("Poiseuille 2D"), "Poiseuille 2D reversed: {s2}");
    }

    #[test]
    fn pure_ascii_unchanged() {
        assert_eq!(shape_rtl("ok-cfd v0.9.1"), "ok-cfd v0.9.1");
    }

    #[test]
    fn wrap_and_shape_keeps_first_phrase_on_first_line() {
        let wrapped = wrap_and_shape_rtl(
            "مدل توربولانس k-ω SST برای پایداری دقیق روی CPU اجرا می‌شود",
            30,
        );
        let lines: Vec<&str> = wrapped.lines().collect();
        assert!(
            lines.len() >= 2,
            "expected multiple wrapped lines: {wrapped}"
        );
        assert!(
            lines[0].contains("k-ω SST"),
            "expected opening phrase with k-ω SST on line 1, got: {:?}",
            lines
        );
        assert!(
            lines.iter().skip(1).any(|l| l.contains("CPU")),
            "expected CPU on subsequent line, got: {:?}",
            lines
        );
    }
}
