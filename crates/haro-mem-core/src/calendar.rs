//! Pure-Rust, zero-dependency Gregorian calendar math and event-time parsing.
//!
//! Uses Howard Hinnant's integer civil-date algorithms (`days_from_civil` / `civil_from_days`)
//! so `haro-mem-core` stays 100% pure offline Rust (`no chrono`, `no regex`, `no tokio`).

/// Sortable `(year, month, day, hour, minute)` timestamp tuple parsed from common ISO, slash,
/// CJK, or English month-name event timestamps without external date-library dependencies.
pub type EventTimeKey = (i32, u32, u32, u32, u32);

/// Day of the week in the proleptic Gregorian calendar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Weekday {
    Mon,
    Tue,
    Wed,
    Thu,
    Fri,
    Sat,
    Sun,
}

impl Weekday {
    /// Three-letter English abbreviation (`"Mon"`..`"Sun"`).
    pub const fn short_name(self) -> &'static str {
        match self {
            Weekday::Mon => "Mon",
            Weekday::Tue => "Tue",
            Weekday::Wed => "Wed",
            Weekday::Thu => "Thu",
            Weekday::Fri => "Fri",
            Weekday::Sat => "Sat",
            Weekday::Sun => "Sun",
        }
    }

    /// Full English weekday name (`"Monday"`..`"Sunday"`).
    pub const fn full_name(self) -> &'static str {
        match self {
            Weekday::Mon => "Monday",
            Weekday::Tue => "Tuesday",
            Weekday::Wed => "Wednesday",
            Weekday::Thu => "Thursday",
            Weekday::Fri => "Friday",
            Weekday::Sat => "Saturday",
            Weekday::Sun => "Sunday",
        }
    }
}

/// Returns `true` if `year` is a Gregorian leap year.
pub const fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

/// Number of calendar days in `(year, month)`, or `0` if `month` is outside `1..=12`.
pub const fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Strict calendar date validation for event timestamps (`1900..=2999` + exact days-in-month).
pub const fn is_valid_ymd(year: i32, month: u32, day: u32) -> bool {
    year >= 1900
        && year <= 2999
        && month >= 1
        && month <= 12
        && day >= 1
        && day <= days_in_month(year, month)
}

/// Converts a proleptic Gregorian `(year, month, day)` date to signed days since `1970-01-01`.
///
/// Overflow-safe for all `i32` years. Caller should ensure `month` is in `1..=12` and `day`
/// is valid for `(year, month)`. Reference: Howard Hinnant's `days_from_civil`.
pub fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = i64::from(year) - if month <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400; // [0, 399]
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Converts signed days since `1970-01-01` back to proleptic Gregorian `(year, month, day)`.
///
/// Uses `i128` intermediates and clamps out-of-range years to `i32::MIN..=i32::MAX` so no
/// `i64` input can overflow or panic. Reference: Howard Hinnant's `civil_from_days`.
pub fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = i128::from(z) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = mp + if mp < 10 { 3 } else { -9 }; // [1, 12]
    let year = (y + if m <= 2 { 1 } else { 0 }).clamp(i128::from(i32::MIN), i128::from(i32::MAX));
    (year as i32, m as u32, d as u32)
}

/// Returns the [`Weekday`] corresponding to signed days since `1970-01-01` (Thursday).
///
/// Overflow-safe for all `i64` values including `i64::MIN` and `i64::MAX`.
pub fn weekday_from_days(z: i64) -> Weekday {
    // 1970-01-01 (z = 0) was Thursday.
    match (z.rem_euclid(7) + 4) % 7 {
        0 => Weekday::Sun,
        1 => Weekday::Mon,
        2 => Weekday::Tue,
        3 => Weekday::Wed,
        4 => Weekday::Thu,
        5 => Weekday::Fri,
        _ => Weekday::Sat,
    }
}

/// Returns the [`Weekday`] for a valid Gregorian `(year, month, day)` date (`1900..=2999`).
pub fn weekday_of(year: i32, month: u32, day: u32) -> Option<Weekday> {
    if !is_valid_ymd(year, month, day) {
        return None;
    }
    Some(weekday_from_days(days_from_civil(year, month, day)))
}

/// Returns the previous `(year, month)` pair (wrapping January -> prior December).
pub const fn prev_month_ym(year: i32, month: u32) -> (i32, u32) {
    if month <= 1 {
        (year.saturating_sub(1), 12)
    } else {
        (year, month - 1)
    }
}

/// Returns the next `(year, month)` pair (wrapping December -> next January).
pub const fn next_month_ym(year: i32, month: u32) -> (i32, u32) {
    if month >= 12 {
        (year.saturating_add(1), 1)
    } else {
        (year, month + 1)
    }
}

/// Formats `(year, month, day)` as canonical `YYYY-MM-DD`.
pub fn format_iso_date(year: i32, month: u32, day: u32) -> String {
    format!("{year:04}-{month:02}-{day:02}")
}

/// Builds a compact, deterministic 2-line calendar anchor for write-time temporal grounding.
///
/// Returns `None` if `session_time` does not contain a valid exact `(year, month, day)` date.
/// The prior-7-days lookup covers strictly `days - 1 ..= days - 7` (excluding day 0).
pub fn build_calendar_anchor(session_time: &str) -> Option<String> {
    let ((y, mo, d, h, mi), has_time) = parse_event_time_key_with_precision(session_time)?;
    let canonical_ts = if has_time {
        format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}")
    } else {
        format!("{y:04}-{mo:02}-{d:02}")
    };
    let today_days = days_from_civil(y, mo, d);
    let today_wd = weekday_from_days(today_days);
    let (yy, ym, yd) = civil_from_days(today_days - 1);
    let yest_wd = weekday_from_days(today_days - 1);
    let (ty, tm, td) = civil_from_days(today_days + 1);
    let tom_wd = weekday_from_days(today_days + 1);

    let mut prior_7 = Vec::with_capacity(7);
    for offset in 1..=7 {
        let day_idx = today_days - offset;
        let (py, pm, pd) = civil_from_days(day_idx);
        let wd = weekday_from_days(day_idx);
        prior_7.push(format!("{}={py:04}-{pm:02}-{pd:02}", wd.short_name()));
    }
    let mut next_7 = Vec::with_capacity(7);
    for offset in 1..=7 {
        let day_idx = today_days + offset;
        let (ny, nm, nd) = civil_from_days(day_idx);
        let wd = weekday_from_days(day_idx);
        next_7.push(format!("{}={ny:04}-{nm:02}-{nd:02}", wd.short_name()));
    }
    // ISO Monday-to-Sunday previous calendar week (`last_week`)
    let days_since_mon: i64 = match today_wd {
        Weekday::Mon => 0,
        Weekday::Tue => 1,
        Weekday::Wed => 2,
        Weekday::Thu => 3,
        Weekday::Fri => 4,
        Weekday::Sat => 5,
        Weekday::Sun => 6,
    };
    let prev_mon_days = today_days - days_since_mon - 7;
    let prev_sun_days = prev_mon_days + 6;
    let (lw_sy, lw_sm, lw_sd) = civil_from_days(prev_mon_days);
    let (lw_ey, lw_em, lw_ed) = civil_from_days(prev_sun_days);
    let (d7y, d7m, d7d) = civil_from_days(today_days - 7);
    let (d14y, d14m, d14d) = civil_from_days(today_days - 14);
    let (lm_y, lm_m) = prev_month_ym(y, mo);
    let (nm_y, nm_m) = next_month_ym(y, mo);
    let last_year = y - 1;

    Some(format!(
        "Session timestamp: `{canonical_ts}` -> {y:04}-{mo:02}-{d:02} ({today_wd}).\nCalendar anchor: yesterday={yy:04}-{ym:02}-{yd:02} ({yest_wd}), tomorrow={ty:04}-{tm:02}-{td:02} ({tom_wd}); prior 7 days: {prior}; next 7 days: {next}; last_week={lw_sy:04}-{lw_sm:02}-{lw_sd:02}..{lw_ey:04}-{lw_em:02}-{lw_ed:02}, 7d_ago={d7y:04}-{d7m:02}-{d7d:02}, 14d_ago={d14y:04}-{d14m:02}-{d14d:02}; last_month={lm_y:04}-{lm_m:02}, next_month={nm_y:04}-{nm_m:02}, last_year={last_year:04}.",
        today_wd = today_wd.short_name(),
        yest_wd = yest_wd.short_name(),
        tom_wd = tom_wd.short_name(),
        prior = prior_7.join(", "),
        next = next_7.join(", "),
    ))
}

const OPEN_DELIMS: [char; 6] = ['(', '[', '（', '【', '"', '\''];

/// Strip a leading `(Current date: ...)` / `[Current date: ...]` metadata prefix (supporting
/// nested parentheses such as `(Current date: 2023/05/30 (Tue) 23:40)`) so query-side calendar
/// parsing and follow-up deduplication inspect only the user's actual question.
pub(crate) fn strip_query_current_date_wrapper(query: &str) -> &str {
    let trimmed = query.trim_start();
    for (open, close) in [('(', ')'), ('[', ']')] {
        if let Some(rest) = trimmed.strip_prefix(open) {
            let mut depth = 1usize;
            let mut end = None;
            for (idx, ch) in rest.char_indices() {
                if ch == open {
                    depth += 1;
                } else if ch == close {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
            }
            if let Some(end) = end {
                let inner = rest[..end].trim();
                let lower = inner.to_ascii_lowercase();
                if lower.starts_with("current date")
                    || lower.starts_with("today")
                    || lower.starts_with("session date")
                {
                    return rest[end + close.len_utf8()..].trim_start();
                }
            }
        }
    }
    trimmed
}

/// Extract deterministic civil-day search ranges `(start_day, end_day)` for explicit calendar
/// dates (`±7d` window) or explicit year-months (`[month_start - 3d, month_end + 7d]`) mentioned
/// in a user query, enabling zero-LLM temporal candidate injection.
/// Ignores leading `(Current date: ...)` prefixes and bare 4-digit years without a month.
pub fn extract_query_date_ranges(query: &str) -> Vec<(i64, i64)> {
    let clean = strip_query_current_date_wrapper(query);
    if clean.is_empty() {
        return Vec::new();
    }
    let mut ranges: Vec<(i64, i64)> = Vec::new();

    // 1. Scan all ISO/slash exact dates (`YYYY-M-D`, `YYYY/M/D`), ISO/slash year-months
    //    (`YYYY-MM`, `YYYY/MM`), and CJK dates/year-months (`YYYY年M月[D日|D号]`).
    let bytes = clean.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if bytes[i].is_ascii_digit()
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
        {
            let mut y_end = i;
            while y_end < len && bytes[y_end].is_ascii_digit() {
                y_end += 1;
            }
            if y_end - i == 4 {
                if let Ok(year) = clean[i..y_end].parse::<i32>() {
                    if (1900..=2999).contains(&year) {
                        if y_end < len && (bytes[y_end] == b'-' || bytes[y_end] == b'/') {
                            let sep = bytes[y_end];
                            let m_start = y_end + 1;
                            let mut m_end = m_start;
                            while m_end < len
                                && bytes[m_end].is_ascii_digit()
                                && m_end - m_start < 2
                            {
                                m_end += 1;
                            }
                            let is_full_date = m_end < len && bytes[m_end] == sep;
                            let next_is_digit = m_end < len && bytes[m_end].is_ascii_digit();
                            if m_end > m_start && is_full_date {
                                let d_start = m_end + 1;
                                let mut d_end = d_start;
                                while d_end < len
                                    && bytes[d_end].is_ascii_digit()
                                    && d_end - d_start < 2
                                {
                                    d_end += 1;
                                }
                                let trailing_ok = d_end == len
                                    || (!bytes[d_end].is_ascii_alphanumeric()
                                        && !(bytes[d_end] == sep
                                            && bytes
                                                .get(d_end + 1)
                                                .is_some_and(u8::is_ascii_digit)
                                            && !starts_with_year_sep(bytes, d_end + 1, sep)))
                                    || ((bytes[d_end] == b'T' || bytes[d_end] == b't')
                                        && bytes
                                            .get(d_end + 1)
                                            .is_some_and(u8::is_ascii_digit));
                                if d_end > d_start && trailing_ok {
                                    if let (Ok(month), Ok(day)) = (
                                        clean[m_start..m_end].parse::<u32>(),
                                        clean[d_start..d_end].parse::<u32>(),
                                    ) {
                                        if is_valid_ymd(year, month, day) {
                                            let z = days_from_civil(year, month, day);
                                            ranges.push((z - 7, z + 7));
                                            i = d_end;
                                            continue;
                                        }
                                    }
                                }
                            } else if m_end - m_start == 2 && !is_full_date && !next_is_digit {
                                let ym_trailing_ok = m_end == len
                                    || (!bytes[m_end].is_ascii_alphanumeric()
                                        && !matches!(bytes[m_end], b'-' | b'/' | b'_' | b'=')
                                        && !(bytes[m_end] == b'.'
                                            && bytes
                                                .get(m_end + 1)
                                                .is_some_and(u8::is_ascii_digit)));
                                if ym_trailing_ok {
                                    if let Ok(month) = clean[m_start..m_end].parse::<u32>() {
                                        if (1..=12).contains(&month) {
                                            let s = days_from_civil(year, month, 1) - 3;
                                            let e = days_from_civil(
                                                year,
                                                month,
                                                days_in_month(year, month),
                                            ) + 7;
                                            ranges.push((s, e));
                                            i = m_end;
                                            continue;
                                        }
                                    }
                                }
                            }
                        } else if let Some(after_y) = clean[y_end..].strip_prefix('年') {
                            let m_start = y_end + '年'.len_utf8();
                            let m_digits = after_y
                                .bytes()
                                .take(2)
                                .take_while(|b| b.is_ascii_digit())
                                .count();
                            let m_end = m_start + m_digits;
                            if m_digits > 0 && clean[m_end..].starts_with('月') {
                                let after_m_off = m_end + '月'.len_utf8();
                                let after_m = &clean[after_m_off..];
                                let all_d_digits = after_m
                                    .bytes()
                                    .take_while(|b| b.is_ascii_digit())
                                    .count();
                                let after_all_d = after_m_off + all_d_digits;
                                let delim_len = if all_d_digits > 0 {
                                    if clean[after_all_d..].starts_with('日') {
                                        '日'.len_utf8()
                                    } else if clean[after_all_d..].starts_with('号') {
                                        '号'.len_utf8()
                                    } else {
                                        0
                                    }
                                } else {
                                    0
                                };
                                if delim_len > 0 {
                                    // Explicit CJK day attempt (`YYYY年M月<digits>日/号`): only emit if valid calendar date;
                                    // never fall back to full month on invalid dates like `2023年2月30日`.
                                    if all_d_digits <= 2 {
                                        if let (Ok(month), Ok(day)) = (
                                            clean[m_start..m_end].parse::<u32>(),
                                            clean[after_m_off..after_all_d].parse::<u32>(),
                                        ) {
                                            if is_valid_ymd(year, month, day) {
                                                let z = days_from_civil(year, month, day);
                                                ranges.push((z - 7, z + 7));
                                            }
                                        }
                                    }
                                    i = after_all_d + delim_len;
                                    continue;
                                } else if let Ok(month) = clean[m_start..m_end].parse::<u32>() {
                                    if (1..=12).contains(&month) {
                                        let s = days_from_civil(year, month, 1) - 3;
                                        let e = days_from_civil(
                                            year,
                                            month,
                                            days_in_month(year, month),
                                        ) + 7;
                                        ranges.push((s, e));
                                        i = after_m_off;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i = y_end;
        } else {
            i += 1;
        }
    }

    // 2. Scan all English exact dates (`D [of] Month[,] YYYY`, `Month D[,] YYYY`) and
    //    standalone `Month[,] YYYY` (skipping `Month YYYY` when preceded by a day token!).
    let toks: Vec<&str> = clean.split_whitespace().collect();
    for (idx, tok) in toks.iter().enumerate() {
        let mut matched_exact_at_idx = false;
        let mut has_day_before_month = false;
        // Pattern A: `D [of] Month[,] YYYY`
        if let Some(month) = parse_month_name(tok, EnglishPos::DayBeforeMonth) {
            if idx + 1 < toks.len() {
                let day_idx = if idx >= 2 && toks[idx - 1].eq_ignore_ascii_case("of") {
                    Some(idx - 2)
                } else if idx >= 1 {
                    Some(idx - 1)
                } else {
                    None
                };
                if let Some(di) = day_idx {
                    if let (Some(day), Some(year)) = (
                        parse_day_token(toks[di], EnglishPos::DayBeforeMonth),
                        parse_year_token(toks[idx + 1]),
                    ) {
                        has_day_before_month = true;
                        if is_valid_ymd(year, month, day) {
                            let z = days_from_civil(year, month, day);
                            ranges.push((z - 7, z + 7));
                            matched_exact_at_idx = true;
                        }
                    }
                }
            }
        }
        // Pattern B: `Month D[,] YYYY`
        if !matched_exact_at_idx {
            if let Some(month) = parse_month_name(tok, EnglishPos::DayAfterMonth) {
                if idx + 2 < toks.len() {
                    if let (Some(day), Some(year)) = (
                        parse_day_token(toks[idx + 1], EnglishPos::DayAfterMonth),
                        parse_year_token(toks[idx + 2]),
                    ) {
                        if is_valid_ymd(year, month, day) {
                            let z = days_from_civil(year, month, day);
                            ranges.push((z - 7, z + 7));
                            matched_exact_at_idx = true;
                        }
                    }
                }
            }
        }
        // Pattern C: Standalone `Month[,] YYYY` (only when NOT part of `D [of] Month YYYY`, valid or invalid)
        if !matched_exact_at_idx && !has_day_before_month && idx + 1 < toks.len() {
            let m_tok = tok.trim_start_matches(OPEN_DELIMS);
            if let Some(month) = parse_month_name(m_tok, EnglishPos::DayBeforeMonth) {
                if let Some(year) = parse_year_token(toks[idx + 1]) {
                    if (1900..=2999).contains(&year) {
                        let s = days_from_civil(year, month, 1) - 3;
                        let e = days_from_civil(year, month, days_in_month(year, month)) + 7;
                        ranges.push((s, e));
                    }
                }
            }
        }
    }

    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged.truncate(4);
    merged
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnglishPos {
    /// `D Month[,] YYYY` (or `D of Month[,] YYYY`): day sits before month.
    DayBeforeMonth,
    /// `Month D[,] YYYY`: day sits after month.
    DayAfterMonth,
}

/// Exact English month name / standard abbreviation lookup, enforcing positional punctuation rules.
///
/// Rejects non-month words that merely share a 3-letter prefix (e.g. `"market"`, `"maybe"`),
/// and prevents clause-ending punctuation (`"In May; 8 2023"`, `"(May) 8 2023"`) from falsely
/// matching Pattern B.
fn parse_month_name(tok: &str, pos: EnglishPos) -> Option<u32> {
    let clean = match pos {
        EnglishPos::DayBeforeMonth => tok.trim_end_matches([',', '.']),
        EnglishPos::DayAfterMonth => tok
            .trim_start_matches(OPEN_DELIMS)
            .trim_end_matches('.'),
    };
    if clean.is_empty() || !clean.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    match clean.to_ascii_lowercase().as_str() {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

/// Parses a strict English day token with positional punctuation guards.
///
/// - `DayBeforeMonth` (`D Month YYYY`): allows leading `(`/`[` only; forbids trailing `,`/`.`/`)`/`]`/`;`/`:`
///   so prose like `"Session 2, May 2023"`, `"Section 2. May 2023"`, `"(2) May 2023"`, or `"Session 2: May 2023"`
///   never fabricates a day from a month-only date.
/// - `DayAfterMonth` (`Month D, YYYY`): allows optional trailing `,` only (no leading `(`/`[` or trailing `.`/`;`/`)`/`:`).
fn parse_day_token(tok: &str, pos: EnglishPos) -> Option<u32> {
    let trimmed = match pos {
        EnglishPos::DayBeforeMonth => tok.trim_start_matches(OPEN_DELIMS),
        EnglishPos::DayAfterMonth => tok.trim_end_matches(','),
    };
    if trimmed.is_empty() {
        return None;
    }
    let digits = if trimmed.len() >= 3 {
        let split_at = trimmed.len() - 2;
        if trimmed.is_char_boundary(split_at) {
            let suffix = &trimmed[split_at..];
            if suffix.eq_ignore_ascii_case("st")
                || suffix.eq_ignore_ascii_case("nd")
                || suffix.eq_ignore_ascii_case("rd")
                || suffix.eq_ignore_ascii_case("th")
            {
                &trimmed[..split_at]
            } else {
                trimmed
            }
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    if digits.is_empty() || digits.len() > 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u32>().ok()
}

/// Parses a strict 4-digit year token (`1900..=2999`), tolerating trailing outer punctuation
/// including `:` (e.g. `"May 8, 2023: meeting"`).
fn parse_year_token(tok: &str) -> Option<i32> {
    let trimmed = tok
        .trim_start_matches(OPEN_DELIMS)
        .trim_end_matches([
            ',', '.', ')', ']', ';', ':', '?', '!', '"', '\'', '）', '】', '，', '；', '：', '？',
            '！',
        ]);
    if trimmed.len() != 4 || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let y = trimmed.parse::<i32>().ok()?;
    if (1900..=2999).contains(&y) {
        Some(y)
    } else {
        None
    }
}

fn parse_english_meridiem_word(tok: &str) -> Option<&'static str> {
    let trimmed = tok.trim_matches(['(', ')', '[', ']', ',', ';', '.']);
    let low = trimmed.to_ascii_lowercase();
    match low.as_str() {
        "am" | "a.m" => Some("am"),
        "pm" | "p.m" => Some("pm"),
        _ => None,
    }
}

fn parse_cjk_meridiem_prefix(s: &str) -> (Option<&'static str>, &str) {
    for (prefix, mer) in [
        ("上午", "am"),
        ("凌晨", "am"),
        ("早上", "am"),
        ("早晨", "am"),
        ("下午", "pm"),
        ("晚上", "pm"),
        ("傍晚", "pm"),
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return (Some(mer), rest);
        }
    }
    (None, s)
}

fn parse_cjk_meridiem_word(tok: &str) -> Option<&'static str> {
    let trimmed = tok.trim_matches([
        '(', ')', '[', ']', '（', '）', '【', '】', ',', ';', '.', '，', '。', '；',
    ]);
    let (mer, rem) = parse_cjk_meridiem_prefix(trimmed);
    if rem.is_empty() {
        mer
    } else {
        None
    }
}

/// Strip a valid optional timezone suffix (`Z`, `UTC`, `GMT`, `+HH:MM`, `-HH:MM`, `+HHMM`, `-HHMM`)
/// with valid UTC offset bounds (`±00:00..=±14:00`) from the end of a single time string.
fn strip_timezone_suffix(s: &str) -> &str {
    for tz in ["UTC", "utc", "GMT", "gmt", "Z", "z"] {
        if let Some(prefix) = s.strip_suffix(tz) {
            if !prefix.is_empty() && prefix.as_bytes().last().is_some_and(|b| b.is_ascii_digit()) {
                return prefix;
            }
        }
    }
    if let Some(pos) = s.rfind(['+', '-']) {
        if pos > 0 {
            let offset = &s[pos + 1..];
            let valid_offset = match offset.as_bytes() {
                [h1, h2, b':', m1, m2]
                    if h1.is_ascii_digit()
                        && h2.is_ascii_digit()
                        && m1.is_ascii_digit()
                        && m2.is_ascii_digit() =>
                {
                    let oh = offset[0..2].parse::<u32>().unwrap_or(99);
                    let om = offset[3..5].parse::<u32>().unwrap_or(99);
                    (oh < 14 && om <= 59) || (oh == 14 && om == 0)
                }
                [h1, h2, m1, m2]
                    if h1.is_ascii_digit()
                        && h2.is_ascii_digit()
                        && m1.is_ascii_digit()
                        && m2.is_ascii_digit() =>
                {
                    let oh = offset[0..2].parse::<u32>().unwrap_or(99);
                    let om = offset[2..4].parse::<u32>().unwrap_or(99);
                    (oh < 14 && om <= 59) || (oh == 14 && om == 0)
                }
                _ => false,
            };
            if valid_offset {
                return &s[..pos];
            }
        }
    }
    s
}

/// Parses a single atomic time (no range separator) such as `14:30`, `14：30`, `14:30:59`,
/// `10:30:00.123Z`, `10:30+08:00`, `1:56pm`, `12:30p.m.`, or `下午14:30` into
/// `(hour, minute, inline_meridiem, is_cjk_meridiem)`.
fn parse_single_time_atom(raw_tok: &str) -> Option<(u32, u32, Option<&'static str>, bool)> {
    let trimmed = raw_tok
        .trim_start_matches(['(', '[', '（', '【'])
        .trim_end_matches([')', ']', '）', '】', ',', ';', '，', '；', '。']);
    // Strip trailing sentence period(s) without stripping the internal dot in `a.m.` / `p.m.`
    let trimmed = trimmed.trim_end_matches('.');
    if trimmed.is_empty() {
        return None;
    }

    let (cjk_mer, rest) = parse_cjk_meridiem_prefix(trimmed);
    let rest = strip_timezone_suffix(rest);
    let parts: Vec<&str> = rest.split([':', '：']).collect();
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }

    // Hour: 1..=2 ASCII digits
    let h_str = parts[0];
    if h_str.is_empty() || h_str.len() > 2 || !h_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let h = h_str.parse::<u32>().ok()?;
    if h > 23 {
        return None;
    }

    let (m_str, trailing) = if parts.len() == 2 {
        let p1 = parts[1];
        let m_digits_len = p1.bytes().take_while(|b| b.is_ascii_digit()).count();
        if m_digits_len != 2 {
            return None;
        }
        (&p1[..2], &p1[2..])
    } else {
        // HH:MM:SS[.frac][am/pm]
        let p1 = parts[1];
        if p1.len() != 2 || !p1.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let p2 = parts[2];
        let s_digits_len = p2.bytes().take_while(|b| b.is_ascii_digit()).count();
        if s_digits_len != 2 {
            return None;
        }
        let sec = p2[..2].parse::<u32>().ok()?;
        if sec > 59 {
            return None;
        }
        let after_sec = &p2[2..];
        let after_frac = if let Some(frac) = after_sec.strip_prefix('.') {
            let f_len = frac.bytes().take_while(|b| b.is_ascii_digit()).count();
            if f_len == 0 {
                after_sec
            } else {
                &frac[f_len..]
            }
        } else {
            after_sec
        };
        (p1, after_frac)
    };

    let m = m_str.parse::<u32>().ok()?;
    if m > 59 {
        return None;
    }

    let suffix_mer = if trailing.is_empty() {
        None
    } else if let Some(mer) = parse_english_meridiem_word(trailing) {
        Some((mer, false))
    } else {
        Some((parse_cjk_meridiem_word(trailing)?, true))
    };

    let (inline_mer, from_cjk) = match (cjk_mer, suffix_mer) {
        (Some(a), Some((b, _))) if a != b => return None,
        (Some(a), Some((_, false))) => (Some(a), false), // English suffix enforces strict 1..=12
        (Some(a), _) => (Some(a), true),
        (None, Some((b, is_cjk))) => (Some(b), is_cjk),
        (None, None) => (None, false),
    };

    match (inline_mer, from_cjk) {
        // English `am`/`pm` attached directly enforces strict 12-hour clock (`1..=12`).
        (Some(_), false) if !(1..=12).contains(&h) => return None,
        // CJK meridiem allows consistent 24h forms (`下午14:30`, `凌晨0:30`), while rejecting
        // contradictions (`上午14:30`, `下午0:30`).
        (Some("am"), true) if h > 12 => return None,
        (Some("pm"), true) if h == 0 => return None,
        _ => {}
    }

    Some((h, m, inline_mer, from_cjk))
}

/// Parses either a single time token (`14:30`, `1:56pm.`, `10:30:00Z.`) or an explicit time range
/// (`10:30-11:30`, `10:30–11:30`, `8:00-9:00`, `2:00-3:30pm`, `11:00-12:00 pm`), returning
/// `(hour, minute, inline_meridiem, from_cjk, suppress_trailing_meridiem)`.
/// When a time range is parsed, `next_trailing_mer` (a following space-separated `am`/`pm`/CJK
/// meridiem token) is evaluated through the same `same_period` guard as inline end meridiems and
/// `suppress_trailing_meridiem` is set to `true` so callers do not double-apply it to the start time.
fn parse_hh_mm_with_meridiem(
    raw_tok: &str,
    next_trailing_mer: Option<(&'static str, bool)>,
) -> Option<(u32, u32, Option<&'static str>, bool, bool)> {
    // Check explicit time ranges first when a range separator splits two valid time atoms.
    // Note: ISO timestamps like `10:30:00-05:00` or `10:30-0500` have a 3-part LHS with seconds
    // or a 4-digit offset RHS; those fall through cleanly to `parse_single_time_atom`.
    let cleaned = raw_tok
        .trim_start_matches(['(', '[', '（', '【'])
        .trim_end_matches([')', ']', '）', '】', ',', ';', '.', '，', '；', '。']);

    for sep in ['–', '—', '~', '～', '-'] {
        if let Some(pos) = cleaned.find(sep) {
            let sep_len = sep.len_utf8();
            let lhs = &cleaned[..pos];
            let rhs = &cleaned[pos + sep_len..];
            // Only treat `-` as a range separator if RHS contains a colon (`:`) and LHS has no
            // seconds part (so ISO `10:30:00-05:00` and `00:00:00-0500` go to timezone handling).
            let is_range_candidate = if sep == '-' {
                lhs.matches([':', '：']).count() == 1 && rhs.contains([':', '：'])
            } else {
                !lhs.is_empty() && !rhs.is_empty()
            };
            if is_range_candidate {
                if let (
                    Some((sh, sm, s_mer, s_cjk)),
                    Some((eh, em, e_mer, e_cjk)),
                ) = (parse_single_time_atom(lhs), parse_single_time_atom(rhs))
                {
                    let end_mer_with_flag = e_mer
                        .map(|m| (m, e_cjk))
                        .or(next_trailing_mer);
                    let effective_mer = if s_mer.is_some() {
                        (s_mer, s_cjk)
                    } else if let Some((end_mer, end_from_cjk)) = end_mer_with_flag {
                        // Propagate end meridiem to start only when unambiguous (e.g., `2:00-3:30pm` -> 14:00,
                        // `2:00-2:30pm` -> 14:00, `10:30-11:30pm` -> 22:30, `12:00-12:30am` -> 00:00,
                        // `12:00-1:00am` -> 00:00; NOT `11:00-12:00 pm` or `11:00-1:00 pm` where start is AM).
                        let same_period =
                            (sh < eh && eh < 12) || (sh == eh && sm < em) || (sh == 12 && eh < 12);
                        if (1..=12).contains(&sh) && same_period {
                            (Some(end_mer), end_from_cjk)
                        } else {
                            (None, false)
                        }
                    } else {
                        (None, false)
                    };
                    return Some((sh, sm, effective_mer.0, effective_mer.1, true));
                }
            }
        }
    }

    parse_single_time_atom(raw_tok).map(|(h, m, mer, cjk)| (h, m, mer, cjk, false))
}

fn tokenize_for_time(s: &str) -> Vec<&str> {
    s.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | ',' | ';' | '（' | '）' | '【' | '】' | '，' | '、' | '；'
            )
    })
    .filter(|t| !t.is_empty())
    .collect()
}

fn parse_time_in_tokens(tokens: &[&str]) -> Option<(u32, u32)> {
    for (idx, tok) in tokens.iter().enumerate() {
        let next_tok = tokens.get(idx + 1).copied();
        let next_trailing_mer = next_tok.and_then(|t| {
            parse_english_meridiem_word(t)
                .map(|m| (m, false))
                .or_else(|| parse_cjk_meridiem_word(t).map(|m| (m, true)))
        });
        if let Some((mut hh, mm, inline_mer, _from_cjk, suppress_trailing)) =
            parse_hh_mm_with_meridiem(tok, next_trailing_mer)
        {
            let mer = if inline_mer.is_some() {
                inline_mer
            } else {
                let prev_cjk = if idx > 0 {
                    parse_cjk_meridiem_word(tokens[idx - 1])
                } else {
                    None
                };
                let next_cjk = if suppress_trailing {
                    None
                } else {
                    next_tok.and_then(parse_cjk_meridiem_word)
                };
                let next_en = if !suppress_trailing && (1..=12).contains(&hh) {
                    // Only treat adjacent English `am`/`pm` as meridiem when hour is 1..=12
                    // (prevents `"14:30 am I late?"` from misreading `"am"` as meridiem).
                    next_tok.and_then(parse_english_meridiem_word)
                } else {
                    None
                };

                // Reject contradictory separate CJK meridiem (e.g. `上午 14:30` or `下午 0:30`).
                let adj_cjk = prev_cjk.or(next_cjk);
                if let Some(cm) = adj_cjk {
                    if (cm == "am" && hh > 12) || (cm == "pm" && hh == 0) {
                        continue;
                    }
                }
                next_en.or(adj_cjk)
            };
            match mer {
                Some("pm") if hh < 12 => hh += 12,
                Some("am") if hh == 12 => hh = 0,
                _ => {}
            }
            return Some((hh, mm));
        }
    }
    None
}

fn extract_time_near_span(s: &str, span_start: usize, span_end: usize) -> Option<(u32, u32)> {
    let raw_tail = &s[span_end..];
    let tail = raw_tail.strip_prefix(['T', 't']).unwrap_or(raw_tail);
    let tail_tokens = tokenize_for_time(tail);
    if let Some(hm) = parse_time_in_tokens(&tail_tokens) {
        return Some(hm);
    }
    let head = &s[..span_start];
    let head_tokens = tokenize_for_time(head);
    parse_time_in_tokens(&head_tokens)
}

/// Checks whether the bytes starting at `pos` look like a 4-digit year followed by `sep`
/// (e.g. date range `"2023-05-24-2023-05-26"`), distinguishing it from part codes like `"2023-05-24-01"`.
fn starts_with_year_sep(bytes: &[u8], pos: usize, sep: u8) -> bool {
    pos + 4 < bytes.len()
        && bytes[pos..pos + 4].iter().all(|b| b.is_ascii_digit())
        && bytes[pos + 4] == sep
}

/// Compare two precision-tagged timestamps (`(EventTimeKey, has_time)`):
/// returns `true` iff `candidate` is strictly older than `existing`.
/// On the same calendar day, returns `true` ONLY when BOTH timestamps carry an explicit time
/// component (`has_time == true`) and `candidate`'s `(hour, min) < existing`'s `(hour, min)`,
/// preventing date-only timestamps (`"2026-01-01"`) from being falsely blocked by same-day
/// clock timestamps (`"2026-01-01 14:30"`).
pub fn is_strictly_older(cand: (EventTimeKey, bool), existing: (EventTimeKey, bool)) -> bool {
    let ((cy, cm, cd, ch, cmi), c_has_time) = cand;
    let ((ey, em, ed, eh, emi), e_has_time) = existing;
    match (cy, cm, cd).cmp(&(ey, em, ed)) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => c_has_time && e_has_time && (ch, cmi) < (eh, emi),
    }
}

/// Parse common timestamp strings (e.g. `2023/05/28 (Sun) 14:30`, `2023-05-28 2:30 pm`,
/// `2023-05-24T10:30:00Z`, `2026年12月18日（周五）18:15`, `1:56pm on 8 May, 2023`, `May 8, 2023`)
/// into `(Y, M, D, H, Min)` with strict Gregorian calendar validation (`1900..=2999`).
pub fn parse_event_time_key(raw: &str) -> Option<EventTimeKey> {
    parse_event_time_key_with_precision(raw).map(|(k, _)| k)
}

/// Same as [`parse_event_time_key`], also returning `has_time: bool` (`true` iff an explicit
/// clock time such as `00:00`, `14:30`, or `12:00 am` was present in `raw`).
pub fn parse_event_time_key_with_precision(raw: &str) -> Option<(EventTimeKey, bool)> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }

    // 1. Scan for `YYYY-MM-DD`, `YYYY/MM/DD`, `YYYY-M-D`, or `YYYY/M/D` with strict boundaries.
    let bytes = s.as_bytes();
    if bytes.len() >= 8 {
        let mut i = 0;
        while i + 7 < bytes.len() {
            if bytes[i].is_ascii_digit()
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
                && i + 4 < bytes.len()
                && bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
                && (bytes[i + 4] == b'-' || bytes[i + 4] == b'/')
            {
                let sep = bytes[i + 4];
                let m_start = i + 5;
                let mut m_end = m_start;
                while m_end < bytes.len() && m_end - m_start < 2 && bytes[m_end].is_ascii_digit() {
                    m_end += 1;
                }
                if m_end > m_start && m_end < bytes.len() && bytes[m_end] == sep {
                    let d_start = m_end + 1;
                    let mut d_end = d_start;
                    while d_end < bytes.len()
                        && d_end - d_start < 2
                        && bytes[d_end].is_ascii_digit()
                    {
                        d_end += 1;
                    }
                    let trailing_ok = if d_end == bytes.len() {
                        true
                    } else {
                        let next_b = bytes[d_end];
                        if next_b.is_ascii_alphanumeric() {
                            // Allow ISO-8601 `T`/`t` ONLY when immediately followed by an ASCII digit.
                            (next_b == b'T' || next_b == b't')
                                && bytes.get(d_end + 1).is_some_and(u8::is_ascii_digit)
                        } else if next_b == sep
                            && bytes.get(d_end + 1).is_some_and(u8::is_ascii_digit)
                        {
                            // Reject part codes like `2023-05-24-01`, allow date ranges `2023-05-24-2023-05-26`.
                            starts_with_year_sep(bytes, d_end + 1, sep)
                        } else {
                            true
                        }
                    };
                    if d_end > d_start && trailing_ok {
                        if let (Ok(y), Ok(mo), Ok(d)) = (
                            s[i..i + 4].parse::<i32>(),
                            s[m_start..m_end].parse::<u32>(),
                            s[d_start..d_end].parse::<u32>(),
                        ) {
                            if is_valid_ymd(y, mo, d) {
                                let tm = extract_time_near_span(s, i, d_end);
                                let (h, mi) = tm.unwrap_or((0, 0));
                                return Some(((y, mo, d, h, mi), tm.is_some()));
                            }
                        }
                    }
                }
            }
            i += 1;
        }
    }

    // 2. CJK date format: `YYYY年M月D日` or `YYYY年M月D号` (supports pangu spacing and multiple `年`).
    for (y_pos, _) in s.match_indices('年') {
        let before_y_trimmed = s[..y_pos].trim_end();
        let y_digit_bytes = before_y_trimmed
            .as_bytes()
            .iter()
            .rev()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if y_digit_bytes != 4 {
            continue;
        }
        let y_start = before_y_trimmed.len() - 4;
        let y = match before_y_trimmed[y_start..].parse::<i32>() {
            Ok(v) => v,
            Err(_) => continue,
        };

        let after_y = &s[y_pos + '年'.len_utf8()..];
        let Some(m_pos) = after_y.find('月') else {
            continue;
        };
        let m_digits = after_y[..m_pos].trim();
        if m_digits.is_empty()
            || m_digits.len() > 2
            || !m_digits.bytes().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        let mo = match m_digits.parse::<u32>() {
            Ok(v) => v,
            Err(_) => continue,
        };

        let after_m_offset = y_pos + '年'.len_utf8() + m_pos + '月'.len_utf8();
        let after_m = &s[after_m_offset..];
        let leading_ws = after_m.len() - after_m.trim_start().len();
        let d_slice = &after_m[leading_ws..];
        let d_len = d_slice
            .as_bytes()
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if d_len == 0 || d_len > 2 {
            continue;
        }
        let after_d_raw = &d_slice[d_len..];
        let ws_before_delim = after_d_raw.len() - after_d_raw.trim_start().len();
        let after_d = &after_d_raw[ws_before_delim..];
        // Require explicit `日` or `号` delimiter so phrases like `"2026年5月8个苹果"` are rejected.
        let delim_len = if after_d.starts_with('日') {
            '日'.len_utf8()
        } else if after_d.starts_with('号') {
            '号'.len_utf8()
        } else {
            continue;
        };
        let d = match d_slice[..d_len].parse::<u32>() {
            Ok(v) => v,
            Err(_) => continue,
        };
        if !is_valid_ymd(y, mo, d) {
            continue;
        }

        let span_end = after_m_offset + leading_ws + d_len + ws_before_delim + delim_len;
        let tm = extract_time_near_span(s, y_start, span_end);
        let (h, mi) = tm.unwrap_or((0, 0));
        return Some(((y, mo, d, h, mi), tm.is_some()));
    }

    // 3. English month-name formats: e.g. `"1:56 pm on 8 May, 2023"`, `"May 8th, 2023"`, `"the 8th of May, 2023"`
    let tokens: Vec<&str> = s.split_whitespace().collect();
    for (idx, tok) in tokens.iter().enumerate() {
        // Pattern A: `D Month[,] YYYY` or `D of Month[,] YYYY`
        if let Some(mo) = parse_month_name(tok, EnglishPos::DayBeforeMonth) {
            if idx + 1 < tokens.len() {
                let day_idx = if idx >= 2 && tokens[idx - 1].eq_ignore_ascii_case("of") {
                    Some(idx - 2)
                } else if idx >= 1 {
                    Some(idx - 1)
                } else {
                    None
                };
                if let Some(di) = day_idx {
                    if let (Some(d), Some(y)) = (
                        parse_day_token(tokens[di], EnglishPos::DayBeforeMonth),
                        parse_year_token(tokens[idx + 1]),
                    ) {
                        if is_valid_ymd(y, mo, d) {
                            let tm = parse_time_around_tokens(&tokens, di, idx + 2);
                            let (h, mi) = tm.unwrap_or((0, 0));
                            return Some(((y, mo, d, h, mi), tm.is_some()));
                        }
                    }
                }
            }
        }
        // Pattern B: `Month D[,] YYYY`
        if let Some(mo) = parse_month_name(tok, EnglishPos::DayAfterMonth) {
            if idx + 2 < tokens.len() {
                if let (Some(d), Some(y)) = (
                    parse_day_token(tokens[idx + 1], EnglishPos::DayAfterMonth),
                    parse_year_token(tokens[idx + 2]),
                ) {
                    if is_valid_ymd(y, mo, d) {
                        let tm = parse_time_around_tokens(&tokens, idx, idx + 3);
                        let (h, mi) = tm.unwrap_or((0, 0));
                        return Some(((y, mo, d, h, mi), tm.is_some()));
                    }
                }
            }
        }
    }
    None
}

/// Look for a time expression in the tokens after the matched English date first, then before it
/// (e.g. `"Session 1:23 on 8 May, 2023 at 2:30 pm"` picks `14:30`, not `01:23`).
fn parse_time_around_tokens(
    tokens: &[&str],
    date_start: usize,
    date_end: usize,
) -> Option<(u32, u32)> {
    let tail_joined = tokens[date_end..].join(" ");
    let tail_toks = tokenize_for_time(&tail_joined);
    if let Some(hm) = parse_time_in_tokens(&tail_toks) {
        return Some(hm);
    }
    let head_joined = tokens[..date_start].join(" ");
    let head_toks = tokenize_for_time(&head_joined);
    parse_time_in_tokens(&head_toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leap_year_and_days_in_month_gregorian_rules() {
        assert!(!is_leap_year(1900));
        assert!(is_leap_year(2000));
        assert!(is_leap_year(2024));
        assert!(!is_leap_year(2023));
        assert!(!is_leap_year(2100));
        assert!(is_leap_year(2400));

        assert_eq!(days_in_month(2024, 2), 29);
        assert_eq!(days_in_month(2023, 2), 28);
        assert_eq!(days_in_month(1900, 2), 28);
        assert_eq!(days_in_month(2000, 2), 29);
        assert_eq!(days_in_month(2023, 4), 30);
        assert_eq!(days_in_month(2023, 12), 31);
        assert_eq!(days_in_month(2023, 0), 0);
        assert_eq!(days_in_month(2023, 13), 0);

        assert!(is_valid_ymd(2024, 2, 29));
        assert!(is_valid_ymd(2000, 2, 29));
        assert!(!is_valid_ymd(2023, 2, 29));
        assert!(!is_valid_ymd(2023, 2, 30));
        assert!(!is_valid_ymd(1900, 2, 29));
        assert!(!is_valid_ymd(2100, 2, 29));
        assert!(!is_valid_ymd(2023, 4, 31));
        assert!(!is_valid_ymd(1899, 12, 31));
        assert!(!is_valid_ymd(3000, 1, 1));
    }

    #[test]
    fn civil_date_roundtrip_and_weekday_monotonic_across_300_years() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(weekday_of(1970, 1, 1), Some(Weekday::Thu));

        // Known historical & benchmark dates
        assert_eq!(weekday_of(1900, 1, 1), Some(Weekday::Mon));
        assert_eq!(weekday_of(2000, 2, 29), Some(Weekday::Tue));
        assert_eq!(weekday_of(2023, 5, 8), Some(Weekday::Mon));
        assert_eq!(weekday_of(2023, 5, 24), Some(Weekday::Wed));
        assert_eq!(weekday_of(2023, 5, 28), Some(Weekday::Sun));
        assert_eq!(weekday_of(2023, 5, 29), Some(Weekday::Mon));
        assert_eq!(weekday_of(2023, 7, 20), Some(Weekday::Thu));
        assert_eq!(weekday_of(2024, 2, 29), Some(Weekday::Thu));
        assert_eq!(weekday_of(2024, 3, 1), Some(Weekday::Fri));
        assert_eq!(weekday_of(2026, 12, 20), Some(Weekday::Sun));
        assert_eq!(weekday_of(2023, 2, 29), None);

        // Exhaustive 300-year consecutive day walk (1900-01-01 through 2199-12-31)
        let mut expected_z = days_from_civil(1900, 1, 1);
        let cycle = [
            Weekday::Mon,
            Weekday::Tue,
            Weekday::Wed,
            Weekday::Thu,
            Weekday::Fri,
            Weekday::Sat,
            Weekday::Sun,
        ];
        let mut wd_idx = 0usize; // 1900-01-01 is Monday
        let mut total_days = 0u64;
        for y in 1900..=2199 {
            for mo in 1..=12 {
                for d in 1..=days_in_month(y, mo) {
                    let z = days_from_civil(y, mo, d);
                    assert_eq!(z, expected_z, "non-consecutive day at {y}-{mo:02}-{d:02}");
                    assert_eq!(civil_from_days(z), (y, mo, d));
                    assert_eq!(weekday_from_days(z), cycle[wd_idx]);
                    expected_z += 1;
                    wd_idx = (wd_idx + 1) % 7;
                    total_days += 1;
                }
            }
        }
        // 300 years: 75 multiples of 4 minus 1900 and 2100 = 73 leap years (2000 is leap)
        assert_eq!(total_days, 300 * 365 + 73);
    }

    #[test]
    fn standalone_pub_math_helpers_never_overflow_on_extreme_integers() {
        let _ = weekday_from_days(i64::MIN);
        let _ = weekday_from_days(i64::MAX);
        let _ = civil_from_days(i64::MIN);
        let _ = civil_from_days(i64::MAX);
        let _ = days_from_civil(i32::MIN, 1, 1);
        let _ = days_from_civil(i32::MAX, 12, 31);
        assert_eq!(prev_month_ym(i32::MIN, 1), (i32::MIN, 12));
        assert_eq!(next_month_ym(i32::MAX, 12), (i32::MAX, 1));
    }

    #[test]
    fn parse_iso_and_slash_dates_and_times() {
        assert_eq!(
            parse_event_time_key("2023/05/28 (Sun) 14:30"),
            Some((2023, 5, 28, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T10:30:00Z"),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T10:30:00.5Z"),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24t09:05:12.456+08:00"),
            Some((2023, 5, 24, 9, 5))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30+08:00"),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T10:30:00Z."),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T10:30:00+08:00."),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-28 10:00 am"),
            Some((2023, 5, 28, 10, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-28 2:30 pm"),
            Some((2023, 5, 28, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-28 12:00 am"),
            Some((2023, 5, 28, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-28 12:15 pm"),
            Some((2023, 5, 28, 12, 15))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 12:30 am."),
            Some((2023, 5, 24, 0, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 2:30pm."),
            Some((2023, 5, 24, 14, 30))
        );
        // Non-zero-padded slash/dash dates
        assert_eq!(
            parse_event_time_key("2023/5/8 09:00"),
            Some((2023, 5, 8, 9, 0))
        );
        assert_eq!(parse_event_time_key("2023-5-8"), Some((2023, 5, 8, 0, 0)));
        // Date ranges allowed while part codes rejected
        assert_eq!(
            parse_event_time_key("2023-05-24-2023-05-26"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(parse_event_time_key("2023-05-24-01"), None);
        assert_eq!(parse_event_time_key("v2023-05-24"), None);
        assert_eq!(parse_event_time_key("abc2023-05-24beta"), None);
        // Time appearing before date
        assert_eq!(
            parse_event_time_key("2:30 pm on 2023-05-24"),
            Some((2023, 5, 24, 14, 30))
        );
        // 24h time followed by English word "am" ("14:30 am I late?")
        assert_eq!(
            parse_event_time_key("2023-05-24 14:30 am I late?"),
            Some((2023, 5, 24, 14, 30))
        );
        // Leap day valid
        assert_eq!(
            parse_event_time_key("2024-02-29 23:59"),
            Some((2024, 2, 29, 23, 59))
        );
        // Invalid first date skipped when valid date follows
        assert_eq!(
            parse_event_time_key("invalid 2023-02-30 real 2023-03-01 08:15"),
            Some((2023, 3, 1, 8, 15))
        );
    }

    #[test]
    fn parse_time_ranges_and_timezone_bounds() {
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30-11:30"),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30–11:30"),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 8:00-9:00"),
            Some((2023, 5, 24, 8, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 2:00-3:30pm"),
            Some((2023, 5, 24, 14, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 2:00-2:30pm"),
            Some((2023, 5, 24, 14, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 12:00-12:30am"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 11:00-12:00pm"),
            Some((2023, 5, 24, 11, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24,14:30"),
            Some((2023, 5, 24, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24;14:30"),
            Some((2023, 5, 24, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30-11:30pm"),
            Some((2023, 5, 24, 22, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 11:00-1:00pm"),
            Some((2023, 5, 24, 11, 0))
        );
        // Valid extreme UTC offset +14:00 accepted; invalid +15:00 rejected
        assert_eq!(
            parse_event_time_key("2023-05-24T10:30:00+14:00"),
            Some((2023, 5, 24, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T10:30:00+15:00"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30-99:00"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30-foo"),
            Some((2023, 5, 24, 0, 0))
        );
    }

    #[test]
    fn parse_cjk_dates_fullwidth_punctuation_and_meridiem() {
        assert_eq!(
            parse_event_time_key("2026年5月8日 09:00"),
            Some((2026, 5, 8, 9, 0))
        );
        assert_eq!(
            parse_event_time_key("2026年12月18日 18:15"),
            Some((2026, 12, 18, 18, 15))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8号 下午2:30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 下午 2:30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 2:30 下午"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 (下午 2:30)"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日（周一）14:30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日(周一)14:30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日，14:30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 14：30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 下午14:30"),
            Some((2026, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 晚上20:30"),
            Some((2026, 5, 8, 20, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 凌晨0:30"),
            Some((2026, 5, 8, 0, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 凌晨12:15"),
            Some((2026, 5, 8, 0, 15))
        );
        // Pangu spacing in CJK dates
        assert_eq!(
            parse_event_time_key("2026 年 5 月 8 日 09:30"),
            Some((2026, 5, 8, 9, 30))
        );
        // Earlier `年` char in prose before real date
        assert_eq!(
            parse_event_time_key("去年复盘 2026年5月8日 09:30"),
            Some((2026, 5, 8, 9, 30))
        );
        // Contradictory CJK meridiem rejected (time falls back to 00:00)
        assert_eq!(
            parse_event_time_key("2026年5月8日 上午14:30"),
            Some((2026, 5, 8, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 上午 14:30"),
            Some((2026, 5, 8, 0, 0))
        );
        // Reject invalid CJK dates and non-date counters
        assert_eq!(parse_event_time_key("2023年2月29日"), None);
        assert_eq!(parse_event_time_key("2023年4月31日"), None);
        assert_eq!(parse_event_time_key("2026年5月8个苹果"), None);
        assert_eq!(parse_event_time_key("2026年5月"), None);
        assert_eq!(parse_event_time_key("12026年5月8日"), None);
    }

    #[test]
    fn parse_english_month_name_dates_ordinals_and_proximity() {
        assert_eq!(
            parse_event_time_key("1:56 pm on 8 May, 2023"),
            Some((2023, 5, 8, 13, 56))
        );
        assert_eq!(
            parse_event_time_key("1:56pm on 8 May, 2023"),
            Some((2023, 5, 8, 13, 56))
        );
        assert_eq!(
            parse_event_time_key("1:56 p.m. on 8th May, 2023"),
            Some((2023, 5, 8, 13, 56))
        );
        assert_eq!(
            parse_event_time_key("May 8, 2023 at 1:56 pm."),
            Some((2023, 5, 8, 13, 56))
        );
        assert_eq!(
            parse_event_time_key("May 8, 2023 (2:30 pm)."),
            Some((2023, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("May 8, 2023: meeting"),
            Some((2023, 5, 8, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("Session 1:23 on 8 May, 2023 at 2:30 pm"),
            Some((2023, 5, 8, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("May 8, 2023"),
            Some((2023, 5, 8, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("May 21st, 2023 at 9:05am"),
            Some((2023, 5, 21, 9, 5))
        );
        assert_eq!(
            parse_event_time_key("Sept. 3rd, 2024 (10:30 am)"),
            Some((2024, 9, 3, 10, 30))
        );
        assert_eq!(
            parse_event_time_key("February 29, 2024"),
            Some((2024, 2, 29, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("the 8th of May, 2023 at 12:00:00 pm"),
            Some((2023, 5, 8, 12, 0))
        );
        // All 12 months (full & abbreviated, case-insensitive)
        for (idx, name) in [
            "January",
            "Feb.",
            "MAR",
            "April",
            "May",
            "Jun",
            "July",
            "Aug.",
            "September",
            "Oct",
            "Nov.",
            "December",
        ]
        .iter()
        .enumerate()
        {
            let expected_mo = (idx + 1) as u32;
            assert_eq!(
                parse_event_time_key(&format!("{name} 15, 2025")),
                Some((2025, expected_mo, 15, 0, 0)),
                "failed month {name}"
            );
        }
    }

    #[test]
    fn parse_time_edge_cases_and_iso_boundaries() {
        assert_eq!(
            parse_event_time_key("[2023-05-24] 14:30"),
            Some((2023, 5, 24, 14, 30))
        );
        assert_eq!(
            parse_event_time_key("(2023/05/24) (09:05)"),
            Some((2023, 5, 24, 9, 5))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T00:00:00-0500"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24T23:59:59UTC"),
            Some((2023, 5, 24, 23, 59))
        );
        assert_eq!(
            parse_event_time_key("1900-01-01 00:00"),
            Some((1900, 1, 1, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2999-12-31 23:59"),
            Some((2999, 12, 31, 23, 59))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 晚上8:30"),
            Some((2026, 5, 8, 20, 30))
        );
        assert_eq!(
            parse_event_time_key("2026年5月8日 上午9:05"),
            Some((2026, 5, 8, 9, 5))
        );
        // Mixed separators rejected
        assert_eq!(parse_event_time_key("2023-05/24"), None);
        assert_eq!(parse_event_time_key("2023/05-24"), None);
        // Invalid hours/minutes/conflicting meridiems fall back to (0, 0)
        assert_eq!(
            parse_event_time_key("2023-05-24 24:00"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:60"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 上午2:30pm"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(format_iso_date(2023, 5, 8), "2023-05-08");
        assert_eq!(Weekday::Mon.full_name(), "Monday");
        assert_eq!(Weekday::Sun.full_name(), "Sunday");
    }

    #[test]
    fn rejects_invalid_calendar_dates_false_positives_and_utf8_fuzz() {
        // Invalid calendar days across all 3 branches
        assert_eq!(parse_event_time_key("2023-02-29"), None);
        assert_eq!(parse_event_time_key("2023-02-30"), None);
        assert_eq!(parse_event_time_key("2023-04-31"), None);
        assert_eq!(parse_event_time_key("1900-02-29"), None);
        assert_eq!(parse_event_time_key("2100-02-29"), None);
        assert_eq!(parse_event_time_key("31 April 2023"), None);
        assert_eq!(parse_event_time_key("February 29, 2023"), None);

        // Digit-boundary & year-range rejections
        assert_eq!(parse_event_time_key("12023-05-24"), None);
        assert_eq!(parse_event_time_key("2023-05-249"), None);
        assert_eq!(parse_event_time_key("12023-05-249"), None);
        assert_eq!(parse_event_time_key("0000-01-01"), None);
        assert_eq!(parse_event_time_key("9999-12-31"), None);

        // Month-only / year-only & punctuation-separated numbers must NEVER fabricate a day
        assert_eq!(parse_event_time_key("2023-05"), None);
        assert_eq!(parse_event_time_key("2023"), None);
        assert_eq!(parse_event_time_key("May 2023"), None);
        assert_eq!(parse_event_time_key("Session 2: May 2023"), None);
        assert_eq!(parse_event_time_key("Session 2, May 2023"), None);
        assert_eq!(parse_event_time_key("See Section 2. May 2023"), None);
        assert_eq!(parse_event_time_key("Version 2; May 2023"), None);
        assert_eq!(parse_event_time_key("(2) May 2023"), None);
        assert_eq!(parse_event_time_key("[2] May 2023"), None);
        assert_eq!(parse_event_time_key("In May; 8 2023"), None);
        assert_eq!(parse_event_time_key("(May) 8 2023"), None);
        assert_eq!(parse_event_time_key("Q2 May 2023"), None);
        assert_eq!(parse_event_time_key("v2 May 2023"), None);
        assert_eq!(parse_event_time_key("8 May 2023-beta"), None);
        assert_eq!(parse_event_time_key("8 May v2023"), None);

        // Non-month words sharing 3-letter prefixes
        assert_eq!(parse_event_time_key("8 market 2023"), None);
        assert_eq!(parse_event_time_key("8 maybe 2023"), None);
        assert_eq!(parse_event_time_key("junior 8 2023"), None);
        assert_eq!(parse_event_time_key("separate 12 2023"), None);
        assert_eq!(parse_event_time_key("decision 4 2023"), None);

        // Time-only / garbage
        assert_eq!(parse_event_time_key(""), None);
        assert_eq!(parse_event_time_key("   "), None);
        assert_eq!(parse_event_time_key("9am–10am a中b Q1—Q2"), None);

        // Adversarial UTF-8 / multi-byte emoji boundary inputs must never panic
        for sample in [
            "😀",
            "1😀",
            "12😀st May 2023",
            "2023-05-24😀12:34",
            "12:34😀",
            "12:34:56.😀",
            "🎉年🎉月🎉日",
            "2023年😀月1日",
            "May 😀th, 2023",
            "+-:/T年😀",
        ] {
            let _ = parse_event_time_key(sample);
            let _ = build_calendar_anchor(sample);
        }
        assert_eq!(
            parse_event_time_key("🎉2023-05-24🎉 12:30"),
            Some((2023, 5, 24, 12, 30))
        );

        // Invalid time parts fall back to (0, 0) instead of fabricating bad hour/minute
        assert_eq!(
            parse_event_time_key("2023-05-24 ratio 2:3"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 14:30:99"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 14:30pm"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 0:30am"),
            Some((2023, 5, 24, 0, 0))
        );
        assert_eq!(
            parse_event_time_key("2023-05-24 10:30foo"),
            Some((2023, 5, 24, 0, 0))
        );
    }

    #[test]
    fn calendar_anchor_handles_leap_century_year_rollover_and_prior_7_days() {
        // Leap year boundary: 2024-03-01 -> yesterday is 2024-02-29 (Thu), prior 7 excludes day 0
        let leap_anchor = build_calendar_anchor("2024-03-01").expect("valid leap anchor");
        assert!(leap_anchor.contains("-> 2024-03-01 (Fri)."));
        assert!(leap_anchor.contains("yesterday=2024-02-29 (Thu), tomorrow=2024-03-02 (Sat)"));
        assert!(leap_anchor.contains(
            "prior 7 days: Thu=2024-02-29, Wed=2024-02-28, Tue=2024-02-27, Mon=2024-02-26, Sun=2024-02-25, Sat=2024-02-24, Fri=2024-02-23"
        ));
        assert!(leap_anchor.contains("last_month=2024-02, next_month=2024-04"));

        // Non-leap & century boundaries
        let non_leap = build_calendar_anchor("2023-03-01").expect("valid non-leap anchor");
        assert!(non_leap.contains("-> 2023-03-01 (Wed)."));
        assert!(non_leap.contains("yesterday=2023-02-28 (Tue)"));

        let c1900 = build_calendar_anchor("1900-03-01").expect("1900-03-01 anchor");
        assert!(c1900.contains("yesterday=1900-02-28 (Wed)"));
        let c2000 = build_calendar_anchor("2000-03-01").expect("2000-03-01 anchor");
        assert!(c2000.contains("yesterday=2000-02-29 (Tue)"));
        let c2100 = build_calendar_anchor("2100-03-01").expect("2100-03-01 anchor");
        assert!(c2100.contains("yesterday=2100-02-28 (Sun)"));

        // Year rollover: Jan 1 & Dec 31
        let jan1 = build_calendar_anchor("2024-01-01").expect("jan1 anchor");
        assert!(jan1.contains("-> 2024-01-01 (Mon)."));
        assert!(jan1.contains("yesterday=2023-12-31 (Sun), tomorrow=2024-01-02 (Tue)"));
        assert!(jan1.contains("last_month=2023-12, next_month=2024-02"));

        let dec31 = build_calendar_anchor("2023-12-31").expect("dec31 anchor");
        assert!(dec31.contains("-> 2023-12-31 (Sun)."));
        assert!(dec31.contains("yesterday=2023-12-30 (Sat), tomorrow=2024-01-01 (Mon)"));
        assert!(dec31.contains("last_month=2023-11, next_month=2024-01"));

        // LoCoMo timestamp without weekday
        let locomo = build_calendar_anchor("1:56 pm on 8 May, 2023").expect("locomo anchor");
        assert!(locomo.contains("-> 2023-05-08 (Mon)."));
        assert!(locomo.contains("yesterday=2023-05-07 (Sun), tomorrow=2023-05-09 (Tue)"));

        // Invalid / partial timestamps return None
        assert_eq!(build_calendar_anchor("2023-02-30"), None);
        assert_eq!(build_calendar_anchor("Session 2: May 2023"), None);
        assert_eq!(build_calendar_anchor("Session 2, May 2023"), None);
        assert_eq!(build_calendar_anchor("2023-05"), None);
    }

    #[test]
    fn parse_precision_and_same_day_is_strictly_older_semantics() {
        let d_only = parse_event_time_key_with_precision("2026-01-01").unwrap();
        assert_eq!(d_only, ((2026, 1, 1, 0, 0), false));

        let d_mid = parse_event_time_key_with_precision("2026-01-01 00:00").unwrap();
        assert_eq!(d_mid, ((2026, 1, 1, 0, 0), true));

        let d_pm = parse_event_time_key_with_precision("2026-01-01 14:30").unwrap();
        assert_eq!(d_pm, ((2026, 1, 1, 14, 30), true));

        let cjk_only = parse_event_time_key_with_precision("2026年1月1日").unwrap();
        assert_eq!(cjk_only, ((2026, 1, 1, 0, 0), false));
        let cjk_mid = parse_event_time_key_with_precision("2026年1月1日 00:00").unwrap();
        assert_eq!(cjk_mid, ((2026, 1, 1, 0, 0), true));

        let en_only = parse_event_time_key_with_precision("May 8, 2023").unwrap();
        assert_eq!(en_only, ((2023, 5, 8, 0, 0), false));
        let en_mid = parse_event_time_key_with_precision("12:00 am on 8 May, 2023").unwrap();
        assert_eq!(en_mid, ((2023, 5, 8, 0, 0), true));

        // Same-day date-only must NOT be considered strictly older than same-day clock time!
        assert!(!is_strictly_older(d_only, d_pm));
        assert!(!is_strictly_older(d_pm, d_only));
        // Explicit midnight IS strictly older than same-day 14:30!
        assert!(is_strictly_older(d_mid, d_pm));
        assert!(!is_strictly_older(d_pm, d_mid));
        // Strictly earlier calendar day IS always strictly older regardless of time precision!
        let prev_day = parse_event_time_key_with_precision("2025-12-31 23:59").unwrap();
        assert!(is_strictly_older(prev_day, d_only));
        assert!(!is_strictly_older(d_only, prev_day));

        // Space-separated trailing `am`/`pm` after noon/midnight-crossing ranges must respect same_period!
        let noon_cross = parse_event_time_key_with_precision("2023-05-24 11:00-12:00 pm").unwrap();
        assert_eq!(noon_cross, ((2023, 5, 24, 11, 0), true));
        let afternoon_cross =
            parse_event_time_key_with_precision("2023-05-24 11:00-1:00 pm").unwrap();
        assert_eq!(afternoon_cross, ((2023, 5, 24, 11, 0), true));
        let same_pm = parse_event_time_key_with_precision("2023-05-24 2:00-3:30 pm").unwrap();
        assert_eq!(same_pm, ((2023, 5, 24, 14, 0), true));
        let cjk_prefix_range =
            parse_event_time_key_with_precision("2023年5月24日 下午 2:00-3:30").unwrap();
        assert_eq!(cjk_prefix_range, ((2023, 5, 24, 14, 0), true));
    }

    #[test]
    fn calendar_anchor_extended_horizons_and_extract_query_date_ranges() {
        let anchor = build_calendar_anchor("2023-05-08").unwrap();
        assert!(anchor.contains("last_week=2023-05-01..2023-05-07"));
        assert!(anchor.contains("7d_ago=2023-05-01"));
        assert!(anchor.contains("14d_ago=2023-04-24"));
        assert!(anchor.contains("last_year=2022"));
        assert!(anchor.contains("next 7 days:"));
        assert!(anchor.contains("Tue=2023-05-09"));

        // Leading `(Current date: ...)` wrapper MUST be ignored (no false date injection!)
        assert!(
            extract_query_date_ranges("(Current date: 2023-05-30) What is my favorite restaurant?")
                .is_empty(),
            "leading Current date wrapper must never trigger date injection"
        );
        assert!(
            extract_query_date_ranges("[Current date: 2023/05/30 (Tue) 14:00] How many cats do I own?")
                .is_empty()
        );
        // Bare year without month/day must return empty (too broad)
        assert!(extract_query_date_ranges("What did I do in 2023?").is_empty());

        // Exact date -> ±7 days
        let exact = extract_query_date_ranges(
            "(Current date: 2023-10-01) What happened on 2023-05-15 at the gala?",
        );
        let d_15 = days_from_civil(2023, 5, 15);
        assert_eq!(exact, vec![(d_15 - 7, d_15 + 7)]);

        // English Month YYYY -> [month_start - 3, month_end + 7]
        let may = extract_query_date_ranges("What trips did Melanie take in May 2023?");
        assert_eq!(
            may,
            vec![(days_from_civil(2023, 5, 1) - 3, days_from_civil(2023, 5, 31) + 7)]
        );

        // CJK YYYY年M月 + ISO YYYY-MM
        let cjk_m = extract_query_date_ranges("我在2023年2月做了什么？");
        assert_eq!(
            cjk_m,
            vec![(days_from_civil(2023, 2, 1) - 3, days_from_civil(2023, 2, 28) + 7)]
        );
        let iso_m = extract_query_date_ranges("Events during 2024-02 please");
        assert_eq!(
            iso_m,
            vec![(days_from_civil(2024, 2, 1) - 3, days_from_civil(2024, 2, 29) + 7)]
        );

        // Overlapping date ranges merge cleanly
        let merged = extract_query_date_ranges("Compare 2023-05-10 and 2023-05-16 events");
        assert_eq!(
            merged,
            vec![(days_from_civil(2023, 5, 10) - 7, days_from_civil(2023, 5, 16) + 7)]
        );

        // Nested parens in LongMemEval `(Current date: 2023/05/30 (Tue) 23:40)` must strip cleanly
        assert!(extract_query_date_ranges(
            "(Current date: 2023/05/30 (Tue) 23:40) What is my favorite restaurant?"
        )
        .is_empty());
        assert!(extract_query_date_ranges(
            "(Current date: (Tue) 2023/05/30) How many cats do I own?"
        )
        .is_empty());

        // Invalid D Month YYYY must NOT fall back to full month; mixed separators/codes rejected
        assert!(extract_query_date_ranges("What happened on 29 February 2023?").is_empty());
        assert!(extract_query_date_ranges("2023-05/24").is_empty());
        assert!(extract_query_date_ranges("RFC 2023-4 and 2023-05_rc1 and 2023-05.1").is_empty());

        // Quoted exact dates stay ±7d (never downgraded to full month); CJK YYYY年M月 followed by count works
        let quoted = extract_query_date_ranges("What happened on \"8 May 2023\"?");
        let d_may8 = days_from_civil(2023, 5, 8);
        assert_eq!(quoted, vec![(d_may8 - 7, d_may8 + 7)]);
        let cjk_count = extract_query_date_ranges("我在2023年5月3次去东京");
        assert_eq!(
            cjk_count,
            vec![(days_from_civil(2023, 5, 1) - 3, days_from_civil(2023, 5, 31) + 7)]
        );
        assert!(extract_query_date_ranges("2023年2月30日发生了什么").is_empty());
    }
}
