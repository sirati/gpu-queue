//! Unified compact (`<= 5` ASCII symbols) and detailed hover-tooltip duration formatting
//! shared across all tabs of `gpu-run status --live`.

const MINUTE: u64 = 60;
const HOUR: u64 = 3_600;
const DAY: u64 = 86_400;
const MONTH: u64 = 30 * 86_400;

/// Formats a duration in seconds using **at most 5 ASCII symbols** for live TUI cells:
/// - `< 1m`: `0s`..`59s`
/// - `1m..10m`: `1m00s`..`9m59s` (e.g. `61s -> "1m01s"`)
/// - `10m..1h`: `10m00`..`59m59` (`XXmXX`)
/// - `1h..10h`: `1h00m`..`9h59m`
/// - `10h..1d`: `10h00`..`23h59` (`XXhXX`)
/// - `1d..10d`: `1d00h`..`9d23h`
/// - `10d..1M`: `10d00`..`29d23` (`XXdXX`)
/// - `1M..10M`: `1M00d`..`9M29d`
/// - `10M..100M`: `10M00`..`99M29` (`XXMXX`)
/// - `100M..1000M`: `100M`..`999M`
/// - `>= 1000M`: `>999M`
pub fn compact_5(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "0s".into();
    }
    let total = secs.round() as u64;
    if total < MINUTE {
        format!("{total}s")
    } else if total < HOUR {
        let m = total / MINUTE;
        let s = total % MINUTE;
        if m < 10 {
            format!("{m}m{s:02}s")
        } else {
            format!("{m}m{s:02}")
        }
    } else if total < DAY {
        let h = total / HOUR;
        let m = (total % HOUR) / MINUTE;
        if h < 10 {
            format!("{h}h{m:02}m")
        } else {
            format!("{h}h{m:02}")
        }
    } else if total < MONTH {
        let d = total / DAY;
        let h = (total % DAY) / HOUR;
        if d < 10 {
            format!("{d}d{h:02}h")
        } else {
            format!("{d}d{h:02}")
        }
    } else {
        let mo = total / MONTH;
        let d = (total % MONTH) / DAY;
        if mo < 10 {
            format!("{mo}M{d:02}d")
        } else if mo < 100 {
            format!("{mo}M{d:02}")
        } else if mo < 1_000 {
            format!("{mo}M")
        } else {
            ">999M".into()
        }
    }
}

/// Formats a duration in seconds in detailed `#M #d Xh#Xm#Xs` form for hover tooltips,
/// omitting any leading zero units (e.g. `61s -> "1m01s"`, `91381s -> "1d 1h23m01s"`).
pub fn detailed(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "0s".into();
    }
    if secs < 0.95 {
        return if secs >= 0.05 {
            format!("{secs:.1}s")
        } else {
            "0s".into()
        };
    }
    let total = secs.round() as u64;
    let months = total / MONTH;
    let days = (total % MONTH) / DAY;
    let hours = (total % DAY) / HOUR;
    let mins = (total % HOUR) / MINUTE;
    let s = total % MINUTE;
    if months > 0 {
        format!("{months}M {days}d {hours}h{mins:02}m{s:02}s")
    } else if days > 0 {
        format!("{days}d {hours}h{mins:02}m{s:02}s")
    } else if hours > 0 {
        format!("{hours}h{mins:02}m{s:02}s")
    } else if mins > 0 {
        format!("{mins}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

/// Parses a `compact_5` (or `detailed` / legacy `"12.3s"`) duration string back into seconds
/// for color-threshold styling (e.g. `NoVram` / `NoUtil` and rental waste columns).
pub fn parse_compact_secs(cell: &str) -> Option<f64> {
    let s = cell.trim();
    if s.is_empty() {
        return None;
    }
    if s == ">999M" {
        return Some((1_000 * MONTH) as f64);
    }
    if let Some((mo_str, rest)) = s.split_once('M') {
        let mo: u64 = mo_str.trim().parse().ok()?;
        let rest = rest.trim();
        let rem = if rest.is_empty() {
            0.0
        } else if let Some(d_str) = rest.strip_suffix('d') {
            let d: u64 = d_str.trim().parse().ok()?;
            (d as f64) * (DAY as f64)
        } else if rest.contains('d') {
            parse_compact_secs(rest)?
        } else {
            let d: u64 = rest.parse().ok()?;
            (d as f64) * (DAY as f64)
        };
        return Some((mo as f64) * (MONTH as f64) + rem);
    }
    if let Some((d_str, rest)) = s.split_once('d') {
        let d: u64 = d_str.trim().parse().ok()?;
        let rest = rest.trim();
        let rem = if rest.is_empty() {
            0.0
        } else if let Some(h_str) = rest.strip_suffix('h') {
            let h: u64 = h_str.trim().parse().ok()?;
            (h as f64) * (HOUR as f64)
        } else if rest.contains('h') {
            parse_compact_secs(rest)?
        } else {
            let h: u64 = rest.parse().ok()?;
            (h as f64) * (HOUR as f64)
        };
        return Some((d as f64) * (DAY as f64) + rem);
    }
    if let Some((h_str, rest)) = s.split_once('h') {
        let h: u64 = h_str.trim().parse().ok()?;
        let rest = rest.trim();
        let rem = if rest.is_empty() {
            0.0
        } else if rest.contains('m') {
            parse_compact_secs(rest)?
        } else {
            let m: u64 = rest.parse().ok()?;
            (m as f64) * (MINUTE as f64)
        };
        return Some((h as f64) * (HOUR as f64) + rem);
    }
    if let Some((m_str, rest)) = s.split_once('m') {
        let m: u64 = m_str.trim().parse().ok()?;
        let rest = rest.trim();
        let rem = if rest.is_empty() {
            0.0
        } else {
            let sec_str = rest.strip_suffix('s').unwrap_or(rest).trim();
            let sec: u64 = sec_str.parse().ok()?;
            sec as f64
        };
        return Some((m as f64) * (MINUTE as f64) + rem);
    }
    if let Some(sec_str) = s.strip_suffix('s') {
        let trimmed = sec_str.trim();
        if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            let val: f64 = trimmed.parse().ok()?;
            if val.is_finite() && val >= 0.0 {
                return Some(val);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_5_covers_every_boundary_within_five_ascii_symbols() {
        let cases = [
            (f64::NAN, "0s"),
            (f64::INFINITY, "0s"),
            (f64::NEG_INFINITY, "0s"),
            (-42.0, "0s"),
            (0.0, "0s"),
            (0.4, "0s"),
            (0.6, "1s"),
            (59.4, "59s"),
            (59.6, "1m00s"),
            (60.0, "1m00s"),
            (61.0, "1m01s"),
            (599.0, "9m59s"),
            (600.0, "10m00"),
            (601.0, "10m01"),
            (3_599.0, "59m59"),
            (3_599.6, "1h00m"),
            (3_600.0, "1h00m"),
            (3_660.0, "1h01m"),
            (35_999.0, "9h59m"),
            (36_000.0, "10h00"),
            (36_600.0, "10h10"),
            (86_399.0, "23h59"),
            (86_400.0, "1d00h"),
            (90_000.0, "1d01h"),
            (863_999.0, "9d23h"),
            (864_000.0, "10d00"),
            (867_600.0, "10d01"),
            (2_591_999.0, "29d23"),
            (2_592_000.0, "1M00d"),
            (2_678_400.0, "1M01d"),
            (25_919_999.0, "9M29d"),
            (25_920_000.0, "10M00"),
            (26_006_400.0, "10M01"),
            (259_199_999.0, "99M29"),
            (259_200_000.0, "100M"),
            ((999 * MONTH) as f64, "999M"),
            ((1_000 * MONTH) as f64, ">999M"),
            ((10_000 * MONTH) as f64, ">999M"),
            (1e30, ">999M"),
        ];
        for (secs, expected) in cases {
            let got = compact_5(secs);
            assert_eq!(got, expected, "compact_5({secs})");
            assert!(
                got.is_ascii() && got.len() <= 5,
                "compact_5({secs}) = {got:?} exceeded 5 ASCII chars"
            );
        }
    }

    #[test]
    fn detailed_formats_without_leading_zero_prefixes() {
        assert_eq!(detailed(f64::NAN), "0s");
        assert_eq!(detailed(f64::INFINITY), "0s");
        assert_eq!(detailed(-3.0), "0s");
        assert_eq!(detailed(0.0), "0s");
        assert_eq!(detailed(0.04), "0s");
        assert_eq!(detailed(0.05), "0.1s");
        assert_eq!(detailed(0.4), "0.4s");
        assert_eq!(detailed(0.94), "0.9s");
        assert_eq!(detailed(0.95), "1s");
        assert_eq!(detailed(5.0), "5s");
        assert_eq!(detailed(61.0), "1m01s");
        assert_eq!(detailed(601.0), "10m01s");
        assert_eq!(detailed(3_661.0), "1h01m01s");
        assert_eq!(detailed(91_381.0), "1d 1h23m01s");
        assert_eq!(detailed(MONTH as f64), "1M 0d 0h00m00s");
        assert_eq!(
            detailed((2 * MONTH + 3 * DAY + 4 * HOUR + 5 * MINUTE + 6) as f64),
            "2M 3d 4h05m06s"
        );
    }

    #[test]
    fn parse_compact_secs_roundtrips_compact_legacy_and_detailed_values() {
        assert_eq!(parse_compact_secs("0s"), Some(0.0));
        assert_eq!(parse_compact_secs("0.0s"), Some(0.0));
        assert_eq!(parse_compact_secs("12.3s"), Some(12.3));
        assert_eq!(parse_compact_secs("4 s"), Some(4.0));
        assert_eq!(parse_compact_secs("42s"), Some(42.0));
        assert_eq!(parse_compact_secs("1m01s"), Some(61.0));
        assert_eq!(parse_compact_secs("10m00"), Some(600.0));
        assert_eq!(parse_compact_secs("17m00"), Some(1_020.0));
        assert_eq!(parse_compact_secs("1h05m"), Some(3_900.0));
        assert_eq!(parse_compact_secs("12h05"), Some(43_500.0));
        assert_eq!(parse_compact_secs("1d02h"), Some(93_600.0));
        assert_eq!(parse_compact_secs("14d03"), Some(1_220_400.0));
        assert_eq!(parse_compact_secs("1M02d"), Some((MONTH + 2 * DAY) as f64));
        assert_eq!(parse_compact_secs("10M02"), Some((10 * MONTH + 2 * DAY) as f64));
        assert_eq!(parse_compact_secs("100M"), Some((100 * MONTH) as f64));
        assert!(parse_compact_secs(">999M").unwrap() >= (1_000 * MONTH) as f64);
        assert_eq!(parse_compact_secs("1d 1h23m01s"), Some(91_381.0));
        assert_eq!(parse_compact_secs("1M 0d 0h00m00s"), Some(MONTH as f64));
        assert_eq!(parse_compact_secs("-"), None);
        assert_eq!(parse_compact_secs(""), None);
        assert_eq!(parse_compact_secs("42"), None);
        assert_eq!(parse_compact_secs("99%"), None);
        assert_eq!(parse_compact_secs("-5s"), None);
    }
}
