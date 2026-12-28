// Major faults require I/O. Track llama separately so a busy unrelated process
// cannot trigger the Local AI warning. No privileged helper is needed.
use super::{dirs, read, Instant, Path, PathBuf};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Faults {
    system: Option<(Instant, u64)>,
    scan: Option<Instant>,
    workers: BTreeMap<PathBuf, Option<(Instant, u64, u64)>>,
    high_since: Option<Instant>,
}

fn major(text: &str) -> Option<u64> {
    text.lines()
        .find_map(|s| s.strip_prefix("pgmajfault "))?
        .trim()
        .parse()
        .ok()
}

// comm may itself contain spaces and closing parentheses. Fields 12 and 22
// are majflt (excluding children) and process start time in clock ticks.
fn worker(text: &str) -> Option<(u64, u64)> {
    let (name, rest) = text.rsplit_once(')')?;
    if name.split_once('(')?.1 != "llama-server" {
        return None;
    }
    let mut fields = rest.split_whitespace();
    let faults = fields.nth(9)?.parse().ok()?;
    Some((fields.nth(9)?.parse().ok()?, faults))
}

fn rate(now: Instant, count: u64, old: (Instant, u64)) -> Option<f64> {
    let dt = now.checked_duration_since(old.0)?.as_secs_f64();
    (dt > 0.).then_some(count.checked_sub(old.1)? as f64 / dt)
}

impl Faults {
    fn sustained(&mut self, now: Instant, value: Option<f64>) -> bool {
        if value.is_some_and(|v| v >= 100.) {
            now.duration_since(*self.high_since.get_or_insert(now))
                .as_secs_f64()
                >= 2.
        } else {
            self.high_since = None;
            false
        }
    }

    pub(super) fn poll(
        &mut self,
        now: Instant,
        pressure: bool,
        ai: bool,
    ) -> (Option<f64>, Option<f64>, bool) {
        let old = self.system.take();
        let global = if pressure {
            read("/proc/vmstat").and_then(|s| major(&s)).and_then(|v| {
                self.system = Some((now, v));
                rate(now, v, old?)
            })
        } else {
            None
        };
        if !ai {
            self.scan = None;
            self.workers.clear();
            self.high_since = None;
            return (global, None, false);
        }
        // Discover infrequently. Between scans read only one stat per known PID.
        if self
            .scan
            .is_none_or(|t| now.duration_since(t).as_secs() >= 10)
        {
            self.scan = Some(now);
            for dir in dirs("/proc").filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|s| s.parse::<u32>().is_ok())
            }) {
                if read(dir.join("comm")).as_deref() == Some("llama-server") {
                    self.workers.entry(dir.join("stat")).or_default();
                }
            }
        }
        let mut total = None;
        self.workers.retain(|path, prev| {
            let Some((start, v)) = read(Path::new(path)).and_then(|s| worker(&s)) else {
                return false;
            };
            if let Some((t, id, last)) = prev.replace((now, start, v)) {
                if id == start {
                    if let Some(r) = rate(now, v, (t, last)) {
                        *total.get_or_insert(0.) += r;
                    }
                }
            }
            true
        });
        (global, total, self.sustained(now, total))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn counters_and_warning() {
        assert_eq!(major("pgfault 30\npgmajfault 8\n"), Some(8));
        assert_eq!(
            worker("42 (llama-server) R 4 5 6 7 8 9 10 11 123 13 14 15 16 17 18 19 20 21 999"),
            Some((999, 123))
        );
        assert_eq!(worker("42 (other) R"), None);
        let t = Instant::now();
        let later = t + Duration::from_secs(2);
        assert_eq!(rate(later, 310, (t, 10)), Some(150.));
        assert_eq!(rate(later, 1, (t, 10)), None);
        assert_eq!(rate(t, 10, (t, 10)), None);
        let mut f = Faults::default();
        assert!(!f.sustained(t, Some(500.)));
        assert!(f.sustained(later, Some(100.)));
        assert!(!f.sustained(later, None));
        assert!(!f.sustained(later, Some(500.)));
    }
}
