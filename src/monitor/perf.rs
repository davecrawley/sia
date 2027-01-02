// Manage the optional performance helper separately from the unprivileged viewer.
use super::*;
use sia::counters::*;
use std::{
    io::{Read, Write},
    process::{Child, Command, Stdio},
    time::Duration,
};

const HELPER: &str = "/usr/local/libexec/sia-perf";

pub(super) struct Helper(Child);
impl Drop for Helper {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Helper {
    fn start() -> Option<Self> {
        Self::launch("--pipe")
    }
    pub(super) fn launch(mode: &str) -> Option<Self> {
        // Keep existing administrator-managed installations working.
        let helper = [
            HELPER,
            "/usr/libexec/sia-analyzer-perf",
            "/usr/libexec/sia-perf",
        ].into_iter().find(|p| Path::new(p).is_file())?;
        if !cfg!(target_os = "linux") || !Path::new(helper).is_file() {
            return None;
        }
        Command::new(helper)
            .arg(mode)
            .env_clear()
            .current_dir("/")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()
            .map(Self)
    }
    #[cfg(target_os = "linux")]
    pub(super) fn read(&mut self, mask: u8) -> Option<Values> {
        use std::os::fd::AsRawFd;
        self.0.stdin.as_mut()?.write_all(&[mask]).ok()?;
        let pipe = self.0.stdout.as_mut()?;
        let mut fd = libc::pollfd {
            fd: pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let deadline = Instant::now() + Duration::from_millis(150);
        let mut packet = [0; 48];
        let mut filled = 0;
        while filled < packet.len() {
            let left = deadline.checked_duration_since(Instant::now())?;
            let millis = left.as_nanos().div_ceil(1_000_000) as i32;
            // SAFETY: fd is one initialized pollfd borrowing the live pipe.
            let ready = unsafe { libc::poll(&mut fd, 1, millis) };
            if ready < 0
                && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            }
            if ready != 1 || fd.revents & libc::POLLIN == 0 {
                return None;
            }
            match pipe.read(&mut packet[filled..]) {
                Ok(0) => return None,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        }
        Some(std::array::from_fn(|i| {
            let v = f64::from_le_bytes(packet[i * 8..i * 8 + 8].try_into().unwrap());
            (v.is_finite() && v >= 0.).then_some(v)
        }))
    }
    #[cfg(not(target_os = "linux"))]
    pub(super) fn read(&mut self, _: u8) -> Option<Values> {
        None
    }
}
#[derive(Default)]
pub(super) struct Counters {
    pub(super) mbps: Option<f64>,
    engine: Engine,
    helper: Option<Helper>,
    retry_at: Option<Instant>,
    failures: u8,
    supported: Option<(bool, bool)>,
    pub(super) values: [Option<f64>; 2],
}
impl Counters {
    fn sample(&mut self, mask: u8, now: Instant, start: impl FnOnce() -> Option<Helper>) -> Values {
        if mask == 0 {
            self.helper = None;
            self.retry_at = None;
            self.failures = 0;
            self.engine = Engine::default();
            return [None; 6];
        }
        if self.helper.is_none() {
            if self.retry_at.is_some_and(|t| now < t) {
                return self.engine.sample(mask);
            }
            self.helper = start();
            if self.helper.is_none() {
                // Missing or inaccessible is normal on unprivileged systems.
                self.retry_at = Some(now + Duration::from_secs(30));
                return self.engine.sample(mask);
            }
            // Never mix baselines from two counter sources.
            self.engine = Engine::default();
        }
        if let Some(values) = self.helper.as_mut().and_then(|h| h.read(mask)) {
            // A fresh helper needs an initial sample to establish deltas.
            if values.iter().any(Option::is_some) {
                self.failures = 0;
            }
            self.retry_at = None;
            return values;
        }
        // Discard the pipe so a late reply can never satisfy a later request.
        self.helper = None;
        let delay = (1u64 << self.failures.min(5)).min(30);
        self.failures = self.failures.saturating_add(1);
        self.retry_at = Some(now + Duration::from_secs(delay));
        eprintln!("sia-perf reply failed or timed out. Retrying in {delay}s.");
        self.engine.sample(mask)
    }
    pub(super) fn poll(&mut self, p: &mut Poll, need_power: bool) {
        if !cfg!(target_os = "linux") {
            return;
        }
        let (ram, power) = *self
            .supported
            .get_or_insert_with(|| (controllers().is_some(), package().is_some()));
        let limit = if ram { ram::peak() } else { None };
        let mut mask = 0;
        if ram
            && p.add(
                Unit::Bandwidth,
                "imc",
                "RAM traffic",
                if let Some(peak) = limit {
                    &peak.help
                } else {
                    "Header only: set SIA_RAM_MBPS to enable percentage"
                },
                true,
            )
        {
            mask |= RAM;
        }
        if need_power
            && power
            && p.add(
                Unit::Watts,
                "package.w",
                "CPU",
                "CPU package watts via perf",
                true,
            )
        {
            mask |= POWER;
        }
        if p.add(
            Unit::Pressure,
            "llc",
            "Cache misses",
            "Hardware cache misses / references (event ratio, cache level depends on CPU)",
            false,
        ) {
            mask |= CACHE;
        }
        if p.add(
            Unit::Pressure,
            "branch",
            "Branch misses",
            "Mispredictions / branches (event ratio)",
            false,
        ) {
            mask |= BRANCH;
        }
        if p.prefs.open[3] {
            if p.prefs.diagnostics[0] {
                mask |= IPC;
            }
            if p.prefs.diagnostics[1] {
                mask |= MPKI;
            }
        }
        self.mbps = None;
        self.values = [None; 2];
        let result = self.sample(mask, Instant::now(), Helper::start);
        self.mbps = result[0].map(|v| v / 1e6);
        if let (Some(rate), Some(peak)) = (result[0], limit) {
            p.put("imc", rate / peak.bytes_per_second * 100.);
        }
        for (id, v) in ["package.w", "llc", "branch"]
            .into_iter()
            .zip(&result[1..4])
        {
            if let Some(v) = v {
                p.put(id, *v);
            }
        }
        self.values = [result[4], result[5]];
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    // Real pipes, unprivileged fake helpers. Use a reserved mask bit that
    // the local Engine ignores, so tests never open a hardware counter.
    const TEST: u8 = 64;
    fn child(script: &str) -> Option<Helper> {
        Some(Helper(
            Command::new("/bin/sh")
                .arg("-c")
                .arg(script)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        ))
    }
    const GOOD: &str = "printf '\\000%.0s' 1 2 3 4 5 6 7 8; sleep 0.01; head -c 40 /dev/zero";
    #[test]
    fn timeout_then_split_reply_recovers_without_toggling() {
        let mut c = Counters::default();
        let now = Instant::now();
        assert_eq!(
            c.sample(TEST, now, || child("printf x; exec sleep 5")),
            [None; 6]
        );
        assert!(c.helper.is_none());
        assert_eq!(
            c.sample(TEST, now + Duration::from_millis(500), || panic!()),
            [None; 6]
        );
        assert_eq!(
            c.sample(TEST, now + Duration::from_secs(1), || child(GOOD)),
            [Some(0.); 6]
        );
        assert_eq!(c.failures, 0);
        assert!(c.retry_at.is_none());
    }
    #[test]
    fn eof_backoff_caps_and_closing_clears_retry() {
        let mut c = Counters::default();
        let mut now = Instant::now();
        for delay in [1, 2, 4, 8, 16, 30, 30] {
            assert_eq!(c.sample(TEST, now, || child("printf short")), [None; 6]);
            now += Duration::from_secs(delay);
            assert_eq!(c.retry_at, Some(now));
        }
        c.sample(0, now, || panic!());
        assert!(c.retry_at.is_none() && c.helper.is_none());
        assert_eq!(c.failures, 0);
    }
    #[test]
    fn missing_helper_is_rechecked_sparingly() {
        let mut c = Counters::default();
        let now = Instant::now();
        c.sample(TEST, now, || None);
        c.sample(TEST, now + Duration::from_secs(29), || panic!());
        assert_eq!(
            c.sample(TEST, now + Duration::from_secs(30), || child(GOOD)),
            [Some(0.); 6]
        );
        c.sample(0, now, || panic!());
        assert!(c.helper.is_none());
    }

    #[test]
    fn lost_running_helper_restarts_and_establishes_new_baseline() {
        let mut c = Counters::default();
        let now = Instant::now();
        assert_eq!(c.sample(TEST, now, || child(GOOD)), [Some(0.); 6]);
        assert_eq!(
            c.sample(TEST, now + Duration::from_secs(1), || panic!()),
            [None; 6]
        );
        // One packet of unavailable values (-1.0), then one real packet.
        let script = r"printf '\000\000\000\000\000\000\360\277%.0s' 1 2 3 4 5 6; head -c 48 /dev/zero; exec sleep 5";
        assert_eq!(
            c.sample(TEST, now + Duration::from_secs(2), || child(script)),
            [None; 6]
        );
        assert_eq!(c.failures, 1);
        assert_eq!(
            c.sample(TEST, now + Duration::from_secs(3), || panic!()),
            [Some(0.); 6]
        );
        assert_eq!(c.failures, 0);
    }
}
