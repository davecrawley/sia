// Device discovery runs on the monitor's slow scan. Sampling only reads counters.
use super::*;
#[derive(Default)]
pub(super) struct Platform {
    gpu: Option<PathBuf>,
    queues: BTreeMap<String, (u64, u64)>,
    pi: bool,
    pi5: bool,
    helper: Option<perf::Helper>,
    retry: Option<Instant>,
    supported: u8,
    interfaces: BTreeSet<String>,
    swap: bool,
    prev: BTreeMap<String, (Instant, u64)>,
    pub voltage: Option<f64>,
    pub rates: String,
    pub denied: bool,
}
fn queue_delta(old: (u64, u64), new: (u64, u64)) -> Option<f64> {
    let dt = new.0.checked_sub(old.0)?;
    let busy = new.1.checked_sub(old.1)?;
    (dt > 0).then(|| (100. * busy as f64 / dt as f64).min(100.))
}
impl Platform {
    pub fn discover(&mut self) {
        let model = read("/proc/device-tree/model").unwrap_or_default();
        self.pi = model.contains("Raspberry Pi") && Path::new("/dev/vcio").exists();
        self.pi5 = model.contains("Raspberry Pi 5") || model.contains("Compute Module 5");
        self.gpu = dirs("/sys/class/drm")
            .map(|d| d.join("device/gpu_stats"))
            .find(|p| p.exists());
        self.interfaces = dirs("/sys/class/net")
            .filter(|p| p.join("device").exists())
            .filter_map(|p| Some(p.file_name()?.to_str()?.to_owned()))
            .collect();
        self.swap = read("/proc/meminfo").is_some_and(|s| {
            s.lines()
                .any(|l| l.starts_with("SwapTotal:") && l.split_whitespace().nth(1) != Some("0"))
        });
    }
    fn firmware(&mut self, p: &mut Poll, status: &mut u32, now: Instant) {
        if !self.pi {
            return;
        }
        self.voltage = None;
        // Probe optional channels on the first successful handshake, even when folded.
        let mut mask = if self.supported == 0 {
            if self.pi5 {
                31
            } else {
                15
            }
        } else {
            1
        };
        if p.prefs.open[2] {
            mask |= 2;
        }
        if p.prefs.open[5] {
            mask |= 12;
        }
        if self.pi5 && p.prefs.open[4] {
            mask |= 16;
        }
        if self.helper.is_none() && self.retry.is_none_or(|t| t <= now) {
            self.helper = perf::Helper::launch("--pi");
            self.retry = Some(now + std::time::Duration::from_secs(30));
        }
        let result = self.helper.as_mut().and_then(|h| h.read(mask));
        if result.is_none() {
            self.helper = None;
        }
        let v = result.unwrap_or_default();
        self.denied = v[0].is_none();
        if !self.denied {
            self.supported |= 1;
        }
        if let Some(bits) = v[0] {
            *status |= bits as u32;
        }
        self.voltage = v[3];
        for (i, u, id, name, desc) in [
            (
                1,
                Unit::Celsius,
                "pmic.temp",
                "PMIC",
                "Power management chip temperature",
            ),
            (2, Unit::Hertz, "v3d.clock", "GPU", "Measured V3D clock"),
            (
                4,
                Unit::Watts,
                "pi.rails",
                "PMIC rails",
                "Sum of paired PMIC output rails, excludes unmeasured board loads",
            ),
        ] {
            if v[i].is_some() {
                self.supported |= 1 << i
            }
            if self.supported & (1 << i) != 0 && p.add(u, id, name, desc, true) {
                if let Some(x) = v[i] {
                    p.put(id, x);
                }
            }
        }
    }
    pub fn sample(&mut self, p: &mut Poll, status: &mut u32, now: Instant, percent: bool) {
        self.firmware(p, status, now);
        // Queues overlap. Report each independently, including idle queues at 0%.
        if let Some(s) = self.gpu.as_ref().and_then(read) {
            for line in s.lines().skip(1) {
                let mut cols = line.split_whitespace();
                let Some(q) = cols.next() else { continue };
                if !matches!(q, "render" | "bin" | "tfu" | "csd") {
                    continue;
                }
                let (Some(t), Some(b)) = (
                    cols.next().and_then(|v| v.parse().ok()),
                    cols.nth(1).and_then(|v| v.parse().ok()),
                ) else {
                    continue;
                };
                let id = format!("v3d.{q}");
                let old = self.queues.insert(q.into(), (t, b));
                if p.add(
                    Unit::Percent,
                    &id,
                    &format!("GPU {q}"),
                    "V3D queue runtime / elapsed time",
                    q == "render",
                ) {
                    if let Some(x) = old.and_then(|a| queue_delta(a, (t, b))) {
                        p.put(&id, x)
                    }
                }
            }
        } else {
            for q in self.queues.keys() {
                p.add(
                    Unit::Percent,
                    &format!("v3d.{q}"),
                    &format!("GPU {q}"),
                    "V3D temporarily unavailable",
                    q == "render",
                );
            }
            self.queues.values_mut().for_each(|x| *x = (u64::MAX, 0));
        }
        self.rates.clear();
        let active = p.prefs.open[1];
        if !active {
            self.prev.clear();
        }
        let mut rates = Vec::new();
        if !percent && p.rows.iter().any(|r| r.id.starts_with("disk.busy.")) {
            for (i, label) in ["Disk read", "Disk write"].iter().enumerate() {
                rates.push((label.to_string(), p.disk_mbps.map(|v| v[i])));
            }
        }
        let net = active
            .then(|| read("/proc/net/dev"))
            .flatten()
            .unwrap_or_default();
        let vm = (active && self.swap)
            .then(|| read("/proc/vmstat"))
            .flatten()
            .unwrap_or_default();
        let mut delta = |key: String, count: Option<u64>, scale: f64| {
            let value = count.and_then(|n| {
                let (at, old) = self.prev.insert(key.clone(), (now, n))?;
                let dt = now.duration_since(at).as_secs_f64();
                Some(n.checked_sub(old)? as f64 * scale / dt / 1e6).filter(|x| x.is_finite())
            });
            rates.push((key, value));
        };
        for name in &self.interfaces {
            let line = net
                .lines()
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.trim() == name)
                .map(|(_, v)| v)
                .unwrap_or("");
            for (i, d) in [(0, "RX"), (8, "TX")] {
                delta(
                    format!("{name} {d}"),
                    line.split_whitespace().nth(i).and_then(|s| s.parse().ok()),
                    1.,
                );
            }
        }
        #[cfg(target_os = "linux")]
        if self.swap {
            // SAFETY: sysconf takes a constant selector and no pointers.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if page > 0 {
                for (key, label) in [("pswpin ", "Swap in"), ("pswpout ", "Swap out")] {
                    delta(
                        label.into(),
                        vm.lines().find_map(|s| s.strip_prefix(key)?.parse().ok()),
                        page as f64,
                    );
                }
            }
        }
        for (label, v) in rates {
            if percent {
                if let Some(x) = v {
                    self.rates += &format!("  {label} {x:.2}");
                }
            } else {
                let id = format!("rate.{label}");
                if p.add(Unit::Bandwidth, &id, &label, "Throughput in MB/s", true) {
                    if let Some(x) = v {
                        p.put(&id, x);
                    }
                }
            }
        }
        if !self.rates.is_empty() {
            self.rates += " MB/s";
        }
    }
}
#[test]
fn gpu_intervals() {
    assert_eq!(queue_delta((10, 2), (110, 52)), Some(50.));
    assert_eq!(queue_delta((10, 2), (110, 2)), Some(0.));
    assert_eq!(queue_delta((10, 2), (110, 1)), None);
    assert_eq!(queue_delta((10, 2), (10, 2)), None);
}

#[test]
fn pi4_queue_file_tracks_each_engine_independently() {
    let path = std::env::temp_dir().join(format!("sia-v3d-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let file = path.join("gpu_stats");
    let mut platform = Platform {
        gpu: Some(file.clone()),
        ..Default::default()
    };
    let prefs = Preferences::default();
    let mut p = Poll {
        prefs: &prefs,
        hidden: &BTreeSet::new(),
        metrics: &[],
        rows: vec![],
        disk_mbps: None,
    };
    for (t, r, expected) in [
        (814165605949u64, 7000, None),
        (815165605949, 500007000, Some(50.)),
        (816165605949, 500007000, Some(0.)),
    ] {
        fs::write(
            &file,
            format!(
                "queue timestamp jobs runtime\nbin {t} 1 7019\nrender {t} 1 {r}\ncpu {t} 0 0\n"
            ),
        )
        .unwrap();
        p.rows.clear();
        platform.sample(&mut p, &mut 0, Instant::now(), false);
        assert_eq!(p.rows.len(), 2);
        assert_eq!(p.rows[1].value, expected);
    }
    fs::remove_file(file).unwrap();
    fs::remove_dir(path).unwrap();
}
