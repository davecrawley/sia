use super::*;
use std::io::Read;
#[derive(Default)]
pub(super) struct Counters {
    active: BTreeMap<(u32, u64, i32), Counter>,
    ram: Option<Vec<Imc>>,
    probed: bool,

    values: [Option<f64>; 2],
}
struct Counter {
    file: fs::File,
    last: Option<[u64; 3]>,
    used: bool,
}
impl Counter {
    #[cfg(target_os = "linux")]
    fn open(kind: u32, config: u64, cpu: i32) -> Option<Self> {
        use std::os::fd::FromRawFd;
        // perf_event_attr version 0, with time_enabled and time_running in each read.
        let mut attr = [0u64; 8];
        attr[0] = if cfg!(target_endian = "little") {
            u64::from(kind) | (64u64 << 32)
        } else {
            (u64::from(kind) << 32) | 64
        };
        attr[1] = config;
        attr[4] = 3;
        // SAFETY: aligned, initialized 64-byte attribute, system-wide counting only.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                attr.as_ptr(),
                -1i32,
                cpu,
                -1i32,
                8usize,
            )
        };
        if fd < 0 {
            return None;
        }
        // SAFETY: syscall returned a fresh descriptor with CLOEXEC.
        Some(Self {
            file: unsafe { fs::File::from_raw_fd(fd as i32) },
            last: None,
            used: false,
        })
    }
    #[cfg(not(target_os = "linux"))]
    fn open(_: u32, _: u64, _: i32) -> Option<Self> {
        None
    }
    fn delta(&mut self) -> Option<(f64, f64)> {
        self.used = true;
        let prev = self.last.take();
        let mut buf = [0; 24];
        self.file.read_exact(&mut buf).ok()?;
        let v =
            std::array::from_fn(|i| u64::from_ne_bytes(buf[i * 8..i * 8 + 8].try_into().unwrap()));
        self.last = Some(v);
        let old = prev?;
        let dt = v[1].checked_sub(old[1])? as f64;
        let running = v[2].checked_sub(old[2])? as f64;
        if running <= 0. || dt <= 0. {
            return None;
        }
        Some((v[0].checked_sub(old[0])? as f64 * dt / running, dt / 1e9))
    }
}
struct Imc {
    kind: u32,
    config: u64,
    cpu: i32,
    scale: f64,
}
fn config(raw: &str) -> Option<u64> {
    let mut out = 0;
    for pair in raw.split(',') {
        let (key, s) = pair.trim().split_once('=')?;
        let n = if let Some(h) = s.strip_prefix("0x") {
            u64::from_str_radix(h, 16).ok()?
        } else {
            s.parse().ok()?
        };
        if n > 255 {
            return None;
        }
        out |= match key {
            "event" => n,
            "umask" => n << 8,
            _ => return None,
        };
    }
    Some(out)
}
fn imc(dir: &Path) -> Option<Imc> {
    let get = |key: &str| read(dir.join(key));
    let scale = get("events/data_total.scale")?.parse::<f64>().ok()?
        * match get("events/data_total.unit")?.as_str() {
            "MiB" => 1048576.,
            "MB" => 1e6,
            "Bytes" | "bytes" => 1.,
            _ => return None,
        };
    if !scale.is_finite() || scale <= 0. {
        return None;
    }
    Some(Imc {
        kind: get("type")?.parse().ok()?,
        config: config(&get("events/data_total")?)?,
        cpu: get("cpumask")?.parse().ok()?,
        scale,
    })
}
fn cpus() -> Option<Vec<i32>> {
    let mut cpus = vec![];
    for range in read("/sys/devices/system/cpu/online")?.split(',') {
        let (a, b) = range.split_once('-').unwrap_or((range, range));
        cpus.extend(a.parse::<i32>().ok()?..=b.parse::<i32>().ok()?);
    }
    Some(cpus)
}
impl Counters {
    pub(super) fn poll(&mut self, p: &mut Poll) {
        for c in self.active.values_mut() {
            c.used = false
        }
        if !self.probed {
            self.probed = true;
            if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
                self.ram = dirs("/sys/bus/event_source/devices")
                    .filter(|d| {
                        d.file_name()
                            .unwrap()
                            .to_string_lossy()
                            .starts_with("uncore_imc_free_running_")
                    })
                    .map(|d| imc(&d))
                    .collect();
            }
        }
        if let (Some(limit), Some(devs)) = (capacity("RAM"), &self.ram) {
            if !devs.is_empty()
                && p.add(
                    Unit::Bandwidth,
                    "imc",
                    "RAM traffic",
                    "IMC total; requires perf access",
                    true,
                )
            {
                let mut sum = Some(0.);
                for d in devs {
                    let delta = counter(&mut self.active, d.kind, d.config, d.cpu);
                    sum = sum.zip(delta).map(|(s, (v, t))| s + v * d.scale / t);
                }
                if let Some(rate) = sum {
                    p.put("imc", rate * 100. / limit)
                }
            }
        }
        self.values = [None; 2];
        if cfg!(target_os = "linux") {
            let llc = p.add(
                Unit::Pressure,
                "llc",
                "LLC misses",
                "Misses / last-level cache references (event ratio)",
                false,
            );
            let branch = p.add(
                Unit::Pressure,
                "branch",
                "Branch misses",
                "Mispredictions / branches (event ratio)",
                false,
            );
            let [ipc, mpki] = p.prefs.diagnostics.map(|v| v && p.prefs.open[3]);
            if llc || branch || ipc || mpki {
                let list = cpus().unwrap_or_default();
                // Linux PERF_TYPE_HARDWARE IDs 0..5: cycles, instructions, cache references, cache misses, branches, branch misses.
                let mut totals = [None; 6];
                for (id, needed) in [ipc, ipc || mpki, llc, llc || mpki, branch, branch]
                    .into_iter()
                    .enumerate()
                {
                    if !needed {
                        continue;
                    }
                    let mut sum = Some(0.);
                    for &cpu in &list {
                        sum = sum
                            .zip(counter(&mut self.active, 0, id as u64, cpu))
                            .map(|(s, (v, _))| s + v);
                    }
                    totals[id] = sum;
                }
                let ratio = |n: usize, d: usize, k: f64| {
                    totals[n]
                        .zip(totals[d])
                        .filter(|(_, v)| *v > 0.)
                        .map(|(a, b)| a / b * k)
                };
                if let Some(v) = ratio(3, 2, 100.) {
                    p.put("llc", v)
                }
                if let Some(v) = ratio(5, 4, 100.) {
                    p.put("branch", v)
                }
                if ipc {
                    self.values[0] = ratio(1, 0, 1.)
                }
                if mpki {
                    self.values[1] = ratio(3, 1, 1000.)
                }
            }
        }
        self.active.retain(|_, c| c.used);
    }
    pub(super) fn numbers(&self, ui: &mut egui::Ui, enabled: &mut [bool; 2]) {
        for (i, key) in ["IPC", "LLC MPKI"].iter().enumerate() {
            ui.checkbox(&mut enabled[i], *key);
            if enabled[i] {
                ui.label(
                    self.values[i]
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "—".into()),
                );
            }
        }
    }
}
fn counter(
    map: &mut BTreeMap<(u32, u64, i32), Counter>,
    kind: u32,
    event: u64,
    cpu: i32,
) -> Option<(f64, f64)> {
    use std::collections::btree_map::Entry;
    match map.entry((kind, event, cpu)) {
        Entry::Occupied(e) => e.into_mut(),
        Entry::Vacant(e) => e.insert(Counter::open(kind, event, cpu)?),
    }
    .delta()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imc_scale_and_event() {
        let root = std::env::temp_dir().join(format!("sia-imc-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("events")).unwrap();
        for (file, value) in [
            ("type", "42"),
            ("cpumask", "0"),
            ("events/data_total", "event=0xff,umask=0x10"),
            ("events/data_total.scale", "6.103515625e-5"),
            ("events/data_total.unit", "MiB"),
        ] {
            fs::write(root.join(file), value).unwrap();
        }
        let d = imc(&root).unwrap();
        assert_eq!(d.scale, 64.);
        assert_eq!(d.config, 0x10ff);
        assert!(config("event=4,unknown=2").is_none());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn perf_multiplexing_reset_and_first_sample() {
        let f = std::env::temp_dir().join(format!("sia-count-{}", std::process::id()));
        let mut data = vec![];
        for i in [3u64, 5, 4, 103, 1000000005, 500000004, 2, 3, 4] {
            data.extend(i.to_ne_bytes())
        }
        fs::write(&f, data).unwrap();
        let mut c = Counter {
            file: fs::File::open(&f).unwrap(),
            last: None,
            used: false,
        };
        fs::remove_file(f).unwrap();
        assert_eq!(c.delta(), None);
        assert_eq!(c.delta(), Some((200., 1.)));
        assert_eq!(c.delta(), None);
    }
}
