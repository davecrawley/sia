// Linux performance counters used by the standalone helper.
//! Fixed system-wide events shared by the GUI and the optional helper.
use std::{collections::BTreeMap, fs, io::Read, path::Path};
pub type Values = [Option<f64>; 6];
pub const RAM: u8 = 1;
pub const POWER: u8 = 2;
pub const CACHE: u8 = 4;
pub const BRANCH: u8 = 8;
pub const IPC: u8 = 16;
pub const MPKI: u8 = 32;
fn read(path: impl AsRef<Path>) -> Option<String> {
    Some(fs::read_to_string(path).ok()?.trim().into())
}

#[derive(Default)]
pub struct Engine {
    active: BTreeMap<(u32, u64, i32), Counter>,
    ram: Option<Vec<Imc>>,
    power: Option<Vec<Imc>>,
    failed: std::collections::BTreeSet<(u32, u64, i32)>,
    retry: Option<std::time::Instant>,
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
        if running <= 0. || dt <= 0. || running > dt {
            return None;
        }
        Some((v[0].checked_sub(old[0])? as f64 * dt / running, dt / 1e9))
    }
}
pub struct Imc {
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
    scaled(dir, "data_total", "MiB")
}
fn scaled(dir: &Path, event: &str, unit: &str) -> Option<Imc> {
    let get = |key: &str| read(dir.join(key));
    let scale = get(&format!("events/{event}.scale"))?.parse::<f64>().ok()?
        * match (unit, get(&format!("events/{event}.unit"))?.as_str()) {
            ("Joules", "Joules" | "J") => 1.,
            ("MiB", "MiB") => 1048576.,
            ("MiB", "MB") => 1e6,
            ("MiB", "Bytes" | "bytes") => 1.,
            _ => return None,
        };
    if !scale.is_finite() || scale <= 0. {
        return None;
    }
    Some(Imc {
        kind: get("type")?.parse().ok()?,
        config: config(&get(&format!("events/{event}"))?)?,
        cpu: get("cpumask")?.parse::<u16>().ok()?.into(),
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

pub fn controllers() -> Option<Vec<Imc>> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return None;
    }
    let mut list = Vec::new();
    for entry in fs::read_dir("/sys/bus/event_source/devices").ok()? {
        let e = entry.ok()?;
        if e.file_name()
            .to_string_lossy()
            .starts_with("uncore_imc_free_running_")
        {
            list.push(imc(&e.path())?);
        }
    }
    (!list.is_empty()).then_some(list)
}
pub fn package() -> Option<Vec<Imc>> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return None;
    }
    Some(vec![scaled(
        Path::new("/sys/bus/event_source/devices/power"),
        "energy-pkg",
        "Joules",
    )?])
}
impl Engine {
    fn count(&mut self, kind: u32, event: u64, cpu: i32) -> Option<(f64, f64)> {
        let key = (kind, event, cpu);
        if self.failed.contains(&key) {
            return None;
        }
        if let std::collections::btree_map::Entry::Vacant(e) = self.active.entry(key) {
            let Some(c) = Counter::open(kind, event, cpu) else {
                self.failed.insert(key);
                return None;
            };
            e.insert(c);
        }
        let c = self.active.get_mut(&key)?;
        let delta = c.delta();
        if c.last.is_none() {
            self.active.remove(&key);
        }
        delta
    }
    fn rate(&mut self, list: &[Imc]) -> Option<f64> {
        let mut total = Some(0.);
        for d in list {
            let v = self.count(d.kind, d.config, d.cpu);
            total = total.zip(v).map(|(s, (v, t))| s + v * d.scale / t);
        }
        total
    }
    pub fn sample(&mut self, mask: u8) -> Values {
        let mut out = [None; 6];
        if self.retry.is_none_or(|t| t.elapsed().as_secs() >= 30) {
            self.failed.clear();
            self.retry = Some(std::time::Instant::now());
            self.ram = None;
            self.power = None;
        }
        for c in self.active.values_mut() {
            c.used = false;
        }
        if mask & RAM != 0 {
            let list = self
                .ram
                .take()
                .unwrap_or_else(|| controllers().unwrap_or_default());
            if !list.is_empty() {
                out[0] = self.rate(&list);
            }
            self.ram = Some(list);
        }
        if mask & POWER != 0 {
            let list = self
                .power
                .take()
                .unwrap_or_else(|| package().unwrap_or_default());
            if !list.is_empty() {
                out[1] = self.rate(&list);
            }
            self.power = Some(list);
        }
        let [llc, branch, ipc, mpki] = [CACHE, BRANCH, IPC, MPKI].map(|bit| mask & bit != 0);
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
                        .zip(self.count(0, id as u64, cpu))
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
                out[2] = Some(v)
            }
            if let Some(v) = ratio(5, 4, 100.) {
                out[3] = Some(v)
            }
            if ipc {
                out[4] = ratio(1, 0, 1.)
            }
            if mpki {
                out[5] = ratio(3, 1, 1000.)
            }
        }
        self.active.retain(|_, c| c.used);
        out
    }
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

#[cfg(test)]
mod fixtures {
    use super::*;
    fn counter(id: u32, count: u64) -> Counter {
        let path = std::env::temp_dir().join(format!("sia-fixture-{}-{id}", std::process::id()));
        let mut f = fs::File::create_new(&path).unwrap();
        use std::io::Write;
        for v in [0, 0, 0, count, 2_000_000_000, 2_000_000_000] {
            f.write_all(&v.to_ne_bytes()).unwrap();
        }
        let file = fs::File::open(&path).unwrap();
        fs::remove_file(path).unwrap();
        Counter {
            file,
            last: None,
            used: false,
        }
    }
    #[test]
    fn combined_ram_and_power_then_release() {
        let device = |kind, scale| Imc {
            kind,
            scale,
            cpu: 0,
            config: 1,
        };
        let mut e = Engine {
            retry: Some(std::time::Instant::now()),
            ram: Some(vec![device(10, 64.), device(11, 64.)]),
            power: Some(vec![device(12, 0.25)]),
            ..Default::default()
        };
        for (k, v) in [(10, 100), (11, 200), (12, 400)] {
            e.active.insert((k, 1, 0), counter(k, v));
        }
        assert_eq!(e.sample(RAM | POWER), [None; 6]);
        let sample = e.sample(RAM | POWER);
        assert_eq!(sample[0], Some(9600.));
        assert_eq!(sample[1], Some(50.));
        assert_eq!(e.sample(0), [None; 6]);
        assert!(e.active.is_empty());
    }
    #[test]
    fn missing_controller_never_returns_partial_ram() {
        let mut e = Engine {
            retry: Some(std::time::Instant::now()),
            ram: Some(vec![
                Imc {
                    kind: 20,
                    scale: 1.,
                    cpu: 0,
                    config: 1,
                },
                Imc {
                    kind: 21,
                    scale: 1.,
                    cpu: 0,
                    config: 1,
                },
            ]),
            ..Default::default()
        };
        e.active.insert((20, 1, 0), counter(20, 50));
        e.failed.insert((21, 1, 0));
        assert_eq!(e.sample(RAM)[0], None);
        assert_eq!(e.sample(RAM)[0], None);
    }
}
