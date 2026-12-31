// Host-only metrics outside the basic providers, including storage and Linux pressure counters.
use super::{source::Sensor, Preferences, Unit, GRAPHS};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
mod faults;
mod perf;
mod platform;
pub mod ram;

pub struct Row {
    pub id: String,
    pub name: String,
    pub unit: Unit,
    pub help: String,
    pub value: Option<f64>,
    pub default_on: bool,
}
struct Poll<'a> {
    prefs: &'a Preferences,
    hidden: &'a BTreeSet<String>,
    metrics: &'a [Sensor],
    rows: Vec<Row>,
    disk_mbps: Option<[f64; 2]>,
}
impl Poll<'_> {
    fn add(&mut self, unit: Unit, id: &str, name: &str, help: &str, default_on: bool) -> bool {
        let visible = self
            .metrics
            .iter()
            .find(|m| m.descriptor.metric_id == id)
            .map(|m| m.visible)
            .or_else(|| self.prefs.selected.get(&format!("{id}:local")).copied())
            .unwrap_or(default_on);
        self.rows.push(Row {
            id: id.into(),
            name: name.into(),
            unit,
            help: help.into(),
            value: None,
            default_on,
        });
        visible
            && !self.hidden.contains(name)
            && GRAPHS
                .iter()
                .zip(self.prefs.open)
                .any(|((u, _), open)| open && *u == unit)
    }
    fn put(&mut self, id: &str, v: f64) {
        if let Some(row) = self.rows.iter_mut().find(|r| r.id == id) {
            row.value = v.is_finite().then_some(v)
        }
    }
}
fn read(path: impl AsRef<Path>) -> Option<String> {
    Some(fs::read_to_string(path).ok()?.trim().into())
}
pub(super) fn capacity(key: &str) -> Option<f64> {
    let n = std::env::var(format!("SIA_{}_MBPS", key.to_ascii_uppercase()))
        .ok()?
        .parse::<f64>()
        .ok()?
        * 1e6;
    (n > 0. && n.is_finite()).then_some(n)
}
use sia::providers::pcie;
fn block_type(dev: &Path) -> Option<&'static str> {
    let id = dev.file_name()?.to_str()?;
    if dev.join("partition").exists() {
        return None;
    }
    let link = dev.join("device").canonicalize().ok()?;
    if link.starts_with("/sys/devices/virtual") && !id.starts_with("nvme") {
        return None;
    }
    if id.starts_with("mmcblk") && id[6..].parse::<u32>().is_ok() {
        return match read(link.join("type"))?.as_str() {
            "MMC" => Some("eMMC"),
            "SD" => Some("SD card"),
            _ => None,
        };
    }
    if id
        .strip_prefix("nvme")
        .and_then(|v| v.split_once('n'))
        .is_some_and(|(ctrl, ns)| ctrl.parse::<u32>().is_ok() && ns.parse::<u32>().is_ok())
    {
        return Some("SSD - NVMe");
    }
    if id.starts_with("sd") && read(link.join("type")).as_deref() == Some("0") {
        return Some(
            if link
                .components()
                .any(|c| c.as_os_str().to_string_lossy().starts_with("usb"))
            {
                "USB drive"
            } else if link
                .components()
                .any(|c| c.as_os_str().to_string_lossy().starts_with("ata"))
            {
                "SATA drive"
            } else {
                "Disk"
            },
        );
    }
    None
}
fn nvme_capacity(dev: &Path) -> Option<f64> {
    let path = dev.join("device").canonicalize().ok()?;
    for dir in path.ancestors() {
        if let Some(speed) = read(dir.join("max_link_speed")) {
            let gen = match speed.split_whitespace().next()? {
                "2.5" => 1,
                "5.0" | "5" => 2,
                "8.0" | "8" => 3,
                "16.0" | "16" => 4,
                "32.0" | "32" => 5,
                _ => return None,
            };
            return pcie(gen, read(dir.join("max_link_width"))?.parse().ok()?);
        }
    }
    None
}
fn block_stat(s: &str) -> Option<(u64, u64, u64)> {
    let mut v = s.split_whitespace();
    let r = v.nth(2)?.parse::<u64>().ok()?;
    let w = v.nth(3)?.parse().ok()?;
    Some((v.nth(2)?.parse().ok()?, r, w))
}
fn activity(prev: (u64, u64, u64), now: (u64, u64, u64), dt: f64) -> Option<(f64, f64, f64)> {
    if dt <= 0. {
        return None;
    }
    Some((
        (now.0.checked_sub(prev.0)? as f64 / 10. / dt).min(100.),
        now.1.checked_sub(prev.1)? as f64 * 512. / dt,
        now.2.checked_sub(prev.2)? as f64 * 512. / dt,
    ))
}
struct Disk {
    path: PathBuf,
    name: String,
    cap: Option<f64>,
    serial: Option<String>,
    last: Option<(Instant, (u64, u64, u64))>,
}
impl Disk {
    fn sample(&mut self, id: &str, p: &mut Poll, now: Instant) {
        let busy = format!("disk.busy.{id}");
        let bw = format!("disk.rate.{id}");
        let b = p.add(
            Unit::Percent,
            &busy,
            &self.name,
            "Time with outstanding I/O",
            true,
        );
        let t = self.cap.is_some_and(|cap| {
            p.add(
                Unit::Bandwidth,
                &bw,
                &self.name,
                &format!("Reads + writes / {:.1} MB/s", cap / 1e6),
                true,
            )
        });
        let old = self.last.take();
        let raw = self.cap.map_or(p.prefs.open[1], |_| t);
        if !b && !t && !raw {
            return;
        }
        // A newly inserted card may inherit the old device name.
        if self.serial.is_some() && self.serial != read(self.path.join("diskseq")) {
            return;
        }
        if let Some(v) = read(self.path.join("stat")).and_then(|s| block_stat(&s)) {
            self.last = Some((now, v));
            if let Some((at, prev)) = old {
                if let Some((used, reads, writes)) =
                    activity(prev, v, now.duration_since(at).as_secs_f64())
                {
                    if raw {
                        let sum = p.disk_mbps.get_or_insert([0.; 2]);
                        sum[0] += reads / 1e6;
                        sum[1] += writes / 1e6;
                    }
                    if b {
                        p.put(&busy, used)
                    }
                    if let Some(cap) = self.cap.filter(|_| t) {
                        p.put(&bw, (reads + writes) * 100. / cap)
                    }
                }
            }
        }
    }
}
fn psi(s: &str, kind: &str) -> Option<u64> {
    s.lines()
        .find(|l| l.starts_with(kind))?
        .split_whitespace()
        .find_map(|s| s.strip_prefix("total="))?
        .parse()
        .ok()
}
#[derive(Default)]
pub struct Monitor {
    platform: platform::Platform,
    faults: faults::Faults,
    rates: [Option<f64>; 4],
    warning: bool,
    scan: Option<Instant>,
    disks: BTreeMap<String, Disk>,
    memory_full: Option<(Instant, u64)>,
    pressure: [Option<(Instant, u64)>; 3],
    package: Vec<PathBuf>,
    energy: Option<(Instant, Vec<u64>)>,
    perf: perf::Counters,
    flags: Option<PathBuf>,
    alarm: Option<PathBuf>,
    status: u32,
}
impl Monitor {
    fn discover(&mut self) {
        self.platform.discover();
        let mut disks = BTreeMap::new();
        for entry in dirs("/sys/block") {
            let Some(kind) = block_type(&entry) else {
                continue;
            };
            let id = entry.file_name().unwrap().to_string_lossy().into_owned();
            let serial = read(entry.join("diskseq"));
            let last = self
                .disks
                .remove(&id)
                .filter(|d| d.serial == serial)
                .and_then(|d| d.last);
            let cap = capacity(&id).or_else(|| {
                if kind == "SSD - NVMe" {
                    nvme_capacity(&entry)
                } else {
                    None
                }
            });
            disks.insert(
                id.clone(),
                Disk {
                    path: entry,
                    name: kind.into(),
                    serial,
                    last,
                    cap,
                },
            );
        }
        // Keep the kernel ID for preferences. Only number duplicate labels.
        let mut counts = BTreeMap::new();
        for d in disks.values_mut() {
            let n = counts.entry(d.name.clone()).or_insert(0);
            *n += 1;
            if *n > 1 {
                d.name.push_str(&format!(" {n}"));
            }
        }
        self.disks = disks;
        let mut packages: Vec<_> = dirs("/sys/class/powercap")
            .filter(|p| {
                read(p.join("name")).is_some_and(|n| n.starts_with("package-"))
                    && fs::File::open(p.join("energy_uj")).is_ok()
            })
            .collect();
        packages.sort();
        if packages != self.package {
            self.package = packages;
            self.energy = None;
        }
        if read("/proc/device-tree/model").is_some_and(|s| s.contains("Raspberry Pi")) {
            self.flags = dirs("/sys/devices/platform")
                .map(|p| p.join("get_throttled"))
                .find(|p| p.exists());
            self.alarm = dirs("/sys/class/hwmon")
                .find(|p| read(p.join("name")).as_deref() == Some("rpi_volt"))
                .map(|p| p.join("in0_lcrit_alarm"));
        }
    }
    pub fn poll(
        &mut self,
        prefs: &Preferences,
        hidden: &BTreeSet<String>,
        metrics: &[Sensor],
        reset: bool,
    ) -> Vec<Row> {
        if reset {
            *self = Self::default();
        }
        if self.scan.is_none_or(|t| t.elapsed().as_secs() >= 10) {
            self.discover();
            self.scan = Some(Instant::now());
        }
        let now = Instant::now();
        let mut p = Poll {
            prefs,
            hidden,
            metrics,
            rows: vec![],
            disk_mbps: None,
        };
        for (id, disk) in &mut self.disks {
            disk.sample(id, &mut p, now)
        }
        let (system, llama, warning) = self.faults.poll(now, prefs.open[3], prefs.ai_open);
        self.rates = [
            p.disk_mbps.map(|v| v[0]),
            p.disk_mbps.map(|v| v[1]),
            system,
            llama,
        ];
        self.warning = warning;
        for (slot, (file, name)) in self.pressure.iter_mut().zip([
            ("cpu", "CPU wait"),
            ("memory", "Memory wait"),
            ("io", "I/O wait"),
        ]) {
            let path = format!("/proc/pressure/{file}");
            let id = format!("wait.{file}");
            let exists = Path::new(&path).exists();
            let some = exists
                && p.add(
                    Unit::Pressure,
                    &id,
                    name,
                    "Linux PSI: time at least one task stalled",
                    true,
                );
            let full = exists
                && file == "memory"
                && p.add(
                    Unit::Pressure,
                    "wait.memory.full",
                    "Memory full stall",
                    "Linux PSI: time all non-idle tasks stalled on memory",
                    true,
                );
            // Both categories use the same kernel snapshot and elapsed time.
            let data = if some || full { read(path) } else { None };
            let mut sample =
                |slot: &mut Option<(Instant, u64)>, enabled: bool, key: &str, kind: &str| {
                    let previous = slot.take();
                    if !enabled {
                        return;
                    }
                    let Some(total) = data.as_deref().and_then(|s| psi(s, kind)) else {
                        return;
                    };
                    *slot = Some((now, total));
                    if let Some((at, v)) = previous {
                        let dt = now.duration_since(at).as_secs_f64();
                        if let Some(delta) = total.checked_sub(v).filter(|_| dt > 0.) {
                            p.put(key, (delta as f64 / 1e4 / dt).min(100.));
                        }
                    }
                };
            sample(slot, some, &id, "some ");
            if file == "memory" {
                sample(&mut self.memory_full, full, "wait.memory.full", "full ");
            }
        }
        let prev = self.energy.take();
        if !self.package.is_empty()
            && p.add(Unit::Watts, "package.w", "CPU", "Total package watts", true)
        {
            if let Some(values) = self
                .package
                .iter()
                .map(|dir| read(dir.join("energy_uj"))?.parse::<u64>().ok())
                .collect::<Option<Vec<_>>>()
            {
                if let Some((at, old)) = prev {
                    if let Some(sum) = values
                        .iter()
                        .zip(old)
                        .map(|(v, last)| v.checked_sub(last))
                        .sum::<Option<u64>>()
                    {
                        p.put(
                            "package.w",
                            sum as f64 / 1e6 / now.duration_since(at).as_secs_f64(),
                        )
                    }
                }
                self.energy = Some((now, values))
            }
        }
        self.status = self
            .flags
            .as_ref()
            .and_then(read)
            .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            .unwrap_or(0);
        if self.alarm.as_ref().and_then(read).as_deref() == Some("1") {
            self.status |= 1
        }
        self.perf.poll(&mut p, self.package.is_empty());
        let percent = p
            .rows
            .iter()
            .any(|m| m.unit == Unit::Bandwidth && (m.id != "imc" || ram::peak().is_some()))
            || metrics.iter().any(|m| {
                m.descriptor.unit == Unit::Bandwidth
                    && m.descriptor.provider != "phase2"
                    && super::descriptor_available(&m.descriptor)
            });
        self.platform.sample(&mut p, &mut self.status, now, percent);
        p.rows
    }
    pub fn summary(&self) -> super::Summary {
        super::Summary {
            voltage: self.platform.voltage,
            extra: self.platform.rates.clone(),
            firmware_missing: self.platform.denied,
            rates: self.rates,
            warning: self.warning,
            limits: 0,
            npu_mib: None,
            status: self.status,
            mbps: self.perf.mbps,
            ram_known: ram::peak().is_some(),
            values: self.perf.values,
        }
    }
}
fn dirs(path: &str) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(path)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sd_and_emmc_whole_devices() {
        let root = std::env::temp_dir().join(format!("sia-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let path = root.join("mmcblk0");
        fs::create_dir_all(path.join("device")).unwrap();
        let file = path.join("device/type");
        fs::write(&file, "SD\n").unwrap();
        assert_eq!(block_type(&path), Some("SD card"));
        fs::write(&file, "MMC").unwrap();
        assert_eq!(block_type(&path), Some("eMMC"));
        fs::write(path.join("partition"), "1").unwrap();
        assert_eq!(block_type(&path), None);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn high_busy_low_throughput() {
        let old = block_stat("0 0 100 0 0 0 200 0 0 10 0").unwrap();
        let new = block_stat("0 0 1100 0 0 0 1200 0 0 1970 0").unwrap();
        let (busy, reads, writes) = activity(old, new, 2.).unwrap();
        assert_eq!(busy, 98.);
        assert_eq!(reads, 256000.);
        assert_eq!((reads + writes) * 100. / 100e6, 0.512);
        assert!(activity(new, old, 1.).is_none());
        assert!(activity(old, new, 0.).is_none());
        assert!(block_stat("1 2").is_none());
    }
    #[test]
    fn shared_device_selection_and_unknown_capacity() {
        let mut prefs = Preferences::default();
        let mut hidden = BTreeSet::new();
        let mut disk = Disk {
            path: "/nonexistent".into(),
            name: "SD card".into(),
            cap: None,
            serial: None,
            last: None,
        };
        let mut p = Poll {
            prefs: &prefs,
            hidden: &hidden,
            rows: vec![],
            disk_mbps: None,
            metrics: &[],
        };
        disk.sample("mmcblk0", &mut p, Instant::now());
        assert_eq!(p.rows.len(), 1);
        hidden.insert("SD card".into());
        prefs.open[0] = false;
        prefs.open[1] = true;
        let mut p = Poll {
            prefs: &prefs,
            hidden: &hidden,
            rows: vec![],
            disk_mbps: None,
            metrics: &[],
        };
        assert!(!p.add(Unit::Bandwidth, "b", "SD card", "", true));
        assert!(!p.add(Unit::Percent, "u", "CPU", "", true));
        assert!(p.add(Unit::Bandwidth, "b", "RAM traffic", "", true));
    }
    #[test]
    fn pressure_categories() {
        assert_eq!(psi("some total=4\nfull total=2", "full "), Some(2));
        assert_eq!(
            psi("some avg10=1.0 total=123\nfull avg10=0 total=0", "some "),
            Some(123)
        );
        assert_eq!(psi("full total=5", "some "), None);
    }
    #[test]
    fn thermal_and_generic_are_distinct() {
        let m = Monitor {
            status: 4 | 65536,
            ..Default::default()
        };
        assert_eq!(
            m.summary().heading(Unit::Celsius, "Temperature"),
            "Temperature"
        );
        assert!(m
            .summary()
            .heading(Unit::Hertz, "")
            .contains("Throttled now"));
        assert!(m.summary().heading(Unit::Watts, "").contains("earlier"));
    }
    #[test]
    fn gen5_link() {
        assert!((pcie(5, 8).unwrap() / 1e9 - 31.508).abs() < 0.001);
        assert_eq!(pcie(6, 8), None);
        assert_eq!(pcie(4, 0), None);
    }
}

#[cfg(test)]
#[test]
fn card_poll_restarts_after_fold_or_replacement() {
    use std::time::Duration;
    let path = std::env::temp_dir().join(format!("sia-card-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let mut disk = Disk {
        path: path.clone(),
        name: "SD card (mmcblk0)".into(),
        cap: Some(100e6),
        serial: Some("42".into()),
        last: None,
    };
    let start = Instant::now();
    let mut prefs = Preferences::default();
    prefs.open[1] = true;
    let hidden = BTreeSet::new();
    let mut p = Poll {
        prefs: &prefs,
        hidden: &hidden,
        rows: vec![],
        disk_mbps: None,
        metrics: &[],
    };
    fs::write(path.join("diskseq"), "42").unwrap();
    fs::write(path.join("stat"), "0 0 0 0 0 0 0 0 0 0 0").unwrap();
    disk.sample("mmcblk0", &mut p, start);
    assert!(p.rows.iter().all(|r| r.value.is_none()));
    p.rows.clear();
    fs::write(path.join("stat"), "0 0 1000 0 0 0 1000 0 0 1960 0").unwrap();
    disk.sample("mmcblk0", &mut p, start + Duration::from_secs(2));
    assert_eq!(p.rows[0].value, Some(98.));
    assert_eq!(p.rows[1].value, Some(0.512));
    assert_eq!(p.disk_mbps, Some([0.256, 0.256]));
    assert_eq!(p.rows[0].name, p.rows[1].name);
    let closed = Preferences {
        open: [false; 6],
        ..Default::default()
    };
    p.prefs = &closed;
    disk.sample("mmcblk0", &mut p, start + Duration::from_secs(3));
    assert!(disk.last.is_none());
    p.prefs = &prefs;
    disk.sample("mmcblk0", &mut p, start + Duration::from_secs(4));
    assert!(disk.last.is_some());
    fs::write(path.join("diskseq"), "43").unwrap();
    disk.sample("mmcblk0", &mut p, start + Duration::from_secs(5));
    assert!(disk.last.is_none());
    fs::remove_dir_all(path).unwrap()
}
