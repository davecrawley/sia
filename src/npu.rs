// Intel's accelerator exposes a cumulative busy counter and instantaneous gauges.
// Discovery is infrequent. A disabled or missing counter breaks the delta chain.
use super::{monitor::Row, Unit};
use std::path::PathBuf;
#[derive(Default)]
pub(super) struct Npu {
    path: Option<PathBuf>,
    scan: Option<f64>,
    previous: Option<(f64, u64)>,
    pub mib: Option<f64>,
}
impl Npu {
    fn busy(&mut self, t: f64, value: Option<u64>) -> Option<f64> {
        let (start, base) = std::mem::replace(&mut self.previous, value.map(|n| (t, n)))?;
        let dt = t - start;
        if dt <= 0. {
            return None;
        }
        Some((value?.checked_sub(base)? as f64 / (dt * 10000.)).min(100.))
    }
    pub fn poll(&mut self, rows: &mut Vec<Row>, t: f64, util: bool, clock: bool) {
        if self.scan.is_none_or(|last| t < last || t - last >= 30.) {
            self.scan = Some(t);
            let found = std::fs::read_dir("/sys/class/accel")
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path().join("device"))
                .filter(|p| p.join("npu_busy_time_us").exists())
                .min();
            if found != self.path {
                self.previous = None;
                self.path = found;
            }
        }
        self.mib = None;
        let Some(path) = &self.path else { return };
        let read = |name: &str| {
            std::fs::read_to_string(path.join(name))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        };
        let busy = util.then(|| read("npu_busy_time_us")).flatten();
        if util {
            self.mib = read("npu_memory_utilization").map(|n| n as f64 / 1048576.);
        }
        let hz = clock
            .then(|| read("npu_current_frequency_mhz"))
            .flatten()
            .map(|v| v as f64 * 1e6);
        for (id, unit, value, help) in [
            (
                "npu.utilization",
                Unit::Percent,
                self.busy(t, busy),
                "NPU busy time across all applications",
            ),
            ("npu.frequency", Unit::Hertz, hz, "NPU clock frequency"),
        ] {
            rows.push(Row {
                id: id.into(),
                unit,
                name: "NPU".into(),
                value,
                help: help.into(),
                default_on: true,
            });
        }
    }
}
#[test]
fn busy_resets_and_elapsed_time() {
    let mut n = Npu::default();
    assert_eq!(n.busy(0., Some(5)), None);
    assert_eq!(n.busy(2., Some(500005)), Some(25.));
    assert_eq!(n.busy(3., Some(0)), None);
    assert_eq!(n.busy(4., None), None);
    assert_eq!(n.busy(5., Some(200)), None);
}

#[test]
fn sysfs_units_and_demand() {
    let path = std::env::temp_dir().join(format!("sia-accel-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let mut n = Npu {
        path: Some(path.clone()),
        scan: Some(0.),
        ..Default::default()
    };
    let write = |file: &str, v: &str| std::fs::write(path.join(file), v).unwrap();
    write("npu_busy_time_us", "500");
    write("npu_current_frequency_mhz", "1100");
    write("npu_memory_utilization", "10485760");
    let mut rows = Vec::new();
    n.poll(&mut rows, 1., true, true);
    assert_eq!(rows[0].value, None);
    assert_eq!(rows[1].value, Some(1.1e9));
    assert_eq!(n.mib, Some(10.));
    write("npu_busy_time_us", "250500");
    rows.clear();
    n.poll(&mut rows, 1.5, true, false);
    assert_eq!(rows[0].value, Some(50.));
    assert_eq!(rows[1].value, None);
    n.poll(&mut rows, 2., false, false);
    assert!(n.mib.is_none() && n.previous.is_none());
    std::fs::remove_dir_all(path).unwrap();
}
