use sia::model::MetricDescriptor;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;

fn cpu_list(raw: &str) -> BTreeSet<usize> {
    raw.trim()
        .split(',')
        .filter_map(|part| {
            let (start, end) = part.split_once('-').unwrap_or((part, part));
            Some(start.parse::<usize>().ok()?..=end.parse::<usize>().ok()?)
        })
        .flatten()
        .collect()
}

#[derive(Default)]
pub struct Topology {
    logical: BTreeMap<usize, String>,
    physical: BTreeMap<usize, String>,
}

impl Topology {
    pub fn discover() -> Self {
        let read = |path| fs::read_to_string(path).unwrap_or_default();
        let performance = cpu_list(&read("/sys/bus/event_source/devices/cpu_core/cpus"));
        let efficiency = cpu_list(&read("/sys/bus/event_source/devices/cpu_atom/cpus"));
        let cpus = cpu_list(&read("/sys/devices/system/cpu/present"));
        let mut ids = Vec::new();
        for cpu in cpus {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            let number = |name| {
                fs::read_to_string(format!("{path}/{name}"))
                    .ok()?
                    .trim()
                    .parse::<usize>()
                    .ok()
            };
            if let (Some(socket), Some(core)) = (number("physical_package_id"), number("core_id")) {
                let kind = if performance.contains(&cpu) {
                    "P-Core"
                } else if efficiency.contains(&cpu) {
                    "E-Core"
                } else {
                    "Core"
                };
                ids.push((cpu, socket, core, kind));
            }
        }
        Self::map(ids)
    }

    fn map(ids: Vec<(usize, usize, usize, &str)>) -> Self {
        let mut result = Self::default();
        let mut names = BTreeMap::new();
        let mut counts = BTreeMap::new();
        for (cpu, socket, core, kind) in ids {
            let name = names.entry((socket, core)).or_insert_with(|| {
                let n = counts.entry(kind).or_insert(0);
                *n += 1;
                let label = format!("{kind} {n:02}");
                // A bare hwmon core number is ambiguous across packages.
                result
                    .physical
                    .entry(core)
                    .and_modify(|s| s.clear())
                    .or_insert(label.clone());
                label
            });
            result.logical.insert(cpu, name.clone());
        }
        result
    }

    pub fn label(&self, d: &MetricDescriptor) -> String {
        let raw = d.display_name.as_str();
        let chip = d.entity_display_name.to_lowercase();
        match d.metric_id.as_str() {
            "cpu.utilization" | "gpu.utilization" | "memory.occupancy" | "gpu.memory.occupancy" => {
                raw.trim_end_matches(" %").to_owned()
            }
            "gpu.temperature" | "gpu.clock.graphics" => "GPU".into(),
            "gpu.clock.sm" => "GPU compute".into(),
            "gpu.clock.memory" => "VRAM".into(),
            "gpu.clock.video" => "GPU video".into(),
            "cpu.frequency" if raw == "CPU" || raw.starts_with("CPU [") => raw.into(),
            "sensor.temperature" if chip.contains("cpu_thermal") || raw == "cpu_thermal" => {
                "CPU".into()
            }
            "cpu.frequency" => {
                let id = d.entity_id.rsplit(':').next().and_then(|n| n.parse().ok());
                id.and_then(|n| self.logical.get(&n))
                    .cloned()
                    .unwrap_or_else(|| raw.into())
            }
            _ if chip.starts_with("iwlwifi") => "Wi-Fi".into(),
            _ if chip.starts_with("amdgpu") && raw == "edge" => "GPU".into(),
            _ if chip.starts_with("amdgpu") => format!("GPU {raw}"),
            _ if chip.starts_with("k10temp") && raw == "Tctl" => "CPU".into(),
            _ if chip.starts_with("spd") => "RAM".into(),
            _ if chip.contains("pch") => "Chipset".into(),
            _ if ["r8169", "r8125", "igc", "e1000"]
                .iter()
                .any(|prefix| chip.starts_with(*prefix)) =>
            {
                "Ethernet".into()
            }
            _ if chip.starts_with("acpitz") => "ACPI thermal zone".into(),
            _ if chip.starts_with("nvme") && raw == "Composite" => "SSD - NVMe".into(),
            _ if chip.starts_with("nvme") => format!("SSD - NVMe {raw}"),
            _ if chip == "coretemp" && raw.starts_with("Package id ") => "CPU".into(),
            _ if chip == "coretemp" => raw
                .strip_prefix("Core ")
                .and_then(|n| n.parse().ok())
                .and_then(|n| self.physical.get(&n))
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("CPU {raw}")),
            _ => raw.into(),
        }
    }
}

#[test]
fn sparse_ids_and_siblings() {
    assert_eq!(cpu_list("0-2,5,8-9\n").len(), 6);
    let t = Topology::map(vec![
        (0, 0, 20, "P-Core"),
        (1, 0, 20, "P-Core"),
        (2, 0, 37, "E-Core"),
    ]);
    assert_eq!(t.logical[&0], "P-Core 01");
    assert_eq!(t.logical[&1], t.physical[&20]);
    assert_eq!(t.physical[&37], "E-Core 01");
}
