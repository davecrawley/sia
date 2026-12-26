use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

pub struct Peak {
    pub bytes_per_second: f64,
    pub help: String,
}

pub fn peak() -> Option<&'static Peak> {
    static LIMIT: OnceLock<Option<Peak>> = OnceLock::new();
    LIMIT
        .get_or_init(|| {
            let (bytes_per_second, source) = if let Some(limit) = super::capacity("RAM") {
                (limit, "SIA_RAM_MBPS")
            } else {
                if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                    return None;
                }
                let output = std::process::Command::new("/usr/bin/udevadm")
                    .args([
                        "info",
                        "--query=property",
                        "--path=/sys/devices/virtual/dmi/id",
                    ])
                    .output()
                    .ok()?;
                if !output.status.success() {
                    return None;
                }
                (
                    detect(std::str::from_utf8(&output.stdout).ok()?)?,
                    "udev DIMM layout",
                )
            };
            Some(Peak {
                bytes_per_second,
                help: format!(
                    "RAM reads + writes / {:.0} MB/s theoretical ({source})",
                    bytes_per_second / 1e6
                ),
            })
        })
        .as_ref()
}

// Only accept conventional desktop channel/slot names. A second DIMM
// on an existing channel shares its bus. MT/s already includes both edges.
fn detect(text: &str) -> Option<f64> {
    let (_, speed, n) = layout(text)?;
    Some(f64::from(speed) * 8e6 * n as f64)
}
pub fn layout(text: &str) -> Option<(u64, u32, usize)> {
    let mut total = 0u64;
    let mut devices = BTreeMap::new();
    for line in text
        .lines()
        .filter_map(|s| s.strip_prefix("MEMORY_DEVICE_"))
    {
        let Some((id, field)) = line.split_once('_') else {
            continue;
        };
        let Ok(id) = id.parse::<usize>() else {
            continue;
        };
        let (key, value) = field.split_once('=')?;
        if devices
            .entry(id)
            .or_insert_with(BTreeMap::new)
            .insert(key, value)
            .is_some()
        {
            return None;
        }
    }
    let mut slots = BTreeSet::new();
    let mut channels = BTreeSet::new();
    let mut config = None;
    for d in devices.values() {
        let size = d.get("SIZE").map(|s| s.parse::<u64>()).transpose().ok()?;
        match (d.get("PRESENT").copied(), size) {
            (Some("0"), None | Some(0)) => continue,
            (None | Some("1"), Some(1..)) => (),
            _ => return None,
        }
        total = total.checked_add(size?)?;
        let slot = d.get("LOCATOR")?.as_bytes();
        if !matches!(slot, [b'D', b'I', b'M', b'M', b'A' | b'B', b'1' | b'2'])
            || !slots.insert(slot)
        {
            return None;
        }
        channels.insert(slot[4]);
        let kind = *d.get("TYPE")?;
        let speed = d.get("CONFIGURED_SPEED_MTS")?.parse::<u32>().ok()?;
        if !matches!(kind, "DDR4" | "DDR5")
            || *d.get("DATA_WIDTH")? != "64"
            || !(800..=16000).contains(&speed)
        {
            return None;
        }
        if config
            .replace((kind, speed))
            .is_some_and(|prev| prev != (kind, speed))
        {
            return None;
        }
    }
    Some((total, config?.1, channels.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dimm(id: u8, slot: &str) -> String {
        format!("MEMORY_DEVICE_{id}_SIZE=8589934592\nMEMORY_DEVICE_{id}_LOCATOR=DIMM{slot}\nMEMORY_DEVICE_{id}_TYPE=DDR5\nMEMORY_DEVICE_{id}_DATA_WIDTH=64\nMEMORY_DEVICE_{id}_SPEED_MTS=6400\nMEMORY_DEVICE_{id}_CONFIGURED_SPEED_MTS=5600\n")
    }
    #[test]
    fn aspirin() {
        let data = format!(
            "MEMORY_DEVICE_COUNT=4\nMEMORY_DEVICE_0_PRESENT=0\n{}MEMORY_DEVICE_2_PRESENT=0\n{}",
            dimm(1, "A2"),
            dimm(3, "B2")
        );
        let peak = detect(&data).unwrap();
        assert_eq!(peak, 89_600_000_000.);
        assert!((306_276_000. / peak * 100. - 0.341826).abs() < 0.000001);
    }
    #[test]
    fn shares_bus() {
        let a = dimm(0, "A1") + &dimm(1, "A2");
        assert_eq!(detect(&a), Some(44.8e9));
        assert_eq!(detect(&(a + &dimm(2, "B1") + &dimm(3, "B2"))), Some(89.6e9));
    }
    #[test]
    fn ambiguous() {
        let a = dimm(0, "A1");
        let b = dimm(1, "B1");
        for bad in [
            dimm(1, "A1"),
            dimm(1, "C2"),
            b.replace("5600", "4800"),
            b.replace("CONFIGURED", "UNKNOWN"),
            b.replace("WIDTH=64", "WIDTH=32"),
            b.replace("DDR5", "DDR4"),
            b.replace("SIZE=", "X="),
        ] {
            assert_eq!(detect(&format!("{a}{bad}")), None);
        }
        assert_eq!(detect(""), None);
    }
}
