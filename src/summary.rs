use super::Unit;
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Summary {
    // Aggregate disk read/write MB/s, global and llama-server major faults/s.
    #[serde(default)]
    pub rates: [Option<f64>; 4],
    #[serde(default)]
    pub warning: bool,
    pub voltage: Option<f64>,
    pub extra: String,
    pub firmware_missing: bool,
    pub limits: u8,
    #[serde(default)]
    pub npu_mib: Option<f64>,
    pub status: u32,
    pub mbps: Option<f64>,
    pub ram_known: bool,
    pub values: [Option<f64>; 2],
}
impl Summary {
    pub fn has_ram_rate(&self) -> bool {
        self.mbps.is_some() || self.rates[0].is_some()
    }
    pub fn heading(&self, u: Unit, title: &str) -> String {
        let mut s = title.to_string();
        if u == Unit::Percent {
            if let Some(m) = self.npu_mib {
                s += &format!("   NPU allocated {m:.0} MiB");
            }
        }
        if u == Unit::Bandwidth {
            if let Some(rate) = self.mbps {
                s += &format!("   RAM {rate:.0} MB/s");
            }
        }
        if u == Unit::Bandwidth {
            if let [Some(r), Some(w), ..] = self.rates {
                s += &format!("   Disk R {r:.1} W {w:.1} MB/s");
            }
        }
        if u == Unit::Pressure {
            if let Some(rate) = self.rates[2] {
                s += &format!("   Major faults {rate:.0}/s");
            }
        }
        if u == Unit::Bandwidth {
            s += &self.extra;
        }
        if u == Unit::Hertz {
            if let Some(v) = self.voltage {
                s += &format!("   Core {v:.3} V");
            }
        }
        for (unit, bit, label) in [
            (Unit::Watts, 1, "Undervoltage"),
            (Unit::Celsius, 8, "Thermal limit"),
            (Unit::Hertz, 2, "Clock capped"),
            (Unit::Hertz, 4, "Throttled"),
        ] {
            if u == unit {
                if self.status & bit != 0 {
                    s += &format!("  ! {label} now")
                } else if self.status & (bit << 16) != 0 {
                    s += &format!("  {label} earlier")
                }
            }
        }
        s
    }
    pub(super) fn numbers(&self, ui: &mut egui::Ui, enabled: &mut [bool; 2]) {
        for (i, key) in ["IPC", "Cache MPKI"].iter().enumerate() {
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
