use std::fs;
#[derive(Default)]
pub struct Limits {
    previous: Option<u64>,
    #[cfg(feature = "nvidia")]
    gpu: Option<nvml_wrapper::Nvml>,
    #[cfg(feature = "nvidia")]
    attempted: bool,
}
fn advanced(old: &mut Option<u64>, value: Option<u64>) -> bool {
    let changed = old.zip(value).is_some_and(|(a, b)| b > a);
    *old = value;
    changed
}
impl Limits {
    pub fn poll(&mut self, cpu: bool, gpu: bool) -> u8 {
        let mut flags = 0;
        let count = if cpu && cfg!(any(target_arch = "x86", target_arch = "x86_64")) {
            fs::read_to_string(
                "/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count",
            )
            .ok()
            .and_then(|v| v.trim().parse().ok())
        } else {
            None
        };
        if advanced(&mut self.previous, count) {
            flags |= 1;
        }
        #[cfg(feature = "nvidia")]
        if gpu {
            use nvml_wrapper::bitmasks::device::ThrottleReasons as R;
            if !self.attempted {
                self.attempted = true;
                self.gpu = nvml_wrapper::Nvml::init().ok();
            }
            if let Some(r) = self
                .gpu
                .as_ref()
                .and_then(|n| n.device_by_index(0).ok()?.current_throttle_reasons().ok())
            {
                if r.intersects(R::SW_POWER_CAP | R::HW_POWER_BRAKE_SLOWDOWN) {
                    flags |= 2;
                }
                if r.intersects(R::SW_THERMAL_SLOWDOWN | R::HW_THERMAL_SLOWDOWN) {
                    flags |= 4;
                }
            }
        }
        #[cfg(not(feature = "nvidia"))]
        let _ = gpu;
        flags
    }
}
#[test]
fn reset_is_not_a_thermal_event() {
    let mut p = None;
    for (v, want) in [
        (Some(8), false),
        (Some(9), true),
        (Some(1), false),
        (None, false),
        (Some(8), false),
    ] {
        assert_eq!(advanced(&mut p, v), want);
    }
}
