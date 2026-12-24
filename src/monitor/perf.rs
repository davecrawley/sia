use super::*;
use sia::counters::*;
use std::{
    io::{Read, Write},
    process::{Child, Command, Stdio},
};

const HELPER: &str = "/usr/local/libexec/sia-perf";

struct Helper(Child);
impl Drop for Helper {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Helper {
    fn start() -> Option<Self> {
        if !cfg!(target_os = "linux") || !Path::new(HELPER).is_file() {
            return None;
        }
        Command::new(HELPER)
            .arg("--pipe")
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
    fn read(&mut self, mask: u8) -> Option<Values> {
        use std::os::fd::AsRawFd;
        self.0.stdin.as_mut()?.write_all(&[mask]).ok()?;
        let pipe = self.0.stdout.as_mut()?;
        let mut fd = libc::pollfd {
            fd: pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: fd is one initialized pollfd, borrowing a live pipe.
        if unsafe { libc::poll(&mut fd, 1, 150) } != 1 {
            return None;
        }
        let mut packet = [0; 48];
        if pipe.read(&mut packet).ok()? != packet.len() {
            return None;
        }
        Some(std::array::from_fn(|i| {
            let v = f64::from_le_bytes(packet[i * 8..i * 8 + 8].try_into().unwrap());
            (v.is_finite() && v >= 0.).then_some(v)
        }))
    }
    #[cfg(not(target_os = "linux"))]
    fn read(&mut self, _: u8) -> Option<Values> {
        None
    }
}
#[derive(Default)]
pub(super) struct Counters {
    pub(super) mbps: Option<f64>,
    engine: Engine,
    helper: Option<Helper>,
    attempted: bool,
    supported: Option<(bool, bool)>,
    values: [Option<f64>; 2],
}
impl Counters {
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
        if mask == 0 {
            self.helper = None;
            self.attempted = false;
            self.engine = Engine::default();
            return;
        }
        if !self.attempted {
            self.attempted = true;
            self.helper = Helper::start();
        }
        let result = if let Some(h) = self.helper.as_mut() {
            if let Some(v) = h.read(mask) {
                v
            } else {
                self.helper = None;
                self.engine.sample(mask)
            }
        } else {
            self.engine.sample(mask)
        };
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
