// One writer per CSV. Only host-side controls can enable filesystem writes.
use super::*;
use serde_json::Value;
use std::{
    fs::{self, File, OpenOptions},
    io,
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};
static ON: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<Recorder>> = Mutex::new(None);
pub fn enabled() -> bool {
    ON.load(Ordering::Acquire)
}
pub fn default_path() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join("sia/model-stats.csv"))
}
pub fn start(path: PathBuf) -> io::Result<()> {
    let mut slot = STATE.lock().unwrap();
    let store = Store::open(&path)?;
    eprintln!("Recording AI statistics in {}", path.display());
    *slot = Some(Recorder {
        path,
        store,
        host: hardware(),
        ..Default::default()
    });
    ON.store(true, Ordering::Release);
    Ok(())
}
pub fn stop() {
    ON.store(false, Ordering::Release);
    if let Some(mut r) = STATE.lock().unwrap().take() {
        if let Some(f) = r.store.file.take() {
            if let Err(e) = f.sync_data() {
                eprintln!("CSV sync failed: {e}")
            }
        }
    }
}
pub fn controls(ui: &mut egui::Ui) {
    let mut checked = enabled();
    let id = egui::Id::new("record_path");
    let path = ui
        .data(|d| d.get_temp::<PathBuf>(id))
        .or_else(|| STATE.try_lock().ok()?.as_ref().map(|r| r.path.clone()))
        .or_else(default_path);
    if let Some(path) = path {
        ui.data_mut(|d| d.insert_temp(id, path.clone()));
        if ui
            .checkbox(&mut checked, "Record AI statistics")
            .on_hover_text(path.display().to_string())
            .changed()
        {
            if checked {
                if let Err(e) = start(path) {
                    eprintln!("Cannot record: {e}")
                }
            } else {
                stop()
            }
        }
    }
}
pub const IDS: [&str; 11] = [
    "cpu.utilization",
    "gpu.utilization",
    "memory.occupancy",
    "gpu.memory.occupancy",
    "imc",
    "gpu.vram.activity",
    "gpu.tx",
    "gpu.rx",
    "package.w",
    "gpu.power",
    "npu.utilization",
];
fn read(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_default()
}
fn hardware() -> Vec<String> {
    let cpu = read("/proc/cpuinfo")
        .lines()
        .filter_map(|s| s.split_once(':'))
        .find(|(k, _)| matches!(k.trim(), "model name" | "Hardware"))
        .map(|(_, v)| v.trim().to_owned())
        .unwrap_or_default();
    let gpu = fs::read_dir("/proc/driver/nvidia/gpus")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| fs::read_to_string(e.path().join("information")).ok())
        .find_map(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("Model:").map(|v| v.trim().to_string()))
        })
        .unwrap_or_default();
    let mut fields = vec![String::new(), cpu, gpu];
    let mut ram = [String::new(), String::new(), String::new()];
    if let Ok(result) = std::process::Command::new("/usr/bin/udevadm")
        .args([
            "info",
            "--query=property",
            "--path=/sys/devices/virtual/dmi/id",
        ])
        .output()
    {
        if let Some((bytes, speed, n)) =
            monitor::ram::layout(&String::from_utf8_lossy(&result.stdout))
        {
            ram = [(bytes >> 20).to_string(), speed.to_string(), n.to_string()];
        }
    }
    fields.extend(ram);
    #[cfg(feature = "nvidia")]
    let vram = nvml_wrapper::Nvml::init()
        .ok()
        .and_then(|n| n.device_by_index(0).ok()?.memory_info().ok())
        .map(|m| (m.total >> 20).to_string())
        .unwrap_or_default();
    #[cfg(not(feature = "nvidia"))]
    let vram = String::new();
    fields.push(vram);
    fields
}
fn names(id: &str) -> Vec<String> {
    let (base, quant) = id
        .rsplit_once('-')
        .filter(|(_, q)| {
            ["Q", "IQ", "TQ", "BF16", "F16", "F32"]
                .iter()
                .any(|prefix| {
                    q.strip_prefix(prefix).is_some_and(|s| {
                        s.starts_with(|c: char| c.is_ascii_digit())
                            || s.is_empty() && prefix.ends_with('6')
                            || s.is_empty() && *prefix == "F32"
                    })
                })
        })
        .map(|(b, q)| {
            if let Some(b) = b.strip_suffix("-UD") {
                (b, format!("UD-{q}"))
            } else {
                (b, q.into())
            }
        })
        .unwrap_or((id, String::new()));
    let mut family = "";
    let mut series = "";
    let mut variant = "";
    for f in [
        "Qwen",
        "Inkling",
        "Llama",
        "Gemma",
        "Mistral",
        "Ministral",
        "DeepSeek",
        "Phi",
    ] {
        if let Some(rest) = base.strip_prefix(f) {
            family = f;
            let rest = rest.trim_start_matches('-');
            if let Some((s, v)) = rest
                .split_once('-')
                .filter(|(s, _)| s.chars().all(|c| c.is_ascii_digit() || c == '.'))
            {
                series = s;
                variant = v
            } else {
                variant = rest
            }
            break;
        }
    }
    vec![
        id.into(),
        family.into(),
        series.into(),
        variant.into(),
        base.into(),
        quant,
    ]
}
#[derive(Clone, Default)]
pub struct Event {
    worker: String,
    task: Option<i64>,
    config: Vec<String>,
    counts: [Option<u64>; 3],
    cached: Option<u64>,
    context: Option<(u64, u64)>,
    reason: String,
    pub totals: [Option<f64>; 4],
}
impl Event {
    pub fn observe(
        m: &Value,
        s: &Value,
        args: &[Value],
        cap: Option<u64>,
        worker: String,
        weights: Option<String>,
    ) -> Self {
        let task = if s["is_processing"] == true {
            Some(s["id_task"].as_i64().unwrap_or(-1))
        } else {
            None
        };
        let mut config = vec![];
        if task.is_some() && enabled() {
            let meta = &m["meta"];
            config = names(m["id"].as_str().unwrap_or_default());
            let q = config.pop().unwrap();
            let arch = meta["architecture"]
                .as_str()
                .or_else(|| m["architecture"].as_str())
                .unwrap_or_default();
            let kind = match meta["n_expert"].as_u64() {
                Some(0) => "Dense",
                Some(n) if n > 1 => "MoE",
                _ if arch.to_ascii_lowercase().contains("moe") => "MoE",
                _ => "",
            };
            let option = |k| ai::arg(args, k).unwrap_or_default().to_owned();
            let build = args
                .first()
                .and_then(Value::as_str)
                .and_then(|path| {
                    path.split('/')
                        .find(|x| x.starts_with('b') && x[1..].parse::<u64>().is_ok())
                })
                .unwrap_or_default();
            config.extend([
                meta["intended_application"]
                    .as_str()
                    .unwrap_or_default()
                    .into(),
                kind.into(),
                arch.into(),
                meta["n_params"]
                    .as_u64()
                    .map(|v| format!("{:.6}", v as f64 / 1e9))
                    .unwrap_or_default(),
                q,
                cap.map(|c| c.to_string()).unwrap_or_default(),
                option("--cache-type-k"),
                option("--cache-type-v"),
                option("--flash-attn"),
                weights
                    .and_then(|w| {
                        w.split_once("GPU ")?
                            .1
                            .split_once('%')
                            .map(|x| x.0.to_owned())
                    })
                    .unwrap_or_default(),
                build.into(),
                ai::arg(args, "--threads")
                    .or_else(|| ai::arg(args, "-t"))
                    .unwrap_or_default()
                    .into(),
                ai::arg(args, "--threads-batch")
                    .or_else(|| ai::arg(args, "-tb"))
                    .unwrap_or_default()
                    .into(),
                m["memory"]["effective"]["devices"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|d| d["kind"] == "device" && d["model"].as_u64().unwrap_or(0) > 0)
                    .filter_map(|d| d["name"].as_str())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>()
                    .join("+"),
            ]);
        }
        Self {
            worker,
            totals: [None; 4],
            task,
            config,
            counts: [
                s["n_prompt_tokens"].as_u64(),
                s["n_prompt_tokens_processed"].as_u64(),
                ai::decoded(s),
            ],
            cached: s["n_prompt_tokens_cache"].as_u64(),
            context: ai::context(s),
            reason: s["finish_reason"]
                .as_str()
                .or_else(|| s["stop_type"].as_str())
                .unwrap_or_default()
                .into(),
        }
    }
}
const HEAD:&str="Identifier,Family,Series,Variant,Model,Application,Type,Architecture,Parameters B,Quantization,Context,KV K,KV V,Flash,GPU weights %,Build,Hostname,CPU,GPU";
const OUTPUT:&str="Requests,Response s,Input tokens,Output tokens,Input tok/s,Output tok/s,Cancelled,Context exhausted,Token limit,Server errors,Other failures,Over 300s,Failed,Failure %,CPU %,GPU %,RAM %,VRAM %,RAM BW %,VRAM activity %,PCIe TX %,PCIe RX %,CPU W,GPU W,Total W,Mtok/kWh";
const WIDTH: [usize; 19] = [
    256, 32, 24, 192, 256, 96, 24, 64, 24, 64, 16, 24, 24, 16, 16, 32, 72, 160, 160,
];
#[derive(Default, Clone)]
struct Totals {
    npu_sum: f64,
    npu_time: f64,
    n: u64,
    duration: f64,
    slow: u64,
    failed: u64,
    fail: [u64; 5],
    sums: [f64; 16],
    weights: [f64; 16],
    prompt_ms: f64,
    prompts: u64,
    cached: u64,
    prompt_total: u64,
    peak: u64,
    peak_pct: f64,
}
fn fmt(x: f64, y: f64) -> String {
    if y > 0. {
        format!("{:.5}", x / y)
    } else {
        String::new()
    }
}
impl Totals {
    fn columns(&self) -> Vec<String> {
        let mut out = vec![self.n.to_string(), fmt(self.duration, self.n as f64)];
        for i in 0..4 {
            out.push(fmt(self.sums[i], self.weights[i]))
        }
        for v in self.fail {
            out.push(if v == 0 { String::new() } else { v.to_string() })
        }
        out.extend([
            self.slow.to_string(),
            self.failed.to_string(),
            fmt(self.failed as f64 * 100., self.n as f64),
        ]);
        for i in 4..15 {
            out.push(fmt(self.sums[i], self.weights[i]))
        }
        out.push(fmt(self.weights[15], self.sums[15]));
        out.push(self.duration.to_string());
        for i in 0..16 {
            out.extend([self.sums[i].to_string(), self.weights[i].to_string()])
        }
        out.extend([
            fmt(self.prompt_ms, self.prompts as f64),
            fmt(100. * self.cached as f64, self.prompt_total as f64),
            if self.peak == 0 {
                String::new()
            } else {
                self.peak.to_string()
            },
            if self.peak == 0 {
                String::new()
            } else {
                self.peak_pct.to_string()
            },
            self.prompt_ms.to_string(),
            self.prompts.to_string(),
            self.cached.to_string(),
            self.prompt_total.to_string(),
        ]);
        out
    }
    fn parse(v: &[&str]) -> Option<Self> {
        if v.len() != 59 && v.len() != 67 {
            return None;
        }
        let mut a = Self {
            n: v[0].parse().ok()?,
            duration: v[26].parse().ok()?,
            slow: v[11].parse().ok()?,
            failed: v[12].parse().ok()?,
            ..Default::default()
        };
        for i in 0..5 {
            if !v[6 + i].is_empty() {
                a.fail[i] = v[6 + i].parse().ok()?
            }
        }
        for i in 0..16 {
            a.sums[i] = v[27 + i * 2].parse().ok()?;
            a.weights[i] = v[28 + i * 2].parse().ok()?
        }
        if v.len() == 67 {
            if !v[61].is_empty() {
                a.peak = v[61].parse().ok()?;
                a.peak_pct = v[62].parse().ok()?;
            }
            a.prompt_ms = v[63].parse().ok()?;
            a.prompts = v[64].parse().ok()?;
            a.cached = v[65].parse().ok()?;
            a.prompt_total = v[66].parse().ok()?;
        }
        Some(a)
    }
    fn add(&mut self, i: usize, x: f64, w: f64) {
        self.sums[i] += x;
        self.weights[i] += w
    }
}
fn bad() -> io::Error {
    io::Error::other("CSV layout mismatch or field too wide")
}
fn old_header() -> String {
    let mut h = format!("{HEAD},{OUTPUT},Elapsed sum");
    for i in 0..16 {
        h += &format!(",Sum{i},Weight{i}")
    }
    h + ",Checksum\n"
}
// All display cells are unpadded. One unused field beside the checksum
// absorbs changes in number lengths and keeps row offsets constant.
const ROW: usize = 1792;
const QUICK: &str = "Out tok/s,In tok/s,Fail %,Mtok/kWh,Runs,Avg s,Avg in,Avg out";
fn legacy_header() -> String {
    let original = old_header();
    let rest = original
        .strip_prefix("Identifier,")
        .unwrap()
        .strip_suffix("Checksum\n")
        .unwrap();
    let rest = rest.replace(",Mtok/kWh,", ",Mtok/kWh detail,");
    format!("Identifier,{QUICK},{rest}Reserve,Checksum\n")
}
fn v1_header() -> String {
    let mut h=legacy_header().replace("Hostname,CPU,GPU,","Config hash,CPU,GPU,RAM MiB,RAM MTs,Channels,VRAM MiB,Contributor hash,").replace(",Reserve,",",Prompt ms,Cache reuse %,Peak context,Peak context %,Total prompt ms,Timed prompts,Cached tokens,Cache eligible tokens,Reserve,");
    for (i, label) in [
        "Input length",
        "Output length",
        "Prefill",
        "Generation",
        "CPU load",
        "GPU load",
        "RAM load",
        "VRAM load",
        "RAM BW",
        "VRAM activity",
        "TX",
        "RX",
        "CPU power",
        "GPU power",
        "Combined power",
        "Efficiency",
    ]
    .iter()
    .enumerate()
    {
        let (a, b) = match i {
            0 | 1 => ("tokens", "requests"),
            2 | 3 => ("tokens", "seconds"),
            4..=11 => ("percent seconds", "seconds"),
            12..=14 => ("joules", "seconds"),
            _ => ("scaled tokens", "joules"),
        };
        h = h.replace(
            &format!(",Sum{i},Weight{i},"),
            &format!(",{label} {a},{label} {b},"),
        );
    }
    format!(
        "SIA Benchmark,0.1,Minimum compatible,0.1,SIA version,{}\n{h}",
        env!("CARGO_PKG_VERSION")
    )
}
// Disk layout groups the five tuning fields beside the quick results.
// Keep the original internal identity order so 0.1 hashes remain meaningful.
fn header() -> String {
    let old = v1_header();
    let mut h = old
        .split_once('\n')
        .unwrap()
        .1
        .replace("Mtok/kWh", "kWh/Mtok")
        .replace(",Reserve,", ",NPU percent seconds,NPU seconds,Reserve,");
    let tuning = "Context,KV K,KV V,Flash,GPU weights %,";
    h = h
        .replace(",GPU %,RAM %,", ",GPU %,NPU %,RAM %,")
        .replace(tuning, "")
        .replace(",Runs,", &format!(",{tuning}Runs,"))
        .replace(",Build,", ",Build,Threads,Prompt threads,Backend,");
    format!(
        "SIA Benchmark,0.2,Minimum compatible,0.2,SIA version,{}\n{h}",
        env!("CARGO_PKG_VERSION")
    )
}
fn key(fields: &[String]) -> io::Result<String> {
    if !matches!(fields.len(), 19 | 23 | 26) {
        return Err(bad());
    }
    use sha2::{Digest, Sha256};
    let mut fields = fields.to_vec();
    let extra = if fields.len() == 26 {
        fields.split_off(23)
    } else {
        vec![String::new(); 3]
    };
    fields.resize(24, String::new());
    if extra.iter().any(|x| !x.is_empty()) {
        fields.extend(extra);
    }
    fields[16].clear();
    let digest = Sha256::digest(serde_json::to_vec(&fields).map_err(|_| bad())?);
    fields[16] = format!("{digest:x}")[..32].to_owned();
    fields.resize(27, String::new());
    let mut out = String::new();
    for (i, v) in fields.iter().enumerate() {
        let mut v = v.trim_end().replace(['\r', '\n'], " ");
        let limit = match i {
            0 => 44,
            4 => 48,
            17 | 18 => 54,
            _ => 32,
        };
        if v.len() > limit {
            // A stable suffix distinguishes long names that share a prefix.
            let hash = v.bytes().fold(0xcbf29ce484222325u64, |h, c| {
                (h ^ u64::from(c)).wrapping_mul(0x100000001b3)
            });
            let mut end = limit - 12;
            while !v.is_char_boundary(end) {
                end -= 1
            }
            v.truncate(end);
            v += &format!("...~{:08x}", hash as u32);
        }
        out.push('"');
        out.push_str(&v.replace('"', "\"\""));
        out.push_str("\",");
    }
    Ok(out)
}
// Return the boundary after a known number of CSV fields, including commas
// embedded in quoted model names and escaped double quotes.
fn boundary(s: &str, mut n: usize) -> Option<usize> {
    let mut quoted = false;
    for (i, b) in s.bytes().enumerate() {
        if b == b'"' {
            quoted = !quoted
        }
        if b == b',' && !quoted {
            n -= 1;
            if n == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}
fn quick(n: f64, d: f64, places: usize) -> String {
    if d <= 0. {
        return String::new();
    }
    let x = n / d;
    if x == 0. {
        return "0".into();
    }
    if x < 0.5 * 10f64.powi(-(places as i32)) {
        return format!("{x:.1e}");
    }
    format!("{x:.places$}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .into()
}
fn crc(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for b in data {
        for i in (0..8).rev() {
            let bit = (c >> 5) ^ ((b >> i) & 1);
            c = (c << 1) & 63;
            if bit != 0 {
                c ^= 3
            }
        }
    }
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"[c as usize]
}
fn take(s: &str, n: usize) -> io::Result<(&str, &str)> {
    Ok(s.split_at(boundary(s, n).ok_or_else(bad)?))
}
// Reconstruct the canonical identity without decoding and re-escaping CSV text.
fn parse_row(body: &str, old: bool) -> io::Result<(String, Totals)> {
    let (id, r) = take(body, 1)?;
    let (k, data) = if old {
        let (_, r) = take(r, 8)?;
        let (meta, r) = take(r, 23)?;
        (format!("{id}{meta}\"\",\"\",\"\","), r)
    } else {
        let (_, r) = take(r, 4)?;
        let (tuning, r) = take(r, 5)?;
        let (_, r) = take(r, 4)?;
        let (model, r) = take(r, 9)?;
        let (build, r) = take(r, 1)?;
        let (extra, r) = take(r, 3)?;
        let (hardware, r) = take(r, 8)?;
        (format!("{id}{model}{tuning}{build}{hardware}{extra}"), r)
    };
    let mut v = data
        .rsplit_once(',')
        .ok_or_else(bad)?
        .0
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>();
    if v.len() != if old { 67 } else { 70 } {
        return Err(bad());
    }
    if !old {
        v.remove(16);
    } // The displayed NPU mean is derived from the two trailing totals.
    let mut a = Totals::parse(&v[..67]).ok_or_else(bad)?;
    if !old {
        a.npu_sum = v[67].parse().map_err(|_| bad())?;
        a.npu_time = v[68].parse().map_err(|_| bad())?;
    }
    Ok((k, a))
}
fn line(k: &str, a: &Totals) -> io::Result<Vec<u8>> {
    let (id, rest) = take(k, 1)?;
    let (model, rest) = take(rest, 9)?;
    let (tuning, rest) = take(rest, 5)?;
    let (build, rest) = take(rest, 1)?;
    let (hardware, extra) = take(rest, 8)?;
    let metadata = format!("{model}{build}{extra}{hardware}");
    let avg = |i: usize, p| quick(a.sums[i], a.weights[i], p);
    let summary = [
        avg(3, 1),
        avg(2, 1),
        quick(100. * a.failed as f64, a.n as f64, 1),
        quick(a.weights[15], a.sums[15], 3),
        a.n.to_string(),
        quick(a.duration, a.n as f64, 1),
        avg(0, 1),
        avg(1, 1),
    ]
    .join(",");
    let (quick, counts) = take(&summary, 4)?;
    let mut details = a.columns();
    details.insert(16, fmt(a.npu_sum, a.npu_time));
    let mut bytes = format!(
        "{id}{quick}{tuning}{counts},{metadata}{},{},{},",
        details.join(","),
        a.npu_sum,
        a.npu_time
    )
    .into_bytes();
    if bytes.len() > ROW - 3 {
        return Err(bad());
    }
    bytes.resize(ROW - 3, b' ');
    bytes.push(b',');
    bytes.push(crc(&bytes));
    bytes.push(b'\n');
    Ok(bytes)
}
// One-time migration only. Validate every original row before writing
// anything and retain the original in a private, non-overwriting backup.
fn migrate(f: &File, path: &std::path::Path) -> io::Result<()> {
    let h = old_header();
    let mut old = vec![0; usize::try_from(f.metadata()?.len()).map_err(|_| bad())?];
    f.read_exact_at(&mut old, 0)?;
    let rows = old.strip_prefix(h.as_bytes()).ok_or_else(bad)?;
    let prefix = WIDTH.iter().sum::<usize>() + WIDTH.len();
    let size = prefix + 59 * 25 + 2;
    let mut converted = header().into_bytes();
    let mut seen = BTreeSet::new();
    for row in rows.chunks(size) {
        if row.len() != size || row[size - 1] != b'\n' || crc(&row[..size - 2]) != row[size - 2] {
            return Err(io::Error::other(
                "Damaged Phase 4b CSV. Original unchanged. Choose a new --record path.",
            ));
        }
        let mut fields = Vec::new();
        let mut pos = 0;
        for w in WIDTH {
            let value = std::str::from_utf8(&row[pos + 1..pos + w - 1]).map_err(|_| bad())?;
            fields.push(value.trim_end().replace("\"\"", "\""));
            pos += w + 1;
        }
        let k = key(&fields)?;
        if !seen.insert(k.clone()) {
            return Err(bad());
        }
        let nums = std::str::from_utf8(&row[prefix..size - 3])
            .map_err(|_| bad())?
            .split(',')
            .map(str::trim)
            .collect::<Vec<_>>();
        let totals = Totals::parse(&nums).ok_or_else(bad)?;
        converted.extend(line(&k, &totals)?);
    }
    replace_legacy(f, path, &old, &converted, ".phase4b.bak")
}
fn migrate_c(f: &File, path: &std::path::Path) -> io::Result<()> {
    let mut old = vec![0; usize::try_from(f.metadata()?.len()).map_err(|_| bad())?];
    f.read_exact_at(&mut old, 0)?;
    let rows = old
        .strip_prefix(legacy_header().as_bytes())
        .ok_or_else(bad)?;
    let mut converted = header().into_bytes();
    let mut seen = BTreeSet::new();
    for row in rows.chunks(ROW) {
        if row.len() != ROW || row[ROW - 1] != b'\n' || crc(&row[..ROW - 2]) != row[ROW - 2] {
            return Err(bad());
        }
        let body = std::str::from_utf8(&row[..ROW - 3]).map_err(|_| bad())?;
        let mut fields = Vec::new();
        let mut rest = body;
        for i in 0..27 {
            let end = boundary(rest, 1).ok_or_else(bad)?;
            if i == 0 || i >= 9 {
                fields.push(
                    rest[..end - 1]
                        .strip_prefix('"')
                        .and_then(|v| v.strip_suffix('"'))
                        .ok_or_else(bad)?
                        .replace("\"\"", "\""),
                );
            }
            rest = &rest[end..];
        }
        let k = key(&fields)?;
        if !seen.insert(k.clone()) {
            return Err(bad());
        }
        let a = Totals::parse(
            &rest
                .rsplit_once(',')
                .ok_or_else(bad)?
                .0
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>(),
        )
        .ok_or_else(bad)?;
        converted.extend(line(&k, &a)?);
    }
    replace_legacy(f, path, &old, &converted, ".phase4c.bak")
}
fn replace_legacy(
    f: &File,
    path: &std::path::Path,
    old: &[u8],
    converted: &[u8],
    suffix: &str,
) -> io::Result<()> {
    let mut backup = path.as_os_str().to_owned();
    backup.push(suffix);
    let copy = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(backup)?;
    copy.write_all_at(old, 0)?;
    copy.sync_all()?;
    f.write_all_at(converted, 0)?;
    f.set_len(converted.len() as u64)?;
    f.sync_data()
}
#[derive(Default)]
struct Store {
    file: Option<File>,
    rows: BTreeMap<String, (u64, Totals)>,
    free: Vec<u64>,
    end: u64,
}
impl Store {
    fn open(path: &std::path::Path) -> io::Result<Self> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?
        }
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .mode(0o600)
            .read(true)
            .write(true)
            .open(path)?;
        f.try_lock()
            .map_err(|e| io::Error::other(format!("CSV lock: {e}")))?;
        let h = header();
        if f.metadata()?.len() == 0 {
            f.write_all_at(h.as_bytes(), 0)?;
            f.sync_data()?
        }
        let mut marker = [0; 18];
        f.read_exact_at(&mut marker, 0)?;
        if marker.starts_with(b"Identifier,Family") {
            migrate(&f, path)?;
        }
        if marker.starts_with(b"Identifier,Out ") {
            migrate_c(&f, path)?;
        }
        // A later SIA build can reuse a file of the same schema.
        use std::io::{BufRead, Read};
        let mut reader = std::io::BufReader::new((&f).take(16384));
        let mut meta = String::new();
        let mut columns = String::new();
        reader.read_line(&mut meta)?;
        reader.read_line(&mut columns)?;
        let (prefix, version) = meta.trim_end().rsplit_once(',').ok_or_else(bad)?;
        if prefix == "SIA Benchmark,0.1,Minimum compatible,0.1,SIA version"
            && !version.is_empty()
            && columns == v1_header().split_once('\n').unwrap().1
        {
            let mut old = vec![0; usize::try_from(f.metadata()?.len()).map_err(|_| bad())?];
            f.read_exact_at(&mut old, 0)?;
            let mut converted = h.clone().into_bytes();
            let mut seen = BTreeSet::new();
            for row in old[meta.len() + columns.len()..].chunks(ROW) {
                if row.len() != ROW || row[ROW - 1] != b'\n' || crc(&row[..ROW - 2]) != row[ROW - 2]
                {
                    return Err(bad());
                }
                let (k, a) = parse_row(
                    std::str::from_utf8(&row[..ROW - 3]).map_err(|_| bad())?,
                    true,
                )?;
                converted.extend(line(&k, &a)?);
                if !seen.insert(k) {
                    return Err(bad());
                }
            }
            replace_legacy(&f, path, &old, &converted, ".v0.1.bak")?;
            drop(reader);
            drop(f);
            return Self::open(path);
        }
        let (expected, headings) = h.split_once('\n').unwrap();
        if prefix != expected.rsplit_once(',').unwrap().0
            || version.is_empty()
            || columns != headings
        {
            return Err(bad());
        }
        let len = ROW;
        let mut store = Self {
            end: (meta.len() + columns.len()) as u64,
            ..Default::default()
        };
        let mut row = vec![0; len];
        let size = f.metadata()?.len();
        while store.end < size {
            let off = store.end;
            if size - off < len as u64 {
                eprintln!("Ignoring partial CSV tail at {off}");
                break;
            }
            f.read_exact_at(&mut row, off)?;
            store.end += len as u64;
            if row[len - 1] != b'\n' {
                return Err(bad());
            }
            let parse = || {
                if crc(&row[..len - 2]) != row[len - 2] {
                    return None;
                }
                let body = std::str::from_utf8(&row[..len - 3]).ok()?;
                parse_row(body, false).ok()
            };
            if let Some((k, a)) = parse() {
                if store.rows.insert(k, (off, a)).is_some() {
                    return Err(bad());
                }
            } else {
                eprintln!("Ignoring invalid CSV row at {off}");
                store.free.push(off)
            }
        }
        store.file = Some(f);
        Ok(store)
    }
    // Update one fixed-width record so write cost does not grow with the number of models.
    fn update(&mut self, k: String, update: impl FnOnce(&mut Totals)) -> io::Result<()> {
        let f = self.file.as_ref().unwrap();
        let existing = self.rows.get(&k);
        let mut a = existing.map(|(_, a)| a.clone()).unwrap_or_default();
        update(&mut a);
        let new = line(&k, &a)?;
        let off = if let Some((off, old)) = existing {
            let prev = line(&k, old)?;
            let last = new.len() - 2;
            f.write_all_at(b"!", *off + last as u64)?;
            // Merge changes separated by less than eight unchanged bytes.
            let mut start = None;
            let mut end = 0;
            for i in 0..last {
                if prev[i] != new[i] {
                    start.get_or_insert(i);
                    end = i + 1
                }
                if i >= end + 8 || i + 1 == last {
                    if let Some(first) = start.take() {
                        f.write_all_at(&new[first..end], *off + first as u64)?
                    }
                }
            }
            f.write_all_at(&new[last..last + 1], *off + last as u64)?;
            *off
        } else {
            let off = self.free.pop().unwrap_or(self.end);
            f.write_all_at(&new, off)?;
            f.sync_data()?;
            self.end = self.end.max(off + new.len() as u64);
            off
        };
        self.rows.insert(k, (off, a));
        Ok(())
    }
}
#[derive(Default)]
struct Run {
    event: Event,
    start: f64,
    last: f64,
    partial: bool,
    prompt_ms: Option<f64>,
    peak: u64,
    peak_pct: f64,
    baseline: [Option<f64>; 4],
    phase: [f64; 2],
    tokens: [f64; 2],
    integral: [f64; 12],
    coverage: [f64; 12],
}
impl Run {
    fn server_rates(&mut self, after: [Option<f64>; 4]) {
        for i in 0..2 {
            let j = 2 * i;
            if let (Some(n), Some(s), Some(old_n), Some(old_s)) = (
                after[j],
                after[j + 1],
                self.baseline[j],
                self.baseline[j + 1],
            ) {
                let count = n - old_n;
                if count > 0.
                    && s > old_s
                    && (i != 0 || self.event.counts[1].is_none_or(|v| count == v as f64))
                    && self.event.counts[i + 1].is_none_or(|v| count >= v as f64)
                {
                    self.tokens[i] = count;
                    self.phase[i] = s - old_s;
                    if i == 0 {
                        self.prompt_ms = Some(self.phase[0] * 1000.);
                    }
                    if i == 1 {
                        self.event.counts[2] = Some(count as u64);
                    }
                }
            }
        }
    }

    fn prompt_totals(&mut self) {
        // Only use a complete, matching prefill. Never divide the first
        // sampled count by a guessed polling interval.
        if self.event.counts[2].is_some_and(|n| n > 0) && self.event.counts[1].is_some() {
            let [tokens, seconds, _, _] = self.event.totals;
            self.server_rates([tokens, seconds, None, None]);
        }
    }

    fn track_context(&mut self) {
        if let Some((n, cap)) = self.event.context.filter(|(_, cap)| *cap > 0) {
            self.peak = self.peak.max(n);
            self.peak_pct = self.peak_pct.max(n as f64 * 100. / cap as f64);
        }
    }
    fn reuse(&self) -> Option<(u64, u64)> {
        let cached = self.event.cached?;
        let total = cached.checked_add(self.event.counts[1]?)?;
        (total > 0 && self.event.counts[2]? > 0).then_some((cached, total))
    }
    fn averages(&self) -> [Option<f64>; 5] {
        let ratio = |n: f64, d: f64| (d > 0.).then(|| n / d);
        [
            ratio(self.tokens[0], self.phase[0]),
            ratio(self.tokens[1], self.phase[1]),
            self.event.counts[2]
                .filter(|_| !self.partial && self.coverage[10] >= self.last - self.start - 0.001)
                .and_then(|n| ratio(self.integral[10], 3.6 * n as f64).filter(|x| *x > 0.)),
            self.prompt_ms,
            self.reuse().map(|(c, n)| 100. * c as f64 / n as f64),
        ]
    }
    // Accumulate hardware readings over the observed request interval.
    fn sample(&mut self, t: f64, next: &Event, values: [Option<f64>; 11]) {
        let dt = t - self.last;
        for i in 0..2 {
            if let (Some(a), Some(b)) = (self.event.counts[i + 1], next.counts[i + 1]) {
                if b > a {
                    self.tokens[i] += (b - a) as f64;
                    self.phase[i] += dt
                }
            }
        }
        for (i, v) in values[..10]
            .iter()
            .copied()
            .chain([values[8].zip(values[9]).map(|(c, g)| c + g), values[10]])
            .enumerate()
        {
            if let Some(v) = v.filter(|n| n.is_finite() && *n >= 0.) {
                self.integral[i] += v * dt;
                self.coverage[i] += dt
            }
        }
        self.last = t;
    }
    fn finish(self, a: &mut Totals, reason: &str) {
        let elapsed = self.last - self.start;
        if let Some(ms) = self.prompt_ms {
            a.prompt_ms += ms;
            a.prompts += 1;
        }
        if let Some((c, n)) = self.reuse() {
            a.cached += c;
            a.prompt_total += n;
        }
        a.peak = a.peak.max(self.peak);
        a.peak_pct = a.peak_pct.max(self.peak_pct);
        a.n += 1;
        a.duration += elapsed;
        let fail = match reason {
            "cancelled" | "canceled" | "abort" => Some(0),
            "context" | "context_length_exceeded" => Some(1),
            "length" | "limit" => Some(2),
            "error" | "server_error" => Some(3),
            "failed" | "failure" | "content_filter" => Some(4),
            _ => None,
        };
        if let Some(i) = fail {
            a.fail[i] += 1
        }
        if elapsed > 300. {
            a.slow += 1
        }
        if fail.is_some() || elapsed > 300. {
            a.failed += 1
        }
        for (i, n) in [
            self.reuse().map(|(_, n)| n).or(self.event.counts[0]),
            self.event.counts[2],
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(n) = n {
                a.add(i, n as f64, 1.)
            }
            a.add(i + 2, self.tokens[i], self.phase[i]);
        }
        for i in 0..11 {
            a.add(i + 4, self.integral[i], self.coverage[i])
        }
        a.npu_sum += self.integral[11];
        a.npu_time += self.coverage[11];
        if self.coverage[10] >= elapsed - 0.001 && self.integral[10] > 0. {
            if let Some(n) = self.event.counts[2] {
                a.add(15, 3.6 * n as f64, self.integral[10])
            }
        }
    }
}
type Observation = (String, f64, Option<i64>, [Option<f64>; 4]);
#[derive(Default)]
struct Recorder {
    path: PathBuf,
    store: Store,
    host: Vec<String>,
    run: Option<Run>,
    averages: [Option<f64>; 5],
    previous: Option<Observation>,
    elapsed: Option<f64>,
    sampled_prompt: Option<f64>,
}
impl Recorder {
    fn observe(
        &mut self,
        t: f64,
        event: Option<Event>,
        values: [Option<f64>; 11],
    ) -> io::Result<()> {
        let Some(e) = event else {
            self.elapsed = None;
            self.sampled_prompt = None;
            self.averages = Default::default();
            self.previous = None;
            self.run = None;
            return Ok(());
        };
        let last = self
            .previous
            .replace((e.worker.clone(), t, e.task, e.totals));
        // Long idle gaps invalidate timing baselines, not the last displayed result.
        if e.task.is_none()
            && last
                .as_ref()
                .is_some_and(|(w, p, _, _)| w == &e.worker && t > *p && t - *p >= 2.6)
        {
            self.run = None;
            return Ok(());
        }
        let Some((_, prior_time, prior, totals)) =
            last.filter(|(w, p, _, _)| *w == e.worker && t > *p && t - *p < 2.6)
        else {
            self.run = None;
            self.elapsed = None;
            self.sampled_prompt = None;
            self.averages = Default::default();
            if e.task.is_some() && self.store.file.is_none() {
                self.run = Some(Run {
                    event: e,
                    partial: true,
                    start: t,
                    last: t,
                    ..Default::default()
                });
            }
            return Ok(());
        };
        if let Some(mut run) = self.run.take() {
            if e.task == run.event.task {
                if run.event.counts[1..]
                    .iter()
                    .zip(&e.counts[1..])
                    .any(|(a, b)| a.zip(*b).is_some_and(|(x, y)| y < x))
                {
                    self.elapsed = None;
                    self.sampled_prompt = None;
                    self.averages = Default::default();
                    return Ok(());
                }
                // Only estimate prefill when both sides of the transition were observed.
                if run.event.counts[2] == Some(0)
                    && e.counts[2].is_some_and(|n| n > 0)
                    && !run.partial
                {
                    self.sampled_prompt = Some(t - run.start);
                }
                run.sample(t, &e, values);
                run.event = e;
                // Prompt totals may be published before generation finishes.
                run.prompt_totals();
                self.elapsed = (!run.partial).then_some(t - run.start);
                run.track_context();
                self.averages = run.averages();
                self.run = Some(run);
                return Ok(());
            }
            run.sample(t, &Event::default(), values);
            self.elapsed = (!run.partial).then_some(t - run.start);
            // Only attribute server totals when this task is bracketed by idle polls.
            if e.task.is_none() {
                run.server_rates(e.totals);
                if let Some((n, cap)) = e.context.filter(|(_, cap)| *cap > 0) {
                    run.peak = run.peak.max(n);
                    run.peak_pct = run.peak_pct.max(n as f64 * 100. / cap as f64);
                }
            }

            self.averages = run.averages();
            if self.store.file.is_some() {
                let mut fields = run.event.config.clone();
                if fields.len() != 19 {
                    return Err(bad());
                }
                let extra = fields.split_off(16);
                fields.extend(self.host.clone());
                fields.extend(extra);
                let reason = if e.task.is_none() { &e.reason } else { "" };
                self.store
                    .update(key(&fields)?, |a| run.finish(a, reason))?;
            }
        }
        if e.task.is_some() && e.task != prior {
            self.elapsed = None;
            self.sampled_prompt = None;
            self.averages = Default::default();
            self.run = Some(Run {
                baseline: if prior.is_none() { totals } else { [None; 4] },
                start: t,
                last: t,
                event: e,
                ..Default::default()
            });
            let run = self.run.as_mut().unwrap();
            // For a multi-poll prefill, include the first batch in sampled rates.
            // A matching server delta supersedes this estimate when available.
            if prior.is_none() && run.event.counts[2] == Some(0) {
                if let Some(n) = run.event.counts[1].filter(|n| *n > 0) {
                    run.tokens[0] = n as f64;
                    run.phase[0] = t - prior_time;
                }
            }
            run.track_context();
            run.prompt_totals();
            if run.phase[0] > 0. {
                self.averages = run.averages();
            }
            self.elapsed = Some(0.);
        }

        Ok(())
    }
}
#[derive(Default)]
pub struct Live(Recorder);
pub fn tick(live: &mut Live, t: f64, r: &mut ai::Reading, values: [Option<f64>; 11]) {
    if !enabled() {
        let _ = live.0.observe(t, r.event.take(), values);
        r.avg = live.0.averages;
        r.elapsed = live.0.elapsed;
        r.sampled_prompt = live.0.sampled_prompt;
        return;
    }
    let mut state = STATE.lock().unwrap();
    if let Some(rec) = state.as_mut() {
        if let Err(err) = rec.observe(t, r.event.take(), values) {
            eprintln!("Recording stopped: {err}");
            *state = None;
            ON.store(false, Ordering::Release)
        } else {
            r.avg = rec.averages;
            r.elapsed = rec.elapsed;
            r.sampled_prompt = rec.sampled_prompt;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_ids() {
        assert_eq!(
            names("Qwen3.5-4B-Q4_K_M"),
            [
                "Qwen3.5-4B-Q4_K_M",
                "Qwen",
                "3.5",
                "4B",
                "Qwen3.5-4B",
                "Q4_K_M"
            ]
        );
        assert_eq!(names("Inkling-2-Mini-UD-Q2_K_XL")[5], "UD-Q2_K_XL");
        assert_eq!(names("Unknown-Model")[4], "Unknown-Model");
    }
    #[test]
    fn time_limit_overlap_and_energy() {
        let mut a = Totals::default();
        for seconds in [300., 301.] {
            let mut run = Run::default();
            run.event.counts[2] = Some((100. * seconds) as u64);
            let mut values = [None; 11];
            values[8] = Some(50.);
            values[9] = Some(150.);
            run.sample(seconds, &Event::default(), values);
            run.finish(&mut a, if seconds > 300. { "cancelled" } else { "stop" });
        }
        assert_eq!((a.n, a.failed, a.fail[0], a.slow), (2, 1, 1, 1));
        assert_eq!(a.columns()[25], "0.55556");
        assert_eq!(a.columns()[13], "50.00000");
        assert_eq!(a.columns()[14], "");
    }
    #[test]
    fn rates_and_resets() {
        let mut run = Run {
            baseline: [Some(20.), Some(1.), Some(10.), Some(1.)],
            ..Default::default()
        };
        run.server_rates([Some(220.), Some(1.5), Some(160.), Some(6.)]);
        run.server_rates([Some(1.), Some(0.), Some(0.), Some(0.)]);
        assert_eq!(run.tokens, [200., 150.]);
        assert_eq!(run.phase, [0.5, 5.]);
    }
    #[test]
    fn in_place_restart_and_crc() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "sia-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let p = dir.join("test.csv");
        let k = |name: &str| {
            let mut fields = vec![String::new(); 19];
            fields[0] = name.into();
            key(&fields).unwrap()
        };
        let a = k("A,µ\"");
        let b = k("B");
        let mut s = Store::open(&p)?;
        assert!(Store::open(&p).is_err());
        s.update(a.clone(), |v| v.n = 9)?;
        s.update(b.clone(), |v| v.n = 2)?;
        let offset = s.rows[&b].0;
        let before = fs::read(&p)?;
        s.update(a.clone(), |v| v.n += 1)?;
        drop(s);
        let after = fs::read(&p)?;
        assert_eq!(&after[offset as usize..], &before[offset as usize..]);
        let s = Store::open(&p)?;
        assert_eq!(s.rows[&a].1.n, 10);
        s.file.as_ref().unwrap().write_all_at(b"!", offset - 2)?;
        drop(s);
        let mut s = Store::open(&p)?;
        assert!(!s.rows.contains_key(&a));
        assert!(s.rows.contains_key(&b));
        s.update(a.clone(), |v| v.n = 1)?;
        assert_eq!(s.end, after.len() as u64);
        s.file.as_ref().unwrap().write_all_at(b"X", offset + 1)?;
        drop(s);
        let s = Store::open(&p)?;
        assert!(s.rows.contains_key(&a));
        assert!(!s.rows.contains_key(&b));
        drop(s);
        fs::remove_dir_all(dir)
    }
}

#[test]
fn compact_display_and_distinct_configurations() {
    let mut fields = vec![String::new(); 19];
    fields[0] = "A very long identifier with a shared opening and Unicode µ".into();
    let first = key(&fields).unwrap();
    fields[0] += "2";
    assert_ne!(first, key(&fields).unwrap());
    let mut totals = Totals {
        n: 20,
        failed: 1,
        ..Default::default()
    };
    totals.add(3, 10866., 100.);
    totals.add(2, 53956., 100.);
    totals.add(15, 2164., 1000.);
    let row = String::from_utf8(line(&first, &totals).unwrap()).unwrap();
    assert!(row.contains(",108.7,539.6,5,0.462,"));
    assert!(row.contains(",108.66000,"));
    let h = header();
    let h = h.lines().nth(1).unwrap();
    assert_eq!(
        h.split(',').count(),
        h.split(',').collect::<BTreeSet<_>>().len()
    );
    assert_eq!(h.split(',').count(), row.split(',').count());
}
#[test]
fn idle_preserves_averages_and_new_task_clears_them() {
    let mut r = Recorder::default();
    let mut e = Event {
        totals: [Some(0.); 4],
        ..Default::default()
    };
    let mut power = [None; 11];
    power[8] = Some(50.);
    power[9] = Some(150.);
    let mut send = |t, e: &Event| {
        r.observe(t, Some(e.clone()), power).unwrap();
        r.averages
    };
    send(0., &e);
    e.task = Some(7);
    e.cached = Some(80);
    e.counts = [Some(100), Some(20), Some(10)];
    send(1., &e);
    e.counts[2] = Some(40);
    assert_eq!(send(2., &e)[1], Some(30.));
    e.task = None;
    e.totals = [Some(20.), Some(0.125), Some(50.), Some(2.)];
    let a = send(3., &e);
    assert_eq!(
        a,
        [
            Some(160.),
            Some(25.),
            Some(400. / 180.),
            Some(125.),
            Some(80.)
        ]
    );
    assert_eq!(send(4., &e), a);
    assert_eq!(send(60., &e), a);
    e.task = Some(8);
    assert_eq!(send(61., &e), [None; 5]);
}
#[test]
fn migration_preserves_quoted_names_and_legacy_bytes() -> io::Result<()> {
    let path = std::env::temp_dir().join(format!("sia-migration-{}.csv", std::process::id()));
    let mut original = legacy_header().into_bytes();
    let mut row = b"\"Qwen,3\",1,2,3,4,5,6,7,8,".to_vec();
    for i in 1..19 {
        row.extend(format!("\"field{i}\",").as_bytes());
    }
    let a = Totals {
        n: 9,
        ..Default::default()
    };
    row.extend(a.columns()[..59].join(",").as_bytes());
    row.push(b',');
    row.resize(ROW - 3, b' ');
    row.push(b',');
    row.push(crc(&row));
    row.push(b'\n');
    original.extend(row);
    OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)?
        .write_all_at(&original, 0)?;
    let store = Store::open(&path)?;
    assert_eq!(store.rows.values().next().unwrap().1.n, 9);
    let text = fs::read_to_string(&path)?;
    assert!(text.contains("\"Qwen,3\""));
    assert!(!text.contains("field16"));
    let backup = path.with_extension("csv.phase4c.bak");
    assert_eq!(fs::read(&backup)?, original);
    fs::remove_file(backup)?;
    fs::remove_file(path)
}
#[test]
fn hash_excludes_local_hostname_and_changes_with_configuration() {
    let mut fields = vec![String::new(); 23];
    fields[0] = "Qwen3.5-4B-Q4_K_M".into();
    fields[16] = "Aspirin".into();
    let a = key(&fields).unwrap();
    fields[16] = "Laptop".into();
    assert_eq!(key(&fields).unwrap(), a);
    fields[10] = "65536".into();
    assert_ne!(key(&fields).unwrap(), a);
}
#[test]
fn repeated_task_counter_reset_discards_run() {
    let mut r = Recorder::default();
    let mut e = Event {
        task: Some(1),
        counts: [Some(20), Some(20), Some(15)],
        ..Default::default()
    };
    r.observe(0., Some(e.clone()), [None; 11]).unwrap();
    e.counts[2] = Some(17);
    r.observe(1., Some(e.clone()), [None; 11]).unwrap();
    assert_eq!(r.averages[1], Some(2.));
    e.counts[2] = Some(1);
    r.observe(2., Some(e), [None; 11]).unwrap();
    assert!(r.run.is_none());
    assert_eq!(r.averages, [None; 5]);
}

#[test]
fn short_prompt_before_first_sample_and_elapsed_survive_idle() {
    let mut rec = Recorder::default();
    let mut e = Event {
        totals: [Some(0.); 4],
        ..Default::default()
    };
    let mut watts = [None; 11];
    watts[8] = Some(25.);
    watts[9] = Some(155.);
    rec.observe(0., Some(e.clone()), watts).unwrap();
    e.task = Some(2);
    e.counts = [Some(55), Some(50), Some(20)];
    e.totals = [Some(50.), Some(0.1), None, None];
    rec.observe(1., Some(e.clone()), watts).unwrap();
    assert_eq!(rec.averages[0], Some(500.));
    assert_eq!(rec.averages[3], Some(100.));
    e.task = None;
    rec.observe(2., Some(e.clone()), watts).unwrap();
    rec.observe(4., Some(e), watts).unwrap();
    assert_eq!(rec.elapsed, Some(1.));
    assert_eq!(rec.averages[2], Some(2.5));
    assert_eq!(rec.averages[0], Some(500.));
}

#[test]
fn multi_batch_prompt_without_metrics() {
    let mut rec = Recorder::default();
    let mut e = Event::default();
    rec.observe(0., Some(e.clone()), [None; 11]).unwrap();
    e.task = Some(7);
    for (t, n, out) in [(1., 2048, 0), (2., 4096, 0), (3., 6144, 0), (4., 8192, 10)] {
        e.counts = [Some(n + out), Some(n), Some(out)];
        rec.observe(t, Some(e.clone()), [None; 11]).unwrap();
        assert_eq!(rec.averages[0], Some(2048.));
    }
    assert_eq!(rec.sampled_prompt, Some(3.));
    assert_eq!(rec.averages[3], None);
    e.task = None;
    rec.observe(5., Some(e), [None; 11]).unwrap();
    assert_eq!(rec.averages[0], Some(2048.));
}

#[test]
fn format_v2_round_trip() -> io::Result<()> {
    let mut fields = vec![String::new(); 26];
    fields[0] = "Example, model".into();
    fields[10] = "32768".into();
    fields[23] = "8".into();
    fields[24] = "20".into();
    fields[25] = "CUDA0".into();
    let k = key(&fields)?;
    let mut a = Totals {
        npu_sum: 150.,
        npu_time: 3.,
        ..Default::default()
    };
    a.add(15, 360., 180.);
    let row = line(&k, &a)?;
    let body = std::str::from_utf8(&row[..ROW - 3]).unwrap();
    assert!(body.contains(",0.5,\"32768\","));
    let (other, stored) = parse_row(body, false)?;
    assert_eq!(other, k);
    assert_eq!(line(&other, &stored)?, row);
    assert_eq!(stored.npu_sum / stored.npu_time, 50.);
    let (meta, _) = take(&k, 24)?;
    let (id, rest) = take(meta, 1)?;
    let old = format!("{id},,,2,0,,,,{rest}{}, ", a.columns().join(","));
    let (legacy, migrated) = parse_row(&old, true)?;
    assert!(legacy.starts_with(meta));
    assert!(String::from_utf8(line(&legacy, &migrated)?)
        .unwrap()
        .contains(",0.5,\"32768\","));
    Ok(())
}
