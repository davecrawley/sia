// Local AI telemetry. Only the native host polls llama.cpp. Both viewers render the same readings.
use super::*;
#[cfg(not(target_arch = "wasm32"))]
use serde_json::Value;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    io::Read,
    sync::mpsc::{self, Receiver, SyncSender},
};

#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Reading {
    model: String,
    info: String,
    state: String,
    context: Option<(u64, u64)>,
    last: bool,
    pub rates: [Option<f64>; 2],
    pub avg: [Option<f64>; 5],
    #[serde(default)]
    pub elapsed: Option<f64>,
    #[serde(default)]
    pub sampled_prompt: Option<f64>,
    #[serde(default)]
    timing_available: bool,
    #[serde(default)]
    power_missing: [bool; 2],
    pub efficiency: Option<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(skip)]
    pub event: Option<record::Event>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct Client {
    output: VecDeque<(Instant, u64, f64)>,
    metrics_seen: Option<String>,
    idle: Option<(String, Instant)>,
    unavailable: Option<(String, Instant)>,
    retained: Option<(String, u64, u64)>,
    previous: Option<(String, Instant, [Option<u64>; 2])>,
    log: Option<(String, String)>,
}

fn context_warning(used: u64, cap: u64) -> Option<Color32> {
    match (100 * u128::from(used)) / u128::from(cap.max(1)) {
        0..=69 => None,
        70..=89 => Some(Color32::YELLOW),
        90..=99 => Some(Color32::from_rgb(255, 155, 0)),
        _ => Some(Color32::RED),
    }
}

// Router projections can differ substantially from the loaded instance.
#[cfg(not(target_arch = "wasm32"))]
fn weight_split(m: &Value) -> Option<String> {
    let rows = m["memory"]["effective"]["devices"].as_array()?;
    let mut gpu = 0u64;
    let mut host = None;
    for row in rows {
        let bytes = row["model"].as_u64()?;
        match row["kind"].as_str()? {
            "host" if host.is_none() => host = Some(bytes),
            "device" if row["name"].as_str()?.starts_with("CUDA") => {
                gpu = gpu.checked_add(bytes)?
            }
            "buffer_type" | "device" if bytes == 0 => (),
            _ => return None,
        }
    }
    let host = host?;
    let total = gpu.checked_add(host)?;
    if total == 0 {
        return None;
    }
    let share = 100.0 * gpu as f64 / total as f64;
    let pct = if gpu > 0 && share < 0.1 {
        "<0.1".into()
    } else if host > 0 && share > 99.9 {
        ">99.9".into()
    } else {
        format!("{share:.1}")
    };
    let mib = 1048576.;
    Some(format!(
        "Weights  GPU {pct}% ({:.0} MiB)  RAM {:.0} MiB",
        gpu as f64 / mib,
        host as f64 / mib
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn get(url: &str) -> Option<Vec<u8>> {
    const LIMIT: u64 = 1024 * 1024;
    let response = ureq::AgentBuilder::new()
        .try_proxy_from_env(false)
        .redirects(0)
        .timeout(Duration::from_millis(
            if url.contains("/slots?") || url.contains("/metrics?") {
                1800
            } else {
                450
            },
        ))
        .build()
        .get(url)
        .call()
        .ok()?;
    if response.status() != 200 {
        return None;
    }
    let mut bytes = Vec::new();
    response
        .into_reader()
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= LIMIT as usize).then_some(bytes)
}
#[cfg(not(target_arch = "wasm32"))]
fn json(url: &str) -> Option<Value> {
    serde_json::from_slice(&get(url)?).ok()
}
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn arg<'a>(args: &'a [Value], key: &str) -> Option<&'a str> {
    args.windows(2).find(|a| a[0] == key)?.get(1)?.as_str()
}
#[cfg(not(target_arch = "wasm32"))]
fn encode(id: &str) -> String {
    let mut result = String::new();
    for b in id.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            result.push(b as char)
        } else {
            result.push_str(&format!("%{b:02X}"))
        }
    }
    result
}

#[cfg(not(target_arch = "wasm32"))]
fn layers(text: &str, file: &str) -> Option<String> {
    let mut found = false;
    let mut count = None;
    for line in text.lines() {
        if (line.contains("loading model")
            || line.contains("loaded meta data")
            || line.contains("load_model: model"))
            && line.contains(".gguf")
        {
            found = line.contains(file);
            count = None;
        }
        if found {
            if let Some((_, tail)) = line.split_once("offloaded ") {
                let (n, _) = tail.split_once(" layers to GPU")?;
                let (a, b) = n.split_once('/')?;
                let (a, b) = (a.parse::<u32>().ok()?, b.parse::<u32>().ok()?);
                if a <= b && b > 0 {
                    count = Some(format!("GPU {a}/{b} layers (last log)"))
                }
            }
        }
    }
    count
}
#[cfg(not(target_arch = "wasm32"))]
fn read_log(file: &str) -> Option<String> {
    use std::io::{Seek, SeekFrom};
    let path = std::env::var_os("SIA_LLAMA_LOG")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| std::path::PathBuf::from(h).join(".config/open-webui/sia-llama.log"))
        })?;
    let path = std::path::Path::new(&path);
    if !path.is_file() {
        return None;
    }
    let mut f = std::fs::File::open(path).ok()?;
    let start = f.metadata().ok()?.len().saturating_sub(1024 * 1024);
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    f.take(1024 * 1024).read_to_end(&mut buf).ok()?;
    layers(&String::from_utf8_lossy(&buf), file)
}
#[cfg(not(target_arch = "wasm32"))]
fn metric(text: &str, key: &str) -> Option<f64> {
    let mut fields = text
        .lines()
        .map(str::split_whitespace)
        .find(|f| f.clone().next() == Some(key))?;
    let n = fields.nth(1)?.parse::<f64>().ok()?;
    (n.is_finite() && n >= 0.).then_some(n)
}
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn decoded(s: &Value) -> Option<u64> {
    let next = &s["next_token"];
    next.get(0).unwrap_or(next)["n_decoded"].as_u64()
}
#[cfg(not(target_arch = "wasm32"))]
fn valid_slots(slots: &Value) -> Option<&Vec<Value>> {
    slots
        .as_array()
        .filter(|v| !v.is_empty() && v.iter().all(|s| s["is_processing"].is_boolean()))
}
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn context(s: &Value) -> Option<(u64, u64)> {
    let cap = s["n_ctx"].as_u64().filter(|x| *x > 0)?;
    let used = s["n_prompt_tokens"].as_u64()?;
    Some((used, cap))
}
// Use the visible output peak as a stable reference. Prompt processing
// and generation often happen at different times in the same request.
fn rate_scale(
    history: &[RollingSeries; 2],
    show: [bool; 2],
    xmin: f64,
    xmax: f64,
) -> (f64, Vec<[f64; 2]>) {
    let output = if show[1] {
        history[1].min_max(xmin, xmax, 1.).map_or(0., |(_, y)| y)
    } else {
        0.
    };
    let mut high = output.max(1.);
    let mut peaks = Vec::new();
    if !show[0] {
        return (high, peaks);
    }
    let points = &history[0].points;
    let mut i = points.partition_point(|p| p[0] < xmin);
    let above = |y: f64| output > 0. && y.is_finite() && y > 2. * output;
    // Include the start of a burst straddling the left edge.
    while i > 0 && above(points[i - 1][1]) {
        i -= 1
    }
    while i < points.len() && points[i][0] <= xmax {
        let [x, y] = points[i];
        if !above(y) {
            if y.is_finite() {
                high = high.max(y)
            }
            i += 1;
            continue;
        }
        let start = if i > 0 { points[i - 1][0] } else { x - 1. };
        let mut peak = None;
        while i < points.len() && points[i][0] <= xmax && above(points[i][1]) {
            let p = points[i];
            if p[0] >= xmin && peak.is_none_or(|q: [f64; 2]| p[1] > q[1]) {
                peak = Some(p)
            }
            i += 1;
        }
        if let Some(p) = peak {
            // Allow 50 ms scheduler jitter around three one-second polls.
            if points[i - 1][0] - start <= 3.05 {
                peaks.push(p)
            } else {
                high = high.max(p[1])
            }
        }
    }
    peaks.retain(|p| p[1] > high * 1.1);
    (high, peaks)
}

#[cfg(not(target_arch = "wasm32"))]
fn capacity_label(router: Option<u64>, slot: Option<u64>) -> String {
    match (router.filter(|n| *n > 0), slot.filter(|n| *n > 0)) {
        (Some(r), Some(s)) if r != s => format!("Context {s} · Router {r}"),
        (_, Some(s)) => format!("Context {s}"),
        (Some(r), None) => format!("Router context {r}"),
        _ => "Context —".into(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Client {
    // The server snapshots the counter somewhere between send and receipt.
    // Measure only the slots request, excluding model discovery and JSON parsing.
    fn delta(
        &mut self,
        key: String,
        sent: Instant,
        received: Instant,
        counts: [Option<u64>; 2],
    ) -> [Option<f64>; 2] {
        let latency = received.duration_since(sent);
        let now = sent + latency / 2;
        let prior = self
            .previous
            .replace((key.clone(), now, counts))
            .filter(|(old, t, _)| {
                *old == key && now > *t && now.duration_since(*t) <= Duration::from_secs(4)
            });
        // Preserve the short input bursts. Only output needs a rolling estimate.
        let input = prior.as_ref().and_then(|(_, t, prev)| {
            Some(counts[0]?.checked_sub(prev[0]?)? as f64 / now.duration_since(*t).as_secs_f64())
        });
        if prior.as_ref().is_none_or(|(_, _, p)| p[1].is_none())
            || counts[1].is_none()
            || self
                .output
                .back()
                .is_some_and(|(_, n, _)| counts[1] < Some(*n))
        {
            self.output.clear();
        }
        let Some(n) = counts[1] else {
            return [input, None];
        };
        // Keep only the last zero during prefill. Otherwise long prompts
        // would artificially depress the first few generation readings.
        if n == 0 {
            self.output.clear();
        }
        // Four observations cover about three seconds at the normal cadence.
        // Ordinary fast polls have equal weight. A slow reply has a wider
        // timing uncertainty, so give it less influence at BOTH ends.
        while self.output.len() >= 4
            || self
                .output
                .front()
                .is_some_and(|(t, _, _)| now.duration_since(*t) > Duration::from_secs(4))
        {
            self.output.pop_front();
        }
        let weight = (0.05 / latency.as_secs_f64().max(0.05)).powi(2);
        self.output.push_back((now, n, weight));
        // With only two observations, weighting cannot correct an uncertain
        // interval. Wait for another reading if latency dominates the span.
        if self.output.len() == 2 && n > 0 {
            let span = now.duration_since(self.output[0].0).as_secs_f64();
            let uncertainty = 0.05 / weight.min(self.output[0].2).sqrt();
            if span <= 2. * uncertainty {
                return [input, None];
            }
        }
        let output = if n == 0 {
            prior.and_then(|(_, _, p)| p[1].filter(|&v| v == 0).map(|_| 0.))
        } else {
            // Weighted least-squares slope of cumulative tokens vs. time.
            // Center on the latest observation to keep long runs precise.
            let (mut w, mut x, mut y, mut xx, mut xy) = (0., 0., 0., 0., 0.);
            for &(at, count, weight) in &self.output {
                let dt = now.duration_since(at).as_secs_f64();
                let dn = (n - count) as f64;
                w += weight;
                x += weight * dt;
                y += weight * dn;
                xx += weight * dt * dt;
                xy += weight * dt * dn;
            }
            let denom = w * xx - x * x;
            (denom > 0.).then(|| ((w * xy - x * y) / denom).max(0.))
        };
        [input, output]
    }
    fn retain_context(
        &mut self,
        key: &str,
        r: &mut Reading,
        idle: Option<&Value>,
        cap: Option<u64>,
    ) {
        if let Some(s) = idle {
            // The final token count can arrive after the last active poll.
            if let Some(value) = context(s).filter(|(used, _)| *used > 0) {
                r.context = Some(value);
            } else if let Some((old, used, size)) = &self.retained {
                if old == key && cap.is_none_or(|n| n == *size) {
                    r.context = Some((*used, *size));
                }
            }
            r.last = r.context.is_some();
        }
        self.retained = r.context.map(|(used, size)| (key.to_owned(), used, size));
    }
    // Query the router first to avoid waking models that are currently unloaded.
    fn poll(&mut self, port: u16, averages: bool) -> Reading {
        let base = format!("http://127.0.0.1:{port}");
        let mut r = Reading::default();
        let models = json(&format!("{base}/models"));
        let Some(list) = models.as_ref().and_then(|v| v["data"].as_array()) else {
            self.retained = None;
            self.log = None;
            self.previous = None;
            self.idle = None;
            r.state = format!("Router unavailable on port {port}");
            return r;
        };
        let mut loaded = list.iter().filter(|m| m["status"]["value"] == "loaded");
        let Some(m) = loaded.next() else {
            self.retained = None;
            self.log = None;
            self.previous = None;
            self.idle = None;
            r.state = "No loaded llama.cpp router model".into();
            return r;
        };
        if loaded.next().is_some() {
            self.retained = None;
            self.log = None;
            self.previous = None;
            self.idle = None;
            r.state = "Multiple models loaded · single-model router required".into();
            return r;
        }
        let Some(id) = m["id"].as_str().filter(|id| !id.is_empty()) else {
            self.retained = None;
            self.log = None;
            self.previous = None;
            self.idle = None;
            r.state = "Missing model ID".into();
            return r;
        };
        r.model = id.to_string();
        let args = m["status"]["args"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let opt = |k| arg(args, k).unwrap_or("?");
        let key = format!("{id}:{}", opt("--port"));
        if self.log.as_ref().is_none_or(|(k, _)| *k != key) {
            let label = arg(args, "--model")
                .and_then(read_log)
                .unwrap_or_else(|| "GPU layers unknown".into());
            self.log = Some((key.clone(), label));
        }
        let cap = m["context_length"]
            .as_u64()
            .or_else(|| m["meta"]["n_ctx"].as_u64());
        r.info = format!(
            "{}   KV {}/{}   Flash {}",
            weight_split(m).unwrap_or_else(|| self.log.as_ref().unwrap().1.clone()),
            opt("--cache-type-k"),
            opt("--cache-type-v"),
            opt("--flash-attn"),
        );
        let query = format!("?model={}&autoload=false", encode(id));
        let sent = Instant::now();
        let body = get(&format!("{base}/slots{query}"));
        let received = Instant::now();
        let slots: Option<Value> = body
            .as_deref()
            .and_then(|bytes| serde_json::from_slice(bytes).ok());
        let list = slots.as_ref().and_then(valid_slots);
        let mut active = list
            .into_iter()
            .flatten()
            .filter(|s| s["is_processing"] == true);
        let slot = active.next();
        let multi = active.next().is_some();
        r.context = list
            .into_iter()
            .flatten()
            .filter(|s| s["is_processing"] == true)
            .filter_map(context)
            .max_by(|a, b| (a.0 as u128 * b.1 as u128).cmp(&(b.0 as u128 * a.1 as u128)));
        let slot_cap = r.context.map(|(_, cap)| cap).or_else(|| {
            let slots = list?;
            if slots.len() == 1 {
                slots[0]["n_ctx"].as_u64()
            } else {
                None
            }
        });
        let idle = list
            .filter(|v| v.len() == 1 && slot.is_none())
            .map(|v| &v[0]);
        self.retain_context(&key, &mut r, idle, slot_cap.or(cap));
        // The context bar already gives the capacity. Keep the extra
        // readout only when needed to explain a different router limit.
        if r.context.is_none() || cap.zip(slot_cap).is_some_and(|(a, b)| a != b) {
            r.info.push_str("   ");
            r.info.push_str(&capacity_label(cap, slot_cap));
        }
        r.state = match (list, slot, multi) {
            (None, _, _) => "Context unavailable",
            (_, None, _) => "Idle",
            (_, _, true) => "Active · fullest request",
            _ => "Active",
        }
        .into();
        // A server can publish totals in batches at request completion.
        // Prefer live per-task counters to avoid false spikes in the plot.
        if let Some(s) = slot.filter(|_| !multi) {
            let counts = [s["n_prompt_tokens_processed"].as_u64(), decoded(s)];
            let task = format!("{key}/slot/{}/{}", s["id"], s["id_task"]);
            // Start the graph at the last confirmed idle poll. The first
            // interval includes any idle time and is not server throughput.
            if let Some((_, at)) = self.idle.take().filter(|(id, _)| id == &key) {
                self.previous = Some((task.clone(), at, [Some(0), None]));
            }
            r.rates = self.delta(task, sent, received, counts);
        } else {
            self.previous = None;
            self.idle = None;
            if list.is_some() && slot.is_none() {
                self.idle = Some((key.clone(), sent + received.duration_since(sent) / 2));
                r.rates = [Some(0.); 2];
            }
        }
        if let Some(slots) = list.filter(|v| v.len() == 1) {
            r.event = Some(record::Event::observe(
                m,
                &slots[0],
                args,
                slot_cap.or(cap),
                key.clone(),
                record::enabled().then(|| weight_split(m)).flatten(),
            ));
        }
        // Router arguments can omit --metrics. Discover it once per worker,
        // backing off for a minute if the optional endpoint is unavailable.
        let retry = self
            .unavailable
            .as_ref()
            .is_none_or(|(id, at)| *id != key || at.elapsed() >= Duration::from_secs(60));
        if r.event.is_some() && (retry || averages) {
            let metrics = get(&format!("{base}/metrics{query}"));
            let text = metrics
                .as_deref()
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("");
            if let Some(ev) = &mut r.event {
                ev.totals = [
                    "prompt_tokens_total",
                    "prompt_seconds_total",
                    "tokens_predicted_total",
                    "tokens_predicted_seconds_total",
                ]
                .map(|name| metric(text, &format!("llamacpp:{name}")));
            }
            r.timing_available = r
                .event
                .as_ref()
                .is_some_and(|ev| ev.totals[..2].iter().all(Option::is_some));
            // Do not disable metrics for a minute on a single busy-server timeout.
            self.unavailable = (!r.timing_available && self.metrics_seen.as_ref() != Some(&key))
                .then(|| (key.clone(), Instant::now()));
            if r.timing_available {
                self.metrics_seen = Some(key);
            }
            if let Some(n) = metric(text, "llamacpp:requests_deferred").filter(|n| *n > 0.) {
                r.info += &format!("   Queued {n:.0}");
            }
        }
        r
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct Worker {
    request: SyncSender<(f64, [Option<f64>; 11])>,
    reply: Receiver<(f64, Reading)>,
}
#[cfg(not(target_arch = "wasm32"))]
impl Worker {
    fn start() -> Self {
        let (request, rx) = mpsc::sync_channel::<(f64, [Option<f64>; 11])>(1);
        let (tx, reply) = mpsc::sync_channel(1);
        let port = std::env::var("SIA_LLAMA_PORT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(18881);
        std::thread::spawn(move || {
            let mut client = Client::default();
            let mut live = record::Live::default();
            let averages = std::env::var("SIA_LLAMA_METRICS").as_deref() == Ok("1");
            while let Ok((t, values)) = rx.recv() {
                let mut r = client.poll(port, averages);
                r.power_missing = [values[8].is_none(), values[9].is_none()];
                if let (Some(cpu), Some(gpu), Some(rate)) = (values[8], values[9], r.rates[1]) {
                    if cpu + gpu > 0. && rate > 0. {
                        r.efficiency = Some((cpu + gpu) / (3.6 * rate));
                    }
                }
                record::tick(&mut live, t, &mut r, values);
                if tx.send((t, r)).is_err() {
                    break;
                }
            }
        });
        Self { request, reply }
    }
}
#[derive(Default, Clone)]
pub(super) struct Panel {
    reading: Option<Reading>,
    models: std::collections::VecDeque<(f64, String)>,
    pub(super) history: [RollingSeries; 2],
}
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(super) struct Feed(Option<Worker>);
#[cfg(not(target_arch = "wasm32"))]
impl Feed {
    pub fn sample(
        &mut self,
        active: bool,
        seconds: f64,
        sensors: impl FnOnce() -> [Option<f64>; 11],
    ) -> Option<(f64, Reading)> {
        if !active {
            self.0 = None;
            return None;
        }
        let w = self.0.get_or_insert_with(Worker::start);
        let value = w.reply.try_iter().last();
        let _ = w.request.try_send((seconds, sensors()));
        value
    }
}
pub(super) const COLORS: [Color32; 2] = [
    Color32::from_rgb(95, 208, 255),
    Color32::from_rgb(255, 185, 69),
];

impl Panel {
    pub fn append(&mut self, capacity: usize, seconds: f64, r: Reading) -> bool {
        let changed = self.reading.as_ref().is_none_or(|old| old.model != r.model);
        if self.reading.is_none()
            || self.history[0]
                .points
                .back()
                .is_some_and(|p| p[0] >= seconds)
        {
            self.history = std::array::from_fn(|_| RollingSeries::new(capacity));
            self.models.clear();
        }
        // Keep older models visible, with a break so the plot never joins two runs.
        if !r.model.is_empty() && self.models.back().is_none_or(|(_, name)| name != &r.model) {
            if let Some([last, _]) = self.history[0].points.back().copied() {
                for series in &mut self.history {
                    series.push((last + seconds) * 0.5, f64::NAN);
                }
            }
            self.models.push_back((seconds, r.model.clone()));
        }
        for (series, rate) in self.history.iter_mut().zip(r.rates) {
            series.push(seconds, rate.unwrap_or(f64::NAN))
        }
        if let Some([oldest, _]) = self.history[0].points.front() {
            while self.models.get(1).is_some_and(|(t, _)| t <= oldest) {
                self.models.pop_front();
            }
        }
        self.reading = Some(r);
        changed
    }
    pub fn show(
        &self,
        ui: &mut egui::Ui,
        prefs: &mut Preferences,
        height: f32,
        xmin: f64,
        xmax: f64,
    ) -> egui_plot::PlotTransform {
        let connecting = Reading {
            state: "Connecting to llama.cpp…".into(),
            ..Default::default()
        };
        let r = self.reading.as_ref().unwrap_or(&connecting);
        ui.horizontal_wrapped(|ui| {
            ui.strong(&r.model);
            ui.label(&r.state);
            ui.label(&r.info).on_hover_text("GPU share of reported model bytes. Excludes cache and compute buffers. Host weights alone do not measure CPU work. For CUDA placement enable --models-memory-margin 1 on the llama.cpp router and reload.");
        });
        let colors = COLORS;
        let names = ["Input", "Output"];
        ui.horizontal_wrapped(|ui| {
            for i in 0..2 {
                let mut rate = match r.rates[i] {
                    Some(0.) if i == 0 && r.rates[1].unwrap_or_default()>0. => "—".into(),
                    Some(n) => format!("{n:.1}"),
                    None => "—".into(),
                };
                if let Some(avg) = r.avg[i] {
                    rate += &format!(" ({avg:.1})");
                }
                ui.checkbox(
                    &mut prefs.ai_lines[i],
                    egui::RichText::new(format!("{} {rate} tok/s", names[i])).color(colors[i]),
                )
                .on_hover_text(
                    "Live rate (request average). Output uses up to four polls, about three seconds. Short prompts may be missed.",
                );
            }
            let e = r.efficiency.map_or("—".into(), |x| format!("{x:.2}"));
            let avg = r.avg[2].map_or(String::new(), |x| format!(" ({x:.2})"));
            let why = match r.power_missing {
                [true,true] => "CPU package and GPU power unavailable",
                [true,false] => "CPU package power unavailable. Check sia-perf --check.",
                [false,true] => "GPU power unavailable. Check NVML support.",
                _ => "CPU package plus GPU energy per million output tokens. Parentheses show the request average."
            };
            ui.label(format!("{e}{avg} kWh/Mtok")).on_hover_text(why);
            let prompt = match (r.avg[3], r.sampled_prompt) {
                (Some(ms),_) => format!("{ms:.0} ms"),
                (_,Some(seconds)) => format!("≈{seconds:.1} s"),
                _ if r.timing_available => "—".into(),
                _ => "— (--metrics)".into(),
            };
            ui.label(format!("Prompt {prompt}")).on_hover_text("Milliseconds come from the server. ≈ marks sampled time from observed prefill to first observed output. Enable --metrics in llama.cpp before loading the model. A short prompt can finish between samples.");
            let duration = r.elapsed.map_or_else(||"—".into(),|t|format!("≈{t:.1} s"));
            ui.label(format!("Response {duration}")).on_hover_text("Observed time from first active sample through completion, including generation. Updated while active. Resolution about one second.");
            if let Some(c) = r.avg[4] {
                ui.label(format!("Cache reuse {c:.1}%"));
            }
            if let Some((used, cap)) = r.context {
                let pct = used as f64 * 100. / cap as f64;
                let name=if r.last { "Last context" }else{ "Context" };
                let label = format!(
                    "{name} ≈ {used}/{cap} ({pct:.1}%)   {} left",
                    cap.saturating_sub(used)
                );
                let warning = context_warning(used,cap);
                // Place the bar and its numbers together, shortening the
                // bar first and moving both only if they cannot fit.
                let font=egui::TextStyle::Body.resolve(ui.style());
                let label_width=ui.painter().layout_no_wrap(label.clone(),font,Color32::WHITE).size().x
                    + ui.spacing().item_spacing.x + 3.;
                if ui.available_size_before_wrap().x < label_width + 120. { ui.end_row(); }
                let bar_width=(ui.available_size_before_wrap().x-label_width).max(120.)
                    .min((ui.max_rect().width()*0.17).clamp(120.,480.));
                let bar=ui.add(
                    egui::ProgressBar::new((pct / 100.).min(1.) as f32)
                        .desired_width(bar_width)
                        .desired_height(1.05 * prefs.font)
                        .fill(warning.unwrap_or(Color32::from_rgb(77, 202, 162))),
                )
                .on_hover_text(format!("{pct:.2}% of context used"));
                ui.painter().rect_stroke(bar.rect,bar.rect.height()*0.5,egui::Stroke::new(1.0_f32,Color32::WHITE));
                ui.colored_label(warning.unwrap_or(ui.visuals().text_color()), label)
                    .on_hover_text("Last context is an estimate. A new chat, added history, tools or context shifting may change the next request.");
            }
        });
        let mut plot = Plot::new("ai_rates")
            .show_x(false)
            .show_y(false)
            .custom_x_axes(vec![AxisHints::new_x()
                .min_thickness(prefs.font * 1.6)
                .label_spacing(60.0..=61.0)])
            .custom_y_axes(vec![AxisHints::new_y().min_thickness(prefs.font * 1.65)])
            .height(height)
            .allow_scroll(false)
            .allow_zoom(false)
            .allow_drag(false);
        if prefs.linked {
            plot = plot.link_axis(egui::Id::new("time"), true, false)
        }
        let (high, peaks) = rate_scale(&self.history, prefs.ai_lines, xmin, xmax);
        let response = plot.show(ui, |p| {
            p.set_plot_bounds(PlotBounds::from_min_max([xmin, 0.], [xmax, high * 1.1]));
            for i in 0..2 {
                if prefs.ai_lines[i] {
                    self.history[i].draw(p, xmin, 1., names[i], colors[i], prefs.line_width)
                }
            }
        });
        let frame = *response.transform.frame();
        let painter = ui.painter().with_clip_rect(frame.intersect(ui.clip_rect()));
        // Clip each caption to its own model interval, below prefill annotations.
        if self.models.len() > 1 {
            for (i, (t, name)) in self.models.iter().enumerate() {
                let x = response.transform.position_from_point_x(*t);
                let end = self
                    .models
                    .get(i + 1)
                    .map_or(frame.right(), |(next, _)| {
                        response.transform.position_from_point_x(*next)
                    })
                    .min(frame.right());
                if x >= frame.left() && x < frame.right() {
                    painter.vline(
                        x,
                        frame.y_range(),
                        egui::Stroke::new(1_f32, Color32::LIGHT_GRAY),
                    );
                }
                let left = x.max(frame.left()) + 4.;
                if end - left > prefs.font * 2. {
                    let pos = egui::pos2(left, frame.top() + prefs.font * 1.4);
                    let clip = egui::Rect::from_min_max(pos, egui::pos2(end, frame.bottom()));
                    painter.with_clip_rect(clip).text(
                        pos,
                        egui::Align2::LEFT_TOP,
                        name,
                        egui::FontId::proportional(prefs.font),
                        Color32::LIGHT_GRAY,
                    );
                }
            }
        }
        let mut right = frame.left();
        for [time, value] in peaks {
            let x = response.transform.position_from_point_x(time);
            let y = frame.top() + 2.;
            painter.line_segment(
                [egui::pos2(x, y), egui::pos2(x, y + 9.)],
                egui::Stroke::new(3_f32, colors[0]),
            );
            let galley = painter.layout_no_wrap(
                format!("{value:.0}"),
                egui::FontId::proportional(prefs.font),
                colors[0],
            );
            let width = galley.size().x;
            let left = if x + width + 6. <= frame.right() {
                x + 5.
            } else {
                x - width - 5.
            };
            if left >= right {
                let pos = egui::pos2(left, y);
                painter.rect_filled(
                    egui::Rect::from_min_size(pos, galley.size()),
                    2.,
                    Color32::from_black_alpha(210),
                );
                painter.galley(pos, galley, colors[0]);
                right = left + width + 4.;
            }
        }
        response.transform
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(target_arch = "wasm32"))]
    use serde_json::json;
    #[test]
    fn rates_reset_and_use_elapsed_time() {
        let mut c = Client::default();
        let start = Instant::now();
        let mut rate = |id: &str, ms, n| {
            c.delta(
                id.into(),
                start + Duration::from_millis(ms),
                start + Duration::from_millis(ms),
                [Some(n), None],
            )
        };
        assert_eq!(rate("a", 0, 10), [None; 2]);
        assert_eq!(rate("a", 500, 30), [Some(40.), None]);
        assert_eq!(rate("a", 1000, 1), [None; 2]);
        assert_eq!(rate("b", 2000, 100), [None; 2]);
        assert_eq!(rate("b", 9000, 120), [None; 2]);
    }
    #[test]
    fn first_prompt_interval_after_idle() {
        let start = Instant::now();
        let mut client = Client {
            previous: Some(("task".into(), start, [Some(0), None])),
            ..Default::default()
        };
        assert_eq!(
            client.delta(
                "task".into(),
                start + Duration::from_secs(2),
                start + Duration::from_secs(2),
                [Some(4096), Some(0)]
            )[0],
            Some(2048.)
        );
    }
    #[test]
    fn idle_context_and_worker_changes() {
        let mut c = Client::default();
        let mut r = Reading {
            context: Some((3000, 4096)),
            ..Default::default()
        };
        c.retain_context("a", &mut r, None, Some(4096));
        let mut idle = Reading::default();
        c.retain_context(
            "a",
            &mut idle,
            Some(&json!({"n_ctx":4096,"n_prompt_tokens":3024})),
            Some(4096),
        );
        assert!(idle.last);
        assert_eq!(idle.context, Some((3024, 4096)));
        let mut empty = Reading::default();
        c.retain_context("a", &mut empty, Some(&json!({})), Some(4096));
        assert_eq!(empty.context, idle.context);
        let mut changed = Reading::default();
        c.retain_context("b", &mut changed, Some(&json!({})), Some(4096));
        assert_eq!(changed.context, None);
    }
    #[test]
    fn slot_formats_and_context() {
        assert!(valid_slots(&json!([])).is_none());
        assert!(valid_slots(&json!([{}])).is_none());
        assert!(valid_slots(&json!([{"is_processing":false}])).is_some());
        let v = json!({"n_ctx":131072,"n_prompt_tokens":2955,"next_token":[{"n_decoded":1000}]});
        assert_eq!(decoded(&v), Some(1000));
        assert_eq!(context(&v), Some((2955, 131072)));
        assert_eq!(decoded(&json!({"next_token":{"n_decoded":22}})), Some(22));
        assert_eq!(context(&json!({"n_ctx":0,"n_prompt_tokens":1})), None);
    }
    #[test]
    fn layer_reports_require_matching_load() {
        let log = "loading model /m/a.gguf\noffloaded 10/20 layers to GPU";
        assert!(layers(log, "/m/a.gguf").unwrap().contains("10/20"));
        assert!(layers(log, "/m/b.gguf").is_none());
        assert!(layers(&format!("{log}\nloading model /m/b.gguf"), "/m/a.gguf").is_none());
        assert!(layers(
            "loading model /m/a.gguf\noffloaded 20/10 layers to GPU",
            "/m/a.gguf"
        )
        .is_none());
    }
    #[test]
    fn traffic_lights() {
        for (used, c) in [
            (6999, None),
            (7000, Some(Color32::YELLOW)),
            (8999, Some(Color32::YELLOW)),
            (9000, Some(Color32::from_rgb(255, 155, 0))),
            (9999, Some(Color32::from_rgb(255, 155, 0))),
            (10000, Some(Color32::RED)),
            (10001, Some(Color32::RED)),
        ] {
            assert_eq!(context_warning(used, 10000), c);
        }
    }
    #[test]
    fn only_effective_weight_bytes() {
        #[cfg(not(target_arch = "wasm32"))]
        use serde_json::json;
        let mut m = json!({"memory":{"effective":{"devices":[{"kind":"host","model":1048576,"compute":9999999},{"kind":"device","name":"CUDA0","model":1048576,"context":88888888},{"kind":"device","name":"CUDA1","model":2097152}]}}});
        assert_eq!(
            weight_split(&m).unwrap(),
            "Weights  GPU 75.0% (3 MiB)  RAM 1 MiB"
        );
        m["memory"]["min"] = m["memory"]["effective"].clone();
        m["memory"]["effective"]["devices"][2]["kind"] = json!("buffer_type");
        assert!(weight_split(&m).is_none());
        m["memory"]["effective"] = Value::Null;
        assert!(weight_split(&m).is_none());
    }
    #[test]
    fn router_read_only_and_no_autoload() {
        #[cfg(not(target_arch = "wasm32"))]
        use std::{
            io::{BufRead, BufReader, Write},
            net::TcpListener,
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let thread = std::thread::spawn(move || {
            for (path, body) in [
                (
                    "/models",
                    r#"{"data":[{"id":"other","status":{"value":"unloaded"}}]}"#,
                ),
                (
                    "/models",
                    r#"{"data":[{"id":"a/b &","status":{"value":"loaded","args":["--cache-type-k","q8_0"]},"context_length":4096,"memory":{"effective":{"devices":[{"kind":"device","name":"CUDA0","model":123},{"kind":"host","model":0}]}}}]}"#,
                ),
                (
                    "/slots?model=a%2Fb%20%26&autoload=false",
                    r#"[{"is_processing":true,"id_task":5,"n_ctx":4096,"n_prompt_tokens":4000,"next_token":[{"n_decoded":22}]}]"#,
                ),
                (
                    "/metrics?model=a%2Fb%20%26&autoload=false",
                    "llamacpp:requests_deferred 2\nllamacpp:predicted_tokens_seconds 100.1\n",
                ),
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert_eq!(line, format!("GET {path} HTTP/1.1\r\n"));
                for h in reader.lines() {
                    if h.unwrap().is_empty() {
                        break;
                    }
                }
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        let mut c = Client::default();
        assert!(c.poll(port, true).model.is_empty());
        let r = c.poll(port, true);
        assert_eq!(r.context, Some((4000, 4096)));
        assert!(r.info.contains("GPU 100.0%"));
        assert!(r.info.contains("Queued 2") && r.info.contains("q8_0"));
        thread.join().unwrap();
        assert!(c.poll(port, true).state.contains("unavailable"));
    }
}

#[test]
fn ai_readout_renders_and_old_preferences_load() {
    let mut prefs: Preferences =
        serde_json::from_str(r#"{"open":[true,true,true,false,false,false]}"#).unwrap();
    assert!(!prefs.ai_open);
    assert_eq!(prefs.ai_lines, [true, true]);
    let mut panel = Panel {
        reading: Some(Reading {
            model: "Test model".into(),
            context: Some((980, 1000)),
            rates: [Some(320.), Some(50.)],
            ..Default::default()
        }),
        ..Default::default()
    };
    panel.history = [RollingSeries::new(4), RollingSeries::new(4)];
    panel.history[0].push(5., 1100.);
    panel.history[1].push(6., 50.);
    let ctx = egui::Context::default();
    let out = ctx.run(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| panel.show(ui, &mut prefs, 200., 0., 60.));
    });
    let text = out
        .shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::Shape::Text(t) => Some(t.galley.text()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");
    for label in [
        "Test model",
        "kWh/Mtok",
        "Prompt",
        "Response",
        "320.0 tok/s",
        "50.0 tok/s",
        "98.0%",
        "20 left",
        "1100",
    ] {
        assert!(text.contains(label), "{text}")
    }
    assert!(panel.reading.is_some());
}

#[test]
fn short_input_bursts_leave_output_readable() {
    let mut h = [RollingSeries::new(60), RollingSeries::new(60)];
    h[1].push(4., 100.);
    for (i, y) in [0., 1100., 0., 201., 900., 210., 0., 200.]
        .into_iter()
        .enumerate()
    {
        h[0].push(i as f64, y)
    }
    let both = [true, true];
    assert_eq!(
        rate_scale(&h, both, 0., 6.),
        (100., vec![[1., 1100.], [4., 900.]])
    );
    assert_eq!(rate_scale(&h, both, 0., 7.).0, 200.);
    assert_eq!(rate_scale(&h, [true, false], 0., 7.), (1100., vec![]));
    assert_eq!(rate_scale(&h, [false, true], 0., 7.), (100., vec![]));
    assert_eq!(rate_scale(&h, both, 0., 2.), (1100., vec![]));
    for t in 8..12 {
        h[0].push(t as f64, 750.)
    }
    h[1].push(11., 100.);
    assert_eq!(rate_scale(&h, both, 9., 11.), (750., vec![]));
}
#[test]
fn slot_capacity_and_router_are_distinct() {
    assert_eq!(
        capacity_label(Some(4096), Some(65536)),
        "Context 65536 · Router 4096"
    );
    assert_eq!(capacity_label(Some(4096), Some(4096)), "Context 4096");
    assert_eq!(capacity_label(Some(4096), None), "Router context 4096");
}

#[test]
fn metadata_line_identifies_offloaded_model() {
    let log="llama_model_loader: loaded meta data with 20 key-value pairs from /dir/model.gguf (version GGUF V3)\nload_tensors: offloaded 18/35 layers to GPU";
    assert!(layers(log, "/dir/model.gguf").unwrap().contains("18/35"));
    assert!(layers(log, "/dir/other.gguf").is_none());
}

#[test]
fn horizontal_resize_recovers_space_with_ai_open() {
    let ctx = egui::Context::default();
    let mut app = App::new(
        902,
        1.,
        Preferences {
            font: 22.,
            ai_open: true,
            plot_height: 235.,
            ..Default::default()
        },
    );
    app.style(&ctx);
    app.font_fit = None;
    app.ai.reading = Some(Reading {
        model: "Inkling-2-Mini-UD-Q2_K_XL".into(),
        state: "Idle".into(),
        info: "Weights GPU 57.3% (4985 MiB) RAM 3719 MiB  KV q8_0/q8_0  Flash on".into(),
        context: Some((5646, 32768)),
        last: true,
        rates: [Some(0.); 2],
        avg: [Some(615.4), Some(28.9), None, None, Some(0.)],
        ..Default::default()
    });
    let mut frame = |width| {
        let mut bottom = 0_f32;
        for _ in 0..4 {
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 1200.),
                    )),
                    ..Default::default()
                },
                |ctx| app.render(ctx),
            );
            bottom = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) if t.galley.text().ends_with(" - Configuration") => {
                        Some(t.pos.y + t.galley.size().y)
                    }
                    _ => None,
                })
                .fold(0., f32::max);
        }
        (app.prefs.plot_height, app.overflow, bottom)
    };
    frame(1400.);
    let small = frame(960.);
    let wide = frame(1900.);
    assert!(wide.0 > small.0, "{small:?} {wide:?}");
    for result in [
        small,
        wide,
        frame(1130.),
        frame(1400.),
        frame(960.),
        frame(1900.),
    ] {
        assert!(
            result.1 < 4. && result.2 > 1170. && result.2 <= 1200.,
            "{result:?}"
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
#[ignore = "real-time loopback test; run explicitly on a quiet machine"]
fn delayed_slots_replay() {
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        thread,
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        for i in 0..10 {
            for path in ["/models", "/slots", "/metrics"] {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert!(line.starts_with(&format!("GET {path}")));
                for h in reader.lines() {
                    if h.unwrap().is_empty() {
                        break;
                    }
                }
                let body=match path {
                    "/models"=>r#"{"data":[{"id":"test","status":{"value":"loaded","args":["--port","1"]}}]}"#.to_owned(),
                    "/slots"=>{
                        // Snapshot first, delay the delivery of just one response.
                        let n=(i+1)*96;
                        if i==5 {thread::sleep(Duration::from_millis(500));}
                        serde_json::json!([{"id":0,"id_task":3,"is_processing":true,"next_token":[{"n_decoded":n}]}]).to_string()
                    },
                    _=>"llamacpp:prompt_tokens_total 0\nllamacpp:prompt_seconds_total 0\n".into(),
                };
                write!(
                    socket,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        }
    });
    let mut c = Client::default();
    let start = Instant::now();
    let mut rates = vec![];
    for i in 0..10 {
        thread::sleep(Duration::from_secs(i).saturating_sub(start.elapsed()));
        let r = c.poll(port, true);
        if i > 0 {
            rates.push(r.rates[1].unwrap());
        }
    }
    server.join().unwrap();
    println!("96 tok/s, 500 ms delay: {rates:.1?}");
    assert!(rates.iter().all(|n| (n - 96.).abs() < 12.));
}

#[test]
fn output_delay_slowdown_and_stall() {
    let mut c = Client::default();
    let start = Instant::now();
    let mut read = |sec, lag, n| {
        let at = start + Duration::from_secs(sec);
        c.delta(
            "same".into(),
            at,
            at + Duration::from_millis(lag),
            [None, Some(n)],
        )[1]
    };
    assert_eq!(read(0, 0, 0), None);
    for sec in 1..=9 {
        let v = read(sec, if sec == 5 { 500 } else { 0 }, 96 * sec).unwrap();
        assert!((v - 96.).abs() < 1., "{sec} {v}");
    }
    for sec in 10..=12 {
        let v = read(sec, 0, 864 + 48 * (sec - 9)).unwrap();
        assert!((48.0..96.0).contains(&v));
        if sec == 12 {
            assert_eq!(v, 48.);
        }
    }
    read(13, 0, 1008);
    read(14, 0, 1008);
    assert_eq!(read(15, 0, 1008), Some(0.));
}

#[test]
fn output_never_crosses_request_or_counter_boundaries() {
    let mut c = Client::default();
    let start = Instant::now();
    let mut read = |key: &str, ms, n| {
        let at = start + Duration::from_millis(ms);
        c.delta(key.into(), at, at, [None, n])[1]
    };
    assert_eq!(read("a", 0, Some(20)), None);
    assert_eq!(read("a", 500, Some(70)), Some(100.));
    assert_eq!(read("a", 2000, Some(220)), Some(100.));
    assert_eq!(read("a", 3000, Some(2)), None);
    assert_eq!(read("b", 4000, Some(120)), None);
    assert_eq!(read("b", 5000, None), None);
    assert_eq!(read("b", 6000, Some(250)), None);
    assert_eq!(read("b", 11000, Some(500)), None);
    assert_eq!(read("b", 12000, Some(600)), Some(100.));
}

#[test]
fn history_across_models() {
    let mut p = Panel::default();
    let r = |m: &str| Reading {
        model: m.into(),
        rates: [None, Some(12.)],
        ..Default::default()
    };
    p.append(4, 1., r("A"));
    p.append(4, 2., r("B"));
    assert_eq!(p.history[1].points[0], [1., 12.]);
    assert!(p.history[1].points[1][1].is_nan());
    assert_eq!(p.models.len(), 2);
    p.append(4, 0., r("B"));
    assert_eq!(p.models.len(), 1);
}
