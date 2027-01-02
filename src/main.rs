// Shared dashboard. Keep native collection and browser transport outside the drawing code.
#[path = "ai.rs"]
mod ai;
#[path = "summary.rs"]
mod summary;
use summary::Summary;
#[path = "wire.rs"]
mod wire;
use wire::{Frame, Interest, Schema};
#[cfg(target_arch = "wasm32")]
#[path = "browser.rs"]
mod browser;
#[cfg(target_arch = "wasm32")]
use crate as sia;
#[path = "alerts.rs"]
mod alerts;
#[path = "inspect.rs"]
mod inspect;
#[cfg(not(target_arch = "wasm32"))]
mod limits;
#[cfg(not(target_arch = "wasm32"))]
mod monitor;
#[cfg(not(target_arch = "wasm32"))]
mod names;
#[cfg(not(target_arch = "wasm32"))]
mod record;
#[cfg(not(target_arch = "wasm32"))]
mod server;
#[cfg(not(target_arch = "wasm32"))]
mod source;
use eframe::egui;
use egui::Color32;
use egui_plot::{AxisHints, Line, Plot, PlotBounds, PlotPoints};

use sia::model::{MetricDescriptor, Unit};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use web_time::{Duration, Instant};

#[derive(Default, Clone)]
struct RollingSeries {
    points: VecDeque<[f64; 2]>,
    cap: usize,
}

impl RollingSeries {
    fn new(cap: usize) -> Self {
        Self {
            points: VecDeque::new(),
            cap,
        }
    }

    fn push(&mut self, x: f64, y: f64) {
        if self.cap == 0 {
            return;
        }
        if self.points.len() == self.cap {
            self.points.pop_front();
        }
        self.points.push_back([x, y]);
    }

    fn last_y(&self) -> Option<f64> {
        self.points.back().map(|point| point[1])
    }

    fn min_max(&self, xmin: f64, xmax: f64, scale: f64) -> Option<(f64, f64)> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &[x, y] in self
            .points
            .range(self.points.partition_point(|p| p[0] < xmin)..)
        {
            if x >= xmin && x <= xmax && y.is_finite() {
                min = min.min(y * scale);
                max = max.max(y * scale);
            }
        }
        if min.is_finite() && max.is_finite() {
            Some((min, max))
        } else {
            None
        }
    }

    fn draw(
        &self,
        ui: &mut egui_plot::PlotUi,
        xmin: f64,
        scale: f64,
        name: &str,
        color: Color32,
        width: f32,
    ) {
        // Separate segments prevent interpolation through unavailable samples.
        let mut segment = Vec::new();
        for &[x, y] in self
            .points
            .range(self.points.partition_point(|p| p[0] < xmin)..)
        {
            if y.is_finite() {
                segment.push([x, y * scale]);
            } else if !segment.is_empty() {
                ui.line(
                    Line::new(PlotPoints::from(std::mem::take(&mut segment)))
                        .name(name)
                        .color(color)
                        .width(width),
                );
            }
        }
        if !segment.is_empty() {
            ui.line(
                Line::new(PlotPoints::from(segment))
                    .name(name)
                    .color(color)
                    .width(width),
            );
        }
    }
}

#[derive(Clone)]
struct ViewMetric {
    descriptor: MetricDescriptor,
    series: RollingSeries,
    visible: bool,
    name: String,
    color: Color32,
}

// Keep two or more labelled ticks even for a flat trace. Choose the
// interval from the available height, independently of egui's log grid.
fn sensor_ticks(low: f64, high: f64, height: f32, font: f32) -> Vec<egui_plot::GridMark> {
    let intervals = ((height / (1.6 * font)).floor() as usize).clamp(1, 12);
    let first = (low / 10.).floor() * 10.;
    let tens = ((high - first) / 10.).ceil().max(1.);
    let step = (tens / intervals as f64).ceil();
    let count = (tens / step).ceil() as usize;
    (0..=count)
        .map(|i| egui_plot::GridMark {
            value: first + i as f64 * step * 10.,
            step_size: step * 10.,
        })
        .collect()
}

fn ruler_cells(left: f64, right: f64, step: f64) -> impl Iterator<Item = (i64, f64, f64)> {
    let range = if step > 0. && step.is_finite() && (right - left) / step < 100000. {
        (left / step).floor() as i64..(right / step).ceil() as i64
    } else {
        0..0
    };
    range.map(move |n| {
        (
            n,
            left.max(n as f64 * step),
            right.min((n + 1) as f64 * step),
        )
    })
}

fn uptime(seconds: u64) -> String {
    let (d, h, m, s) = (
        seconds / 86400,
        seconds / 3600 % 24,
        seconds / 60 % 60,
        seconds % 60,
    );
    match seconds {
        0..60 => format!("Uptime {seconds}s"),
        60..3600 => format!("Uptime {seconds}s / {m}m {s}s"),
        3600..86400 => format!("Uptime {seconds}s / {h}h {m}m {s}s"),
        _ => format!("Uptime {seconds}s / {d}d {h}h {m}m {s}s"),
    }
}

const MAX_WINDOW: usize = 4000;
// Display order is independent of the stored preference and collector indices.
const DISPLAY_ORDER: [usize; 6] = [0, 2, 1, 3, 4, 5];
const GRAPHS: [(Unit, &str); 6] = [
    (Unit::Percent, "Utilization (%)"),
    (Unit::Bandwidth, "Bandwidth (%)"),
    (Unit::Celsius, "Temperatures (°C)"),
    (Unit::Pressure, "Resource Pressure (%)"),
    (Unit::Watts, "Power (W)"),
    (Unit::Hertz, "Frequencies (GHz)"),
];

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Preferences {
    ai_open: bool,
    ai_lines: [bool; 2],
    #[serde(deserialize_with = "load_open")]
    open: [bool; 6],
    line_width: f32,
    plot_height: f32,
    #[serde(rename = "configuration_panels")]
    panels: [bool; 3],
    window: f64,
    font: f32,
    color: [u8; 3],
    effective: bool,
    linked: bool,
    diagnostics: [bool; 2],
    selected: BTreeMap<String, bool>,
}

fn load_open<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[bool; 6], D::Error> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Layout {
        Current([bool; 6]),
        Legacy([bool; 3]),
    }
    Ok(match serde::Deserialize::deserialize(d)? {
        Layout::Legacy([u, t, f]) => [u, true, t, false, false, f],
        Layout::Current(v) => v,
    })
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            open: [true, false, true, false, false, false],
            ai_open: false,
            ai_lines: [true; 2],
            line_width: 1.5,
            plot_height: 0.,
            panels: [false; 3],
            window: 120.0,
            font: 14.0,
            color: [255; 3],
            effective: false,
            linked: true,
            diagnostics: [false; 2],
            selected: BTreeMap::new(),
        }
    }
}

fn color(name: &str) -> Color32 {
    match name {
        "CPU" => Color32::from_rgb(244, 67, 54),
        "GPU" => Color32::from_rgb(33, 150, 243),
        "NPU" => Color32::from_rgb(50, 224, 182),
        "RAM" => Color32::from_rgb(76, 175, 80),
        "VRAM" => Color32::from_rgb(255, 152, 0),
        "VRAM activity (proxy)" => Color32::from_rgb(185, 110, 255),
        "PCIe TX" => Color32::from_rgb(0, 225, 245),
        "PCIe RX" => Color32::from_rgb(255, 104, 181),
        "RAM traffic" => Color32::from_rgb(255, 222, 42),
        _ => {
            let hash = name
                .bytes()
                .fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b.into()));
            let hue = (hash.wrapping_mul(2654435769) as f32 / u32::MAX as f32) * 0.9;
            egui::ecolor::Hsva::new(hue, 0.42, 0.82, 1.0).into()
        }
    }
}

fn descriptor_available(d: &MetricDescriptor) -> bool {
    d.entity_id != "gpu:nvidia:unresolved"
        && !matches!(d.capability, sia::model::Capability::Unsupported(_))
}
impl ViewMetric {
    fn available(&self) -> bool {
        descriptor_available(&self.descriptor)
    }

    fn key(&self) -> String {
        format!(
            "{}:{}",
            self.descriptor.metric_id, self.descriptor.entity_id
        )
    }

    fn scale(&self, effective: bool) -> f64 {
        match self.descriptor.unit {
            Unit::Hertz if effective && self.descriptor.metric_id == "gpu.clock.memory" => 2e-9,
            Unit::Hertz => 1e-9,
            _ => 1.0,
        }
    }
}

fn dot(ui: &mut egui::Ui, color: Color32) {
    let size = ui.text_style_height(&egui::TextStyle::Body);
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::splat(size), egui::Sense::hover());
    ui.painter()
        .circle_filled(rect.center(), size * 0.36, color);
}

fn section_header(ui: &mut egui::Ui, title: &str, open: bool) -> bool {
    let font = egui::TextStyle::Body.resolve(ui.style());
    let text = ui
        .painter()
        .layout_no_wrap(title.into(), font, ui.visuals().text_color());
    let h = text.size().y + 6.;
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(h + text.size().x + 6., h), egui::Sense::click());
    if open && GRAPHS.iter().any(|(_, t)| title.starts_with(t)) {
        ui.painter()
            .rect_filled(rect, 3., Color32::from_rgba_unmultiplied(35, 35, 35, 153));
    }
    if response.hovered() || response.has_focus() {
        ui.painter()
            .rect_filled(rect, 3., ui.visuals().widgets.hovered.bg_fill);
    }
    let center = rect.left_center() + egui::vec2(h / 2., 0.);
    let r = h * 0.23;
    let points = if open {
        [(-r, -r * 0.6), (r, -r * 0.6), (0., r * 0.8)]
    } else {
        [(-r * 0.6, -r), (r * 0.8, 0.), (-r * 0.6, r)]
    };
    let fg = ui.visuals().text_color();
    ui.painter().add(egui::Shape::convex_polygon(
        points.map(|(x, y)| center + egui::vec2(x, y)).to_vec(),
        fg,
        egui::Stroke::NONE,
    ));
    let pos = rect.min + egui::vec2(h, 3.);
    // The bundled font has only a regular face. Overstrike graph titles.
    if GRAPHS.iter().any(|(_, name)| title.starts_with(name)) {
        ui.painter()
            .galley(pos + egui::vec2(1., 0.), text.clone(), fg);
    }
    ui.painter().galley(pos, text, fg);
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
}

fn resize_by(ui: &egui::Ui, request: &mut Option<(Instant, f32)>, delta: f32) {
    if cfg!(target_arch = "wasm32") {
        return;
    }
    if !ui.input(|i| {
        i.viewport().maximized.unwrap_or(false) || i.viewport().fullscreen.unwrap_or(false)
    }) {
        let mut size = ui.ctx().screen_rect().size();
        let limit = ui.input(|i| {
            let v = i.viewport();
            let frame = v
                .outer_rect
                .zip(v.inner_rect)
                .map_or(0., |(o, i)| (o.height() - i.height()).max(0.));
            v.monitor_size
                .map_or(f32::INFINITY, |s| (s.y - frame).max(160.))
        });
        let target = (size.y + delta).clamp(160., limit);
        if (target - size.y).abs() < 0.5 {
            return;
        }
        size.y = target;
        ui.ctx()
            .send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
        *request = Some((Instant::now(), target));
    }
    ui.ctx().request_repaint();
}

#[cfg(not(target_arch = "wasm32"))]
const TITLE: &str = "SIA - System Information Analyzer - © David Crawley 2026";
const PRIMARY: [(&str, &str); 4] = [
    ("CPU", "cpu.utilization"),
    ("GPU", "gpu.utilization"),
    ("RAM", "memory.occupancy"),
    ("VRAM", "gpu.memory.occupancy"),
];

#[derive(Default)]
struct PlotKey {
    page: usize,
}

impl PlotKey {
    fn show(
        &mut self,
        ui: &mut egui::Ui,
        frame: egui::Rect,
        graph: usize,
        entries: &[&ViewMetric],
        hidden_names: &mut BTreeSet<String>,
    ) {
        if entries.is_empty() {
            return;
        }
        let area = frame.shrink(5.);
        let font = egui::TextStyle::Body.resolve(ui.style());
        let row = ui.text_style_height(&egui::TextStyle::Body) + 2.;
        if area.height() < row + 6. {
            return;
        }
        let rows = (((area.height() - 6.) / row).floor() as usize).max(1);
        let painter = ui.painter().with_clip_rect(area);
        let label = |m: &ViewMetric| {
            if graph == 0 {
                format!("{} %", m.name)
            } else {
                m.name.clone()
            }
        };
        let width = entries
            .iter()
            .map(|m| {
                painter
                    .layout_no_wrap(label(m), font.clone(), Color32::WHITE)
                    .size()
                    .x
            })
            .fold(0., f32::max);
        let col = (width + row + 14.).min(area.width() / 2.);
        let cols = ((area.width() * 0.8 / col).floor() as usize).max(2);
        let capacity = rows * cols;
        let paged = entries.len() > capacity;
        let limit = capacity - usize::from(paged);
        let pages = entries.len().div_ceil(limit);
        self.page = self.page.min(pages - 1);
        let start = self.page * limit;
        let visible = &entries[start..entries.len().min(start + limit)];
        let cells = visible.len() + usize::from(paged);
        let size = egui::vec2(
            cells.div_ceil(rows) as f32 * col,
            cells.min(rows) as f32 * row + 6.,
        );
        painter.rect(
            egui::Rect::from_min_size(area.min, size),
            5.,
            Color32::from_rgba_unmultiplied(35, 35, 35, 153),
            egui::Stroke::new(1_f32, Color32::from_gray(55)),
        );
        for n in 0..cells {
            let pos = area.min + egui::vec2((n / rows) as f32 * col, 3. + (n % rows) as f32 * row);
            let rect = egui::Rect::from_min_size(pos, egui::vec2(col, row));
            let hit = ui
                .interact(
                    rect,
                    ui.id().with(("legend", graph, n)),
                    egui::Sense::click(),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            let p = painter.with_clip_rect(rect);
            if hit.hovered() {
                p.rect_filled(rect, 3., Color32::from_white_alpha(30));
            }
            let fg = ui.visuals().text_color();
            if let Some(m) = visible.get(n) {
                if m.descriptor.metric_id == "imc" {
                    hit.clone().on_hover_text(&m.descriptor.display_name);
                }
                if hit.clicked() && !hidden_names.remove(&m.name) {
                    hidden_names.insert(m.name.clone());
                }
                if hit.clicked() {
                    ui.ctx().request_repaint();
                }
                let hidden = hidden_names.contains(&m.name);
                let center = rect.left_center() + egui::vec2(row * 0.52, 0.);
                p.circle(
                    center,
                    row * 0.34,
                    if hidden {
                        Color32::TRANSPARENT
                    } else {
                        m.color
                    },
                    egui::Stroke::new(1_f32, m.color),
                );
                p.text(
                    rect.left_center() + egui::vec2(row + 3., 0.),
                    egui::Align2::LEFT_CENTER,
                    label(m),
                    font.clone(),
                    if hidden { fg.gamma_multiply(0.55) } else { fg },
                );
            } else {
                p.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    format!("{}/{}  >", self.page + 1, pages),
                    font.clone(),
                    fg,
                );
                if hit.clicked() {
                    self.page = (self.page + 1) % pages;
                }
            }
        }
    }
}

fn is_core(m: &ViewMetric) -> bool {
    (m.descriptor.metric_id == "cpu.frequency" && !m.name.starts_with("CPU"))
        || m.name.contains("Core ")
}

fn display_order(m: &ViewMetric) -> (u8, &str) {
    let name = m.name.as_str();
    let rank = match name {
        "VRAM activity (proxy)" => 0,
        "RAM traffic" => 1,
        "PCIe RX" => 2,
        "PCIe TX" => 3,
        "CPU" => 0,
        "GPU" => 1,
        "RAM" => 2,
        "VRAM" => 3,
        _ if is_core(m) => 6,
        _ if m.descriptor.metric_id.starts_with("disk.") => 5,
        _ => 4,
    };
    (rank, name)
}

struct App {
    paused: Option<inspect::Snapshot>,
    diagnostics: [RollingSeries; 4],
    warnings: VecDeque<(f64, u8)>,
    export_message: String,
    ai: ai::Panel,
    monitor: Summary,
    #[cfg(not(target_arch = "wasm32"))]
    stream: Option<server::Subscription>,
    #[cfg(target_arch = "wasm32")]
    stream: browser::Stream,
    keys: [PlotKey; 6],
    hidden_names: BTreeSet<String>,

    metrics: Vec<ViewMetric>,

    prefs: Preferences,
    draft_font: f32,
    startup_checks: VecDeque<f64>,
    font_fit: Option<u8>,
    fold_request: Option<(Instant, f32)>,
    overflow: f32,
    last_height: Option<f32>,
    layout_measure: Option<(f32, f32)>,
    styled: Option<(f32, [u8; 3])>,
    capacity: usize,

    start: Instant,
    seconds: f64,
    sample_period: Duration,
    last_tick: Instant,
    collection_error: Option<String>,
}

impl App {
    fn new(capacity: usize, sample_hz: f64, prefs: Preferences) -> Self {
        let app = Self {
            paused: None,
            diagnostics: std::array::from_fn(|_| RollingSeries::new(capacity)),
            warnings: Default::default(),
            export_message: String::new(),
            ai: Default::default(),
            stream: Default::default(),
            metrics: Vec::new(),
            monitor: Default::default(),
            keys: Default::default(),
            hidden_names: BTreeSet::new(),

            draft_font: prefs.font,
            prefs,
            startup_checks: VecDeque::new(),
            font_fit: Some(2),
            fold_request: None,
            overflow: 0.,
            last_height: None,
            layout_measure: None,
            styled: None,
            capacity,

            start: Instant::now(),
            seconds: 0.0,
            sample_period: Duration::from_secs_f64((1.0 / sample_hz).max(0.05)),
            last_tick: Instant::now(),
            collection_error: None,
        };
        #[cfg(test)]
        let app = {
            let mut a = app;
            let frame = source::Source::default().read(&[a.interest()]);
            a.ingest(&frame);
            a
        };
        app
    }

    fn latest(&self, id: &str) -> String {
        self.metrics
            .iter()
            .filter(|metric| metric.descriptor.metric_id == id)
            .find_map(|metric| metric.series.last_y().filter(|value| value.is_finite()))
            .map(|value| format!("{value:.0}%"))
            .unwrap_or_else(|| "—".into())
    }

    fn status_line(&self, ui: &egui::Ui) -> [String; 2] {
        let font = egui::TextStyle::Body.resolve(ui.style());
        let width = |s: &str| {
            ui.painter()
                .layout_no_wrap(s.into(), font.clone(), Color32::WHITE)
                .size()
                .x
        };
        let secs = self.start.elapsed().as_secs();
        let mut stats = uptime(secs);
        let mut readings = PRIMARY
            .into_iter()
            .filter(|(_, id)| {
                self.metrics.is_empty()
                    || self
                        .metrics
                        .iter()
                        .any(|m| m.available() && m.descriptor.metric_id == *id)
            })
            .map(|(name, id)| format!("{name}: {}", self.latest(id)))
            .collect::<Vec<_>>()
            .join("  ");
        let budget = ui.available_width() - font.size;
        if width(&stats) + width(&readings) > budget {
            stats = format!("Uptime {secs}s");
        }
        if width(&stats) + width(&readings) > budget {
            readings = readings.replace(": ", ":").replace("  ", " ");
        }
        if width(&stats) + width(&readings) > budget {
            stats.clear();
        }
        let remaining = budget - width(&stats);
        for m in &self.metrics {
            if m.available()
                && m.descriptor.unit == Unit::Percent
                && !PRIMARY.iter().any(|(_, id)| *id == m.descriptor.metric_id)
            {
                if m.descriptor.metric_id.starts_with("v3d.") && !m.visible {
                    continue;
                }
                if let Some(value) = m.series.last_y().filter(|v| v.is_finite()) {
                    let next = format!("{readings}  {}: {value:.0}%", m.name);
                    if width(&next) <= remaining {
                        readings = next;
                    }
                }
            }
        }
        [stats, readings]
    }

    // Keep one toolbar row. Give actions priority over optional readings.
    fn status(&mut self, ui: &mut egui::Ui) {
        let [stats, readings] = self.status_line(ui);
        let font = egui::TextStyle::Body.resolve(ui.style());
        let h = ui.text_style_height(&egui::TextStyle::Body) + 6.;
        let painter = ui.painter().clone();
        let text = |s: String| painter.layout_no_wrap(s, font.clone(), Color32::WHITE);
        let width = ui.available_width();
        let w = (text("Resume".into()).size().x + h + 12.).min(((width - 8.) / 2.).max(1.));
        let buttons = w * 2. + 8.;
        let dismiss = text("Dismiss".into()).size().x + 14.;
        let mut left = text(stats);
        let mut right = text(readings);
        let mut budget = width - buttons - 32.;
        if !self.export_message.is_empty() {
            budget -= (dismiss + text("~/sia/window-20261225235933.csv".into()).size().x + 12.)
                .min((budget * 0.57).max(h));
        }
        if left.size().x + right.size().x > budget {
            right = text(
                PRIMARY
                    .into_iter()
                    .filter(|(_, id)| {
                        self.metrics.is_empty()
                            || self
                                .metrics
                                .iter()
                                .any(|m| m.available() && m.descriptor.metric_id == *id)
                    })
                    .map(|(name, id)| format!("{name}: {}", self.latest(id)))
                    .collect::<Vec<_>>()
                    .join("  "),
            );
        }
        if left.size().x + right.size().x > budget {
            left = text(format!("Uptime {}s", self.start.elapsed().as_secs()));
        }
        if left.size().x > budget {
            left = text(String::new());
        }
        while left.size().x + right.size().x > budget && !right.text().is_empty() {
            right = text(
                right
                    .text()
                    .rsplit_once("  ")
                    .map_or("", |(prefix, _)| prefix)
                    .into(),
            );
        }
        let (r, _) = ui.allocate_exact_size(egui::vec2(width, h), egui::Sense::hover());
        let y = r.top() + 3.;
        let x = r.left() + left.size().x + if left.size().x > 0. { 16. } else { 0. };
        ui.painter()
            .galley(egui::pos2(r.left(), y), left, Color32::WHITE);
        ui.painter().galley(
            egui::pos2(r.right() - right.size().x, y),
            right.clone(),
            Color32::WHITE,
        );
        let paused = self.paused.is_some();
        for (i, title) in [if paused { "Resume" } else { "Pause" }, "Export"]
            .into_iter()
            .enumerate()
        {
            let rect = egui::Rect::from_min_size(
                egui::pos2(x + i as f32 * (w + 8.), r.bottom() - h),
                egui::vec2(w, h),
            );
            let hit = ui
                .interact(rect, ui.id().with(("toolbar", i)), egui::Sense::click())
                .on_hover_text(if i == 0 {
                    "Space · freeze this viewer only"
                } else {
                    "Export visible traces to CSV"
                });
            let p = ui.painter();
            p.rect_filled(
                rect,
                4.,
                if hit.hovered() {
                    Color32::from_rgb(220, 237, 255)
                } else {
                    Color32::WHITE
                },
            );
            let center = rect.left_center() + egui::vec2(h * 0.5, 0.);
            let point = |x: f32, y: f32| center + egui::vec2(x * h, y * h);
            let blue = Color32::from_rgb(12, 95, 210);
            // Draw the icons from primitives so no symbol font is required.
            if i == 1 {
                let pen = egui::Stroke::new(h * 0.075, blue);
                p.line_segment([point(0., -0.31), point(0., 0.12)], pen);
                p.add(egui::Shape::line(
                    vec![point(-0.18, -0.05), point(0., 0.13), point(0.18, -0.05)],
                    pen,
                ));
                p.add(egui::Shape::line(
                    vec![
                        point(-0.28, 0.12),
                        point(-0.28, 0.28),
                        point(0.28, 0.28),
                        point(0.28, 0.12),
                    ],
                    pen,
                ));
            } else if paused {
                p.add(egui::Shape::convex_polygon(
                    vec![point(-0.19, -0.3), point(0.29, 0.), point(-0.19, 0.3)],
                    Color32::from_rgb(0, 147, 69),
                    egui::Stroke::NONE,
                ));
            } else {
                for x in [-0.14, 0.14] {
                    p.rect_filled(
                        egui::Rect::from_center_size(point(x, 0.), egui::vec2(h * 0.15, h * 0.56)),
                        1.,
                        blue,
                    );
                }
            }
            p.text(
                point(0.45, 0.),
                egui::Align2::LEFT_CENTER,
                title,
                font.clone(),
                Color32::BLACK,
            );
            if hit.clicked() {
                if i == 0 {
                    self.pause();
                } else {
                    self.export_message = self.export();
                }
            }
        }
        if !self.export_message.is_empty() {
            let start = x + buttons + 10.;
            let end = r.right() - right.size().x - 10.;
            let room = end - start;
            let compact = room < dismiss + 2. * h;
            let dw = if compact { h } else { dismiss };
            let max = (room - dw - 8.).max(0.);
            let path = self
                .export_message
                .strip_prefix("Saved ")
                .unwrap_or(&self.export_message);
            let mut label = text(path.into());
            // Prefer a home-relative path before shortening the filename.
            #[cfg(not(target_arch = "wasm32"))]
            if label.size().x > max {
                if let Some(home) = std::env::var_os("HOME") {
                    if let Ok(rel) = std::path::Path::new(path).strip_prefix(home) {
                        label = text(format!("~/{}", rel.display()));
                    }
                }
            }
            if label.size().x > max {
                let mut prefix = label.text().to_owned();
                while !prefix.is_empty() && label.size().x > max {
                    prefix.pop();
                    label = text(format!("{prefix}…"));
                }
            }
            let at = egui::pos2(start, r.bottom() - h);
            if label.size().x <= max {
                ui.interact(
                    egui::Rect::from_min_size(at, label.size()),
                    ui.id().with("export-path"),
                    egui::Sense::hover(),
                )
                .on_hover_text(&self.export_message);
                ui.painter()
                    .galley(at + egui::vec2(0., 3.), label.clone(), Color32::WHITE);
            }
            let rect = egui::Rect::from_min_size(
                at + egui::vec2(label.size().x.min(max) + 8., 0.),
                egui::vec2(dw, h),
            );
            let hit = ui
                .interact(rect, ui.id().with("dismiss-export"), egui::Sense::click())
                .on_hover_text(format!("{} · Dismiss", self.export_message));
            ui.painter().rect_filled(rect, 4., Color32::WHITE);
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                if compact { "×" } else { "Dismiss" },
                font,
                Color32::BLACK,
            );
            if hit.clicked() {
                self.export_message.clear();
            }
        }
    }

    fn collapsed(&mut self, ui: &mut egui::Ui, pending: &mut Vec<(usize, String)>) {
        if pending.is_empty() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = self.prefs.font;
            for (id, title) in pending.drain(..) {
                let clicked = section_header(ui, &title, false);
                if id == 5 {
                    self.notices(ui, None);
                }
                if clicked {
                    if id == GRAPHS.len() + 3 {
                        self.prefs.ai_open = true;
                    } else if id < GRAPHS.len() {
                        self.prefs.open[id] = true;
                    } else {
                        self.prefs.panels[id - GRAPHS.len()] = true;
                    }
                    self.font_fit = Some(1);
                    ui.ctx().request_repaint();
                }
            }
        });
    }

    // Draw in visual order while keeping stable preference indices for existing profiles.
    // Use advertised support, never a zero value or a temporarily missing sample.
    fn supported(&self, i: usize) -> bool {
        self.metrics.is_empty()
            || self
                .metrics
                .iter()
                .any(|m| m.available() && m.descriptor.unit == GRAPHS[i].0)
    }
    fn plot_count(&self) -> usize {
        (0..6)
            .filter(|&i| self.prefs.open[i] && self.supported(i))
            .count()
            + usize::from(self.prefs.ai_open)
    }
    fn graphs(&mut self, ui: &mut egui::Ui, viewport: f32) {
        let size = ui.ctx().screen_rect().size();
        let count = self.plot_count();
        // Only a manual resize redistributes vertical space. After a fold,
        // wait for the window manager to supply the new baseline.
        if self.prefs.plot_height <= 0. {
            self.prefs.plot_height = ((viewport * 0.72 - 4. * self.prefs.font)
                / count.max(1) as f32)
                .max(110.)
                .round();
        } else if let Some(last) = self.last_height {
            if size.y != last {
                let from_fold = self.fold_request.take().is_some_and(|(t, target)| {
                    t.elapsed() < Duration::from_secs(1) && (size.y - target).abs() <= 1.
                });
                if !from_fold && self.startup_checks.is_empty() && count > 0 {
                    // Grow the viewport through the scrolled region before growing plots.
                    let dy = size.y - last;
                    let usable = if dy > 0. {
                        (dy - self.overflow).max(0.)
                    } else {
                        dy
                    };
                    let min = (self.prefs.font * 5.).max(110.);
                    self.prefs.plot_height =
                        (self.prefs.plot_height.max(min) + usable / count as f32).max(min);
                }
            }
        }
        self.last_height = Some(size.y);
        let height = self.prefs.plot_height.max(self.prefs.font * 5.);
        let mut pending = Vec::new();
        let mut plots = Vec::with_capacity(count);
        let bottom = if self.prefs.ai_open {
            None
        } else {
            DISPLAY_ORDER
                .into_iter()
                .rev()
                .find(|&i| self.prefs.open[i] && self.supported(i))
        };
        let mut seen = BTreeSet::new();
        let xmax = self.seconds.max(self.prefs.window);
        let xmin = xmax - self.prefs.window;
        for i in DISPLAY_ORDER {
            let (unit, title) = GRAPHS[i];
            if !self.supported(i) {
                continue;
            }
            let raw = unit == Unit::Bandwidth
                && self
                    .metrics
                    .iter()
                    .any(|m| m.descriptor.metric_id.starts_with("rate."));
            let title = if raw { "Bandwidth (MB/s)" } else { title };
            let share = self.prefs.open[5] && unit == Unit::Celsius;
            if !self.prefs.open[i] {
                pending.push((i, self.monitor.heading(unit, title)));
                continue;
            }
            self.collapsed(ui, &mut pending);
            let lines = || {
                self.metrics
                    .iter()
                    .filter(|m| m.available() && m.visible && m.descriptor.unit == unit)
            };
            let mut heading = self.monitor.heading(unit, title);
            if matches!(unit, Unit::Bandwidth | Unit::Pressure | Unit::Watts)
                && !(unit == Unit::Bandwidth && self.monitor.has_ram_rate())
                && !lines().any(|m| m.series.last_y().is_some_and(f64::is_finite))
            {
                heading.push_str("   — no readings");
            }
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            if !raw && matches!(unit, Unit::Percent | Unit::Bandwidth | Unit::Pressure) {
                (low, high) = (0., 100.);
            } else {
                for m in lines().filter(|m| !self.hidden_names.contains(&m.name)) {
                    if let Some((a, b)) =
                        m.series.min_max(xmin, xmax, m.scale(self.prefs.effective))
                    {
                        low = low.min(a);
                        high = high.max(b);
                    }
                }
                if !low.is_finite() {
                    (low, high) = (0., 1.);
                }
                if raw {
                    low = 0.;
                    high = (high * 1.1).max(0.1);
                }
                if unit == Unit::Hertz {
                    let pad = ((high - low) * 0.1).max(0.05);
                    low = (low - pad).max(0.);
                    high = high.max(0.1) + pad;
                }
            }
            let font = self.prefs.font;
            let separate = bottom != Some(i);
            let step = std::cell::Cell::new(0.);
            let grid = egui_plot::log_grid_spacer(10);
            let mut plot = Plot::new(title)
                .show_x(false)
                .show_y(false)
                .x_grid_spacer(|input| {
                    let marks = grid(input);
                    if let Some(mark) = marks.first() {
                        step.set(marks.iter().fold(mark.step_size, |s, m| s.min(m.step_size)));
                    }
                    marks
                })
                .allow_scroll(false)
                .height(if separate { height - 9. } else { height })
                .custom_x_axes(vec![AxisHints::new_x()
                    .min_thickness(font * 1.6)
                    .label_spacing(60.0..=61.0)])
                .custom_y_axes(vec![AxisHints::new_y()
                    .min_thickness(font * 1.65)
                    .label_spacing(font * 1.5..=font * 1.5 + 1.)]);
            if !raw && matches!(unit, Unit::Percent | Unit::Bandwidth | Unit::Pressure) {
                // Use quarter-scale ticks even when automatic tick spacing would hide them.
                let major = if height - font * 1.6 >= font * 6. {
                    25
                } else {
                    50
                };
                plot = plot
                    .y_grid_spacer(move |_| {
                        (0..=100)
                            .step_by(5)
                            .map(|v| egui_plot::GridMark {
                                value: v as f64,
                                step_size: if v % major == 0 { major as f64 } else { 5. },
                            })
                            .collect()
                    })
                    .custom_y_axes(vec![AxisHints::new_y()
                        .min_thickness(font * 1.65)
                        .label_spacing(1.0..=2.0)
                        .formatter(move |m, _| {
                            if m.step_size >= 25. {
                                format!("{:.0}", m.value)
                            } else {
                                String::new()
                            }
                        })]);
            }
            if matches!(unit, Unit::Celsius | Unit::Watts) {
                // Reserve the bottom time axis and room for both end labels.
                let marks = sensor_ticks(low, high, height - 3. * font, font);
                let first = marks[0].value;
                let last = marks[marks.len() - 1].value;
                let margin =
                    (last - first) * f64::from(0.5 * font / (height - 3. * font).max(font));
                low = first - margin;
                high = last + margin;
                plot = plot
                    .y_grid_spacer(move |_| marks.clone())
                    .custom_y_axes(vec![AxisHints::new_y()
                        .min_thickness(font * 1.65)
                        .label_spacing(1.0..=2.0)
                        .formatter(|m, _| format!("{:.0}", m.value))]);
            }
            if self.prefs.linked {
                if bottom != Some(i) {
                    plot = plot.show_axes([false, true]);
                }
                plot = plot.link_axis(egui::Id::new("time"), true, false);
            }
            let mut entries = lines()
                .filter(|m| m.descriptor.metric_id != "imc" || self.monitor.ram_known)
                .collect::<Vec<_>>();
            entries.sort_by_key(|m| display_order(m));
            // Keep contiguous core ranges together when both graphs use them.
            if share {
                let clocks: BTreeSet<_> = self
                    .metrics
                    .iter()
                    .filter(|m| m.visible && m.descriptor.unit == Unit::Hertz)
                    .map(|m| m.name.as_str())
                    .collect();
                let shared = |m: &ViewMetric| is_core(m) && clocks.contains(m.name.as_str());
                let mut remaining = entries.iter().filter(|m| shared(m)).count().div_ceil(2);
                entries.retain(|m| {
                    if !shared(m) {
                        return true;
                    }
                    if remaining == 0 {
                        return false;
                    }
                    remaining -= 1;
                    true
                });
            }
            entries.retain(|m| seen.insert(m.name.clone()));
            let key = &mut self.keys[i];
            let response = plot.show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([xmin, low], [xmax, high]));
                for m in lines() {
                    if !self.hidden_names.contains(&m.name) {
                        if matches!(unit, Unit::Percent | Unit::Hertz) && !self.warnings.is_empty()
                        {
                            inspect::highlight(
                                p,
                                m,
                                &self.warnings,
                                xmin,
                                self.prefs.line_width,
                                self.prefs.effective,
                            );
                        }
                        m.series.draw(
                            p,
                            xmin,
                            m.scale(self.prefs.effective),
                            &m.name,
                            m.color,
                            self.prefs.line_width,
                        );
                    }
                }
            });
            let mut frame = *response.transform.frame();
            if separate {
                let (strip, _) = ui.allocate_exact_size(
                    egui::vec2(
                        ui.available_width(),
                        (9. - ui.spacing().item_spacing.y).max(3.),
                    ),
                    egui::Sense::hover(),
                );
                let t = &response.transform;
                let start = t.bounds().min()[0];
                // Preserve the phase while scrolling, including partial end cells.
                for (n, x0, x1) in ruler_cells(start, t.bounds().max()[0], step.get()) {
                    let left = t.position_from_point_x(x0).max(frame.left());
                    let right = t.position_from_point_x(x1).min(frame.right());
                    let y = strip.top() - ui.spacing().item_spacing.y;
                    let rect =
                        egui::Rect::from_min_max(egui::pos2(left, y), egui::pos2(right, y + 3.));
                    ui.painter().rect_filled(
                        rect,
                        0.,
                        if n % 2 == 0 {
                            Color32::WHITE
                        } else {
                            Color32::from_gray(157)
                        },
                    );
                }
            }
            let top = frame.shrink(5.);
            let mut overlay = ui.child_ui(top, egui::Layout::top_down(egui::Align::LEFT), None);
            overlay.set_clip_rect(ui.clip_rect().intersect(top));
            if section_header(&mut overlay, &heading, true) {
                self.prefs.open[i] = false;
                self.font_fit = Some(1);
                ui.ctx().request_repaint();
            }
            frame.min.y = overlay.cursor().top() - 5.;
            key.show(ui, frame, i, &entries, &mut self.hidden_names);
            if unit == Unit::Hertz {
                self.notices(ui, Some(frame));
            }
            plots.push((i, response.transform, overlay.min_rect().right()));
        }
        if self.prefs.ai_open {
            self.collapsed(ui, &mut pending);
            let mut title = String::from("Local AI (tok/s)");
            if let Some(rate) = self.monitor.rates[3] {
                title += &format!("   llama major faults {rate:.0}/s");
                if self.monitor.warning {
                    title += "   ! Sustained paging";
                }
            }
            if section_header(ui, &title, true) {
                self.prefs.ai_open = false;
                self.ai = Default::default();
                self.font_fit = Some(1);
                ui.ctx().request_repaint();
            } else {
                let transform = self.ai.show(ui, &mut self.prefs, height, xmin, xmax);
                // Keep a narrow warning strip visible after throughput recovers.
                let frame = *transform.frame();
                let paint = ui.painter().with_clip_rect(frame.intersect(ui.clip_rect()));
                for &(t, flags) in self.warnings.iter().rev().take_while(|(t, _)| *t >= xmin) {
                    if flags & 32 != 0 {
                        let x = transform.position_from_point_x(t);
                        let left =
                            transform.position_from_point_x(t - self.sample_period.as_secs_f64());
                        paint.hline(
                            left..=x,
                            frame.top() + 2.,
                            egui::Stroke::new(4_f32, Color32::LIGHT_RED),
                        );
                    }
                }
                plots.push((GRAPHS.len(), transform, 0.0));
            }
        } else {
            pending.push((GRAPHS.len() + 3, "Local AI (tok/s)".into()));
        }
        self.cursor(ui, &plots);
        self.settings(ui, &mut pending);
    }

    fn settings(&mut self, ui: &mut egui::Ui, pending: &mut Vec<(usize, String)>) {
        let mut cores = BTreeMap::new();
        for (i, m) in self.metrics.iter().enumerate() {
            if m.available() && is_core(m) {
                let row = cores.entry(m.name.clone()).or_insert([None, None]);
                row[usize::from(m.descriptor.unit == Unit::Hertz)] = Some(i);
            }
        }
        for (i, title) in [
            "Display - Configuration",
            "Sensors - Configuration",
            "CPU cores - Configuration",
        ]
        .into_iter()
        .enumerate()
        {
            if i == 2 && cores.is_empty() {
                break;
            }
            if !self.prefs.panels[i] {
                pending.push((GRAPHS.len() + i, title.into()));
                continue;
            }
            self.collapsed(ui, pending);
            if section_header(ui, title, true) {
                self.prefs.panels[i] = false;
                self.font_fit = Some(1);
                ui.ctx().request_repaint();
            }
            let app = &mut *self;
            ui.push_id(title, |ui| match i {
                0 => {
                    ui.horizontal_wrapped(|ui| {
                        let width = ui.spacing().slider_width;
                        ui.spacing_mut().slider_width = width * 2.5;
                        ui.add(
                            egui::Slider::new(&mut app.prefs.window, 30.0..=MAX_WINDOW as f64)
                                .logarithmic(true)
                                .integer()
                                .text("Window (s)"),
                        );
                        ui.spacing_mut().slider_width = width;
                        ui.checkbox(&mut app.prefs.linked, "Link time axes");
                        ui.add(
                            egui::Slider::new(&mut app.draft_font, 10.0..=40.0).text("Font size"),
                        );
                        if !ui.input(|i| i.pointer.primary_down()) {
                            app.prefs.font = app.draft_font;
                        }
                        ui.add(
                            egui::Slider::new(&mut app.prefs.line_width, 0.5..=5.)
                                .step_by(0.25)
                                .text("Line width"),
                        );
                        ui.label("Text color");
                        ui.color_edit_button_srgb(&mut app.prefs.color);
                        #[cfg(not(target_arch = "wasm32"))]
                        record::controls(ui);
                    });
                }
                1 => {
                    if app.monitor.firmware_missing {
                        ui.label("Pi firmware unavailable · check sia-perf and /dev/vcio access");
                    }
                    for i in DISPLAY_ORDER {
                        let (unit, title) = GRAPHS[i];
                        if !app
                            .metrics
                            .iter()
                            .any(|m| m.available() && !is_core(m) && m.descriptor.unit == unit)
                        {
                            continue;
                        }
                        let title = if unit == Unit::Bandwidth
                            && app
                                .metrics
                                .iter()
                                .any(|m| m.descriptor.metric_id.starts_with("rate."))
                        {
                            "Bandwidth (MB/s)"
                        } else {
                            title
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.label(title);
                            let mut sensors: Vec<_> = app
                                .metrics
                                .iter_mut()
                                .filter(|m| {
                                    m.available() && m.descriptor.unit == unit && !is_core(m)
                                })
                                .collect();
                            sensors.sort_by(|a, b| display_order(a).cmp(&display_order(b)));
                            for m in sensors {
                                dot(ui, m.color);
                                ui.checkbox(&mut m.visible, &m.name).on_hover_text(
                                    if m.descriptor.provider == "nvml" {
                                        &m.descriptor.source_semantics
                                    } else {
                                        &m.descriptor.display_name
                                    },
                                );
                            }
                            if unit == Unit::Pressure {
                                app.monitor.numbers(ui, &mut app.prefs.diagnostics);
                            }
                            if unit == Unit::Hertz
                                && app.metrics.iter().any(|m| {
                                    m.available() && m.descriptor.metric_id == "gpu.clock.memory"
                                })
                            {
                                ui.checkbox(&mut app.prefs.effective, "Effective VRAM clock (×2)");
                            }
                        });
                    }
                }
                _ => {
                    let present: [bool; 2] =
                        std::array::from_fn(|i| cores.values().any(|r| r[i].is_some()));
                    ui.horizontal_wrapped(|ui| {
                        for (col, label) in ["Temperatures", "Frequencies"].iter().enumerate() {
                            if !present[col] {
                                continue;
                            }
                            ui.label(*label);
                            for (button, state) in [("All", true), ("None", false)] {
                                if ui.button(button).clicked() {
                                    for i in cores.values().filter_map(|row| row[col]) {
                                        app.metrics[i].visible = state;
                                    }
                                }
                            }
                        }
                    });
                    let cols = ((ui.available_width() / (app.prefs.font * 18.).max(400.)) as usize)
                        .clamp(1, cores.len());
                    let rows = std::mem::take(&mut cores).into_iter().collect::<Vec<_>>();
                    let per_column = rows.len().div_ceil(cols);
                    ui.columns(cols, |columns| {
                        for (i, chunk) in rows.chunks(per_column).enumerate() {
                            egui::Grid::new(("cores", i)).striped(true).show(
                                &mut columns[i],
                                |ui| {
                                    ui.label("");
                                    ui.label("Core");
                                    if present[0] {
                                        ui.label("Temp (°C)");
                                    }
                                    if present[1] {
                                        ui.label("Clock (GHz)");
                                    }
                                    ui.end_row();
                                    for (name, indices) in chunk {
                                        dot(ui, color(name));
                                        ui.label(name);
                                        for (col, index) in indices.iter().enumerate() {
                                            if !present[col] {
                                                continue;
                                            }
                                            if let Some(index) = index {
                                                let m = &mut app.metrics[*index];
                                                ui.checkbox(&mut m.visible, "").on_hover_text(
                                                    format!(
                                                        "{} · {}",
                                                        m.descriptor.display_name,
                                                        m.descriptor.entity_id
                                                    ),
                                                );
                                            } else {
                                                ui.label("—");
                                            }
                                        }
                                        ui.end_row();
                                    }
                                },
                            );
                        }
                    });
                }
            });
        }
        self.collapsed(ui, pending);
    }

    fn style(&mut self, ctx: &egui::Context) {
        let key = (self.prefs.font, self.prefs.color);
        if self.styled == Some(key) {
            return;
        }
        self.styled = Some(key);
        let [r, g, b] = self.prefs.color;
        let fg = Color32::from_rgb(r, g, b);
        ctx.style_mut(|style| {
            style.visuals = egui::Visuals::dark();
            style.visuals.override_text_color = Some(fg);
            style.spacing.scroll = egui::style::ScrollStyle::solid();
            for font in style.text_styles.values_mut() {
                font.size = self.prefs.font;
            }
            let w = &mut style.visuals.widgets;
            for v in [
                &mut w.noninteractive,
                &mut w.inactive,
                &mut w.hovered,
                &mut w.active,
                &mut w.open,
            ] {
                v.fg_stroke.color = fg;
            }
        });
    }
}

impl eframe::App for App {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        for m in &self.metrics {
            self.prefs.selected.insert(m.key(), m.visible);
        }
        eframe::set_value(storage, "display", &self.prefs);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.render(ctx);
    }
}

impl App {
    // Process incoming data before layout so resizing and inspection use the same frame.
    fn render(&mut self, ctx: &egui::Context) {
        // The compositor can ignore the initial resize or restore saved geometry later.
        // Recheck twice, without taking control away from a user interacting with SIA.
        let now = ctx.input(|i| i.time);
        if self.styled.is_none() {
            self.startup_checks.extend([now + 0.12, now + 0.9]);
        }
        if ctx.input(|i| i.pointer.any_pressed() || i.pointer.any_down() || !i.keys_down.is_empty())
        {
            self.startup_checks.clear();
        }
        self.style(ctx);
        if self.last_tick.elapsed() >= self.sample_period {
            self.last_tick = Instant::now();
        }
        if !ctx.wants_keyboard_input()
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space))
        {
            self.pause();
        }
        self.exchange(ctx);
        egui::TopBottomPanel::top("live_status")
            .frame(
                egui::Frame::none()
                    .fill(Color32::from_gray(24))
                    .inner_margin(egui::Margin::symmetric(8., 2.)),
            )
            .show(ctx, |ui| {
                self.status(ui);
            });
        self.swap_snapshot();
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(error) = &self.collection_error {
                ui.label(error);
            }
            let viewport = ui.available_height();
            let scroll = egui::ScrollArea::vertical()
                .auto_shrink([false; 2])
                .show(ui, |ui| {
                    self.graphs(ui, viewport);
                });
            self.swap_snapshot();
            self.overflow = (scroll.content_size.y - viewport).max(0.);
            // A horizontal resize can add or remove rows without changing
            // the window height. Reconcile against the measured layout once.
            // Keep native fold and font resize requests in control otherwise.
            let width = ui.available_width();
            let plots = self.plot_count();
            let controls = scroll.content_size.y - plots as f32 * self.prefs.plot_height;
            let reflow = self
                .layout_measure
                .replace((width, controls))
                .is_some_and(|(w, h)| {
                    (w - width).abs() > 0.5 || (h - controls).abs() > self.prefs.font * 0.75
                });
            if plots > 0
                && (cfg!(target_arch = "wasm32")
                    || (reflow && self.font_fit.is_none() && self.startup_checks.is_empty()))
            {
                let min = (self.prefs.font * 5.).max(110.);
                let next = (self.prefs.plot_height
                    + (viewport - scroll.content_size.y) / plots as f32)
                    .max(min);
                if (next - self.prefs.plot_height).abs() >= 1. {
                    self.prefs.plot_height = next;
                    ctx.request_repaint();
                }
            }
            // On launch or font release, let wrapped rows settle, then fit the
            // actual contents. Never carry unused space into the next layout.
            if self.startup_checks.front().is_some_and(|t| now >= *t) {
                self.startup_checks.pop_front();
                self.font_fit.get_or_insert(0);
            }
            if let Some(deadline) = self.startup_checks.front() {
                ctx.request_repaint_after(Duration::from_secs_f64((*deadline - now).max(0.)));
            }
            if self.styled.is_some_and(|(font, _)| font != self.prefs.font) {
                self.startup_checks.clear();
                self.font_fit = Some(2);
            } else if let Some(frames) = self.font_fit {
                self.font_fit = frames.checked_sub(1);
                if frames > 0 {
                    ctx.request_repaint();
                } else {
                    let delta = (scroll.content_size.y - viewport).ceil();
                    if delta.abs() >= 1. {
                        resize_by(ui, &mut self.fold_request, delta);
                    }
                }
            }
        });
        if self.styled != Some((self.prefs.font, self.prefs.color)) {
            ctx.request_repaint();
        }
        ctx.request_repaint_after(self.sample_period.saturating_sub(self.last_tick.elapsed()));
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dashboard_limits(
    mut requested: eframe::wgpu::Limits,
    allowed: eframe::wgpu::Limits,
) -> eframe::wgpu::Limits {
    // The Pi 4 caps both 1D and 2D textures. Check all three dimensions
    // independently and leave desktop defaults alone when they fit.
    requested.max_texture_dimension_1d = requested
        .max_texture_dimension_1d
        .min(allowed.max_texture_dimension_1d);
    requested.max_texture_dimension_2d = requested
        .max_texture_dimension_2d
        .min(allowed.max_texture_dimension_2d);
    requested.max_texture_dimension_3d = requested
        .max_texture_dimension_3d
        .min(allowed.max_texture_dimension_3d);
    if requested.check_limits(&allowed) {
        return requested;
    }

    // Some mobile adapters also have lower compute and buffer limits.
    // egui's 2D renderer can use the conservative GL profile in that case.
    eframe::wgpu::Limits::downlevel_webgl2_defaults()
        .using_resolution(requested)
        .using_alignment(allowed)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn dashboard_respects_pi_texture_limits() {
    use eframe::wgpu::Limits;
    let mut pi = Limits::default();
    pi.max_texture_dimension_1d = 4096;
    pi.max_texture_dimension_2d = 4096;
    pi.max_texture_dimension_3d = 256;
    let actual = dashboard_limits(Limits::default(), pi.clone());
    assert!(actual.check_limits(&pi));
    assert_eq!(actual.max_texture_dimension_2d, 4096);

    pi.max_compute_invocations_per_workgroup = 128;
    assert!(dashboard_limits(Limits::default(), pi.clone()).check_limits(&pi));
    let desktop = Limits::default();
    assert_eq!(dashboard_limits(desktop.clone(), desktop.clone()), desktop);
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    let hub = server::launch();

    let mut options = eframe::NativeOptions {
        follow_system_theme: false,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1230.0, 1130.0])
            .with_min_inner_size([950.0, 160.0])
            .with_title(TITLE)
            .with_app_id("sia-analyzer")
            .with_icon(egui::IconData {
                rgba: include_bytes!("../deb_assets/sia-window.rgba").to_vec(),
                width: 128,
                height: 128,
            }),
        ..Default::default()
    };
    let defaults = options.wgpu_options.device_descriptor.clone();
    options.wgpu_options.device_descriptor = std::sync::Arc::new(move |adapter| {
        let mut d = defaults(adapter);
        d.required_limits = dashboard_limits(d.required_limits, adapter.limits());
        d
    });
    let result = eframe::run_native(
        "SIA - System Information Analyzer",
        options,
        Box::new(move |cc| {
            let mut app = App::new(
                MAX_WINDOW + 2,
                1.0,
                cc.storage
                    .and_then(|s| eframe::get_value(s, "display"))
                    .unwrap_or_default(),
            );
            app.stream = Some(hub.subscribe(app.interest(), Some(cc.egui_ctx.clone())));
            Ok(Box::new(app))
        }),
    );
    record::stop();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use sia::model::Timestamp;

    #[test]
    fn history_ignores_old_points_and_missing_samples() {
        let mut history = RollingSeries::new(4);
        for (i, y) in [9., 12., 13., f64::NAN, 15.].into_iter().enumerate() {
            history.push(i as f64, y);
        }
        assert_eq!(history.min_max(2., 4., 2.), Some((26., 30.)));
        assert_eq!(history.min_max(3., 3., 1.), None);
    }

    // Layout tests must not depend on the CI host having a GPU or a power meter.
    pub(super) fn full_dashboard(app: &mut App) {
        for (unit, id, name) in [
            (Unit::Percent, "cpu.utilization", "CPU"),
            (Unit::Percent, "memory.occupancy", "RAM"),
            (Unit::Percent, "gpu.utilization", "GPU"),
            (Unit::Percent, "gpu.memory.occupancy", "VRAM"),
            (Unit::Bandwidth, "link", "Link"),
            (Unit::Celsius, "sensor.temperature", "CPU"),
            (Unit::Hertz, "gpu.clock.graphics", "GPU"),
            (Unit::Watts, "package.w", "CPU"),
            (Unit::Pressure, "wait.cpu", "CPU wait"),
        ] {
            if app
                .metrics
                .iter()
                .any(|m| m.available() && m.descriptor.metric_id == id)
            {
                continue;
            }
            app.metrics.push(ViewMetric {
                descriptor: sia::providers::descriptor(
                    id,
                    "fixture",
                    sia::model::EntityKind::Sensor,
                    name,
                    unit,
                    "mock",
                    "fixture",
                ),
                series: RollingSeries::new(10),
                visible: true,
                name: name.into(),
                color: color(name),
            });
        }
    }
    #[test]
    fn supported_zero_and_missing_samples_keep_the_plot() {
        let mut a = App::new(902, 1., Preferences::default());
        full_dashboard(&mut a);
        a.metrics
            .retain(|m| m.descriptor.metric_id == "cpu.utilization");
        a.prefs.open = [true; 6];
        a.prefs.ai_open = true;
        assert_eq!(a.plot_count(), 2);
        assert!(!a.supported(4));
        for y in [0., f64::NAN] {
            a.metrics[0].series.push(1., y);
            assert!(a.supported(0));
        }
        a.metrics[0].descriptor.metric_id = "cpu.frequency".into();
        assert!(!is_core(&a.metrics[0]));
    }

    pub(super) fn add_cores(app: &mut App) {
        use sia::collection::Provider;
        let now = Timestamp {
            identity: sia::model::ClockIdentity {
                domain: "mock".into(),
                boot_id: "mock".into(),
                time_namespace_id: "mock".into(),
            },
            mono_ns: 1,
        };
        let template = sia::providers::NativeProvider::new()
            .collect(&now, None)
            .descriptors
            .remove(0);
        app.metrics.clear();
        for n in 1..=20 {
            for unit in [Unit::Celsius, Unit::Hertz] {
                let mut d = template.clone();
                d.unit = unit;
                d.metric_id = if unit == Unit::Hertz {
                    "cpu.frequency"
                } else {
                    "sensor.temperature"
                }
                .into();
                let name = if n <= 12 {
                    format!("E-Core {n:02}")
                } else {
                    format!("P-Core {:02}", n - 12)
                };
                app.metrics.push(ViewMetric {
                    descriptor: d,
                    series: RollingSeries::new(10),
                    visible: true,
                    color: color(&name),
                    name,
                });
            }
        }
    }

    #[test]
    fn layouts_keep_sensor_choices_and_idle_between_samples() {
        let ctx = egui::Context::default();
        let mut app = App::new(902, 1., Preferences::default());
        add_cores(&mut app);
        // Advance the simulated clock past both startup checks before testing steady state.
        for time in [0., 0.15, 1.] {
            let _ = ctx.run(
                egui::RawInput {
                    time: Some(time),
                    ..Default::default()
                },
                |ctx| app.render(ctx),
            );
        }
        assert!(app.startup_checks.is_empty());
        let before: Vec<_> = app.metrics.iter().map(|m| m.visible).collect();
        for (width, height, font) in [
            (950., 700., 40.),
            (1780., 1660., 40.),
            (950., 700., 22.),
            (1866., 2038., 17.5),
        ] {
            app.prefs.font = font;
            app.prefs.panels[0] = true;
            app.draft_font = font;
            for mask in [0, 1, 2, 4, 7, 8, 16, 32, 63] {
                app.prefs.open = std::array::from_fn(|i| mask & (1 << i) != 0);
                for frame in 0..16 {
                    let input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, height),
                        )),
                        ..Default::default()
                    };
                    app.last_tick = Instant::now();
                    let output = ctx.run(input, |ctx| app.render(ctx));
                    if frame == 15 {
                        assert!(
                            output.viewport_output[&egui::ViewportId::ROOT].repaint_delay
                                > Duration::from_millis(500)
                        );
                    }
                }
            }
        }
        assert_eq!(
            before,
            app.metrics.iter().map(|m| m.visible).collect::<Vec<_>>()
        );
    }
}

#[test]
fn fold_preserves_plot_height_across_delayed_window_events() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::full_dashboard(&mut app);
    app.prefs.open[1] = true;
    app.prefs.plot_height = 220.;
    app.style(&ctx);
    app.font_fit = None;
    let mut pos = egui::Pos2::ZERO;
    let mut frame = |height, press: Option<bool>| {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1400., height),
            )),
            ..Default::default()
        };
        if let Some(pressed) = press {
            input.events.push(egui::Event::PointerMoved(pos));
            input.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            });
        }
        let out = ctx.run(input, |ctx| app.render(ctx));
        for item in out.shapes {
            if let egui::Shape::Text(t) = item.shape {
                if t.galley.text() == GRAPHS[0].1 {
                    pos = t.pos + egui::vec2(4., 4.);
                }
            }
        }
        let target = out.viewport_output[&egui::ViewportId::ROOT]
            .commands
            .iter()
            .find_map(|c| {
                if let egui::ViewportCommand::InnerSize(s) = c {
                    Some(s.y)
                } else {
                    None
                }
            });
        (app.prefs.plot_height, target, app.prefs.open[0])
    };
    frame(800., None);
    frame(800., Some(true));
    assert!(!frame(800., Some(false)).2);
    let folded = frame(800., None).1.unwrap();
    assert!(folded < 800.);
    frame(800., None);
    assert_eq!(frame(folded, None).0, 220.);
    frame(folded, Some(true));
    assert!(frame(folded, Some(false)).2);
    let expanded = frame(folded, None).1.unwrap();
    assert!(expanded > folded);
    assert_eq!(frame(expanded, None).0, 220.);
    assert_eq!(frame(expanded + 60., None).0, 240.);
}

#[test]
fn utilization_ticks_at_large_font() {
    let ctx = egui::Context::default();
    let mut app = App::new(
        902,
        1.,
        Preferences {
            font: 22.,
            plot_height: 350.,
            open: [true, false, false, false, false, false],
            ..Default::default()
        },
    );
    app.style(&ctx);
    for _ in 0..3 {
        let out = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1800., 1600.),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.graphs(ui, 1600.));
            },
        );
        let ticks = out
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.pos.x < 55. => Some(t.galley.text()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if ["0", "25", "50", "75", "100"]
            .iter()
            .all(|v| ticks.contains(v))
        {
            return;
        }
    }
    panic!("utilization tick labels missing");
}

#[test]
fn status_row_keeps_native_title() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    let out = ctx.run(Default::default(), |ctx| app.render(ctx));
    assert!(!out.viewport_output[&egui::ViewportId::ROOT].commands.iter().any(|c|matches!(c,egui::ViewportCommand::Title(t) if t.contains("Uptime") && t.contains("VRAM"))));
    assert!(out
        .shapes
        .iter()
        .any(|s| matches!(&s.shape,egui::Shape::Text(t) if t.galley.text().contains("Uptime"))));
}

#[test]
fn status_line_preserves_primary_readings_at_large_font() {
    let ctx = egui::Context::default();
    let mut app = App::new(
        902,
        1.,
        Preferences {
            font: 22.,
            ..Default::default()
        },
    );
    tests::full_dashboard(&mut app);
    let _ = ctx.run(Default::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.style_mut()
                .text_styles
                .get_mut(&egui::TextStyle::Body)
                .unwrap()
                .size = 22.;
            for (width, pt) in [(930., 22.), (1780., 22.), (930., 40.), (1780., 40.)] {
                ui.style_mut()
                    .text_styles
                    .get_mut(&egui::TextStyle::Body)
                    .unwrap()
                    .size = pt;
                let ui = &ui.child_ui(
                    egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 60.)),
                    egui::Layout::top_down(egui::Align::LEFT),
                    None,
                );
                assert_eq!(ui.available_width(), width);
                let line = app.status_line(ui).join(" ");
                assert!(
                    line.contains("CPU:")
                        && line.contains("RAM:")
                        && line.contains("GPU:")
                        && line.contains("VRAM:")
                );
                if width > 1000. && pt == 22. {
                    assert!(
                        !line.contains("2026")
                            && line.contains("Uptime ")
                            && !line.contains("Samples")
                    );
                }
                let font = egui::TextStyle::Body.resolve(ui.style());
                assert!(
                    ui.painter()
                        .layout_no_wrap(line, font, Color32::WHITE)
                        .size()
                        .x
                        <= width
                );
            }
        });
    });
}

#[test]
fn font_change_resizes_once_in_each_direction() {
    let ctx = egui::Context::default();
    let mut app = App::new(
        902,
        1.,
        Preferences {
            font: 19.5,
            plot_height: 370.,
            ..Default::default()
        },
    );
    tests::add_cores(&mut app);
    let mut h = 1945.;
    let mut fitted = None;
    for font in [19.5, 40., 19.5, 40., 19.5] {
        app.prefs.panels[0] = true;
        app.draft_font = font;
        let mut requests = vec![];
        for _ in 0..8 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(2048., h),
                )),
                ..Default::default()
            };
            app.last_tick = Instant::now();
            let out = ctx.run(input, |ctx| app.render(ctx));
            for cmd in &out.viewport_output[&egui::ViewportId::ROOT].commands {
                if let egui::ViewportCommand::InnerSize(s) = cmd {
                    assert_eq!(s.x, 2048.);
                    requests.push(s.y - h);
                    h = s.y;
                }
            }
        }
        assert_eq!(requests.len(), 1, "font={font}, h={h}");
        if font == 40. {
            assert!(requests[0] > 0.);
        } else {
            assert!(h < 1750., "stale bottom margin at {h}");
            assert!((h - *fitted.get_or_insert(h)).abs() <= 2.);
        }
        assert_eq!(app.prefs.plot_height, 370.);
    }
}

#[test]
fn startup_recovers_after_ignored_resize_and_late_window_restore() {
    let ctx = egui::Context::default();
    let mut app = App::new(
        902,
        1.,
        Preferences {
            font: 19.5,
            plot_height: 370.,
            ..Default::default()
        },
    );
    tests::add_cores(&mut app);
    let mut height = 1945.;
    let mut requests = vec![];
    for frame in 0..70 {
        if frame == 18 {
            height = 1945.;
        }
        let input = egui::RawInput {
            time: Some(frame as f64 / 60.),
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(2048., height),
            )),
            ..Default::default()
        };
        app.last_tick = Instant::now();
        let out = ctx.run(input, |ctx| app.render(ctx));
        for cmd in &out.viewport_output[&egui::ViewportId::ROOT].commands {
            if let egui::ViewportCommand::InnerSize(s) = cmd {
                requests.push(s.y);
                if requests.len() > 1 {
                    height = s.y;
                }
            }
        }
    }
    assert!(height < 1750., "height={height}, requests={requests:?}");
    assert_eq!(requests.len(), 3);
    assert_eq!(app.prefs.plot_height, 370.);
}

#[test]
fn cpu_legend_click_toggles_both_plots() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::add_cores(&mut app);
    app.metrics.truncate(2);
    app.metrics[0].descriptor.unit = Unit::Percent;
    app.metrics[1].descriptor.unit = Unit::Celsius;
    for m in &mut app.metrics {
        m.name = "CPU".into();
        m.color = color("CPU");
        for x in 0..3 {
            m.series.push(x as f64, 30. + x as f64);
        }
    }
    let mut frame = |event: Option<(egui::Pos2, bool)>| {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200., 1100.),
            )),
            ..Default::default()
        };
        if let Some((pos, pressed)) = event {
            input.events.push(egui::Event::PointerMoved(pos));
            input.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            });
        }
        let out = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.graphs(ui, 1100.));
        });
        let mut count = 0;
        let mut key = None;
        for item in out.shapes {
            match item.shape {
                egui::Shape::Path(p)
                    if p.stroke.color == egui::epaint::ColorMode::Solid(color("CPU")) =>
                {
                    count += 1
                }
                egui::Shape::Text(t) if t.galley.text() == "CPU %" => {
                    key = Some(t.pos + egui::vec2(4., 4.))
                }
                _ => {}
            }
        }
        (count, key.unwrap())
    };
    frame(None);
    let (count, pos) = frame(None);
    assert_eq!(count, 2);
    for expected in [0, 2] {
        frame(Some((pos, true)));
        frame(Some((pos, false)));
        assert_eq!(frame(None).0, expected);
    }
}

#[test]
fn sensor_order_and_core_toggle_survive_wrapping() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::add_cores(&mut app);
    app.prefs.font = 40.;
    app.prefs.panels = [false, true, false];
    app.style(&ctx);
    for (i, name) in ["ACPI thermal zone", "CPU", "Ethernet", "GPU"]
        .iter()
        .enumerate()
    {
        let m = &mut app.metrics[i];
        m.descriptor.unit = Unit::Celsius;
        m.descriptor.metric_id = "sensor.temperature".into();
        m.name = name.to_string();
    }
    let mut frame = |event: Option<(egui::Pos2, bool)>| {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(740., 1200.),
            )),
            ..Default::default()
        };
        if let Some((pos, pressed)) = event {
            input.events.push(egui::Event::PointerMoved(pos));
            input.events.push(egui::Event::PointerButton {
                pos,
                pressed,
                button: egui::PointerButton::Primary,
                modifiers: Default::default(),
            });
        }
        let out = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.settings(ui, &mut vec![]));
        });
        let mut labels = Vec::new();
        let mut core = None;
        let mut sensors = None;
        for item in out.shapes {
            if let egui::Shape::Text(t) = item.shape {
                match t.galley.text() {
                    "CPU cores - Configuration" => core = Some(t.pos),
                    "Sensors - Configuration" => sensors = Some(t.pos),
                    s @ ("CPU" | "ACPI thermal zone" | "GPU" | "Ethernet") => {
                        labels.push(s.to_string())
                    }
                    _ => {}
                }
            }
        }
        assert!(core.unwrap().y > sensors.unwrap().y);
        (
            core.unwrap() + egui::vec2(5., 5.),
            sensors.unwrap() + egui::vec2(5., 5.),
            labels,
            app.prefs.panels,
        )
    };
    let (mut core, sensors, labels, _) = frame(None);
    assert_eq!(labels, ["CPU", "GPU", "ACPI thermal zone", "Ethernet"]);
    for (toggle_core, expected) in [
        (false, [false, false, false]),
        (true, [false, false, true]),
        (false, [false, true, true]),
        (true, [false, true, false]),
    ] {
        let pos = if toggle_core { core } else { sensors };
        frame(Some((pos, true)));
        assert_eq!(frame(Some((pos, false))).3, expected);
        core = frame(None).0;
    }
}

#[test]
fn phase_one_settings_migrate_and_round_trip() {
    let old: Preferences =
        ron::from_str("(open:(false,true,true),font:24.0,selected:{\"cpu.frequency:1\":true})")
            .unwrap();
    assert_eq!(old.open, [false, true, true, false, false, true]);
    let new: Preferences = ron::from_str(&ron::to_string(&old).unwrap()).unwrap();
    assert_eq!(new.open, old.open);
    assert_eq!(new.font, 24.);
    assert!(new.selected["cpu.frequency:1"]);
    assert_eq!(
        Preferences::default().open,
        [true, false, true, false, false, false]
    );
}

#[test]
fn reverse_resize_consumes_scroll_before_expanding_graphs() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::full_dashboard(&mut app);
    app.prefs.open[1] = true;
    assert_eq!(app.prefs.panels, [false; 3]);
    app.style(&ctx);
    app.font_fit = None;
    app.prefs.plot_height = 240.;
    let mut frame = |h| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1250., h),
            )),
            ..Default::default()
        };
        app.last_tick = Instant::now();
        let _ = ctx.run(input, |ctx| app.render(ctx));
        (app.prefs.plot_height, app.overflow)
    };
    frame(950.);
    let (min, hidden) = frame(240.);
    assert!(hidden > 80.);
    let (same, less) = frame(310.);
    assert_eq!(min, same);
    assert!((hidden - less - 70.).abs() < 2.);
    let (grown, rest) = frame(950.);
    assert!(grown > min && rest < 2., "{grown} {rest}");
    frame(240.);
    assert!((frame(950.).0 - grown).abs() < 2.);
}

#[test]
fn respect_screen_and_frame() {
    let ctx = egui::Context::default();
    let mut input = egui::RawInput::default();
    let rect = |h| egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200., h));
    input.screen_rect = Some(rect(750.));
    let v = input.viewports.get_mut(&egui::ViewportId::ROOT).unwrap();
    v.inner_rect = Some(rect(750.));
    v.outer_rect = Some(rect(780.));
    v.monitor_size = Some(egui::vec2(1280., 900.));
    let mut request = None;
    let _ = ctx.run(input, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| resize_by(ui, &mut request, 300.));
    });
    assert_eq!(request.unwrap().1, 870.);
}

#[test]
fn primary_before_disk_in_legend_and_controls() {
    let mut app = App::new(902, 1., Preferences::default());
    tests::add_cores(&mut app);
    let mut rows: Vec<_> = app.metrics.iter_mut().take(5).collect();
    for (m, name) in rows
        .iter_mut()
        .zip(["SSD - NVMe", "VRAM", "GPU", "RAM", "CPU"])
    {
        m.name = name.into();
        m.descriptor.metric_id = if name.starts_with("SSD") {
            "disk.busy.nvme0n1"
        } else {
            "metric"
        }
        .into();
    }
    rows.sort_by(|a, b| display_order(a).cmp(&display_order(b)));
    assert_eq!(
        rows.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
        ["CPU", "GPU", "RAM", "VRAM", "SSD - NVMe"]
    );
}

#[test]
fn uptime_boundaries() {
    for (seconds, expected) in [
        (53, "53s"),
        (60, "60s / 1m 0s"),
        (63, "63s / 1m 3s"),
        (3600, "3600s / 1h 0m 0s"),
        (3673, "3673s / 1h 1m 13s"),
        (86463, "86463s / 1d 0h 1m 3s"),
    ] {
        assert_eq!(uptime(seconds), format!("Uptime {expected}"));
    }
}

#[test]
fn wide_configuration_row_and_graph_order() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::add_cores(&mut app);
    let out = ctx.run(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1800., 900.),
            )),
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.settings(ui, &mut vec![]));
        },
    );
    let pos: Vec<_> = out
        .shapes
        .into_iter()
        .filter_map(|s| match s.shape {
            egui::Shape::Text(t) if t.galley.text().ends_with(" - Configuration") => Some(t.pos),
            _ => None,
        })
        .collect();
    assert_eq!(pos.len(), 3);
    assert!(pos.windows(2).all(|p| p[0].x < p[1].x && p[0].y == p[1].y));
    assert_eq!(
        DISPLAY_ORDER.map(|i| GRAPHS[i].0)[..3],
        [Unit::Percent, Unit::Celsius, Unit::Bandwidth]
    );
}

#[test]
fn line_width_migrates_and_persists() {
    let mut prefs: Preferences =
        ron::from_str("(open:(true,false,true,false,false,false))").unwrap();
    assert_eq!(prefs.line_width, 1.5);
    prefs.line_width = 3.25;
    let saved: Preferences = ron::from_str(&ron::to_string(&prefs).unwrap()).unwrap();
    assert_eq!(saved.line_width, 3.25);
    assert!(saved.open[DISPLAY_ORDER[1]]);
    assert!(!saved.open[DISPLAY_ORDER[2]]);
}

#[test]
fn collapsed_graphs_flow_into_settings_and_split_at_open_panels() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::add_cores(&mut app);
    tests::full_dashboard(&mut app);
    app.prefs.plot_height = 165.;
    let mut layout = |width, open| {
        app.prefs.panels[0] = open;
        let output = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 1300.),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| app.graphs(ui, 1300.));
            },
        );
        let mut positions = BTreeMap::new();
        for item in output.shapes {
            if let egui::Shape::Text(t) = item.shape {
                positions.insert(t.galley.text().to_owned(), t.pos);
            }
        }
        positions
    };
    let p = layout(2000., false);
    let first = GRAPHS[3].1;
    let last = "CPU cores - Configuration";
    assert_eq!(p[first].y, p[last].y);
    assert!(p[first].x < p[last].x);
    let p = layout(520., false);
    assert!(p[first].y < p[last].y);
    let p = layout(2000., true);
    assert!(p[first].y < p["Display - Configuration"].y);
    assert!(p["Display - Configuration"].y < p["Line width"].y);
    assert!(p["Line width"].y < p["Sensors - Configuration"].y);
}

#[test]
fn scrolling_ruler_keeps_grid_phase() {
    assert_eq!(
        ruler_cells(9.5, 21., 10.).collect::<Vec<_>>(),
        vec![(0, 9.5, 10.), (1, 10., 20.), (2, 20., 21.)]
    );
    assert_eq!(ruler_cells(10., 20., 10.).count(), 1);
    assert_eq!(ruler_cells(10., 20., 0.).count(), 0);
}

#[test]
fn ruler_follows_grid_on_linked_plots() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    tests::full_dashboard(&mut app);
    app.prefs.open[1] = true;
    app.prefs.plot_height = 200.;
    for (window, expected) in [(60., 1.), (900., 10.)] {
        app.prefs.window = window;
        for _ in 0..2 {
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1280., 930.),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| app.graphs(ui, 930.));
                },
            );
            let bars=out.shapes.iter().filter(|s|matches!(&s.shape,egui::Shape::Rect(r) if r.fill==Color32::from_gray(157) && r.rect.height()==3.)).count();
            assert_eq!(bars, (window / expected) as usize);
        }
    }
}

#[test]
fn sensor_grid_covers_range_and_limits_label_count() {
    for (lo, hi) in [
        (0., 0.),
        (30., 30.),
        (11., 11.1),
        (-7., 12.),
        (0., 245.),
        (29.9, 30.1),
    ] {
        for height in [80., 200., 500.] {
            let marks = sensor_ticks(lo, hi, height, 40.);
            assert!(marks.len() >= 2 && marks.len() <= 1 + (height / 64.).floor() as usize);
            assert!(marks[0].value <= lo && marks.last().unwrap().value >= hi);
            assert!(marks.windows(2).all(|w| w[1].value - w[0].value >= 10.));
        }
    }
}

#[test]
fn flat_sensor_scales_render_at_minimum_height() {
    for (index, value, labels) in [
        (2, 34., ["30", "40"]),
        (4, 11., ["10", "20"]),
        (4, 0., ["0", "10"]),
    ] {
        let ctx = egui::Context::default();
        let mut app = App::new(
            902,
            1.,
            Preferences {
                font: 40.,
                plot_height: 200.,
                open: [false; 6],
                ..Default::default()
            },
        );
        app.prefs.open[index] = true;
        tests::add_cores(&mut app);
        app.metrics.truncate(1);
        let m = &mut app.metrics[0];
        m.descriptor.unit = GRAPHS[index].0;
        m.name = "CPU".into();
        m.visible = true;
        for x in 0..3 {
            m.series.push(x as f64, value);
        }
        app.style(&ctx);
        for frame in 0..3 {
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1800., 1000.),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| app.graphs(ui, 1000.));
                },
            );
            if frame == 2 {
                let ticks = out
                    .shapes
                    .iter()
                    .filter_map(|s| match &s.shape {
                        egui::Shape::Text(t) if t.pos.x < 75. => Some(t.galley.text()),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert!(
                    labels.iter().all(|v| ticks.contains(v)),
                    "{labels:?} missing in {ticks:?}"
                );
            }
        }
    }
}

#[test]
fn full_history_survives_wrap() {
    let mut series = RollingSeries::new(MAX_WINDOW + 2);
    for i in 0..=5000 {
        series.push(i as f64, i as f64);
    }
    assert_eq!(series.min_max(1000., 5000., 1.), Some((1000., 5000.)));
}
#[test]
fn bandwidth_priority_matches_configuration() {
    let mut app = App::new(120, 1., Preferences::default());
    tests::add_cores(&mut app);
    let rows = &mut app.metrics[..5];
    for (m, name) in rows.iter_mut().zip([
        "SSD - NVMe",
        "PCIe TX",
        "RAM traffic",
        "PCIe RX",
        "VRAM activity (proxy)",
    ]) {
        m.name = name.into();
        m.descriptor.metric_id = if name.starts_with("SSD") {
            "disk.nvme"
        } else {
            "metric"
        }
        .into();
    }
    rows.sort_by(|a, b| display_order(a).cmp(&display_order(b)));
    assert_eq!(
        rows.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
        [
            "VRAM activity (proxy)",
            "RAM traffic",
            "PCIe RX",
            "PCIe TX",
            "SSD - NVMe"
        ]
    );
}

#[test]
fn fresh_profile_only_shows_utilization_and_temperature() {
    let p = Preferences::default();
    assert_eq!(p.open, [true, false, true, false, false, false]);
    assert!(!p.ai_open);
    assert_eq!(p.panels, [false; 3]);
}

#[test]
fn export_feedback_keeps_one_row_and_path() {
    let ctx = egui::Context::default();
    let mut app = App::new(
        902,
        1.,
        Preferences {
            font: 22.,
            ..Default::default()
        },
    );
    app.style(&ctx);
    let path = "/home/david/sia/window-20261225235933.csv";
    for width in [1130., 1400., 1900.] {
        let mut heights = vec![];
        for msg in [String::new(), format!("Saved {path}"), String::new()] {
            app.export_message = msg;
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 200.),
                    )),
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        app.status(ui);
                        heights.push(ui.next_widget_position().y - ui.max_rect().top());
                    });
                },
            );
            if width == 1900. && !app.export_message.is_empty() {
                assert!(out
                    .shapes
                    .iter()
                    .any(|s| matches!(&s.shape,egui::Shape::Text(t) if t.galley.text()==path)));
            }
        }
        assert!(
            heights[0] < 42. && heights.iter().all(|h| *h == heights[0]),
            "{heights:?}"
        );
    }
}
