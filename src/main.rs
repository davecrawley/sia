mod names;
use eframe::egui;
use egui::Color32;
use egui_plot::{AxisHints, Line, Plot, PlotBounds, PlotPoints};
use sia::clock::NativeClock;
use sia::collection::{Collector, Demand};
use sia::model::{MetricDescriptor, Timestamp, Unit};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

#[derive(Default)]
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

    fn draw(&self, ui: &mut egui_plot::PlotUi, xmin: f64, scale: f64, name: &str, color: Color32) {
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
                        .color(color),
                );
            }
        }
        if !segment.is_empty() {
            ui.line(Line::new(PlotPoints::from(segment)).name(name).color(color));
        }
    }
}

struct ViewMetric {
    descriptor: MetricDescriptor,
    series: RollingSeries,
    visible: bool,
    name: String,
    color: Color32,
}

const GRAPHS: [(Unit, &str); 3] = [
    (Unit::Percent, "Utilization (%)"),
    (Unit::Celsius, "Temperatures (°C)"),
    (Unit::Hertz, "Frequencies (GHz)"),
];

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Preferences {
    open: [bool; 3],
    plot_height: f32,
    panels: [bool; 3],
    window: f64,
    font: f32,
    color: [u8; 3],
    effective: bool,
    linked: bool,
    selected: BTreeMap<String, bool>,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            open: [true, true, true],
            plot_height: 0.,
            panels: [true; 3],
            window: 120.0,
            font: 14.0,
            color: [255; 3],
            effective: false,
            linked: true,
            selected: BTreeMap::new(),
        }
    }
}

fn color(name: &str) -> Color32 {
    match name {
        "CPU" => Color32::from_rgb(244, 67, 54),
        "GPU" => Color32::from_rgb(33, 150, 243),
        "RAM" => Color32::from_rgb(76, 175, 80),
        "VRAM" => Color32::from_rgb(255, 152, 0),
        // Leave purple, cyan, yellow, pink and teal free for bandwidth and accelerators.
        _ => {
            let hash = name
                .bytes()
                .fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b.into()));
            let hue = (hash.wrapping_mul(2654435769) as f32 / u32::MAX as f32) * 0.9;
            egui::ecolor::Hsva::new(hue, 0.42, 0.82, 1.0).into()
        }
    }
}

impl ViewMetric {
    fn available(&self) -> bool {
        self.descriptor.entity_id != "gpu:nvidia:unresolved"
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
    ui.painter().galley(rect.min + egui::vec2(h, 3.), text, fg);
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
}

fn resize_by(ui: &egui::Ui, request: &mut Option<Instant>, delta: f32) {
    if !ui.input(|i| {
        i.viewport().maximized.unwrap_or(false) || i.viewport().fullscreen.unwrap_or(false)
    }) {
        let mut size = ui.ctx().screen_rect().size();
        size.y = (size.y + delta).max(160.);
        ui.ctx()
            .send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
        *request = Some(Instant::now());
    }
    ui.ctx().request_repaint();
}

const TITLE: &str = "SIA - System Information Analyzer - © David Crawley 2026";
const PRIMARY: [(&str, &str); 4] = [
    ("CPU", "cpu.utilization"),
    ("RAM", "memory.occupancy"),
    ("GPU", "gpu.utilization"),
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
            Color32::from_black_alpha(175),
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
    m.descriptor.metric_id == "cpu.frequency" || m.name.contains("Core ")
}

fn display_order(m: &ViewMetric) -> (u8, &str) {
    let name = m.name.as_str();
    let rank = match name {
        "CPU" => 0,
        "GPU" => 1,
        _ if is_core(m) => 3,
        _ => 2,
    };
    (rank, name)
}

struct App {
    keys: [PlotKey; 3],
    hidden_names: BTreeSet<String>,
    collector: Collector<NativeClock>,
    metrics: Vec<ViewMetric>,
    topology: names::Topology,
    prefs: Preferences,
    panel_heights: [f32; 3],
    draft_font: f32,
    startup_checks: VecDeque<f64>,
    font_fit: Option<u8>,
    fold_request: Option<Instant>,
    last_height: Option<f32>,
    styled: Option<(f32, [u8; 3])>,
    capacity: usize,
    origin: Option<Timestamp>,
    start: Instant,
    seconds: f64,
    sample_count: usize,
    sample_period: Duration,
    last_tick: Instant,
    collection_error: Option<String>,
}

impl App {
    fn new(capacity: usize, sample_hz: f64, prefs: Preferences) -> Self {
        let mut app = Self {
            collector: sia::native_collector(),
            metrics: Vec::new(),
            keys: Default::default(),
            hidden_names: BTreeSet::new(),
            topology: names::Topology::discover(),
            panel_heights: [0.; 3],
            draft_font: prefs.font,
            prefs,
            startup_checks: VecDeque::new(),
            font_fit: Some(2),
            fold_request: None,
            last_height: None,
            styled: None,
            capacity,
            origin: None,
            start: Instant::now(),
            seconds: 0.0,
            sample_count: 0,
            sample_period: Duration::from_secs_f64((1.0 / sample_hz).max(0.05)),
            last_tick: Instant::now(),
            collection_error: None,
        };
        app.sample();
        app
    }

    fn sample(&mut self) {
        let batch = match self.collector.collect() {
            Ok(batch) => batch,
            Err(error) => {
                self.collection_error = Some(error.to_string());
                // Break each plotted line without inventing another timestamp.
                for metric in &mut self.metrics {
                    metric.series.push(self.seconds, f64::NAN);
                }
                return;
            }
        };
        self.collection_error = None;
        let relative = self
            .origin
            .as_ref()
            .and_then(|origin| batch.observed_at.elapsed_since(origin));
        if batch.discontinuity || relative.is_none() {
            self.origin = Some(batch.observed_at.clone());
            self.seconds = 0.0;
            for metric in &mut self.metrics {
                metric.series.points.clear();
            }
        } else if let Some(relative) = relative {
            self.seconds = relative.as_secs_f64();
        }
        self.sample_count += 1;

        for descriptor in batch.descriptors {
            if let Some(metric) = self.metrics.iter_mut().find(|metric| {
                metric.descriptor.metric_id == descriptor.metric_id
                    && metric.descriptor.entity_id == descriptor.entity_id
            }) {
                metric.descriptor = descriptor;
            } else {
                let mut name = self.topology.label(&descriptor);
                if self.metrics.iter().any(|m| {
                    m.available() && m.name == name && m.descriptor.unit == descriptor.unit
                }) {
                    let base = name.clone();
                    let mut n = 2;
                    while self
                        .metrics
                        .iter()
                        .any(|m| m.name == name && m.descriptor.unit == descriptor.unit)
                    {
                        name = format!("{base} ({n})");
                        n += 1;
                    }
                }
                let default = match descriptor.metric_id.as_str() {
                    "cpu.frequency" | "gpu.clock.video" => false,
                    "sensor.temperature" => {
                        !name.contains("Core ") && !name.starts_with("NVMe SSD Sensor")
                    }
                    _ => true,
                };
                let key = format!("{}:{}", descriptor.metric_id, descriptor.entity_id);
                let visible = self.prefs.selected.get(&key).copied().unwrap_or(default);
                self.metrics.push(ViewMetric {
                    descriptor,
                    series: RollingSeries::new(self.capacity),
                    visible,
                    color: color(&name),
                    name,
                });
            }
        }
        for metric in &mut self.metrics {
            let sample = batch.samples.iter().find(|sample| {
                sample.metric_id == metric.descriptor.metric_id
                    && sample.entity_id == metric.descriptor.entity_id
            });
            let value = sample
                .and_then(|sample| sample.value.as_ref().ok())
                .and_then(|value| value.as_f64())
                .unwrap_or(f64::NAN);
            let time = sample
                .and_then(|sample| {
                    self.origin
                        .as_ref()
                        .and_then(|origin| sample.observed_at.elapsed_since(origin))
                })
                .map(|elapsed| elapsed.as_secs_f64())
                .unwrap_or(self.seconds);
            metric.series.push(time, value);
        }
    }

    fn latest(&self, id: &str) -> String {
        self.metrics
            .iter()
            .filter(|metric| metric.descriptor.metric_id == id)
            .find_map(|metric| metric.series.last_y().filter(|value| value.is_finite()))
            .map(|value| format!("{value:.0}%"))
            .unwrap_or_else(|| "—".into())
    }

    fn status_line(&self, ui: &egui::Ui) -> [String; 3] {
        let font = egui::TextStyle::Body.resolve(ui.style());
        let width = |s: &str| {
            ui.painter()
                .layout_no_wrap(s.into(), font.clone(), Color32::WHITE)
                .size()
                .x
        };
        let gap = font.size;
        let stats = format!(
            "Uptime: {}s   Samples: {}",
            self.start.elapsed().as_secs(),
            self.sample_count
        );
        let readings = PRIMARY
            .map(|(name, id)| format!("{name}: {}", self.latest(id)))
            .join("  ");
        let mut line = readings;
        let space = ui.available_width() - width(TITLE) - width(&stats) - 2. * gap;
        if width(&line) > space {
            for (title, mid) in [
                ("SIA © David Crawley 2026", stats.as_str()),
                ("SIA © David Crawley 2026", ""),
                ("SIA", ""),
            ] {
                if width(title) + width(mid) + width(&line) + 2. * gap <= ui.available_width() {
                    return [title.into(), mid.into(), line];
                }
            }
            if width(&line) > ui.available_width() {
                line = line.replace(": ", ":").replace("  ", " ");
            }
            return [String::new(), String::new(), line];
        }
        for m in &self.metrics {
            if m.available()
                && m.descriptor.unit == Unit::Percent
                && !PRIMARY.iter().any(|(_, id)| *id == m.descriptor.metric_id)
            {
                if let Some(value) = m.series.last_y().filter(|v| v.is_finite()) {
                    let next = format!("{line}  {}: {value:.0}%", m.name);
                    if width(&next) <= space {
                        line = next;
                    }
                }
            }
        }
        [TITLE.into(), stats, line]
    }

    fn header(&self, ui: &mut egui::Ui) {
        let parts = self.status_line(ui);
        let font = egui::TextStyle::Body.resolve(ui.style());
        let labels = parts.map(|s| {
            ui.painter()
                .layout_no_wrap(s, font.clone(), ui.visuals().text_color())
        });
        let total: f32 = labels.iter().map(|g| g.size().x).sum();
        let gap = (ui.available_width() - total).max(0.) / 2.;
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(
                ui.available_width(),
                ui.text_style_height(&egui::TextStyle::Body),
            ),
            egui::Sense::hover(),
        );
        let mut pos = rect.min;
        for g in labels {
            let w = g.size().x;
            ui.painter().galley(pos, g, ui.visuals().text_color());
            pos.x += w + gap;
        }
    }

    fn graphs(&mut self, ui: &mut egui::Ui, viewport: f32) {
        let size = ui.ctx().screen_rect().size();
        let count = self.prefs.open.iter().filter(|v| **v).count();
        // Only a manual resize redistributes vertical space. After a fold,
        // wait for the window manager to supply the new baseline.
        if self.prefs.plot_height <= 0. {
            self.prefs.plot_height = ((viewport * 0.72 - 4. * self.prefs.font) / 3.)
                .max(110.)
                .round();
        } else if let Some(last) = self.last_height {
            if size.y != last {
                let from_fold = self
                    .fold_request
                    .take()
                    .is_some_and(|t| t.elapsed() < Duration::from_secs(1));
                if !from_fold && self.startup_checks.is_empty() && count > 0 {
                    self.prefs.plot_height =
                        (self.prefs.plot_height + (size.y - last) / count as f32).max(110.);
                }
            }
        }
        self.last_height = Some(size.y);
        let height = self.prefs.plot_height.max(self.prefs.font * 5.);
        let mut seen = BTreeSet::new();
        let xmax = self.seconds.max(self.prefs.window);
        let xmin = xmax - self.prefs.window;
        for (i, (unit, title)) in GRAPHS.iter().copied().enumerate() {
            let share = self.prefs.open[2] && unit == Unit::Celsius;
            let expanded = &mut self.prefs.open[i];
            let lines = || {
                self.metrics
                    .iter()
                    .filter(|m| m.available() && m.visible && m.descriptor.unit == unit)
            };
            if section_header(ui, title, *expanded) {
                *expanded = !*expanded;
                let step = height + ui.spacing().item_spacing.y;
                resize_by(
                    ui,
                    &mut self.fold_request,
                    if *expanded { step } else { -step },
                );
            }
            if !*expanded {
                continue;
            }
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            if unit == Unit::Percent {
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
                let pad = ((high - low) * 0.1).max(if unit == Unit::Celsius { 2. } else { 0.05 });
                low -= pad;
                if unit == Unit::Hertz {
                    low = low.max(0.);
                }
                high += pad;
            }
            let font = self.prefs.font;
            let mut plot = Plot::new(title)
                .allow_scroll(false)
                .height(height)
                .custom_x_axes(vec![AxisHints::new_x()
                    .min_thickness(font * 1.6)
                    .label_spacing(60.0..=61.0)])
                .custom_y_axes(vec![AxisHints::new_y()
                    .min_thickness(font * 1.65)
                    .label_spacing(font * 1.5..=font * 1.5 + 1.)]);
            if unit == Unit::Percent {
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
            if self.prefs.linked {
                plot = plot.link_axis(egui::Id::new("time"), true, false);
            }
            let mut entries = lines().collect::<Vec<_>>();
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
            entries.retain(|m| seen.insert(m.name.as_str()));
            let key = &mut self.keys[i];
            let response = plot.show(ui, |p| {
                p.set_plot_bounds(PlotBounds::from_min_max([xmin, low], [xmax, high]));
                for m in lines() {
                    if !self.hidden_names.contains(&m.name) {
                        m.series
                            .draw(p, xmin, m.scale(self.prefs.effective), &m.name, m.color);
                    }
                }
            });
            key.show(
                ui,
                *response.transform.frame(),
                i,
                &entries,
                &mut self.hidden_names,
            );
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        self.panel(ui, 0, "Display", |app, ui| {
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::Slider::new(&mut app.prefs.window, 30.0..=900.0).text("Window (s)"));
                ui.checkbox(&mut app.prefs.linked, "Link time axes");
                ui.add(egui::Slider::new(&mut app.draft_font, 10.0..=40.0).text("Font size"));
                if !ui.input(|i| i.pointer.primary_down()) {
                    app.prefs.font = app.draft_font;
                }
                ui.label("Text color");
                ui.color_edit_button_srgb(&mut app.prefs.color);
            });
        });
        ui.separator();
        let mut cores = BTreeMap::new();
        for (i, m) in self.metrics.iter().enumerate() {
            if is_core(m) {
                let row = cores.entry(m.name.clone()).or_insert([None, None]);
                row[usize::from(m.descriptor.unit == Unit::Hertz)] = Some(i);
            }
        }
        let sensors_clicked = section_header(ui, "Sensors", self.prefs.panels[1]);
        self.panel_body(ui, 1, "Sensors", sensors_clicked, |app, ui| {
            for (unit, title) in GRAPHS {
                ui.horizontal_wrapped(|ui| {
                    ui.label(title);
                    let mut sensors: Vec<_> = app
                        .metrics
                        .iter_mut()
                        .filter(|m| m.available() && m.descriptor.unit == unit && !is_core(m))
                        .collect();
                    sensors.sort_by(|a, b| display_order(a).cmp(&display_order(b)));
                    for m in sensors {
                        dot(ui, m.color);
                        ui.checkbox(&mut m.visible, &m.name)
                            .on_hover_text(&m.descriptor.display_name);
                    }
                    if unit == Unit::Hertz {
                        ui.checkbox(&mut app.prefs.effective, "Effective VRAM clock (×2)");
                    }
                });
            }
        });
        if cores.is_empty() {
            return;
        }
        let top = ui.cursor().top();
        let cores_clicked = section_header(ui, "CPU cores", self.prefs.panels[2]);
        if sensors_clicked {
            ui.scroll_to_rect(
                egui::Rect::from_min_max(egui::pos2(ui.min_rect().left(), top), ui.cursor().min),
                None,
            );
        }
        self.panel_body(ui, 2, "CPU cores", cores_clicked, |app, ui| {
            if cores_clicked {
                ui.scroll_to_rect(
                    egui::Rect::from_min_size(ui.cursor().min, egui::vec2(1., app.prefs.font * 4.)),
                    None,
                );
            }
            ui.horizontal_wrapped(|ui| {
                for (col, label) in ["Temperatures", "Frequencies"].iter().enumerate() {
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
            let rows = cores.into_iter().collect::<Vec<_>>();
            let per_column = rows.len().div_ceil(cols);
            ui.columns(cols, |columns| {
                for (i, chunk) in rows.chunks(per_column).enumerate() {
                    egui::Grid::new(("cores", i))
                        .striped(true)
                        .show(&mut columns[i], |ui| {
                            ui.label("");
                            ui.label("Core");
                            ui.label("Temp (°C)");
                            ui.label("Clock (GHz)");
                            ui.end_row();
                            for (name, indices) in chunk {
                                dot(ui, color(name));
                                ui.label(name);
                                for index in indices {
                                    if let Some(index) = index {
                                        let m = &mut app.metrics[*index];
                                        ui.checkbox(&mut m.visible, "").on_hover_text(format!(
                                            "{} · {}",
                                            m.descriptor.display_name, m.descriptor.entity_id
                                        ));
                                    } else {
                                        ui.label("—");
                                    }
                                }
                                ui.end_row();
                            }
                        });
                }
            });
        });
    }

    fn panel(
        &mut self,
        ui: &mut egui::Ui,
        index: usize,
        title: &str,
        body: impl FnOnce(&mut Self, &mut egui::Ui),
    ) {
        let clicked = section_header(ui, title, self.prefs.panels[index]);
        self.panel_body(ui, index, title, clicked, body);
    }

    fn panel_body(
        &mut self,
        ui: &mut egui::Ui,
        index: usize,
        title: &str,
        clicked: bool,
        body: impl FnOnce(&mut Self, &mut egui::Ui),
    ) {
        if clicked {
            self.prefs.panels[index] = !self.prefs.panels[index];
        }
        let open = self.prefs.panels[index];
        if open {
            let start = ui.cursor().top();
            ui.push_id(title, |ui| body(self, ui));
            self.panel_heights[index] = ui.cursor().top() - start;
        }
        if clicked {
            let h = self.panel_heights[index];
            resize_by(ui, &mut self.fold_request, if open { h } else { -h });
        }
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
            let [_, temperatures, frequencies] = self.prefs.open;
            self.collector.set_demand(Demand {
                utilization: true, // The status bar also consumes these readings.
                temperatures,
                frequencies,
            });
            self.last_tick = Instant::now();
            self.sample();
        }
        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            self.header(ui);
            if let Some(error) = &self.collection_error {
                ui.label(error);
            }
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            let viewport = ui.available_height();
            let scroll = egui::ScrollArea::vertical()
                .auto_shrink([false; 2])
                .show(ui, |ui| {
                    self.graphs(ui, viewport);
                    ui.separator();
                    self.settings(ui);
                });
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

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1230.0, 1130.0])
            .with_min_inner_size([950.0, 160.0])
            .with_title(TITLE),
        ..Default::default()
    };
    eframe::run_native(
        "SIA - System Information Analyzer",
        options,
        Box::new(|cc| {
            Ok(Box::new(App::new(
                902,
                1.0,
                cc.storage
                    .and_then(|s| eframe::get_value(s, "display"))
                    .unwrap_or_default(),
            )))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_ignores_old_points_and_missing_samples() {
        let mut history = RollingSeries::new(4);
        for (i, y) in [9., 12., 13., f64::NAN, 15.].into_iter().enumerate() {
            history.push(i as f64, y);
        }
        assert_eq!(history.min_max(2., 4., 2.), Some((26., 30.)));
        assert_eq!(history.min_max(3., 3., 1.), None);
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
            app.draft_font = font;
            for mask in 0..8 {
                app.prefs.open = [mask & 1 != 0, mask & 2 != 0, mask & 4 != 0];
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
    let mut frame = |height: f32, press: Option<bool>| {
        let pos = egui::pos2(24., 20.);
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200., height),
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
        let output = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| app.graphs(ui, height));
        });
        let requested = output.viewport_output[&egui::ViewportId::ROOT]
            .commands
            .iter()
            .find_map(|cmd| match cmd {
                egui::ViewportCommand::InnerSize(s) => Some(s.y),
                _ => None,
            });
        (app.prefs.plot_height, requested)
    };
    let initial = frame(1100., None).0;
    frame(1100., Some(true));
    let folded = frame(1100., Some(false)).1.unwrap();
    assert_eq!(folded, 1100. - initial - ctx.style().spacing.item_spacing.y);
    frame(1100., None);
    assert_eq!(frame(folded, None).0, initial);
    frame(folded, Some(true));
    assert_eq!(frame(folded, Some(false)).1, Some(1100.));
    assert_eq!(frame(1100., None).0, initial);
    assert_eq!(frame(1160., None).0, initial + 20.);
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
            open: [true, false, false],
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
fn sensor_panel_requests_its_measured_height() {
    let ctx = egui::Context::default();
    let mut app = App::new(902, 1., Preferences::default());
    let mut frame = |height, press: Option<bool>| {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200., height),
            )),
            ..Default::default()
        };
        if let Some(pressed) = press {
            let pos = egui::pos2(24., 20.);
            input.events.push(egui::Event::PointerMoved(pos));
            input.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            });
        }
        let out = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                app.panel(ui, 1, "Sensors", |_, ui| {
                    ui.allocate_space(egui::vec2(300., 90.));
                })
            });
        });
        out.viewport_output[&egui::ViewportId::ROOT]
            .commands
            .iter()
            .find_map(|cmd| match cmd {
                egui::ViewportCommand::InnerSize(s) => Some(s.y),
                _ => None,
            })
    };
    frame(900., None);
    frame(900., Some(true));
    let folded = frame(900., Some(false)).unwrap();
    assert_eq!(folded, 810. - ctx.style().spacing.item_spacing.y);
    frame(folded, Some(true));
    assert_eq!(frame(folded, Some(false)), Some(900.));
}

#[test]
fn status_line_preserves_primary_readings_at_large_font() {
    let ctx = egui::Context::default();
    let app = App::new(
        902,
        1.,
        Preferences {
            font: 22.,
            ..Default::default()
        },
    );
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
                    assert!(line.contains("2026") && line.contains("Samples:"));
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
            egui::CentralPanel::default().show(ctx, |ui| app.settings(ui));
        });
        let mut labels = Vec::new();
        let mut core = None;
        let mut sensors = None;
        for item in out.shapes {
            if let egui::Shape::Text(t) = item.shape {
                match t.galley.text() {
                    "CPU cores" => core = Some(t.pos),
                    "Sensors" => sensors = Some(t.pos),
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
