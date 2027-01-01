// Viewer-side inspection. Pausing freezes the displayed samples while acquisition continues.
use super::*;
use egui_plot::PlotTransform;
pub struct Snapshot {
    metrics: Vec<ViewMetric>,
    ai: ai::Panel,
    summary: Summary,
    diagnostics: [RollingSeries; 4],
    warnings: VecDeque<(f64, u8)>,
    seconds: f64,
}
pub fn suffix(unit: Unit) -> &'static str {
    match unit {
        Unit::Celsius => " °C",
        Unit::Watts => " W",
        Unit::Hertz => " GHz",
        Unit::Percent | Unit::Bandwidth | Unit::Pressure => "%",
        _ => "",
    }
}
pub fn nearest(s: &RollingSeries, x: f64) -> Option<f64> {
    let i = s.points.partition_point(|p| p[0] < x);
    let p = s
        .points
        .range(i.saturating_sub(1)..(i + 1).min(s.points.len()))
        .min_by(|a, b| (a[0] - x).abs().total_cmp(&(b[0] - x).abs()))?;
    ((p[0] - x).abs() <= 0.55 && p[1].is_finite()).then_some(p[1])
}
fn reason(flags: u8, name: &str) -> Option<&'static str> {
    alerts::why(flags, name)
}
pub fn reason_at(w: &VecDeque<(f64, u8)>, x: f64, name: &str) -> Option<&'static str> {
    let i = w.partition_point(|p| p.0 < x - 0.55);
    w.get(i)
        .filter(|p| p.0 <= x + 0.55)
        .and_then(|p| reason(p.1, name))
}
pub fn highlight(
    p: &mut egui_plot::PlotUi,
    m: &ViewMetric,
    w: &VecDeque<(f64, u8)>,
    xmin: f64,
    width: f32,
    effective: bool,
) {
    if alerts::why(255, &m.name).is_none() {
        return;
    }
    let points = &m.series.points;
    let mut segments = Vec::new();
    let mut last = None;
    for i in points.partition_point(|v| v[0] < xmin).max(1)..points.len() {
        let [t, y] = points[i];
        let a = points[i - 1];
        let flag = reason_at(w, t, &m.name)
            .filter(|_| y.is_finite() && a[1].is_finite() && t - a[0] < 1.6);
        if flag != last && !segments.is_empty() {
            glow(p, std::mem::take(&mut segments), width, last);
        }
        if flag.is_some() {
            if segments.is_empty() {
                segments.push([a[0], a[1] * m.scale(effective)]);
            }
            segments.push([t, y * m.scale(effective)]);
        }
        last = flag;
    }
    if !segments.is_empty() {
        glow(p, segments, width, last);
    }
}
fn glow(p: &mut egui_plot::PlotUi, points: Vec<[f64; 2]>, width: f32, reason: Option<&str>) {
    p.line(
        Line::new(PlotPoints::from(points))
            .width(width + 9.)
            .color(alerts::tint(reason)),
    );
}
// Lay out labels from the top down, then push back from the bottom when
// several traces share a value near the lower edge of the plot.
fn stack(ys: &mut [f32], top: f32, bottom: f32, row: f32) {
    let mut next = top;
    for y in ys.iter_mut() {
        *y = y.max(next);
        next = *y + row;
    }
    next = bottom;
    for y in ys.iter_mut().rev() {
        next -= row;
        *y = y.min(next);
        next = *y;
    }
}

impl App {
    // Defer all overlays until every plot has its final transform. This lets a
    // pointer on the last graph update the first graph in the very same frame.
    // Transform the pointer once into elapsed time, then map it through each linked plot.
    pub fn cursor(&self, ui: &egui::Ui, plots: &[(usize, PlotTransform, f32)]) {
        let Some(pos) = ui.ctx().pointer_hover_pos() else {
            return;
        };
        let Some((hover, tr, _)) = plots
            .iter()
            .find(|(_, tr, _)| tr.frame().intersect(ui.clip_rect()).contains(pos))
        else {
            return;
        };
        let x = tr.value_from_position(pos).x;
        let mut first = true;
        for (index, tr, heading_end) in plots {
            if !self.prefs.linked && index != hover {
                continue;
            }
            let frame = tr.frame().intersect(ui.clip_rect());
            if !frame.is_positive() {
                continue;
            }
            let mut labels = Vec::new();
            if let Some(&(unit, _)) = GRAPHS.get(*index) {
                for m in self.metrics.iter().filter(|m| {
                    m.visible
                        && m.available()
                        && m.descriptor.unit == unit
                        && !self.hidden_names.contains(&m.name)
                }) {
                    if let Some(y) = nearest(&m.series, x) {
                        let y = y * m.scale(self.prefs.effective);
                        let mut text = format!(
                            "{} {y:.1}{}",
                            m.name,
                            if m.descriptor.metric_id.starts_with("rate.") {
                                " MB/s"
                            } else {
                                suffix(unit)
                            }
                        );
                        if matches!(unit, Unit::Percent | Unit::Hertz) {
                            if let Some(why) = reason_at(&self.warnings, x, &m.name) {
                                text += &format!(" · {why}");
                            }
                        }
                        labels.push((y, text, m.color));
                    }
                }
            } else {
                for (i, name) in ["Input", "Output"].iter().enumerate() {
                    if self.prefs.ai_lines[i] {
                        if let Some(y) = nearest(&self.ai.history[i], x) {
                            labels.push((y, format!("{name} {y:.1} tok/s"), ai::COLORS[i]));
                        }
                    }
                }
            }
            // Only add absolute rates on the hovered panel to keep linked labels compact.
            if index == hover {
                let top = tr.value_from_position(frame.left_top()).y;
                let rate = |i: usize| nearest(&self.diagnostics[i], x);
                let caption = match *index {
                    1 => rate(0)
                        .zip(rate(1))
                        .map(|(r, w)| format!("Disk R {r:.1} W {w:.1} MB/s")),
                    3 => rate(2).map(|v| format!("Major faults {v:.0}/s")),
                    i if i == GRAPHS.len() => {
                        rate(3).map(|v| format!("llama major faults {v:.0}/s"))
                    }
                    _ => None,
                };
                if let Some(text) = caption {
                    labels.push((top, text, Color32::WHITE));
                }
            }
            paint_labels(ui, tr, frame, x, first.then_some(*heading_end), labels);
            first = false;
        }
    }
}

fn paint_labels(
    ui: &egui::Ui,
    tr: &PlotTransform,
    frame: egui::Rect,
    x: f64,
    heading_end: Option<f32>,
    mut labels: Vec<(f64, String, Color32)>,
) {
    let paint = ui.painter().with_clip_rect(frame);
    let at = tr.position_from_point_x(x);
    let white = Color32::WHITE;
    let stroke = egui::Stroke::new(1.0_f32, white);
    paint.vline(at, frame.y_range(), stroke);
    let font = egui::TextStyle::Body.resolve(ui.style());
    let row = ui.text_style_height(&egui::TextStyle::Body) + 3.;
    let right = at < frame.center().x;
    let mut top = frame.top() + 2.;
    let bg = Color32::from_black_alpha(225);
    if let Some(end) = heading_end {
        let text = format!("{x:.1}s");
        let galley = paint.layout_no_wrap(text, font.clone(), white);
        let left = if right {
            at + 7.
        } else {
            at - 7. - galley.size().x
        };
        // Keep the time clear of the actual heading, including sensor warnings.
        let left = left.max(end + 8.).min(frame.right() - galley.size().x - 3.);
        let r = egui::Rect::from_min_size(egui::pos2(left, top), galley.size());
        paint.rect_filled(r.expand(2.), 2., bg);
        // The dashboard embeds one font weight. A second offset pass gives
        // the time the same emphasis as the graph headings.
        paint.galley(r.min, galley.clone(), white);
        paint.galley(r.min + egui::vec2(0.8, 0.), galley, white);
        paint.hline(r.x_range(), r.bottom(), stroke);
        top += row + 2.;
    }
    // Sort in screen order. Extra CPU cores flow into adjacent columns.
    labels.sort_by(|a, b| b.0.total_cmp(&a.0));
    let rows = ((frame.bottom() - top) / row) as usize;
    if rows == 0 {
        return;
    }
    let mut edge = at + if right { 6. } else { -6. };
    for group in labels.chunks(rows) {
        let mut ys: Vec<_> = group
            .iter()
            .map(|(y, _, _)| tr.position_from_point_y(*y) - row / 2.)
            .collect();
        stack(&mut ys, top, frame.bottom(), row);
        let mut width = 0.0_f32;
        for ((_, text, color), y) in group.iter().zip(ys) {
            let g = paint.layout_no_wrap(text.clone(), font.clone(), white);
            let w = g.size().x + 14.;
            width = width.max(w);
            let left = if right { edge } else { edge - w };
            let rect = egui::Rect::from_min_size(egui::pos2(left, y), egui::vec2(w, row - 1.));
            paint.rect_filled(rect, 2., bg);
            paint.rect_filled(
                egui::Rect::from_min_size(rect.min + egui::vec2(2., 2.), egui::vec2(4., row - 5.)),
                1.,
                *color,
            );
            paint.galley(rect.min + egui::vec2(9., 1.), g, white);
        }
        edge += if right { width + 4. } else { -width - 4. };
    }
}

#[test]
fn labels_separate_and_stay_inside_plot() {
    let mut ys = [-5., 44., 91., 91.];
    stack(&mut ys, 5., 100., 15.);
    assert_eq!(ys, [5., 44., 70., 85.]);
}
impl App {
    pub fn pause(&mut self) {
        if self.paused.take().is_none() {
            self.paused = Some(Snapshot {
                metrics: self.metrics.clone(),
                ai: self.ai.clone(),
                summary: self.monitor.clone(),
                diagnostics: self.diagnostics.clone(),
                warnings: self.warnings.clone(),
                seconds: self.seconds,
            });
        }
    }
    pub fn swap_snapshot(&mut self) {
        use std::mem::swap;
        if let Some(s) = &mut self.paused {
            for (a, b) in self.metrics.iter().zip(&mut s.metrics) {
                if a.descriptor == b.descriptor {
                    b.visible = a.visible;
                }
            }
            swap(&mut s.metrics, &mut self.metrics);
            swap(&mut s.ai, &mut self.ai);
            swap(&mut s.summary, &mut self.monitor);
            swap(&mut s.diagnostics, &mut self.diagnostics);
            swap(&mut s.warnings, &mut self.warnings);
            swap(&mut s.seconds, &mut self.seconds);
        }
    }
    fn window_csv(&self) -> String {
        use std::fmt::Write;
        let (metrics, ai, end) = self
            .paused
            .as_ref()
            .map_or((&self.metrics, &self.ai, self.seconds), |s| {
                (&s.metrics, &s.ai, s.seconds)
            });
        let start = (end - self.prefs.window).max(0.);
        let mut cols = Vec::new();
        for i in DISPLAY_ORDER {
            if !self.prefs.open[i] {
                continue;
            }
            let (u, title) = GRAPHS[i];
            let mut lines = metrics
                .iter()
                .filter(|m| {
                    m.visible
                        && m.available()
                        && m.descriptor.unit == u
                        && !self.hidden_names.contains(&m.name)
                })
                .collect::<Vec<_>>();
            lines.sort_by_key(|m| display_order(m));
            for m in lines {
                cols.push((
                    format!(
                        "{} {}",
                        if m.descriptor.metric_id.starts_with("rate.") {
                            "Bandwidth (MB/s)"
                        } else {
                            title
                        },
                        m.name
                    ),
                    &m.series,
                    m.scale(self.prefs.effective),
                ));
            }
        }
        if self.prefs.ai_open {
            for (i, name) in ["Input tok/s", "Output tok/s"].iter().enumerate() {
                if self.prefs.ai_lines[i] {
                    cols.push((name.to_string(), &ai.history[i], 1.));
                }
            }
        }
        // Absolute rates have different units from the percentage traces.
        let extra = self
            .paused
            .as_ref()
            .map_or(&self.diagnostics, |s| &s.diagnostics);
        for ((name, open), series) in [
            ("Disk read MB/s", self.prefs.open[1]),
            ("Disk write MB/s", self.prefs.open[1]),
            ("Major faults/s", self.prefs.open[3]),
            ("llama-server major faults/s", self.prefs.ai_open),
        ]
        .into_iter()
        .zip(extra)
        {
            if open && series.points.back().is_some_and(|v| v[0] >= start) {
                cols.push((name.to_owned(), series, 1.));
            }
        }
        let mut out = "Elapsed s".to_owned();
        let mut times = BTreeSet::new();
        for (name, s, _) in &cols {
            let _ = write!(out, ",\"{}\"", name.replace('"', "\"\""));
            for &[t, _] in &s.points {
                if t >= start && t <= end {
                    times.insert((t * 1e6).round() as u64);
                }
            }
        }
        out.push('\n');
        for us in times {
            let t = us as f64 / 1e6;
            let _ = write!(out, "{t:.6}");
            for (_, s, k) in &cols {
                out.push(',');
                let i = s.points.partition_point(|v| v[0] < t - 0.00000051);
                if let Some(v) = s
                    .points
                    .get(i)
                    .filter(|v| (v[0] - t).abs() < 0.00000051 && v[1].is_finite())
                {
                    let _ = write!(out, "{}", v[1] * k);
                }
            }
            out.push('\n');
        }
        out
    }
    // Use the displayed interval and leave gaps empty when a sensor has no observation.
    pub fn export(&self) -> String {
        let text = self.window_csv();
        #[cfg(target_arch = "wasm32")]
        {
            browser::siaExport(&text)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            use std::{io::Write, os::unix::fs::OpenOptionsExt};
            let Some(mut path) = record::default_path() else {
                return "HOME unavailable".into();
            };
            // Use the viewer's local clock and never overwrite an earlier export.
            let now = unsafe { libc::time(std::ptr::null_mut()) };
            // SAFETY: localtime_r writes to caller-owned storage on success.
            let mut local = std::mem::MaybeUninit::uninit();
            let stamp = unsafe {
                if libc::localtime_r(&now, local.as_mut_ptr()).is_null() {
                    return "Local time unavailable".into();
                }
                let t = local.assume_init();
                format!(
                    "{:04}{:02}{:02}{:02}{:02}{:02}",
                    t.tm_year + 1900,
                    t.tm_mon + 1,
                    t.tm_mday,
                    t.tm_hour,
                    t.tm_min,
                    t.tm_sec
                )
            };
            let result = std::fs::create_dir_all(path.parent().unwrap()).and_then(|_| {
                for i in 0..1000 {
                    let suffix = if i == 0 {
                        String::new()
                    } else {
                        format!("-{i}")
                    };
                    path.set_file_name(format!("window-{stamp}{suffix}.csv"));
                    match std::fs::OpenOptions::new()
                        .create_new(true)
                        .mode(0o600)
                        .write(true)
                        .open(&path)
                    {
                        Ok(mut f) => return f.write_all(text.as_bytes()),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                        Err(e) => return Err(e),
                    }
                }
                Err(std::io::ErrorKind::AlreadyExists.into())
            });
            match result {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => format!("Export failed: {e}"),
            }
        }
    }
}
#[test]
fn pause_preserves_window_and_gaps() {
    let mut app = App::new(120, 1., Preferences::default());
    app.prefs.ai_open = true;
    app.prefs.open = [false; 6];
    app.prefs.ai_lines = [true, false];
    app.ai.history[0] = RollingSeries::new(120);
    app.ai.history[0].push(10., 15.);
    app.ai.history[0].push(11., f64::NAN);
    app.seconds = 11.;
    app.pause();
    app.ai.history[0].push(12., 60.);
    app.seconds = 12.;
    assert_eq!(
        app.window_csv(),
        "Elapsed s,\"Input tok/s\"\n10.000000,15\n11.000000,\n"
    );
    app.swap_snapshot();
    assert_eq!(app.seconds, 11.);
    app.swap_snapshot();
    app.pause();
    assert!(app.window_csv().ends_with("12.000000,60\n"));
    assert!(nearest(&app.ai.history[0], 11.).is_none());
}
#[test]
fn warnings_are_specific_to_interval_and_resource() {
    let w = VecDeque::from([(6., 2), (8., 1), (9., 8)]);
    assert_eq!(reason_at(&w, 6.1, "CPU"), None);
    assert_eq!(reason_at(&w, 6.1, "GPU"), Some("GPU power limit"));
    assert_eq!(reason_at(&w, 7., "GPU"), None);
    assert_eq!(reason_at(&w, 8., "CPU"), Some("CPU thermal limit"));
    assert_eq!(reason_at(&w, 9., "CPU"), Some("Undervoltage"));
}

#[test]
fn absolute_rates_follow_pause_and_open_panels() {
    let mut app = App::new(120, 1., Preferences::default());
    app.prefs.open = [false, true, false, true, false, false];
    app.prefs.ai_open = true;
    app.prefs.ai_lines = [false; 2];
    // App::new can seed live disk and pressure series at t=0. Only
    // include the four deterministic diagnostic streams in this fixture.
    app.metrics.clear();
    app.seconds = 10.;
    for (s, v) in app.diagnostics.iter_mut().zip([1500., 4., 7000., 6518.]) {
        s.push(10., v);
    }
    app.pause();
    app.diagnostics[3].push(11., 0.);
    app.seconds = 11.;
    let csv = app.window_csv();
    assert!(csv.contains("Disk read MB/s"));
    assert_eq!(csv.lines().skip(1).collect::<Vec<_>>(), ["10.000000,1500,4,7000,6518"], "{csv:?}");
    app.prefs.open[1] = false;
    assert!(!app.window_csv().contains("Disk read"));
}
