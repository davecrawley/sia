// Shared data contract between the host and viewers. Keep both ends in sync when changing fields.
// The same subscription and snapshot model drives both renderers.
use super::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Interest {
    pub open: [bool; 6],
    pub ai: bool,
    pub diagnostics: [bool; 2],
    pub selected: BTreeMap<String, bool>,
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Channel {
    pub descriptor: MetricDescriptor,
    pub name: String,
    pub default_on: bool,
}
pub type Schema = Vec<Channel>;
#[derive(Serialize, Deserialize)]
pub struct Sample {
    pub seconds: f64,
    pub values: Vec<(f64, f64)>,
    pub summary: Summary,
    pub ai: Option<(f64, ai::Reading)>,
    pub error: Option<String>,
}
pub struct Frame {
    pub schema: Arc<Schema>,
    pub data: Sample,
}

impl App {
    pub fn interest(&self) -> Interest {
        let mut selected = self.prefs.selected.clone();
        for m in &self.metrics {
            selected.insert(m.key(), m.visible && !self.hidden_names.contains(&m.name));
        }
        Interest {
            open: self.prefs.open,
            ai: self.prefs.ai_open,
            diagnostics: self.prefs.diagnostics,
            selected,
        }
    }
    pub fn ingest(&mut self, frame: &Frame) {
        let sample = &frame.data;
        if frame.schema.len() != sample.values.len() {
            return;
        }
        if self.seconds > sample.seconds {
            self.metrics.clear();
            self.ai = Default::default();
        }
        if self.metrics.len() != frame.schema.len()
            || self
                .metrics
                .iter()
                .zip(frame.schema.iter())
                .any(|(m, c)| m.descriptor != c.descriptor || m.name != c.name)
        {
            let mut old: BTreeMap<_, _> = std::mem::take(&mut self.metrics)
                .into_iter()
                .map(|m| (m.key(), m))
                .collect();
            self.metrics = frame
                .schema
                .iter()
                .map(|c| {
                    let d = &c.descriptor;
                    let key = format!("{}:{}", d.metric_id, d.entity_id);
                    let mut metric = old.remove(&key).unwrap_or_else(|| ViewMetric {
                        descriptor: d.clone(),
                        series: RollingSeries::new(self.capacity),
                        visible: self
                            .prefs
                            .selected
                            .get(&key)
                            .copied()
                            .unwrap_or(c.default_on),
                        color: color(&c.name),
                        name: c.name.clone(),
                    });
                    metric.descriptor = d.clone();
                    metric.name.clone_from(&c.name);
                    metric.color = color(&c.name);
                    metric
                })
                .collect();
        }
        self.collection_error.clone_from(&sample.error);
        self.monitor = sample.summary.clone();
        if self.seconds > sample.seconds {
            self.warnings.clear();
            for s in &mut self.diagnostics {
                s.points.clear();
            }
        }
        for (series, value) in self.diagnostics.iter_mut().zip(self.monitor.rates) {
            if let Some(v) = value {
                series.push(sample.seconds, v);
            }
        }
        let flags = self.monitor.limits
            | if self.monitor.warning { 32 } else { 0 }
            | if self.monitor.status & 8 != 0 { 1 } else { 0 }
            | if self.monitor.status & 1 != 0 { 8 } else { 0 }
            | if self.monitor.status & 6 != 0 { 16 } else { 0 };
        if flags != 0 {
            self.warnings.push_back((sample.seconds, flags));
        }
        while self
            .warnings
            .front()
            .is_some_and(|(t, _)| sample.seconds - *t > MAX_WINDOW as f64 + 2.)
        {
            self.warnings.pop_front();
        }

        for (m, &(t, y)) in self.metrics.iter_mut().zip(&sample.values) {
            if sample.seconds - self.seconds > 2.5 {
                m.series.push(t - 0.01, f64::NAN);
            }
            m.series.push(t, y);
        }
        self.seconds = sample.seconds;
        if self.prefs.ai_open {
            if let Some((t, r)) = &sample.ai {
                if self.ai.append(self.capacity, *t, r.clone()) {
                    self.font_fit = Some(1);
                }
            }
        }
    }
}
