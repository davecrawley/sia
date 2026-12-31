#[path = "npu.rs"]
mod npu;
// Translate viewer demand into sensor reads and assemble the current snapshot.
use super::*;
use sia::{
    clock::NativeClock,
    collection::{Collector, Demand},
    model::Timestamp,
};
// Source owns only the current value and sensor metadata, never a plot or history.
pub struct Sensor {
    pub descriptor: MetricDescriptor,
    pub name: String,
    pub visible: bool,
    default_on: bool,
    key: String,
    point: (f64, f64),
}
impl Sensor {
    fn new(descriptor: MetricDescriptor, name: String, default_on: bool) -> Self {
        let key = format!("{}:{}", descriptor.metric_id, descriptor.entity_id);
        Self {
            descriptor,
            name,
            default_on,
            visible: default_on,
            key,
            point: (0., f64::NAN),
        }
    }
    fn requested(&self, clients: &[Interest]) -> bool {
        let idx = GRAPHS
            .iter()
            .position(|(unit, _)| *unit == self.descriptor.unit);
        clients.iter().any(|c| {
            idx.is_none_or(|i| i == 0 || c.open[i])
                && c.selected
                    .get(&self.key)
                    .copied()
                    .unwrap_or(self.default_on)
        })
    }
}
pub struct Source {
    npu: npu::Npu,
    schema: std::sync::Arc<Schema>,
    collector: Collector<NativeClock>,
    monitor: monitor::Monitor,
    topology: names::Topology,
    origin: Option<Timestamp>,
    seconds: f64,
    metrics: Vec<Sensor>,
    prefs: Preferences,
    collection_error: Option<String>,
    limits: limits::Limits,
    ai: ai::Feed,
}
impl Default for Source {
    fn default() -> Self {
        Self {
            schema: Default::default(),
            collector: sia::native_collector(),
            npu: Default::default(),
            monitor: Default::default(),
            topology: names::Topology::discover(),
            origin: None,
            seconds: 0.,
            metrics: vec![],
            prefs: Default::default(),
            collection_error: None,
            limits: Default::default(),
            ai: Default::default(),
        }
    }
}
impl Source {
    fn sample(&mut self) {
        let [_, _, temperatures, _, _, frequencies] = self.prefs.open;
        self.collector.set_demand(Demand {
            utilization: true,
            bandwidth: self.prefs.open[1],
            power: self.prefs.open[4],
            skip_gpu: self
                .metrics
                .iter()
                .filter(|m| !m.visible)
                .fold(0, |mask, m| {
                    mask | sia::providers::gpu_mask(&m.descriptor.metric_id)
                }),
            temperatures,
            frequencies,
        });
        self.collector.skip(
            self.metrics
                .iter()
                .filter(|m| (!m.visible) && m.descriptor.unit != Unit::Percent)
                .map(|m| m.key.clone())
                .collect(),
        );
        let batch = match self.collector.collect() {
            Ok(batch) => batch,
            Err(error) => {
                self.collection_error = Some(error.to_string());
                // Break each plotted line without inventing another timestamp.
                for metric in &mut self.metrics {
                    metric.point = (self.seconds, f64::NAN);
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
                metric.point = (0., f64::NAN);
            }
        } else if let Some(relative) = relative {
            self.seconds = relative.as_secs_f64();
        }

        let mut rows = self.monitor.poll(
            &self.prefs,
            &BTreeSet::new(),
            &self.metrics,
            batch.discontinuity,
        );
        let wanted = |id: &str| {
            self.metrics
                .iter()
                .any(|m| m.visible && m.descriptor.metric_id == id)
        };
        self.npu.poll(
            &mut rows,
            self.seconds,
            wanted("npu.utilization") || record::enabled(),
            wanted("npu.frequency"),
        );
        self.metrics.retain(|m| {
            m.descriptor.provider != "phase2"
                || rows
                    .iter()
                    .any(|r| r.id == m.descriptor.metric_id && r.name == m.name)
        });
        for r in rows {
            let metric = if let Some(m) = self
                .metrics
                .iter_mut()
                .find(|m| m.descriptor.metric_id == r.id)
            {
                m.descriptor.display_name = r.help;
                m
            } else {
                let descriptor = sia::providers::descriptor(
                    &r.id,
                    "local",
                    sia::model::EntityKind::Sensor,
                    &r.help,
                    r.unit,
                    "phase2",
                    &r.help,
                );
                self.metrics
                    .push(Sensor::new(descriptor, r.name, r.default_on));
                self.metrics.last_mut().unwrap()
            };
            metric.point = (self.seconds, r.value.unwrap_or(f64::NAN));
        }
        for descriptor in batch.descriptors {
            if let Some(metric) = self.metrics.iter_mut().find(|metric| {
                metric.descriptor.metric_id == descriptor.metric_id
                    && metric.descriptor.entity_id == descriptor.entity_id
            }) {
                metric.descriptor = descriptor;
            } else {
                let mut name = self.topology.label(&descriptor);
                if self.metrics.iter().any(|m| {
                    descriptor_available(&m.descriptor)
                        && m.name == name
                        && m.descriptor.unit == descriptor.unit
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
                    "cpu.frequency" => name.starts_with("CPU"),
                    "gpu.clock.video" => false,
                    "sensor.temperature" => {
                        !name.contains("Core ") && !name.starts_with("SSD - NVMe Sensor")
                    }
                    _ => true,
                };
                self.metrics.push(Sensor::new(descriptor, name, default));
            }
        }
        for metric in &mut self.metrics {
            if metric.descriptor.provider == "phase2" {
                continue;
            }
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
            metric.point = (time, value);
        }
    }

    pub fn read(&mut self, clients: &[Interest]) -> Frame {
        self.prefs.open = std::array::from_fn(|i| clients.iter().any(|c| c.open[i]));
        self.prefs.diagnostics =
            std::array::from_fn(|i| clients.iter().any(|c| c.open[3] && c.diagnostics[i]));
        let recording = record::enabled();
        self.prefs.ai_open = recording || clients.iter().any(|c| c.ai);
        if recording {
            self.prefs.open[1] = true;
        }
        // Efficiency needs both power channels even when the Power plot is folded.
        if self.prefs.ai_open {
            self.prefs.open[4] = true;
        }
        for m in &mut self.metrics {
            m.visible = m.requested(clients)
                || (self.prefs.ai_open
                    && record::IDS[8..10].contains(&m.descriptor.metric_id.as_str()))
                || (recording && record::IDS.contains(&m.descriptor.metric_id.as_str()));
        }
        self.sample();
        if self.schema.len() != self.metrics.len()
            || self.schema.iter().zip(&self.metrics).any(|(c, m)| {
                c.descriptor != m.descriptor || c.name != m.name || c.default_on != m.default_on
            })
        {
            self.schema = std::sync::Arc::new(
                self.metrics
                    .iter()
                    .map(|m| wire::Channel {
                        descriptor: m.descriptor.clone(),
                        name: m.name.clone(),
                        default_on: m.default_on,
                    })
                    .collect(),
            );
        }
        let ai = self.ai.sample(self.prefs.ai_open, self.seconds, || {
            record::IDS.map(|id| {
                self.metrics
                    .iter()
                    .find(|m| m.descriptor.metric_id == id)
                    .map(|m| m.point.1)
                    .filter(|n| n.is_finite())
            })
        });
        let mut summary = self.monitor.summary();
        summary.npu_mib = self.npu.mib;
        let on = |id: &str| {
            self.metrics
                .iter()
                .any(|m| descriptor_available(&m.descriptor) && m.descriptor.metric_id == id)
        };
        summary.limits = self
            .limits
            .poll(on("cpu.utilization"), on("gpu.utilization"));
        let values = self.metrics.iter().map(|m| m.point).collect();
        Frame {
            schema: self.schema.clone(),
            data: wire::Sample {
                seconds: self.seconds,
                values,
                summary,
                error: self.collection_error.clone(),
                ai,
            },
        }
    }
}

#[test]
fn subscriptions_require_an_open_graph_and_a_selected_sensor_on_the_same_client() {
    let descriptor = sia::providers::descriptor(
        "power.test",
        "local",
        sia::model::EntityKind::Sensor,
        "Test",
        Unit::Watts,
        "phase2",
        "Test",
    );
    let sensor = Sensor::new(descriptor, "Test".into(), false);
    let mut a = Interest {
        open: [false; 6],
        ai: false,
        diagnostics: [false; 2],
        selected: Default::default(),
    };
    let mut b = a.clone();
    a.open[4] = true;
    b.selected.insert(sensor.key.clone(), true);
    assert!(!sensor.requested(&[a.clone(), b.clone()]));
    b.open[4] = true;
    assert!(sensor.requested(&[a, b]));
    assert!(!sensor.requested(&[]));
}
