// Turn provider readings into timestamped samples using an injectable clock.
use crate::clock::Clock;
use crate::model::{CollectionBatch, ProviderOutput, Timestamp};
use std::{fmt, io};

/// Consumers can opt out of whole sensor families. Default collectors read everything.
#[derive(Clone, Copy, Debug)]
pub struct Demand {
    pub utilization: bool,
    pub bandwidth: bool,
    pub power: bool,
    pub skip_gpu: u16,
    pub temperatures: bool,
    pub frequencies: bool,
}

impl Default for Demand {
    fn default() -> Self {
        Self {
            utilization: true,
            bandwidth: true,
            power: true,
            skip_gpu: 0,
            temperatures: true,
            frequencies: true,
        }
    }
}

impl Demand {
    pub fn includes(self, unit: crate::model::Unit) -> bool {
        use crate::model::Unit;
        match unit {
            Unit::Hertz => self.frequencies,
            Unit::Celsius => self.temperatures,
            Unit::Percent => self.utilization,
            Unit::Bandwidth => self.bandwidth,
            Unit::Watts => self.power,
            _ => true,
        }
    }
}

/// Providers receive only a compatible previous observation. A missing previous
/// observation also instructs stateful providers to reset interval baselines.
/// The timestamp is the actual clock reading at the start of this poll; vendor
/// timestamps and vendor windows, when known, belong in the sample separately.
pub trait Provider {
    fn skip(&mut self, _keys: &std::collections::BTreeSet<String>) {}
    fn set_demand(&mut self, _demand: Demand) {}

    fn collect(&mut self, now: &Timestamp, previous: Option<&Timestamp>) -> ProviderOutput;
}

#[derive(Debug)]
pub enum CollectionError {
    Clock(io::Error),
    InvalidTimestamp,
}

impl fmt::Display for CollectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Clock(error) => write!(formatter, "collection clock: {error}"),
            Self::InvalidTimestamp => {
                write!(formatter, "incompatible or reversed source timestamp")
            }
        }
    }
}

impl std::error::Error for CollectionError {}

pub struct Collector<C> {
    clock: C,
    providers: Vec<Box<dyn Provider>>,
    previous: Option<Timestamp>,
}

impl<C: Clock> Collector<C> {
    pub fn new(clock: C, providers: Vec<Box<dyn Provider>>) -> Self {
        Self {
            clock,
            providers,
            previous: None,
        }
    }

    pub fn skip(&mut self, keys: std::collections::BTreeSet<String>) {
        for p in &mut self.providers {
            p.skip(&keys)
        }
    }
    pub fn set_demand(&mut self, demand: Demand) {
        for provider in &mut self.providers {
            provider.set_demand(demand);
        }
    }

    pub fn collect(&mut self) -> Result<CollectionBatch, CollectionError> {
        let now = match self.clock.now() {
            Ok(now) => now,
            Err(error) => {
                self.previous = None;
                return Err(CollectionError::Clock(error));
            }
        };
        let elapsed = self
            .previous
            .as_ref()
            .and_then(|previous| now.elapsed_since(previous));
        let discontinuity = self.previous.is_some() && elapsed.is_none();
        if elapsed.is_none() {
            self.previous = None;
        }
        let mut batch = CollectionBatch {
            observed_at: now.clone(),
            elapsed,
            discontinuity,
            descriptors: Vec::new(),
            samples: Vec::new(),
        };
        for provider in &mut self.providers {
            let output = provider.collect(&now, self.previous.as_ref());
            let compatible = |timestamp: &Timestamp| timestamp.identity == now.identity;
            for sample in &output.samples {
                let source_valid = sample
                    .source_timestamp
                    .as_ref()
                    .map(compatible)
                    .unwrap_or(true);
                let window_valid = sample
                    .observation_window
                    .as_ref()
                    .map(|window| {
                        compatible(&window.start)
                            && compatible(&window.end)
                            && window.elapsed().is_some()
                    })
                    .unwrap_or(true);
                if !compatible(&sample.observed_at) || !source_valid || !window_valid {
                    self.previous = None;
                    return Err(CollectionError::InvalidTimestamp);
                }
            }
            batch.descriptors.extend(output.descriptors);
            batch.samples.extend(output.samples);
        }
        self.previous = Some(now);
        Ok(batch)
    }
}
