// Browser bridge between WebSocket messages and the shared dashboard.
use super::*;
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace=window)]
    pub fn siaExport(value: &str) -> String;
    #[wasm_bindgen(js_namespace=window)]
    fn siaSubscribe(value: &str);
}

#[derive(Default)]
struct Inbox {
    ctx: Option<egui::Context>,
    schema: Option<std::sync::Arc<Schema>>,
    latest: Option<Frame>,
    connected: bool,
    reset: bool,
}
thread_local! {static MAIL:RefCell<Inbox>=RefCell::default();}
#[wasm_bindgen]
pub fn disconnect() {
    MAIL.with_borrow_mut(|m| {
        m.connected = false;
        m.schema = None;
        m.latest = None;
        m.reset = true;
        if let Some(ctx) = &m.ctx {
            ctx.request_repaint();
        }
    })
}
#[wasm_bindgen]
pub fn packet(bytes: &[u8]) -> Result<(), JsValue> {
    MAIL.with_borrow_mut(|m| {
        match bytes.split_first() {
            Some((0, body)) => {
                m.schema = Some(std::sync::Arc::new(
                    bincode::deserialize(body).map_err(|_| "Invalid schema")?,
                ))
            }
            Some((1, body)) => {
                let schema = m.schema.clone().ok_or("Missing schema")?;
                let data: wire::Sample =
                    bincode::deserialize(body).map_err(|_| "Invalid sample")?;
                if data.values.len() != schema.len() {
                    return Err("Channel mismatch".into());
                }
                m.latest = Some(Frame { schema, data });
                m.connected = true;
                if let Some(ctx) = &m.ctx {
                    ctx.request_repaint();
                }
            }
            _ => return Err("Unknown packet".into()),
        }
        Ok(())
    })
}
#[derive(Default)]
pub struct Stream {
    sent: Option<Interest>,
}
impl App {
    pub fn exchange(&mut self, ctx: &egui::Context) {
        let (reset, connected, frame) = MAIL.with_borrow_mut(|m| {
            m.ctx.get_or_insert_with(|| ctx.clone());
            (std::mem::take(&mut m.reset), m.connected, m.latest.take())
        });
        if reset {
            for m in &self.metrics {
                self.prefs.selected.insert(m.key(), m.visible);
            }
            self.metrics.clear();
            self.ai = Default::default();
            self.stream.sent = None;
            self.seconds = 0.;
            self.monitor = Default::default();
            self.start = Instant::now();
        }
        if !reset && frame.is_none() && self.stream.sent.is_some() {
            return;
        }
        if let Some(f) = frame {
            self.ingest(&f);
        }
        if !connected {
            self.collection_error = Some("Waiting for live measurements…".into());
        }
        let request = self.interest();
        if self.stream.sent.as_ref() != Some(&request) {
            siaSubscribe(&serde_json::to_string(&request).unwrap());
            self.stream.sent = Some(request);
        }
    }
}

#[wasm_bindgen]
pub async fn start() -> Result<(), JsValue> {
    let runner = eframe::WebRunner::new();
    runner
        .start(
            "sia",
            eframe::WebOptions {
                follow_system_theme: false,
                ..Default::default()
            },
            Box::new(|cc| {
                let prefs = cc
                    .storage
                    .and_then(|s| eframe::get_value(s, "display"))
                    .unwrap_or_default();
                Ok(Box::new(App::new(MAX_WINDOW + 2, 1., prefs)))
            }),
        )
        .await?;
    RUNNER.with_borrow_mut(|v| *v = Some(runner));
    Ok(())
}
thread_local! {static RUNNER:RefCell<Option<eframe::WebRunner>>=const{RefCell::new(None)};}
