// One palette for live notices, historical highlights and hover labels.
use super::*;
const ALERTS: [(u8, &str, &str, [u8; 3]); 7] = [
    (
        1,
        "CPU thermal limit",
        "CPU THERMAL THROTTLING",
        [244, 67, 54],
    ),
    (
        4,
        "GPU thermal limit",
        "GPU THERMAL THROTTLING",
        [33, 150, 243],
    ),
    (8, "Undervoltage", "UNDERVOLTAGE", [166, 61, 40]),
    (128, "GPU undervoltage", "GPU UNDERVOLTAGE", [57, 75, 120]),
    (64, "CPU power limit", "CPU POWER LIMITED", [255, 152, 0]),
    (2, "GPU power limit", "GPU POWER LIMITED", [0, 191, 255]),
    (
        16,
        "Clock capped or throttled",
        "FREQUENCY CAPPED",
        [255, 193, 7],
    ),
];
pub fn flags(s: &Summary) -> u8 {
    let mut bits = s.limits;
    if s.status & 8 != 0 {
        bits |= 1
    }
    if s.status & 1 != 0 {
        bits |= 8
    }
    if s.status & 2 != 0 || (s.status & 4 != 0 && s.status & 9 == 0) {
        bits |= 16
    }
    bits
}
pub fn why(bits: u8, name: &str) -> Option<&'static str> {
    let cpu = name == "CPU" || name.starts_with("CPU [") || name.contains("Core ");
    let gpu = name.starts_with("GPU") || name == "VRAM";
    ALERTS
        .iter()
        .find(|(b, _, _, _)| bits & b != 0 && if b & (2 | 4 | 128) != 0 { gpu } else { cpu })
        .map(|a| a.1)
}
pub fn tint(reason: Option<&str>) -> Color32 {
    let [r, g, b] = ALERTS
        .iter()
        .find(|a| Some(a.1) == reason)
        .map(|a| a.3)
        .unwrap_or_default();
    Color32::from_rgba_unmultiplied(r, g, b, 155)
}
fn phase(ms: u128) -> (bool, u64) {
    let t = (ms % 1000) as u64;
    (t < 900, if t < 900 { 900 - t } else { 1000 - t })
}
impl App {
    pub fn notices(&self, ui: &mut egui::Ui, frame: Option<egui::Rect>) {
        let bits = flags(&self.monitor);
        if bits == 0 {
            return;
        }
        let (mut on, delay) = phase(self.start.elapsed().as_millis());
        if self.paused.is_some() {
            on = true
        } else {
            ui.ctx().request_repaint_after(Duration::from_millis(delay));
        }
        let mut active = ALERTS.iter().filter(|a| bits & a.0 != 0);
        let count = active.clone().count() as f32;
        let size = frame.map_or(self.prefs.font, |r| {
            (self.prefs.font * 1.5)
                .min(r.height() / (count * 1.4))
                .min(r.width() / 16.)
        });
        for (i, (_, _, label, [r, g, b])) in active.by_ref().enumerate() {
            let font = egui::FontId::proportional(size);
            let gal = ui
                .painter()
                .layout_no_wrap(label.to_string(), font, Color32::WHITE);
            // Reserve the same space during the off interval to avoid reflow.
            let rect = if let Some(f) = frame {
                egui::Rect::from_center_size(
                    f.center() + egui::vec2(0., (i as f32 - (count - 1.) / 2.) * size * 1.4),
                    gal.size(),
                )
            } else {
                ui.allocate_exact_size(gal.size(), egui::Sense::hover()).0
            };
            if !on {
                continue;
            }
            let p = ui.painter();
            let dark = *r == 166 || *r == 57;
            p.rect_filled(
                rect.expand(2.),
                3.,
                if dark {
                    Color32::from_white_alpha(232)
                } else {
                    Color32::from_black_alpha(225)
                },
            );
            let c = Color32::from_rgb(*r, *g, *b);
            for x in [0., 1.] {
                p.galley_with_override_text_color(rect.min + egui::vec2(x, 0.), gal.clone(), c);
            }
        }
    }
}
#[test]
fn duty_and_history() {
    assert_eq!(phase(899), (true, 1));
    assert_eq!(phase(900), (false, 100));
    assert_eq!(phase(1000), (true, 900));
    assert_eq!(
        flags(&Summary {
            status: 0xf0000,
            ..Default::default()
        }),
        0
    );
    assert_eq!(why(2, "GPU compute"), Some("GPU power limit"));
    assert_eq!(why(4, "Core 01"), None);
}
