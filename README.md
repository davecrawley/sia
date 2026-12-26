# SIA · System Information Analyzer

SIA samples Linux system counters and plots them on the desktop or in a browser. Both viewers use the same Rust dashboard. A fresh profile opens Utilization and Temperatures. Click the triangles to reveal other graphs or configuration panels. Saved choices take precedence.

## Run

```sh
cargo build --release --locked --bin sia
./target/release/sia             # Desktop
./target/release/sia --serve     # Desktop and browser
./target/release/sia --headless  # Browser only
```

For browser mode open the printed URL on a trusted network. Use `--require-key` to require a key. See [PHASE4.md](PHASE4.md) for network settings, hardware support and benchmark recording.

Hover over a plot to read values at one instant. The underlined time is seconds since collection began. Linked plots share that time. The color stripe identifies the trace when adjacent readings stack. Pause or Space freezes your view while collection continues. Export saves the visible interval in local time, e.g. `~/sia/window-20261225235933.csv` on desktop or a browser download. Benchmark recording is a separate, optional aggregate file.

## How a reading reaches the screen

1. **Viewer demand** — `src/main.rs` holds the preferences and layout. Open plots and selected sensors determine what the viewer requests. Stored graph indices are stable even when display order changes.
2. **Sampling** — `src/source.rs` assembles a snapshot. `lib.rs` wires the clock and providers into `collection.rs`. See `model.rs` for data types and `providers/` for Linux and NVIDIA reads. `monitor/` adds storage, pressure, RAM and power. `limits.rs` handles throttling indicators.
3. **Optional helpers** — `monitor/perf.rs` talks to `bin/sia-perf.rs`, which uses `counters.rs` for restricted counters. The GUI runs unprivileged. `ai.rs` polls llama.cpp on the host and also contains the shared Local AI panel. `record.rs` owns benchmark CSV updates.
4. **Transport** — `server.rs` combines viewer demand and shares the latest sample. `wire.rs` defines the messages. The browser bridge in `browser.rs` feeds the same dashboard via WebSocket. History lives in each viewer.
5. **Drawing** — `main.rs` lays out charts and controls. `names.rs` handles labels and `summary.rs` handles summaries. `inspect.rs` maps cursor time to each plot, freezes snapshots and exports CSV. Changes to inspection usually need no collector changes.

## Make a change

For a new sensor, follow an existing reading from its provider through the snapshot to its graph. Check units, unavailable values, selection and folded plots. Add a fixture beside the module. For a UI change, test both viewers. The native executable embeds the compressed assets in `web/`, so rebuild them **before** building the binary after changing shared UI code.

```sh
cargo fmt --check
cargo test --locked
cargo test --locked --no-default-features
./build-web.sh
cargo build --release --locked --bins
```

The packaged viewer is ready to use. Regeneration requires the wasm32-unknown-unknown target and matching wasm-bindgen CLI. See [TESTS.txt](TESTS.txt) for versions and integration checks. The browser smoke test uses Playwright, Pillow and Chromium.
