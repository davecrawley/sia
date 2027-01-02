This software was born of annoyance. I couldn't find a utility that cleanly displayed system temperatures at the same time as telling me the utilization rates of system components. The graphical diagnostic systems that were available deluged their graphs with lots of useless information from multiple redundant places, used hard to decipher names for system resources and overall the things that I saw were inelegant, annoying to use and didn't really tell me the information I wanted. I quickly pulled together a version that didn't have these shortcomings.

---

# SIA - The System Information Analyzer

A clean, elegant, and useful system monitoring tool.

## What It Does

* Displays real-time system temperatures for CPU, GPU, and other thermal sensors.
* Shows utilization rates of key system components (CPU, GPU, memory, etc.).
* Shows the operating frequencies of system components.
* Lets you see what the machine is doing from a browser on another computer.
* If you run llama.cpp locally, shows how fast the model is reading your prompt and generating its answer as well as give you context window utilization indicator.

---

## Why You’ll Like It

* Instant clarity: See what’s hot and what’s busy in one glance.
* Elegant simplicity: Only display the information you need.
* Developer-friendly: Written in Rust — small, fast, and easy to contribute to.

I built this because I wanted something better — and I’d love your help making it even better. Pull requests, ideas, and performance tweaks are all welcome. If you think other tools are too noisy or annoying, this is for you.

---

## Build the current version

```bash
git clone https://github.com/davecrawley/sia.git
cd sia
cargo build --release --locked --bin sia
./target/release/sia
```

If you already have a checkout, build in that directory so Cargo can reuse what it compiled last time. The browser viewer is included.

## SIA Analyzer 0.5.4 development

The [0.5.4 development branch](https://github.com/davecrawley/sia/tree/release/sia-analyzer-0.5.4) fixes the `sia` shortcut when Ubuntu's blockchain package provides `siac` and `siad` without a `sia` executable. Existing `sia` commands are preserved.

The 0.5.4 packages have not been published yet. See the [branch README](https://github.com/davecrawley/sia/blob/release/sia-analyzer-0.5.4/README.md) for build instructions.

## Download SIA Analyzer 0.5.3

Latest published packages

* [Intel and AMD PCs (amd64)](https://github.com/davecrawley/sia/releases/download/v0.5.3/sia-analyzer_0.5.3-1_amd64.deb)
* [64-bit Raspberry Pi and other ARM64 computers](https://github.com/davecrawley/sia/releases/download/v0.5.3/sia-analyzer_0.5.3-1_arm64.deb)
* [Release notes and checksums](https://github.com/davecrawley/sia/releases/tag/v0.5.3)

These packages were built on Ubuntu 24.04. From the directory containing your download run

```bash
sudo apt install "./sia-analyzer_0.5.3-1_$(dpkg --print-architecture).deb"
```

The [original desktop release](https://github.com/davecrawley/sia/releases/tag/Initial) is still available.

After installation, run:

```bash
sia-analyzer
```

Or just look for a picture of a singer with a bow on her head in your app finder.

## What to look for

A machine can be very busy doing very little useful work. If your model slows to a crawl, the interesting question is what else happened at exactly that moment.

A fresh profile opens Utilization and Temperatures. Click the triangles to reveal other graphs or configuration panels. Saved choices take precedence.

Hover over a plot to read values at one instant. The underlined time is seconds since collection began. Linked plots share that time. The color stripe identifies the trace when adjacent readings stack. Pause or Space freezes your view while collection continues. Export saves the visible interval in local time, e.g. `~/sia/window-20261225235933.csv` on desktop or a browser download. Benchmark recording is a separate, optional aggregate file.

## Running without a monitor

```sh
./target/release/sia --serve     # Desktop and browser
./target/release/sia --headless  # Browser only
```

Run either command on the machine you want to monitor. Open the URL it prints in a browser on your laptop or Raspberry Pi. You only need to install SIA on the machine doing the work.

Anyone who can reach the default port (8888) can see the measurements. Use a trusted network. `--require-key` adds an access key. Traffic is still unencrypted. See [PHASE4.md](PHASE4.md) for SSH tunnelling and other options.

For ongoing llama.cpp benchmarks, add `--record`. By default SIA keeps running averages in `~/sia/model-stats.csv`, one row per configuration. Use **Export** when you want the individual samples from a particular run.

## How you can help

The number one thing we need help with is testing. It was designed and tested on an Intel/NVIDIA system and an ARM64 system we've tried to minimize assumptions about hardware and have been pleasantly surprised by the limited cross platform testing we've done, but because the probes and outputs are so system dependent, we can't be sure whether they will still work on hardware from companies that do things a little differently. Even things like the UI could break on systems that have a different number of sensors than the one on which it was designed. So please try it and tell us whether it’s working right.

A screenshot is especially useful. If you see four lines sitting exactly on top of one another, a mystery sensor or a graph with nothing in it, that’s precisely the sort of thing I want to hear about. Please mention your hardware and Linux distribution.

If you spot a bug or have an idea to make SIA better, open an [issue on GitHub](https://github.com/davecrawley/sia/issues) or submit a pull request.

Let’s keep system monitoring simple, elegant, and actually useful.

## Changes I'd like to see

* Performance improvements, performance improvements, performance improvements. A system monitoring tool should consume the minimum of system resources.
* Automatic CSV capture when something interesting happens. By the time you notice a slowdown, it may already be over.
* Triggers inside your code so you can correlate what your code is doing with how the system is performing.

## Diagnosing slow token generation (0.4.10)

Open Bandwidth, Resource Pressure and Local AI together. Hover over each panel
for historical rates. Pause and export to compare them with output tok/s.

- Bandwidth shows disk reads and writes in decimal MB/s across monitored whole
  drives. The per-drive percentage still uses combined traffic where capacity
  is known. The absolute rates reuse the same 512-byte sector counters.
- Resource Pressure shows system major page faults per second. Memory wait
  is the fraction of time at least one task was stalled on memory. Memory full
  stall measures time all non-idle tasks were stalled. Both come from Linux PSI.
- Local AI sums major faults across readable llama-server processes on this
  host, including other models and routers. Discovery runs every ten seconds
  while AI monitoring is requested. A red strip marks intervals where the
  sampled rate has stayed at or above 100/s for at least two seconds.
  This heuristic can also trigger during normal model loading. Sustained
  faults alongside heavy reads and falling throughput suggest paging.
  They do not identify which file was read or prove swap use.

Window exports include absolute rates for open panels with samples.
The model benchmark CSV is unchanged. Refresh existing browser tabs after
upgrading so the bundled viewer matches the host's binary sample format.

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

## License

[BSD 3-Clause](LICENSE).
