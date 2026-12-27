# SIA Phase 4i · 0.4.9

Build on Aspirin using the same Rust and Linux development packages as Phase 3. The web viewer is already compiled and embedded. No Java, Node, separate HTTP server or new privileged installation is needed. The existing sia-perf helper remains optional.

```bash
cargo build --release --locked --bin sia
./target/release/sia --headless
```

Open either printed URL on the laptop. For example, http://192.168.1.23:8888 or http://aspirin.local:8888. The second requires mDNS on the network and a hostname advertised by the system. SIA does not publish mDNS records. The address is chosen once at launch. Restart after changing networks.

Run without arguments for desktop only or use --serve for desktop and web together. Closing the desktop ends combined mode. Ctrl+C stops headless mode. The automatic listener prefers a physical private IPv4 interface and lower default route metrics. When no suitable LAN is detected SIA listens on loopback only. Use --bind IP only to override the automatic choice. Use --port to override 8888.

## Boundaries

Anyone able to reach the port can see live data including model names by default. Use only on a trusted LAN and never forward this port to the Internet. Add --require-key to print both links with a fresh access key per run. Keep those links private. Static assets remain public. HTTP and WebSocket traffic are unencrypted even in keyed mode.

For an untrusted network use --bind 127.0.0.1 --require-key and an SSH tunnel from the laptop with `ssh -N -L 8888:127.0.0.1:8888 davecrawley@Aspirin` if SSH is available. Open the printed loopback link. Run SIA as your normal user.

## Design and maintenance

The Rust dashboard compiles as native egui and as a WebAssembly module. Browser sizing uses the tab viewport. Native resizing uses the desktop window manager. Display selections are per viewer. History is local to each viewer and starts empty on connection. The horizontal time scale uses collector session time. Uptime measures viewer lifetime.

Axum with HTTP/1 and WebSockets runs on a current-thread Tokio runtime. A blocking HTTP server with a separate WebSocket library would need extra upgrade and timeout handling. A proxy adds deployment work and still needs a telemetry endpoint. No speed ranking is claimed. The runtime starts only in network modes. There is a single shared sampler with one-second cadence, plus optional workers for requested services. It combines viewer requests and keeps common status counters. No chart history is held by the headless collector. Each connection receives a schema on change and binary snapshots through a latest-value channel. Slow viewers can miss samples. Up to four web connections, including pending handshakes, are accepted for streaming. After the final disconnect the sampler drops its source and waits. A lost connection can take roughly 16 seconds to detect. The browser retries network losses and resets history. Reopen the new link after restarting SIA.

For non-NVIDIA hosts append --no-default-features to the native build. Headless mode bypasses graphics startup but uses the same executable and build dependencies. Rebuild the viewer after changing shared UI or protocol code, then rebuild native SIA.

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.104 --locked
sh build-web.sh
cargo build --release --locked --bin sia
```

Keep both generated gzip assets with the source. The build script requires gzip. See TESTS.txt for coverage and remaining checks.

## Inspect a run

Click Pause or press Space with the dashboard focused. Each viewer keeps one frozen copy of its graphs. The status bar, sampler and recorder stay live. Resume jumps to the latest history. In a browser click inside a plot to give the viewer keyboard focus.

Move the pointer across a plot to see the nearest observed values within 0.55 seconds. Link time axes shares the cursor across plots. Export saves visible traces in the displayed interval, including a paused interval. Native exports go to ~/sia/window-YYYYMMDDHHMMSS.csv and the browser downloads directly. The desktop toolbar shows the path, abbreviating the home directory when necessary. Hover over the path or Dismiss for the full location. Browser feedback shows the download name because the browser chooses the destination. Elapsed seconds are relative to the collector session. Columns with no observation at that timestamp stay blank. Export includes the original input spikes, even when clipped for readability.

A red halo behind a utilization trace marks a reported thermal event. Amber marks a GPU power limit or a Raspberry Pi undervoltage or clock warning. Hover for the reason. Linux CPU detection uses changes in the first package thermal throttle count, so continuous throttling may register only at onset. Pi history flags alone never trigger new highlights. NVML reads current reasons on GPU 0. SIA does not infer a CPU power limit from wattage or clock speed. Missing indicators cannot establish that a device is unrestricted.

Live output speed uses up to four readings from one request (roughly three seconds). SIA estimates the counter sampling time halfway through each slots request. Responses slower than 50 ms get less weight. A sustained speed change can take three polls to fully appear. Missing counts, resets and task changes clear the estimate. Input remains interval-based to preserve short bursts. The graph and window CSV use the displayed rates. Request averages and benchmark totals remain independent of this smoothing.

The Local AI panel shows request averages in parentheses and retains the last observed result while idle. Sampled rates use positive token increments over active intervals. Local AI requests CPU package and GPU power even when Power is folded. Both are required for efficiency. Response is sampled elapsed time through generation, retained while idle. A dash indicates missing data. Input processing often finishes before the first active poll, so use the parenthesized server average when available. Cache reuse divides cached tokens by cached plus newly processed prompt tokens after decoding starts. Prompt in milliseconds comes from the server. An approximate value in seconds measures the observed transition from prompt processing to generation. The first graph interval after idle includes any time before the request began. If a model loads and completes prefill before the first active poll there may be no baseline, so repeat with the model already loaded. Network latency, queueing and time to the first visible answer are outside it. A nonzero deferred queue is shown if available.

Enable --metrics in the llama.cpp runtime. SIA automatically probes the endpoint for a single loaded worker and retries after a minute if unavailable. SIA_LLAMA_METRICS=1 forces a check each poll. The endpoint must expose cumulative times and token counts. SIA measures from a preceding idle baseline. Prompt timing can appear during generation once token counts match, or at completion. Unseen traffic can affect results. No prompts or responses are saved.

## Hardware and model changes

With Local AI open, switching models keeps earlier throughput curves. A vertical line marks the new model. The viewer clips long labels to their time interval. The last request averages stay in parentheses while idle. Closing the panel clears the local plot.

SIA uses the first Linux accelerator with npu_busy_time_us. Utilization shows the percentage of elapsed time busy and the allocated MiB when reported. Frequencies shows the current clock in GHz. Busy time is system-wide and cannot attribute activity to a model. Missing data stays blank. SIA does not change model placement.

Threads and Prompt threads report explicit llama.cpp arguments. Backend records device names with reported accelerator weights. Unknown settings stay blank. Newly known settings can start a separate row after migration. NPU % uses the observed active intervals with valid readings. NPU percent seconds and NPU seconds preserve this weighted mean across restarts.

## Reading the CSV

Row 1 holds the format version, minimum compatible version (both 0.2) and creating SIA build. Row 2 contains headings. Skip the first row for a conventional CSV importer. Opening an intact 0.1 file for recording validates its checksums and saves a .v0.1.bak copy before conversion. SIA calculates the new energy values from the original totals. The changed units and order require migration. Unknown layouts are refused. Future readers can migrate compatible prefixes and initialize appended optional fields. A breaking change must raise the minimum version.


A–E show Identifier, output tok/s, input tok/s, failure percentage and kWh/Mtok. F–J show Context, KV K, KV V, Flash and GPU weights %. K–N show request count, average response seconds and average input and output lengths. Failure percentages use a 0–100 scale. Empty values mean unavailable. More precise figures appear later. Only the unused Reserve field just before Checksum contains spare spaces, preserving in-place writes without padding visible data.

The first time recording opens an intact Phase 4b or 4c file it validates the rows, creates a one-time backup alongside it with suffix .phase4b.bak or .phase4c.bak and converts the original. A damaged old row or existing backup blocks conversion. Stop the old recorder and close any spreadsheet editor first. Do not save spreadsheet edits over the statistics file.

## Local AI statistics

Use Rust 1.94 or newer as tested here. Recording defaults to off. Examples for the monitored machine follow.

```bash
./target/release/sia --serve --record
./target/release/sia --headless --record
./target/release/sia --record "$HOME/experiment.csv"
```

The default is ~/sia/model-stats.csv. A native Display checkbox switches recording for this session. Browser users cannot turn on file writes. While recording, sampling continues even when graphs are folded or all browsers disconnect. If port 8888 is busy, supply --port 8085. See PHASE3.md for the llama.cpp router setup. For optional server totals enable llama.cpp metrics and start SIA with SIA_LLAMA_METRICS=1. The existing sia-perf installation can stay in place.

### Interpretation

- One row per configuration. A 128-bit SHA-256 prefix covers the ordered configuration fields before display truncation, excluding hostname and contributor identity. The contributor field is empty locally. There are no uploads. Previously unknown hardware details can create a separate row after migration. Backups can contain old hostnames. Identification is best effort. Long identifiers are shortened to 44 bytes with a distinguishing hash suffix. Gaps in metadata stay blank. No chat content is recorded.
- SIA polls a single loaded model with one slot about once a second. Start it before the first question. An observed transition into a task and back to idle or another task counts as one request. Mid-task attachment, missing samples, worker changes and very short tasks can cause omissions. Background requests can count. Durations approximate server activity and exclude UI delays. There is no automatic timeout.
- Failure % covers detected failures only. Duration strictly above 300 seconds and an explicit recognized terminal reason each increment their respective columns but count once together. A stop in Open WebUI can be indistinguishable from normal completion. Individual reason columns stay blank until observed. A zero overall rate does not prove that every answer succeeded.
- Prompt length includes cached input when reported. Output length is the last observed decoded count, which can undercount the final second. Rates use positive count increments divided by their sampled intervals. Short prompt processing may therefore have no rate. When enabled and available, increasing server token and time totals between idle observations supersede sampled rates for an isolated request. Other traffic in that interval can affect totals.
- Utilization and power are time weighted across active intervals with data. They include other system activity. Live kWh/Mtok needs both CPU package and GPU power. CSV energy consumption divides their combined joules by 3.6 times generated tokens for requests with complete sampled power. No idle subtraction. Excludes the rest of the system and conversion losses.
- Named totals and denominators preserve precision across restarts. Efficiency scaled tokens are output tokens multiplied by 3.6. Prompt ms averages timed requests. Cache reuse is token weighted. Peak context and peak context % are observed maxima. Hide these bookkeeping columns in a spreadsheet. Import comma-delimited with double quote as text delimiter and trim spaces. Edit a copy only.
- Rows are fixed byte width. Existing rows get a ! marker, changed spans, then a single CRC-6 character. New rows sync immediately. Ordinary updates use OS caching until normal shutdown. Interrupted writes can lose an entire configuration. Checksums detect many errors but offer no recovery guarantee. Invalid checksummed rows are skipped and reusable. Unexpected layouts or oversized fields can stop recording with a terminal diagnostic. Only one writer may lock the file.
