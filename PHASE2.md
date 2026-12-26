# SIA Phase 2g

Use this source tree directly or apply sia-phase2g.patch to a clean Phase 2f tree. Closed graphs and configuration headers wrap together in display order. Expanded graph titles sit above their legends inside each plot. Linked plots share the lowest time axis. The standard title bar carries the application name and copyright. Status readings scale with the font slider. Separators follow the smallest time-grid step. Legend backgrounds use 60% opacity. SIA estimates available space and prioritizes CPU, GPU, RAM and VRAM. Display includes line width (0.5 to 5 points). Uptime measures elapsed time since SIA launched. The height cap uses reported monitor size minus reported decorations. Desktop panels and compositor limits can affect the actual available area. Graph titles use a second offset text pass for emphasis.
Temperature and power use at least two labelled ticks, in multiples of 10 °C or 10 W. Larger ranges and shorter plots use wider intervals.

Use a recent stable Rust toolchain on Linux. From the project directory run `cargo run --locked --release` on Aspirin or `cargo run --locked --release --no-default-features` on the Pi. A desktop session is required. Existing preferences migrate, including the old frequency graph state. The new defaults open Utilization, Temperatures and Bandwidth. Click a title to fold it, a legend entry to hide a resource across plots, or a sensor checkbox for one series.

## Bandwidth configuration

All overrides are environment variables in **decimal megabytes per second**. Use theoretical capacity, never a measured peak. Values below illustrate syntax only. Substitute the actual limits for the installed hardware.

- SIA checks udev once on Linux x86_64 with IMC support. For conventional DIMMA1 through DIMMB2 slots, it counts each populated channel once at the configured transfer rate × 8 bytes (uniform 64-bit DDR4 or DDR5). Aspirin reports A2 and B2 at 5600 MT/s, yielding 89,600 decimal MB/s. Hover over RAM traffic for the denominator. Firmware slot naming is a heuristic. Missing or ambiguous data leaves only MB/s. A positive override such as `SIA_RAM_MBPS=89600 cargo run --locked --release` takes precedence. Restart after changes. Only Intel free-running IMCs with readable data_total, scale, unit and a single representative CPU per PMU are supported. Perf access enables MB/s in the Bandwidth heading. A valid limit also enables the percentage trace. At paranoid 4 an ordinary process on Aspirin has already failed the access test. This build can use existing CAP_PERFMON authorization. It never grants itself capabilities, modifies sysctls or launches perf.
- `SIA_MMCBLK0_MBPS=50 cargo run --locked --release --no-default-features` would describe a 50 MB/s SD interface. Use the actual host/card bus mode. SIA does not infer a rate from the card label. The variable uses the uppercase whole-device name, e.g. SIA_SDA_MBPS or SIA_NVME0N1_MBPS. Recheck overrides after changing devices. NVMe attempts automatic maximum PCIe link capacity for generations 1–5. It may need an override on virtual namespace paths, bridged or shared links. Other storage interfaces require an explicit limit. Unknown limits omit the percentage. Busy remains available.
- PCIe TX/RX use GPU perspective, maximum link generation and width, encoding overhead and short NVML samples (KB interpreted as 1024 bytes). A short sample can miss bursts. VRAM activity is a time proxy. Storage sums both directions against one interface rate. Full duplex, caching, queueing and sampling can affect interpretation. Percentage plots have a 0–100 range. High busy and low throughput warrant investigation, especially for small synchronous writes.

## Reading the other graphs

Linux pressure reports the interval share with at least one task waiting. It is system-wide. Cache and branch misses are event ratios. IPC and cache misses per thousand instructions appear numerically beside their controls in Sensors. These opt-in diagnostics use generic Linux hardware events summed across online CPUs. Some hybrid or ARM PMUs cannot provide all events or may use different cache definitions. Generic cache events may refer to a different cache than L3. Independent events may multiplex and are scaled using enabled and running times. Missing, unsupported or denied samples produce gaps. No CPU-bound breakdown is inferred.

CPU package power prefers readable Linux powercap energy counters and falls back to perf energy-pkg. A wrap or reset drops one sample. GPU watts require NVML. Pi warnings use the platform get_throttled sysfs file when exposed and the rpi_volt hwmon alarm. Firmware-only interfaces are not polled. A generic throttle flag is separate from the soft thermal limit. Earlier flags mean since boot. Header warning probes and primary status readings remain active when folded. Selection changes take effect at the next poll. Physical disk discovery repeats every ten seconds.

## Review and validation

Reviewed collector demand, clock intervals, missing readings, reset handling, descriptor lifetime, storage identity, controller scaling, settings migration and UI behavior. Changes during review included consolidating NVML utilization reads, releasing unused perf descriptors, preserving choices across layout migration, avoiding repeated readings for hidden sensors and invalidating stale card baselines. Synthetic tests include high busy with low throughput, replacement, counter resets, mixed units, pressure selection, clock/thermal flags, folding, legend clicks and font changes.

See TESTS.txt for actual results. Tests use simulated egui input and synthetic data. No live hardware validation on Aspirin or Pi, release timing, GUI screenshot inspection, permission grants or performance benchmarking was performed. ARM checking covers compilation only. Hardware-specific access, link reporting and UI sizing on real displays remain to be verified.

## Phase 2e optional Linux helper

Build as an ordinary user from the extracted directory.

    cargo build --locked --release --bins
    ./target/release/sia-perf --check
    ./target/release/sia

Add --no-default-features to the build on a Pi. The one-second check reports supported PMUs and attempts all six measurements, regardless of UI settings. A detected PMU does not imply access. Missing events, no running time, a zero denominator or denied access can produce “unavailable”. The GUI tries direct access if the optional helper is absent or fails to start.

### Optional administrator deployment

Only if counters need additional access, have the machine administrator review and install the trusted release helper. Keep SIA itself unprivileged. Do not grant the GUI, cargo or a shell any capability. The commands below are for an administrator in a trusted build directory, assuming a pre-existing, restricted group named sia-perf with the intended user as a member. Verify the destination directory is root-owned and not writable by users. Never install an unreviewed user-writable binary as privileged.

    install -D -o root -g sia-perf -m 0750 target/release/sia-perf /usr/local/libexec/sia-perf
    setcap cap_perfmon=ep /usr/local/libexec/sia-perf
    getcap /usr/local/libexec/sia-perf

Run /usr/local/libexec/sia-perf --check from the normal account after group membership is active. Restart SIA. No system-wide perf setting or background service is required. File capabilities can be blocked by mount flags, security policy or a capability bounding set. Replacing the binary normally clears its capability. To revert, stop SIA and have the administrator remove that installed helper. The package does not install or grant anything.

The helper accepts only a six-bit selection of aggregate counters on a private stdin pipe and returns six little-endian doubles (NaN for unavailable). No raw event codes, PIDs, file paths or descriptors are accepted or returned. It exits on EOF. The GUI stops it on the next sample when demand becomes zero. The GUI collects a complete reply within a 150 ms deadline, including split reads. Timeouts and broken pipes trigger direct fallback and a helper restart after 1 second. Repeated failures double the delay up to 30 seconds. Missing or inaccessible helpers are checked every 30 seconds while needed. A restarted helper needs a baseline sample before producing rates. Gaps remain visible. Failed perf opens are cached for 30 seconds. Availability of controller metadata is checked when the monitor starts. Restart after changing hardware. Single representative CPU per uncore or energy PMU only. CPU diagnostics are separately selected under Sensors and require Resource Pressure open. The cache and branch percentages represent events, distinct from PSI stall time.

Reference: https://docs.kernel.org/admin-guide/perf-security.html

Run cargo test --locked and cargo test --locked --no-default-features to include both inline Rust tests and tests/helper.rs.
