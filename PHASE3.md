# SIA Phase 3e — Local AI

Build from this directory with `cargo run --release --locked`. Add `--no-default-features` on machines without NVIDIA. The incremental patch applies to Phase 3d. The existing sia-perf helper is unchanged and optional.

Expand **Local AI (tok/s)** after Frequencies. The panel remembers its open state and trace selections. Closing it clears AI history and stops scheduling HTTP requests. An in-flight poll may finish. The other graphs continue independently. No startup probe runs while closed.

## Reading the graph

- Blue input and amber output show changes in processed prompt and decoded token counts divided by actual elapsed seconds. The checkboxes control the lines and their shared vertical scale. Both counters arrive in the same slot response. An idle slot shows zero. Missing counters, task changes, resets and long sampling gaps leave breaks. The first active sample establishes a baseline. A short prompt can finish between samples.
- Context uses the active slot's reported token count and capacity. The used percentage changes from green to yellow at 70%, amber at 90% and red at 100%. This is a snapshot. Context shifting, eviction and cache reuse affect the count. The dashboard cannot reconstruct a past truncation. The bar shows the same fraction. SIA prioritizes the active slot capacity, or a single idle slot capacity when available. Any differing router capacity is shown separately. With concurrent slots the fullest active slot is shown and live rates are omitted.
- KV formats and Flash Attention are launch arguments. GPU layers require evidence from a log. The graph never estimates placement from VRAM usage. A partial count means some layers were outside GPU offload at load time. Even a full count does not prove that every tensor or operation is on the GPU.

## Runtime and optional settings

The default is Open WebUI's llama.cpp router at 127.0.0.1:18881 with one loaded model. The panel polls /models and queries /slots for that model with autoload disabled. Start a conversation in Open WebUI to load a model. Direct single-model servers without router status, multiple loaded models, authentication and remote hosts are outside this version. Some builds may include prompt text in /slots. Responses are parsed locally and discarded. No prompts are saved. Requests use a background worker, bypass proxies, reject redirects and limit responses to 1 MiB and 450 ms per request. Slow or oversized responses can produce unavailable readings.

Optional environment variables for SIA, read on panel open:

- `SIA_LLAMA_PORT=18881` selects a different local router port.
- `SIA_LLAMA_METRICS=1` adds /metrics polling when the server already has --metrics enabled. Server average input and output rates are separate from live slot measurements. The server controls their averaging interval.
- `SIA_LLAMA_LOG=/path/to/llama.log` selects an existing readable server log. Without this setting SIA checks ~/.config/open-webui/sia-llama.log. It does not create that file or change llama.cpp settings. The last MiB is checked when the model or worker port changes. A model loading or metadata line containing the full GGUF path followed by an offloaded X/Y layers to GPU line supplies the last recorded count. Use a current log dedicated to that runtime. Historical or interleaved logs can mislead. Reopen the panel to reread it.

## Quick check on Aspirin

Open the panel with no loaded model, then send a long coding request in Open WebUI. Confirm that the model name appears and output speed settles after two active samples. Switch models and check that the previous curve remains with a labeled boundary. Collapse the panel to stop polling.

See TESTS.txt for automated checks. The local mock server exercises the router protocol without real model weights or GPU access. See PHASE2.md for system counters and optional permissions.

## Short input bursts

With both traces enabled and a positive visible output rate, SIA compares input against twice the largest visible output rate. Bursts lasting up to three seconds (50 ms timing tolerance) are excluded from autoscaling. Clipped bursts get a marker and a rounded peak rate. Nearby labels are suppressed if they would overlap. Longer bursts and other visible inputs remain in scale. Hide Output to inspect the full input range.

## Phase 3d

Display → Window (s) covers 30–4000 seconds on a logarithmic slider. History accumulates while sampling. The longer setting cannot recover samples from before startup.

For a single idle request worker, Last context shows the final reported token count or the last available sample for that model and worker. It is an estimate for planning the next message. Tools, chat history and output tokens share the budget. The server may also reuse its worker for a different conversation. A worker change clears the carried estimate.

For Aspirin, try --fit on --fit-target 1024 --fit-ctx 65536 with one parallel request and no fixed context. This changes the minimum across models. A larger minimum can move more weights onto the CPU or cause loading to fail on constrained machines. Verify after reloading. If needed, remove --fit-ctx 65536 to restore the previous automatic minimum.

For GPU layer reporting use a current, dedicated worker log. The optional llama.cpp flag --log-file requires an absolute writable path and a launcher that forwards the worker logs. A router-only log may lack the load message. Check the file for the full GGUF path followed by an offloaded X/Y layers to GPU line. Reopen Local AI after creating the log. Logs may contain sensitive details and grow over time. Remove the flag when finished.

## Phase 3e

On llama.cpp b13604 add `--models-memory-margin 1` to the router arguments to enable memory accounting. Restart and load a model. This also enables background model measurements and memory-aware eviction with a 1 MiB router margin. Keep the worker's separate fit target. Remove the flag to revert.

SIA sums CUDA model bytes and compares them with host model bytes in /models memory.effective.devices. This excludes context and compute allocations. A small host allocation is possible even with every repeating layer on the GPU. The percentage describes allocation, not execution time. Missing reports, unclassified weight buffers and unsupported devices fall back to the existing log method. No logs required for the CUDA split.
