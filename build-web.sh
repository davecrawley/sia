#!/bin/sh
set -eu
cd "$(dirname "$0")"
cargo build --locked --target wasm32-unknown-unknown --no-default-features --lib --release
wasm-bindgen --target web --no-typescript --out-dir web --out-name viewer "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/sia.wasm"
gzip -n -9 -f web/viewer_bg.wasm
gzip -n -9 -f web/viewer.js
