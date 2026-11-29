#!/usr/bin/env bash
# Build Dub Studio on macOS or Linux.
#
#   bash scripts/build-unix.sh           # release binary
#   bash scripts/build-unix.sh --debug   # fast debug build
#
# The UI is pure Rust (eframe), so this is a plain cargo build — no bundler,
# no WebView. Packaging (.dmg/.deb/.AppImage) is not wired up yet.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--debug" ]; then
  cargo build
  echo "Binary: target/debug/audio8-dub-app"
else
  cargo build --release
  echo "Binary: target/release/audio8-dub-app"
fi
