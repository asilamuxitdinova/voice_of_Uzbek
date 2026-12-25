#!/usr/bin/env bash
# Build TinyASR (Telegram's open speech-to-text, GPL-3.0) for compare_tinyasr.py. Run ON-PREM, not on kronk.
#
#   bash setup_tinyasr.sh
#
# Downloads only the library source, the Uzbek model (34 MB) and the voice detector, at a fixed commit,
# into third_party/tinyasr (not in git), and builds a shared library that Python can call.
# Needs git and Rust 1.89 or newer. The library has no other dependencies and runs on the CPU.
set -euo pipefail
cd "$(dirname "$0")"

REPO=https://github.com/dkaraush/tinyasr.git
COMMIT=b96f6cd1c8d98f86b74098f58cad70a89b64b7c6   # 2026-12-22
DIR=third_party/tinyasr

if ! command -v cargo >/dev/null 2>&1; then
  echo "Rust is missing. Install it, then run this again:  sudo apt install -y cargo"
  exit 1
fi
RUST=$(rustc --version | awk '{print $2}')
if [ "$(printf '%s\n1.89.0\n' "$RUST" | sort -V | head -1)" != "1.89.0" ]; then
  echo "Rust $RUST is too old, 1.89 or newer is needed."
  exit 1
fi

if [ ! -d "$DIR/.git" ]; then
  git clone --filter=blob:none --no-checkout "$REPO" "$DIR"
fi
# only the files we need: the repository holds 38 language packs (1.3 GB)
git -C "$DIR" sparse-checkout set --no-cone '/Cargo.toml' '/LICENSE' '/README.md' '/src/' '/include/' \
  '/models/uz.tzf.gz' '/models/silero_vad.onnx.gz'
git -C "$DIR" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$DIR" fetch origin "$COMMIT"
git -C "$DIR" checkout -q --detach "$COMMIT"

for f in uz.tzf silero_vad.onnx; do
  gunzip -kfc "$DIR/models/$f.gz" > "$DIR/models/$f"
done

# the project only builds a static library by default; Python needs a shared one
(cd "$DIR" && cargo rustc --release --lib --features c-api --crate-type cdylib)

ls -lh "$DIR/target/release/libtinyasr.so" "$DIR/models/uz.tzf" "$DIR/models/silero_vad.onnx"
echo "Done. Next:  python compare_tinyasr.py"
