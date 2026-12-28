#!/usr/bin/env bash
# Choose the live demo's LLM. Run ON KRONK, when nobody is testing. STT, voices, logs and the other
# website are not touched.
#
#   bash switch_llm.sh gemma26   # main: Gemma 4 26B, fallback: Qwen3.8 27B
#   bash switch_llm.sh qwen      # Qwen3.8 27B only (switch by hand if Gemma 26B misbehaves)
#   bash switch_llm.sh gemma12   # back to Gemma 4 12B, as before 2026-12-28
#   bash switch_llm.sh status
#
# The 23 GB GPU holds one of these at a time: Kronk unloads the idle one when the other is needed.
# Both new models are tried first, and the demo is only changed if they answer.
set -euo pipefail
cd "$(dirname "$0")"
DROPIN=/etc/systemd/system/uzbek-agent.service.d/40-llm.conf
API=http://localhost:11435/v1
MODELS="$HOME/.kronk/models"; CONFIG="$MODELS/model_config.yaml"; DL="$HOME/llm_downloads"
KRONK="$(command -v kronk || echo "$HOME/go/bin/kronk")"
GEMMA26=google/gemma-4-26B_q4_0-it
QWEN=unsloth/Qwen3.8-27B-UD-Q4_K_M
RESTART_KRONK="Restart Kronk in its tmux window: Ctrl+C, then: kronk server start   (leave with Ctrl+B, then D)"

status() {
  echo "uzbek-agent: $(systemctl is-active uzbek-agent || true)"
  grep -h '^Environment' "$DROPIN" 2>/dev/null || echo "LLM setting: the default, Gemma 4 12B"
  curl -s -m 5 http://localhost:7860/info | python3 -c 'import json,sys; print("Live demo uses:", json.load(sys.stdin)["llm"])' \
    || echo "The demo is not answering (still starting?)"
  "$KRONK" model ps 2>/dev/null | tail -n +2 || echo "Kronk is not answering"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
}

fetch() {  # repository, revision, file, folder under ~/.kronk/models
  [ -e "$MODELS/$4/$3" ] && return 0
  .venv/bin/hf download "$1" "$3" --revision "$2" --local-dir "$DL/$(basename "$4")" >/dev/null
  mkdir -p "$MODELS/$4"
  ln "$DL/$(basename "$4")/$3" "$MODELS/$4/$3"   # hard link: no extra space
}

prepare() {
  local free p1 p2 pid started
  free=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
  [ "$free" -ge 40 ] || { echo "Only $free GB of disk is free, 40 is needed."; exit 1; }
  echo "== Models (31 GB on the first run; the demo keeps working meanwhile)"
  fetch google/gemma-4-26B-A4B-it-qat-q4_0-gguf d1c082be9cf3c8a514acf63b8761f4b41935842e \
    gemma-4-26B_q4_0-it.gguf google/gemma-4-26b-it & p1=$!
  fetch unsloth/Qwen3.8-27B-GGUF 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 \
    Qwen3.8-27B-UD-Q4_K_M.gguf unsloth/qwen3.8-27b & p2=$!
  wait "$p1" || { echo "Gemma 26B download failed. Run this again."; exit 1; }
  wait "$p2" || { echo "Qwen download failed. Run this again."; exit 1; }

  # A phone call needs a short memory. Without this limit Kronk would fill the GPU the STT also uses.
  python3 - "$CONFIG" "$GEMMA26" "$QWEN" <<'EOF'
import re, shutil, sys
path, *ids = sys.argv[1:]
text = open(path, encoding="utf-8").read()
new = [i for i in ids if not re.search(rf"^  {re.escape(i)}:", text, re.M)]
if new:
    if len(re.findall(r"^models:[ \t]*$", text, re.M)) != 1:
        raise SystemExit(f"Unexpected format of {path}: nothing was changed. Send this message to Claude.")
    shutil.copy(path, path + ".bak-switch_llm")
    block = "".join(f"  {i}:\n    context-window: 8192\n    nseq-max: 1\n" for i in new)
    text = re.sub(r"^models:[ \t]*$", lambda m: "models:\n  # voice demo (switch_llm.sh)\n" + block.rstrip("\n"),
                  text, count=1, flags=re.M)
    open(path, "w", encoding="utf-8").write(text)
    print("   Memory limits added to model_config.yaml")
EOF
  "$KRONK" model index --local >/dev/null

  pid=$(pgrep -x kronk | head -1 || true)
  [ -n "$pid" ] || { echo; echo "Kronk is not running. Start it in tmux (kronk server start), then run this again."; exit 1; }
  started=$(( $(date +%s) - $(ps -o etimes= -p "$pid") ))
  if [ "$started" -le "$(stat -c %Y "$CONFIG")" ]; then
    echo; echo "Kronk has to read the new settings. The live demo was not changed."
    echo "$RESTART_KRONK"
    echo "Then run this again."
    exit 1
  fi
}

try_model() {
  echo "== Trying $1 (loading can take a few minutes)"
  .venv/bin/python - "$API" "$1" <<'EOF'
import sys, time
from llm_baseline import chat
base, model = sys.argv[1:]
ask = [{"role": "user", "content": "Salom! Bir gap bilan javob bering: O'zbekiston poytaxti qaysi shahar?"}]
for label in ("with loading", "loaded"):
    t = time.time()
    try:
        answer, _ = chat(base, model, ask, 60)
    except Exception as e:
        raise SystemExit(f"   FAILED: {e}")
    if not answer:
        raise SystemExit("   FAILED: empty answer")
    print(f"   {time.time() - t:5.1f} s ({label}): {answer}")
EOF
  echo "   GPU memory: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
}

setting() { printf '[Service]\nEnvironment=%s\n' "$1" | sudo tee "$DROPIN" >/dev/null; }
failed() { echo "The demo's settings were not changed. Send this output to Claude."; exit 1; }

case "${1:-}" in
gemma26)
  prepare
  try_model "$QWEN" || failed      # first, so that the main model is the one left in memory
  try_model "$GEMMA26" || failed
  setting "LLM_MODEL=$GEMMA26 LLM_FALLBACK=$QWEN" ;;
qwen)
  prepare
  try_model "$QWEN" || failed
  setting "LLM_MODEL=$QWEN" ;;
gemma12) sudo rm -f "$DROPIN" ;;
status) status; exit 0 ;;
*) sed -n '2,12p' "$0"; exit 1 ;;
esac

sudo systemctl daemon-reload
sudo systemctl restart uzbek-agent
echo "== Restarting the demo"
sleep 5
for _ in $(seq 36); do curl -sf -m 3 http://localhost:7860/info >/dev/null && break; sleep 5; done
status
