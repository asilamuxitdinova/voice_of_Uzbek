#!/usr/bin/env bash
# Download the candidate LLMs, then run driver_test.py on each. ON-PREM only (needs up to ~20 GB of GPU
# per model and 61 GB of disk in total). The demo on the cloud server is not touched.
#
#   bash test_llms.sh                    # all five
#   bash test_llms.sh gemma12 gemma26    # some of them: gemma12 gemma26 gemma31 gemma4b qwen27
#
# It starts its own Kronk with small, equal settings and stops it at the end. All models are
# Apache-2.0. Run it again after a break: finished downloads are kept.
set -euo pipefail
cd "$(dirname "$0")"
PORT=11435
DL="$HOME/llm_downloads"; MODELS="$HOME/.kronk/models"; LOG="$HOME/llm_test_kronk.log"
KRONK="$(command -v kronk || echo "$HOME/go/bin/kronk")"
[ -n "${VIRTUAL_ENV:-}" ] || source .venv/bin/activate

# short name -> repository | revision | file | folder under ~/.kronk/models | id in Kronk
info() {
  case "$1" in
    gemma12) echo "google/gemma-4-12B-it-qat-q4_0-gguf|29d097773436b69ff9feafd636ab4cf873786537|gemma-4-12b-it-qat-q4_0.gguf|google/gemma-4-12b-it|google/gemma-4-12b-it-qat-q4_0" ;;
    gemma26) echo "google/gemma-4-26B-A4B-it-qat-q4_0-gguf|d1c082be9cf3c8a514acf63b8761f4b41935842e|gemma-4-26B_q4_0-it.gguf|google/gemma-4-26b-it|google/gemma-4-26B_q4_0-it" ;;
    gemma31) echo "google/gemma-4-31B-it-qat-q4_0-gguf|59dde24573e7e61570dba08b18a2e1fe246955ed|gemma-4-31B_q4_0-it.gguf|google/gemma-4-31b-it|google/gemma-4-31B_q4_0-it" ;;
    gemma4b) echo "google/gemma-4-E4B-it-qat-q4_0-gguf|4b4a2c1d584be7264f87aac328a1bc739ce81b6c|gemma-4-E4B_q4_0-it.gguf|google/gemma-4-e4b-it|google/gemma-4-E4B_q4_0-it" ;;
    qwen27)  echo "unsloth/Qwen3.8-27B-GGUF|4af51b3542f775b0a8e4b310bfb3f17e01c306c9|Qwen3.8-27B-UD-Q4_K_M.gguf|unsloth/qwen3.8-27b|unsloth/Qwen3.8-27B-UD-Q4_K_M" ;;
    *) echo "Unknown model '$1'. Use: gemma12 gemma26 gemma31 gemma4b qwen27" >&2; return 1 ;;
  esac
}

names=("$@"); [ "$#" -gt 0 ] || names=(gemma12 gemma26 gemma31 gemma4b qwen27)
for n in "${names[@]}"; do info "$n" >/dev/null; done

if curl -s -m 3 "http://localhost:$PORT/v1/models" >/dev/null; then
  echo "Something already answers on port $PORT (another Kronk?). Stop it first, then run this again."
  exit 1
fi
free=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
[ "$free" -ge 80 ] || { echo "Only $free GB of disk is free, 80 is needed."; exit 1; }

echo "== Downloading (side by side; finished files are skipped)"
mkdir -p "$DL"; pids=()
for n in "${names[@]}"; do
  IFS='|' read -r repo rev file _ _ <<<"$(info "$n")"
  hf download "$repo" "$file" --revision "$rev" --local-dir "$DL/$n" >"$DL/$n.log" 2>&1 & pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "   ${names[$i]}: ready"
  else echo "   ${names[$i]}: FAILED"; tail -3 "$DL/${names[$i]}.log"; failed=1; fi
done
[ "$failed" = 0 ] || { echo "Run this again to continue the download."; exit 1; }

ids=(); config="$DL/kronk_test.yaml"
printf 'version: 2\nkms: {}\nmodels:\n' >"$config"
for n in "${names[@]}"; do
  IFS='|' read -r _ _ file dir id <<<"$(info "$n")"
  mkdir -p "$MODELS/$dir"
  [ -e "$MODELS/$dir/$file" ] || ln "$DL/$n/$file" "$MODELS/$dir/$file"   # hard link: no extra space
  printf '  %s:\n    context-window: 8192\n    nseq-max: 1\n' "$id" >>"$config"   # what a phone call needs
  ids+=("$id")
done
printf 'bucky-models: {}\nmalina-models: {}\n' >>"$config"
"$KRONK" model index --local >/dev/null

echo "== Starting Kronk (log: $LOG)"
"$KRONK" server start --model-config-file "$config" >"$LOG" 2>&1 & server=$!
trap 'kill "$server" 2>/dev/null; wait "$server" 2>/dev/null || true' EXIT
for _ in $(seq 60); do
  curl -s -m 3 "http://localhost:$PORT/v1/models" >/dev/null && break
  kill -0 "$server" 2>/dev/null || { echo "Kronk stopped:"; tail -15 "$LOG"; exit 1; }
  sleep 2
done
python driver_test.py "${ids[@]}"
