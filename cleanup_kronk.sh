#!/usr/bin/env bash
# One-time cleanup of the cloud server "kronk" (2026-12-16). Training moved to the on-prem computer,
# so kronk only has to run the two websites: this project's demo and adaptive_mfa_project.
#
#   bash cleanup_kronk.sh          # only LISTS what would go, deletes nothing
#   bash cleanup_kronk.sh --yes    # deletes it. This can't be undone.
#
# Stays: the 6000-step checkpoint, demo_logs/, test_set/, Gemma 12B, the demo's voices and base model,
#        kronk itself, nginx, adaptive_mfa_project (code, results, models, the running website).
set -uo pipefail
APPLY=0; [ "${1:-}" = "--yes" ] && APPLY=1
case "$(hostname)" in kronk*) ;; *) echo "This is not kronk ($(hostname)). Nothing done."; exit 1;; esac
V="$HOME/voice_of_Uzbek"; M="$HOME/models"; K="$HOME/.kronk/models"; A="$HOME/adaptive_mfa_project"
HF="$V/.venv/bin/hf"

CKPT=("$V"/checkpoints/models/*6000steps*/*step=006000*.ckpt)
KEEP=("${CKPT[0]}" "$V/demo_logs" "$K/google/gemma-4-12b-it/gemma-4-12b-it-qat-q4_0.gguf" "$A/server/mfaweb" "$A/models/keystroke_typenet.json")
for k in "${KEEP[@]}"; do [ -e "$k" ] || { echo "Expected to find $k but it is missing. Nothing done."; exit 1; }; done

avail() { df -B1 --output=avail "$HOME" | tail -1 | tr -dc '0-9'; }
before=$(avail)
[ "$APPLY" = 1 ] && echo "== DELETING" || echo "== LIST ONLY, nothing is deleted. Add --yes to delete."

drop() {  # reason, then paths
  local why="$1" p; shift
  for p in "$@"; do
    [ -e "$p" ] || continue
    printf '%6s  %s  (%s)\n' "$(du -sh "$p" 2>/dev/null | cut -f1)" "${p/#$HOME/\~}" "$why"
    if [ "$APPLY" = 1 ]; then rm -rf -- "$p" || echo "   ! could not delete all of it"; fi
  done
}

echo; echo "-- Uzbek speech training (now on-prem)"
drop "public data, prepare_data.py downloads it again" "$V/data/gigaam_uz"
drop "older checkpoint, the demo uses step 6000" "$V"/checkpoints/models/*6000steps*/*step=005000*.ckpt

echo; echo "-- Other projects"
drop "results are on GitHub; trained weights in outputs/ exist ONLY here" "$HOME/comp_vision_project"
drop "study files are in ~/qlora-archive on the laptop" "$HOME/go-json-tuner"

echo; echo "-- Language models the demo doesn't use (sizes of linked pairs show twice, space counts once)"
for f in gemma-4-26B_q4_0-it gemma-4-E4B_q4_0-it Qwen2.5-7B-Instruct-Q4_K_M Qwen2.5-Coder-7B-Instruct-Q4_K_M \
         Qwen2.5-Coder-14B-Instruct-Q4_K_M qwen2.5-3b-instruct-q4_k_m SmolLM2-1.7B-Instruct-Q4_K_M \
         qwen2.5-coder-1.5b-instruct-q4_k_m qwen2.5-coder-1.5b-gojson-v1-q4_k_m qwen2.5-coder-7b-gojson-v1-q4_k_m; do
  case "$f" in *gojson*) why="merged model only here; its adapter is in the laptop archive";; *) why="can be downloaded again";; esac
  drop "$why" "$M/$f.gguf" "$K"/*/*/"$f.gguf"
done

echo; echo "-- adaptive_mfa_project leftovers (the website is a Go program and uses neither)"
drop "Python packages, can be installed again" "$A/.venv"
drop "public datasets, scripts/prepare_data.py downloads them again" "$A/data/raw"

echo; echo "-- Downloaded speech and image models from finished comparisons"
for r in model/Abduqayum/whisper-uzbek-medium-callcenter model/Kotib/uzbek_stt_v1 model/navai-uz/whisper-medium-uzbek \
         model/navai-uz/whisper-small-uzbek model/openai/whisper-large-v3-turbo model/timm/convnext_tiny.fb_in22k_ft_in1k \
         model/timm/resnet50.a1_in1k model/timm/vit_base_patch14_dinov2.lvd142m; do
  d="$HOME/.cache/huggingface/hub/models--$(echo "${r#model/}" | sed 's#/#--#')"
  [ -d "$d" ] || continue
  size=$(find "$d" -type l -exec readlink -f {} + | sort -u | tr '\n' '\0' | du -ch --files0-from=- 2>/dev/null | tail -1 | cut -f1)
  printf '%6s  %s\n' "$size" "${r#model/}"
  if [ "$APPLY" = 1 ]; then "$HF" cache rm "$r" --yes >/dev/null || echo "   ! not removed"; fi
done

echo; echo "-- Download caches"
drop "refills when needed" "$HOME/.cache/pip" "$HOME/.cache/go-build"

echo
if [ "$APPLY" = 1 ]; then
  sync; after=$(avail)
  echo "Freed $(numfmt --to=iec $((after - before))). Free now: $(numfmt --to=iec "$after")"
  for k in "${KEEP[@]}"; do [ -e "$k" ] && echo "still here: ${k/#$HOME/\~}" || echo "! MISSING: $k"; done
  echo "demo: $(systemctl is-active uzbek-agent)   MFA website: $(systemctl is-active mfa-web)"
else
  echo "Free now: $(numfmt --to=iec "$before")"
fi
