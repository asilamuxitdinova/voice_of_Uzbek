#!/usr/bin/env bash
# Try openlimi/IndexTTS-2.5-Uzbek-TTS: an Uzbek LoRA on IndexTTS-2.5 (voice cloning + emotions).
# It lives in its own folder and Python environment (third_party/index-tts-2.5, Python 3.10-3.11
# managed by uv), so the main .venv is not touched.
#
#   bash setup_indextts.sh           # stage 1: clone, install, download (several GB), then STOP
#   bash setup_indextts.sh export    # stage 2: build the Uzbek gpt.pth and switch it in
#   bash setup_indextts.sh restore   # put the original (non-Uzbek) gpt.pth back
#
# Why two stages: stage 2 runs a script from a small third-party GitHub repo and loads a pickled
# checkpoint from a new, unknown publisher. Stage 1 prints what that script does so it can be
# reviewed first (paste the output to Claude).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
TP=$ROOT/third_party
REPO=$TP/index-tts-2.5
FT=$TP/index-tts-2.5-ft
STAGE=${1:-install}

if [ "$STAGE" = "install" ]; then
  FREE_GB=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
  echo "Free disk: ${FREE_GB} GB"
  if [ "$FREE_GB" -lt 25 ]; then
    echo "Less than 25 GB free - the install and checkpoints need roughly 15 GB. Free some space first."
    exit 1
  fi
  command -v uv >/dev/null 2>&1 || { echo "uv not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

  mkdir -p "$TP"
  [ -d "$REPO" ] || git clone https://github.com/index-tts/index-tts.git "$REPO"
  [ -d "$FT" ]   || git clone https://github.com/oberkayb/index-tts-2.5-ft.git "$FT"
  echo "index-tts commit:        $(git -C "$REPO" rev-parse HEAD)"
  echo "index-tts-2.5-ft commit: $(git -C "$FT" rev-parse HEAD)"

  cd "$REPO"
  uv sync --all-extras
  uv run hf download IndexTeam/IndexTTS-2.5 --local-dir=checkpoints
  # only the files we need (the repo also holds an older 2 GB checkpoint)
  uv run hf download openlimi/IndexTTS-2.5-Uzbek-TTS \
      checkpoints/step3000.pt adapters/uz_step3000.safetensors train_args.json README.md LICENSE \
      --local-dir=uzbek
  uv pip install -r "$FT/requirements.txt"

  echo
  echo "================ REVIEW BEFORE STAGE 2 ================"
  echo "Export script: $FT/scripts/export.py ($(wc -l < "$FT/scripts/export.py") lines)"
  echo "Lines that load files, run commands or use the network:"
  grep -n -E "torch\.load|weights_only|pickle|subprocess|os\.system|eval\(|exec\(|requests|urllib|socket|http" \
      "$FT/scripts/export.py" || echo "  (none found)"
  echo "Extra packages the fine-tuning repo asked for:"
  sed 's/^/  /' "$FT/requirements.txt"
  echo "======================================================="
  echo "Paste everything from 'index-tts commit' down to here to Claude."
  echo "Then: bash setup_indextts.sh export"
  exit 0
fi

cd "$REPO"

if [ "$STAGE" = "export" ]; then
  export INDEXTTS25_REPO=$PWD
  export INDEXTTS25_MODEL_DIR=$PWD/checkpoints
  uv run python "$FT/scripts/export.py" \
      --checkpoint uzbek/checkpoints/step3000.pt \
      --output uzbek/exported/gpt.pth \
      --lang uz
  [ -f checkpoints/gpt.base.pth ] || cp checkpoints/gpt.pth checkpoints/gpt.base.pth   # keep the original
  cp uzbek/exported/gpt.pth checkpoints/gpt.pth
  echo "Uzbek gpt.pth is active (original kept as checkpoints/gpt.base.pth)."
  echo "Next:  cd $REPO && uv run python $ROOT/tts_indextts.py --ref <reference clip>"
  exit 0
fi

if [ "$STAGE" = "restore" ]; then
  cp checkpoints/gpt.base.pth checkpoints/gpt.pth
  echo "Original gpt.pth restored."
  exit 0
fi

echo "Unknown stage '$STAGE' (use: install, export, restore)"; exit 1
