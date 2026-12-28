#!/usr/bin/env bash
# One-time setup for compare_stt_ru.py. Run ON-PREM from the repo root (not on kronk):
#
#   bash setup_stt_ru.sh
#
# The new GigaAM models need transformers 4, our own model runs on transformers 5. So this makes a small
# second environment, .venv-stt2, that uses everything from .venv except what is installed here on top.
# .venv itself is not changed. Safe to run again. Models are pinned to the versions checked on 2026-12-28.
set -euo pipefail
cd "$(dirname "$0")"
case "$(hostname)" in kronk*) echo "Run this on the on-prem computer, not on kronk."; exit 1;; esac
[ -x .venv/bin/python ] || { echo "No .venv here. Run setup.sh first."; exit 1; }

TONE=3c5b6c015038173840e62cea99e10cdb1c759116   # T-one code, Apache-2.0

echo "== Second environment"
PYTHONPATH="" .venv/bin/python -m venv .venv-stt2
MAIN=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
SECOND=$(.venv-stt2/bin/python -c 'import site; print(site.getsitepackages()[0])')
echo "$MAIN" > "$SECOND/main_env.pth"
# pip may warn about packages in .venv that want newer versions: harmless, those keep using .venv
.venv-stt2/bin/pip install -q "transformers>=4.57,<5" "huggingface-hub<1" onnxruntime
.venv-stt2/bin/pip install -q --no-deps "https://github.com/voicekit-team/T-one/archive/$TONE.zip"

echo "== Models and Russian test clips (about 8 GB on the first run)"
PIDS=()
for item in v2 v4 tone fleurs; do
  .venv-stt2/bin/python compare_stt_ru.py --download "$item" & PIDS+=($!)
done
FAILED=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=1; done
[ "$FAILED" = 0 ] || { echo "A download failed. Run this again, it continues where it stopped."; exit 1; }

.venv-stt2/bin/python - <<'EOF'
import onnxruntime, torch, transformers
assert transformers.__version__.startswith("4."), transformers.__version__
print("OK: transformers", transformers.__version__, "| onnxruntime", onnxruntime.__version__,
      "| CUDA", torch.cuda.is_available())
EOF
.venv/bin/python -c 'import transformers; print("Main environment still has transformers", transformers.__version__)'
echo
echo "Quick check:  .venv/bin/python compare_stt_ru.py --n 3"
echo "Full test:    .venv/bin/python compare_stt_ru.py"
