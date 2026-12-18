#!/usr/bin/env bash
# Builds the KenLM language model for GigaAM's beam search. Run it in ~/voice_of_Uzbek.
#
#   bash build_lm.sh                      # ON-PREM: everything below (needs the training manifest)
#   bash build_lm.sh --tsv PATH/train.tsv # same, with the manifest somewhere else
#   bash build_lm.sh --python-only        # only the Python decoder (pyctcdecode + kenlm): on KRONK,
#                                         # or on-prem again if only that step failed
#
# 1. Installs build tools (sudo apt) and compiles KenLM's lmplz/build_binary in ~/kenlm
# 2. lm_text.py: training transcripts -> data/lm/text.txt + unigrams.txt (FLEURS dev/test removed)
# 3. 4-gram LM, single words kept, rarer longer n-grams pruned -> data/lm/uz_4gram.bin (8-bit, trie)
# 4. Installs pyctcdecode + the kenlm Python module into .venv and checks that they load the LM
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-.venv/bin/python}"
KENLM_DIR="${KENLM_DIR:-$HOME/kenlm}"
OUT=data/lm
ORDER="${ORDER:-4}"

say() { printf '\n== %s\n' "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

PYTHON_ONLY=0
if [ "${1:-}" = "--python-only" ]; then PYTHON_ONLY=1; shift; fi
[ -x "$PY" ] || die "$PY not found. Run this in ~/voice_of_Uzbek, or set PY=/path/to/python"

install_python() {
  say "Python decoder: pyctcdecode + kenlm into $PY"
  sudo apt-get install -y build-essential cmake zlib1g-dev libbz2-dev liblzma-dev git
  # pyctcdecode 0.5.0 pins numpy<2, which has no Python 3.14 build. Its code works with numpy 2,
  # so it is installed without its pins; pygtrie is its only other runtime need.
  "$PY" -m pip install "pygtrie>=2.1,<3"
  "$PY" -m pip install --no-deps "pyctcdecode==0.5.0"
  # KenLM ships python/kenlm.cpp made by an old Cython, which does not compile on Python 3.13+.
  # Make it again from kenlm.pyx with a current Cython, then build from this folder.
  [ -d "$KENLM_DIR" ] || git clone https://github.com/kpu/kenlm "$KENLM_DIR"
  "$PY" -m pip install "cython>=3.1"
  "$(dirname "$PY")/cython" --cplus "$KENLM_DIR/python/kenlm.pyx" -o "$KENLM_DIR/python/kenlm.cpp"
  "$PY" -m pip install "$KENLM_DIR"
}

check_python() {
  local lm="$1"
  say "Check: the decoder loads $lm"
  "$PY" - "$lm" <<'PY'
import os, sys, time
import numpy as np
import kenlm
from pyctcdecode import build_ctcdecoder
lm = sys.argv[1]
if not os.path.isfile(lm):
    print(f"kenlm and pyctcdecode import fine; no LM at {lm} yet (copy it here).")
    sys.exit(0)
t = time.time()
model = kenlm.Model(lm)
print(f"kenlm: order {model.order}, loaded in {time.time() - t:.1f}s")
print("score('men sizga yordam beraman') =", round(model.score("men sizga yordam beraman"), 2))
# 70 GigaAM letters + blank, like LMDecoder; random log-probs only check that decoding runs
labels = list(" 'abcdefghijklmnopqrstuvwxyz") + [chr(0x430 + i) for i in range(42)][:42] + [""]
uni = os.path.join(os.path.dirname(lm), "unigrams.txt")
words = open(uni, encoding="utf-8").read().split("\n") if os.path.isfile(uni) else None
dec = build_ctcdecoder(labels, kenlm_model_path=lm, unigrams=[w for w in words or [] if w] or None)
x = np.log(np.random.dirichlet(np.ones(len(labels)), size=100)).astype(np.float32)
t = time.time()
dec.decode(x, beam_width=32)
print(f"pyctcdecode: OK, 100 frames in {time.time() - t:.2f}s")
PY
}

if [ "$PYTHON_ONLY" = 1 ]; then
  install_python
  check_python "$OUT/uz_${ORDER}gram.bin"
  exit 0
fi

say "Build tools and KenLM ($KENLM_DIR)"
sudo apt-get install -y build-essential cmake libboost-program-options-dev libboost-system-dev \
  libboost-thread-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev git
if [ ! -x "$KENLM_DIR/build/bin/lmplz" ]; then
  [ -d "$KENLM_DIR" ] || git clone https://github.com/kpu/kenlm "$KENLM_DIR"
  # Boost 1.89+ has no separate boost_system library any more (it is header-only), but KenLM
  # still asks for it, so CMake stops. Drop it from KenLM's Boost component list.
  perl -0pi -e 's/(find_package\(Boost[^)]*?)\s+system\b/$1/g' "$KENLM_DIR/CMakeLists.txt"
  rm -rf "$KENLM_DIR/build"
  cmake -S "$KENLM_DIR" -B "$KENLM_DIR/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -Wno-dev
  cmake --build "$KENLM_DIR/build" -j "$(nproc)" --target lmplz build_binary
fi
echo "KenLM commit: $(git -C "$KENLM_DIR" rev-parse --short HEAD)"

say "Text"
"$PY" lm_text.py --out "$OUT" "$@"

say "${ORDER}-gram LM"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
PRUNE="0$(printf ' 1%.0s' $(seq 2 "$ORDER"))"   # keep every word, prune n-grams seen once
# shellcheck disable=SC2086
"$KENLM_DIR/build/bin/lmplz" -o "$ORDER" --prune $PRUNE -S 30% -T "$TMP" --discount_fallback \
  <"$OUT/text.txt" >"$TMP/lm.arpa"
"$KENLM_DIR/build/bin/build_binary" -q 8 -b 8 trie "$TMP/lm.arpa" "$OUT/uz_${ORDER}gram.bin"
ls -lh "$OUT"

install_python
check_python "$OUT/uz_${ORDER}gram.bin"

cat <<EOF

Done: $OUT/uz_${ORDER}gram.bin and $OUT/unigrams.txt
Next, choose the LM weights on FLEURS dev:
  $PY tune_lm.py --lm $OUT/uz_${ORDER}gram.bin
EOF
