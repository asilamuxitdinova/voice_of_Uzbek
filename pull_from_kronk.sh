#!/usr/bin/env bash
# Copies the home folder of kronk to the ON-PREM computer, before cleanup_kronk.sh deletes things there.
# Run it on the on-prem computer (it connects out to kronk). It changes nothing on kronk.
#
#   bash pull_from_kronk.sh --list     # only shows how much would be copied
#   bash pull_from_kronk.sh            # copies everything, then compares every file by checksum
#   add --small to any of these        # skips what can be downloaded again from the internet
#
# If the connection drops, run the same command again: it continues where it stopped.
# Everything goes to ~/kronk_backup, so nothing already on this computer is overwritten.
set -uo pipefail
HOST="${KRONK:-asila@35.253.40.7}"; DEST="${DEST:-$HOME/kronk_backup}"
LIST=0; SMALL=0
for a in "$@"; do case "$a" in --list) LIST=1;; --small) SMALL=1;; *) echo "Unknown option: $a"; exit 1;; esac; done
case "$(hostname)" in kronk*) echo "Run this on the on-prem computer, not on kronk."; exit 1;; esac
command -v rsync >/dev/null || { echo "rsync is missing: sudo apt install -y rsync"; exit 1; }

# Left out: Python packages and caches (made again by each setup script), kronk's running database,
# and keys and tokens, which should not be copied around.
SKIP=(--exclude='.venv/' --exclude='.venv-*/' --exclude='__pycache__/' --exclude='/.cache/pip/' --exclude='/.cache/uv/'
      --exclude='/.cache/go-build/' --exclude='/go/pkg/' --exclude='/.local/share/uv/' --exclude='/snap/' --exclude='/.kronk/badger/'
      --exclude='/.kronk/keys/' --exclude='/.ssh/' --exclude='/.config/' --exclude='/.cache/huggingface/token'
      --exclude='/.cache/huggingface/stored_tokens' --exclude='/.*history' --exclude='/.lesshst')
[ "$SMALL" = 1 ] && SKIP+=(--exclude='/voice_of_Uzbek/data/' --exclude='/comp_vision_project/data/' --exclude='/adaptive_mfa_project/data/raw/'
      --exclude='/.cache/' --include='*gojson*.gguf' --include='/go-json-tuner/*.gguf' --exclude='*.gguf')
COPY=(rsync -aH "${SKIP[@]}" "$HOST:./")

if [ "$LIST" = 1 ]; then
  "${COPY[@]}" "$DEST/" -n --stats | grep -E "Number of regular files transferred|Total transferred file size"
  exit "${PIPESTATUS[0]}"
fi

mkdir -p "$DEST" && chmod 700 "$DEST" || exit 1     # customer calls and testers' voices are in here
need=$("${COPY[@]}" "$DEST/" -n --stats | awk -F: '/Total transferred file size/ {gsub(/[^0-9]/,"",$2); print $2}')
have=$(df -B1 --output=avail "$DEST" | tail -1 | tr -dc '0-9')
[ -n "$need" ] || { echo "Could not read kronk. Check: ssh $HOST"; exit 1; }
echo "To copy: $(numfmt --to=iec "$need"). Free here: $(numfmt --to=iec "$have")."
[ "$have" -gt $((need + 20000000000)) ] || { echo "Not enough free space here."; exit 1; }

"${COPY[@]}" "$DEST/" --partial --info=progress2 || { echo; echo "Copy stopped early. Run the same command again."; exit 1; }

echo; echo "Copied. Comparing every file by checksum (takes a while, prints nothing until done) ..."
diff=$("${COPY[@]}" "$DEST/" -nc --itemize-changes) || { echo "The comparison failed. Run the same command again."; exit 1; }
bad=$(printf '%s\n' "$diff" | grep -E '^(>f|cL|h[fL]|cd)' || true)
if [ -z "$bad" ]; then
  echo "ALL FILES MATCH. Copy: $DEST ($(du -sh "$DEST" | cut -f1))"
else
  echo "These differ or are missing (demo_logs can change while people use the website):"
  printf '%s\n' "$bad" | head -20
  echo "Run the same command again before cleaning kronk."
  exit 1
fi
