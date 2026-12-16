#!/usr/bin/env bash
# Add the IndexTTS voice to the live website on kronk (the uzbek-agent service).
# Run after `bash setup_indextts.sh` and `bash setup_indextts.sh export`:
#
#   bash deploy_indextts.sh check               # only shows whether the GPU has room
#   bash deploy_indextts.sh <reference clip>    # voice service + voices on the website
#   bash deploy_indextts.sh undo                # website back to its previous voices
#
# The live website is restarted only after the voice service works. Its own service file (with the
# access code) is never edited: the voices go into a separate file that `undo` deletes.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
VOICES=${VOICES:-gapiring,gapiring-m1,girl,mms,indextts,indextts-calm}   # the first one is the agent's default voice
LLM=${LLM_MODEL:-google/gemma-4-12b-it-qat-q4_0}
NEED_MB=8000                                        # the model card says about 6 GB; keep a reserve
HEALTH=http://127.0.0.1:7861/health
UNIT=/etc/systemd/system/indextts.service
DROPIN=/etc/systemd/system/uzbek-agent.service.d/voices.conf

check_gpu() {
  echo "Loading the LLM first, so its memory is counted ..."
  curl -sf -m 300 -o /dev/null http://localhost:11435/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\": \"$LLM\", \"max_tokens\": 1, \"messages\": [{\"role\": \"user\", \"content\": \"Salom\"}]}" \
    || { echo "kronk did not answer for $LLM, so free memory can't be judged. Is kronk running?"; return 1; }
  nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
  if [ "$FREE" -lt "$NEED_MB" ]; then
    echo "NOT ENOUGH: ${FREE} MB free, IndexTTS needs about ${NEED_MB} MB. Nothing was changed."
    return 1
  fi
  echo "ENOUGH: ${FREE} MB free."
}

wait_for() {  # url, seconds, service that must stay alive
  local before; before=$(systemctl show -p NRestarts --value "$3")
  for _ in $(seq $(($2 / 3))); do
    curl -sf -m 5 -o /dev/null "$1" && return 0
    systemctl is-failed -q "$3" && return 1
    [ "$(systemctl show -p NRestarts --value "$3")" -gt "$before" ] && return 1   # it crashed
    sleep 3
  done
  return 1
}

case "${1:-}" in
  "") sed -n 2,11p "$0"; exit 1 ;;
  check) check_gpu; exit ;;
  undo)
    sudo rm -f "$DROPIN"
    sudo systemctl daemon-reload
    sudo systemctl restart uzbek-agent
    sudo systemctl disable --now indextts 2>/dev/null || true
    echo "The website is back to its previous voices; the IndexTTS service is stopped."
    exit ;;
esac

REF=$(realpath "$1")
[ -f "$REF" ] || { echo "Reference clip not found: $1"; exit 1; }
case "$REF" in *[[:space:]%\"]*) echo "Use a clip path without spaces, % or quotes."; exit 1 ;; esac
[ -f third_party/index-tts-2.5/checkpoints/gpt.base.pth ] \
  || { echo "Run first: bash setup_indextts.sh && bash setup_indextts.sh export"; exit 1; }
systemctl is-active -q indextts || check_gpu

sudo tee "$UNIT" >/dev/null <<UNITFILE
[Unit]
Description=IndexTTS Uzbek voice (local only, port 7861)
After=network-online.target

[Service]
User=$(id -un)
WorkingDirectory=$ROOT
ExecStart=$ROOT/third_party/index-tts-2.5/.venv/bin/python -u tts_indextts_server.py --ref $REF
Restart=on-failure
RestartSec=30

[Install]
WantedBy=multi-user.target
UNITFILE
sudo systemctl daemon-reload
sudo systemctl enable indextts
sudo systemctl restart indextts
echo "Starting the voice service (the first start downloads a few more GB, please wait) ..."
if ! wait_for "$HEALTH" 1800 indextts; then
  sudo journalctl -u indextts -n 30 --no-pager
  sudo systemctl disable --now indextts
  echo "The voice service did not start. The website was NOT changed. Paste the lines above to Claude."
  exit 1
fi

# After a reboot the website must wait for the voice service, or it would skip those voices.
sudo mkdir -p "$(dirname "$DROPIN")"
sudo tee "$DROPIN" >/dev/null <<DROPINFILE
[Unit]
Wants=indextts.service
After=indextts.service

[Service]
Environment=TTS_MODEL=$VOICES
ExecStartPre=/bin/bash -c 'for i in {1..20}; do curl -sf -m 2 -o /dev/null $HEALTH && exit 0; sleep 3; done; exit 0'
DROPINFILE
sudo systemctl daemon-reload
echo "Restarting the website ..."
sudo systemctl restart uzbek-agent
if ! wait_for http://127.0.0.1:7860/info 300 uzbek-agent; then
  sudo journalctl -u uzbek-agent -n 30 --no-pager
  echo "The website did not come back. Go back with: bash deploy_indextts.sh undo"
  exit 1
fi
echo "Voices on the website:"
curl -s http://127.0.0.1:7860/info; echo
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
