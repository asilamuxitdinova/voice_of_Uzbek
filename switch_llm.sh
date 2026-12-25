#!/usr/bin/env bash
# Choose the live demo's LLM on kronk. The STT, voices, logs and the other website are not touched.
#
#   bash switch_llm.sh neuron    # NeuronAI-Uzbek (neuron_server.py, new service "uzbek-llm")
#   bash switch_llm.sh gemma     # back to Gemma 4 12B on Kronk
#   bash switch_llm.sh status
#
# Both do not fit on the 23 GB GPU together, so the other one must be stopped first; the script checks
# that and changes nothing until there is room. Switching restarts the demo (about a minute).
set -euo pipefail
cd "$(dirname "$0")"
REPO="$PWD"
DROPIN=/etc/systemd/system/uzbek-agent.service.d/40-llm.conf
UNIT=/etc/systemd/system/uzbek-llm.service
NEED_MB=10000

answers() { curl -sf -m 5 "http://localhost:$1/v1/models" >/dev/null; }

status() {
  echo "uzbek-agent: $(systemctl is-active uzbek-agent || true)   uzbek-llm (NeuronAI): $(systemctl is-active uzbek-llm 2>/dev/null || true)"
  if answers 11435; then echo "Kronk server: running"; else echo "Kronk server: stopped"; fi
  curl -s -m 5 http://localhost:7860/info | python3 -c 'import json,sys; print("Live demo uses:", json.load(sys.stdin)["llm"])' \
    || echo "The demo is not answering (still starting?)"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
}

case "${1:-}" in
neuron)
  .venv/bin/python neuron_server.py --download-only
  if ! systemctl is-active -q uzbek-llm; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -lt "$NEED_MB" ]; then
      echo
      echo "Only $free MB of GPU memory is free, $NEED_MB is needed. Nothing was changed."
      echo "Stop Kronk (it holds Gemma):  tmux attach -t kronk   then Ctrl+C, then Ctrl+B and D to leave."
      echo "Then run this again. The demo can't answer in between, its STT and TTS pages still work."
      exit 1
    fi
    sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=NeuronAI-Uzbek LLM for the voice demo
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$REPO
ExecStart=$REPO/.venv/bin/python neuron_server.py
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable --now uzbek-llm
  fi
  echo "Waiting for the model ..."
  for _ in $(seq 60); do answers 11436 && break; sleep 5; done
  if ! answers 11436; then
    echo "It did not start. The demo's settings were not changed. Log:"
    journalctl -u uzbek-llm -n 20 --no-pager || true
    echo "Back to Gemma: start Kronk in its tmux window (kronk server start), then: bash switch_llm.sh gemma"
    exit 1
  fi
  printf '[Service]\nEnvironment=LLM_BASE_URL=http://localhost:11436/v1 LLM_MODEL=NeuronUz/NeuronAI-Uzbek\n' \
    | sudo tee "$DROPIN" >/dev/null
  ;;
gemma)
  if ! answers 11435; then
    echo "Start Kronk first:  tmux attach -t kronk   then: kronk server start   then Ctrl+B and D."
    echo "Nothing was changed."
    exit 1
  fi
  if [ -f "$UNIT" ]; then sudo systemctl disable --now uzbek-llm; fi
  sudo rm -f "$DROPIN"
  ;;
status) status; exit 0 ;;
*) sed -n '2,10p' "$0"; exit 1 ;;
esac

sudo systemctl daemon-reload
sudo systemctl restart uzbek-agent
echo "Restarting the demo ..."
for _ in $(seq 36); do curl -sf -m 3 http://localhost:7860/info >/dev/null && break; sleep 5; done
status
