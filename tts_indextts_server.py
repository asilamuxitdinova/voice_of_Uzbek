"""IndexTTS-2.5 Uzbek as a small local voice service, so the demo can use it as one of its voices.

IndexTTS needs its own Python environment (3.10-3.11), so it cannot be loaded inside
agent_demo.py. This script runs in that environment, keeps the model in memory and answers
on 127.0.0.1 only:

    POST /synth   {"text": "...", "emotion": "calm"}   -> WAV audio
    GET  /health                                       -> {"ok": true}

Start it (after `bash setup_indextts.sh` and `bash setup_indextts.sh export`):

    cd ~/voice_of_Uzbek
    third_party/index-tts-2.5/.venv/bin/python tts_indextts_server.py --ref test_audios/my_voice.ogg

--ref is the voice it copies: 5-15 s of clear speech from someone who agreed to it.
Then add it to the demo's voices: TTS_MODEL=mms,girl,indextts,indextts-happy  (see agent_demo.py).
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tts_indextts import EMOTIONS, HERE, REPO, emo_vector, prepare, to_wav

MAX_CHARS = 600  # one request = one sentence or two from the demo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="reference voice clip, 5-15 s (wav/ogg/m4a/mp3)")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--strength", type=float, default=0.6, help="emotion strength")
    args = p.parse_args()

    if not os.path.isfile(os.path.join(REPO, "checkpoints", "gpt.base.pth")):
        raise SystemExit("The Uzbek weights are not switched in yet. Run: bash setup_indextts.sh export")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    ref = to_wav(args.ref, os.path.join(HERE, "results"))

    os.chdir(REPO)  # the model reads its config with paths relative to the repo
    sys.path.insert(0, REPO)
    from indextts.infer_v2_5 import IndexTTS2

    print("Loading IndexTTS-2.5 Uzbek ...", flush=True)
    tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_bf16=True)
    lock = threading.Lock()  # one sentence at a time on the GPU
    tmp_dir = tempfile.mkdtemp(prefix="indextts_")

    def synth(text: str, emotion: str) -> bytes:
        out = os.path.join(tmp_dir, f"{threading.get_ident()}.wav")
        kwargs = dict(spk_audio_prompt=ref, text=prepare(text), lang="uz", output_path=out)
        vec = emo_vector(emotion, args.strength)
        if vec is not None:
            kwargs["emo_vector"] = vec
        with lock:
            tts.infer(**kwargs)
            with open(out, "rb") as f:
                return f.read()

    t0 = time.time()
    synth("salom, sizga qanday yordam bera olaman?", "none")  # warm-up
    print(f"Warm-up sentence took {time.time() - t0:.1f}s", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def reply(self, status, body: bytes, kind: str):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, json.dumps({"ok": True, "emotions": ["none"] + EMOTIONS,
                                                   "ref": os.path.basename(args.ref)}).encode(),
                                  "application/json")
            self.send_error(404)

        def do_POST(self):
            if self.path != "/synth":
                return self.send_error(404)
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                text = str(req.get("text", "")).strip()[:MAX_CHARS]
                emotion = str(req.get("emotion", "none"))
                if not text or (emotion != "none" and emotion not in EMOTIONS):
                    return self.reply(400, b'{"error": "empty text or unknown emotion"}', "application/json")
                t = time.time()
                wav = synth(text, emotion)
                print(f"[{emotion}] {time.time() - t:.1f}s  {text[:70]}", flush=True)
                self.reply(200, wav, "audio/wav")
            except Exception as e:  # keep the service alive whatever one request does
                print(f"synth failed: {type(e).__name__}: {e}", flush=True)
                self.reply(500, json.dumps({"error": str(e)[:200]}).encode(), "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"IndexTTS voice service ready on http://127.0.0.1:{args.port} (reference: {ref}). Ctrl+C to stop.",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
