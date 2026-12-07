"""Demo: a simple Uzbek voice agent in the browser.

Press the microphone button, ask something in Uzbek, hear the answer.
    speech -> ASR (GigaAM) -> LLM (kronk) -> TTS -> speech

On the server (kronk must be running, venv active; run it inside tmux):
    python agent_demo.py
    python agent_demo.py --llm google/gemma-4-E4B_q4_0-it          # another LLM
    python agent_demo.py --asr-model ai-sage/GigaAM-Multilingual   # another ASR (default: newest
                                                                   # fine-tuned checkpoint)
On your PC (browsers only allow the microphone on localhost or https, so tunnel the port):
    ssh -L 7860:localhost:7860 kronk
    then open http://localhost:7860

Uses only the Python standard library for the web part - nothing new to install.
To show an improved model later: stop the demo (Ctrl+C) and start it with the new --asr-model /
--llm. The page shows which models are running.
"""
import argparse
import base64
import glob
import io
import json
import os
import re
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests
import soundfile as sf

from asr_baseline import load_asr, load_audio, transcribe
from llm_baseline import chat
from tts_baseline import UzbekTTS
from uz_text import numbers_to_words

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_ASR = "ai-sage/GigaAM-Multilingual"
MAX_UPLOAD = 25 * 1024 * 1024
MAX_TURNS = 6  # question/answer pairs remembered per conversation

SYSTEM = (
    "Siz o'zbek tilida gaplashadigan ovozli yordamchisiz. Faqat o'zbek tilida, lotin yozuvida "
    "javob bering. Javobingiz ovoz chiqarib o'qiladi: bir-uch gapdan oshmasin, sodda va "
    "do'stona bo'lsin. Ro'yxat, jadval, qavs, yulduzcha va boshqa maxsus belgilarni ishlatmang. "
    "Agar savol tushunarsiz bo'lsa, muloyimlik bilan qaytadan so'rang."
)
NOT_HEARD = "Kechirasiz, eshitmadim. Iltimos, qaytadan ayting."


def newest_checkpoint():
    """Newest fine-tuned GigaAM checkpoint (trial runs excluded), or None."""
    files = [f for f in glob.glob(os.path.join(HERE, "checkpoints", "models", "*", "*.ckpt"))
             if "_100steps_" not in f]
    return max(files, key=os.path.getmtime) if files else None


def clean_for_speech(text: str) -> str:
    """LLM answer -> plain sentences the voice can read (no markdown, digits as words)."""
    text = re.sub(r"[*_#`>|\[\](){}]", " ", text)
    text = numbers_to_words(text)
    return re.sub(r"\s+", " ", text).strip()


class Agent:
    def __init__(self, asr_model: str, llm: str, base_url: str, max_tokens: int):
        self.asr_name, self.llm, self.base, self.max_tokens = asr_model, llm, base_url.rstrip("/"), max_tokens
        print(f"Loading ASR: {asr_model}", flush=True)
        self.asr = load_asr(asr_model)
        print("Loading TTS ...", flush=True)
        self.tts = UzbekTTS()
        self.lock = threading.Lock()  # one request at a time on the GPU
        self.history = {}             # session id -> [messages]
        self.tts.synth("salom")       # warm-up

    def info(self):
        asr = self.asr_name
        if asr.endswith(".ckpt"):
            step = re.search(r"step=0*(\d+)", asr)
            asr = "GigaAM (fine-tuned" + (f", {step.group(1)} steps)" if step else ")")
        return {"asr": asr, "llm": self.llm, "tts": "MMS Uzbek"}

    def speak(self, text: str):
        """Text -> (wav bytes as base64, sample rate). Sentence by sentence: steadier on long text."""
        import numpy as np

        parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if re.search(r"\w", p)]
        chunks = []
        for part in parts or [text]:
            try:
                wav, _ = self.tts.synth(part)
            except ValueError:  # nothing readable in this piece
                continue
            chunks += [wav, np.zeros(int(self.tts.sr * 0.15), dtype=wav.dtype)]
        if not chunks:
            return None
        buf = io.BytesIO()
        sf.write(buf, np.concatenate(chunks), self.tts.sr, format="WAV", subtype="PCM_16")
        return base64.b64encode(buf.getvalue()).decode()

    def answer(self, session: str, question: str, timings: dict):
        t0 = time.time()
        if not question.strip():
            reply = NOT_HEARD
        else:
            past = self.history.setdefault(session, [])
            messages = [{"role": "system", "content": SYSTEM}] + past + [{"role": "user", "content": question}]
            reply, _ = chat(self.base, self.llm, messages, self.max_tokens)
            reply = clean_for_speech(reply) or NOT_HEARD
            past += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
            del past[:-2 * MAX_TURNS]
        t1 = time.time()
        audio = self.speak(reply)
        timings.update(llm=round(t1 - t0, 2), tts=round(time.time() - t1, 2))
        return {"question": question, "answer": reply, "audio": audio, "timings": timings}

    def from_audio(self, session: str, data: bytes, suffix: str):
        with self.lock:
            with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                tmp.write(data)
                tmp.flush()
                array, sr = load_audio(tmp.name)
            if len(array) < sr * 0.3:
                raise ValueError("Yozuv juda qisqa. Tugmani bosib, savolingizni ayting.")
            t0 = time.time()
            question = transcribe(self.asr, array, sr, 1)
            timings = {"audio": round(len(array) / sr, 1), "asr": round(time.time() - t0, 2)}
            return self.answer(session, question, timings)

    def from_text(self, session: str, text: str):
        with self.lock:
            return self.answer(session, text.strip(), {"asr": 0.0})


SUFFIX = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/wav": ".wav",
          "audio/x-wav": ".wav", "audio/mpeg": ".mp3", "audio/aac": ".aac"}


def make_handler(agent: Agent):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quieter log: one line per talk request, printed below
            pass

        def send_json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/info":
                return self.send_json(agent.info())
            if self.path in ("/", "/index.html"):
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            self.send_error(404)

        def do_POST(self):
            session = re.sub(r"[^\w-]", "", self.headers.get("X-Session", ""))[:40] or "default"
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD:
                return self.send_json({"error": "Yozuv juda katta."}, 413)
            data = self.rfile.read(length)
            try:
                if self.path == "/reset":
                    agent.history.pop(session, None)
                    return self.send_json({"ok": True})
                if self.path == "/talk":
                    kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    result = agent.from_audio(session, data, SUFFIX.get(kind, ".webm"))
                elif self.path == "/text":
                    result = agent.from_text(session, json.loads(data or b"{}").get("text", ""))
                else:
                    return self.send_error(404)
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except requests.RequestException as e:
                print(f"LLM request failed: {e}", flush=True)
                return self.send_json({"error": "LLM serveriga ulanib bo'lmadi (kronk ishlayaptimi?)."}, 502)
            except (Exception, SystemExit) as e:  # load_audio raises SystemExit on undecodable audio
                print(f"Request failed: {type(e).__name__}: {e}", flush=True)
                return self.send_json({"error": "Xatolik yuz berdi. Qaytadan urinib ko'ring."}, 500)
            t = result["timings"]
            print(f"Q: {result['question']}\nA: {result['answer']}\n   "
                  f"ASR {t.get('asr')}s | LLM {t.get('llm')}s | TTS {t.get('tts')}s", flush=True)
            self.send_json(result)

    return Handler


PAGE = r"""<!doctype html>
<html lang="uz">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>O'zbek ovozli yordamchi</title>
<style>
  :root { --bg:#f6f4ef; --card:#ffffff; --ink:#1d2330; --muted:#6b7280; --line:#e4e0d6;
          --accent:#0f766e; --accent-ink:#ffffff; --user:#e7f3f1; --rec:#c2410c; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14171c; --card:#1d2128; --ink:#e8eaee; --muted:#9aa3b2; --line:#2c323c;
            --accent:#2dd4bf; --accent-ink:#06201d; --user:#1f3a37; --rec:#fb923c; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 720px; margin: 0 auto; padding: 24px 16px 200px; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; letter-spacing: -0.01em; }
  .sub { color: var(--muted); margin: 0 0 20px; }
  .models { display:flex; flex-wrap:wrap; gap:8px; margin-bottom: 20px; }
  .chip { border:1px solid var(--line); background:var(--card); border-radius:999px;
          padding:4px 12px; font-size:.82rem; color:var(--muted); }
  .chip b { color: var(--ink); font-weight: 600; }
  #log { display:flex; flex-direction:column; gap:12px; }
  .msg { max-width: 85%; padding: 10px 14px; border-radius: 16px; border:1px solid var(--line);
         background: var(--card); overflow-wrap: anywhere; }
  .msg.user { align-self:flex-end; background: var(--user); border-color: transparent; }
  .msg .who { display:block; font-size:.72rem; text-transform:uppercase; letter-spacing:.06em;
              color: var(--muted); margin-bottom:2px; }
  .msg .time { display:block; font-size:.75rem; color: var(--muted); margin-top:6px;
               font-variant-numeric: tabular-nums; }
  .msg button.replay { margin-top:6px; background:none; border:1px solid var(--line); color:var(--ink);
               border-radius:999px; padding:2px 10px; font-size:.8rem; cursor:pointer; }
  .empty { color: var(--muted); text-align:center; padding: 40px 0; }
  .bar { position:fixed; left:0; right:0; bottom:0; background:var(--bg); border-top:1px solid var(--line);
         padding: 14px 16px 18px; }
  .bar-in { max-width:720px; margin:0 auto; display:flex; flex-direction:column; align-items:center; gap:10px; }
  #mic { width:76px; height:76px; border-radius:50%; border:none; cursor:pointer;
         background:var(--accent); color:var(--accent-ink); display:grid; place-items:center;
         transition: transform .12s ease, background .12s ease; }
  #mic:hover { transform: scale(1.04); }
  #mic:focus-visible, button:focus-visible, input:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }
  #mic.rec { background: var(--rec); animation: pulse 1.2s ease-in-out infinite; }
  #mic:disabled { opacity:.5; cursor: wait; }
  @keyframes pulse { 50% { transform: scale(1.08); } }
  @media (prefers-reduced-motion: reduce) { #mic.rec { animation:none; } #mic { transition:none; } }
  #status { color: var(--muted); font-size:.9rem; min-height: 1.4em; text-align:center; }
  form { display:flex; gap:8px; width:100%; }
  input[type=text] { flex:1; min-width:0; padding:9px 12px; border-radius:10px; border:1px solid var(--line);
         background:var(--card); color:var(--ink); font:inherit; }
  .btn { padding:9px 14px; border-radius:10px; border:1px solid var(--line); background:var(--card);
         color:var(--ink); font:inherit; cursor:pointer; white-space:nowrap; }
</style>
</head>
<body>
<main>
  <h1>O'zbek ovozli yordamchi</h1>
  <p class="sub">Mikrofon tugmasini bosing, savolingizni o'zbek tilida ayting, yana bir marta bosing.</p>
  <div class="models" id="models"></div>
  <div id="log"><div class="empty" id="empty">Suhbat hali boshlanmadi.</div></div>
</main>
<div class="bar"><div class="bar-in">
  <button id="mic" aria-label="Gapirishni boshlash">
    <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
         stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v3"/></svg>
  </button>
  <div id="status" role="status" aria-live="polite">Tayyor</div>
  <form id="form">
    <input type="text" id="text" placeholder="Yoki savolni yozing..." autocomplete="off" aria-label="Savolni yozing">
    <button class="btn" type="submit">Yuborish</button>
    <button class="btn" type="button" id="reset">Yangi suhbat</button>
  </form>
</div></div>
<script>
const $ = id => document.getElementById(id);
const session = Math.random().toString(36).slice(2) + Date.now().toString(36);
const player = new Audio();
let recorder = null, chunks = [], stream = null, busy = false;

fetch('/info').then(r => r.json()).then(m => {
  for (const [label, key] of [['Eshitish', 'asr'], ['Fikrlash', 'llm'], ['Ovoz', 'tts']]) {
    const c = document.createElement('span'); c.className = 'chip';
    const b = document.createElement('b'); b.textContent = m[key];
    c.append(label + ': ', b); $('models').append(c);
  }
});

function status(t) { $('status').textContent = t; }
function setBusy(b) { busy = b; $('mic').disabled = b; }

function add(who, text, extra) {
  $('empty')?.remove();
  const d = document.createElement('div'); d.className = 'msg ' + (who === 'Siz' ? 'user' : 'agent');
  const w = document.createElement('span'); w.className = 'who'; w.textContent = who;
  const t = document.createElement('span'); t.textContent = text;
  d.append(w, t);
  if (extra) extra(d);
  $('log').append(d);
  d.scrollIntoView({behavior: 'smooth', block: 'end'});
}

function play(b64) { player.src = 'data:audio/wav;base64,' + b64; player.play().catch(() => {}); }

function show(res) {
  add('Siz', res.question || '(eshitilmadi)');
  add('Yordamchi', res.answer, d => {
    const t = res.timings || {}, total = (t.asr || 0) + (t.llm || 0) + (t.tts || 0);
    const s = document.createElement('span'); s.className = 'time';
    s.textContent = `Eshitish ${t.asr ?? 0} s · Fikrlash ${t.llm ?? 0} s · Ovoz ${t.tts ?? 0} s · Jami ${total.toFixed(2)} s`;
    d.append(s);
    if (res.audio) {
      const b = document.createElement('button'); b.className = 'replay'; b.type = 'button';
      b.textContent = 'Qayta eshitish'; b.onclick = () => play(res.audio); d.append(b);
    }
  });
  if (res.audio) play(res.audio);
}

async function send(path, body, type) {
  setBusy(true); status('Javob tayyorlanmoqda...');
  try {
    const r = await fetch(path, {method: 'POST', body, headers: {'Content-Type': type, 'X-Session': session}});
    const res = await r.json();
    if (!r.ok) throw new Error(res.error || 'Xatolik');
    show(res); status('Tayyor');
  } catch (e) { status(e.message || 'Serverga ulanib bo\'lmadi'); }
  setBusy(false);
}

$('mic').onclick = async () => {
  if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
  if (busy) return;
  player.pause();
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
  } catch (e) { status('Mikrofonga ruxsat berilmadi. Brauzer sozlamalarini tekshiring.'); return; }
  chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  recorder.onstop = () => {
    stream.getTracks().forEach(t => t.stop());
    $('mic').classList.remove('rec'); $('mic').setAttribute('aria-label', 'Gapirishni boshlash');
    const blob = new Blob(chunks, {type: recorder.mimeType || 'audio/webm'});
    send('/talk', blob, blob.type || 'audio/webm');
  };
  recorder.start();
  $('mic').classList.add('rec'); $('mic').setAttribute('aria-label', 'To\'xtatish va yuborish');
  status('Tinglayapman... tugatish uchun yana bosing');
};

$('form').onsubmit = e => {
  e.preventDefault();
  const text = $('text').value.trim();
  if (!text || busy) return;
  $('text').value = '';
  send('/text', JSON.stringify({text}), 'application/json');
};

$('reset').onclick = async () => {
  await fetch('/reset', {method: 'POST', headers: {'X-Session': session}});
  $('log').innerHTML = '<div class="empty" id="empty">Suhbat hali boshlanmadi.</div>';
  player.pause(); status('Tayyor');
};
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--asr-model", default=None,
                   help="ASR model or fine-tuned .ckpt (default: newest checkpoint, else base GigaAM)")
    p.add_argument("--llm", default=os.getenv("LLM_MODEL", "google/gemma-4-12b-it-qat-q4_0"))
    p.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "http://localhost:11435/v1"))
    p.add_argument("--max-tokens", type=int, default=160, help="answer length limit (short = faster)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = reachable only through the ssh tunnel (recommended)")
    args = p.parse_args()

    asr_model = args.asr_model or newest_checkpoint() or BASE_ASR
    try:
        models = [m["id"] for m in requests.get(args.base_url.rstrip("/") + "/models", timeout=10).json()["data"]]
    except Exception as e:
        raise SystemExit(f"kronk is not answering at {args.base_url} ({e}).\nStart it first: kronk server start")
    if args.llm not in models:
        raise SystemExit(f"LLM {args.llm!r} is not on kronk. Choose with --llm:\n  " + "\n  ".join(models))

    agent = Agent(asr_model, args.llm, args.base_url, args.max_tokens)
    print("Warming up the LLM (kronk loads it on first use) ...", flush=True)
    agent.from_text("warmup", "Salom")
    agent.history.clear()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(agent))
    print(f"\nReady: {agent.info()}\n"
          f"On your PC run:   ssh -L {args.port}:localhost:{args.port} kronk\n"
          f"then open:        http://localhost:{args.port}\n(Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
