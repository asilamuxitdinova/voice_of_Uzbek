"""Demo: a simple Uzbek voice agent in the browser.

Press the microphone button, ask something in Uzbek, hear the answer.
    speech -> ASR (GigaAM) -> LLM (kronk) -> TTS -> speech

On the server (kronk must be running, venv active; run it inside tmux):
    python agent_demo.py
    python agent_demo.py --llm google/gemma-4-E4B_q4_0-it          # another LLM
    python agent_demo.py --asr-model ai-sage/GigaAM-Multilingual   # another ASR (default: newest
                                                                   # fine-tuned checkpoint)
Only you, on your PC (browsers allow the microphone only on localhost or https):
    ssh -L 7860:localhost:7860 kronk      then open http://localhost:7860

A link for testers: see "Demo" in README.md (an https tunnel to this port).

Testers type their name and the access code printed at start, and must agree that their
recordings are saved. Everything is kept in demo_logs/ (never committed):
    demo_logs/audio/<id>.webm   what the tester said
    demo_logs/log.jsonl         id, tester, question (ASR), answer, timings, models
    demo_logs/feedback.jsonl    id, tester, rating (good/bad), comment / what they really said
Summary: python demo_report.py

Uses only the Python standard library for the web part - nothing new to install.
To show an improved model later: stop the demo (Ctrl+C) and start it with the new --asr-model /
--llm. The page and the logs show which models were running.
"""
import argparse
import base64
import glob
import hmac
import io
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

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
MAX_SECONDS = 60  # longest question accepted
MIN_FREE_GB = 5   # stop saving recordings when the disk gets this full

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


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


class Agent:
    def __init__(self, asr_model: str, llm: str, base_url: str, max_tokens: int, log_dir: str = None):
        self.asr_name, self.llm, self.base, self.max_tokens = asr_model, llm, base_url.rstrip("/"), max_tokens
        self.log_dir = log_dir
        self.log_lock = threading.Lock()
        if log_dir:
            os.makedirs(os.path.join(log_dir, "audio"), exist_ok=True)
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


    def log(self, name: str, record: dict):
        """Append one JSON line to <log_dir>/<name>.jsonl."""
        if not self.log_dir:
            return
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        with self.log_lock, open(os.path.join(self.log_dir, name + ".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def save_audio(self, turn_id: str, data: bytes, suffix: str):
        """Keep the tester's recording (they agreed on the page). Returns the file name or None."""
        if not self.log_dir or shutil.disk_usage(self.log_dir).free < MIN_FREE_GB * 1e9:
            return None
        name = turn_id + suffix
        with open(os.path.join(self.log_dir, "audio", name), "wb") as f:
            f.write(data)
        return name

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

    def answer(self, session: str, question: str, timings: dict, who: str = "", audio_file: str = None,
               turn_id: str = None):
        turn_id = turn_id or new_id()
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
        self.log("log", {"id": turn_id, "tester": who, "session": session, "audio_file": audio_file,
                         "question": question, "answer": reply, "timings": timings, **self.info()})
        return {"id": turn_id, "question": question, "answer": reply, "audio": audio, "timings": timings}

    def from_audio(self, session: str, data: bytes, suffix: str, who: str = ""):
        turn_id = new_id()
        with self.lock:
            with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                tmp.write(data)
                tmp.flush()
                array, sr = load_audio(tmp.name)
            if len(array) < sr * 0.3:
                raise ValueError("Yozuv juda qisqa. Tugmani bosib, savolingizni ayting.")
            if len(array) > sr * MAX_SECONDS:
                raise ValueError(f"Yozuv juda uzun. {MAX_SECONDS} soniyadan qisqa savol bering.")
            audio_file = self.save_audio(turn_id, data, suffix)
            t0 = time.time()
            question = transcribe(self.asr, array, sr, 1)
            timings = {"audio": round(len(array) / sr, 1), "asr": round(time.time() - t0, 2)}
            return self.answer(session, question, timings, who, audio_file, turn_id)

    def from_text(self, session: str, text: str, who: str = ""):
        with self.lock:
            return self.answer(session, text.strip()[:1000], {"asr": 0.0}, who)


SUFFIX = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/wav": ".wav",
          "audio/x-wav": ".wav", "audio/mpeg": ".mp3", "audio/aac": ".aac"}


def make_handler(agent: Agent, code: str):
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
                return self.send_json({**agent.info(), "code": bool(code)})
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
            if code and not hmac.compare_digest(self.headers.get("X-Code", "").encode(), code.encode()):
                time.sleep(1)  # slows down guessing
                return self.send_json({"error": "Kirish kodi noto'g'ri."}, 401)
            if self.path == "/check":
                return self.send_json({"ok": True})
            if self.headers.get("X-Consent") != "1":
                return self.send_json({"error": "Avval yozuvlar saqlanishiga rozilik bering."}, 403)
            who = re.sub(r"\s+", " ", unquote(self.headers.get("X-Name", "")))[:60].strip()
            try:
                if self.path == "/feedback":
                    fb = json.loads(data or b"{}")
                    agent.log("feedback", {"id": str(fb.get("id", ""))[:40], "tester": who,
                                           "rating": str(fb.get("rating", ""))[:10],
                                           "comment": str(fb.get("comment", ""))[:1000]})
                    return self.send_json({"ok": True})
                if self.path == "/reset":
                    agent.history.pop(session, None)
                    return self.send_json({"ok": True})
                if self.path == "/talk":
                    kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    result = agent.from_audio(session, data, SUFFIX.get(kind, ".webm"), who)
                elif self.path == "/text":
                    result = agent.from_text(session, str(json.loads(data or b"{}").get("text", "")), who)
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
            print(f"[{who or '?'}] Q: {result['question']}\nA: {result['answer']}\n   "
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
  .fb { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; align-items:center; }
  .fb button { background:none; border:1px solid var(--line); color:var(--ink); border-radius:999px;
               padding:2px 10px; font-size:.8rem; cursor:pointer; }
  .fb button.on { background:var(--accent); color:var(--accent-ink); border-color:transparent; }
  .fb input { flex:1 1 180px; min-width:0; padding:4px 10px; border-radius:999px; border:1px solid var(--line);
              background:var(--bg); color:var(--ink); font:inherit; font-size:.85rem; }
  .fb .ok { font-size:.8rem; color:var(--muted); }
  #gate { position:fixed; inset:0; background:var(--bg); z-index:10; display:grid; place-items:center;
          padding:16px; overflow:auto; }
  #gate .box { max-width:460px; width:100%; background:var(--card); border:1px solid var(--line);
               border-radius:16px; padding:22px; display:flex; flex-direction:column; gap:12px; }
  #gate h2 { margin:0; font-size:1.25rem; }
  #gate p { margin:0; color:var(--muted); font-size:.92rem; }
  #gate label { font-size:.85rem; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
  #gate label.check { flex-direction:row; align-items:flex-start; gap:8px; color:var(--ink); font-size:.92rem; }
  #gate input[type=checkbox] { margin-top:4px; width:18px; height:18px; flex:none; }
  #gate .go { background:var(--accent); color:var(--accent-ink); border:none; font-weight:600; }
  #gate .err { color:var(--rec); font-size:.9rem; min-height:1.3em; }
  .btn { padding:9px 14px; border-radius:10px; border:1px solid var(--line); background:var(--card);
         color:var(--ink); font:inherit; cursor:pointer; white-space:nowrap; }
</style>
</head>
<body>
<div id="gate"><form class="box" id="gateform">
  <h2>O'zbek ovozli yordamchi: sinov</h2>
  <p>Bu sinov versiyasi. Ovozli yozuvlaringiz, savollaringiz matni, yordamchining javoblari va
     sizning baholaringiz modelni yaxshilash uchun serverda saqlanadi va faqat loyiha jamoasi
     tomonidan ishlatiladi. Parol, karta yoki telefon raqami kabi shaxsiy ma'lumotlarni aytmang.
     Yozuvlaringizni o'chirishni istasangiz, tashkilotchiga ayting.</p>
  <label>Ismingiz
    <input type="text" id="who" maxlength="60" required autocomplete="name"></label>
  <label id="codewrap">Kirish kodi
    <input type="text" id="code" autocomplete="off" autocapitalize="off" spellcheck="false"></label>
  <label class="check"><input type="checkbox" id="agree" required>
    <span>Yozuvlarim saqlanishiga va modelni yaxshilash uchun ishlatilishiga roziman.</span></label>
  <div class="err" id="gateerr" role="alert"></div>
  <button class="btn go" type="submit">Boshlash</button>
</form></div>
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
let who = '', code = '';
const store = { get(k) { try { return localStorage.getItem(k) || ''; } catch (e) { return ''; } },
                set(k, v) { try { localStorage.setItem(k, v); } catch (e) {} } };
const headers = extra => ({'X-Session': session, 'X-Code': code, 'X-Consent': '1',
                           'X-Name': encodeURIComponent(who), ...extra});

$('who').value = store.get('who'); $('code').value = store.get('code');
$('gateform').onsubmit = async e => {
  e.preventDefault();
  who = $('who').value.trim(); code = $('code').value.trim();
  if (!who || !$('agree').checked) return;
  $('gateerr').textContent = '';
  try {
    const r = await fetch('/check', {method: 'POST', headers: headers({})});
    if (!r.ok) { $('gateerr').textContent = (await r.json()).error || 'Xatolik'; return; }
  } catch (err) { $('gateerr').textContent = 'Serverga ulanib bo\'lmadi'; return; }
  store.set('who', who); store.set('code', code);
  $('gate').remove();
};

fetch('/info').then(r => r.json()).then(m => {
  if (!m.code) $('codewrap').remove();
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
    d.append(feedback(res.id));
  });
  if (res.audio) play(res.audio);
}

function feedback(id) {
  const box = document.createElement('div'); box.className = 'fb';
  const good = document.createElement('button'), bad = document.createElement('button');
  const note = document.createElement('input'), save = document.createElement('button');
  const ok = document.createElement('span'); ok.className = 'ok';
  let rating = '';
  good.type = bad.type = save.type = 'button';
  good.textContent = 'Yaxshi'; bad.textContent = 'Yomon'; save.textContent = 'Yuborish';
  note.type = 'text'; note.maxLength = 1000;
  note.placeholder = 'Izoh yoki aslida nima degansiz';
  note.setAttribute('aria-label', 'Izoh yoki aslida nima degansiz');
  const post = async () => {
    if (!rating && !note.value.trim()) return;
    try {
      await fetch('/feedback', {method: 'POST', headers: headers({'Content-Type': 'application/json'}),
                                body: JSON.stringify({id, rating, comment: note.value.trim()})});
      ok.textContent = 'Rahmat!';
    } catch (e) { ok.textContent = 'Yuborilmadi'; }
  };
  const pick = (r, on, off) => () => { rating = r; on.classList.add('on'); off.classList.remove('on'); post(); };
  good.onclick = pick('good', good, bad); bad.onclick = pick('bad', bad, good);
  save.onclick = post;
  note.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); post(); } };
  box.append(good, bad, note, save, ok);
  return box;
}

async function send(path, body, type) {
  setBusy(true); status('Javob tayyorlanmoqda...');
  try {
    const r = await fetch(path, {method: 'POST', body, headers: headers({'Content-Type': type})});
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
  await fetch('/reset', {method: 'POST', headers: headers({})});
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
    p.add_argument("--code", default=os.getenv("DEMO_CODE"),
                   help="access code testers must type (default: a random one, printed at start)")
    p.add_argument("--no-code", action="store_true", help="no access code (only for use through ssh -L)")
    p.add_argument("--log-dir", default="demo_logs",
                   help="where recordings, questions, answers and feedback are saved ('' = save nothing)")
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

    code = "" if args.no_code else (args.code or secrets.token_urlsafe(6))
    agent = Agent(asr_model, args.llm, args.base_url, args.max_tokens, args.log_dir or None)
    print("Warming up the LLM (kronk loads it on first use) ...", flush=True)
    log_dir, agent.log_dir = agent.log_dir, None  # the warm-up is not a tester: keep it out of the logs
    agent.from_text("warmup", "Salom")
    agent.history.clear()
    agent.log_dir = log_dir

    server = ThreadingHTTPServer((args.host, args.port), make_handler(agent, code))
    print(f"\nAccess code for testers: {code or '(none)'}\n"
          f"Saving recordings and logs to: {os.path.abspath(log_dir) if log_dir else '(nothing is saved)'}")
    print(f"\nReady: {agent.info()}\n"
          f"On your PC run:   ssh -L {args.port}:localhost:{args.port} kronk\n"
          f"then open:        http://localhost:{args.port}\n(Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
