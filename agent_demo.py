"""Demo: a simple Uzbek voice agent in the browser.

Press the microphone button (or upload a recording), ask something in Uzbek, hear the answer.
    speech -> ASR (GigaAM) -> LLM (kronk) -> TTS -> speech

On the server (kronk must be running, venv active; run it inside tmux):
    python agent_demo.py
    python agent_demo.py --llm google/gemma-4-E4B_q4_0-it          # another LLM
    python agent_demo.py --asr-model ai-sage/GigaAM-Multilingual   # another ASR (default: newest
                                                                   # fine-tuned checkpoint)
Only you, on your PC (browsers allow the microphone only on localhost or https):
    ssh -L 7860:localhost:7860 kronk      then open http://localhost:7860

A link for testers: see "Demo" in README.md (an https tunnel to this port).

Besides the agent there are two test pages, for judging each model on its own:
    /stt   speak or upload a recording -> text, mark it right or correct it
    /tts   type a text -> hear it in every voice, score 1-5
Both end with a final verdict (approve / not ready yet). Only those two pages, without any LLM:
    python agent_demo.py --no-llm --tts-model girl,indextts

Testers type their name and the access code printed at start, and must agree that their
recordings are saved. Everything is kept in demo_logs/ (never committed):
    demo_logs/audio/<id>.webm   what the tester said
    demo_logs/log.jsonl         id, tester, question (ASR), answer, timings, models
    demo_logs/feedback.jsonl    id, tester, rating (good/bad), comment / what they really said
    demo_logs/stt_tests.jsonl, tts_tests.jsonl, verdicts.jsonl   from the two test pages
Summary: python demo_report.py

The backend's API (STT and TTS without the LLM, see API.md) is served here too when API_KEY is set.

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

import numpy as np
import requests
import soundfile as sf

import backend_api
from asr_baseline import AUDIO_EXTS, load_asr, load_audio, transcribe
from llm_baseline import LLM
from review_pages import NAV, NAV_CSS, build_pages, voice_info
from tts_baseline import UzbekTTS, voice_label
from uz_text import numbers_to_words

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_ASR = "ai-sage/GigaAM-Multilingual"
MAX_UPLOAD = 25 * 1024 * 1024
MAX_TURNS = 6  # question/answer pairs remembered per conversation
MAX_SECONDS = 60  # longest question accepted
MAX_STT_SECONDS = 305  # longest recording on the STT test page (5 minutes)
MAX_TTS_CHARS = 500    # longest text on the TTS test page
MIN_FREE_GB = 5   # stop saving recordings when the disk gets this full

# The answer is spoken sentence by sentence while the LLM is still writing the rest.
SENTENCE_END = re.compile(r"[.!?…]+[\"')»]*\s+")
CLAUSE_END = re.compile(r"[,;:]\s+")
MIN_PIECE = 12    # characters; shorter pieces are joined to the next one ("Ha. ..." sounds choppy)
LONG_PIECE = 140  # characters without a sentence end before we cut at a comma instead

SYSTEM = (
    "Siz o'zbek tilida gaplashadigan ovozli yordamchisiz. Faqat o'zbek tilida, lotin yozuvida "
    "javob bering. Foydalanuvchi rus yoki ingliz tilida, yoki tillarni aralashtirib gapirsa ham, "
    "savolni tushunib, unga o'zbek tilida to'liq javob bering. Hech qachon tilni sabab qilib javob "
    "berishdan bosh tortmang va foydalanuvchidan o'zbekcha gapirishni so'ramang. Javobingiz ovoz chiqarib o'qiladi: bir-uch gapdan oshmasin, sodda va "
    "do'stona bo'lsin. Ro'yxat, jadval, qavs, yulduzcha va boshqa maxsus belgilarni ishlatmang. "
    "Agar savol tushunarsiz bo'lsa, muloyimlik bilan qaytadan so'rang."
)
NOT_HEARD = "Kechirasiz, eshitmadim. Iltimos, qaytadan ayting."


def newest_checkpoint():
    """Newest fine-tuned GigaAM checkpoint (trial runs excluded), or None."""
    files = [f for f in glob.glob(os.path.join(HERE, "checkpoints", "models", "*", "*.ckpt"))
             if "_100steps_" not in f]
    return max(files, key=os.path.getmtime) if files else None


def clean_for_speech(text: str, numbers: bool = True) -> str:
    """LLM answer -> plain sentences the voice can read (no markdown, digits as words).

    numbers=False keeps digits, for voices that read numbers, dates and prices themselves."""
    text = re.sub(r"[*_#`>|\[\](){}]", " ", text)
    if numbers:
        text = numbers_to_words(text)
    return re.sub(r"\s+", " ", text).strip()


class RemoteTTS:
    """A voice that runs in another process: IndexTTS-2.5 Uzbek (tts_indextts_server.py).

    Voice names: "indextts" (neutral) or "indextts-<emotion>", e.g. indextts-happy, indextts-calm.
    """
    def __init__(self, name: str, url: str):
        self.name, self.url = name, url.rstrip("/")
        self.emotion = name.split("-", 1)[1] if "-" in name else "none"
        self.sr = 22050  # replaced by the real rate of the first answer
        health = requests.get(self.url + "/health", timeout=5).json()
        self.detail = f"IndexTTS-2.5-Uzbek, emotion {self.emotion}, copied from {health.get('ref', '?')}"
        if self.emotion not in health.get("emotions", ["none"]):
            raise ValueError(f"unknown emotion {self.emotion!r}; the service offers {health.get('emotions')}")

    def synth(self, text: str):
        if not re.search(r"\w", text):
            raise ValueError(f"Nothing to speak: {text!r}")
        r = requests.post(self.url + "/synth", json={"text": text, "emotion": self.emotion}, timeout=180)
        r.raise_for_status()
        wav, self.sr = sf.read(io.BytesIO(r.content), dtype="float32")
        return wav, text


class GapiringTTS:
    """Gapiring v2 (gapi.uz): Uzbek voices made for phone operators. Runs on the CPU, not the GPU.

    Voice names: "gapiring" (female) or "gapiring-<f1|m1>[-<manner>]", e.g. gapiring-m1,
    gapiring-f1-calm. Manners: neutral, warm, cheerful, empathetic, calm, serious, ...
    Without a manner in the name, GAPIRING_MANNER is used (default neutral). "warm" was the default
    until 2026-12-21; the seniors found its laughs and emotion too much.
    """
    REVISION = "e084370b90a79c040838748da031b042ea94ea4a"  # the model version checked on 2026-12-16
    reads_numbers = True
    sr = 24000
    model = None  # loaded once, shared by all gapiring voices

    def __init__(self, name: str):
        from gapiring import Gapiring, manners
        parts = name.split("-")[1:]
        self.voice = parts[0] if parts else "f1"
        self.manner = parts[1] if len(parts) > 1 else os.environ.get("GAPIRING_MANNER", "neutral")
        if self.voice not in ("f1", "m1") or self.manner not in manners("operator") or len(parts) > 2:
            raise ValueError(f"use gapiring-f1 or gapiring-m1, then one of {manners('operator')}")
        if GapiringTTS.model is None:
            # More threads is slower here: on kronk (4 cores) one 5.8 s sentence took 2.9 s with
            # 2 threads, 3.6 s with 4 and 8.8 s with 8 (measured 2026-12-16).
            threads = int(os.environ.get("GAPIRING_THREADS", "2"))
            GapiringTTS.model = Gapiring("large", revision=self.REVISION, threads=threads)
        self.name = name
        self.detail = f"Gapiring v2 large int8 ({self.REVISION[:7]}), {self.voice}, operator/{self.manner}"

    def synth(self, text: str):
        if not re.search(r"\w", text):
            raise ValueError(f"Nothing to speak: {text!r}")
        wav = self.model.speak(text, voice=self.voice, role="operator", manner=self.manner)
        if not len(wav):
            raise ValueError(f"Nothing to speak: {text!r}")
        return wav, text


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


class Agent:
    def __init__(self, asr_model: str, llm: str, base_url: str, max_tokens: int, log_dir: str = None,
                 tts_model: str = "mms", tts_speed: float = 1.0, indextts_url: str = "http://127.0.0.1:7861",
                 llm_fallback: str = None):
        self.asr_name, self.llm, self.base, self.max_tokens = asr_model, llm, base_url.rstrip("/"), max_tokens
        self.chat = LLM(self.base, llm, llm_fallback)
        self.log_dir = log_dir
        self.log_lock = threading.Lock()
        if log_dir:
            os.makedirs(os.path.join(log_dir, "audio"), exist_ok=True)
        print(f"Loading ASR: {asr_model}", flush=True)
        self.asr = load_asr(asr_model)
        print("Loading TTS ...", flush=True)
        # Several voices can be loaded at once ("mms,girl"): testers pick one on the page and their
        # ratings are logged per voice. The first one is the default.
        self.voices = {}
        for name in [n.strip() for n in tts_model.split(",") if n.strip()]:
            if name.startswith("indextts"):
                try:
                    self.voices[name] = RemoteTTS(name, indextts_url)
                except Exception as e:  # the demo must still start if that service is down
                    print(f"! Voice {name} skipped: IndexTTS service at {indextts_url} not usable ({e}).\n"
                          f"  Start tts_indextts_server.py, then restart the demo.", flush=True)
            elif name.startswith("gapiring"):
                try:
                    self.voices[name] = GapiringTTS(name)
                except Exception as e:  # not installed, no internet for the first download, wrong name
                    print(f"! Voice {name} skipped: {type(e).__name__}: {e}\n"
                          f"  Install it in the venv: pip install -r requirements.txt", flush=True)
            else:
                self.voices[voice_label(name)] = UzbekTTS(name, speed=tts_speed)
        if not self.voices:
            raise SystemExit("No voice could be loaded. Check --tts-model.")
        self.tts_label = next(iter(self.voices))
        print(f"Voices: {', '.join(self.voices)} (default: {self.tts_label})", flush=True)
        self.lock = threading.Lock()  # one request at a time on the GPU
        self.history = {}             # session id -> [messages]
        for tts in self.voices.values():
            tts.synth("salom")        # warm-up

    def info(self):
        asr = self.asr_name
        if asr.endswith(".ckpt"):
            step = re.search(r"step=0*(\d+)", asr)
            asr = "GigaAM (fine-tuned" + (f", {step.group(1)} steps)" if step else ")")
        if getattr(self.asr, "lm", None):  # beam search with KenLM (ASR_LM, see asr_baseline.LMDecoder)
            asr += f" + {self.asr.lm.label()}"
        return {"asr": asr, "llm": self.llm, "tts": self.tts_label}

    def voice(self, name: str) -> str:
        """The tester's choice if it is a loaded voice, else the default."""
        return name if name in self.voices else self.tts_label

    def clean(self, text: str, voice: str) -> str:
        return clean_for_speech(text, numbers=not getattr(self.voices[voice], "reads_numbers", False))

    def voice_detail(self, name: str) -> str:
        """Exactly which model (and copied voice) is behind a voice name, for the logs."""
        tts = self.voices[name]
        return getattr(tts, "detail", tts.name)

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

    def wav_b64(self, text: str, voice: str):
        """One piece of text -> WAV as base64, or None if the voice can't read it."""
        try:
            tts = self.voices[voice]
            wav, _ = tts.synth(text)
        except ValueError:
            return None
        except requests.RequestException as e:  # the IndexTTS service failed: show the text without audio
            print(f"Voice {voice} failed: {e}", flush=True)
            return None
        buf = io.BytesIO()
        sf.write(buf, wav, tts.sr, format="WAV", subtype="PCM_16")
        return base64.b64encode(buf.getvalue()).decode()

    def test_stt(self, data: bytes, suffix: str, who: str = "") -> dict:
        """STT test page: one recording -> its text."""
        turn_id = new_id()
        array, sr = self.decode(data, suffix)
        if len(array) < sr * 0.3:
            raise ValueError("Yozuv juda qisqa.")
        if len(array) > sr * MAX_STT_SECONDS:
            raise ValueError("Yozuv juda uzun. Eng ko'pi 5 daqiqa.")
        audio_file = self.save_audio(turn_id, data, suffix)
        with self.lock:
            t0 = time.time()
            text = transcribe(self.asr, array, sr, 1)
            timings = {"audio": round(len(array) / sr, 1), "asr": round(time.time() - t0, 2)}
        self.log("stt_tests", {"id": turn_id, "tester": who, "audio_file": audio_file, "text": text,
                               "timings": timings, "asr": self.info()["asr"]})
        return {"id": turn_id, "text": text, "timings": timings}

    def speak(self, text: str, voice: str):
        """A whole text in one voice -> (audio, sample rate). The caller must hold self.lock."""
        tts, parts = self.voices[voice], []
        for piece in self.sentences([self.clean(text, voice)]):
            try:
                wav, _ = tts.synth(piece)
            except ValueError:  # only punctuation, or characters this voice can't read
                continue
            parts += [wav, np.zeros(int(tts.sr * 0.15), dtype=np.float32)]
        if not parts:
            raise ValueError("Bu matnni o'qib bo'lmadi. O'zbekcha so'zlar yozing.")
        return np.concatenate(parts[:-1]), tts.sr

    def test_tts(self, text: str, voice: str, who: str = "") -> dict:
        """TTS test page: a text read by one voice, sentence by sentence like in the agent."""
        text = text.strip()[:MAX_TTS_CHARS]
        if voice not in self.voices:
            raise ValueError("Bunday ovoz yo'q.")
        with self.lock:
            t0 = time.time()
            wav, sr = self.speak(text, voice)
            took = time.time() - t0
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        turn_id = new_id()
        timings = {"audio": round(len(wav) / sr, 1), "tts": round(took, 2)}
        self.log("tts_tests", {"id": turn_id, "tester": who, "text": text, "tts": voice,
                               "voice_detail": self.voice_detail(voice), "timings": timings})
        return {"id": turn_id, "audio": base64.b64encode(buf.getvalue()).decode(), "timings": timings}

    def verdict(self, record: dict, who: str):
        """A reviewer's final decision on the STT model or on one voice."""
        part, value, voice = record.get("part"), record.get("verdict"), str(record.get("voice") or "")
        if part not in ("stt", "tts") or value not in ("approve", "reject") or not who:
            raise ValueError("Qaror to'liq emas.")
        if not self.log_dir:
            raise ValueError("Bu serverda hech narsa saqlanmaydi, qaror yozilmadi.")
        if part == "stt":
            voice, model = "", f"{self.info()['asr']} [{os.path.basename(self.asr_name)}]"
        elif voice in self.voices:
            model = self.voice_detail(voice)
        elif value == "reject" and not voice:
            model = ", ".join(self.voices)  # none of the voices is good enough
        else:
            raise ValueError("Ovozni tanlang.")
        if part == "tts" and value == "approve" and not voice_info(voice)["production"]:
            raise ValueError("Bu ovozning litsenziyasi production uchun ruxsat bermaydi.")
        self.log("verdicts", {"tester": who, "part": part, "verdict": value, "voice": voice, "model": model,
                              "comment": str(record.get("comment") or "")[:1000]})

    @staticmethod
    def sentences(deltas):
        """LLM text pieces -> whole sentences, each yielded as soon as it is complete."""
        buf = ""
        for delta in deltas:
            buf += delta
            while True:
                m = SENTENCE_END.search(buf, MIN_PIECE)
                if not m and len(buf) > LONG_PIECE:  # no full stop for a long time: cut at a comma
                    m = CLAUSE_END.search(buf, MIN_PIECE)
                if not m:
                    break
                yield buf[:m.end()]
                buf = buf[m.end():]
        if buf.strip():
            yield buf

    def answer_events(self, session: str, question: str, timings: dict, started: float, voice: str, who: str = "",
                      audio_file: str = None, turn_id: str = None):
        """The answer as a stream of events, so the page can play sentence 1 while sentence 2 is
        still being written: question -> chunk (text + audio) ... -> done."""
        turn_id = turn_id or new_id()
        yield {"type": "question", "id": turn_id, "question": question}
        t0, tts_time, first, pieces = time.time(), 0.0, None, []
        if question.strip():
            past = self.history.setdefault(session, [])
            messages = [{"role": "system", "content": SYSTEM}] + past + [{"role": "user", "content": question}]
            source = self.sentences(self.chat.stream(messages, self.max_tokens))
        else:
            source = [NOT_HEARD]
        for attempt in (source, [NOT_HEARD]):  # second round only if the LLM said nothing usable
            for raw in attempt:
                text = self.clean(raw, voice)
                if not re.search(r"\w", text):
                    continue
                t = time.time()
                audio = self.wav_b64(text, voice)
                tts_time += time.time() - t
                if first is None:
                    first = time.time() - started
                pieces.append(text)
                yield {"type": "chunk", "text": text, "audio": audio}
            if pieces:
                break
        reply = " ".join(pieces)
        if question.strip():
            past += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
            del past[:-2 * MAX_TURNS]
        timings.update(first_audio=round(first or 0.0, 2), llm=round(time.time() - t0 - tts_time, 2),
                       tts=round(tts_time, 2), total=round(time.time() - started, 2))
        self.log("log", {"id": turn_id, "tester": who, "session": session, "audio_file": audio_file,
                         "question": question, "answer": reply, "timings": timings, **self.info(), "llm": self.chat.used, "tts": voice})
        yield {"type": "done", "id": turn_id, "question": question, "answer": reply, "timings": timings}

    @staticmethod
    def decode(data: bytes, suffix: str):
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            tmp.write(data)
            tmp.flush()
            return load_audio(tmp.name)

    def stream_audio(self, session: str, data: bytes, suffix: str, who: str = "", voice: str = ""):
        turn_id = new_id()
        with self.lock:
            array, sr = self.decode(data, suffix)
            if len(array) < sr * 0.3:
                raise ValueError("Yozuv juda qisqa. Tugmani bosib, savolingizni ayting.")
            if len(array) > sr * MAX_SECONDS:
                raise ValueError(f"Yozuv juda uzun. {MAX_SECONDS} soniyadan qisqa savol bering.")
            audio_file = self.save_audio(turn_id, data, suffix)
            t0 = time.time()
            question = transcribe(self.asr, array, sr, 1)
            timings = {"audio": round(len(array) / sr, 1), "asr": round(time.time() - t0, 2)}
            yield from self.answer_events(session, question, timings, t0, self.voice(voice), who,
                                          audio_file, turn_id)

    def stream_text(self, session: str, text: str, who: str = "", voice: str = ""):
        with self.lock:
            yield from self.answer_events(session, text.strip()[:1000], {"asr": 0.0}, time.time(),
                                          self.voice(voice), who)


SUFFIX = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/mp4": ".m4a", "audio/wav": ".wav",
          "audio/x-wav": ".wav", "audio/mpeg": ".mp3", "audio/aac": ".aac"}


def make_handler(agent: Agent, code: str):
    pages = {**build_pages(PAGE), "/": PAGE, "/index.html": PAGE}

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

        def audio_suffix(self) -> str:
            """File type of an uploaded recording: the file's own extension, else its content type."""
            ext = "." + self.headers.get("X-Ext", "").lower()
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            return ext if ext in AUDIO_EXTS else SUFFIX.get(kind, ".webm")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path.startswith(backend_api.PREFIX):
                return backend_api.handle(agent, self)
            if path == "/info":
                return self.send_json({**agent.info(), "code": bool(code), "voices": list(agent.voices),
                                       "voice_info": {v: voice_info(v) for v in agent.voices}})
            if path in ("/", "/index.html") and not agent.llm:  # --no-llm: only the test pages exist
                self.send_response(302)
                self.send_header("Location", "/stt")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            if path in pages:
                body = pages[path].encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            self.send_error(404)

        def do_POST(self):
            if self.path.startswith(backend_api.PREFIX):
                return backend_api.handle(agent, self)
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
            voice = self.headers.get("X-Voice", "")[:80]
            try:
                if self.path == "/feedback":
                    fb = json.loads(data or b"{}")
                    record = {"id": str(fb.get("id", ""))[:40], "tester": who,
                              "rating": str(fb.get("rating", ""))[:10],
                              "comment": str(fb.get("comment", ""))[:1000]}
                    if "correct" in fb:  # STT test page: what was really said
                        record["correct"] = str(fb["correct"])[:10000]
                    agent.log("feedback", record)
                    return self.send_json({"ok": True})
                if self.path == "/stt-test":
                    result = agent.test_stt(data, self.audio_suffix(), who)
                    print(f"[{who or '?'}] STT test: {result['timings']} {result['text'][:100]}", flush=True)
                    return self.send_json(result)
                if self.path == "/tts-test":
                    req = json.loads(data or b"{}")
                    result = agent.test_tts(str(req.get("text", "")), str(req.get("voice", "")), who)
                    print(f"[{who or '?'}] TTS test: {req.get('voice')} {result['timings']}", flush=True)
                    return self.send_json(result)
                if self.path == "/verdict":
                    agent.verdict(json.loads(data or b"{}"), who)
                    return self.send_json({"ok": True})
                if not agent.llm:
                    return self.send_error(404)
                if self.path == "/reset":
                    agent.history.pop(session, None)
                    return self.send_json({"ok": True})
                if self.path == "/talk":
                    events = agent.stream_audio(session, data, self.audio_suffix(), who, voice)
                elif self.path == "/text":
                    events = agent.stream_text(session, str(json.loads(data or b"{}").get("text", "")), who,
                                               voice)
                else:
                    return self.send_error(404)
                first = next(events)  # runs upload checks + ASR; errors here still get a normal reply
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            except (Exception, SystemExit) as e:  # load_audio raises SystemExit on undecodable audio
                print(f"Request failed: {type(e).__name__}: {e}", flush=True)
                return self.send_json({"error": "Xatolik yuz berdi. Qaytadan urinib ko'ring."}, 500)

            # From here the answer is streamed: one JSON object per line, sent as soon as it exists.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")  # tells nginx not to hold the stream back
            self.end_headers()

            def emit(event):
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            try:
                emit(first)
                for event in events:
                    emit(event)
                    if event["type"] == "done":
                        t = event["timings"]
                        print(f"[{who or '?'}] Q: {event['question']}\nA: {event['answer']}\n   "
                              f"first audio {t.get('first_audio')}s | ASR {t.get('asr')}s | LLM {t.get('llm')}s"
                              f" | TTS {t.get('tts')}s | total {t.get('total')}s", flush=True)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the tester closed the page mid-answer
            except requests.RequestException as e:
                print(f"LLM request failed: {e}", flush=True)
                emit({"type": "error", "error": "LLM serveriga ulanib bo'lmadi (kronk ishlayaptimi?)."})
            except Exception as e:
                print(f"Request failed: {type(e).__name__}: {e}", flush=True)
                emit({"type": "error", "error": "Xatolik yuz berdi. Qaytadan urinib ko'ring."})
            finally:
                events.close()  # releases the GPU lock even if the tester left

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
  main { max-width: 720px; margin: 0 auto; padding: 24px 16px 260px; }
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
  #form { flex-wrap:wrap; justify-content:center; }
  #form input[type=text] { flex-basis:200px; }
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
  .auto { display:flex; align-items:center; gap:6px; font-size:.85rem; color:var(--muted); cursor:pointer; }
  .auto input { width:16px; height:16px; }
  .auto select { padding:4px 8px; border-radius:8px; border:1px solid var(--line); background:var(--card);
                 color:var(--ink); font:inherit; }
  .credit { font-size:.78rem; color:var(--muted); text-align:center; }
  [hidden] { display:none !important; }
/*NAV_CSS*/  .btn { padding:9px 14px; border-radius:10px; border:1px solid var(--line); background:var(--card);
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
  <!--NAV-->
  <h1>O'zbek ovozli yordamchi</h1>
  <p class="sub">Mikrofon tugmasini bosing va savolingizni o'zbek tilida ayting. Gapirib bo'lganingizda
     yordamchi o'zi to'xtab, javob beradi.</p>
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
  <label class="auto"><input type="checkbox" id="auto" checked> Jim bo'lganimda avtomatik to'xtash</label>
  <label class="auto" id="voicewrap" hidden>Ovozni tanlang:
    <select id="voice"></select></label>
  <div class="credit" id="voicenote"></div>
  <form id="form">
    <input type="text" id="text" placeholder="Yoki savolni yozing..." autocomplete="off" aria-label="Savolni yozing">
    <button class="btn" type="submit">Yuborish</button>
    <button class="btn" type="button" id="pick" title="Eng ko'pi 60 soniya, 25 MB">Audio yuklash</button>
    <input type="file" id="file" accept="audio/*,.m4a,.ogg,.oga,.opus,.amr,.webm,.flac" hidden>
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
let voice = '';
const headers = extra => ({'X-Session': session, 'X-Code': code, 'X-Consent': '1', 'X-Voice': voice,
                           'X-Name': encodeURIComponent(who), ...extra});

$('who').value = store.get('who'); $('code').value = store.get('code');
$('gateform').onsubmit = async e => {
  e.preventDefault();
  who = $('who').value.trim(); code = $('code')?.value.trim() || '';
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
    if (key === 'tts') b.id = 'voicename';
  }
  const voices = m.voices || [];
  voice = voices.includes(store.get('voice')) ? store.get('voice') : (voices[0] || '');
  const credit = () => { $('voicenote').textContent = m.voice_info?.[voice]?.note || ''; };
  credit();
  if (voices.length > 1) {                 // several voices loaded: let the tester choose
    for (const v of voices) $('voice').append(new Option(v, v));
    $('voice').value = voice; $('voicename').textContent = voice;
    $('voicewrap').hidden = false;
    $('voice').onchange = () => {
      voice = $('voice').value; store.set('voice', voice); $('voicename').textContent = voice; credit();
    };
  }
});

function status(t) { $('status').textContent = t; }
function setBusy(b) { busy = b; $('mic').disabled = $('pick').disabled = b; }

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

// Audio arrives sentence by sentence; play the pieces one after another without gaps in order.
let queue = [], playing = false;
function playNext() {
  if (!queue.length) { playing = false; return; }
  playing = true;
  player.src = 'data:audio/wav;base64,' + queue.shift();
  player.play().catch(() => { playing = false; });
}
player.onended = playNext;
function enqueue(b64) { queue.push(b64); if (!playing) playNext(); }
function stopAudio() { queue = []; playing = false; player.pause(); }

// One answer bubble that fills in while the server is still producing the rest.
function liveAnswer() {
  let bubble = null, textEl = null; const clips = [];
  return {
    question(q) { add('Siz', q || '(eshitilmadi)'); },
    chunk(ev) {
      if (!bubble) add('Yordamchi', '', d => { bubble = d; textEl = d.querySelector('span:not(.who)'); });
      textEl.textContent += (textEl.textContent ? ' ' : '') + ev.text;
      if (ev.audio) { clips.push(ev.audio); enqueue(ev.audio); }
      bubble.scrollIntoView({behavior: 'smooth', block: 'end'});
    },
    done(ev) {
      if (!bubble) return;
      const t = ev.timings || {};
      const s = document.createElement('span'); s.className = 'time';
      s.textContent = `Birinchi ovoz ${t.first_audio ?? 0} s · Eshitish ${t.asr ?? 0} s · ` +
                      `Fikrlash ${t.llm ?? 0} s · Ovoz ${t.tts ?? 0} s · Jami ${t.total ?? 0} s`;
      bubble.append(s);
      if (clips.length) {
        const b = document.createElement('button'); b.className = 'replay'; b.type = 'button';
        b.textContent = 'Qayta eshitish';
        b.onclick = () => { stopAudio(); clips.forEach(enqueue); };
        bubble.append(b);
      }
      bubble.append(feedback(ev.id));
    },
  };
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

async function send(path, body, type, ext) {
  setBusy(true); status('Javob tayyorlanmoqda...');
  try {
    const r = await fetch(path, {method: 'POST', body, headers: headers({'Content-Type': type, 'X-Ext': ext || ''})});
    if (!r.ok) throw new Error((await r.json()).error || 'Xatolik');
    const live = liveAnswer(), reader = r.body.getReader(), decoder = new TextDecoder();
    let buf = '', failed = '';
    const handle = line => {
      if (!line.trim()) return;
      const ev = JSON.parse(line);
      if (ev.type === 'question') live.question(ev.question);
      else if (ev.type === 'chunk') { live.chunk(ev); status('Javob beryapman...'); }
      else if (ev.type === 'done') live.done(ev);
      else if (ev.type === 'error') failed = ev.error;
    };
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const lines = buf.split('\n'); buf = lines.pop();
      lines.forEach(handle);
    }
    handle(buf);
    status(failed || 'Tayyor');
  } catch (e) { status(e.message || 'Serverga ulanib bo\'lmadi'); }
  setBusy(false);
}

// Automatic stop: watch the microphone level and send the question once the speaker goes quiet.
const SILENCE_MS = 1300;     // quiet for this long after speech = finished speaking
const NO_SPEECH_MS = 8000;   // nothing said at all for this long = cancel
const MAX_MS = 55000;        // never record longer than this
let watcher = null;

function watchSilence(stream, onDone, onNothing) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return null;                       // very old browser: manual stop only
  const ctx = new AC(), node = ctx.createAnalyser(), data = new Float32Array(2048);
  node.fftSize = 2048;
  ctx.createMediaStreamSource(stream).connect(node);
  const began = performance.now();
  let noise = 0, calibrated = 0, spoke = false, quietSince = 0;
  const timer = setInterval(() => {
    node.getFloatTimeDomainData(data);
    let sum = 0; for (const v of data) sum += v * v;
    const level = Math.sqrt(sum / data.length), now = performance.now();
    if (now - began < 400) { noise += level; calibrated++; return; }   // learn the room's noise first
    const threshold = Math.max(0.012, (calibrated ? noise / calibrated : 0) * 3);
    if (level > threshold) { spoke = true; quietSince = 0; }
    else if (spoke) {
      quietSince = quietSince || now;
      if (now - quietSince > SILENCE_MS) return onDone();
    }
    if (!spoke && now - began > NO_SPEECH_MS) return onNothing();
    if (now - began > MAX_MS) return onDone();
  }, 80);
  return { stop() { clearInterval(timer); ctx.close().catch(() => {}); } };
}

$('mic').onclick = async () => {
  if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
  if (busy) return;
  stopAudio();
  try {
    stream = await navigator.mediaDevices.getUserMedia(
      {audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true}});
  } catch (e) { status('Mikrofonga ruxsat berilmadi. Brauzer sozlamalarini tekshiring.'); return; }
  chunks = [];
  let cancelled = false;
  const rec = recorder = new MediaRecorder(stream);
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  rec.onstop = () => {
    watcher?.stop(); watcher = null;
    stream.getTracks().forEach(t => t.stop());
    $('mic').classList.remove('rec'); $('mic').setAttribute('aria-label', 'Gapirishni boshlash');
    if (cancelled) { status('Hech narsa eshitilmadi. Tugmani bosib, qaytadan ayting.'); return; }
    const blob = new Blob(chunks, {type: rec.mimeType || 'audio/webm'});
    send('/talk', blob, blob.type || 'audio/webm');
  };
  rec.start();
  const finish = () => { if (rec.state === 'recording') rec.stop(); };
  watcher = $('auto').checked
    ? watchSilence(stream, finish, () => { cancelled = true; finish(); }) : null;
  $('mic').classList.add('rec'); $('mic').setAttribute('aria-label', 'To\'xtatish va yuborish');
  status(watcher ? 'Tinglayapman... gapirib bo\'lganingizda o\'zim to\'xtayman'
                 : 'Tinglayapman... tugatish uchun yana bosing');
};

// A recorded question from a file goes the same way as a spoken one.
$('pick').onclick = () => {
  if (recorder && recorder.state === 'recording') { status('Avval yozishni tugating.'); return; }
  $('file').click();
};
$('file').onchange = () => {
  const f = $('file').files[0];
  if (f && !busy) {
    if (!f.size || f.size > 25 * 1024 * 1024) status('Fayl bo\'sh yoki juda katta (25 MB dan oshmasin).');
    else {
      stopAudio();
      send('/talk', f, f.type || 'application/octet-stream', (f.name.match(/\.(\w+)$/) || ['', ''])[1]);
    }
  }
  $('file').value = '';
};

$('auto').checked = store.get('auto') !== '0';
$('auto').onchange = () => store.set('auto', $('auto').checked ? '1' : '0');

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
  stopAudio(); status('Tayyor');
};
</script>
</body>
</html>
""".replace("/*NAV_CSS*/", NAV_CSS).replace("<!--NAV-->", NAV.replace('href="/"', 'href="/" aria-current="page"'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--asr-model", default=None,
                   help="ASR model or fine-tuned .ckpt (default: newest checkpoint, else base GigaAM)")
    p.add_argument("--llm", default=os.getenv("LLM_MODEL", "google/gemma-4-12b-it-qat-q4_0"))
    p.add_argument("--llm-fallback", default=os.getenv("LLM_FALLBACK"),
                   help="model on the same server that answers when --llm fails")
    p.add_argument("--no-llm", action="store_true",
                   help="only the STT and TTS test pages; kronk is not needed")
    p.add_argument("--tts-model", default=os.getenv("TTS_MODEL", "mms"),
                   help="voice: mms, girl, gapiring, gapiring-m1, indextts, indextts-<emotion>, or a Hugging Face VITS model id. "
                        "Several, comma-separated (mms,girl), let testers choose on the page")
    p.add_argument("--indextts-url", default=os.getenv("INDEXTTS_URL", "http://127.0.0.1:7861"),
                   help="where tts_indextts_server.py listens (for the voices indextts, indextts-happy, ...)")
    p.add_argument("--tts-speed", type=float, default=float(os.getenv("TTS_SPEED", "1.0")),
                   help="speaking rate (0.9 = a bit slower)")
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
    if not args.no_llm:
        try:
            models = [m["id"] for m in requests.get(args.base_url.rstrip("/") + "/models", timeout=10).json()["data"]]
        except Exception as e:
            raise SystemExit(f"kronk is not answering at {args.base_url} ({e}).\nStart it first: kronk server start")
        if args.llm not in models:
            raise SystemExit(f"LLM {args.llm!r} is not on kronk. Choose with --llm:\n  " + "\n  ".join(models))
        if args.llm_fallback and args.llm_fallback not in models:
            print(f"! Fallback LLM {args.llm_fallback!r} is not on kronk: running without a fallback.", flush=True)
            args.llm_fallback = None

    code = "" if args.no_code else (args.code or secrets.token_urlsafe(6))
    agent = Agent(asr_model, None if args.no_llm else args.llm, args.base_url, args.max_tokens, args.log_dir or None,
                  args.tts_model, args.tts_speed, args.indextts_url, args.llm_fallback)
    log_dir = agent.log_dir
    if agent.llm:
        print("Warming up the LLM (kronk loads it on first use) ...", flush=True)
        agent.log_dir = None  # the warm-up is not a tester: keep it out of the logs
        for _ in agent.stream_text("warmup", "Salom"):
            pass
        agent.history.clear()
        agent.log_dir = log_dir

    server = ThreadingHTTPServer((args.host, args.port), make_handler(agent, code))
    print(f"\nAccess code for testers: {code or '(none)'}\n"
          f"Saving recordings and logs to: {os.path.abspath(log_dir) if log_dir else '(nothing is saved)'}")
    print(f"\nReady: {agent.info()}\n"
          f"Test pages:       http://localhost:{args.port}/stt  and  /tts  (in a browser on this computer)\n"
          f"On your PC run:   ssh -L {args.port}:localhost:{args.port} kronk\n"
          f"then open:        http://localhost:{args.port}\n(Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
