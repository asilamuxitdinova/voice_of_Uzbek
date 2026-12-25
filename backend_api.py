"""HTTP API for our backend: speech -> text and text -> speech, without any LLM. Docs: API.md

agent_demo.py serves it on the models it has already loaded. It is off until a key is set:
    API_KEY=<long random string> python agent_demo.py ...
    (make one: python3 -c "import secrets; print(secrets.token_urlsafe(32))")

    GET  /api/v1/voices   loaded voices and models
    POST /api/v1/stt      audio file in the body -> {"text": ...}
    POST /api/v1/tts      {"text": ..., "voice": ..., "sample_rate": ...} -> WAV

Unlike the test pages, it saves nothing: no audio, no text, only sizes and times are printed.
"""
import hmac
import io
import json
import os
import time

import soundfile as sf

from asr_baseline import transcribe
from review_pages import voice_info

PREFIX = "/api/v1/"
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 300
MIN_AUDIO_SECONDS = 0.3
MAX_TEXT_CHARS = 500
SAMPLE_RATES = (8000, 16000, 24000)
WAIT_SECONDS = 30  # how long a request waits for the models before it gets "busy"


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def send(handler, status: int, body: bytes, content_type: str, headers: dict = None):
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)


def send_json(handler, status: int, obj: dict, headers: dict = None):
    send(handler, status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", headers)


class Models:
    """`with Models(agent):` the demo and the API share the models, one request at a time."""

    def __init__(self, agent):
        self.lock = agent.lock

    def __enter__(self):
        if not self.lock.acquire(timeout=WAIT_SECONDS):
            raise ApiError(503, "busy", "The models are busy. Try again in a few seconds.")

    def __exit__(self, *_):
        self.lock.release()


def voices(agent) -> dict:
    return {"default": agent.tts_label, "stt_model": agent.info()["asr"],
            "voices": [{"name": v, "commercial_use": voice_info(v)["production"]} for v in agent.voices]}


def stt(agent, data: bytes, suffix: str) -> dict:
    if not data:
        raise ApiError(400, "empty_body", "Send the audio file as the request body.")
    try:
        array, sr = agent.decode(data, suffix)
    except (Exception, SystemExit):  # load_audio raises SystemExit when ffmpeg can't read the file
        raise ApiError(422, "undecodable_audio", "This is not an audio file we can read.")
    duration = len(array) / sr
    if not MIN_AUDIO_SECONDS <= duration <= MAX_AUDIO_SECONDS:
        raise ApiError(422, "bad_duration", f"The audio is {duration:.1f} s long; it must be "
                                            f"{MIN_AUDIO_SECONDS} to {MAX_AUDIO_SECONDS} s.")
    with Models(agent):
        t0 = time.time()
        text = transcribe(agent.asr, array, sr, 1)
        took = time.time() - t0
    return {"text": text, "audio_seconds": round(duration, 2), "processing_seconds": round(took, 2)}


def tts(agent, data: bytes):
    """-> (WAV bytes, seconds of audio, seconds of work)"""
    try:
        req = json.loads(data)
    except ValueError:
        req = None
    if not isinstance(req, dict) or not isinstance(req.get("text"), str) or not req["text"].strip():
        raise ApiError(400, "bad_request", 'Send JSON with a non-empty "text".')
    text, voice, rate = req["text"].strip(), req.get("voice") or agent.tts_label, req.get("sample_rate", 24000)
    if len(text) > MAX_TEXT_CHARS:
        raise ApiError(400, "text_too_long", f"{len(text)} characters; the limit is {MAX_TEXT_CHARS}. "
                                             "Send one sentence per request.")
    if voice not in list(agent.voices):
        raise ApiError(400, "unknown_voice", "See GET /api/v1/voices for the voice names.")
    if rate not in SAMPLE_RATES:
        raise ApiError(400, "bad_sample_rate", f"sample_rate must be one of {', '.join(map(str, SAMPLE_RATES))}.")
    with Models(agent):
        t0 = time.time()
        try:
            wav, sr = agent.speak(text, voice)
        except ValueError:
            raise ApiError(422, "nothing_to_speak", "The text has no words this voice can read.")
        took = time.time() - t0
    if rate != sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=rate)
    buf = io.BytesIO()
    sf.write(buf, wav, int(rate), format="WAV", subtype="PCM_16")
    return buf.getvalue(), len(wav) / rate, took


def handle(agent, handler):
    """One request under /api/v1/. `handler` is agent_demo.py's request handler."""
    method, path = handler.command, handler.path.split("?")[0]
    try:
        data = b""
        if method == "POST":
            try:
                length = int(handler.headers.get("Content-Length", ""))
            except ValueError:
                raise ApiError(411, "length_required", "Send a Content-Length header.")
            if not 0 <= length <= MAX_AUDIO_BYTES:
                raise ApiError(413, "too_large", "The body must be at most 25 MB.")
            data = handler.rfile.read(length)
        key = os.environ.get("API_KEY", "").strip()
        if not key:
            raise ApiError(404, "api_disabled", "The API is switched off on this server.")
        given = handler.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {key}".encode()):
            time.sleep(1)  # slows down guessing
            raise ApiError(401, "unauthorized", "Send the header: Authorization: Bearer <API key>")

        route = (method, path[len(PREFIX):])
        if route == ("GET", "voices"):
            return send_json(handler, 200, voices(agent))
        if route == ("POST", "stt"):
            result = stt(agent, data, handler.audio_suffix())
            print(f"[api] STT {result['audio_seconds']} s audio, {result['processing_seconds']} s", flush=True)
            return send_json(handler, 200, result)
        if route == ("POST", "tts"):
            wav, seconds, took = tts(agent, data)
            print(f"[api] TTS {seconds:.1f} s audio, {took:.2f} s", flush=True)
            return send(handler, 200, wav, "audio/wav", {"X-Audio-Seconds": f"{seconds:.2f}",
                                                         "X-Processing-Seconds": f"{took:.2f}"})
        raise ApiError(404, "not_found", "Endpoints: GET voices, POST stt, POST tts (under /api/v1/).")
    except ApiError as e:
        send_json(handler, e.status, {"error": {"code": e.code, "message": e.message}},
                  {"Retry-After": "5"} if e.status == 503 else None)
    except ConnectionError:  # the client hung up: nobody to answer
        pass
    except Exception as e:
        print(f"[api] failed: {type(e).__name__}: {e}", flush=True)
        send_json(handler, 500, {"error": {"code": "internal_error", "message": "Something went wrong on our side."}})
