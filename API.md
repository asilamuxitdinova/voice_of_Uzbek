# Uzbek STT and TTS API

Two calls for the backend: **speech → text** (STT) and **text → speech** (TTS). The API has no LLM:
the backend decides what to answer.

```
caller's audio ──► POST /api/v1/stt ──► text ──► your backend / LLM ──► answer ──► POST /api/v1/tts ──► WAV ──► caller
```

> **Status: test version.** Use it to build and test the integration. The models are not approved for
> production yet, and the server handles one request at a time (see [Limits](#limits-and-speed)).

| | |
|---|---|
| Base URL | `https://uzvoice.sukoon.uz/api/v1` |
| Authentication | `Authorization: Bearer <API key>` on every request |
| Text encoding | UTF-8 |
| Privacy | API audio and texts are not saved on the server. Only durations are logged |

Ask the voice team for the key. Keep it on the backend: never put it in a web page, a mobile app or git.

## Speech to text: `POST /stt`

Send the audio file itself as the request body (not multipart, not base64).

| Header | Value |
|---|---|
| `Authorization` | `Bearer <API key>` |
| `Content-Type` | `audio/wav`, `audio/mpeg`, `audio/ogg`, `audio/webm`, `audio/mp4` or `audio/aac` |

- 0.3 seconds to 5 minutes, at most 25 MB. Any sample rate, mono or stereo (stereo is mixed to mono).
- Raw audio from a phone line (PCM or G.711 without a header) must be wrapped in a WAV file first.
- Send one finished utterance per request. There is no live streaming: the backend or phone system
  has to detect when the caller stops speaking.
- If the two sides of a call are on separate channels, send only the caller's channel.

```bash
curl -X POST https://uzvoice.sukoon.uz/api/v1/stt \
  -H "Authorization: Bearer $VOICE_API_KEY" \
  -H "Content-Type: audio/wav" \
  --data-binary @question.wav
```

```json
{
  "text": "assalomu alaykum buyurtmam qachon yetib keladi",
  "audio_seconds": 3.84,
  "processing_seconds": 0.52
}
```

About `text`:
- Uzbek in Latin script, **lowercase, without punctuation**, and numbers are usually written as words
  (`o'n besh`, not `15`). The apostrophe is a plain `'`.
- It can be an empty string if no speech was recognized. Ask the caller to repeat.
- It can contain mistakes, most often in names, Russian words and noisy audio. If you pass it to an
  LLM, say in the prompt that it comes from speech recognition. Confirm important details (order
  number, address, amount) with the caller.

## Text to speech: `POST /tts`

Send JSON, get a WAV file back (16-bit PCM, mono).

| Field | Type | Required | Meaning |
|---|---|---|---|
| `text` | string | yes | Uzbek text in Latin script, up to 500 characters |
| `voice` | string | no | A voice name from `GET /voices`. Default: `gapiring` |
| `sample_rate` | number | no | `24000` (default), `16000` or `8000`. Use `8000` for ordinary phone lines |

```bash
curl -X POST https://uzvoice.sukoon.uz/api/v1/tts \
  -H "Authorization: Bearer $VOICE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"text": "Assalomu alaykum! Sizga qanday yordam bera olaman?", "voice": "gapiring", "sample_rate": 8000}' \
  --output answer.wav
```

The response body is the audio (`Content-Type: audio/wav`). Two extra headers: `X-Audio-Seconds` (length
of the audio) and `X-Processing-Seconds`.

Tips:
- **Send one sentence per request** and start playing the first while you request the second. The audio
  comes back only when the whole text is done, so a long text means a long silence for the caller.
- Punctuation helps the voice pause in the right places. Digits are fine, the voice reads them itself.
- Markdown symbols (`*`, `#`, `_`, brackets) are removed before reading.
- Save the audio of fixed phrases (greeting, "please wait") and reuse it instead of requesting it each time.

### Voices

| Name | Voice |
|---|---|
| `gapiring` | female, neutral (default) |
| `gapiring-m1` | male, neutral |
| `gapiring-f1-<manner>` | female with a manner |
| `gapiring-m1-<manner>` | male with a manner |

Manners: `warm`, `cheerful`, `empathetic`, `calm`, `dictation`, `persuasive`, `brisk`, `serious`.
Example: `gapiring-m1-serious`. In our tests `warm` laughed too much, so neutral is the default.
The final voice has not been chosen yet, so keep the name in your configuration, not in the code.

## Voice list: `GET /voices`

Returns the voices that are loaded now. It is also a simple check that the API and the key work.

```json
{
  "default": "gapiring",
  "stt_model": "GigaAM (fine-tuned, ...) + KenLM ...",
  "voices": [
    {"name": "gapiring", "commercial_use": true},
    {"name": "gapiring-m1", "commercial_use": true}
  ]
}
```

## Errors

Every error from the API is JSON. Use `code` in your program; `message` is for people and may change.

```json
{"error": {"code": "unknown_voice", "message": "See GET /api/v1/voices for the voice names."}}
```

| Status | `code` | What to do |
|---|---|---|
| 400 | `empty_body`, `bad_request`, `text_too_long`, `unknown_voice`, `bad_sample_rate` | Fix the request |
| 401 | `unauthorized` | Check the key and the `Bearer ` prefix |
| 404 | `not_found`, `api_disabled` | Check the address, or ask us to switch the API on |
| 411 | `length_required` | Send a `Content-Length` header (HTTP libraries do this for you) |
| 413 | `too_large` | Audio is over 25 MB |
| 422 | `undecodable_audio`, `bad_duration`, `nothing_to_speak` | The file or text can't be used. Don't retry it |
| 500 | `internal_error` | Retry once, then tell us |
| 503 | `busy` | Wait the seconds in `Retry-After`, then retry |

Status 413, 502 or 504 can also come from the web server in front of the API, with an HTML body.
502 usually means the service is restarting: retry after about a minute.

## Limits and speed

- **One request at a time**, shared by STT, TTS and the demo website. Others wait up to 30 seconds, then
  get `503 busy`. This is enough for integration, not for several real calls at once.
- STT: about 0.5–0.7 s for a short question.
- TTS: about 3.6 s per 100 characters.
- Set your HTTP timeout to at least 60 s for short utterances and sentences.
- STT quality: about 8% of words wrong on clear read speech. It has not been measured on phone calls or
  casual speech, where you should expect more mistakes.

## Examples

Python (`pip install requests`):

```python
import os
import requests

BASE = "https://uzvoice.sukoon.uz/api/v1"
HEADERS = {"Authorization": f"Bearer {os.environ['VOICE_API_KEY']}"}


def speech_to_text(wav: bytes) -> str:
    r = requests.post(f"{BASE}/stt", data=wav, headers={**HEADERS, "Content-Type": "audio/wav"}, timeout=60)
    r.raise_for_status()
    return r.json()["text"]


def text_to_speech(text: str, voice: str = "gapiring", sample_rate: int = 8000) -> bytes:
    r = requests.post(f"{BASE}/tts", headers=HEADERS, timeout=60,
                      json={"text": text, "voice": voice, "sample_rate": sample_rate})
    r.raise_for_status()
    return r.content


question = speech_to_text(open("question.wav", "rb").read())
answer = your_backend(question)  # your LLM or rules
open("answer.wav", "wb").write(text_to_speech(answer))
```

Node.js 18 or newer:

```js
const BASE = "https://uzvoice.sukoon.uz/api/v1";
const auth = { Authorization: `Bearer ${process.env.VOICE_API_KEY}` };

async function check(r) {
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r;
}

export async function speechToText(wavBuffer) {
  const r = await check(await fetch(`${BASE}/stt`, {
    method: "POST", headers: { ...auth, "Content-Type": "audio/wav" }, body: wavBuffer,
  }));
  return (await r.json()).text;
}

export async function textToSpeech(text, voice = "gapiring", sampleRate = 8000) {
  const r = await check(await fetch(`${BASE}/tts`, {
    method: "POST", headers: { ...auth, "Content-Type": "application/json" },
    body: JSON.stringify({ text, voice, sample_rate: sampleRate }),
  }));
  return Buffer.from(await r.arrayBuffer());
}
```

## Voice credit

The voice's license (CC BY 4.0) allows commercial use but requires this credit wherever it is used, for example
on the product's About page: *Voice: Gapiring by Gapi (https://gapi.uz), based on Kyutai Pocket TTS, CC BY 4.0.*

---

For the voice team: the code is in `backend_api.py`, served by `agent_demo.py`. It is off until `API_KEY` is
set in the service's environment. To change the key, replace it there and restart the service.
