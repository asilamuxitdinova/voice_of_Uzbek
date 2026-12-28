"""Step 1.2 - LLM baseline: send Uzbek test prompts to a model served by kronk.

kronk exposes an OpenAI-compatible API, so this works with any such server.
Run it once per candidate model, then open the results file and score each answer 1-5.

Usage:
    python llm_baseline.py                                   # lists the models on kronk
    python llm_baseline.py --model google/gemma-4-12b-it-qat-q4_0
    python llm_baseline.py --model <alloma-id> --apst        # uzlm/alloma models
(kronk default: http://localhost:11435/v1; override with --base-url or LLM_BASE_URL)
"""
import argparse
import json
import os
import re
import time

import requests

DEFAULT_SYSTEM = (
    "Siz foydali ovozli yordamchisiz. Faqat o'zbek tilida (lotin yozuvida), "
    "qisqa va aniq javob bering. Javoblaringiz ovoz orqali o'qiladi, shuning uchun "
    "ro'yxat, jadval va maxsus belgilardan foydalanmang."
)

# uzlm/alloma models have Uzbek tokens spelled with "APST" instead of the apostrophe
# (e.g. "oAPSTzbek"). Sending "APST" makes their tokenizer ~2x more efficient. Use --apst.
APOSTROPHES = re.compile(r"[’‘‚‛ʻʼʽʾʿˈˊˋˌˍ'`´]")


def to_apst(text: str) -> str:
    return APOSTROPHES.sub("APST", text)


def from_apst(text: str) -> str:
    return text.replace("APST", "'")


CYRILLIC = re.compile(r"[Ѐ-ӿ]")
RUSSIAN_ONLY = re.compile(r"[ыщьЫЩЬ]")  # letters Uzbek Cyrillic basically never uses
COMMON_EN = {"the", "and", "is", "are", "you", "your", "with", "for", "this", "that"}


def flags(text: str) -> str:
    out = []
    if CYRILLIC.search(text):
        out.append("CYRILLIC")
    if RUSSIAN_ONLY.search(text):
        out.append("RUSSIAN?")
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if words and sum(w in COMMON_EN for w in words) / len(words) > 0.05:
        out.append("ENGLISH?")
    if re.search(r"^\s*([-*•]|\d+\.)\s", text, re.M) or "**" in text or "#" in text:
        out.append("MARKDOWN")
    return ", ".join(out) or "-"


def chat(base: str, model: str, messages: list, max_tokens: int, think: bool = False):
    """One chat completion on kronk -> (answer text, full response JSON).

    Thinking models (Gemma 4, Qwen3, ...) first write hidden reasoning, and those tokens count
    towards max_tokens. With a small limit the reasoning used everything and "content" came back
    EMPTY (all Gemma 4 answers of 2026-11-27). A voice agent needs short, fast answers, so thinking
    is switched off unless think=True. kronk's request field for that is "enable_thinking".
    """
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3}
    if not think:
        body["enable_thinking"] = False
    r = requests.post(f"{base}/chat/completions", json=body, timeout=300)
    r.raise_for_status()
    data = r.json()
    choice = data["choices"][0]
    answer = (choice["message"].get("content") or "").strip()
    if not answer:
        usage = data.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        print(f"  ! EMPTY answer from {model}: finish_reason={choice.get('finish_reason')}, "
              f"completion_tokens={usage.get('completion_tokens')}, reasoning_tokens={reasoning}, "
              f"has reasoning_content={bool(choice['message'].get('reasoning_content'))}", flush=True)
    return answer, data


def chat_stream(base: str, model: str, messages: list, max_tokens: int, think: bool = False,
                timeout: float = 300):
    """Like chat(), but yields the answer piece by piece while the LLM is still writing.

    Lets the voice agent start speaking the first sentence before the rest exists.
    """
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3,
            "stream": True}
    if not think:
        body["enable_thinking"] = False
    with requests.post(f"{base}/chat/completions", json=body, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                event = json.loads(payload)
                if event.get("error"):  # the server gave up after it had started to answer
                    raise requests.RequestException(f"{model}: {event['error']}")
                delta = event["choices"][0].get("delta", {}).get("content")
            except (ValueError, KeyError, IndexError, AttributeError):
                continue
            if delta:
                yield delta


class LLM:
    """A main model and an optional fallback on the same kronk server.

    If the main model fails before it has said anything, the same question goes to the fallback. On
    kronk both don't fit on the GPU, so the first fallback answer waits until the fallback is loaded.
    To avoid swapping models on every question, it then stays in use for RETRY_AFTER seconds.
    If the whole kronk server is down, both fail.
    """
    RETRY_AFTER = 600
    LOAD_TIMEOUT = 300   # the first answer includes loading the model
    READY_TIMEOUT = 30   # a loaded model that is silent this long has failed

    def __init__(self, base: str, main: str, fallback: str = None):
        self.base, self.main = base, main
        self.fallback = fallback if fallback != main else None
        self.used = main       # which model gave the last answer
        self.loaded = None     # the model that answered last, so it is in the GPU memory
        self.main_failed = None

    def stream(self, messages: list, max_tokens: int):
        order = [self.main] + ([self.fallback] if self.fallback else [])
        if self.fallback and self.main_failed is not None \
                and time.monotonic() - self.main_failed < self.RETRY_AFTER:
            order.reverse()
        for i, model in enumerate(order):
            self.used, spoke = model, False
            timeout = self.READY_TIMEOUT if self.loaded == model else self.LOAD_TIMEOUT
            try:
                for piece in chat_stream(self.base, model, messages, max_tokens, timeout=timeout):
                    spoke, self.loaded = True, model
                    yield piece
                if model == self.main:
                    self.main_failed = None
                return
            except requests.RequestException as e:
                self.loaded = None
                if model == self.main:
                    self.main_failed = time.monotonic()
                print(f"! LLM {model} failed: {e}", flush=True)
                if spoke or i == len(order) - 1:  # half an answer was already spoken, or nobody is left
                    raise
                print(f"  Asking {order[i + 1]} instead", flush=True)


def pick_model(base_url: str) -> str:
    r = requests.get(f"{base_url}/models", timeout=30)
    r.raise_for_status()
    models = [m["id"] for m in r.json().get("data", [])]
    # kronk also serves models from other projects, so never guess - make the user choose.
    listing = "\n  ".join(models) or "(none)"
    raise SystemExit(f"Please choose a model with --model. Models on the server:\n  {listing}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "http://localhost:11435/v1"))
    p.add_argument("--model", default=os.getenv("LLM_MODEL"))
    p.add_argument("--prompts", default="prompts_uz.txt")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--max-tokens", type=int, default=300)
    p.add_argument("--think", action="store_true",
                   help="leave the model's thinking mode on (slower; needs a much larger --max-tokens)")
    p.add_argument("--apst", action="store_true",
                   help="replace apostrophes with APST in the input (for uzlm/alloma models)")
    args = p.parse_args()
    enc = to_apst if args.apst else (lambda s: s)

    base = args.base_url.rstrip("/")
    model = args.model or pick_model(base)
    with open(args.prompts, encoding="utf-8") as f:
        prompts = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    os.makedirs("results", exist_ok=True)
    safe = re.sub(r"[^\w.-]", "_", model) + ("_apst" if args.apst else "")
    out_path = f"results/llm_{safe}.md"
    total_time = total_tokens = 0

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# LLM baseline: {model}{' (APST input)' if args.apst else ''}\n\n")
        f.write("Score each answer 1-5 (grammar / stays in Uzbek / useful).\n\n")
        for i, prompt in enumerate(prompts, 1):
            t0 = time.time()
            answer, data = chat(base, model, [
                {"role": "system", "content": enc(args.system)},
                {"role": "user", "content": enc(prompt)},
            ], args.max_tokens, think=args.think)
            dt = time.time() - t0
            answer = from_apst(answer)
            ntok = (data.get("usage") or {}).get("completion_tokens", 0)
            total_time += dt
            total_tokens += ntok

            print(f"\n[{i}/{len(prompts)}] {prompt}\n-> {answer}\n   ({dt:.1f}s, flags: {flags(answer)})")
            f.write(f"## {i}. {prompt}\n\n{answer}\n\n")
            f.write(f"_time: {dt:.1f}s, tokens: {ntok}, flags: {flags(answer)}_  \n**Score:** __/5\n\n")

        speed = f"{total_tokens / total_time:.1f} tok/s" if total_tokens else "n/a"
        summary = f"Average {total_time / len(prompts):.1f}s per answer, {speed}"
        f.write(f"---\n{summary}\n")

    print(f"\n{summary}\nResults saved to {out_path} - open it and fill in the scores.")


if __name__ == "__main__":
    main()
