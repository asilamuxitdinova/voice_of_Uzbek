"""Serve NeuronUz/NeuronAI-Uzbek (Qwen3-4B tuned for Uzbek, Apache-2.0) with the same HTTP API as Kronk.

    python neuron_server.py                    # http://127.0.0.1:11436/v1, about 9 GB of GPU memory
    python neuron_server.py --download-only    # just fetch the model (8 GB)

    python llm_baseline.py --base-url http://localhost:11436/v1 --model NeuronUz/NeuronAI-Uzbek
    LLM_BASE_URL=http://localhost:11436/v1 LLM_MODEL=NeuronUz/NeuronAI-Uzbek python agent_demo.py

Why not Kronk: this model's tokenizer rewrites o' -> ō and g' -> ḡ before the model and back after it,
and has 28,000 extra Uzbek pieces. The GGUF format has no place for the first, and llama.cpp picks the
extra pieces in another order (about 16% of words came out differently in a simulation on our demo
texts). Here the model's own tokenizer.json is used as it is, so we judge the model and not a conversion.

One answer at a time. Listens on this computer only, without a password: keep it that way.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "NeuronUz/NeuronAI-Uzbek"
REVISION = "e53811493580581562b7f0496279d5a88fc51a1e"  # checked 2026-12-25; weights and JSON only, no remote code
FILES = ["*.safetensors", "*.json", "chat_template.jinja"]
MAX_BODY = 1024 * 1024


class Neuron:
    def __init__(self, folder: str):
        import torch
        from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

        if not torch.cuda.is_available():
            raise SystemExit("No GPU found. Do not run this on a laptop.")
        self.torch = torch
        # Built straight from tokenizer.json: AutoTokenizer in transformers 5 may rebuild Qwen
        # tokenizers from the vocabulary, which would lose this model's own Uzbek rules.
        with open(os.path.join(folder, "chat_template.jinja"), encoding="utf-8") as f:
            template = f.read()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(folder, "tokenizer.json"),
                                                 chat_template=template, eos_token="<|im_end|>",
                                                 pad_token="<|endoftext|>", clean_up_tokenization_spaces=False)
        self.check_tokenizer()
        print("Loading the model ...", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).to("cuda").eval()
        self.eos = self.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        self.lock = threading.Lock()

    def check_tokenizer(self):
        ids = self.tokenizer("o'zbekiston", add_special_tokens=False)["input_ids"]
        expected = self.tokenizer.convert_tokens_to_ids("ōzbekiston")
        text = "Assalomu alaykum, o'g'lim! To'g'ri yo'l qayerda?"
        back = self.tokenizer.decode(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        if ids != [expected] or back != text:
            raise SystemExit(f"The tokenizer does not work as its authors made it: {ids} (expected [{expected}]), "
                             f"{back!r}. Do not judge the model's answers like this.")
        print("Tokenizer check: OK", flush=True)

    def answer(self, messages: list, max_tokens: int, temperature: float, think: bool, usage: dict):
        """Yields the answer piece by piece. `usage` is filled in when it is finished."""
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=think)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = inputs["input_ids"].to("cuda")
        cancelled, failure = threading.Event(), []

        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **_):
                return input_ids.new_full((input_ids.shape[0],), cancelled.is_set(), dtype=bool_type)

        bool_type = self.torch.bool
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95, "top_k": 20} \
            if temperature > 0 else {"do_sample": False}

        def work():
            try:
                with self.torch.inference_mode():
                    out = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                                              max_new_tokens=max_tokens, eos_token_id=self.eos,
                                              pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
                                              streamer=streamer, stopping_criteria=StoppingCriteriaList([Cancelled()]),
                                              **sampling)
                new = out[0, ids.shape[1]:]
                usage.update(prompt_tokens=ids.shape[1], completion_tokens=len(new),
                             total_tokens=ids.shape[1] + len(new),
                             finish="stop" if len(new) and int(new[-1]) in self.eos else "length")
            except Exception as e:
                failure.append(e)
                streamer.end()  # otherwise the reader below would wait forever

        with self.lock:
            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            try:
                for piece in streamer:
                    if piece:
                        yield piece
            finally:  # finished, or the caller hung up: never leave the GPU busy with an unread answer
                cancelled.set()
                thread.join()
        if failure:
            raise failure[0]


def make_handler(neuron: Neuron):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send_json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                return self.send_json({"object": "list", "data": [{"id": MODEL, "object": "model",
                                                                  "owned_by": "NeuronUz"}]})
            self.send_json({"error": {"message": "not found"}}, 404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_json({"error": {"message": "not found"}}, 404)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError("empty or too large body")
                req = json.loads(self.rfile.read(length))
                messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in req["messages"]]
                if not messages:
                    raise ValueError("no messages")
                if req.get("model") not in (None, MODEL):
                    raise ValueError(f"only {MODEL} is served here")
                max_tokens = min(max(int(req.get("max_tokens") or 512), 1), 4096)
                temperature = float(req.get("temperature", 0.6))
            except (ValueError, KeyError, TypeError) as e:
                return self.send_json({"error": {"message": f"bad request: {e}"}}, 400)

            usage, t0 = {}, time.time()
            pieces = neuron.answer(messages, max_tokens, temperature, bool(req.get("enable_thinking", False)), usage)
            head = {"id": f"chatcmpl-{time.time_ns()}", "created": int(t0), "model": MODEL}
            stream = bool(req.get("stream"))
            started = False
            try:
                if not stream:
                    text = "".join(pieces).strip()
                    finish = usage.pop("finish", "stop")
                    self.send_json({**head, "object": "chat.completion", "usage": usage, "choices": [
                        {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}]})
                else:
                    def event(delta, finish=None):
                        chunk = {**head, "object": "chat.completion.chunk",
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                        self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
                        self.wfile.flush()

                    for piece in pieces:
                        if not started:  # only now: a failure before the first word still gets a proper error
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                            self.end_headers()
                            started = True
                        event({"content": piece})
                    if not started:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.end_headers()
                        started = True
                    event({}, usage.pop("finish", "stop"))
                    self.wfile.write(b"data: [DONE]\n\n")
                took = time.time() - t0
                n = usage.get("completion_tokens", 0)
                print(f"{n} tokens in {took:.2f} s ({n / max(took, 1e-9):.0f} tok/s)", flush=True)
            except ConnectionError:
                print("The client hung up.", flush=True)
            except Exception as e:
                print(f"Failed: {type(e).__name__}: {e}", flush=True)
                if not started:
                    self.send_json({"error": {"message": "generation failed, see the server log"}}, 500)
            finally:
                pieces.close()

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=11436)
    p.add_argument("--download-only", action="store_true")
    args = p.parse_args()

    from huggingface_hub import snapshot_download
    print(f"Model files: {MODEL} @ {REVISION[:7]} (8 GB on the first run)", flush=True)
    folder = snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES)
    if args.download_only:
        return print(f"Downloaded to {folder}")

    neuron = Neuron(folder)
    text = "".join(neuron.answer([{"role": "user", "content": "Salom!"}], 20, 0.0, False, {}))  # warm-up
    print(f"Warm-up answer: {text}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(neuron))
    print(f"Ready: http://{args.host}:{args.port}/v1  model {MODEL}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
