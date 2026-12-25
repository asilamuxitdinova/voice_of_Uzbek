# Uzbek LLMs on Hugging Face: research for the drivers' call centre (2026-12-21)

Goal: choose the "reasoning" model between the STT and the TTS. It must speak good Uzbek, follow
the company's answers (given to it later through retrieval), run on our own GPU, and allow
commercial use. Sources: Hugging Face search (by name and by the `uz` language tag), the model
cards, and the public [UzLiB leaderboard](https://github.com/tahrirchi/uzlib/blob/main/LEADERBOARD.md)
(Uzbek spelling and word-meaning questions). Benchmarks are the authors' own unless marked UzLiB.

## Main finding

**Recent general models now beat most Uzbek fine-tunes.** The 2024–2025 Uzbek fine-tunes
(Behbudiy, alloma, bxod) were built on Llama 3 / Mistral and score below today's Gemma 4 on UzLiB.
Behbudiy's Llama 8B Uz even scores below the plain Llama it came from. The newer NeuronUz models
show the same: their own table puts the plain Qwen3.5-4B above alloma-8B and Behbudiy's models on
most Uzbek tests. So the Uzbek label alone is no reason to prefer a model.

## Uzbek fine-tunes found

| Model | Size | Built on | License | Commercial use | Notes |
|---|---|---|---|---|---|
| [NeuronUz/NeuronAI-Uzbek](https://huggingface.co/NeuronUz/NeuronAI-Uzbek) | 4B | Qwen3-4B | Apache-2.0 | ✅ | **Best open model on UzLiB (0.662)**, mostly from spelling questions (0.718); meaning in context only 0.333. Uzbek tokenizer, 22% fewer tokens. Small, so fast |
| [NeuronUz/MustaqiLLM](https://huggingface.co/NeuronUz/MustaqiLLM) | 5.2B | own architecture (Qwen3-like) | Apache-2.0 | ✅ | Fluent Uzbek chat (Latin and Cyrillic), Russian too. The card says plainly: **no world knowledge** (chance on MMLU), no safety training, 4k context. Runs only with `transformers` (not llama.cpp/vLLM without converting). Knowledge would come from our documents anyway |
| [NeuronUz/NeuronAI-4B](https://huggingface.co/NeuronUz/NeuronAI-4B) | 4B | Qwen3.5-4B | **CC BY-NC 4.0** | ❌ without a paid licence | Strongest scores in its own table (UzLiB 61%, TUMLU 45%, MMLU-uz 57%). Commercial licence by contacting the authors |
| [uzlm/alloma-8B-Instruct](https://huggingface.co/uzlm/alloma-8B-Instruct) (also 3B, 1B) | 8B | Llama 3.1 8B | Llama 3.1 licence | ✅ with conditions | Uzbek tokenizer (1.7 tokens/word vs 3.5). Good translation scores, weaker English. 4k-token training context. Needs an apostrophe workaround (`'` → `APST`) |
| [behbudiy/Mistral-Nemo-Instruct-Uz](https://huggingface.co/behbudiy/Mistral-Nemo-Instruct-Uz) | 12B | Mistral Nemo | Apache-2.0 | ✅ | 2024. UzLiB 0.380, below the plain Mistral Nemo (0.410) |
| [behbudiy/Mistral-7B-Instruct-Uz](https://huggingface.co/behbudiy/Mistral-7B-Instruct-Uz) | 7B | Mistral 7B v0.3 | Apache-2.0 | ✅ | 2024. UzLiB 0.420 |
| [behbudiy/Llama-3.1-8B-Instruct-Uz](https://huggingface.co/behbudiy/Llama-3.1-8B-Instruct-Uz) | 8B | Llama 3.1 8B | Llama 3.1 licence | ✅ with conditions | 2024. UzLiB 0.277, below plain Llama 3.1 8B (0.375) |
| [bxod/Llama-3.2-3B-Instruct-uz](https://huggingface.co/bxod/Llama-3.2-3B-Instruct-uz) | 3B | Llama 3.2 3B | Llama 3.2 licence | ✅ with conditions | UzLiB 0.283 |
| [OrifjonKenjayev/qwen2.5-7b-uzbek](https://huggingface.co/OrifjonKenjayev/qwen2.5-7b-uzbek-GGUF) | 7B | Qwen2.5 7B | **CC BY-NC 4.0** | ❌ | New (Dec 2026), no evaluation |
| Small or experimental (gemma-3 270M–4B "uzs", gpt2-uzb, UZI1 270M, Spark-X "uncensored") | ≤4B | various | mixed | — | Too small, untested or unsuitable for a customer-facing agent |

"Llama licence, with conditions": commercial use is allowed below 700 million monthly users, with
"Built with Llama" credit and Meta's acceptable-use policy.

## General open models, for comparison (UzLiB)

| Model | UzLiB | License | Note |
|---|---:|---|---|
| Gemma 4 31B | 0.554 | Apache-2.0 | Best general open model on UzLiB |
| **Gemma 4 26B-A4B** | **0.548** | Apache-2.0 | Almost as good, and fast: only ~4B parameters work per word. Needs downloading (removed from kronk in the 17 Dec cleanup) |
| Gemma 3 27B / 12B | 0.495 / 0.468 | Gemma terms | Older generation |
| Qwen3.5 27B / 9B | 0.454 / 0.431 | Apache-2.0 | |
| Llama 3.1 8B | 0.375 | Llama licence | |
| Gemma 4 12B, E4B | not listed | Apache-2.0 | The 12B is what the demo uses now |

For scale: the best closed cloud models reach 0.78–0.85, which shows how far open models still are
on Uzbek spelling and meaning. Cloud models are not an option for drivers' personal data anyway.

## Shortlist for our own test

UzLiB measures spelling and word meaning, not whether a model follows instructions, sticks to the
facts it is given, or answers briefly on the phone. So the choice needs our own driver questions.
Candidates, all allowed for commercial use:

1. **Gemma 4 26B-A4B**: strongest open general model that is still fast. Main candidate.
2. **Gemma 4 12B**: the current demo model, as the baseline.
3. **Gemma 4 E4B**: smallest Gemma, for speed on phone calls.
4. **NeuronAI-Uzbek (4B)**: the Uzbek specialist, best open UzLiB score, small and fast.
5. **MustaqiLLM (5.2B)**: fluent Uzbek chat; with our documents supplying the facts its missing
   knowledge matters less. Harder to serve (`transformers` only).

Left out: the CC BY-NC models (NeuronAI-4B, OrifjonKenjayev's Qwen) unless the company buys a
licence, and the 2024 Llama/Mistral fine-tunes, which score below today's general models.
alloma-8B could be added as an extra Llama-based check.

## Side find for the STT

[islomov/rubai-corrector-transcript-uz](https://huggingface.co/islomov/rubai-corrector-transcript-uz)
(300M) cleans up ASR transcripts of mixed Uzbek/Russian speech, for example turning Russian
written in Latin back into Cyrillic. It could help with the code-switching problem the seniors
found. Its licence is not stated in the card's metadata: check before any use.
