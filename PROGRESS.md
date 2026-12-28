# Progress & Results Log

Every result, number, and decision goes here, newest at the bottom of each section.
Raw outputs stay in `results/`. This file is the summary.

---

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA L4, 24 GB VRAM (23034 MiB usable) |
| Driver / CUDA | 595.91.07 / 13.2 |
| Python (server venv) | 3.14 |
| PyTorch | cu128 wheels |
| Inference server | kronk (built on yzma / llama.cpp), runs in `tmux` session `kronk` |
| kronk API | **`http://localhost:11435/v1`** (OpenAI-compatible; the default in the scripts). kronk also listens on 9000 and 11445 (not the API). All bound to 127.0.0.1 |
| kronk model IDs | `google/gemma-4-12b-it-qat-q4_0`, `google/gemma-4-E4B_q4_0-it`, `google/gemma-4-26B_q4_0-it`, Qwen2.5-7B (exact ID: check `/v1/models`) |
| Models registered in kronk | via hard links (`ln`) from `~/models` into `~/.kronk/models/...`, so no extra disk space is used |
| Repo on server | `~/voice_of_Uzbek` |
| Disk (2026-11-27) | 193 GB total, 124 GB used, **70 GB free**. Not enough for the ~66 GB+ Phase 2 training data plus checkpoints, so ask for more or train on a compressed subset |
| Disk analysis (2026-11-27, `results/disk_report.txt`) | /home 111 GB: `~/models` 52 GB (Gemma/Qwen GGUFs, hard-linked into kronk, so counted once), caches 17 GB (uv 12, pip 4.1, go-build 1.3), HF cache 12 GB, 4 venvs ~25 GB (this project 7.6, plus comp_vision, adaptive_mfa, go-json-tuner), comp_vision data/outputs ~7 GB. **Two models stored twice** (separate copies in kronk): Qwen2.5-Coder-7B (4.7 GB) and gojson-1.5b (1.0 GB) |
| Cleanup plan | `disk_cleanup.sh` (dry run by default, `--yes` to apply): caches + de-duplicating the two models = **~23 GB, lossless** → ~93 GB free. Optional, needs a decision: old HF downloads (whisper-turbo 1.6 GB, navai small/medium, call-center ~3 GB each), Qwen2.5-Coder-14B (9 GB, other project?), unused venvs of finished projects. Keep the Gemma GGUFs until the LLM is chosen |
| Cleanup result (2026-11-27) | Ran `disk_cleanup.sh --yes`: free space **67 → 73 GB (+6 GB)**, not the estimated 23 GB. Why: **uv hard-links its cache into the venvs**, so the 12 GB uv cache was mostly the same data as the 4 venvs, and deleting the cache names freed ~nothing. The de-duplication (5.3 GB) worked. If kronk still holds the old Qwen-Coder copy open, its space comes back after a kronk restart (`sudo lsof +L1 \| grep gguf`). Script fixed: it now counts only single-name files and reports the real `df` change |

**GGUF models already on the server (`~/models`):**

| Model | Use for this project |
|---|---|
| gemma-4-12b-it-qat-q4_0 | ⭐ Main LLM candidate |
| gemma-4-E4B_q4_0-it | ⭐ Fast/low-latency candidate |
| gemma-4-26B_q4_0-it | Quality ceiling (~15 GB VRAM, check fit with ASR+TTS) |
| Qwen2.5-7B-Instruct-Q4_K_M | Comparison baseline |
| qwen2.5-3b, SmolLM2-1.7B | Skip (too small / English-only) |
| Qwen2.5-Coder-*, *-gojson-* | Skip (other projects) |

---

## Phase 0: Setup ✅ Done (2026-11-26)

- `setup.sh` completed and the GPU was detected.
- **Issue:** `datasets<4` crashes on Python 3.14 (`TypeError: Pickler._batch_setitems()`).
  **Fix:** `asr_baseline.py` now downloads FLEURS files directly from the Hub and no longer uses the `datasets` library.

---

## Phase 1: Baseline 🔄 In progress

### 1.1 ASR: stock Whisper on FLEURS Uzbek test

| Date | Model | Samples | WER | CER | Speed | Notes |
|---|---|---|---|---|---|---|
| 2026-11-26 | openai/whisper-large-v3-turbo | 100 (100 unique sentences) | **147.3%** | **103.2%** | 0.92 s/sample | Raw score, unusable. See the analysis below |
| 2026-11-26 | same output, converted Cyrillic→Latin | 100 | 132.4% | 48.7% | – | Script fixed. Average still inflated by a few hallucination loops |
| 2026-11-26 | same, **median per sentence** | 100 | **89%** | **27%** | – | The "typical sentence" picture |

**What the HYP lines show (analysis of `results/asr_openai_whisper-large-v3-turbo.txt`):**

| Failure type | Count / 100 | Example |
|---|---|---|
| Writes in **Kazakh-style Cyrillic** (ұ, қ, ғ, ң, і, ә) instead of Uzbek Latin | 86 | REF `qayta qurish sa'y harakatlarini` → HYP `кайта құруш сайхаракатларын` |
| **Hallucination loops / wrong alphabet** (e.g. Ethiopic `ጡ ጡ ጡ …`) | ~5 (14 with non-Latin/Cyrillic text) | single sentences with WER 450%, 1564%, 2018% |
| Latin, but wrong spelling and word boundaries | the rest | REF `biroq hali ham qushlar` → HYP `uraq hálxam kusar` |

**Interpretation:**
- Whisper **hears the sounds fairly well**: the median CER after script conversion is 27%, and the hypothesis word count matches the reference (median ratio 1.0).
- But it **doesn't know Uzbek spelling**. It writes Uzbek the way Kazakh is written, so almost every word gets one or two letters wrong, and the WER stays around 90%.
- 5% of the clips trigger runaway hallucination loops that inflate the average.
- This is good news for Phase 2. Fine-tuning mainly has to teach **spelling and script**, not hearing, and that usually improves quickly.

**Conclusion:** stock Whisper cannot do Uzbek, so **Phase 2 (ASR fine-tuning) is mandatory**, and the outlook is promising.

**Next:**
- [x] Inspect the REF/HYP lines to find the failure type → Kazakh-style Cyrillic + ~5% loops
- [x] Re-score with Cyrillic→Latin conversion → median CER 27%
- [x] Test ready-made Uzbek Whisper fine-tunes with `bash asr_compare.sh` → results below
- [x] Added fair scoring, `--beams`, and `--audio-dir` (own recordings + `.txt` references + MEANING OK column)
- [ ] Test on own recordings: `bash asr_compare.sh 0 --audio-dir test_audios` (FLEURS may be in navai-uz's training data)
- [ ] Try `--beams 5` on FLEURS and on own recordings
- [x] Added `ai-sage/GigaAM-Multilingual` (`large_ctc` 600M and `@ctc` 220M) to `asr_baseline.py` and `asr_compare.sh` (2026-11-27). Remote code reviewed and pinned (large_ctc `3905cd5`, ctc `2f8a571`). Audio over 25 s is split at quiet points (pyannote not needed)
- [x] Run GigaAM on FLEURS → **winner**, see 1.1d
- [x] Run `Kotib/uzbek_stt_v1` on FLEURS → **6.3% fair WER, best so far**
- [~] Kotib on own voice messages (`PATTERN='audio_*' SET=my_voice bash run_test_set.sh Kotib/uzbek_stt_v1`): ⚠️ **hallucination loop** on `audio_2026-11-27_14-02-35.ogg` (14.8 s). After the real text, it repeated `sog' bo'linglar.` ~45 times, and took 14.5 s for 14.8 s of audio. The audio really does contain `sog' bo'ling` 3–4 times (the call-center model transcribed it correctly), and Kotib got stuck in that repetition. This is a known Whisper failure. CTC models like GigaAM can't loop this way. Possible fixes if Kotib stays: `repetition_penalty` / `no_repeat_ngram_size`, a compression-ratio check with a retry, or a hard max-length limit
- [ ] Then run on `test_set/`
- [ ] Run GigaAM on own recordings: `python asr_baseline.py --model ai-sage/GigaAM-Multilingual --audio-dir test_audios`
- [ ] Add `.txt` references (what was actually said) to `test_audios/` so own-recording WER can be measured

### 1.1d ASR: GigaAM-Multilingual vs Whisper (FLEURS, same 100 clips, 2026-11-27)

| Model | WER (basic) | **WER (fair)** | CER (fair) | Perfect sentences | Speed | License |
|---|---|---|---|---|---|---|
| 🏆 **Kotib/uzbek_stt_v1** (whisper-medium, 769M) | 9.3% | **6.3%** | **1.4%** | **48/100** | 2.01 s/clip (5 beams) | Apache-2.0 |
| ai-sage/GigaAM-Multilingual (large_ctc, 600M) | 11.1% | 8.1% | 1.4% | 35/100 | **0.35 s/clip** | MIT |
| navai-uz/whisper-medium-uzbek | 14.1% | 11.3%* | 2.9% | 30/100 | 2.04 s/clip | Apache-2.0 |

\* navai's fair WER was recomputed from the saved, already-normalized lines, which loses a few ordinals like `15-yanvar`. On the same basis, GigaAM gets 8.6%, so the honest gap is **8.6% vs 11.3%**.

- **Kotib (added 2026-11-27):** on the same basis (recomputed from the saved lines), **Kotib 6.6% vs GigaAM 8.6% vs navai 11.3%**. Median sentence WER 4%, and 48/100 sentences are perfect. Sentence by sentence vs GigaAM: Kotib better on **37**, GigaAM on **19**, and **44** ties. Errors: foreign names (`jeyms paget`→`james paket`), a few real misses (`tarkib topgan`→`tark etayotgan`, `o'liklar`→`o'riklari`). ⚠️ Its training data is "custom" 1,600 h, so we can't rule out that FLEURS train was in it. ⚠️ **~6× slower than GigaAM** (2.0 vs 0.35 s/clip, with 5 beams). Own recordings will decide.
- Sentence by sentence: GigaAM is better on **42**, navai on **20**, and **38** are ties. The worst GigaAM sentence is 36% WER, vs 72% for navai.
- **~6× faster** than navai-medium, though navai ran with 5-beam search (see the beam note below).
- GigaAM wins even though navai was **trained on FLEURS** and GigaAM (as far as we know) wasn't.
- No Cyrillic in the output, even though GigaAM's alphabet includes Cyrillic letters.
- Remaining errors: foreign names (`jeyms`→`jemes`, `t rex`→`terex`, `martelli`→`marteli`), joined/split compounds (`qora qayin`→`qoraqayin`, `o'rta yer`→`o'rtayer`, which are partly spelling conventions), a few suffixes.
- Output is lowercase with no punctuation, while Whisper call-center adds punctuation. For an LLM this doesn't matter much.

⚠️ **Beam-search finding:** transformers 5's ASR pipeline **silently uses `num_beams=5`** when nothing is passed. So *all* Whisper results above (FLEURS and own recordings) already used 5 beams, and the `--beams 5` runs on own recordings were identical to the normal runs. Fixed in `asr_baseline.py`: `num_beams` is now always passed, the default is 5 (keeps old numbers comparable), and **`--beams 1` = real greedy** (2.3× faster in a CPU test). The duplicate `*_beam5_test_audios.txt` files can be deleted.

### 1.1e Own recordings (`test_audios/`, 7 conversational voice messages, 83 s, no references yet)

No WER without `.txt` references. Qualitative comparison of the transcripts:
- **Abduqayum call-center** gives the most coherent output on this conversational speech, with punctuation and capitalization (`Boraman, Xudo xohlasa. Borganda yana mazza qilib ishlaymiz.`).
- **navai-medium** makes meaning-changing errors on casual speech: `Xudo xohlasa` → `xudo xoʻrlashdi`, `sogʻ boʻling` → `sogʻinmiz salomatni salqin`.
- **navai-small** is worse still (`aqlni saqlantirilar`, `kinomalar`).
- This matches the benchmark authors' warning: FLEURS (read speech) flatters models, and conversational speech is much harder.
- Speed (real-time factor): small 0.10, medium 0.18, call-center 0.21.
- GigaAM hasn't been run on these yet.

### 1.1b ASR: ready-made Uzbek Whisper fine-tunes (same 100 FLEURS test clips)

| Date | Model | WER | CER | Median sentence WER | Perfect sentences | Speed | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-27 | **navai-uz/whisper-medium-uzbek** | **14.1%** | **4.8%** | 10% | 27/100 | 2.04 s/sample | 🏆 Best. ⚠️ Trained with FLEURS data, so the score may be flattering |
| 2026-11-27 | navai-uz/whisper-small-uzbek | 17.0% | 5.4% | 14% | 21/100 | 1.11 s/sample | Nearly as good at ~2× the speed |
| 2026-11-27 | Abduqayum/whisper-uzbek-medium-callcenter | 19.5% | 6.1% | 17% | 15/100 | 2.03 s/sample | **Not** trained on FLEURS, so this is an honest out-of-domain score. Trained on phone speech, while FLEURS is clean read speech |
| 2026-11-26 | openai/whisper-large-v3-turbo (stock) | 147.3% | 103.2% | 89% (after translit) | – | 0.92 s/sample | Reference |

**Fair re-scoring (2026-11-27)** of the same outputs with `uz_text.norm_fair`: numbers as words, Cyrillic→Latin, `km`→`kilometr`. FLEURS references write numbers as digits (`1963`), while the models say them as words (`ming to'qqiz yuz oltmish uch`), and basic scoring counted those as errors:

| Model | WER (basic) | **WER (fair)** | CER (fair) |
|---|---|---|---|
| navai-uz/whisper-medium-uzbek | 14.1% | **11.3%** | 2.9% |
| navai-uz/whisper-small-uzbek | 17.0% | **14.3%** | 3.6% |
| Abduqayum/whisper-uzbek-medium-callcenter | 19.5% | **16.3%** | 4.0% |
| openai/whisper-large-v3-turbo | 147.3% | 130.5% | 52.2% |

→ About **3 points of the 14% were fake errors** caused by spelling conventions. **From now on, report WER (fair).**

**What the remaining errors look like:**
- No Cyrillic output and no hallucination loops in any of the three models.
- Most errors are **suffix variations** (`harakatlarini` → `harakatlarni`, `ichimliklar` → `ichimliklari`) and **foreign names** (`jeyms paget` → `james paket`, `greyt yarmutdagi` → `great yarmarkadagi`, `t rex`).
- Very few errors come from apostrophes or word splitting (1–2 and 6–7 per model).
- Some "errors" are mistakes in the FLEURS reference itself: the REF says `januniy`, and navai-medium wrote the correct `janubiy`.
- The call-center model often writes `h` as `x` (`hujayra` → `xo'jayra`), probably a spelling habit from its training transcripts.

**Speed note:** the medium models are ~2× slower than turbo (24 decoder layers vs 4). FLEURS clips are ~10–12 s long, so 2 s is a real-time factor of ~0.2. A typical 3–5 s voice-agent question would take ~0.6–1 s. If that's too slow, convert to CTranslate2 (faster-whisper) later, which is typically 2–4× faster. kronk was also using the GPU during this test.

**Conclusion:** ASR went from unusable (147%) to good (14–20%) **without any training**. Phase 2 changes from "must fine-tune" to **"start from navai-uz/whisper-medium-uzbek (or small) and fine-tune on our own domain recordings"**. The deciding test is now **your own recordings**, especially if the agent will take phone calls, where the call-center model may win.

### 1.2 LLM: Uzbek prompts via kronk

Score = average of the 1–5 manual scores over 20 prompts in `prompts_uz.txt`.

| Date | Model | Avg score | Avg time/answer | tok/s | Common problems (flags) |
|---|---|---|---|---|---|
| 2026-11-27 | gemma-4-12b-it-qat-q4_0 | _not scored yet_ | 11.0 s | 27.3 | |
| 2026-11-27 | gemma-4-E4B_q4_0-it | _not scored yet_ | 4.9 s | 53.1 | |
| 2026-11-27 | gemma-4-26B_q4_0-it | _not scored yet_ | 6.6 s | 45.0 | Faster than the 12B despite its size, probably a mixture-of-experts model (only part of it runs per token) |
| 2026-11-27 | Qwen2.5-7B-Instruct-Q4_K_M | _not scored yet_ | 2.8 s | 35.0 | Short answers, hence the low time |
| | uzlm/alloma-8B-Instruct Q4_K_M (`--apst`) | | | | |
| | uzlm/alloma-8B-Instruct Q4_K_M (no APST) | | | | |

⚠️ **The Gemma 4 rows above are invalid (found 2026-12-07).** Gemma 4 is a thinking model: it writes hidden reasoning first, and those tokens count towards `max_tokens`. With our limit of 300 the reasoning used everything, so the answer came back **empty**: 20 of 20 for the 12B, 17 of 20 for the 26B, 15 of 20 for the E4B (every run stopped at exactly 300 tokens). Qwen2.5 has no thinking mode and answered all 20. The times and tok/s for Gemma measured reasoning, not answers.
- Found when `voice_pipeline.py` crashed in TTS with `narrow(): length must be non-negative`: the empty LLM answer reached the voice model.
- Fix: `llm_baseline.chat()` now sends kronk's `"enable_thinking": false` (`--think` turns it back on). Empty answers are reported with `finish_reason` and the reasoning token count. The pipeline prints the ASR text and the answer as soon as it has them, and stops with a clear message if either is empty.
- [ ] Re-run `llm_baseline.py` for the three Gemma 4 models, then score all LLMs.
- [ ] First end-to-end run with the fine-tuned GigaAM (ASR loaded fine next to kronk; no timings yet).

### 1.3 TTS

| Date | Model | Clarity (clear / robotic / hard to understand) | Speed (audio s / gen s) | Notes |
|---|---|---|---|---|
| | facebook/mms-tts-uzb-script_cyrillic | | | |
| | uzlm/sayro-tts-1.7B | | | Gated: access requested? License OK for our use? Built-in speaker or reference voice? |

**Voice work started (2026-12-08).** Testers of the demo said the MMS voice sounds "scary" (robotic male voice). Uzbek voices found on Hugging Face (searched 2026-12-08; nothing listened to yet):

| Model | Type | License | Voice | Effort to try |
|---|---|---|---|---|
| `MuzaffarSharofitdinov/mms-tts-uzbek-girl-voice_cyrillic` | VITS, fine-tune of MMS, 16 kHz | CC-BY-4.0 (commercial OK with credit) | Built-in female | **None: same code as MMS.** `--model girl` |
| `Abduqayum/uzbek-tts-natural-speech-chatterbox` | Chatterbox, ~30 h audiobook speaker | MIT | Built-in voice + cloning | Separate environment + a fine-tuning repo |
| `mrmuminov/Qwen3-TTS-12Hz-0.6B-Uzbek` | Qwen3-TTS 0.6B | Apache-2.0 | Unknown (card not readable without login) | Same environment as sayro (`.venv-tts`) |
| `uzlm/sayro-tts-1.7B` | Qwen3-TTS 1.7B | other, gated | Unknown | `setup_sayro.sh` ready, access never requested |
| `Anadilorg/Anadil_Uzbek_TTS` | VoxCPM2 LoRA, 48 kHz | MIT | Needs a reference clip | Separate environment, ~9 GB memory |
| `mrmuminov/f5-tts-uzbek` | F5-TTS | CC-BY-NC-4.0 (non-commercial) | Needs a reference clip | Separate environment |
| ElevenLabs eleven_v3 / v4 | Cloud API | Paid | Many voices | API key; text leaves the server |

- Step 1 (ready, not run): `tts_baseline.py --model girl` against `--model mms` on the same sentences. The voice is now a setting everywhere: `--tts-model` / `--tts-speed` in `agent_demo.py` (or `TTS_MODEL` in the service file) and `--tts-model` in `voice_pipeline.py`. A fixed random seed keeps the voice identical between sentences.
- **Step 1 result (2026-12-08):** the user listened to the female VITS voice: "still giving a robot vibe". Not good enough.
- **Trying `openlimi/IndexTTS-2.5-Uzbek-TTS` next (user's pick, 2026-12-08).** Uzbek LoRA on IndexTTS-2.5: copies a voice from one short reference clip and has 8 emotion controls (happy, angry, sad, afraid, disgusted, melancholic, surprised, calm). `setup_indextts.sh` (two stages) and `tts_indextts.py` are written, not run.
  - License: bilibili Model Use License. Commercial use is allowed below 100 million monthly users / RMB 1 billion revenue; keep the notices; don't use it to train other commercial AI models.
  - Needs: ~6 GB GPU memory (per the card), Python 3.10–3.11 in its own uv environment, a reference voice clip from someone who agreed.
  - ⚠️ Trust: published 2026-12-04 by an unknown author, 0 downloads, no samples or quality numbers. It ships pickled `.pt` checkpoints and needs an export script from a small third-party GitHub repo with no pinned version. Stage 1 of the setup prints what that script loads and runs, for review before stage 2 executes it.
  - Unknown until measured: speed (it generates token by token, so it will be much slower than VITS), output sample rate, real quality.
- **Decision (2026-12-08): keep every voice and let teammates' tests decide.** Nothing is removed. The demo can now load several voices at once (`TTS_MODEL=mms,girl`); testers pick one from a list on the page, each turn is logged with the voice used, and `demo_report.py` shows ratings per voice. IndexTTS runs in its own environment, so it joins this list only after its listening test passes.
- **IndexTTS connected to the demo (2026-12-08, code only).** `tts_indextts_server.py` keeps the model loaded in its own environment and serves it on `127.0.0.1:7861`; the demo treats `indextts` (neutral) and `indextts-<emotion>` (for example `indextts-happy`) as voices next to `mms` and `girl`, so `TTS_MODEL=mms,girl,indextts,indextts-happy` puts all four in the picker. If the service is down, the demo starts without those voices. Still to do on the server: install (stage 1), review, export (stage 2), start the service. Nothing of this has run yet.
- **Newer Uzbek voices found (2026-12-16, from model cards only, nothing listened to or run):** no independent comparison of Uzbek TTS exists, so our own listening test decides.
  - `islomov/gapi-uz-gapiring-v2` (Nov 2026): **best fit on paper.** CC-BY-4.0, built-in voices `f1`/`m1`, `operator` and `assistant` roles with manners (warm, calm, empathetic ...), own number/date normalizer, streaming. **Runs on CPU** (card: Large int8 2.8-3.8x real time, ~0.1 s to first audio, 0.75 GB RAM), so it would avoid kronk's GPU limit and the office connection. Can learn a new voice from ~1 h of recordings. The site must credit the author.
  - **Gapiring added to the demo (user's decision, 2026-12-16; code only, not run yet):** voices `gapiring` (f1) and `gapiring-m1`, role operator, manner warm; other manners as `gapiring-f1-calm`. Package pinned to 0.2.0 and the model to commit e084370; the package was scanned first (no commands, network only for the model download). It gets the text with digits, because it reads numbers, dates and prices itself.
  - `aisha-org/navoiy-tts` (Jul 2026): CosyVoice2, 600 h Uzbek, expressive, Apache-2.0; needs a GPU, the CosyVoice runtime and a reference clip.
  - Not for production: `k2-fsa/OmniVoice` (weights CC-BY-NC), `bosonai/higgs-tts-3-4b` and `fish-audio-s2pro-uzbek` (non-commercial).
- Step 2 if the female VITS voice is still not good enough: Chatterbox (MIT) or the Qwen3-TTS models, which sound far more natural but are slower and need their own environment. GPU memory is tight next to Gemma 12B (13 GB) and GigaAM.

### 1.4 End-to-end pipeline

| Date | ASR model | LLM | ASR s | LLM s | TTS s | Total s | Notes |
|---|---|---|---|---|---|---|---|
| | | | | | | | Target: < 1.5 s total |

---

## Ready-made Uzbek models found on Hugging Face (2026-11-27)

| Part | Model | Base | Size | License | Notes |
|---|---|---|---|---|---|
| LLM | `uzlm/alloma-8B-Instruct` | Llama-3.1-8B-Instruct | 16 GB bf16 | Llama 3.1 | Continual pretraining on 3.6B tokens (33% Uzbek) + SFT. Custom Uzbek tokenizer (1.7 tokens/word vs 3.5). Author benchmarks: best of the 8B Uzbek models on Uz→En translation. Recommends replacing `'` with `APST` in input. No official GGUF |
| LLM | `kmamaroziqov/alloma-8b-q4` | alloma-8B | 4.9 GB | – | Third-party Q4_K_M GGUF, unverified. Can be tested in kronk directly |
| LLM | `uzlm/alloma-3B-Instruct`, `-1B-` | Llama-3.2 | small | Llama 3.2 | Low-latency options |
| TTS | `uzlm/sayro-tts-1.7B` | Qwen3-TTS-12Hz-1.7B | 3.8 GB + 0.7 GB | other (**gated**: request access and read the license) | Trained on Uzbek YouTube speech (IT, news, podcasts with Tashkent dialect). Ships `uzbek_normalizer.py`. Likely far better than MMS |
| ASR | `Kotib/uzbek_stt_v1` (Kotibai & Rubai) | whisper-medium | 3.1 GB | **Apache-2.0** | ~1,600 h, 3-stage curriculum (foundation 725 h → robustness 394 h → domain 474 h). Handles Russian loanwords in Latin (`brat`, `davay`). Their own score: 16.7% WER over 8 mixed test sets (clean 6–11%, noisy 12–24%, dialects 16–25%), not comparable to our FLEURS numbers. Added 2026-11-27 |
| ASR | `navai-uz/whisper-medium-uzbek` | whisper-medium | ~1.5 GB | Apache-2.0 | Common Voice 22 + FLEURS + FeruzaSpeech. ⚠️ Trained on FLEURS, so the FLEURS test score may look better than real use |
| ASR | `Abduqayum/whisper-uzbek-medium-callcenter` | whisper-medium | ~1.5 GB | Apache-2.0 | 780 h dataset, call-center domain |
| ASR | `hostmepanda/whisper-large-v3-turbo-uzbek-ct2` | turbo | – | – | CTranslate2 format (faster-whisper), not transformers |

| ASR | **`ai-sage/GigaAM-Multilingual`** (600M) | Conformer CTC, 70+ languages | – | **MIT**, not gated | **7.3% WER on FLEURS Uzbek** out of the box (their numbers: digits excluded, numbers→words), vs 11.3% fair for navai-medium. CTC = very fast. Strong candidate, see below (added 2026-11-27) |
| ASR | `rustam1221/uzbek-asr-gigaam` | GigaAM-Multilingual + Uzbek fine-tune + KenLM | 600M / 220M | other (**gated**) | **8.1% WER on real spontaneous speech** (podcasts, interviews), while whisper-large-v3-turbo-uzbek gets 38.6% on the same test |

**Plan change:** test these in Phase 1, and use the winners as the **starting point** for Phase 2/3 fine-tuning instead of the stock models.

### Open Uzbek speech datasets (found 2026-11-27)

| Dataset | Hours | License | Labels | Use for |
|---|---|---|---|---|
| `openlimi/uzbek-speech-1700h` | **1,634** (train 1,585 / val 23 / test 25) | mixed open (check sources) | crowd + automatic; ⚠️ **converted to the new Uzbek alphabet** (`text_orig` keeps the old one) | Biggest. Deduplicated, no test leakage |
| `uzinfocom-edu-ai/uzbek-asr-curated-701h` | 701 | Apache-2.0 | Common Voice + UzbekVoice + ISSAI USC + islomov news/IT/podcasts | ❌ **Audio not uploaded (checked 2026-11-27):** only `audios/00` exists (~0.2 GB), shards 01–99 are 404, though the commit says "166 GB". Unusable as published, so rebuild it from the original sources below |
| `Abduqayum/Uzbek-STT-Dataset-780h` | 780 | other | ⚠️ **Gemini-generated** transcripts (mostly right) | Audiobooks, podcasts, IT talks |
| `issai/Uzbek_Speech_Corpus` (USC) | 105 | **MIT** | Manual, checked by native speakers | Clean studio speech, 958 speakers |
| Common Voice (e.g. `fsicoli/common_voice_22_0`, `uz`) | ~150+ | **CC0** | Crowd-verified | Read speech, many speakers |
| `DavronSherbaev/uzbekvoice-filtered` | large | Apache-2.0 | Filtered UzbekVoice | Read speech |
| `islomov/{news,it,podcasts_tashkent_dialect}_youtube_uzbek_speech_dataset` | 3 sets | **Apache-2.0** | YouTube | News, IT, Tashkent dialect |
| `k2speech/FeruzaSpeech` | – | other (gated) | – | Single speaker (TTS too) |
| `sarulab-speech/yodas2_sidon` / YODAS2 | – | CC-BY-3.0 | YouTube, automatic | Very large multilingual, contains Uzbek |

**Evaluation sets:**
| Dataset | What | Why it matters |
|---|---|---|
| `rustam1221/uzbek-asr-benchmark-spontaneous` | 311 clips, 2 h of **spontaneous** speech (podcasts, interviews, code-switching), human-verified | "Models score 2–3× better on FLEURS than on real conversation." This is the honest test for a voice agent |
| `OvozifyLabs/asr_evaluate_set` | small eval set | Apache-2.0 |

**Text data for the LLM (Phase 3):** `AsrorAsr/uzbek-customer-support-dialogs`: 990 support dialogs, 27 intents, Apache-2.0.

**TTS data:** `firdavsus/TTS_dataset_single_speaker` (CC-BY-4.0, pre-tokenized audio, not raw wav), `MuzaffarSharofitdinov/uzbek-tts-*` (gated).

**Storage size of the usable sources** (checked 2026-11-27): ISSAI USC 9.5 GB · islomov news 15.9 GB · islomov IT 15.8 GB · islomov podcasts 11.1 GB · uzbekvoice-filtered 14.1 GB (≈ 66 GB, ~540 h together, without Common Voice) · openlimi 1634 h = 118.6 GB.

### Phase 2 plan: fine-tune GigaAM-Multilingual (2026-11-27)
- Official MIT training code: `salute-developers/GigaAM` → `train_utils/train.py`. It continues training a finished CTC model from TSV manifests (`path`, `duration`, `transcription_raw`), with `--raw_text`, `--precision bf16` and `--activation_checkpointing`.
- Prior evidence: `rustam1221/uzbek-asr-gigaam` fine-tuned the same model and got 14.4% → **10.4%** WER on spontaneous speech (→ 8.1% with KenLM).
- Data: rebuild the 701 h mix from the originals (USC, islomov ×3, uzbekvoice-filtered, Common Voice uz). Text must match GigaAM's 71-character alphabet: lowercase, `ʻ`→`'`, numbers as words (`uz_text.py`), no ö/ğ/ş/ç.
- Keep out of training: FLEURS (our test), `test_set/`, and the spontaneous benchmark's source rows. Check YouTube overlap.
- Risks: forgetting Russian (code-switching), so use a low LR or mix in some Russian. GigaAM probably already saw Common Voice uz, so expect the biggest gains on conversational/news speech.
- Cheaper add-on: a KenLM n-gram LM with CTC beam search (pyctcdecode), worth ~1–2 points without GPU training.

### Phase 2 build status (2026-11-28)

Scripts written and **tested end to end on CPU** with the 220M model (setup → data prep → 2 training steps → checkpoint → evaluation). GPU speed and memory are still unknown, and the `--trial` run on the server measures them.

| Piece | What it does | Tested |
|---|---|---|
| `prepare_data.py` | One parquet at a time → 16 kHz mono FLAC + `train/val/test_usc.tsv`. Transcripts cleaned to GigaAM's alphabet (numbers→words, Cyrillic skipped). Resumable, disk guard | ✅ 3 sources × 40 rows, then 2 × 150 rows. FLAC = **0.059 GB per audio hour** → ~620 h ≈ **37 GB** |
| `setup_gigaam_train.sh` | Official GigaAM repo (MIT) at commit `e9bbf2e`, installed `--no-deps` (it pins onnx versions that may lack Python 3.14 wheels), plus Lightning/editdistance/tensorboard | ✅ Python 3.14 |
| `train_gigaam.py` | Wraps official `train_utils/train.py`: bf16, activation checkpointing, weights-only checkpoints (2.4 GB, best 2), LR 2e-5, effective batch 32, max 30 s, `--trial` | ✅ 2 steps: val loss 0.190 → 0.164 |
| `asr_baseline.py --model <ckpt>` | Loads fine-tuned weights into the reviewed HF GigaAM model | ✅ 552/552 tensors, loaded == checkpoint |

**Problems found and fixed while testing:**
- **78% of the YouTube clips are 20–30 s long.** The trainer's default 20 s limit would have dropped them, so prep and training both use 30 s now.
- **The official loader reads non-WAV files with one `ffmpeg` process per clip, every epoch**, which is too slow for ~400k clips. The launcher swaps in a direct `soundfile` FLAC reader.
- **Crash after validation:** GigaAM's rotary-position buffer grows during validation under `torch.inference_mode`, and the next training step then fails (*"Inference tensors cannot be saved for backward"*). This could also have crashed a long GPU run at any validation check. The launcher runs validation with `inference_mode=False` (no_grad).
- **The trainer's text cleaner keeps digits, but GigaAM's alphabet has none.** Numbers would silently vanish from targets, so prep converts them to words first.
- **Python 3.14 DataLoader crash on the server** (`Can't pickle local object AudioDataset._make_encoder.<locals>.<lambda>`): 3.14 switched the Linux default from `fork` to `forkserver`, which pickles the dataset for each worker. The launcher sets `fork` again (fixed 2026-11-28; the CPU test had used `--workers 0`, so it missed this).
- **Trial run OOM on the server (2026-11-28):** `CUDA out of memory` at the first optimizer step. **kronk (pid 760941) held 13.2 GB of the 22 GB GPU** for a loaded LLM, leaving training ~9 GB. **kronk must be stopped while training.** The launcher now checks free GPU memory first (`--min-gpu-free-gb 18`) and lists the processes using it, and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The pickling fix was confirmed: the run reached the optimizer step.
- Harmless warning "418 modules in eval mode at the start of training": the official module calls `self.train()` at every training stretch.

**Trial run on the L4 ✅ (2026-11-28, kronk stopped):** GigaAM large_ctc, batch 8 × accumulate 4 (= 32 clips/step), bf16, activation checkpointing, max 30 s → **fits in memory**.
- Speed: **~4.2 s per optimizer step** (50 steps = 212 s) → 1,000 steps ≈ 70 min, **6,000 steps ≈ 7 h**.
- Validation (320 held-out clips): val WER **8.0% at step 50 → 7.75% at step 100**, val loss 3.80 → 3.82.
- Single-batch train loss jumped 5.17 → 64.4 (likely a batch of long 30 s clips; CTC loss grows with length). Validation stayed stable. Watch the smoothed curve in TensorBoard during the real run.
- Trial checkpoint: `checkpoints/models/multilinguallargectc_..._100steps_.../...step=000100-val_wer=0.0775.ckpt` (can be deleted, 2.4 GB).

**Real run finished ✅ (2026-11-29):** 6,000 steps (6 validation rounds of 1,000 steps). **Best checkpoint = the last one, step 6000, val WER 8.08%** (on 60 val batches ≈ 960 clips; not comparable with the trial's 7.75% on 20 batches). The best being the final step means it was still improving, so more steps may help.
Checkpoint: `checkpoints/models/multilinguallargectc_lr2e-5_wd0.01_b8_agb4_6000steps_vcs1000_acckpt_vfb60_raw_dur0.1-30s_pr-bf16mixed/gigaam-multilingual_large_ctc-epoch=05-step=006000-val_wer=0.0808.ckpt`
- [x] Evaluate on FLEURS and on `test_set/` (2026-11-29)

**Fine-tuned evaluation (2026-11-29, greedy decoding / beams 1):**

| Model | FLEURS WER | FLEURS WER (fair) | CER (fair) | s/clip |
|---|---|---|---|---|
| Kotib/uzbek_stt_v1 | — | 6.3% | — | 2.0 |
| GigaAM base | 11.1% | **8.1%** | 1.4% | 0.35 |
| **GigaAM fine-tuned (step 6000)** | 12.3% | **9.9%** | 1.5% | 0.36 |

- **FLEURS got worse (+1.8 points fair WER), but mostly because of spelling style, not recognition.** 46 of 100 hypotheses changed. Most of the new "errors" copy the spelling used in our training transcripts (USC, YouTube, uzbekvoice), which differs from FLEURS's book style:
  - Words joined that FLEURS separates: `sa'yharakatlarini`, `bo'lsada`, `xulqatvor`, `shtabkvartirasi`, `pastbaland`, `grekfalsafiy`. Each one counts as 2 word errors.
  - Apostrophes dropped: `tog dovolari`, `ananaviy`, `doimy`. These are a few real regressions.
  - Shortened forms: `klome` for kilometr.
  - Real improvements too: `boshqalarda`, `kivu`, `ichimliklar`, `bas`.
- **Real calls (`test_set/`, 20 calls, 54 min) got clearly better.** RTF 0.02, the same speed as before.
  - **No more Cyrillic mixed in.** Base wrote `тех поддержка`, `где то`, `мой район`; fine-tuned writes Latin (`texpodderzhka`, `moy rayon`).
  - **Far fewer dropped words.** For example, base kept about half of test12; fine-tuned recovers the whole dialogue ("feruzania beringlar bundan keyin boshqadan telefon qilsangiz bularga tushasiz ... iskandar nomeri bo'lsa beringlar").
  - Better colloquial Uzbek: `xo'p` (base wrote `hop`), `menga`, `assalomu alaykum`, `tuzukmisiz`, `necha oydan beri bermayapti`.
  - Some joined-word errors remain: `bo'ladilarbuyo'qqa`, `bo'ldixop`.
- **Decision:** use the **fine-tuned checkpoint as the agent's ASR**. It is 6× faster than Kotib, does not loop, and is better on our domain (call-center speech). FLEURS book-style WER is not our target.
- Ideas for next time:
  - (a) Score `test_set/` properly. **Started 2026-11-29:** draft references for 8 calls (~10.5 min) are in `test_set_refs/`. They need correcting by ear, then run `asr_baseline.py ... --audio-dir test_set --refs test_set_refs` for fine-tuned, base and Kotib. **Waiting (2026-11-29):** other people on the team are writing transcripts of the test audios; use theirs when ready.
  - (b) Train longer, since the best checkpoint was the last one.
  - (c) Add a fair-WER rule that ignores joined vs separated compounds, so FLEURS reflects recognition rather than spelling.

**ElevenLabs Scribe (paid cloud API) added for comparison (2026-12-01):** `python asr_baseline.py --model elevenlabs/scribe_v2` (or `scribe_v3`, its successor). Needs `ELEVENLABS_API_KEY` on the server. Request uses `language_code=uzb` and no audio-event tags. ElevenLabs' own docs rate Uzbek as "Good (>10% to ≤20% WER)" for Scribe v2. Not open source and billed per audio, so it is a benchmark rather than an agent candidate unless it clearly wins. Zero data retention is enterprise-only, so **don't send the real customer calls (`test_set/`) without approval**; FLEURS is public. Their TTS models eleven_v3 and eleven_v4 list Uzbek, which could be an option for commercial TTS.

**ElevenLabs Scribe v2 result (2026-12-01, FLEURS 100):** WER 12.8%, **fair WER 10.6%, CER 2.6%**, 1.13 s per clip (network). That is worse than GigaAM base (8.1% / 1.4%), the fine-tuned model (9.9% / 1.5%) and Kotib (6.3%). The CER is almost 2× GigaAM's, so these are real letter errors, not spelling style: `say` for sa'y, `do'dalar` for to'dalar, `o'rik tarvi odisi` for o'liklar vodiysi, plus English spellings of names (`great yarmouth`). Paid plans use the same model, so upgrading would not lower the WER. **Decision: no ElevenLabs for ASR; stay with GigaAM (fine-tuned).** ElevenLabs remains a possible TTS option.

Kotib on `test_set/` (greedy decoding): 693 s for 54 min of audio (RTF 0.21), about **13× slower than GigaAM** (RTF 0.02).

**(Earlier plan):** the real run, `python train_gigaam.py --max-steps 6000` in tmux (~7 h, kronk must stay stopped), then evaluate the best checkpoint on FLEURS (vs GigaAM 8.1%, Kotib 6.3%) and on `test_set/`.

⚠️ **New official Uzbek Latin alphabet (law of 21 Oct 2026):** `oʻ`→`ö`, `gʻ`→`ğ`, `sh`→`ş`, `ch`→`ç` (per the openlimi card). Our models, prompts and other datasets use the **old** alphabet. **Decision needed:** which alphabet the agent uses. Never mix both in one training set without converting.

⚠️ **Overlap warning (from the benchmark authors):** the same YouTube recordings appear in several Uzbek datasets. Check for test/train overlap before trusting scores.

---

## Licenses of the models we use (checked on Hugging Face, 2026-11-27)

All are free to download and run. There are no per-use fees; the only cost is the server. But "free" ≠ "any use allowed":

| Model | License | Commercial use? |
|---|---|---|
| ai-sage/GigaAM-Multilingual | MIT | ✅ Yes |
| openai/whisper-* | MIT | ✅ Yes |
| navai-uz/whisper-*, Abduqayum call-center, Kotib/uzbek_stt_v1 | Apache-2.0 | ✅ Yes |
| google/gemma-4-* (12B, E4B, 26B-A4B) | Apache-2.0 | ✅ Yes |
| Qwen/Qwen2.5-7B-Instruct | Apache-2.0 | ✅ Yes |
| uzlm/alloma-* | Llama 3.1 Community License | ✅ Yes, with conditions: "Built with Llama" attribution, acceptable-use policy, special license above 700M monthly users |
| **facebook/mms-tts-uzb** | **CC-BY-NC-4.0** | ❌ **Non-commercial only.** Fine for testing, but it can't ship in a commercial product |
| uzlm/sayro-tts-1.7B | other (gated) | ❓ Read its license before use |
| rustam1221/uzbek-asr-gigaam | other (gated) | ❓ Read its license before use |

Training datasets also have their own licenses (see the dataset table). A model fine-tuned on non-commercial data may inherit restrictions.

---

## Move to an on-prem machine (2026-12-09)

- The seniors refused a bigger cloud server and offered a more powerful **on-prem computer** instead. The user is installing Ubuntu on it; after that, SSH access, then the project continues there only.
- `setup_indextts.sh` was **not** run on kronk; it will run on the new machine.
- Until the move is done, kronk keeps serving the live demo (`uzbek-agent` service, `uzvoice.sukoon.uz` through nginx).
- **The computer (2026-12-15, reported by the user):**

| | On-prem computer | kronk (cloud) |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q, **96 GB**, 300 W | L4, 24 GB |
| CPU | Ryzen 9 9950X, 16 cores / 32 threads | – |
| RAM | 182 GB | ~30 GB |
| Disk | 4 TB NVMe for the system (3.4 TB free) + a 4 TB and a 2 TB NVMe, both not mounted (contents unknown: **do not format without asking**) | 73 GB free (2026-11-27) |
| System | Ubuntu 26.04.1, driver 595.112.07 / CUDA 13.2, user `asila` | driver 595 / CUDA 13.2 |

- **Network:** no SSH *into* it (office ports blocked, no VPN). Outgoing works: GitHub, Hugging Face, PyPI and outgoing SSH (port 22 to GitHub). So the user works at the computer directly and it pulls everything itself: code from GitHub, public models from their sources, the fine-tuned checkpoint from kronk with `scp`.
- **Open problem:** teammates can't reach a demo page hosted there. Needs IT (an allowed tunnel or an open port). Until then kronk keeps the public demo.
- Missing tools: `uv`, `ffmpeg`.
- **Fine-tuned GigaAM verified there (2026-12-15):** same checkpoint (step 6000), same FLEURS 100 clips: WER 12.3%, **fair WER 9.9%**, fair CER 1.5%, i.e. identical to kronk. **0.12 s per clip** vs 0.36 s on the L4 (3x faster).
- **IndexTTS setup reviewed before running (2026-12-15):** read the export script in full and searched the modules it uses for risky calls (commands, network, unsafe loading); none found on the export path. `setup_indextts.sh` now pins both GitHub repos to the reviewed commits and skips the unused extras (deepspeed, flash-attn, web UI). Not run yet.
- **IndexTTS installed and Uzbek weights exported on the on-prem computer (reported 2026-12-16):** 198 fine-tuned tensors loaded, 0 unexpected, 96 adapters merged, step 3000. Only a harmless `gradient_checkpointing` deprecation warning. The Uzbek `gpt.pth` is active. Listening test not done yet.
- [x] Ubuntu installed · [x] GPU driver · [x] repo + venv (`setup.sh`) · [x] fine-tuned checkpoint copied from kronk · [ ] IndexTTS set up · [ ] kronk + LLM installed · [ ] demo moved

- **Full agent on the on-prem computer (2026-12-16):** can use kronk's LLM through an outgoing `ssh -L 11435:localhost:11435`, with IndexTTS running locally. Commands given, result not reported yet. IndexTTS on the public site needs a connection into the office: waiting for approval.
- **Agent page accepts uploaded recordings (2026-12-16)** next to the microphone and typing (up to 60 s, 25 MB). Syntax-checked, not run yet.

- **Gapiring judged better by the user (2026-12-16)** after listening: the leading voice for production. Scores from the seniors are still to come.

### Path to production (proposed 2026-12-16, not decided)

1. **Scope:** one job, one channel (website or phone), and who takes over when the agent can't help. Still open, and everything below depends on it.
2. **Approval** by the seniors (checklist below).
3. **Gaps to close:** (a) the LLM knows nothing about the company, so it needs approved answers and a hand-over to a person; (b) no measured WER on real calls; (c) the demo answers one person at a time (`Agent.lock`); (d) latency never measured; (e) monitoring, backups, data retention and consent, security review.
4. **Pilot** with a few real users and a person watching, then widen step by step.

**First channel: phone calls (user, 2026-12-16).** What this adds:
- A connection to the company's phone system (unknown yet: which one, where it runs, SIP or not). If it is inside the office, the on-prem computer could reach it over the internal network, with no public access needed.
- Turn-taking on the server: end-of-speech detection, stopping when the caller interrupts, silence and hang-up handling. The browser does part of this now.
- Phone-quality sound (usually 8 kHz). `test_set/` holds real calls, so it is the right test once the references are ready. Gapiring must also be judged through a phone.
- Hand-over to a human operator, and a recording notice at the start of the call.
- To check with a lawyer: where callers' recordings may be stored. kronk is in the USA (us-central1); Uzbek law has rules on keeping citizens' personal data inside the country. Also matters for `test_set/` and `demo_logs/` there now.

Licenses are fine for the leading set: GigaAM MIT, Gemma 4 Apache-2.0, Gapiring CC BY 4.0 with credit. Still to check: the licenses of the data the fine-tuned ASR was trained on.

### Lag on the check website and server cleanup (2026-12-16)

- **The lag is the Gapiring voice, not STT.** kronk's log of the last two spoken turns: ASR 0.67 s and 0.44 s, LLM about 1 s, voice **5.6-5.7 s**, total 7.2-7.3 s. With `mms`/`girl` the voice took about 0.4 s.
- **Cause:** Gapiring used all 8 processor threads. Same 5.8 s sentence on kronk: 1 thread 4.2 s, **2 threads 2.9 s**, 4 threads 3.6 s, 8 threads 8.8 s. `agent_demo.py` now uses 2 (`GAPIRING_THREADS` changes it). Not deployed yet. Possible next step: send the sound while it is being made (first piece after 0.12 s in the same test).
- No `stt_tests.jsonl`, `tts_tests.jsonl` or `verdicts.jsonl` on kronk yet, so no test was submitted on `/stt` or `/tts` there. The agent page has 106 logged turns and 89 recordings.
- **Cleanup:** kronk's disk is 86% full (165 of 193 GB, 29 GB free). `cleanup_kronk.sh` lists, and with `--yes` deletes, about 125 GB: training data (40 GB), language models the demo doesn't use (45 GB), `comp_vision_project`, `go-json-tuner`, MFA packages and raw data, old speech models. Run in list mode only so far; **nothing deleted yet**.
- **Copy before cleanup (user, 2026-12-17):** everything on kronk goes to the on-prem computer first. `pull_from_kronk.sh`, run on-prem, copies it to `~/kronk_backup` (131 GB, or 15.5 GB with `--small`) and compares checksums. Only its list mode has been tested; the copy is not done yet. `cleanup_kronk.sh --yes` waits until it prints `ALL FILES MATCH`.
- **Copy and cleanup done (2026-12-17):** the on-prem copy printed `ALL FILES MATCH` (`~/kronk_backup`), then `cleanup_kronk.sh --yes` ran. Checked 2026-12-18: kronk disk 40 GB used / 154 GB free; the 6000-step checkpoint, `demo_logs` and Gemma 12B are still there; `uzbek-agent`, `mfa-web` and a new `gpu-logger` service are running; https://uzvoice.sukoon.uz answers.
- **Priority (user, 2026-12-18):** the voice agent (STT + LLM + TTS) for the seniors to test comes first. Kronk's GPU stays reserved for the demo; Multiguard model selection runs on-prem, and its kronk script now refuses to stop the demo without `--pause-demo` (yzma `experiment-notes/DECISION.md`).
- **Speed fix deployed (2026-12-18, 05:39 UTC, `cde7b8f`), little gain:** 11 Gapiring turns after it: voice time 3.2–4.0 s per 100 answer characters (two turns before it: 3.7 and 5.3). The benchmark's 3× gain did not appear in the service. Users hear the first sentence after 2.8–6.6 s (median ~4.9 s); whole turns 2.8–13.4 s, longer mainly because Gemma's answers are long (140–304 characters). Still open if testers find it slow: shorter answers, or a shorter first piece to speak.
- **Senior testing started (2026-12-18):** link sent to the seniors. By 06:41 UTC: 25 agent turns and 4 feedback entries from Bakhodir (plus 10 turns from Asila). No STT-page, TTS-page or final-verdict entries yet. Only the testers' recordings are saved (121 webm, 14 MB in total), not the agent's spoken answers.
- **Tester finding (2026-12-18): Gemma refused a mixed Russian/Uzbek question** ("че там братишка de qani" → "I can't speak Russian, ask in Uzbek"). STT transcribed it correctly; the refusal came from the LLM reading "answer only in Uzbek" as "reject other languages". Fix in `agent_demo.py`: the system prompt now says to understand Russian, English or mixed questions and always answer in Uzbek, never refusing over language. Not deployed or tested yet. Later: language switching (Russian/English/Uzbek voices).
- **Tester finding (2026-12-18): STT misses words in real conversation.** Listening to the seniors' recordings, the words are clear but the transcripts are often wrong (e.g. "nima qila ilasan faysan shovda ekaning", "eminemna luzyorsev"). Speed is fine (ASR 0.38–0.63 s). Likely causes: casual/slang speech, Russian/English mixed in, laptop microphones; the fine-tune data (USC, YouTube news/IT/podcasts, UzbekVoice) is mostly clean or read speech, and FLEURS (9.9% WER) is read speech too. Not measured yet on real conversation.
- **KenLM for the STT (user chose it first, 2026-12-18):** code ready, not run yet. `build_lm.sh` (on-prem) builds a 4-gram LM from the training transcripts (`lm_text.py`: train split only, FLEURS dev/test sentences removed) → `data/lm/uz_4gram.bin` + `unigrams.txt`. `asr_baseline.LMDecoder` does CTC beam search with it (pyctcdecode); it's on only when `ASR_LM` is set, so the demo and every script behave as before without it. `tune_lm.py` picks alpha/beta on FLEURS dev, then compares greedy vs LM on the usual 100 FLEURS test clips. Caveat: only read speech can be scored now (all 8 `test_set_refs` are still drafts), so the real-conversation gain is unmeasured. The LM text has no Russian, so Russian words get no help from it.
- **KenLM result (on-prem, 2026-12-18):** 4-gram from the training transcripts. Weights chosen on 200 FLEURS dev clips: best alpha 0.2, beta 1.0 (9.38% vs greedy 10.40%; higher alpha hurts: 1.2 → 13.5–18.3%). **FLEURS test, same 100 clips: greedy 10.43% WER / 1.61% CER → KenLM 8.32% / 1.40%** (−2.1 points, ~20% fewer word errors), +3 ms decoding per clip. Best alpha is the grid's lowest value, so 0.1–0.15 may be slightly better. Greedy here is 10.43% vs the earlier 9.9%: check which checkpoint the on-prem run used. Builds needed two fixes: Boost 1.90 has no boost_system library; kenlm's Python module must be regenerated with Cython 3 for Python 3.14. Real-conversation gain still unmeasured.
- **KenLM licenses (checked 2026-12-18):** KenLM toolkit LGPL-2.1 (a few files BSD/other); pyctcdecode Apache-2.0. Fine for use on our own servers: LGPL duties apply only if we hand KenLM to others (e.g. inside an app we ship), and then we must share KenLM's source and any changes to it. The LM file is our own, built from the training transcripts, so it inherits the training data's terms: USC CC-BY-4.0 (credit needed), islomov news/IT/podcasts and uzbekvoice-filtered Apache-2.0. The YouTube origin of the islomov sets is the same open question as for the fine-tuned ASR. Ask the seniors/legal before production.
- **KenLM live on kronk (2026-12-18, 09:25 UTC):** drop-in `20-lm.conf` sets `ASR_LM` (alpha 0.2, beta 1.0); the service log confirms it, and turns log `+ KenLM uz_4gram.bin …`. LM 14 MB + unigrams 2.3 MB. ASR time 0.46–0.67 s (unchanged). Switch off: remove `20-lm.conf`, daemon-reload, restart. Turns before 09:25 used greedy decoding.
- **Telegram's open STT, TinyASR (checked 2026-12-23, not tested by us):** `TelegramMessenger/TinyASR` on Hugging Face (verified organization; code at github.com/dkaraush/tinyasr). It has an Uzbek model, 32.6 MiB, Latin/Cyrillic/mixed, trained with kotib.ai. Their numbers for Uzbek Latin: FLEURS 10.1% WER / 2.4% CER, Common Voice 17 6.6% / 1.5%. Ours on 100 FLEURS clips: 8.32% / 1.40% (fair WER). Different clips and text rules, so not directly comparable. It runs on CPU, streams, adds punctuation, and detects end of turn and spoken language; float32 checkpoint and fine-tuning scripts are included. License GPL-3.0-or-later, model files included: distributing an app that contains it means releasing the app's source. No phone-call or conversational Uzbek score is published. Its two relevant modes are `uz-Latn` and `uz-Latin-Russian` (undocumented, looks like Uzbek mixed with Russian).
- **NeuronAI-Uzbek rejected (tested on-prem 2026-12-25, 20 prompts):** 1.1 s per answer, 94.5 tok/s, but 5 of 20 answers got stuck repeating a phrase (e.g. "yo'l bo'ylab sayohat qilish yoki ..."), and others were wrong: a doctor's appointment at 3 became 14:00, "call a taxi" became "buy a car", Navro'z on 18 June, an invented delivery date. Only the easy ones worked (the 15% discount, the translation). Run with its own tokenizer, temperature 0.3, no repetition penalty; a penalty might stop the loops but not the wrong answers. Not deployed.
- **Russian + Uzbek STT test written (2026-12-28), not run yet.** `setup_stt_ru.sh` (once, on-prem; second environment `.venv-stt2`, because the new GigaAM needs transformers 4) and `compare_stt_ru.py`: ours with and without KenLM, GigaAM-Multilingual-v2 (automatic and fixed language), and for Russian also GigaAM-v4 and T-one. FLEURS, 100 Russian sentences and our usual 100 Uzbek clips, each as recorded and in simulated phone quality, plus `~/demo_logs` as a private page. Each difference from our model comes with its 95% range. Checked with fake models only.
- **Priority change (user, 2026-12-28): Russian STT comes first; the LLM is not a priority now.** The Gemma 26B/Qwen switch is pushed but not run on kronk.
- **Russian STT search (2026-12-28, published numbers, nothing tested by us):** best candidate is `ai-sage/GigaAM-Multilingual-v2` (MIT, 774M, 21 languages including Russian and Uzbek, streaming, punctuation): 5.57% average Russian WER and 5.96% on call-centre audio in Sber's own test; GigaAM-v4 (Russian/English, 238M) 5.99% / 6.71%; Whisper large-v3 16.01% / 25.96%. Sber reports 3.70% on Uzbek, so it might replace our fine-tuned model too. It came out on 2026-11-26, just before our 2026-11-27 STT comparison, and we missed it. T-one is the phone-audio alternative. Details and plan: `results/russian_stt_research.md`.
- **Decision (user, 2026-12-28): Gemma 4 26B is the main LLM, Qwen3.8-27B the fallback.** Code ready, not deployed. `bash switch_llm.sh gemma26` on kronk downloads both, limits their memory (8192 tokens, one call), tries both, then switches the demo; `qwen` and `gemma12` switch by hand. The demo asks Qwen when Gemma returns an error or is silent for 30 s, and stays on Qwen for 10 minutes. The turn log records which model answered. Limits: only one fits on the 23 GB GPU, so the first fallback answer waits for Qwen to load (time not measured yet); it doesn't help if the whole Kronk server is down, or if Gemma answers wrongly. Fallback logic tested with a fake server only.
- **Driver LLM test result (on-prem RTX PRO 6000, reported 2026-12-28; 28 questions, 24 auto-checked, one run each):**

  | Model | Passed checks | Empty/loops | First sentence, median | Slowest |
  |---|---|---|---|---|
  | Gemma 4 12B (live) | 23/24 | 1 | 0.19 s | 0.32 s |
  | **Gemma 4 26B-A4B** | **24/24** | 0 | **0.12 s** | 0.20 s |
  | Gemma 4 31B | 23/24 | 0 | 0.36 s | 0.66 s |
  | Gemma 4 E4B | 20/24 | 0 | 0.10 s | 0.16 s |
  | Qwen3.8-27B Q4_K_M | 23/24 (24 before the check for question 8 was fixed) | 0 | 0.27 s | 0.41 s |

  **All 140 answers read by Claude (2026-12-28; a native speaker still has to judge the Uzbek):**
  - **26B-A4B: best.** No wrong fact given to a driver. Weak spots: adds the 50 000 so'm minimum where nobody asked (5, 25), no apology to the angry driver (25), says only an operator can see why orders don't come, which the facts don't say (21), hedges on the 2018 car (9). The only one that says it is a program (26).
  - **Qwen3.8-27B:** told the driver with a 2010 car he can work (8); the automatic check missed it, now fixed. Also "Ma'nom" (3), and asks a caller to write (27).
  - **31B:** gave the ambulance number as 113 instead of 103, in words (14). Otherwise the most natural and polite.
  - **12B (live now):** got stuck repeating "yig'armasdan" on the withdrawal question (3); broken words "Uzrlew" (18), "Arzuingiz" (7).
  - **E4B:** missed the 85 000 calculation (2), said the park doesn't rent cars (16), answered the fuel question with the commission (17).
  - Several models promise to connect an operator: the demo can't do that yet.

  Leading candidate: Gemma 4 26B-A4B (all checks passed, faster than the live 12B). The checks only catch clear mistakes, 1 question's difference is noise, and the facts are invented: a person still has to judge the Uzbek. Speeds will be slower on kronk's L4.
- **Next LLM test (2026-12-25): how it was set up.** `bash test_llms.sh` on-prem compares Gemma 4 12B (live now), 26B-A4B, 31B, E4B and Qwen3.8-27B, all 4-bit and Apache-2.0, on 28 driver questions with invented facts (`driver_test.py`) → `results/llm_driver_test.md`. Correction: the saved Gemma answers in `results/llm_google_*.md` are the empty ones from 2026-11-27, so there was no valid Gemma result to compare with.
- **Trying NeuronAI-Uzbek instead of Gemma (requested 2026-12-25): how it was set up.** `NeuronUz/NeuronAI-Uzbek`, Qwen3-4B tuned for Uzbek, Apache-2.0. Not through Kronk: its tokenizer turns `o'`/`g'` into `ō`/`ḡ` and back, which GGUF can't store, and llama.cpp would split ~16% of words differently (simulated on 80 demo texts). So `neuron_server.py` serves it with its own tokenizer and Kronk's HTTP API on port 11436 (~9 GB GPU). Test on-prem first with `llm_baseline.py` (same 20 prompts as Gemma), then `switch_llm.sh neuron` / `gemma` on kronk. Gemma holds 13.4 GB there, so only one of them fits. Known risk: its UzLiB lead comes mostly from spelling questions; meaning in context is only 0.333.
- **Backend API for STT and TTS (requested 2026-12-23): code and doc ready, not deployed or tested yet.** The LLM is done by the backend for now. `backend_api.py` adds `/api/v1/stt`, `/api/v1/tts`, `/api/v1/voices` to `agent_demo.py`; doc for the backend team: `API.md`. Off until `API_KEY` is set; saves no audio or text; TTS can return 8 kHz for phone lines. One request at a time (shared with the demo), so production needs more capacity and the seniors' approval.
- **TinyASR comparison (2026-12-23): code ready, not run yet.** On-prem: `bash setup_tinyasr.sh`, then `python compare_tinyasr.py`. Same 100 FLEURS clips → `results/tinyasr_fleurs.txt`; recordings in `~/demo_logs` → `~/demo_logs/stt_compare.html` with audio players (private, never commit). Clips the testers corrected or approved on the STT page are scored too; those texts started from our model's output, so they favour our model.
- **Senior feedback (2026-12-21): the voice laughs and emotes too much** ("cringe, annoying", though good overall). Not from Gemma's text (0 of 38 answers since the 18th had "!" or laugh words): the demo used Gapiring's operator role in the lively *warm* manner; Gapiring's own default is *neutral*. Fix in `agent_demo.py`: default manner now `GAPIRING_MANNER` (default neutral); explicit names like `gapiring-f1-warm` still work. Samples for choosing: `~/tts_manner_samples/` on kronk (f1/m1 × warm/neutral/calm/serious, two real answers). Not deployed yet.
- **All Gapiring manners as voice options (user, 2026-12-21):** the user liked neutral and serious, and wants every manner offered so the seniors decide, not one person. Menu: `gapiring` and `gapiring-m1` (neutral) plus f1/m1 × warm, cheerful, empathetic, calm, dictation, persuasive, brisk, serious (18 Gapiring entries, one shared model). The TTS test page now has voice checkboxes (base voices ticked), so one sentence doesn't run through all 20 voices and block other testers.
- **Decision (user, 2026-12-21): drop the other TTS voices.** `girl` and `mms` leave the demo; only Gapiring stays (female `gapiring` and male `gapiring-m1`, with the manner variants). This settles the earlier "keep the previous TTS until the teammates decide" question; `mms` was non-commercial anyway.
- **Next: the LLM for the drivers' call centre (user, 2026-12-21).** Plan: a free open model + the company's Q&A through retrieval (RAG), fine-tuning only if the style needs it; experiments on-prem. Research on Uzbek fine-tunes: `results/uzbek_llm_research.md`. Finding: recent general models beat most Uzbek fine-tunes (UzLiB: Gemma 4 31B 0.554, Gemma 4 26B-A4B 0.548; Behbudiy Llama 8B Uz 0.277, below plain Llama). Best open Uzbek model: NeuronAI-Uzbek 4B (Apache-2.0, UzLiB 0.662). Shortlist for our own driver-question test: Gemma 4 26B-A4B, 12B, E4B, NeuronAI-Uzbek, MustaqiLLM. Excluded: CC BY-NC models. Side find for STT: `islomov/rubai-corrector-transcript-uz` (licence unstated).
- kronk also serves the MFA website (`mfa-web` service, nginx `adaptive-mfa`), which is the user's own project and stays.

### Senior approval before production (requested by the user, 2026-12-15)

After IndexTTS works, deploy it to the check website so the seniors can test STT and TTS **themselves**. Nothing goes to production until they approve.

- [ ] IndexTTS passes the user's listening test
- [x] Check website lets them test each part separately (code written 2026-12-16, **both pages confirmed working by the user on the on-prem computer, 2026-12-16**):
  - `/stt`: speak or upload (up to 5 min) → text; mark "all correct" or correct the text, which gives a fair WER on their own recordings
  - `/tts`: type a text → hear it in every loaded voice; score 1–5 and comment
  - both end with a verdict (approve / not ready), saved with name, time and exact model version (for IndexTTS also the copied clip) in `demo_logs/verdicts.jsonl`. Voices with a non-commercial or unchecked license (`mms`) can't be approved.
  - `agent_demo.py --no-llm` serves only these two pages, so kronk isn't needed. `demo_report.py` shows the results.
  - Names are typed, not verified (shared access code), so confirm each approval with the person directly.
- [ ] Deploy to `uzvoice.sukoon.uz` on kronk (requested 2026-12-16): (1) pull + restart puts `/stt` and `/tts` live with the current voices; (2) `deploy_indextts.sh` adds IndexTTS as its own service if the L4 has ~8 GB free with the LLM loaded. `deploy_indextts.sh undo` goes back.
  - (1) done 2026-12-16: the new version runs on kronk with voices `mms`, `girl`; ready 28 s after a restart (nginx shows "Bad gateway" meanwhile). Pages not yet confirmed opening through the domain.
  - (2) blocked: L4 has **6384 MiB free** of 23034 with the LLM loaded (16182 used). The script wants 8000 as a reserve; the model card says ~6 GB. Next: measure IndexTTS's real use on the on-prem computer, then choose between squeezing it in and a smaller LLM (`gemma-4-E4B`).
- [ ] Decide where it runs: kronk is public but has only 24 GB, shared with the LLM; the on-prem computer can't be reached from outside without IT
- [ ] Seniors test and give their verdict on STT and on TTS
- [ ] Licenses shown to them: GigaAM MIT; `girl` CC-BY-4.0; IndexTTS bilibili license (commercial use allowed under its size limits); `mms` **non-commercial, can't be used in production**
- [ ] Approval recorded here (who, when, which model versions)

## Demo agent (2026-12-07)

- **First end-to-end run with the fine-tuned GigaAM + Gemma 4 12B + MMS worked** after thinking was switched off. The user judged the answer "really good". Timings not recorded yet.
- **`agent_demo.py` added:** a browser page to show the agent to others (microphone → ASR → LLM → TTS → audio, with per-stage timings, a short conversation memory and a typed-question fallback). It uses only the standard library for the web part. Reached through `ssh -L 7860:localhost:7860 kronk`, because browsers only allow the microphone on localhost or https. Not run yet.
- **Tester round planned (2026-12-07):** the user will share a demo link with groupmates, keep their recordings and logs with their agreement, and collect opinions to guide improvements.
  - The demo now asks for a name, an access code and agreement before the first question. It saves each recording, the recognized text, the answer, timings and the running models to `demo_logs/` (ignored by git), plus a good/bad rating and a comment per answer.
  - `demo_report.py` summarizes ratings and timings per model version, lists the bad answers, and can delete one tester's data.
  - Public link: an https tunnel (Cloudflare quick tunnel) to port 7860, protected by the access code. Not set up or run yet.
  - Testers' comments on "what I really said" double as ASR references for real speech.
- **Demo is live (2026-12-07):** runs as the systemd service `uzbek-agent` on port 7860. Domain `uzvoice.sukoon.uz` goes through the server's existing **nginx** (`/etc/nginx/conf.d/uzvoice.conf`), not Caddy: nginx already owned port 80, so Caddy could not start and the domain first showed the other site hosted there. Caddy is disabled.
- **Latency work (2026-12-07): the user finds the delay too long.** The demo waited for the whole LLM answer and the whole audio before playing anything. Now the answer is **streamed**: the LLM output is cut into sentences, each sentence is voiced and sent at once, and the page plays them in order. The wait is now "time to first audio" (ASR + first sentence + its audio) instead of the full answer. Logged as `first_audio` and shown in `demo_report.py`. Not run yet; no before/after numbers yet.
  - **Automatic stop added (2026-12-07):** the page watches the microphone level and sends the question after 1.3 s of quiet following speech, so testers press the button once. It cancels if nothing is said for 8 s and caps a recording at 55 s. A checkbox turns it off (manual stop). Done in the browser only; not tested with real microphones yet.
  - Next latency options, in order: a faster LLM (`gemma-4-E4B`, about 2× the tokens per second of the 12B), shorter answers, then automatic end-of-speech detection so testers don't have to press stop.
- Plan: keep the demo as the showcase and swap in better models (`--asr-model`, `--llm`) as they improve.
- ⚠️ The demo voice is MMS (non-commercial license): fine for internal demos, not for a product.

---

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-26 | Fine-tune existing models instead of training from scratch | One L4 can't pretrain an LLM, and there isn't enough Uzbek text for it |
| 2026-11-26 | Pipeline = ASR → LLM (kronk) → TTS | Each part can be fine-tuned separately on the L4 |
| 2026-11-26 | Store LoRA adapters on the Hugging Face Hub, not GitHub | GitHub's 100 MB file limit and history bloat; saves server disk |
| 2026-11-26 | Use the Latin script internally; convert to Cyrillic only for MMS TTS | MMS Uzbek TTS reads Cyrillic only |
| 2026-11-26 | ASR fine-tuning (Phase 2) is required | Stock Whisper WER 147%: writes Uzbek in Kazakh-style Cyrillic, plus ~5% hallucination loops |
| 2026-11-27 | ASR front-runners: **Kotib/uzbek_stt_v1** (best FLEURS, 6.3%) and **GigaAM** (8.1%, 6× faster). Final pick after own recordings | Accuracy vs speed trade-off; FLEURS alone isn't decisive |
| 2026-11-27 | ~~GigaAM-Multilingual large_ctc is the ASR front-runner~~ (superseded by the line above) | Best FLEURS: 8.1% fair WER, 1.4% CER, 6× faster than navai-medium, MIT |
| 2026-11-27 | Always pass `num_beams` to Whisper (default 5, `--beams 1` = greedy) | transformers silently defaulted to 5, so the "greedy" vs "beam5" comparison was invalid |
| 2026-11-27 | Add GigaAM-Multilingual as an ASR candidate, with its remote code pinned to reviewed commits | MIT license, reported 7.3% FLEURS WER, CTC is fast. `trust_remote_code` runs repo code on our server, so pinning prevents unreviewed updates |
| 2026-11-27 | Report **fair WER** (numbers as words, Cyrillic→Latin, unit abbreviations expanded) | Basic WER counted `1963` vs `ming to'qqiz yuz oltmish uch` as errors; ~3 points of the 14% were fake |
| 2026-11-27 | Track **"meaning OK"** on own recordings next to WER | A wrong suffix rarely changes the request; a wrong number, name or negation does. This is what matters for the agent |
| 2026-11-27 | ASR starting point: navai-uz/whisper-medium-uzbek (14.1% WER), with whisper-small (17.0%, 2× faster) as the low-latency option | Best FLEURS scores; final pick after testing on our own recordings |
| 2026-11-27 | Test uzlm alloma (LLM) and sayro (TTS) plus Uzbek Whisper fine-tunes in Phase 1 | Already Uzbek-trained; winners become the starting point for fine-tuning |
| 2026-11-27 | Convert alloma to GGUF ourselves (`convert_alloma.sh`) instead of using the third-party GGUF | Its custom tokenizer needs a llama.cpp patch (unknown vocab hash → treat as Llama-3 `llama-bpe`), and we can't verify how the third-party file was made |
| 2026-11-27 | sayro-tts runs in a separate `.venv-tts` | `qwen-tts` pins transformers==4.57.3; keeps the main venv stable |
| 2026-11-26 | Server pushes results via an SSH deploy key (this repo only) | GitHub rejects passwords; a deploy key limits access if the cloud VM is compromised |

---

## Open questions

- Which job does the agent do first? The channel is decided (phone calls, 2026-12-16); the question types are not. This decides the Phase 3 training data.
- Which phone system does the company use, and can it connect a SIP client?
- Does kronk/yzma support loading a LoRA adapter on top of a base GGUF, or do we need to merge?
