# Russian STT: shortlist (2026-12-28)

Published numbers only. **We have not run any of these ourselves.** WER in %, lower is better.

Sber's own test, all models on the same recordings ([evaluation.md](https://github.com/salute-developers/GigaAM/blob/main/evaluation.md)):

| Model | Size | License | Uzbek? | Russian average | Russian call centre | Common Voice |
|---|---|---|---|---|---|---|
| **[GigaAM-Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)** | 774M | MIT | **yes** | **5.57** | **5.96** | **1.87** |
| [GigaAM-v4 RNN-T](https://huggingface.co/ai-sage/GigaAM-v4) | 238M | MIT | no | 5.99 | 6.71 | 2.29 |
| [GigaAM-v3 RNN-T](https://huggingface.co/ai-sage/GigaAM-v3) | 222M | MIT | no | 9.51 | 11.04 | 2.24 |
| [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) | 627M | CC BY 4.0 | no | 12.84 | 20.77 | 5.41 |
| Whisper large-v3 | 1.5B | Apache-2.0 | very poor | 16.01 | 25.96 | 5.88 |
| Qwen3-ASR 1.7B | 2B | Apache-2.0 | no | 19.20 | 23.95 | 7.55 |

Sber made the GigaAM models and the test, and the call-centre recordings are Sber's own.

[T-one](https://huggingface.co/t-tech/T-one) (T-Bank, 71M, Apache-2.0, streaming, built for phone audio) is not in that table.
Its authors report 8.63 on their call-centre set, against 10.22 for the old GigaAM-v2. Sber's GigaAM-v3 card
reports T-one at 13.5 against 9.5 for v3 on Sber's set. Each company wins on its own recordings.

## GigaAM-Multilingual-v2 for Uzbek
- Sber reports 3.70 WER on Uzbek (Whisper large-v3: 104.79). Not comparable with our 8.32 on FLEURS: different recordings and rules.
- Output comes both raw (like ours now) and with punctuation, capitals and digits. Streaming at 160/320/640 ms.
- Setting the language gives better streaming results than automatic detection (average over 21 languages at 160 ms: 5.47 against 7.00).
- Not published: mixed Uzbek-Russian speech (only Russian-English was tested), and results on 8 kHz phone audio by language.
- It would replace our fine-tuned model, so our Uzbek training and KenLM would not carry over (KenLM is wired to a CTC model; this one is RNN-T).
- Its card asks for `transformers<5`, so it needs its own Python environment.

## Plan
1. Test GigaAM-Multilingual-v2 and GigaAM-v4 on Russian, plus our current model, which may have lost Russian in the Uzbek fine-tuning. Add T-one for phone audio.
2. Test GigaAM-Multilingual-v2 on Uzbek against our model: same 100 FLEURS clips and the real calls.
3. If it is at least as good on Uzbek, use one model for both languages. If not: our model for Uzbek, GigaAM-v4 for Russian, and something that detects the language.
