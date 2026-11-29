# Reference transcripts for test_set/ (real calls)

These files let us measure a real WER on call-center speech, the speech the agent will actually hear.

The 8 shortest calls were picked, about 10.5 minutes of audio:
test20, test12, test8, test18, test10, test16, test17, test13.

Each `testN.txt` starts as a **draft**: the fine-tuned GigaAM transcript. Until you delete the
`# DRAFT` line, `asr_baseline.py` ignores the file. Otherwise the draft would make the fine-tuned
model look perfect.

## How to correct one file

1. Open `testN.mp3` (from the server's `test_set/` or your own copy) next to `testN.txt`.
2. Listen and fix the text so it matches **exactly what was said**:
   - **Write words, never digits:** `ikki yuz to'qson ikki ming`, not `292 000`.
   - **Use the old Latin alphabet with a straight apostrophe:** `o'`, `g'`, `sh`, `ch`, `xo'p`.
   - **Write words the way they are pronounced:** for `menga` / `manga` and `aka` / `oka`, write what you hear.
   - **Write Russian or other foreign words in Latin, as they sound:** `texpodderzhka`, `moy rayon`, `gde to`.
   - **Write words apart the standard way:** `bo'lsa da`, `ko'rib beraman`, `xo'p bo'ldi`.
   - **No punctuation or capitals needed.** They are removed anyway.
   - **Skip** `mhm`, `a`, `e`, `aha` and similar fillers, background voices you cannot make out, and the operator's hold music.
   - If a word is truly unclear, write your best guess. Leave out only words nobody could hear.
3. **Delete the `# DRAFT` line.** Other lines starting with `#` are fine; they are ignored.

You don't have to do all 8. Even 4–5 corrected calls give a useful number.

## Run (on the server)

```bash
python asr_baseline.py --model "<fine-tuned .ckpt path>" --audio-dir test_set --refs test_set_refs
python asr_baseline.py --model ai-sage/GigaAM-Multilingual --audio-dir test_set --refs test_set_refs
python asr_baseline.py --model Kotib/uzbek_stt_v1 --audio-dir test_set --refs test_set_refs --beams 1
```

Each run prints a WER per corrected file and an overall fair WER, and saves the results to `results/`.

Note: the drafts come from the fine-tuned model, so where you don't hear a mistake you keep its
spelling. This slightly favors the fine-tuned model. Listen carefully rather than just skimming the
text.
