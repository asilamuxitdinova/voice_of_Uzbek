"""Choose the KenLM weights, then compare greedy decoding with LM decoding. Run after build_lm.sh.

    python tune_lm.py --lm data/lm/uz_4gram.bin
    python tune_lm.py --lm data/lm/uz_4gram.bin --audio-dir test_set --refs test_set_refs

1. FLEURS dev (--n-dev clips): every alpha/beta pair in the grid, best fair WER wins.
   The model runs once per clip; only the cheap decoding is repeated.
2. FLEURS test (--n clips, the same 100 as all earlier results): greedy vs LM with the best pair.
3. Optional --audio-dir: the same comparison on our own recordings that have a finished .txt
   reference (draft references are skipped, see test_set_refs/README.md).
Writes results/lm_tuning.txt. The weights are only chosen on dev, never on test.
"""
import argparse
import glob
import os
import time

import jiwer
import numpy as np

os.environ.pop("ASR_LM", None)  # the ASR model itself must decode greedily here
from asr_baseline import (AUDIO_EXTS, GigaAMASR, LMDecoder, load_audio, load_fleurs, read_reference,
                          scores)
from uz_text import norm_fair

HERE = os.path.dirname(os.path.abspath(__file__))


def newest_checkpoint():
    files = [f for f in glob.glob(os.path.join(HERE, "checkpoints", "models", "*", "*.ckpt"))
             if "_100steps_" not in f]
    return max(files, key=os.path.getmtime) if files else None


def greedy(vocab, pieces) -> str:
    """The same result as GigaAM's own greedy decoding, from the saved log-probabilities."""
    blank, texts = len(vocab), []
    for lp in pieces:
        ids = lp.argmax(axis=1)
        keep = (ids != blank) & np.concatenate([[True], ids[1:] != ids[:-1]])
        texts.append("".join(vocab[i] for i in ids[keep]).strip())
    return " ".join(t for t in texts if t)


def wer(refs, hyps) -> float:
    return scores(refs, hyps)[1]  # fair WER


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lm", required=True)
    p.add_argument("--model", help="ASR checkpoint (default: newest fine-tuned checkpoint)")
    p.add_argument("--n-dev", type=int, default=200)
    p.add_argument("--n", type=int, default=100, help="FLEURS test clips (100 = same as earlier results)")
    p.add_argument("--alphas", default="0.2,0.3,0.4,0.5,0.7,0.9,1.2")
    p.add_argument("--betas", default="0,0.5,1,1.5,2,3")
    p.add_argument("--beam", type=int, default=32)
    p.add_argument("--audio-dir", help="own recordings to compare on (needs finished .txt references)")
    p.add_argument("--refs", help="folder with the references (default: --audio-dir)")
    args = p.parse_args()

    model = args.model or newest_checkpoint() or "ai-sage/GigaAM-Multilingual"
    print(f"ASR: {model}")
    asr = GigaAMASR(model)
    vocab = [str(c) for c in asr.model.model.decoding.tokenizer.vocab]  # an omegaconf list otherwise
    alphas = [float(a) for a in args.alphas.split(",")]
    betas = [float(b) for b in args.betas.split(",")]
    lm = LMDecoder(vocab, args.lm, alphas[0], betas[0], args.beam)

    def logprobs(samples):
        out = []
        for i, (path, ref) in enumerate(samples, 1):
            array, sr = load_audio(path)
            out.append((asr.log_probs(array, sr), ref))
            if i % 50 == 0:
                print(f"  {i}/{len(samples)}")
        return out

    def decode_all(data):
        t = time.time()
        hyps = [" ".join(x for x in (lm(lp) for lp in pieces) if x) for pieces, _ in data]
        return hyps, (time.time() - t) / max(len(data), 1)

    lines = [f"ASR: {model}", f"LM: {args.lm}  beam {args.beam}", ""]

    print(f"\nFLEURS dev: {args.n_dev} clips")
    dev = logprobs(load_fleurs("dev", args.n_dev))
    refs = [r for _, r in dev]
    base = wer(refs, [greedy(vocab, pcs) for pcs, _ in dev])
    grid = {}
    for a in alphas:
        for b in betas:
            lm.set_weights(a, b)
            grid[(a, b)] = wer(refs, decode_all(dev)[0])
            print(f"  alpha {a:<4} beta {b:<4} WER {grid[(a, b)]:.2f}%")
    (best_a, best_b), best = min(grid.items(), key=lambda kv: kv[1])
    lines += [f"FLEURS dev ({len(dev)} clips), fair WER: greedy {base:.2f}%",
              "alpha \\ beta  " + "  ".join(f"{b:>6}" for b in betas)]
    lines += [f"{a:<12}  " + "  ".join(f"{grid[(a, b)]:6.2f}" for b in betas) for a in alphas]
    lines += [f"Best: alpha {best_a}, beta {best_b}: {best:.2f}% (greedy {base:.2f}%)", ""]
    summary = [lines[-2]]

    lm.set_weights(best_a, best_b)
    print(f"\nFLEURS test: {args.n} clips")
    test = logprobs(load_fleurs("test", args.n))
    refs = [r for _, r in test]
    g_hyps = [greedy(vocab, pcs) for pcs, _ in test]
    l_hyps, sec = decode_all(test)
    g, l = scores(refs, g_hyps), scores(refs, l_hyps)
    lines += [f"FLEURS test ({len(test)} clips), alpha {best_a} beta {best_b}:",
              f"  greedy: WER (fair) {g[1]:.2f}%  CER (fair) {g[2]:.2f}%",
              f"  KenLM:  WER (fair) {l[1]:.2f}%  CER (fair) {l[2]:.2f}%   (+{sec * 1000:.0f} ms decoding per clip)",
              ""]
    summary += lines[-4:-1]
    changed = [(r, a, b) for r, a, b in zip(refs, g_hyps, l_hyps) if a != b]
    lines.append(f"Sentences the LM changed: {len(changed)} of {len(test)}. First 15:")
    for r, a, b in changed[:15]:
        wa, wb = jiwer.wer(norm_fair(r), norm_fair(a)) * 100, jiwer.wer(norm_fair(r), norm_fair(b)) * 100
        lines += [f"  REF:    {norm_fair(r)}", f"  greedy: {norm_fair(a)}  ({wa:.0f}%)",
                  f"  KenLM:  {norm_fair(b)}  ({wb:.0f}%)", ""]

    if args.audio_dir:
        folder = args.audio_dir.rstrip("/")
        own = [(os.path.join(folder, f), read_reference(args.refs or folder, os.path.splitext(f)[0]))
               for f in sorted(os.listdir(folder)) if os.path.splitext(f)[1].lower() in AUDIO_EXTS]
        own = [(path, ref) for path, ref in own if ref]
        if own:
            print(f"\n{folder}: {len(own)} files with a finished reference")
            data = logprobs(own)
            refs = [r for _, r in data]
            g, l = scores(refs, [greedy(vocab, pcs) for pcs, _ in data]), scores(refs, decode_all(data)[0])
            lines += [f"{folder} ({len(own)} files): greedy WER (fair) {g[1]:.2f}%, KenLM {l[1]:.2f}%", ""]
            summary.append(lines[-2])
        else:
            lines += [f"{folder}: no finished references (all drafts?), skipped", ""]

    os.makedirs("results", exist_ok=True)
    with open("results/lm_tuning.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(summary))
    print("\nSaved to results/lm_tuning.txt")


if __name__ == "__main__":
    main()
