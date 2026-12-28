"""Which STT for Russian, and can one model do Russian and Uzbek? Run on-prem.

    bash setup_stt_ru.sh                                       # once
    python compare_stt_ru.py --n 3                             # quick check that everything loads
    python compare_stt_ru.py                                   # full test + ~/demo_logs
    python compare_stt_ru.py --recordings test_set --refs test_set_refs
    python compare_stt_ru.py --n 0 --recordings ru_calls --recordings-lang ru

Models: ours (fine-tuned GigaAM, with and without KenLM), GigaAM-Multilingual-v2 (Russian + Uzbek,
with automatic and with fixed language), and for Russian also GigaAM-v4 and T-one.

1. FLEURS, 100 Russian sentences and the same 100 Uzbek clips as all earlier results. Each clip is
   tested twice: as recorded, and turned into phone quality (8 kHz, 300-3400 Hz, G.711). That imitates
   a phone line, not real callers: noise, haste and slang are missing.
   Russian sentences with digits or Latin letters are left out, as there is no single right spelling.
   -> results/stt_ru_fleurs.txt (public text, can be committed)
2. Our own recordings, next to an audio player -> <recordings>/stt_compare_ru.html.
   PRIVATE (testers' voices and words): never commit it. Only the scores are printed.
   Russian-only models are left out unless --recordings-lang ru.

Every model runs in its own process, one after the other, so one that fails doesn't stop the rest.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
PYTHON2 = os.path.join(HERE, ".venv-stt2", "bin", "python")
# repository, version checked on 2026-12-28 (GigaAM runs code from its repository), files
MODELS = {
    "v2": ("ai-sage/GigaAM-Multilingual-v2", "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8", None),
    "v4": ("ai-sage/GigaAM-v4", "9fe3ebf50c9e0cce5eed60d546938632238b6a96", None),
    "tone": ("t-tech/T-one", "106f3b0b32a9e107eb613312e4ebc61ff3d53926", ["model.onnx", "kenlm.bin"]),
}
OURS, OURS_GREEDY = "GigaAM + KenLM (ours)", "ours without KenLM"
V2_AUTO, V2_FIXED = "Multilingual-v2, auto", "Multilingual-v2, fixed language"
V4, TONE = "GigaAM-v4", "T-one (CPU)"
FOR_LANG = {"uz": [OURS, OURS_GREEDY, V2_AUTO, V2_FIXED],
            "ru": [OURS, OURS_GREEDY, V2_AUTO, V2_FIXED, V4, TONE]}


def norm_ru(text: str) -> str:
    """Lowercase, ё as е, no punctuation. Numbers must already be words."""
    text = re.sub(r"[^\w\s]|_", " ", text.lower().replace("ё", "е"))
    return " ".join(text.split())


def phone(array):
    """16 kHz audio as it would sound over a phone line: 8 kHz, 300-3400 Hz, 8-bit mu-law."""
    from scipy.signal import butter, resample_poly, sosfilt

    low = resample_poly(array, 1, 2)
    low = np.clip(sosfilt(butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos"), low), -1, 1)
    code = np.round((np.sign(low) * np.log1p(255 * np.abs(low)) / np.log(256) + 1) / 2 * 255)
    value = code / 255 * 2 - 1
    low = np.sign(value) * (np.power(256.0, np.abs(value)) - 1) / 255
    return resample_poly(low, 2, 1).astype(np.float32)


# ---- the models, each in its own process ----

def load_ours(args):
    os.environ.pop("ASR_LM", None)
    from tune_lm import greedy, newest_checkpoint  # clears ASR_LM, so the LM is set afterwards
    from asr_baseline import GigaAMASR

    os.environ.update(ASR_LM=args.lm, ASR_LM_ALPHA=args.alpha, ASR_LM_BETA=args.beta)
    path = args.model or newest_checkpoint()
    if not path:
        raise SystemExit("No fine-tuned checkpoint in checkpoints/models/. Pass --model.")
    model = GigaAMASR(path)
    vocab = [str(c) for c in model.model.model.decoding.tokenizer.vocab]
    return {OURS: lambda array, lang: model(array, SR),
            OURS_GREEDY: lambda array, lang: greedy(vocab, model.log_probs(array, SR))}


def load_gigaam(key):
    import soundfile as sf
    import torch
    from transformers import AutoModel

    from asr_baseline import split_long_audio

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found.")
    repo, revision, _ = MODELS[key]
    model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True, device="cuda",
                                      fp16_encoder=True).eval()

    def run(array, language):
        texts = []
        for piece in split_long_audio(array, SR):  # the same pieces our own model gets
            if len(piece) < SR // 10:
                continue
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp, torch.inference_mode():
                sf.write(tmp.name, piece, SR, subtype="PCM_16")
                options = {"language": language} if language else {}
                texts.append(model.transcribe(tmp.name, **options)["raw"].text.strip())
        return " ".join(t for t in texts if t)

    if key == "v4":
        return {V4: lambda array, lang: run(array, None)}
    return {V2_AUTO: lambda array, lang: run(array, "auto"), V2_FIXED: run}


def load_tone():
    import types

    from huggingface_hub import snapshot_download
    from scipy.signal import resample_poly

    # T-one imports its demo's audio reader; we pass arrays, so its extra library isn't needed
    sys.modules.setdefault("miniaudio", types.ModuleType("miniaudio"))
    from tone import StreamingCTCPipeline

    repo, revision, files = MODELS["tone"]
    folder = snapshot_download(repo, revision=revision, allow_patterns=files)
    pipeline = StreamingCTCPipeline.from_local(folder)

    def run(array, lang):
        pcm = np.clip(resample_poly(array, 1, 2) * 32767, -32768, 32767).astype(np.int32)
        return " ".join(p.text for p in pipeline.forward_offline(pcm) if p.text)

    return {TONE: run}


def worker(args):
    """Runs one model over all test sets in args.work and writes its texts there."""
    systems = (load_ours(args) if args.worker == "ours" else load_tone() if args.worker == "tone"
               else load_gigaam(args.worker))
    with open(os.path.join(args.work, "sets.json"), encoding="utf-8") as f:
        sets = json.load(f)
    result, warm = {}, set()
    for name, info in sets.items():
        todo = {s: run for s, run in systems.items() if s in FOR_LANG[info["lang"]]}
        arrays = [np.load(os.path.join(args.work, file)) for file in info["files"]] if todo else []
        for system, run in todo.items():
            if system not in warm:  # untimed: the first call is much slower than the rest
                run(arrays[0], info["lang"])
                warm.add(system)
            start = time.perf_counter()
            texts = [run(array, info["lang"]) for array in arrays]
            result.setdefault(system, {})[name] = {"texts": texts, "seconds": time.perf_counter() - start}
            print(f"  {system}: {name} done", flush=True)
    memory = 0.0
    if args.worker != "tone":
        import torch
        memory = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
    with open(os.path.join(args.work, args.worker + ".json"), "w", encoding="utf-8") as f:
        json.dump({"systems": result, "gpu_gb": memory}, f, ensure_ascii=False)


def run_workers(sets, args):
    """sets: {name: (lang, arrays)} -> ({system: {set: {texts, seconds}}}, notes, names of failed models)"""
    results, notes, failed = {}, [], []
    # audio goes to a temporary folder that is deleted afterwards: our recordings are private
    with tempfile.TemporaryDirectory(prefix="stt_ru_") as work:
        info = {}
        for k, (name, (lang, arrays)) in enumerate(sets.items()):
            info[name] = {"lang": lang, "files": [f"{k}_{i}.npy" for i in range(len(arrays))]}
            for file, array in zip(info[name]["files"], arrays):
                np.save(os.path.join(work, file), np.asarray(array, dtype=np.float32))
        with open(os.path.join(work, "sets.json"), "w", encoding="utf-8") as f:
            json.dump(info, f)
        names = ["ours", "v2"] + (["v4", "tone"] if any(lang == "ru" for lang, _ in sets.values()) else [])
        for name in names:
            print(f"\n== {name}", flush=True)
            command = [sys.executable if name == "ours" else PYTHON2, os.path.abspath(__file__),
                       "--worker", name, "--work", work, "--lm", args.lm, "--alpha", args.alpha, "--beta", args.beta]
            command += ["--model", args.model] if args.model else []
            if subprocess.run(command, cwd=HERE).returncode:
                print(f"! {name} failed, see above. Going on with the others.", flush=True)
                failed.append(name)
                continue
            with open(os.path.join(work, name + ".json"), encoding="utf-8") as f:
                data = json.load(f)
            results.update(data["systems"])
            if data["gpu_gb"]:
                notes.append(f"{name}: up to {data['gpu_gb']:.1f} GB of GPU memory")
    return results, notes, failed


# ---- scores ----

def word_errors(refs, hyps, norm):
    """(errors, reference words) per clip"""
    import jiwer

    rows = []
    for ref, hyp in zip(refs, hyps):
        out = jiwer.process_words(norm(ref), norm(hyp))
        rows.append((out.substitutions + out.deletions + out.insertions, out.hits + out.substitutions + out.deletions))
    return np.array(rows, dtype=float)


def table(refs, texts, norm, lang):
    """One line per model. "vs ours" is the WER difference with its 95% range over the clips."""
    import jiwer

    keep = [i for i, ref in enumerate(refs) if norm(ref)]
    refs = [refs[i] for i in keep]
    errors = {name: word_errors(refs, [hyps[i] for i in keep], norm) for name, hyps in texts.items()}
    picks = np.random.default_rng(0).integers(0, len(refs), (2000, len(refs)))
    lines = [f"{'':34}{'WER':>8}{'CER':>8}   vs ours (minus = better)"]
    for name, hyps in texts.items():
        e = errors[name]
        cer = jiwer.cer([norm(r) for r in refs], [norm(hyps[i]) for i in keep]) * 100
        line = f"{name:34}{e[:, 0].sum() / e[:, 1].sum() * 100:7.2f}%{cer:7.2f}%"
        if name != OURS and OURS in errors:
            o = errors[OURS]
            diff = (e[:, 0] - o[:, 0])
            spread = np.percentile(diff[picks].sum(1) / e[:, 1][picks].sum(1) * 100, [2.5, 97.5])
            verdict = ("too few clips to say" if len(refs) < 20 else "better" if spread[1] < 0
                       else "worse" if spread[0] > 0 else "no clear difference")
            line += (f"   {diff.sum() / e[:, 1].sum() * 100:+6.2f}  [{spread[0]:+.2f} .. {spread[1]:+.2f}]"
                     f"  {verdict}")
        latin = sum(bool(re.search("[a-z]", hyps[i].lower())) for i in keep) if lang == "ru" else 0
        lines.append(line + (f"  ({latin} clips written in Latin letters)" if latin else ""))
    return lines


def speeds(results, name, arrays):
    total = sum(len(a) for a in arrays) / SR
    return [f"{system:34}{sets[name]['seconds'] / len(arrays):6.2f} s per clip, "
            f"{total / max(sets[name]['seconds'], 1e-9):5.0f}x real time"
            for system, sets in results.items() if name in sets]


def ordered(results, name, lang):
    return {s: results[s][name]["texts"] for s in FOR_LANG[lang] if name in results.get(s, {})}


# ---- test sets ----

def russian_fleurs(n):
    """[(wav, text)]: n different sentences without digits, dots or Latin letters, one speaker each."""
    from asr_baseline import load_fleurs

    unique = {}
    for path, text in load_fleurs("test", 10**6, "ru_ru"):
        if not re.search(r"[0-9a-zA-Z.]", text):
            unique.setdefault(text, path)
    rows = [(path, text) for text, path in unique.items()]
    return rows[::max(1, len(rows) // n)][:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100, help="FLEURS clips per language (100 = same as earlier; 0 = skip)")
    p.add_argument("--recordings", default="~/demo_logs", help='folder with our recordings ("" = skip)')
    p.add_argument("--recordings-lang", choices=["uz", "ru"], default="uz", help="main language of the recordings")
    p.add_argument("--refs", help="folder with <name>.txt transcripts (default: next to the audio)")
    p.add_argument("--model", help="our STT checkpoint (default: the newest, like the live demo)")
    p.add_argument("--lm", default=os.path.join(HERE, "data", "lm", "uz_4gram.bin"))
    p.add_argument("--alpha", default="0.2", help="KenLM weight, as on kronk")
    p.add_argument("--beta", default="1.0", help="KenLM word bonus, as on kronk")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--work", help=argparse.SUPPRESS)
    p.add_argument("--download", help=argparse.SUPPRESS)  # used by setup_stt_ru.sh
    args = p.parse_args()
    # paths the user typed are relative to where they are; everything after this runs in the repo folder
    for key in ("recordings", "refs", "model", "lm"):
        if getattr(args, key):
            setattr(args, key, os.path.abspath(os.path.expanduser(getattr(args, key))))
    os.chdir(HERE)

    if args.download:
        if args.download == "fleurs":
            print(f"Russian FLEURS: {len(russian_fleurs(10**6))} usable sentences")
        else:
            from huggingface_hub import snapshot_download
            repo, revision, files = MODELS[args.download]
            snapshot_download(repo, revision=revision, allow_patterns=files)
            print(f"{repo}: ready")
        return
    if args.worker:
        worker(args)
        return

    if not os.path.isfile(PYTHON2):
        raise SystemExit("Run first:  bash setup_stt_ru.sh")
    from asr_baseline import load_audio, load_fleurs
    from compare_tinyasr import read_recordings, write_page
    from uz_text import norm_fair

    norms = {"uz": norm_fair, "ru": norm_ru}
    sets, refs = {}, {}
    if args.n > 0:
        for lang, title, samples in (("ru", "Russian", russian_fleurs(args.n)),
                                     ("uz", "Uzbek", load_fleurs("test", args.n))):
            arrays = [load_audio(path)[0] for path, _ in samples]
            for name, audio in ((f"{title}, as recorded", arrays),
                                (f"{title}, phone quality", [phone(a) for a in arrays])):
                sets[name], refs[name] = (lang, audio), [text for _, text in samples]
    public = list(sets)
    own = read_recordings(args.recordings, args.refs) if args.recordings else None
    if own:
        sets["own recordings"] = (args.recordings_lang, own[1])
    if not sets:
        raise SystemExit("Nothing to test.")

    results, notes, failed = run_workers(sets, args)
    if not results:
        raise SystemExit("Every model failed.")
    missing = [f"NOT TESTED, it failed: {name}" for name in failed]

    if public:
        report = ["Russian and Uzbek STT, FLEURS test clips"] + notes + missing + [""]
        for name in public:
            lang, arrays = sets[name]
            report += [f"{name}, {len(arrays)} clips"] + table(refs[name], ordered(results, name, lang), norms[lang], lang)
            report += speeds(results, name, arrays) + [""]
        lines = list(report)
        for name in public:
            lang, norm = sets[name][0], norms[sets[name][0]]
            lines += [f"==== {name}", ""]
            for i, ref in enumerate(refs[name]):
                lines.append(f"REF: {norm(ref)}")
                lines += [f"  {s}: {norm(t[i])}" for s, t in ordered(results, name, lang).items()] + [""]
        # a quick check must not overwrite the real result
        out = os.path.join(HERE, "results", "stt_ru_fleurs.txt" if args.n >= 100 else "stt_ru_fleurs_quick.txt")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("\n" + "\n".join(report) + f"Saved to {out}")

    if own:
        lang, norm = args.recordings_lang, norms[args.recordings_lang]
        print(f"\nOwn recordings ({lang}), {len(own[0])} clips")
        write_page(args.recordings, own[0], ordered(results, "own recordings", lang),
                   notes + missing + speeds(results, "own recordings", own[1]) + [""], norm,
                   lambda r, t: table(r, t, norm, lang), "stt_compare_ru.html")
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
