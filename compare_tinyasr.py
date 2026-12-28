"""Compare Telegram's TinyASR with our live STT (fine-tuned GigaAM + KenLM). Run on-prem.

    bash setup_tinyasr.sh                                  # once: download and build TinyASR
    python compare_tinyasr.py                              # 100 FLEURS clips + ~/demo_logs
    python compare_tinyasr.py --recordings ""              # FLEURS only
    python compare_tinyasr.py --recordings test_set --refs test_set_refs

1. FLEURS test, the same 100 clips as all earlier results: WER, CER and speed
   -> results/tinyasr_fleurs.txt (public text, can be committed)
2. Our own recordings: every model's text next to an audio player, the clips where the models
   disagree most first -> <recordings>/stt_compare.html. PRIVATE (testers' voices and words):
   it stays in the recordings folder, never commit it. Only the scores are printed.
   Clips are scored if we know what was really said, from
     - the corrections testers saved on the STT test page (feedback.jsonl), or
     - a finished "<name>.txt" next to the audio or in --refs (drafts are skipped).

TinyASR has two Uzbek modes, and both are tested: "uz-Latn" (Uzbek, Latin script) and
"uz-Latin-Russian" (which looks made for Uzbek mixed with Russian; its authors don't document it).
Speeds are not like for like: GigaAM runs on the GPU, TinyASR on the CPU.
"""
import argparse
import ctypes
import html
import json
import os
import time
from urllib.parse import quote

import jiwer
import numpy as np

from tune_lm import newest_checkpoint  # (importing it clears ASR_LM, so set that afterwards)
from asr_baseline import AUDIO_EXTS, GigaAMASR, load_audio, load_fleurs, read_reference, scores
from uz_text import norm_fair

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
TINY_DIR = os.path.join(HERE, "third_party", "tinyasr")


class TinyASR:
    """Telegram's TinyASR through its C interface (include/tinyasr.h). Array in, text out; CPU only."""

    def __init__(self, folder: str = TINY_DIR, threads: int = 8, beam: int = 4):
        lib_path = os.path.join(folder, "target", "release", "libtinyasr.so")
        paths = [os.path.join(folder, "models", f) for f in ("uz.tzf", "silero_vad.onnx")]
        for path in [lib_path] + paths:
            if not os.path.isfile(path):
                raise SystemExit(f"Missing {path}\nRun first:  bash setup_tinyasr.sh")
        lib = self.lib = ctypes.CDLL(lib_path)
        ptr, text, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32
        for name, result, arguments in (
                ("tinyasr_load_file", ptr, [text, text, text, ctypes.c_size_t]),
                ("tinyasr_set_threads", None, [ptr, u32]),
                ("tinyasr_lang_count", u32, [ptr]),
                ("tinyasr_lang", text, [ptr, u32]),
                ("tinyasr_file_new", ptr, [ptr, text, u32]),
                ("tinyasr_file_push", None, [ptr, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]),
                ("tinyasr_file_finish", None, [ptr]),
                ("tinyasr_file_next", text, [ptr]),
                ("tinyasr_file_free", None, [ptr])):
            function = getattr(lib, name)
            function.restype, function.argtypes = result, arguments
        error = ctypes.create_string_buffer(500)
        self.models = lib.tinyasr_load_file(*[os.fsencode(p) for p in paths], error, len(error))
        if not self.models:
            raise SystemExit(f"TinyASR could not load its model: {error.value.decode(errors='replace')}")
        lib.tinyasr_set_threads(self.models, threads)
        self.beam = beam
        self.langs = [lib.tinyasr_lang(self.models, i).decode() for i in range(lib.tinyasr_lang_count(self.models))]

    def check_lang(self, lang: str):
        # the library silently ignores a code it doesn't know and then uses all its languages
        if lang not in self.langs:
            raise SystemExit(f"TinyASR has no language {lang!r}, only: {', '.join(self.langs)}")

    def __call__(self, array, sr: int, lang: str) -> str:
        assert sr == 16000, "TinyASR needs 16 kHz audio"
        pcm = np.ascontiguousarray(array, dtype=np.float32)
        job, words = self.lib.tinyasr_file_new(self.models, lang.encode(), self.beam), []
        try:
            self.lib.tinyasr_file_push(job, pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(pcm))
            self.lib.tinyasr_file_finish(job)
            while (piece := self.lib.tinyasr_file_next(job)) is not None:
                words += json.loads(piece)
        finally:
            self.lib.tinyasr_file_free(job)
        text = "".join(("" if w.get("join") else " ") + w["text"] for w in words)
        return " ".join(text.split())


def run_all(systems, arrays):
    """{system: [text per clip]}, {system: seconds}, seconds of audio per clip. Audio is 16 kHz mono."""
    texts, seconds, durations = {name: [] for name in systems}, dict.fromkeys(systems, 0.0), []
    for run in systems.values():  # one untimed clip first: the first GPU call is much slower than the rest
        run(arrays[0], SR)
    for i, array in enumerate(arrays, 1):
        durations.append(len(array) / SR)
        for name, run in systems.items():
            t0 = time.perf_counter()
            texts[name].append(run(array, SR))
            seconds[name] += time.perf_counter() - t0
        if i % 20 == 0:
            print(f"  {i}/{len(arrays)}")
    return texts, seconds, durations


def clip_wer(ref, hyp, norm=norm_fair) -> float:
    ref = norm(ref)
    return jiwer.wer(ref, norm(hyp)) * 100 if ref else 0.0


def score_table(refs, texts) -> list:
    """One line per system; clips are also compared one by one with our own model (the first)."""
    ours = next(iter(texts))
    lines = [f"{'':32}{'WER fair':>9}{'CER fair':>9}   clips better / worse than ours"]
    base = [clip_wer(r, h) for r, h in zip(refs, texts[ours])]
    for name, hyps in texts.items():
        _, wer, cer = scores(refs, hyps)
        line = f"{name:32}{wer:8.2f}%{cer:8.2f}%"
        if name != ours:
            each = [clip_wer(r, h) for r, h in zip(refs, hyps)]
            line += f"   {sum(e < b for e, b in zip(each, base))} / {sum(e > b for e, b in zip(each, base))}"
        lines.append(line)
    return lines


def speed_lines(seconds, durations) -> list:
    n, total = len(durations), sum(durations)
    return [f"{name:32}{s / n:6.2f} s per clip, {total / max(s, 1e-9):5.0f}x real time" for name, s in seconds.items()]


def run_fleurs(systems, n, header):
    print(f"\nFLEURS test: {n} clips")
    samples = load_fleurs("test", n)
    refs = [ref for _, ref in samples]
    texts, seconds, durations = run_all(systems, [load_audio(path)[0] for path, _ in samples])
    report = header + [f"FLEURS test, {len(samples)} clips"] + score_table(refs, texts)
    report += [""] + speed_lines(seconds, durations)
    lines = report + [""]
    for i, ref in enumerate(refs):
        lines.append(f"REF: {norm_fair(ref)}")
        lines += [f"  {name}: {norm_fair(hyps[i])}  ({clip_wer(ref, hyps[i]):.0f}%)" for name, hyps in texts.items()]
        lines.append("")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "tinyasr_fleurs.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(report) + f"\nSaved to {out}")


def find_recordings(folder, refs_dir):
    """[(path, what was really said or None, where that text comes from)], each file name once."""
    audio, said, entries = {}, {}, []
    for root, _, files in os.walk(folder):
        for name in sorted(files):
            path = os.path.join(root, name)
            if os.path.splitext(name)[1].lower() in AUDIO_EXTS:
                audio.setdefault(name, path)  # the same clip can also be in a copy like today/
            elif name == "feedback.jsonl":
                for line in open(path, encoding="utf-8"):
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    for row in sorted(entries, key=lambda r: r.get("time", "")):  # the last correction counts
        if "correct" in row:
            said[row.get("id")] = (row["correct"].strip(), "approved" if row.get("rating") == "good" else "corrected")
    clips = []
    for name, path in sorted(audio.items()):
        stem = os.path.splitext(name)[0]
        ref, source = read_reference(refs_dir or os.path.dirname(path), stem), "transcript"
        if not ref:
            ref, source = said.get(stem, ("", ""))
        clips.append((path, ref or None, source if ref else ""))
    return clips


PAGE = """<!doctype html><meta charset="utf-8"><title>STT comparison (private)</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem}
section{border-top:1px solid #8886;padding:1rem 0}audio{width:100%}dt{font-size:.85rem;opacity:.7}
dd{margin:0 0 .6rem}pre{overflow-x:auto}</style>
<h1>STT comparison</h1><p><b>Private:</b> testers' voices and words. Do not commit or share this file.
Clips where the models disagree most come first.</p>"""


def read_recordings(folder, refs_dir):
    """(clips as in find_recordings, their audio), or None if there is nothing to test"""
    folder = os.path.abspath(os.path.expanduser(folder))
    clips = find_recordings(folder, refs_dir) if os.path.isdir(folder) else []
    if not clips:
        print(f"\nNo recordings in {folder}, skipped. Another folder: --recordings PATH")
        return None
    usable, arrays = [], []
    for clip in clips:
        try:
            array, _ = load_audio(clip[0])
        except SystemExit as e:  # load_audio's way of saying "can't decode"; one bad file must not stop the run
            print(f"Skipped {os.path.basename(clip[0])}: {str(e).splitlines()[0]}")
            continue
        if len(array) < SR // 5:
            print(f"Skipped {os.path.basename(clip[0])}: shorter than 0.2 s")
            continue
        usable.append(clip)
        arrays.append(array)
    if not usable:
        print(f"\nNo readable recordings in {folder}.")
        return None
    print(f"\n{folder}: {len(usable)} recordings")
    return usable, arrays


def run_recordings(systems, folder, refs_dir, header):
    found = read_recordings(folder, refs_dir)
    if found:
        texts, seconds, durations = run_all(systems, found[1])
        write_page(folder, found[0], texts, header + speed_lines(seconds, durations) + [""])


def write_page(folder, clips, texts, header, norm=norm_fair, table=score_table, file_name="stt_compare.html"):
    """Scores where we know what was said, and a private page with every clip and every model's text."""
    folder, report = os.path.abspath(os.path.expanduser(folder)), list(header)

    # "approved" and "corrected" texts started from our own model's output, so they favour it.
    for title, sources in (("our text corrected by the tester", ["corrected"]),
                           ("our text approved by the tester as it was", ["approved"]),
                           ("transcript files", ["transcript"])):
        rows = [i for i, (_, ref, source) in enumerate(clips) if ref and norm(ref) and source in sources]
        if rows:
            report += [f"{len(rows)} clips, reference = {title}"]
            report += table([clips[i][1] for i in rows], {n: [h[i] for i in rows] for n, h in texts.items()})
            report.append("")
    if not any(ref for _, ref, _ in clips):
        report += ["No clip has a reference, so there is no WER: compare by ear.", ""]
    elif any(source in ("approved", "corrected") for _, _, source in clips):
        report += ["Note: testers edited or approved OUR model's text, so these scores favour our model.", ""]

    names = list(texts)

    def disagreement(i):
        return max(((clip_wer(texts[names[0]][i], texts[n][i], norm) if norm(texts[names[0]][i])
                     else 100.0 * bool(norm(texts[n][i]))) for n in names[1:]), default=0.0)

    parts = [PAGE, f"<pre>{html.escape(chr(10).join(report))}</pre>"]
    for i in sorted(range(len(clips)), key=disagreement, reverse=True):
        path, ref, source = clips[i]
        src = quote(os.path.relpath(path, folder))
        parts.append(f"<section><h2>{html.escape(os.path.basename(path))}</h2>"
                     f"<audio controls preload=none src=\"{html.escape(src)}\"></audio><dl>")
        rows = ([(f"Really said ({source})", ref)] if ref else [])
        rows += [(n + (f", WER {clip_wer(ref, texts[n][i], norm):.0f}%" if ref else ""), texts[n][i]) for n in names]
        parts += [f"<dt>{html.escape(k)}</dt><dd>{html.escape(v) or '<i>(empty)</i>'}</dd>" for k, v in rows]
        parts.append("</dl></section>")
    out = os.path.join(folder, file_name)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("\n".join(report) + f"\nSaved to {out} (private: open it in a browser, never commit it)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="our STT checkpoint (default: the newest, like the live demo)")
    p.add_argument("--lm", default=os.path.join(HERE, "data", "lm", "uz_4gram.bin"))
    p.add_argument("--alpha", default="0.2", help="KenLM weight, as on kronk")
    p.add_argument("--beta", default="1.0", help="KenLM word bonus, as on kronk")
    p.add_argument("--langs", default="uz-Latn,uz-Latin-Russian", help="TinyASR modes to test")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for TinyASR")
    p.add_argument("--n", type=int, default=100, help="FLEURS clips (100 = same as earlier; 0 = skip)")
    p.add_argument("--recordings", default="~/demo_logs", help='folder with our recordings ("" = skip)')
    p.add_argument("--refs", help="folder with <name>.txt transcripts (default: next to the audio)")
    args = p.parse_args()

    tiny = TinyASR(threads=args.threads)  # first: it fails fast if it isn't built
    print(f"TinyASR languages: {', '.join(tiny.langs)}")
    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    for lang in langs:
        tiny.check_lang(lang)

    os.environ.update(ASR_LM=args.lm, ASR_LM_ALPHA=args.alpha, ASR_LM_BETA=args.beta)
    model = args.model or newest_checkpoint()
    if not model:
        raise SystemExit("No fine-tuned checkpoint in checkpoints/models/. Pass --model.")
    ours = GigaAMASR(model)

    systems = {"GigaAM + KenLM (ours)": ours}
    for lang in langs:
        systems[f"TinyASR {lang}"] = lambda array, sr, lang=lang: tiny(array, sr, lang)
    header = [f"Ours: {os.path.basename(model)}, {ours.lm.label()}",
              f"TinyASR: beam {tiny.beam}, {args.threads} CPU threads", ""]

    if args.n > 0:
        run_fleurs(systems, args.n, header)
    if args.recordings:
        run_recordings(systems, args.recordings, args.refs, header)


if __name__ == "__main__":
    main()
