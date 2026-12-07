"""TTS test with openlimi/IndexTTS-2.5-Uzbek-TTS (voice cloning + emotions).

Run it INSIDE the IndexTTS environment, after `bash setup_indextts.sh` and `... export`:

    cd third_party/index-tts-2.5
    uv run python ../../tts_indextts.py --ref ../../test_audios/my_voice.ogg
    uv run python ../../tts_indextts.py --ref ref.wav --emotions calm,happy,none
    uv run python ../../tts_indextts.py --ref ref.wav --text "Salom, sizga qanday yordam bera olaman?"

--ref is the voice to copy: 5-15 s of clear speech from someone who agreed to it (your own
recording is fine). The output goes to results/tts_indextts_<n>_<emotion>.wav in the project.

The same test sentences as tts_baseline.py, so the voices can be compared side by side.
The model was trained on lowercase text with numbers written as words; both are applied here.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "third_party", "index-tts-2.5")
sys.path.insert(0, HERE)

from uz_text import numbers_to_words  # noqa: E402  (plain Python, no heavy imports)

# emo_vector order from the model card
EMOTIONS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]

TEXTS = [
    "Assalomu alaykum, sizga qanday yordam bera olaman?",
    "Buyurtmangiz ertaga soat o'n ikkigacha yetkazib beriladi.",
    "Kechirasiz, savolingizni tushunmadim. Iltimos, qaytadan ayting.",
    "Albatta, yordam beraman. Bonusingiz haftada bir marta hisoblanadi va dushanba kuni kartangizga "
    "tushadi. Bu hafta ikki yuz to'qson ikki ming so'm tushishi kerak. Yana savolingiz bormi?",
]


def prepare(text: str) -> str:
    text = numbers_to_words(text).lower()
    for a in ("ʻ", "’", "‘", "`", "ʼ"):
        text = text.replace(a, "'")
    return " ".join(text.split())


def emo_vector(name: str, strength: float):
    if name == "none":
        return None
    vec = [0.0] * len(EMOTIONS)
    vec[EMOTIONS.index(name)] = strength
    return vec


def to_wav(path: str, out_dir: str) -> str:
    """Reference clip -> mono WAV (the model card uses .wav; phone recordings are .ogg/.m4a)."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise SystemExit(f"Reference clip not found: {path}")
    if path.lower().endswith(".wav"):
        return path
    out = os.path.join(out_dir, "indextts_ref.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", path, "-ac", "1", "-t", "15", out],
                   check=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="reference voice clip, 5-15 s (wav/ogg/m4a/mp3)")
    p.add_argument("--text", help="one sentence instead of the test set")
    p.add_argument("--emotions", default="calm,happy",
                   help=f"comma-separated: none, {', '.join(EMOTIONS)} (default: calm,happy)")
    p.add_argument("--strength", type=float, default=0.6, help="emotion strength (the card's example uses 0.8)")
    args = p.parse_args()

    emotions = [e.strip() for e in args.emotions.split(",") if e.strip()]
    for e in emotions:
        if e != "none" and e not in EMOTIONS:
            raise SystemExit(f"Unknown emotion {e!r}. Choose from: none, {', '.join(EMOTIONS)}")
    if not os.path.isfile(os.path.join(REPO, "checkpoints", "gpt.base.pth")):
        raise SystemExit("The Uzbek weights are not switched in yet. Run: bash setup_indextts.sh export")

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    ref = to_wav(args.ref, out_dir)

    os.chdir(REPO)  # the model reads its config with paths relative to the repo
    sys.path.insert(0, REPO)
    import soundfile as sf
    import torch
    from indextts.infer_v2_5 import IndexTTS2

    t0 = time.time()
    tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_bf16=True)
    print(f"Model loaded in {time.time() - t0:.1f}s, GPU memory in use: "
          f"{torch.cuda.memory_allocated() / 1e9:.1f} GB\nReference voice: {ref}\n", flush=True)

    texts = [args.text] if args.text else TEXTS
    rows = []
    for i, text in enumerate(texts, 1):
        spoken = prepare(text)
        for emo in emotions:
            out = os.path.join(out_dir, f"tts_indextts_{i}_{emo}.wav")
            kwargs = dict(spk_audio_prompt=ref, text=spoken, lang="uz", output_path=out)
            vec = emo_vector(emo, args.strength)
            if vec is not None:
                kwargs["emo_vector"] = vec
            t = time.time()
            tts.infer(**kwargs)
            dt = time.time() - t
            info = sf.info(out)
            rows.append((dt, info.duration))
            print(f"[{i}/{emo}] {spoken}\n    -> {out}\n    {info.duration:.1f}s audio in {dt:.1f}s "
                  f"(x{dt / info.duration:.2f} real time, {info.samplerate} Hz)", flush=True)

    gen, audio = sum(r[0] for r in rows), sum(r[1] for r in rows)
    print(f"\nTotal: {audio:.0f}s of audio in {gen:.0f}s = x{gen / audio:.2f} real time "
          f"(below 1 = faster than speech). Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("Copy to your PC:  scp \"kronk:~/voice_of_Uzbek/results/tts_indextts_*.wav\" ~/Downloads/")


if __name__ == "__main__":
    main()
