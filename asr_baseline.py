"""Step 1.1 - ASR evaluation: how well does a Whisper model understand Uzbek?

Three modes:
    python asr_baseline.py --model M                    # WER on 100 FLEURS Uzbek test clips
    python asr_baseline.py --model M --audio q.m4a      # transcribe one file (any format)
    python asr_baseline.py --model checkpoints/<exp>/<file>.ckpt   # a fine-tuned GigaAM (Phase 2)
    python asr_baseline.py --model M --audio-dir test_audios
        # transcribe every audio file in the folder; if "name.txt" (what was actually said)
        # sits next to "name.m4a", WER is computed too. Model is loaded only once.
    python asr_baseline.py --model elevenlabs/scribe_v2  # paid ElevenLabs API, needs ELEVENLABS_API_KEY
    python asr_baseline.py --model M --audio-dir test_set --refs test_set_refs
        # references from another folder (test_set_refs/ is in git; see its README)

Options:
    --beams 1     greedy decoding for Whisper models (faster). Default is 5 beams, which is also
                  what transformers uses when nothing is set, so all earlier results used 5
    --n 300       more FLEURS clips = more reliable number
    --lm data/lm/uz_4gram.bin [--alpha 0.5 --beta 1.0]
                  GigaAM: beam search with a KenLM language model (build_lm.sh, tune_lm.py);
                  result files get "_lm" in their name

Two scores are reported: "basic" (the original) and "fair" (numbers as words,
Cyrillic->Latin), see uz_text.py. Use the fair score from now on.
"""
import argparse
import os
import re
import time

import torch
import jiwer
from transformers import pipeline

from uz_text import norm_basic, norm_fair


def load_audio(path: str, sr: int = 16000):
    """Load any audio file as mono float32 at `sr` Hz.

    wav/flac/ogg/mp3 are read directly; anything else (phone .m4a/.aac/.opus, video files)
    is decoded with ffmpeg. Returns (array, sr).
    """
    import subprocess

    import numpy as np

    if not os.path.isfile(path):
        raise SystemExit(f"Audio file not found: {os.path.abspath(path)}\n"
                         f"Copy it to the server first (scp ...), or pass the full path.")
    try:
        import librosa
        array, _ = librosa.load(path, sr=sr, mono=True)
        return array, sr
    except Exception:
        pass  # format not supported by libsndfile -> fall back to ffmpeg
    try:
        raw = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
             "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
            check=True, capture_output=True,
        ).stdout
    except FileNotFoundError:
        raise SystemExit("ffmpeg is not installed: sudo apt install -y ffmpeg")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"ffmpeg could not decode {path}:\n{e.stderr.decode(errors='replace')}")
    return np.frombuffer(raw, dtype=np.float32).copy(), sr


norm = norm_basic  # backwards compatibility

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".aac", ".amr", ".webm", ".mp4"}


def scores(refs, hyps):
    """(basic WER, fair WER, fair CER) in %, skipping empty references."""
    pairs = [(r, h) for r, h in zip(refs, hyps) if norm_basic(r)]
    if not pairs:
        return None
    rb = [norm_basic(r) for r, _ in pairs]
    hb = [norm_basic(h) for _, h in pairs]
    rf = [norm_fair(r) for r, _ in pairs]
    hf = [norm_fair(h) for _, h in pairs]
    return jiwer.wer(rb, hb) * 100, jiwer.wer(rf, hf) * 100, jiwer.cer(rf, hf) * 100


def load_fleurs(split: str, n: int, lang: str = "uz_uz"):
    """Download FLEURS files directly from the Hub (no `datasets` library needed).

    Returns a list of (wav_path, transcription). Rows in the TSV are grouped by
    sentence (several speakers read the same one), so we take every k-th row to
    get n samples spread over as many different sentences as possible.
    """
    import csv
    import tarfile
    from huggingface_hub import hf_hub_download

    repo = dict(repo_id="google/fleurs", repo_type="dataset")
    tsv = hf_hub_download(filename=f"data/{lang}/{split}.tsv", **repo)
    with open(tsv, encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 4]
    step = max(1, len(rows) // n)
    rows = rows[::step][:n]

    out_dir = os.path.join("data", f"fleurs_{lang}_{split}")
    os.makedirs(out_dir, exist_ok=True)
    wanted = {r[1] for r in rows}
    missing = {w for w in wanted if not os.path.exists(os.path.join(out_dir, w))}
    if missing:
        tar_path = hf_hub_download(filename=f"data/{lang}/audio/{split}.tar.gz", **repo)
        with tarfile.open(tar_path, "r:gz") as tar:
            for m in tar:
                name = os.path.basename(m.name)
                if m.isfile() and name in missing:
                    with tar.extractfile(m) as src, open(os.path.join(out_dir, name), "wb") as dst:
                        dst.write(src.read())

    samples = [(os.path.join(out_dir, r[1]), r[3]) for r in rows]
    samples = [s for s in samples if os.path.exists(s[0])]
    if not samples:
        raise SystemExit("No FLEURS audio found after download - check the error above.")
    return samples


# GigaAM-Multilingual (Conformer CTC, MIT). Pick the size with "@": the default is large_ctc (600M).
#   ai-sage/GigaAM-Multilingual            -> large_ctc
#   ai-sage/GigaAM-Multilingual@ctc        -> 220M (faster)
# It runs the repo's own modeling_gigaam.py (trust_remote_code), so the code is pinned to the
# commits that were reviewed on 2026-11-27. To use newer code, review it and update the hashes.
GIGAAM_REVISIONS = {
    "large_ctc": "3905cd51c3ed4e88c8edf33f3302969ba480a327",
    "ctc": "2f8a57144e6ec3adfd32fe0484d9ea9913305bc8",
}


def split_long_audio(array, sr: int, max_s: float = 24.0, min_s: float = 12.0):
    """Split audio into pieces <= max_s, cutting at the quietest 0.1 s window between min_s and max_s."""
    import numpy as np

    pieces, start, n = [], 0, len(array)
    max_len, min_len, win = int(max_s * sr), int(min_s * sr), int(0.1 * sr)
    while n - start > max_len:
        region = array[start + min_len: start + max_len]
        frames = len(region) // win
        energy = (region[: frames * win].reshape(frames, win) ** 2).mean(axis=1)
        cut = start + min_len + int(np.argmin(energy)) * win + win // 2
        pieces.append(array[start:cut])
        start = cut
    pieces.append(array[start:])
    return pieces


class LMDecoder:
    """CTC beam search with a KenLM word n-gram (pyctcdecode), instead of GigaAM's greedy decoding.

    The LM only re-ranks spellings the acoustic model already finds plausible, so it fixes words
    that sound alike or were cut short; it cannot hear words the model missed completely.
    Settings come from the environment, so asr_baseline.py, tune_lm.py and agent_demo.py share them:
        ASR_LM=data/lm/uz_4gram.bin   the binary LM from build_lm.sh (unset = greedy, as before)
        ASR_LM_ALPHA=0.5              LM weight
        ASR_LM_BETA=1.0               bonus per word (stops the LM from preferring fewer, longer words)
        ASR_LM_BEAM=32                beam width
    unigrams.txt next to the LM (also from build_lm.sh) lists its words; pyctcdecode needs it.
    """

    def __init__(self, vocab, lm_path: str, alpha: float, beta: float, beam: int):
        try:
            from pyctcdecode import build_ctcdecoder
        except ImportError:
            raise SystemExit("The LM needs: pip install pygtrie && pip install --no-deps pyctcdecode==0.5.0 "
                             "&& pip install https://github.com/kpu/kenlm/archive/master.zip")
        if not os.path.isfile(lm_path):
            raise SystemExit(f"LM not found: {lm_path} (build it with build_lm.sh)")
        uni_path = os.path.join(os.path.dirname(lm_path), "unigrams.txt")
        unigrams = None
        if os.path.isfile(uni_path):
            unigrams = [w for w in open(uni_path, encoding="utf-8").read().split("\n") if w]
        else:
            print(f"WARNING: {uni_path} is missing; beam search works worse without it.")
        labels = [str(c) for c in vocab] + [""]  # GigaAM's blank is the last class
        self.alpha, self.beta, self.beam, self.path = alpha, beta, beam, lm_path
        self.decoder = build_ctcdecoder(labels, kenlm_model_path=lm_path, unigrams=unigrams,
                                        alpha=alpha, beta=beta)

    @classmethod
    def from_env(cls, vocab):
        path = os.environ.get("ASR_LM", "").strip()
        if not path:
            return None
        return cls(vocab, path, float(os.environ.get("ASR_LM_ALPHA", "0.5")),
                   float(os.environ.get("ASR_LM_BETA", "1.0")), int(os.environ.get("ASR_LM_BEAM", "32")))

    def set_weights(self, alpha: float, beta: float):
        self.decoder.reset_params(alpha=alpha, beta=beta)
        self.alpha, self.beta = alpha, beta

    def __call__(self, log_probs) -> str:
        return self.decoder.decode(log_probs, beam_width=self.beam).strip()

    def label(self) -> str:
        return f"KenLM {os.path.basename(self.path)} a={self.alpha} b={self.beta} beam={self.beam}"


class GigaAMASR:
    """Wraps GigaAM so it can be used like the Whisper pipeline (array in, text out)."""

    def __init__(self, model_name: str):
        from transformers import AutoModel

        checkpoint = None
        if model_name.endswith(".ckpt"):  # our own fine-tuned weights (train_gigaam.py)
            checkpoint = self._read_checkpoint(model_name)
            base = checkpoint["base"]
            print(f"Fine-tuned checkpoint on top of GigaAM {base}: {model_name}")
            model_name = f"ai-sage/GigaAM-Multilingual@{base}"

        repo, _, variant = model_name.partition("@")
        variant = variant or "large_ctc"
        revision = GIGAAM_REVISIONS.get(variant, variant)
        if variant not in GIGAAM_REVISIONS:
            print(f"WARNING: '{variant}' is not a reviewed revision - its remote code was not checked.")
        # transformers scans the remote code for imports and refuses to load it if any is missing.
        # pyannote is only referenced for type hints and the long-audio mode (which we replace with
        # split_long_audio), so skip it in that check instead of installing a large dependency.
        from unittest.mock import patch

        import transformers.dynamic_module_utils as dmu

        original_get_imports = dmu.get_imports

        def get_imports_without_optional(filename):
            return [m for m in original_get_imports(filename) if m != "pyannote"]

        try:
            with patch("transformers.dynamic_module_utils.get_imports", get_imports_without_optional):
                self.model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True)
        except ImportError as e:
            raise SystemExit(f"{e}\nGigaAM needs: pip install hydra-core omegaconf sentencepiece")
        if checkpoint is not None:
            inner = self.model.model  # the actual GigaAM network inside the HF wrapper
            missing, unexpected = inner.load_state_dict(checkpoint["state_dict"], strict=False)
            missing = [k for k in missing if not k.startswith("decoding")]
            if missing:
                raise SystemExit(f"Checkpoint doesn't fit the model: {len(missing)} missing weights, "
                                 f"e.g. {missing[:3]}")
            print(f"Loaded {len(checkpoint['state_dict'])} tensors"
                  + (f" ({len(unexpected)} unused, e.g. {unexpected[:2]})" if unexpected else ""))
        self.model = self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        tokenizer = self.model.model.decoding.tokenizer
        self.lm = LMDecoder.from_env(tokenizer.vocab) if getattr(tokenizer, "charwise", False) else None
        if self.lm is None and os.environ.get("ASR_LM", "").strip():
            raise SystemExit("ASR_LM is set, but this GigaAM uses sentencepiece tokens; only the "
                             "character models are supported.")
        if self.lm:
            print(f"Decoding with {self.lm.label()}")

    def log_probs(self, array, sr: int) -> list:
        """Per-frame log-probabilities (numpy, frames x 71) for each piece of up to 24 s."""
        import tempfile

        import soundfile as sf

        inner, out = self.model.model, []
        for piece in split_long_audio(array, sr):
            if len(piece) < sr // 10:
                continue
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                sf.write(tmp.name, piece, sr, subtype="PCM_16")
                with torch.inference_mode():
                    wav, length = inner.prepare_wav(tmp.name)
                    encoded, encoded_len = inner.forward(wav, length)
                    lp = inner.head(encoder_output=encoded)
            out.append(lp[0, : int(encoded_len[0])].float().cpu().numpy())
        return out

    def decode(self, pieces: list) -> str:
        """log_probs() output -> text, with the LM."""
        return " ".join(t for t in (self.lm(lp) for lp in pieces) if t)

    @staticmethod
    def _read_checkpoint(path: str) -> dict:
        """Lightning .ckpt from train_gigaam.py -> {"base": "large_ctc"|"ctc", "state_dict": ...}."""
        if not os.path.isfile(path):
            raise SystemExit(f"Checkpoint not found: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # our own file
        hp = ckpt.get("hyper_parameters", {})
        name = str(hp.get("model_name") or (hp.get("model_cfg") or {}).get("model_name") or path)
        base = "large_ctc" if "large" in name else "ctc"
        return {"base": base, "state_dict": ckpt["state_dict"]}

    def __call__(self, array, sr: int) -> str:
        import tempfile

        import soundfile as sf

        if self.lm:
            return self.decode(self.log_probs(array, sr))
        texts = []
        for piece in split_long_audio(array, sr):  # GigaAM refuses audio longer than 25 s
            if len(piece) < sr // 10:
                continue
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                sf.write(tmp.name, piece, sr, subtype="PCM_16")
                result = self.model.transcribe(tmp.name)
            texts.append(getattr(result, "text", str(result)).strip())
        return " ".join(t for t in texts if t)


class ElevenLabsASR:
    """ElevenLabs Scribe speech-to-text (paid cloud API), for comparison only.

    --model elevenlabs/scribe_v2 (or elevenlabs/scribe_v3). Needs ELEVENLABS_API_KEY in the
    environment. Audio is uploaded to ElevenLabs - only send recordings that may leave the company.
    """
    URL = "https://api.elevenlabs.io/v1/speech-to-text"

    def __init__(self, model_name: str):
        self.model_id = model_name.split("/", 1)[1]
        self.key = os.environ.get("ELEVENLABS_API_KEY")
        if not self.key:
            raise SystemExit("Set the API key first:  export ELEVENLABS_API_KEY=...  (never commit it)")

    def __call__(self, array, sr) -> str:
        import io

        import requests
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, array, sr, format="FLAC")  # lossless and ~3x smaller than WAV
        data = {"model_id": self.model_id, "language_code": "uzb",  # ISO 639-3, as the docs list it
                "tag_audio_events": "false", "diarize": "false"}
        for attempt in range(5):
            r = requests.post(self.URL, headers={"xi-api-key": self.key}, data=data,
                              files={"file": ("audio.flac", buf.getvalue(), "audio/flac")}, timeout=600)
            if r.status_code == 429 or r.status_code >= 500:  # rate limit / server hiccup: wait, retry
                time.sleep(2 ** attempt * 5)
                continue
            if r.status_code != 200:
                raise SystemExit(f"ElevenLabs error {r.status_code}: {r.text[:500]}")
            return r.json().get("text", "").strip()
        raise SystemExit(f"ElevenLabs kept failing ({r.status_code}): {r.text[:300]}")


def is_api(model_name: str) -> bool:
    return model_name.lower().startswith("elevenlabs/")


def is_gigaam(model_name: str) -> bool:
    return "gigaam" in model_name.lower()


def load_asr(model_name: str):
    if is_api(model_name):
        return ElevenLabsASR(model_name)
    if is_gigaam(model_name):
        return GigaAMASR(model_name)
    return pipeline(
        "automatic-speech-recognition",
        model=model_name,
        dtype=torch.float16,
        device="cuda:0",
        chunk_length_s=30,  # recordings longer than 30 s are split into chunks
    )


DEFAULT_BEAMS = 5  # what transformers uses by default; all Whisper results before 2026-11-27 used it


def transcribe(asr, array, sr, beams: int = DEFAULT_BEAMS) -> str:
    if isinstance(asr, (GigaAMASR, ElevenLabsASR)):
        return asr(array, sr)  # GigaAM: CTC greedy, or beam search with ASR_LM; ElevenLabs: cloud
    # Always pass num_beams: transformers' ASR pipeline silently defaults to 5 beams.
    gen = {"language": "uzbek", "task": "transcribe", "num_beams": beams}
    out = asr({"raw": array, "sampling_rate": sr}, generate_kwargs=gen)
    return out["text"].strip()


def out_name(model: str, beams: int, suffix: str = "") -> str:
    if model.endswith(".ckpt"):  # fine-tuned: results/asr_ft_<experiment>_<checkpoint>.txt
        exp = os.path.basename(os.path.dirname(os.path.abspath(model)))
        model = f"ft_{exp}_{os.path.basename(model)[:-5]}"
    name = f"results/asr_{re.sub(r'[/@=]', '_', model)}"
    if beams != DEFAULT_BEAMS and not is_gigaam(model) and not is_api(model):
        name += f"_beam{beams}"
    if is_gigaam(model) and os.environ.get("ASR_LM", "").strip():
        name += "_lm"
    return name + (f"_{suffix}" if suffix else "") + ".txt"


def run_fleurs(asr, args):
    print("Loading FLEURS uz_uz test split (first run downloads ~520 MB) ...")
    ds = load_fleurs("test", args.n)
    refs, hyps = [], []
    t0 = time.time()
    for i, (wav_path, ref) in enumerate(ds, 1):
        array, sr = load_audio(wav_path)
        hyps.append(transcribe(asr, array, sr, args.beams))
        refs.append(ref)
        if i % 20 == 0:
            print(f"  {i}/{len(ds)} done")
    elapsed = time.time() - t0
    wer_b, wer_f, cer_f = scores(refs, hyps)

    out_path = out_name(args.model, args.beams)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"model: {args.model}\nbeams: {args.beams}\nsamples: {len(ds)}\n")
        if getattr(asr, "lm", None):
            f.write(f"decoding: {asr.lm.label()}\n")
        f.write(f"WER: {wer_b:.1f}%\nWER (fair): {wer_f:.1f}%\nCER (fair): {cer_f:.1f}%\n")
        f.write(f"avg seconds per sample: {elapsed / len(ds):.2f}\n\n")
        for r, h in zip(refs, hyps):
            f.write(f"REF: {norm_basic(r)}\nHYP: {norm_basic(h)}\n\n")

    for r, h in list(zip(refs, hyps))[:5]:
        print(f"\nREF: {norm_basic(r)}\nHYP: {norm_basic(h)}")
    print(f"\nWER: {wer_b:.1f}%   WER (fair): {wer_f:.1f}%   CER (fair): {cer_f:.1f}%   "
          f"({elapsed / len(ds):.2f}s per sample)")
    print(f"Full results saved to {out_path}")


def read_reference(folder, stem):
    """Text of "<stem>.txt" without "#" comment lines; None if missing or still a draft.

    Files that contain a "# DRAFT" line are skipped: they hold the model's own transcript and
    would make that model look perfect until someone has corrected them by ear.
    """
    txt = os.path.join(folder, stem + ".txt")
    if not os.path.exists(txt):
        return None
    lines = open(txt, encoding="utf-8").read().splitlines()
    if any(line.strip().upper().startswith("# DRAFT") for line in lines):
        return None
    text = " ".join(line.strip() for line in lines if not line.lstrip().startswith("#"))
    return text.strip() or None


def run_dir(asr, args):
    folder = args.audio_dir.rstrip("/")
    files = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"No audio files in {folder} (looked for {', '.join(sorted(AUDIO_EXTS))})")

    rows, refs, hyps = [], [], []
    total_audio = total_time = 0.0
    for name in files:
        path = os.path.join(folder, name)
        ref = read_reference(args.refs or folder, os.path.splitext(name)[0])
        array, sr = load_audio(path)
        t0 = time.time()
        hyp = transcribe(asr, array, sr, args.beams)
        dt = time.time() - t0
        dur = len(array) / sr
        total_audio += dur
        total_time += dt
        file_wer = None
        if ref:
            refs.append(ref)
            hyps.append(hyp)
            file_wer = jiwer.wer(norm_fair(ref), norm_fair(hyp)) * 100
        rows.append((name, dur, dt, ref, hyp, file_wer))
        w = f"  WER {file_wer:.0f}%" if file_wer is not None else "  (no .txt)"
        print(f"\n[{name}] {dur:.1f}s audio, {dt:.2f}s{w}\n  HYP: {hyp}" + (f"\n  REF: {ref}" if ref else ""))

    s = scores(refs, hyps)
    rtf = total_time / total_audio if total_audio else 0
    out_path = out_name(args.model, args.beams, os.path.basename(folder))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"model: {args.model}\nbeams: {args.beams}\nfolder: {folder}\n")
        if getattr(asr, "lm", None):
            f.write(f"decoding: {asr.lm.label()}\n")
        f.write(f"files: {len(files)} ({len(refs)} with reference .txt)\n")
        if s:
            f.write(f"WER: {s[0]:.1f}%\nWER (fair): {s[1]:.1f}%\nCER (fair): {s[2]:.1f}%\n")
        f.write(f"speed: {total_time:.1f}s for {total_audio:.1f}s of audio (real-time factor {rtf:.2f})\n\n")
        f.write("Fill in MEANING OK for each file: yes = the request would still be understood correctly.\n\n")
        for name, dur, dt, ref, hyp, fw in rows:
            f.write(f"FILE: {name}  ({dur:.1f}s audio, {dt:.2f}s)" + (f"  WER {fw:.0f}%" if fw is not None else "") + "\n")
            if ref:
                f.write(f"REF: {ref}\n")
            f.write(f"HYP: {hyp}\nMEANING OK: __\n\n")

    print("\n" + "=" * 60)
    if s:
        print(f"{len(refs)} files with reference: WER {s[0]:.1f}%   WER (fair) {s[1]:.1f}%   CER (fair) {s[2]:.1f}%")
    else:
        print("No reference .txt files found - add 'name.txt' with what was said next to each audio for WER.")
    print(f"Speed: real-time factor {rtf:.2f} ({total_time:.1f}s for {total_audio:.1f}s of audio)")
    print(f"Saved to {out_path} - open it and fill in MEANING OK for each file.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--n", type=int, default=100, help="number of FLEURS test samples")
    p.add_argument("--audio", help="transcribe this one audio file")
    p.add_argument("--audio-dir", help="transcribe (and score) every audio file in this folder")
    p.add_argument("--refs", help="folder with the reference <name>.txt files (default: --audio-dir)")
    p.add_argument("--beams", type=int, default=DEFAULT_BEAMS,
                   help="Whisper beam search width (default 5; 1 = greedy, faster)")
    p.add_argument("--lm", help="GigaAM only: KenLM binary from build_lm.sh (same as ASR_LM=...)")
    p.add_argument("--alpha", type=float, help="LM weight (ASR_LM_ALPHA, default 0.5)")
    p.add_argument("--beta", type=float, help="word bonus (ASR_LM_BETA, default 1.0)")
    p.add_argument("--lm-beam", type=int, help="LM beam width (ASR_LM_BEAM, default 32)")
    args = p.parse_args()
    for value, env in ((args.lm, "ASR_LM"), (args.alpha, "ASR_LM_ALPHA"), (args.beta, "ASR_LM_BETA"),
                       (args.lm_beam, "ASR_LM_BEAM")):
        if value is not None:
            os.environ[env] = str(value)

    print(f"Loading {args.model} ...")
    if is_gigaam(args.model) or is_api(args.model):
        if args.beams != DEFAULT_BEAMS:
            print("Note: --beams only applies to Whisper models - ignored.")
        args.beams = 1
    asr = load_asr(args.model)
    os.makedirs("results", exist_ok=True)

    if args.audio:
        array, sr = load_audio(args.audio)
        print("TEXT:", transcribe(asr, array, sr, args.beams))
    elif args.audio_dir:
        run_dir(asr, args)
    else:
        run_fleurs(asr, args)


if __name__ == "__main__":
    main()
