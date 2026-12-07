"""Step 1.3 - TTS: Uzbek voices of the VITS family (Meta MMS and fine-tunes of it).

These models read CYRILLIC script, so Latin text is converted automatically.

Usage:
    python tts_baseline.py                      # default voice, test sentences -> results/tts_mms_*.wav
    python tts_baseline.py --model girl         # another voice (see VOICES below, or any HF model id)
    python tts_baseline.py --model girl --speed 0.9
    python tts_baseline.py --text "Salom, sizga qanday yordam bera olaman?"
    python tts_baseline.py --text "..." --out results/my_test.wav

Compare voices: run it once per --model, copy results/tts_*.wav to your PC and listen.
"""
import argparse
import os
import time

import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

from translit import needs_conversion, to_cyrillic

# Short names for --model / --tts-model. All load with the same code (transformers VitsModel).
VOICES = {
    # Meta's original: male, robotic. CC-BY-NC-4.0 = non-commercial only.
    "mms": "facebook/mms-tts-uzb-script_cyrillic",
    # Fine-tune of the one above with a female voice. CC-BY-4.0 = commercial use allowed with credit.
    "girl": "MuzaffarSharofitdinov/mms-tts-uzbek-girl-voice_cyrillic",
}
MODEL = VOICES["mms"]


def resolve_voice(name: str) -> str:
    return VOICES.get(name, name)


def voice_label(name: str) -> str:
    """Short name for file names and the demo page."""
    model = resolve_voice(name)
    for alias, full in VOICES.items():
        if full == model:
            return alias
    return model.split("/")[-1]


DEFAULT_TEXTS = [
    "Assalomu alaykum, sizga qanday yordam bera olaman?",
    "Buyurtmangiz ertaga soat o'n ikkigacha yetkazib beriladi.",
    "Kechirasiz, savolingizni tushunmadim. Iltimos, qaytadan ayting.",
    "Ассалому алайкум, менинг исмим Нигора.",
    # a typical agent answer: several sentences, a number and a question
    "Albatta, yordam beraman. Bonusingiz haftada bir marta hisoblanadi va dushanba kuni kartangizga "
    "tushadi. Bu hafta ikki yuz to'qson ikki ming so'm tushishi kerak. Yana savolingiz bormi?",
]


class UzbekTTS:
    def __init__(self, model_name: str = MODEL, device: str = "cuda", speed: float = 1.0):
        model_name = resolve_voice(model_name)
        self.name = model_name
        self.device = device
        self.model = VitsModel.from_pretrained(model_name).to(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.sr = self.model.config.sampling_rate
        self.model.speaking_rate = speed  # below 1 = slower and calmer, above 1 = faster
        # which script the voice was trained on (decides whether Latin text is converted)
        self.cyrillic = any("а" <= ch <= "я" for token in self.tok.get_vocab() for ch in token)

    def synth(self, text: str):
        if self.cyrillic and needs_conversion(text):
            text = to_cyrillic(text)
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] < 2:  # empty text, or only characters the voice can't read
            raise ValueError(f"Nothing to speak: {text!r}")
        torch.manual_seed(0)  # VITS adds random variation; a fixed seed keeps the voice the same each time
        with torch.no_grad():
            return self.model(**inputs).waveform[0].cpu().numpy(), text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", help="text to speak (Latin or Cyrillic)")
    p.add_argument("--out", default=None, help="output .wav (only with --text)")
    p.add_argument("--model", default="mms", help=f"voice: {', '.join(VOICES)} or a Hugging Face model id")
    p.add_argument("--speed", type=float, default=1.0, help="speaking rate (0.9 = a bit slower)")
    args = p.parse_args()

    os.makedirs("results", exist_ok=True)
    tts = UzbekTTS(args.model, speed=args.speed)
    label = voice_label(args.model)
    print(f"Voice: {tts.name}  ({tts.sr} Hz, reads {'Cyrillic' if tts.cyrillic else 'Latin'}, speed {args.speed})")
    texts = [args.text] if args.text else DEFAULT_TEXTS

    for i, text in enumerate(texts, 1):
        t0 = time.time()
        wav, spoken = tts.synth(text)
        dt = time.time() - t0
        out = args.out if (args.text and args.out) else f"results/tts_{label}_{i}.wav"
        sf.write(out, wav, tts.sr)
        print(f"[{i}] {text}\n    spoken as: {spoken}\n    -> {out}  "
              f"({len(wav) / tts.sr:.1f}s audio in {dt:.2f}s)")

    print("\nListen to the .wav files and note: clear / robotic / hard to understand.")


if __name__ == "__main__":
    main()
