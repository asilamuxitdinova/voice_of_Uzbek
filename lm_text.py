"""Text for the KenLM language model (build_lm.sh runs this; it can also be run on its own).

    python lm_text.py                                   # finds data/gigaam_uz/train.tsv
    python lm_text.py --tsv ~/kronk_backup/voice_of_Uzbek/data/gigaam_uz/train.tsv
    python lm_text.py --txt more_uzbek_text.txt         # extra text, one sentence per line

Writes data/lm/text.txt (one sentence per line) and data/lm/unigrams.txt (every word, most common
first). Text is cleaned exactly like the training transcripts (prepare_data.clean_text), so it uses
GigaAM's letters only. Only the training split is used, and every FLEURS dev and test sentence is
removed, so FLEURS scores stay honest. Never add test_set/ or test_set_refs/ text here.
"""
import argparse
import collections
import csv
import os
import sys

from prepare_data import clean_text

csv.field_size_limit(sys.maxsize)
CANDIDATES = ["data/gigaam_uz/train.tsv",
              os.path.expanduser("~/kronk_backup/voice_of_Uzbek/data/gigaam_uz/train.tsv")]


def fleurs_sentences() -> set:
    """Cleaned FLEURS Uzbek dev + test sentences (only the small TSVs are downloaded)."""
    from huggingface_hub import hf_hub_download

    out = set()
    for split in ("dev", "test"):
        tsv = hf_hub_download(repo_id="google/fleurs", repo_type="dataset", filename=f"data/uz_uz/{split}.tsv")
        with open(tsv, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                for text in row[2:4]:
                    t = clean_text(text)
                    if t:
                        out.add(t)
    return out


def read_tsv(path: str):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if "transcription_raw" not in (reader.fieldnames or []):
            raise SystemExit(f"{path} has no transcription_raw column (columns: {reader.fieldnames})")
        for row in reader:
            yield row["transcription_raw"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tsv", nargs="*", help="training manifests (default: the first of %s that exists)" % CANDIDATES)
    p.add_argument("--txt", nargs="*", default=[], help="extra plain-text files, one sentence per line")
    p.add_argument("--out", default="data/lm")
    args = p.parse_args()

    tsvs = args.tsv or [c for c in CANDIDATES if os.path.isfile(c)][:1]
    if not tsvs:
        raise SystemExit("No training manifest found. Pass it with --tsv, e.g.\n"
                         "  --tsv ~/kronk_backup/voice_of_Uzbek/data/gigaam_uz/train.tsv")
    for t in tsvs:
        if "val" in os.path.basename(t) or "test" in os.path.basename(t):
            raise SystemExit(f"{t} looks like a validation or test file; use training text only.")

    print("Downloading the FLEURS dev/test sentence lists, to keep them out ...")
    banned = fleurs_sentences()
    os.makedirs(args.out, exist_ok=True)
    counts = collections.Counter()
    kept = removed = skipped = 0
    with open(os.path.join(args.out, "text.txt"), "w", encoding="utf-8") as out:
        sources = [(t, read_tsv(t)) for t in tsvs] + [(t, open(t, encoding="utf-8")) for t in args.txt]
        for name, lines in sources:
            n0 = kept
            for line in lines:
                t = clean_text(line)
                if not t:
                    skipped += 1
                    continue
                if t in banned:
                    removed += 1
                    continue
                out.write(t + "\n")
                counts.update(t.split())
                kept += 1
            print(f"  {name}: {kept - n0} sentences")
    with open(os.path.join(args.out, "unigrams.txt"), "w", encoding="utf-8") as f:
        f.writelines(w + "\n" for w, _ in counts.most_common())
    print(f"Sentences: {kept}   words: {sum(counts.values())}   distinct words: {len(counts)}")
    print(f"Removed {removed} FLEURS sentences, skipped {skipped} lines that could not be cleaned")
    print(f"Wrote {args.out}/text.txt and {args.out}/unigrams.txt")
    if kept == 0:
        raise SystemExit("No text was kept.")


if __name__ == "__main__":
    main()
