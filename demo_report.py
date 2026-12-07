"""Summary of the demo tests: who tested, how fast the agent was, what testers thought.

    python demo_report.py                  # prints a summary, writes results/demo_report.md
    python demo_report.py --delete "Ism"   # delete everything one tester recorded (if they ask)

Reads demo_logs/log.jsonl and demo_logs/feedback.jsonl (written by agent_demo.py).
The report has no audio, only text, so it can be committed. Tester names are replaced by
"tester 1", "tester 2", ... unless --names is given.
"""
import argparse
import json
import os
from collections import Counter, defaultdict


def read(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def delete_tester(log_dir, name):
    key = name.strip().lower()
    turns = read(os.path.join(log_dir, "log.jsonl"))
    feedback = read(os.path.join(log_dir, "feedback.jsonl"))
    mine = [t for t in turns if (t.get("tester") or "").strip().lower() == key]
    ids = {t["id"] for t in mine}
    for t in mine:
        if t.get("audio_file"):
            path = os.path.join(log_dir, "audio", os.path.basename(t["audio_file"]))
            if os.path.exists(path):
                os.remove(path)
    write(os.path.join(log_dir, "log.jsonl"), [t for t in turns if t["id"] not in ids])
    write(os.path.join(log_dir, "feedback.jsonl"),
          [f for f in feedback if f.get("id") not in ids and (f.get("tester") or "").strip().lower() != key])
    print(f"Deleted {len(mine)} turns (recordings, texts and feedback) of tester {name!r}.")


def avg(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) / len(values) if values else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dir", default="demo_logs")
    p.add_argument("--out", default="results/demo_report.md")
    p.add_argument("--names", action="store_true", help="show real tester names in the report")
    p.add_argument("--delete", metavar="NAME", help="delete all data of this tester and exit")
    args = p.parse_args()

    if args.delete:
        return delete_tester(args.log_dir, args.delete)

    turns = read(os.path.join(args.log_dir, "log.jsonl"))
    if not turns:
        raise SystemExit(f"No tests logged yet in {args.log_dir}/log.jsonl")
    feedback = {}  # the last feedback per turn wins (a tester can change their mind)
    for f in read(os.path.join(args.log_dir, "feedback.jsonl")):
        entry = feedback.setdefault(f.get("id"), {"rating": "", "comment": ""})
        entry["rating"] = f.get("rating") or entry["rating"]
        entry["comment"] = f.get("comment") or entry["comment"]

    alias = {}
    for t in turns:
        name = (t.get("tester") or "?").strip()
        alias.setdefault(name, name if args.names else f"tester {len(alias) + 1}")

    by_models = defaultdict(list)
    for t in turns:
        by_models[(t.get("asr", "?"), t.get("llm", "?"), t.get("tts", "?"))].append(t)

    lines = ["# Demo test report", "",
             f"{len(turns)} turns from {len(alias)} testers, "
             f"{turns[0].get('time', '?')} to {turns[-1].get('time', '?')}.", ""]
    lines += ["| ASR | LLM | Voice (TTS) | Turns | Spoken | Rated | Good | Bad | First audio s | ASR s | LLM s | TTS s | Total s |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (asr, llm, voice), rows in by_models.items():
        ratings = Counter(feedback.get(r["id"], {}).get("rating") for r in rows)
        t = [r.get("timings", {}) for r in rows]
        a, l, s = avg([x.get("asr") for x in t]), avg([x.get("llm") for x in t]), avg([x.get("tts") for x in t])
        # "first audio" = wait until the agent starts speaking (logged since answers are streamed)
        first = [x["first_audio"] for x in t if "first_audio" in x]
        lines.append(f"| {asr} | {llm} | {voice} | {len(rows)} | {sum(1 for r in rows if r.get('audio_file'))} | "
                     f"{ratings['good'] + ratings['bad']} | {ratings['good']} | {ratings['bad']} | "
                     f"{f'{avg(first):.2f}' if first else '-'} | {a:.2f} | {l:.2f} | {s:.2f} | {a + l + s:.2f} |")

    def section(title, rows):
        if not rows:
            return
        lines.extend(["", f"## {title}", ""])
        for r in rows:
            fb = feedback.get(r["id"], {})
            lines.append(f"- **{r['id']}** ({alias[(r.get('tester') or '?').strip()]})  ")
            lines.append(f"  Heard: {r.get('question') or '(nothing)'}  ")
            lines.append(f"  Answer: {r.get('answer')}  ")
            if fb.get("comment"):
                lines.append(f"  Tester wrote: {fb['comment']}  ")

    bad = [t for t in turns if feedback.get(t["id"], {}).get("rating") == "bad"]
    noted = [t for t in turns if feedback.get(t["id"], {}).get("comment") and t not in bad]
    unheard = [t for t in turns if t.get("audio_file") and not (t.get("question") or "").strip()]
    section("Rated bad", bad)
    section("Other comments", noted)
    section("Nothing recognized", [t for t in unheard if t not in bad and t not in noted])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:6 + len(by_models)]))
    print(f"\n{len(bad)} rated bad, {len(noted)} other comments, {len(unheard)} with nothing recognized.")
    print(f"Full report: {args.out}")


if __name__ == "__main__":
    main()
