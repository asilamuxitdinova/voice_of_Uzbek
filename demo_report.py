"""Summary of the demo tests: who tested, how fast the agent was, what testers thought.

    python demo_report.py                  # prints a summary, writes results/demo_report.md
    python demo_report.py --delete "Ism"   # delete everything one tester recorded (if they ask)

Reads the logs agent_demo.py writes in demo_logs/: the agent's turns, the STT and TTS test pages,
feedback and final verdicts. Run it in the venv: the STT word error rate needs jiwer.
The report has no audio, only text. Read it before committing: if someone uploaded a real customer
call, its text (names, phone numbers) is in there. Tester names are replaced by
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


TEST_LOGS = ("log", "stt_tests", "tts_tests")  # every entry has an id; feedback refers to it


def delete_tester(log_dir, name):
    key = name.strip().lower()

    def is_mine(row):
        return (row.get("tester") or "").strip().lower() == key

    logs = {log: read(os.path.join(log_dir, log + ".jsonl")) for log in TEST_LOGS}
    feedback = read(os.path.join(log_dir, "feedback.jsonl"))
    mine = [t for rows in logs.values() for t in rows if is_mine(t)]
    ids = {t["id"] for t in mine}
    for t in mine:
        if t.get("audio_file"):
            path = os.path.join(log_dir, "audio", os.path.basename(t["audio_file"]))
            if os.path.exists(path):
                os.remove(path)
    for log, rows in logs.items():
        if rows:
            write(os.path.join(log_dir, log + ".jsonl"), [t for t in rows if t["id"] not in ids])
    write(os.path.join(log_dir, "feedback.jsonl"),
          [f for f in feedback if f.get("id") not in ids and not is_mine(f)])
    print(f"Deleted {len(mine)} tests (recordings, texts and feedback) of tester {name!r}.")
    verdicts = read(os.path.join(log_dir, "verdicts.jsonl"))
    if any(is_mine(v) for v in verdicts):
        write(os.path.join(log_dir, "verdicts.jsonl"), [v for v in verdicts if not is_mine(v)])
        print("Their final verdicts were deleted too.")


def avg(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) / len(values) if values else 0.0


def word_error_rate(pairs):
    """Fair WER in % over (what was said, what the model wrote), or None without jiwer / corrections."""
    try:
        import jiwer

        from uz_text import norm_fair
    except ImportError:
        return None
    pairs = [(norm_fair(ref), norm_fair(hyp)) for ref, hyp in pairs]
    pairs = [(ref, hyp) for ref, hyp in pairs if ref.strip()]
    return 100 * jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]) if pairs else None


def review_lines(stt, tts, verdicts, feedback, alias):
    """Report sections for the /stt and /tts test pages and the final verdicts."""
    lines = []

    def who(row):
        return alias[(row.get("tester") or "?").strip()]

    if verdicts:
        latest = {}  # a reviewer's last decision per model counts
        for v in verdicts:
            latest[(who(v), v.get("part"), v.get("voice"))] = v
        lines += ["", "## Final verdicts", "", "| Time | Reviewer | Part | Verdict | Model | Comment |",
                  "|---|---|---|---|---|---|"]
        for v in latest.values():
            name = f"{v['voice']}: {v.get('model')}" if v.get("voice") else v.get("model")
            comment = " ".join((v.get("comment") or "").split()).replace("|", "/")
            lines.append(f"| {v.get('time')} | {who(v)} | {(v.get('part') or '').upper()} | "
                         f"{'APPROVED' if v.get('verdict') == 'approve' else 'not ready'} | {name} | {comment} |")
    if stt:
        lines += ["", "## STT test page", "", "| Model | Tests | All correct | Has errors | Fair WER | Seconds per test |",
                  "|---|---|---|---|---|---|"]
        models = defaultdict(list)
        for r in stt:
            models[r.get("asr", "?")].append(r)
        for model, rows in models.items():
            fb = [feedback.get(r["id"], {}) for r in rows]
            ratings = Counter(f.get("rating") for f in fb)
            pairs = [(f["correct"], r.get("text") or "") for f, r in zip(fb, rows) if f.get("correct")]
            wer = word_error_rate(pairs)
            lines.append(f"| {model} | {len(rows)} | {ratings['good']} | {ratings['bad']} | "
                         f"{f'{wer:.1f}% ({len(pairs)} checked)' if wer is not None else '-'} | "
                         f"{avg([r.get('timings', {}).get('asr') for r in rows]):.2f} |")
        fixed = [r for r in stt if feedback.get(r["id"], {}).get("rating") == "bad"]
        if fixed:
            lines += ["", "Recordings with errors:", ""]
        for r in fixed:
            lines.append(f"- **{r['id']}** ({who(r)})  ")
            lines.append(f"  Heard: {r.get('text') or '(nothing)'}  ")
            lines.append(f"  Said: {feedback[r['id']].get('correct') or '(not corrected)'}  ")
    if tts:
        lines += ["", "## TTS test page", "", "| Voice | Model | Tests | Scored | Average (1-5) | Seconds per test |",
                  "|---|---|---|---|---|---|"]
        voices = defaultdict(list)
        for r in tts:
            voices[(r.get("tts", "?"), r.get("voice_detail", "?"))].append(r)
        for (voice, detail), rows in voices.items():
            scores = [int(s) for r in rows if (s := feedback.get(r["id"], {}).get("rating") or "") in set("12345")]
            lines.append(f"| {voice} | {detail} | {len(rows)} | {len(scores)} | "
                         f"{f'{avg(scores):.1f}' if scores else '-'} | "
                         f"{avg([r.get('timings', {}).get('tts') for r in rows]):.2f} |")
        noted = [r for r in tts if feedback.get(r["id"], {}).get("comment")]
        if noted:
            lines += ["", "Comments on voices:", ""]
        for r in noted:
            fb = feedback[r["id"]]
            lines.append(f"- **{r.get('tts')}** ({who(r)}, score {fb['rating'] or '-'}): {fb['comment']}  ")
            lines.append(f"  Text: {r.get('text')}  ")
    return lines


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
    stt, tts, verdicts = (read(os.path.join(args.log_dir, n + ".jsonl"))
                          for n in ("stt_tests", "tts_tests", "verdicts"))
    if not (turns or stt or tts or verdicts):
        raise SystemExit(f"No tests logged yet in {args.log_dir}/")
    feedback = {}  # the last feedback per turn wins (a tester can change their mind)
    for f in read(os.path.join(args.log_dir, "feedback.jsonl")):
        entry = feedback.setdefault(f.get("id"), {"rating": "", "comment": ""})
        entry["rating"] = f.get("rating") or entry["rating"]
        entry["comment"] = f.get("comment") or entry["comment"]
        if "correct" in f:
            entry["correct"] = f["correct"]

    alias = {}
    for t in turns + stt + tts + verdicts:
        name = (t.get("tester") or "?").strip()
        alias.setdefault(name, name if args.names else f"tester {len(alias) + 1}")

    by_models = defaultdict(list)
    for t in turns:
        by_models[(t.get("asr", "?"), t.get("llm", "?"), t.get("tts", "?"))].append(t)

    lines = ["# Demo test report", "",
             f"{len(alias)} testers: {len(turns)} agent turns, {len(stt)} STT tests, {len(tts)} TTS tests, "
             f"{len(verdicts)} verdicts."]
    lines += review_lines(stt, tts, verdicts, feedback, alias)
    review_end = len(lines)
    if turns:
        lines += ["", "## Full agent", "",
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
    print("\n".join(lines[:review_end + (7 + len(by_models) if turns else 0)]))
    print(f"\nFull agent: {len(bad)} rated bad, {len(noted)} other comments, {len(unheard)} with nothing recognized.")
    print(f"Full report: {args.out}")


if __name__ == "__main__":
    main()
