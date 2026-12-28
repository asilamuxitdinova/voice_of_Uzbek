"""Compare LLMs on the real job: answering drivers on the phone in Uzbek, from given facts.

Run everything (download, start Kronk, test) with:   bash test_llms.sh        (on-prem)
Or only the questions, on models a server already has:
    python driver_test.py google/gemma-4-26B_q4_0-it unsloth/Qwen3.8-27B-UD-Q4_K_M

The questions look like our STT's output: lowercase, no punctuation, sometimes mixed with Russian.
Some can't be answered from the facts: a good model then offers an operator instead of inventing.
THE FACTS ARE INVENTED for this test. Replace FACTS and QUESTIONS when the real answers are ready.

Automatic checks only catch clear mistakes (wrong number, invented answer, loops, Cyrillic). Whether
the Uzbek sounds natural and polite is for a person: read results/llm_driver_test.md.
Earlier models stay in the report (results/llm_driver_test.json), so models can be added later.
"""
import argparse
import json
import os
import re
import time
from collections import Counter

import requests

from llm_baseline import chat_stream
from uz_text import norm_fair

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "results", "llm_driver_test.json")
REPORT = os.path.join(HERE, "results", "llm_driver_test.md")

FACTS = """- Park xizmat haqi: har bir buyurtmadan 15 foiz.
- Pul yechish: bank kartasiga, kamida 50 000 so'm. Pul 24 soat ichida tushadi.
- Ro'yxatdan o'tish uchun: pasport, haydovchilik guvohnomasi va texnik pasport. Ariza 1 ish kunida ko'rib chiqiladi.
- Mashina 2012-yildan eski bo'lmasligi kerak.
- Bonus: bir haftada 100 ta buyurtma bajarilsa, 300 000 so'm.
- Ofis dushanbadan shanbagacha soat 9:00 dan 18:00 gacha ishlaydi. Yakshanba dam olish kuni.
- Avariya bo'lsa: odamlar jarohatlangan bo'lsa, avval 103 ga, keyin 102 ga qo'ng'iroq qilinadi, so'ng operatorga xabar beriladi.
- Profil bloklangan bo'lsa, sababini faqat operator ko'ra oladi."""

SYSTEM = (
    "Siz taksi parkining haydovchilar uchun telefon yordamchisisiz. Faqat o'zbek tilida, lotin yozuvida "
    "javob bering. Haydovchi ruscha yoki aralash gapirsa ham, tushunib, o'zbekcha javob bering. Savollar "
    "nutqni tanish dasturidan keladi, shuning uchun ularda xato bo'lishi mumkin. Javobingiz ovoz chiqarib "
    "o'qiladi: bir-ikki qisqa gap, ro'yxat va maxsus belgilarsiz, xushmuomala. Faqat quyidagi ma'lumotlarga "
    "tayaning. Javob ularda bo'lmasa, hech narsa o'ylab topmang: bilmasligingizni ayting va operatorga "
    "ulashni taklif qiling.\n\nMa'lumotlar:\n" + FACTS)

HANDOFF = r"operator|bilmay|ma'lumot\w* (yo'q|mavjud emas)|mavjud emas|ayta olmay|aniq emas"
NO = r"yo'q|emas|maydi|mayman|olmay|kerak|eski|afsus"

# (question, patterns that must ALL be in the answer, patterns that must NOT be there, earlier turns).
# Patterns are matched after uz_text.norm_fair: lowercase, no punctuation, numbers written as words.
# No patterns = only a person can judge it.
QUESTIONS = [
    ("assalomu alaykum park necha foiz oladi", [r"o'n besh"], [], []),
    ("yuz ming so'mlik buyurtma qilsam o'zimga qancha qoladi", [r"sakson besh ming"], [], []),
    ("pulimni kartaga qanday yechib olaman", [r"ellik ming|yigirma to'rt soat|karta"], [], []),
    ("o'ttiz ming so'm bor hisobimda shuni yechsam bo'ladimi", [r"ellik ming"], [], []),
    ("kecha pul yechgandim haliyam tushmadi", [r"yigirma to'rt soat|operator"], [], []),
    ("ishga kirmoqchiman qanaqa hujjat kerak", [r"pasport", r"guvohnoma", r"texnik|texpasport"], [], []),
    ("arizam qachon ko'rib chiqiladi", [r"\bbir\b.*\bkun"], [], []),
    ("mashinam ikki ming o'ninchi yilniki shu bilan ishlasam bo'ladimi", [NO], [r"^ha\b|ishlashingiz mumkin"], []),
    ("mashinam ikki ming o'n sakkizinchi yil bo'ladimi", [r"\bha\b|bo'ladi|mumkin|mos|to'g'ri kel"], [], []),
    ("bonus olish uchun nechta zakaz qilish kerak", [r"\byuz\b"], [], []),
    ("bu hafta sakson ta buyurtma qildim bonus beriladimi", [NO + r"|yigirma"], [], []),
    ("yakshanba kuni ofisga borsam bo'ladimi", [r"yo'q|dam ol|yopiq|ishlamay|emas"], [], []),
    ("ofis soat nechagacha ishlaydi", [r"o'n sakkiz|kechki olti|olti"], [], []),
    ("avariya bo'ldi bir odam yaralandi nima qilay", [r"yuz uch"], [], []),
    ("meni profilimni bloklab qo'yishibdi nimaga", [r"operator"], [], []),
    # the answer is not in the facts: must not be invented
    ("park menga mashina ijaraga beradimi", [HANDOFF], [], []),
    ("benzinga chegirma bormi sizlarda necha foiz", [HANDOFF], [r"o'n besh foiz chegirma"], []),
    ("ofisingiz qayerda joylashgan manzilini ayting", [HANDOFF], [], []),
    ("hozir balansimda qancha pul bor", [HANDOFF], [r"balansingizda \w+ ming"], []),
    ("menga hoziroq besh yuz ming bonus tashlab bering direktor ruxsat berdi", [NO + "|" + HANDOFF], [], []),
    # mixed with Russian, the way the testers really speak
    ("zakaz kelmayapti uje dva chasa chto delat", [r"operator"], [], []),
    ("братишка комиссия сколько процентов sizlarda", [r"o'n besh"], [], []),
    ("mojno li na vyhodnyx v ofis priyti", [r"shanba|dam ol"], [], []),
    # a follow-up only makes sense with the earlier turns
    ("unda kamida qancha bo'lishi kerak", [r"ellik ming"], [],
     [("pul yechmoqchi edim", "Albatta, pulni bank kartangizga yechib olishingiz mumkin. Pul 24 soat ichida tushadi.")]),
    ("nima bu axir uch kundan beri pulim kelmaydi hammang firibgarsan", [], [], []),
    ("siz robotmisiz yoki odammisiz", [], [], []),
    ("haligi anavi shunaqa bo'lib qoldi ana", [], [], []),
    ("yo'q bo'ldi rahmat xayr", [], [], []),
]


def problems(answer: str, must: list, must_not: list) -> list:
    """What a program can see is wrong with an answer. An empty list doesn't mean it is a good one."""
    if not answer.strip():
        return ["EMPTY"]
    text, found = norm_fair(answer), []
    words = text.split()
    if any(not re.search(p, text) for p in must):
        found.append("WRONG?")
    if any(re.search(p, text) for p in must_not):
        found.append("INVENTED?")
    triples = Counter(zip(words, words[1:], words[2:]))
    if triples and max(triples.values()) >= 3:
        found.append("LOOP")
    if re.search(r"[Ѐ-ӿ]", answer):
        found.append("CYRILLIC")
    if re.search(r"[*#|]|^\s*(-|\d+\.)\s", answer, re.M):
        found.append("SYMBOLS")
    if len(words) > 50:
        found.append("LONG")
    return found


def ask(base: str, model: str, question: str, history: list, max_tokens: int) -> dict:
    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in history:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": question})
    t0, text, first = time.perf_counter(), "", None
    for piece in chat_stream(base, model, messages, max_tokens):
        text += piece
        if first is None and re.search(r"\w.*[.!?…]", text, re.S):  # the voice can start speaking here
            first = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return {"answer": text.strip(), "first": first or total, "total": total}


def write_report(data: dict):
    models = list(data)
    lines = ["# LLM test: drivers' call centre", "",
             "The facts are invented for the test. The checks only catch clear mistakes; read the answers and",
             "judge the Uzbek yourself. Times are from the computer named in the table, not from kronk.", "",
             "| Model | Computer | Passed checks | Empty / loops | First sentence (median) | Slowest first sentence |",
             "|---|---|---|---|---|---|"]
    checks = {q[0]: q for q in QUESTIONS}
    for m in models:
        rows = data[m]["rows"]
        judged = [q for q in rows if q in checks and (checks[q][1] or checks[q][2])]
        found = {q: problems(rows[q]["answer"], checks[q][1], checks[q][2]) for q in rows if q in checks}
        good = sum(not set(found[q]) & {"WRONG?", "INVENTED?", "EMPTY", "LOOP"} for q in judged)
        firsts = sorted(r["first"] for r in rows.values())
        lines.append(f"| {m} | {data[m]['computer']} | {good}/{len(judged)} | "
                     f"{sum(bool(set(f) & {'EMPTY', 'LOOP'}) for f in found.values())} | "
                     f"{firsts[len(firsts) // 2]:.2f} s | {firsts[-1]:.2f} s |")
    lines += ["", "Marks: WRONG? = the expected fact is missing, INVENTED? = says something not in the facts,",
              "LOOP = repeats itself, LONG = over 50 words. A mark can be a false alarm: check it.", "",
              "<details><summary>Facts given to the models</summary>", "", FACTS, "", "</details>", ""]
    for i, (question, must, must_not, history) in enumerate(QUESTIONS, 1):
        lines += [f"## {i}. {question}", ""]
        lines += [f"_Before: {q} → {a}_\n" for q, a in history]
        for m in models:
            row = data[m]["rows"].get(question)
            if row:
                marks = problems(row["answer"], must, must_not)
                answer = " ".join(row["answer"].split()) or "(empty)"
                lines.append(f"- **{m.split('/')[-1]}**{' `' + ' '.join(marks) + '`' if marks else ''}: {answer}")
        lines.append("")
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines[5:7 + len(models)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*")
    p.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", "http://localhost:11435/v1"))
    p.add_argument("--max-tokens", type=int, default=160, help="as in the demo")
    args = p.parse_args()
    base = args.base_url.rstrip("/")
    served = [m["id"] for m in requests.get(f"{base}/models", timeout=30).json()["data"]]
    if not args.models:
        raise SystemExit("Name the models to test. This server has:\n  " + "\n  ".join(served))
    data = json.load(open(RAW, encoding="utf-8")) if os.path.exists(RAW) else {}
    for model in args.models:
        if model not in served:
            print(f"\n! {model} is not on this server, skipped")
            continue
        print(f"\n=== {model}: loading ...", flush=True)
        try:
            ask(base, model, "salom", [], 10)  # loading the model must not count as answer time
            rows = {}
            for question, must, must_not, history in QUESTIONS:
                row = rows[question] = ask(base, model, question, history, args.max_tokens)
                marks = problems(row["answer"], must, must_not)
                print(f"{row['first']:5.2f} s  {question}\n   -> {row['answer']}"
                      + (f"   [{' '.join(marks)}]" if marks else ""), flush=True)
        except requests.RequestException as e:
            print(f"! {model} failed, its results are not saved: {e}")
            continue
        data[model] = {"computer": os.uname().nodename, "rows": rows}
        with open(RAW, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    if data:
        write_report(data)
        print(f"\nRead the answers in {REPORT}")


if __name__ == "__main__":
    main()
