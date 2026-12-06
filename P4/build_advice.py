"""Build the advice table: care steps for every class, and one question for every pair.

Everything is written by the fine-tuned answerer (Qwen2.5-1.5B with the adapter in
qa/writer_lora), with the same prompt it was trained on, so the cards come from the same
model as the live answers.

Care steps: the answerer is asked three fixed gardener questions per class (what to do with
the sick plants, how to stop the spread, how to keep it from coming back). Their answer
sentences, in order and without repeats, become the card's steps, up to 5.
Leaf signs: the answerer is asked what the disease looks like on the leaves, given only the
key sign sentences (the symptom sentence its sheet's photo points at, and the one before).
Each disease's sign is one choice in the pair questions. A pair is only asked about when both
choices use a word the other sheet lacks, otherwise the gate refers it to the clinic.
Every sentence goes through the step-to-source check, and anything that fails is replaced by
its source sentence, quoted. A merged pair of classes (gate.json "merged") is shown as its
members' cards, one section each ("If it is early blight"), the way the live answers treat it.

Writes:
    results/advice_table.json   what the demo shows, with every check result
    results/review_sheet.md     the two-teammate check: each step beside its sentence

Usage:
    python build_advice.py [--device mps]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from labels import CLASSES, DISPLAY
from passages import load_passages
from source_check import checked_steps, is_distinctive, quote
from sources import CLINIC
from textmatch import content_stems, jaccard, negation_count, stem, tokens
from answerer import STUDENT, QAWriter, checked_answer, parse_answer, qa_messages
from finder import pick_device

HERE = Path(__file__).parent
ADAPTER = HERE / "qa" / "writer_lora"
CARE_QUESTIONS = (
    "What should I do with the plants that have it?",
    "How do I stop it from spreading to my other plants?",
    "How do I keep it from coming back next year?",
)
HEALTHY_QUESTIONS = (
    "How should I water my tomato plants?",
    "When should I fertilize my tomato plants?",
    "What else keeps my tomato plants healthy?",
)
SIGN_QUESTION = "What does it look like on the leaves?"
MAX_STEPS = 5
QUESTION_STEM = "Look closely at the leaf. Which of these fits it better?"
SIGN_STEM = "Look closely at the leaf. Do you see this?"
NEAR_DUPLICATE = 0.8
NO_SIGN = "No, I do not see this on the leaf."
# A care sentence that forbids one of these is always shown, quoted, whatever the writer picked.
WARNING_WORDS = {stem(w) for w in "compost composted eat eaten preserve preserved handle buy".split()}
MAX_WARNINGS = 3


def sentence_records(passages, label, part):
    record = passages[label]
    return [{"text": s, "class": label, "url": record["url"], "title": record["title"]}
            for s in record[part]]


def topic(passages, labels):
    """One class, or a merged pair whose sentences are pooled without near-duplicates."""
    care, symptoms = [], []
    for label in labels:
        for part, pooled in (("care", care), ("symptoms", symptoms)):
            for record in sentence_records(passages, label, part):
                stems = content_stems(record["text"])
                if all(jaccard(stems, content_stems(r["text"])) < NEAR_DUPLICATE for r in pooled):
                    pooled.append(record)
    return {
        "key": "+".join(labels),
        "classes": list(labels),
        "title": " and ".join(passages[label]["title"] for label in labels),
        "name": " or ".join(DISPLAY[label] for label in labels),
        "sources": [{"title": passages[l]["title"], "url": passages[l]["url"],
                     "care_sha": passages[l]["care_sha"], "symptoms_sha": passages[l]["symptoms_sha"]}
                    for l in labels],
        "care": care,
        "symptoms": symptoms,
    }


def write_care(writer, item):
    """Ask the fixed questions and turn the answer sentences into checked care steps.

    The answerer sees the symptom and care sentences numbered together, as in training.
    A sentence resting only on a symptom sentence is not a care step and is skipped.
    """
    symptoms = [r["text"] for r in item["symptoms"]]
    care = [r["text"] for r in item["care"]]
    questions = HEALTHY_QUESTIONS if item["classes"] == ["healthy"] else CARE_QUESTIONS
    raw, parsed = {}, []
    for question in questions:
        answer = writer.generate(qa_messages(item["title"], item["name"], symptoms + care, question))
        raw[question] = answer
        for text, cited in parse_answer(answer) or []:
            care_cited = [i - len(symptoms) for i in cited if i >= len(symptoms)]
            if cited and not care_cited:
                continue
            parsed.append((text, care_cited))
    steps, used = [], set()
    for step in checked_steps(parsed, care):
        cited = set(step["check"]["cited"])
        if cited <= used:
            continue  # the same advice came up under an earlier question
        used |= cited
        step["source"] = item["care"][step["check"]["cited"][0]]["url"]
        steps.append(step)
    if not steps:
        # Nothing usable came back: quote the first three sentences instead.
        steps = checked_steps([("", [i]) for i in range(min(3, len(care)))], care)
        for step in steps:
            step["source"] = item["care"][step["check"]["cited"][0]]["url"]
    steps = steps[:MAX_STEPS]
    return {"raw": raw, "steps": steps, "warnings": warnings(item, steps)}


def warnings(item, steps):
    """The sheet's own prohibitions ("should not be composted"), quoted word for word."""
    shown = {i for step in steps for i in step["check"]["cited"]}
    found = []
    for index, record in enumerate(item["care"]):
        words = tokens(record["text"])
        forbids = negation_count(words) > 0 and any(stem(w) in WARNING_WORDS for w in words)
        if forbids and index not in shown and len(found) < MAX_WARNINGS:
            found.append({"shown": f"“{record['text']}”", "index": index, "source": record["url"]})
    return found


def key_sign_sentences(passages, label):
    """The key sign sentence, with the one before it when it starts by pointing back ("these spots")."""
    record = passages[label]
    index = record["key_sign"]
    start = index - 1 if index > 0 else index
    return record["symptoms"][start : index + 1]


def write_sign(writer, passages, label):
    sentences = key_sign_sentences(passages, label)
    raw = writer.generate(qa_messages(passages[label]["title"], DISPLAY[label], sentences, SIGN_QUESTION))
    result = checked_answer(raw, sentences)
    if result["refused"] or not result["parts"]:
        last = len(sentences) - 1
        return {"class": label, "raw": raw, "sentences": sentences, "shown": quote(sentences, [last]),
                "quoted": True, "checks": []}
    parts = result["parts"]
    return {"class": label, "raw": raw, "sentences": sentences,
            "shown": " ".join(part["shown"] for part in parts),
            "quoted": any(part["quoted"] for part in parts), "checks": [part["check"] for part in parts]}


def topic_sign(signs, item):
    """A merged entry shows each member's sign, joined by 'or'."""
    parts = [signs[label] for label in item["classes"]]
    return {"shown": " or ".join(p["shown"] for p in parts), "quoted": any(p["quoted"] for p in parts),
            "members": [p["class"] for p in parts]}


def pair_question(signs, item_a, item_b):
    own_a = [r["text"] for r in item_a["symptoms"]]
    own_b = [r["text"] for r in item_b["symptoms"]]
    choice_a = dict(topic_sign(signs, item_a), leads_to=item_a["key"])
    choice_a["distinctive"] = is_distinctive(choice_a["shown"], own_a, own_b)
    if item_b["classes"] == ["healthy"]:
        stem = SIGN_STEM
        choice_b = {"shown": NO_SIGN, "fixed_text": True, "leads_to": item_b["key"], "distinctive": ["(no sign)"]}
    else:
        stem = QUESTION_STEM
        choice_b = dict(topic_sign(signs, item_b), leads_to=item_b["key"])
        choice_b["distinctive"] = is_distinctive(choice_b["shown"], own_b, own_a)
    asked = bool(choice_a["distinctive"]) and bool(choice_b["distinctive"])
    return {"pair": [item_a["key"], item_b["key"]], "asked": asked, "stem": stem,
            "choices": {"A": choice_a, "B": choice_b}, "not_sure": "refer"}


def review_sheet(table):
    lines = ["# Advice review sheet", "",
             "Two teammates each tick every step that says only what its quoted sentence says.",
             "Quoted steps are the fallback and need no tick. For each question, answer it from the",
             "named class's sheet and write A, B or not sure.", ""]
    for key, entry in table["care"].items():
        lines += [f"## Care: {entry['name']}", ""]
        if "sections" in entry:
            names = " and ".join(table["care"][member]["name"] for member in entry["sections"])
            lines += [f"Shown as the {names} cards above, one section each. Nothing new to check.", ""]
            continue
        lines += [f"Sources: " + ", ".join(f"[{s['title']}]({s['url']})" for s in entry["sources"]), ""]
        lines += ["| # | Shown to the gardener | Source sentence | Check | Reviewer 1 | Reviewer 2 |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for n, step in enumerate(entry["steps"], 1):
            cited = step["check"]["cited"][0]
            source = entry["care_sentences"][cited].replace("|", "/")
            status = "quoted" if step["quoted"] else "passed"
            lines.append(f"| {n} | {step['shown']} | [{cited + 1}] {source} | {status} | [ ] | [ ] |")
        lines.append("")
    lines += ["## Leaf signs used in questions", "",
              "| Class | Shown | Source sentences | Check | Reviewer 1 | Reviewer 2 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for label, sign in table["signs"].items():
        source = " ".join(sign["sentences"]).replace("|", "/")
        status = "quoted" if sign["quoted"] else "passed"
        lines.append(f"| {label} | {sign['shown']} | {source} | {status} | [ ] | [ ] |")
    lines += ["", "## Questions", "",
              "Answer each from the named class's sheet: A, B or not sure.", "",
              "| Pair | Asked | Choice A | Choice B | Answer from A's sheet | Answer from B's sheet |",
              "| --- | --- | --- | --- | --- | --- |"]
    for q in table["questions"]:
        a, b = q["choices"]["A"]["shown"], q["choices"]["B"]["shown"]
        asked = "yes" if q["asked"] else "no, refer"
        lines.append(f"| {q['pair'][0]} vs {q['pair'][1]} | {asked} | {a} | {b} | | |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()

    passages = load_passages()
    gate = json.loads((HERE / "gate.json").read_text())
    groups = [[label] for label in CLASSES] + [list(pair) for pair in gate["merged"]]
    items = {"+".join(g): topic(passages, g) for g in groups}

    writer = QAWriter(ADAPTER, args.device or pick_device())
    care = {}
    for key, item in items.items():
        if len(item["classes"]) > 1:
            care[key] = {"name": item["name"], "classes": item["classes"], "sources": item["sources"],
                         "sections": item["classes"]}
            print(f"care {key}: shown as the cards of {', '.join(item['classes'])}")
            continue
        written = write_care(writer, item)
        care[key] = {"name": item["name"], "classes": item["classes"], "sources": item["sources"],
                     "care_sentences": [r["text"] for r in item["care"]], **written}
        print(f"care {key}: {sum(not s['quoted'] for s in written['steps'])} of {len(written['steps'])} steps passed")

    signs = {label: write_sign(writer, passages, label) for label in CLASSES if label != "healthy"}
    print(f"leaf signs: {sum(not s['quoted'] for s in signs.values())} of {len(signs)} written signs passed")

    questions = []
    keys = list(items)
    for key_a, key_b in itertools.combinations(keys, 2):
        if set(items[key_a]["classes"]) & set(items[key_b]["classes"]):
            continue  # a merged entry is never asked against one of its own classes
        if "healthy" in items[key_a]["classes"]:
            key_a, key_b = key_b, key_a  # the healthy side is always choice B
        questions.append(pair_question(signs, items[key_a], items[key_b]))
    print(f"questions: {sum(q['asked'] for q in questions)} of {len(questions)} pairs asked, the rest referred")

    table = {"writer": f"{STUDENT} with the adapter in qa/writer_lora", "decoding": "greedy", "clinic": CLINIC, "care": care,
             "signs": signs, "questions": questions}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "advice_table.json").write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n")
    (args.out / "review_sheet.md").write_text(review_sheet(table))


if __name__ == "__main__":
    main()
