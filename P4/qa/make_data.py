"""Write the writer's training examples with a larger teacher model (run on a GPU).

For each training sheet (qa/sheets.py), the teacher (Qwen2.5-14B-Instruct, 4-bit AWQ) writes
gardener questions: 8 that the sheet's numbered sentences answer and 4 that they do not.
It then answers every question with the app's own prompt (answerer.qa_messages).

An example is kept only when it is right by the app's own rules:
  - a question the sheet answers, with every answer sentence passing the step-to-source
    check. When the greedy answer fails, up to 4 sampled answers are tried in turn.
  - a question the sheet does not answer, where the teacher replied NOT IN SHEET.
Everything else is dropped. A hash of the sheet name keeps about one sheet in ten for validation (6 of the 100).

Writes in OUT: train.jsonl, valid.jsonl (prompt and completion messages) and stats.json.

Usage:
    python qa/make_data.py --out DIR
"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from answerer import REFUSAL, checked_answer, is_refusal, qa_messages

TEACHER = "Qwen/Qwen2.5-14B-Instruct-AWQ"
SHEETS = Path(__file__).resolve().parents[1] / ".cache" / "training_sheets.json"
ANSWERED, NOT_ANSWERED = 8, 4
RETRIES = 4
QUESTION_PROMPT = (
    "Fact sheet: {title}\n{numbered}\n\n"
    "A home gardener has just been told their plant has {title}. Write questions they might ask.\n"
    "First write {answered} different questions that the numbered sentences above answer. Then write "
    "{not_answered} different questions about this disease or their plant that a gardener would "
    "plausibly ask but that the numbered sentences do not answer.\n"
    "Use plain, everyday wording and one question per line, with no numbering. Start each line "
    'with "A:" for a question the sentences answer and "N:" for one they do not.'
)
QUESTION_LINE = re.compile(r"^\s*([AN])\s*:\s*(.+\?)\s*$")


def is_validation(slug):
    return int(hashlib.sha256(slug.encode()).hexdigest(), 16) % 10 == 0


def parse_questions(text):
    found = {"A": [], "N": []}
    for line in text.splitlines():
        match = QUESTION_LINE.match(line)
        if match and match.group(2) not in found[match.group(1)]:
            found[match.group(1)].append(match.group(2))
    return found["A"][:ANSWERED], found["N"][:NOT_ANSWERED]


def fully_supported(text, sentences):
    result = checked_answer(text, sentences)
    return not result["refused"] and result["written"] > 0 and result["supported"] == result["written"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sheets = json.loads(SHEETS.read_text())
    llm = LLM(TEACHER, max_model_len=4096, gpu_memory_utilization=0.92, seed=0)
    greedy = SamplingParams(temperature=0, max_tokens=300)
    sampled = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=300, n=RETRIES, seed=0)

    # 1. Questions for every sheet.
    contexts = {slug: s["symptoms"] + s["care"] for slug, s in sheets.items()}
    asks = [[{"role": "user", "content": QUESTION_PROMPT.format(
        title=s["title"], numbered="\n".join(f"[{i + 1}] {t}" for i, t in enumerate(contexts[slug])),
        answered=ANSWERED, not_answered=NOT_ANSWERED)}] for slug, s in sheets.items()]
    outputs = llm.chat(asks, greedy)
    items = []
    for (slug, sheet), output in zip(sheets.items(), outputs):
        answered, not_answered = parse_questions(output.outputs[0].text)
        items += [{"slug": slug, "question": q, "kind": "answered"} for q in answered]
        items += [{"slug": slug, "question": q, "kind": "not_answered"} for q in not_answered]

    # 2. Greedy answers with the app's prompt.
    def messages(item):
        sheet = sheets[item["slug"]]
        return qa_messages(sheet["title"], sheet["title"], contexts[item["slug"]], item["question"])

    for item, output in zip(items, llm.chat([messages(i) for i in items], greedy)):
        item["answer"] = output.outputs[0].text.strip()

    # 3. Sampled retries for answerable questions whose greedy answer failed the check.
    retry = [i for i in items if i["kind"] == "answered" and not fully_supported(i["answer"], contexts[i["slug"]])]
    for item, output in zip(retry, llm.chat([messages(i) for i in retry], sampled)):
        for candidate in output.outputs:
            if fully_supported(candidate.text.strip(), contexts[item["slug"]]):
                item["answer"] = candidate.text.strip()
                item["retried"] = True
                break

    # 4. Keep what is right by the app's rules.
    kept = {"train": [], "valid": []}
    counts = {"questions": len(items), "answered_asked": 0, "answered_kept": 0, "answered_from_retry": 0,
              "not_answered_asked": 0, "not_answered_kept": 0}
    for item in items:
        context = contexts[item["slug"]]
        counts[f"{item['kind']}_asked"] += 1
        if item["kind"] == "answered":
            keep = fully_supported(item["answer"], context)
            counts["answered_from_retry"] += keep and item.get("retried", False)
            target = item["answer"]
        else:
            keep = is_refusal(item["answer"])
            target = REFUSAL
        if keep:
            counts[f"{item['kind']}_kept"] += 1
            split = "valid" if is_validation(item["slug"]) else "train"
            kept[split].append({"prompt": messages(item), "completion": [{"role": "assistant", "content": target}],
                                "slug": item["slug"], "kind": item["kind"]})

    random.Random(0).shuffle(kept["train"])
    for split, rows in kept.items():
        with open(args.out / f"{split}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts.update(train=len(kept["train"]), valid=len(kept["valid"]), sheets=len(sheets), teacher=TEACHER)
    (args.out / "stats.json").write_text(json.dumps(counts, indent=2) + "\n")
    (args.out / "all_items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
