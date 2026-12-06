"""Test the writer on the tomato questions (qa/tomato_questions.json). Run on a GPU.

Four systems answer every question with the app's prompt and greedy decoding:
    base          Qwen2.5-1.5B-Instruct as downloaded
    base_fewshot  the same model, with 3 worked examples from the training data before the
                  question (2 the sheet answers, 1 NOT IN SHEET, from 3 different non-tomato
                  sheets, drawn at random with seed 0). Tests whether a better prompt alone
                  does what training does.
    tuned         the same model with the trained adapter (qa/train.py)
    teacher       Qwen2.5-14B-Instruct-AWQ, the model that wrote the training answers

Scoring (by the app's own rules, no model judges):
    sheet answers the question (32):  answered at all, every sentence passes the
        step-to-source check, and it cites at least one sentence marked as answering it
    sheet does not answer it (16):   replies NOT IN SHEET, so the app refers to the clinic

Usage:
    python qa/evaluate.py --system student --adapter DIR   # base and tuned
    python qa/evaluate.py --pick-examples DATA            # writes qa/fewshot_examples.json
    python qa/evaluate.py --system fewshot
    python qa/evaluate.py --system teacher
    python qa/evaluate.py --score                         # writes results/qa_eval.json
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from answerer import checked_answer, cited_sentences, class_context, qa_messages
from passages import load_passages

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-14B-Instruct-AWQ"
QUESTIONS = HERE / "qa" / "tomato_questions.json"
FEWSHOT = HERE / "qa" / "fewshot_examples.json"
RESULTS = HERE / "results"
SYSTEMS = ("base", "base_fewshot", "tuned", "teacher")


def gold_indices(passage, refs):
    offset = {"s": 0, "c": len(passage["symptoms"])}
    return sorted(offset[r[0]] + int(r[1:]) - 1 for r in refs)


def pick_examples(data):
    """2 answered examples and 1 NOT IN SHEET example, each from a different sheet."""
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    random.Random(0).shuffle(rows)
    picked, sheets = [], set()
    for kind in ("answered", "not_answered", "answered"):
        row = next(r for r in rows if r["kind"] == kind and r["slug"] not in sheets)
        sheets.add(row["slug"])
        picked.append({"sheet": row["slug"], "kind": kind,
                       "user": row["prompt"][1]["content"], "assistant": row["completion"][0]["content"]})
    FEWSHOT.write_text(json.dumps(picked, indent=1, ensure_ascii=False) + "\n")
    print("examples from:", [p["sheet"] for p in picked])


def with_examples(chat):
    """The app's chat with the worked examples as earlier turns, before the real question."""
    turns = []
    for example in json.loads(FEWSHOT.read_text()):
        turns += [{"role": "user", "content": example["user"]},
                  {"role": "assistant", "content": example["assistant"]}]
    return [chat[0]] + turns + chat[1:]


def ask_all(system, adapter):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    passages = load_passages()
    questions = json.loads(QUESTIONS.read_text())["questions"]
    chats = [qa_messages(*class_context(passages, q["class"]), q["question"]) for q in questions]
    greedy = SamplingParams(temperature=0, max_tokens=256)
    # One question at a time: in a batch, an answer can change when the other questions in
    # the batch change, so a change to one sheet could move answers about another.
    if system == "teacher":
        llm = LLM(TEACHER, max_model_len=4096, gpu_memory_utilization=0.92, seed=0, max_num_seqs=1)
        runs = {"teacher": llm.chat(chats, greedy)}
    elif system == "fewshot":
        llm = LLM(STUDENT, max_model_len=8192, gpu_memory_utilization=0.6, seed=0, max_num_seqs=1)
        runs = {"base_fewshot": llm.chat([with_examples(c) for c in chats], greedy)}
    else:
        llm = LLM(STUDENT, max_model_len=4096, gpu_memory_utilization=0.6, seed=0,
                  enable_lora=True, max_lora_rank=8, max_num_seqs=1)
        runs = {"base": llm.chat(chats, greedy),
                "tuned": llm.chat(chats, greedy, lora_request=LoRARequest("writer", 1, str(adapter)))}
    for name, outputs in runs.items():
        answers = [dict(q, answer=o.outputs[0].text.strip()) for q, o in zip(questions, outputs)]
        (RESULTS / f"qa_answers_{name}.json").write_text(json.dumps(answers, indent=1, ensure_ascii=False) + "\n")
        print(f"{name}: {len(answers)} answers written")


def score_one(item, passages):
    passage = passages[item["class"]]
    _, _, sentences = class_context(passages, item["class"])
    result = checked_answer(item["answer"], sentences)
    gold = gold_indices(passage, item["answers_in"])
    row = {"class": item["class"], "question": item["question"], "answer": item["answer"],
           "sheet_answers_it": bool(gold), "refused": result["refused"],
           "sentences_written": result["written"], "sentences_supported": result["supported"],
           "shown": [p["shown"] for p in result["parts"]]}
    if gold:
        on_target = bool(set(cited_sentences(item["answer"])) & set(gold))
        fully = not result["refused"] and result["written"] > 0 and result["supported"] == result["written"]
        row.update(on_target=on_target, fully_supported=fully, right=fully and on_target)
    else:
        row["right"] = result["refused"]
    return row


def summary(rows):
    answerable = [r for r in rows if r["sheet_answers_it"]]
    unanswerable = [r for r in rows if not r["sheet_answers_it"]]
    written = sum(r["sentences_written"] for r in rows)

    def count(group, key):
        return sum(bool(r.get(key)) for r in group)

    return {
        "right_overall": f"{count(rows, 'right')} of {len(rows)}",
        "sheet_answers_it": {
            "questions": len(answerable),
            "answered": len(answerable) - count(answerable, "refused"),
            "every_sentence_supported": count(answerable, "fully_supported"),
            "cites_an_answering_sentence": count(answerable, "on_target"),
            "right": count(answerable, "right"),
        },
        "sheet_does_not_answer_it": {
            "questions": len(unanswerable),
            "referred_to_clinic": count(unanswerable, "refused"),
        },
        "answer_sentences_supported": f"{sum(r['sentences_supported'] for r in rows)} of {written}",
    }


def score():
    passages = load_passages()
    report = {}
    for name in SYSTEMS:
        path = RESULTS / f"qa_answers_{name}.json"
        if path.exists():
            rows = [score_one(item, passages) for item in json.loads(path.read_text())]
            report[name] = {"summary": summary(rows), "answers": rows}
    (RESULTS / "qa_eval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({name: r["summary"] for name, r in report.items()}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["student", "fewshot", "teacher"])
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--pick-examples", type=Path, metavar="DATA")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.score:
        score()
    elif args.pick_examples:
        pick_examples(args.pick_examples)
    else:
        ask_all(args.system, args.adapter)
        # vLLM's engine can hang on shutdown after the answers are written.
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
