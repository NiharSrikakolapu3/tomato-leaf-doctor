"""Rebuild the answerer's training files from qa/data and the fetched training sheets.

qa/data holds every kept example as (sheet, question, teacher answer), without the sheet
text. This script puts each example back into the app's prompt, exactly as make_data.py
wrote it, so the output is the train.jsonl and valid.jsonl that qa/train.py used.

Usage (from P4/, after python qa/sheets.py):
    python qa/rebuild_data.py --out DATA
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

P4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P4))

from answerer import qa_messages  # noqa: E402

SHEETS = P4 / ".cache" / "training_sheets.json"
EXAMPLES = P4 / "qa" / "data"
# sha256 of the files the adapter was trained on
EXPECTED = {
    "train": "87ad86254cfdbef0c501c8dd13168c03a00fa3d6c9830af8f1e93ef87634b26f",
    "valid": "cd224d65c962cc5615879ea8c05485ca255bc6d94fedd755272a0901cc884c91",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sheets = json.loads(SHEETS.read_text())
    for split in ("train", "valid"):
        lines = []
        for line in (EXAMPLES / f"{split}.jsonl").read_text().splitlines():
            example = json.loads(line)
            sheet = sheets[example["slug"]]
            sentences = sheet["symptoms"] + sheet["care"]
            row = {"prompt": qa_messages(sheet["title"], sheet["title"], sentences, example["question"]),
                   "completion": [{"role": "assistant", "content": example["answer"]}],
                   "slug": example["slug"], "kind": example["kind"]}
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        data = "".join(lines).encode()
        (args.out / f"{split}.jsonl").write_bytes(data)
        same = hashlib.sha256(data).hexdigest() == EXPECTED[split]
        print(f"{split}: {len(lines)} examples, {'identical to' if same else 'DIFFERENT from'} the training run's file")
        if not same:
            sys.exit(1)


if __name__ == "__main__":
    main()
