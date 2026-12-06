"""Fine-tune the writer (Qwen2.5-1.5B-Instruct) on the teacher's checked examples, with LoRA.

LoRA trains small low-rank matrices beside every linear layer (rank 8, about 9 million
numbers) and leaves the model's 1.5 billion weights unchanged. The loss is on the answer
only, not on the sheet and question. Run on a GPU.

Writes the adapter (adapter_config.json, adapter_model.safetensors) and train_log.json to OUT.

Usage:
    python qa/train.py --data DIR --out DIR
"""
import argparse
import json
import math
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
SETTINGS = {
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "epochs": 2,
    "learning_rate": 2e-4,
    "batch_size": 4,
    "gradient_accumulation": 4,
    "max_length": 3072,
    "seed": 0,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    columns = ["prompt", "completion"]
    data = load_dataset("json", data_files={"train": str(args.data / "train.jsonl"),
                                            "valid": str(args.data / "valid.jsonl")})
    data = data.select_columns(columns)
    steps = math.ceil(len(data["train"]) / (SETTINGS["batch_size"] * SETTINGS["gradient_accumulation"]))
    warmup = max(1, round(0.05 * steps * SETTINGS["epochs"]))

    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=SETTINGS["epochs"],
        learning_rate=SETTINGS["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        per_device_train_batch_size=SETTINGS["batch_size"],
        per_device_eval_batch_size=SETTINGS["batch_size"],
        gradient_accumulation_steps=SETTINGS["gradient_accumulation"],
        max_length=SETTINGS["max_length"],
        completion_only_loss=True,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        seed=SETTINGS["seed"],
    )
    lora = LoraConfig(r=SETTINGS["lora_rank"], lora_alpha=SETTINGS["lora_alpha"],
                      lora_dropout=SETTINGS["lora_dropout"], target_modules="all-linear",
                      task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=STUDENT, args=config, train_dataset=data["train"],
                         eval_dataset=data["valid"], peft_config=lora)
    trainer.train()
    trainer.model.save_pretrained(str(args.out))
    log = {"student": STUDENT, "settings": SETTINGS, "train_examples": len(data["train"]),
           "valid_examples": len(data["valid"]), "history": trainer.state.log_history}
    (args.out / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps([h for h in trainer.state.log_history if "eval_loss" in h], indent=1))


if __name__ == "__main__":
    main()
