"""Save a float16 copy of the trained adapter, as committed in qa/writer_lora.

train.py saves the adapter in float32 (36 MB). The app loads the float16 copy (18 MB).

Usage (from P4/):
    python qa/to_float16.py --adapter ADAPTER --out qa/writer_lora
"""
import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True, help="train.py's output folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    weights = load_file(str(args.adapter / "adapter_model.safetensors"))
    save_file({name: tensor.half() for name, tensor in weights.items()}, str(args.out / "adapter_model.safetensors"))
    shutil.copyfile(args.adapter / "adapter_config.json", args.out / "adapter_config.json")
    print(f"saved {len(weights)} tensors in float16 to {args.out}")


if __name__ == "__main__":
    main()
