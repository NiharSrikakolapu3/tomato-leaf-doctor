"""Run P2's six classifier runs on P2's development photos and save the gate's inputs.

For every scored development photo in P2's split (the ids in P2's logits_pd_dev_photo.npz),
the finder picks its best leaf box once. Then each run (baseline and change, seeds 0 to 2)
scores the whole photo and that box in float32. The whole-photo logits are checked against
the ones P2 saved, so a preprocessing mismatch stops the export.

Writes, in OUT:
    {arm}_seed{n}.npz   photo, group, label, whole, finder_box, finder_score, classes
    finder.json         the finder's box and score for each photo

Usage:
    python p2_logits.py --runs P2_RUNS --photos PHOTOS --out LOGITS
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from finder import Finder, pick_device
from labels import CLASSES
from p2_classifier import ARMS, SEEDS, crop_box, load_model, logits, photo_file
from pipeline import open_photo

# P2 scored in bfloat16 on CUDA and this export runs in float32, so the logits differ a
# little (median 0.11 to 0.17 on P2's runs), and the top class can flip where P2's two best
# logits were nearly tied. A preprocessing mismatch moves them by far more.
MAX_MEDIAN_DIFFERENCE = 0.2
MAX_TIE_MARGIN = 0.35


def find_boxes(keys, photos, out):
    cache = out / "finder.json"
    found = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [key for key in keys if key not in found]
    if missing:
        finder = Finder()
        for key in missing:
            box, score = finder(open_photo(photo_file(photos, key)))
            found[key] = {"box": box, "score": score}
        cache.write_text(json.dumps(found, indent=1) + "\n")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    reference = np.load(args.runs / "change" / "seed0" / "logits_pd_dev_photo.npz", allow_pickle=True)
    keys = [str(k) for k in reference["ids"]]
    boxes = find_boxes(keys, args.photos, args.out)
    images = [open_photo(photo_file(args.photos, key)) for key in keys]
    crops = [crop_box(image, boxes[key]["box"]) if boxes[key]["box"] else image
             for image, key in zip(images, keys)]
    scores = np.array([boxes[key]["score"] for key in keys], dtype=np.float32)

    for arm in ARMS:
        for seed in SEEDS:
            saved = np.load(args.runs / arm / f"seed{seed}" / "logits_pd_dev_photo.npz", allow_pickle=True)
            assert [str(k) for k in saved["ids"]] == keys, "P2's runs scored different photos"
            model = load_model(args.runs, arm, seed, device)
            whole = logits(model, images, device)
            difference = float(np.median(np.abs(whole - saved["logits"]).max(axis=1)))
            flipped = whole.argmax(1) != saved["logits"].argmax(1)
            best_two = np.sort(saved["logits"], axis=1)[:, -2:]
            margin = best_two[:, 1] - best_two[:, 0]
            assert difference < MAX_MEDIAN_DIFFERENCE and np.all(margin[flipped] < MAX_TIE_MARGIN), (
                f"{arm} seed {seed}: whole photo differs from P2's logits by {difference:.3f}, "
                f"top class flips on {flipped.sum()} photos")
            np.savez(
                args.out / f"{arm}_seed{seed}.npz",
                photo=np.array(keys),
                group=np.array([str(g) for g in saved["groups"]]),
                label=saved["labels"].astype(np.int64),
                whole=whole.astype(np.float32),
                finder_box=logits(model, crops, device).astype(np.float32),
                finder_score=scores,
                classes=np.array(CLASSES),
            )
            print(f"{arm} seed {seed}: median difference from P2's whole-photo logits {difference:.3f}, "
                  f"top class flips on {flipped.sum()} near-tied photos")


if __name__ == "__main__":
    main()
