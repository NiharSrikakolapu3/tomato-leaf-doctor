"""The one-time final run: P2's final photos through the frozen system.

Nothing here is fitted. The finder, P2's six classifier runs and every gate setting are the
ones fitted on development photos: the served gate (early blight and Septoria merged) from
P4/gate.json, and the 8-class gates from P4/results/gate_fit.json.

Photos: P2's final partition (P2/splits/pd-split.csv), without the photos whose labeled boxes
disagree, as on development photos. That is 184 photos. 22 of them were development photos
for earlier P4 versions (earlier_dev_photos.txt), so the headline numbers leave them out and
use the other 162. Numbers on all 184 are saved too.

The proposal's decision rule: the change arm wins if its macro-F1 gain over the baseline, paired
by seed and averaged over seeds, has a 95% interval above zero (photos resampled), its wrong
advice stays under 5%, and its right advice is at least the baseline's. Classes are merged as
fixed before the freeze. The deciding input is the served one, both views of each seed.

Writes:
    LOGITS/{arm}_seed{n}.npz and LOGITS/finder.json   the gate's inputs, as p2_logits.py writes them
    final_run.json                                   outcomes, risk test and per-photo routes

Usage:
    python final_run.py --runs P2_RUNS --photos PHOTOS --logits LOGITS
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P4 = HERE / "P4"
sys.path.insert(0, str(P4))
from finder import pick_device
from fit_gate import RISK_LIMITS, macro_f1
from gate import OUTCOMES, Gate, average_views, evaluate, merge_labels, shares
from labels import CLASSES
from p2_classifier import ARMS, P2_TO_P4, SEEDS, crop_box, load_model, logits, photo_file
from p2_logits import find_boxes
from pipeline import open_photo

SPLIT = HERE / "P2" / "splits" / "pd-split.csv"
EARLIER_DEV = HERE / "earlier_dev_photos.txt"
VIEWS = ("finder_box", "whole")
RESAMPLES = 2000


def final_photos():
    """P2's scored final photos, as keys "TRAIN/<file name>" and class indices."""
    split = pd.read_csv(SPLIT)
    final = split[(split["split"] == "final") & ~split["mixed"]]
    keys = list(final["official"] + "/" + final["filename"])
    labels = np.array([CLASSES.index(P2_TO_P4[name]) for name in final["class_name"]])
    return keys, labels


def export_logits(keys, labels, runs, photos, out):
    """Score every final photo with all six runs, on the whole photo and the finder's box."""
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    boxes = find_boxes(keys, photos, out)
    images = [open_photo(photo_file(photos, key)) for key in keys]
    crops = [crop_box(image, boxes[key]["box"]) if boxes[key]["box"] else image
             for image, key in zip(images, keys)]
    scores = np.array([boxes[key]["score"] for key in keys], dtype=np.float32)

    for arm in ARMS:
        for seed in SEEDS:
            model = load_model(runs, arm, seed, device)
            np.savez(
                out / f"{arm}_seed{seed}.npz",
                photo=np.array(keys),
                group=np.array(keys),
                label=labels,
                whole=logits(model, images, device).astype(np.float32),
                finder_box=logits(model, crops, device).astype(np.float32),
                finder_score=scores,
                classes=np.array(CLASSES),
            )
            print(f"{arm} seed {seed} scored", flush=True)


def load_runs(folder):
    return {(arm, seed): dict(np.load(folder / f"{arm}_seed{seed}.npz"))
            for arm in ARMS for seed in SEEDS}


def score(gate, logits_, labels, finder_scores):
    """Outcome shares and classifier scores for one frozen gate on one set of photos."""
    names, probs = evaluate(gate, logits_, labels, finder_scores)
    merged = merge_labels(labels, gate.groups)
    result = shares(names)
    result["accuracy"] = float((probs.argmax(axis=1) == merged).mean())
    result["macro_f1"] = macro_f1(merged, probs.argmax(axis=1))
    result["per_photo_outcome"] = list(names)
    return result


def merged_predictions(logits_, groups):
    probs = np.exp(logits_ - logits_.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return np.stack([probs[:, members].sum(axis=1) for members in groups], axis=1).argmax(axis=1)


def f1_gain(runs, labels, groups, views, rows):
    """Change minus baseline macro-F1 on merged classes, paired by seed, averaged over seeds."""
    gains = []
    for seed in SEEDS:
        f1 = {}
        for arm in ARMS:
            seed_logits = average_views([runs[(arm, seed)][v] for v in views])
            f1[arm] = macro_f1(labels[rows], merged_predictions(seed_logits, groups)[rows])
        gains.append(f1["change"] - f1["baseline"])
    return float(np.mean(gains))


def decision_test(runs, labels, groups, chosen, results):
    merged = merge_labels(labels, groups)
    photos = np.flatnonzero(chosen)
    rng = np.random.default_rng(0)
    by_input = {}
    for name, views in (("both views (served)", VIEWS), ("whole photo", ("whole",)), ("finder box", ("finder_box",))):
        gain = f1_gain(runs, merged, groups, views, photos)
        resampled = [f1_gain(runs, merged, groups, views, rng.choice(photos, len(photos)))
                     for _ in range(RESAMPLES)]
        low, high = np.percentile(resampled, [2.5, 97.5])
        by_input[name] = {"macro_f1_gain": gain, "interval_95": [float(low), float(high)]}
    change = results["change, early blight and Septoria merged"]["shares"]
    baseline = results["baseline, early blight and Septoria merged"]["shares"]
    served = by_input["both views (served)"]
    checks = {"gain_interval_above_zero": served["interval_95"][0] > 0,
              "change_wrong_advice_under_5_percent": change["wrong_advice"] < 0.05,
              "change_right_advice_at_least_baseline": change["right_advice"] >= baseline["right_advice"]}
    return {"by_input": by_input, "checks": checks, "change_wins": all(checks.values())}


def risk_test(result):
    return {o: result["shares"][o] < limit for o, limit in RISK_LIMITS.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--logits", type=Path, required=True)
    args = parser.parse_args()

    keys, labels = final_photos()
    if not (args.logits / "change_seed0.npz").exists():
        export_logits(keys, labels, args.runs, args.photos, args.logits)
    runs = load_runs(args.logits)
    assert list(runs[("change", 0)]["photo"]) == keys, "the saved logits are for other photos"

    earlier = set(EARLIER_DEV.read_text().split())
    unseen = np.array([key not in earlier for key in keys])
    photo_sets = {"unseen_162": unseen, "all_184": np.ones(len(keys), dtype=bool)}
    assert unseen.sum() == 162, unseen.sum()

    served = json.loads((P4 / "gate.json").read_text())["runs"]
    eight = json.loads((P4 / "results" / "gate_fit.json").read_text())["runs"]
    gates = {}
    for arm in ARMS:
        gates[f"{arm}, 8 classes"] = Gate(**eight[f"{arm}_ensemble"]["gate"])
        gates[f"{arm}, early blight and Septoria merged"] = Gate(**served[f"{arm}_ensemble"])
    finder_scores = runs[("change", 0)]["finder_score"]

    report = {"photos": {name: int(chosen.sum()) for name, chosen in photo_sets.items()},
              "served": "change, early blight and Septoria merged", "results": {}}
    for set_name, chosen in photo_sets.items():
        report["results"][set_name] = {}
        for gate_name, gate in gates.items():
            arm = gate_name.split(",")[0]
            ensemble = average_views([runs[(arm, s)][v] for s in SEEDS for v in VIEWS])
            result = score(gate, ensemble[chosen], labels[chosen], finder_scores[chosen])
            # One trained copy on the whole photo, as P2 reports macro-F1, averaged over seeds.
            result["one_copy_whole_photo_macro_f1"] = float(np.mean(
                [macro_f1(labels[chosen], runs[(arm, s)]["whole"][chosen].argmax(1)) for s in SEEDS]))
            report["results"][set_name][gate_name] = result
        served_result = report["results"][set_name][report["served"]]
        report["results"][set_name]["risk_test"] = {"limits": RISK_LIMITS, "under_limit": risk_test(served_result),
                                                    "passed": all(risk_test(served_result).values())}
        groups = gates[report["served"]].groups
        report["results"][set_name]["decision"] = decision_test(runs, labels, groups, chosen,
                                                                report["results"][set_name])

    report["photo_keys"] = keys
    (HERE / "final_run.json").write_text(json.dumps(report, indent=1) + "\n")

    for set_name in photo_sets:
        print(f"\n{set_name}")
        for gate_name in gates:
            r = report["results"][set_name][gate_name]
            cells = "  ".join(f"{o} {r['shares'][o]:.1%}" for o in OUTCOMES)
            print(f"  {gate_name:<44} F1 one copy {r['one_copy_whole_photo_macro_f1']:.2f}  {cells}")
        print("  risk test passed:", report["results"][set_name]["risk_test"]["passed"])
        decision = report["results"][set_name]["decision"]
        for name, d in decision["by_input"].items():
            print(f"  F1 gain, {name}: {d['macro_f1_gain']:+.3f} (95% {d['interval_95'][0]:+.3f} to {d['interval_95'][1]:+.3f})")
        print("  change wins:", decision["change_wins"], decision["checks"])


if __name__ == "__main__":
    main()
