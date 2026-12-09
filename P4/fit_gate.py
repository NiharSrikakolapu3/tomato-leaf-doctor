"""Fit the triage gate for both classifiers on development photos and run the proposal's checks. Builds the
gate's inputs first when --logits has none, then writes gate.json and results/gate_fit.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
P2_DIR = Path(__file__).resolve().parents[1] / "P2"
if str(P2_DIR) not in sys.path:
    sys.path.append(str(P2_DIR))
from classifier.config import ARMS, SEEDS  # noqa: E402
from gate import (OUTCOMES, TOP_TWO_RULE, average_views, calibration_error, cross_fitted,
                  evaluate, fit_gate, merge_labels, shares, softmax, top_two_share)
from labels import CLASSES
from passages import load_passages
from textmatch import content_stems, jaccard

HERE = Path(__file__).parent
VIEWS = ("finder_box", "whole")
SERVED = "change_ensemble"
RISK_LIMITS = {"referral": 0.50, "question": 0.25, "wrong_advice": 0.05}
CARE_OVERLAP_MIN = 0.5
MAX_MERGES = 2

# P2 scored in bfloat16 on CUDA and the inputs are built in float32, so the logits differ a
# little (median 0.11 to 0.17 on P2's runs), and the top class can flip where P2's two best
# logits were nearly tied. A preprocessing mismatch moves them by far more.
MAX_MEDIAN_DIFFERENCE = 0.2
MAX_TIE_MARGIN = 0.35


def load_seeds(folder):
    seeds = {}
    for arm in ARMS:
        for seed in SEEDS:
            data = np.load(folder / f"{arm}_seed{seed}.npz")
            assert list(data["classes"]) == CLASSES, "class order must match labels.py"
            seeds[(arm, seed)] = {key: data[key] for key in data.files}
    return seeds


def served_runs(seeds):
    """Gate inputs: each seed alone on both views, and each classifier's three seeds together."""
    first = seeds[("change", 0)]
    for data in seeds.values():
        for key in ("photo", "label", "group", "finder_score"):
            assert np.array_equal(data[key], first[key]), f"{key} differs between runs"
    shared = {key: first[key] for key in ("photo", "label", "group", "finder_score")}

    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            views = [seeds[(arm, seed)][v] for v in VIEWS]
            runs[f"{arm}_seed{seed}"] = dict(shared, logits=average_views(views))
        views = [seeds[(arm, seed)][v] for seed in SEEDS for v in VIEWS]
        runs[f"{arm}_ensemble"] = dict(shared, logits=average_views(views))
    return runs


def macro_f1(labels, predictions):
    scores = []
    for c in np.unique(labels):
        tp = ((labels == c) & (predictions == c)).sum()
        fp = ((labels != c) & (predictions == c)).sum()
        fn = ((labels == c) & (predictions != c)).sum()
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def compare_inputs(seeds, runs, ask_allowed, groups):
    """The lab-and-garden classifier through the same gate on each input, means over seeds."""
    def one_view(view):
        return [dict(runs[SERVED], logits=seeds[("change", s)][view]) for s in SEEDS]

    def three_seeds(view):
        # the three networks averaged on one view, to compare views at the served ensemble size
        logits = average_views([seeds[("change", s)][view] for s in SEEDS])
        return [dict(runs[SERVED], logits=logits)]

    options = {
        "finder box, one seed": one_view("finder_box"),
        "whole photo, one seed": one_view("whole"),
        "both views, one seed": [runs[f"change_seed{s}"] for s in SEEDS],
        "finder box, three seeds": three_seeds("finder_box"),
        "whole photo, three seeds": three_seeds("whole"),
        "both views, three seeds (served)": [runs[SERVED]],
    }
    compared = {}
    for name, option in options.items():
        fits = [fit_run(run, ask_allowed, groups) for run in option]
        compared[name] = {"macro_f1": float(np.mean([f["macro_f1"] for f in fits])),
                          "in_sample": mean_shares(fits, "in_sample"),
                          "held_out_4_fold": mean_shares(fits, "held_out_4_fold")}
    return compared


def mean_shares(fits, key):
    return {o: float(np.mean([f[key]["shares"][o] for f in fits])) for o in OUTCOMES}


def top_two_check(run):
    share = top_two_share(softmax(run["logits"]), run["label"])
    return {"change_arm_top_two_share": share, "rule": TOP_TWO_RULE,
            "questions_allowed": share >= TOP_TWO_RULE}


def fit_run(run, ask_allowed, groups=None):
    logits, labels, scores = run["logits"], run["label"], run["finder_score"]
    gate = fit_gate(logits, labels, scores, ask_allowed, groups)
    names, probs = evaluate(gate, logits, labels, scores)
    merged = merge_labels(labels, groups)
    kept = scores >= gate.retake_below

    held_out = cross_fitted(logits, labels, scores, run["group"], ask_allowed=ask_allowed, groups=groups)
    raw = softmax(logits)
    if groups is not None:
        raw = np.stack([raw[:, m].sum(axis=1) for m in groups], axis=1)
    return {
        "gate": gate.to_dict(),
        "accuracy": float((probs.argmax(axis=1) == merged).mean()),
        "macro_f1": macro_f1(merged, probs.argmax(axis=1)),
        "calibration_error_before": calibration_error(raw[kept], merged[kept]),
        "calibration_error_after": calibration_error(probs[kept], merged[kept]),
        "in_sample": shares(names),
        "held_out_4_fold": shares(held_out),
        "per_photo_outcome": list(names),
    }


def risk_test(result):
    in_sample = result["in_sample"]["shares"]
    held_out = result["held_out_4_fold"]["shares"]
    return {"limits": RISK_LIMITS, "run": SERVED,
            "in_sample": {o: in_sample[o] for o in OUTCOMES},
            "held_out": {o: held_out[o] for o in OUTCOMES},
            "passed": all(in_sample[o] < limit for o, limit in RISK_LIMITS.items()),
            "held_out_would_pass": all(held_out[o] < limit for o, limit in RISK_LIMITS.items())}


def confused_pairs(runs):
    """Off-diagonal errors of each single seed, both classifiers, by unordered class pair."""
    counts = {}
    for name, run in runs.items():
        if name.endswith("_ensemble"):
            continue
        predictions = run["logits"].argmax(axis=1)
        for truth, guess in zip(run["label"], predictions):
            if truth != guess:
                pair = tuple(sorted((int(truth), int(guess))))
                counts[pair] = counts.get(pair, 0) + 1
    return sorted(counts.items(), key=lambda item: -item[1])


def care_overlap(passages, a, b):
    stems_a = content_stems(" ".join(passages[CLASSES[a]]["care"]))
    stems_b = content_stems(" ".join(passages[CLASSES[b]]["care"]))
    return jaccard(stems_a, stems_b)


def merge_plan(pairs, passages):
    """Most-confused pairs with overlapping care, up to MAX_MERGES, no class used twice."""
    chosen, used, considered = [], set(), []
    for (a, b), errors in pairs[:10]:
        overlap = care_overlap(passages, a, b)
        considered.append({"pair": [CLASSES[a], CLASSES[b]], "errors": errors, "care_overlap": round(overlap, 3)})
        if overlap >= CARE_OVERLAP_MIN and a not in used and b not in used and len(chosen) < MAX_MERGES:
            chosen.append((a, b))
            used.update((a, b))
    groups = [list(pair) for pair in chosen]
    groups += [[c] for c in range(len(CLASSES)) if c not in used]
    return chosen, groups, considered


def fit_all(runs, ask_allowed, groups=None):
    return {name: fit_run(run, ask_allowed, groups) for name, run in runs.items()}


def print_table(title, fitted):
    print(f"\n{title}")
    print(f"{'run':<19}{'T':>6}{'advise':>8}{'ask':>7}  " + "".join(f"{o:>14}" for o in OUTCOMES))
    for name, r in fitted.items():
        g = r["gate"]
        ask = "off" if g["ask_at"] > 1 else f"{g['ask_at']:.2f}"
        cells = "".join(f"{r['in_sample']['shares'][o]:>14.1%}" for o in OUTCOMES)
        held = "".join(f"{r['held_out_4_fold']['shares'][o]:>14.1%}" for o in OUTCOMES)
        print(f"{name:<19}{g['temperature']:>6.2f}{g['advise_at']:>8.2f}{ask:>7}  {cells}")
        print(f"{'  held out':<40}{held}")


def fit_everything(seeds, show=True):
    """Every decision above for one set of runs. Returns (report, gate_file)."""
    runs = served_runs(seeds)
    top_two = top_two_check(runs[SERVED])
    ask_allowed = top_two["questions_allowed"]

    fitted = fit_all(runs, ask_allowed)
    risk = risk_test(fitted[SERVED])
    if show:
        print_table(f"Questions allowed: {ask_allowed}", fitted)

    report = {
        "photos": int(len(runs[SERVED]["label"])),
        "served": SERVED,
        "views": list(VIEWS),
        "top_two_check": top_two,
        "runs": fitted,
        "risk_test": risk,
    }
    gate_file = {"served": SERVED, "views": list(VIEWS), "questions_allowed": ask_allowed,
                 "merged": [], "runs": {name: r["gate"] for name, r in fitted.items()}}

    if not risk["passed"]:
        passages = load_passages()
        chosen, groups, considered = merge_plan(confused_pairs(runs), passages)
        merged_fit = fit_all(runs, ask_allowed, groups)
        merged_risk = risk_test(merged_fit[SERVED])
        names = [[CLASSES[a], CLASSES[b]] for a, b in chosen]
        if show:
            print_table(f"Fallback, merged {names}", merged_fit)
        report["fallback"] = {"pairs_considered": considered, "merged": names,
                              "runs": merged_fit, "risk_test": merged_risk}
        if chosen:
            gate_file.update(merged=names, runs={n: r["gate"] for n, r in merged_fit.items()})

    groups = gate_file["runs"][SERVED]["groups"]
    report["inputs_compared"] = compare_inputs(seeds, runs, ask_allowed, groups)
    if show:
        print(f"\nLab-and-garden classifier by input ({'merged' if groups else '8 classes'}): in sample, then held out")
        for name, c in report["inputs_compared"].items():
            cells = "  ".join(f"{c[k][o]:>6.1%}" for k in ("in_sample", "held_out_4_fold")
                              for o in ("right_advice", "wrong_advice", "question", "referral"))
            print(f"  {name:<34} F1 {c['macro_f1']:.2f}  {cells}")
        print("\nRisk test (served lab-and-garden classifier, in sample):", json.dumps(risk["in_sample"]), "passed:", risk["passed"])
        if "fallback" in report:
            print("After merging:", json.dumps(report["fallback"]["risk_test"]["in_sample"]),
                  "passed:", report["fallback"]["risk_test"]["passed"])
    return report, gate_file


def find_boxes(keys, photos, out):
    """The finder's best box and score for each photo, cached in out/finder.json."""
    from pipeline import Finder, open_photo, photo_file  # loads the models' code, so only when needed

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


def build_inputs(runs, photos, out):
    """Run the finder and P2's six runs on P2's development photos, and save {arm}_seed{n}.npz."""
    from pipeline import load_model, logits, open_photo, p3_finder, photo_file, pick_device

    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    reference = np.load(runs / "change" / "seed0" / "logits_pd_dev_photo.npz", allow_pickle=True)
    keys = [str(k) for k in reference["ids"]]
    boxes = find_boxes(keys, photos, out)
    images = [open_photo(photo_file(photos, key)) for key in keys]
    crops = [p3_finder.cropWithMargin(image, boxes[key]["box"]) if boxes[key]["box"] else image
             for image, key in zip(images, keys)]
    scores = np.array([boxes[key]["score"] for key in keys], dtype=np.float32)

    for arm in ARMS:
        for seed in SEEDS:
            saved = np.load(runs / arm / f"seed{seed}" / "logits_pd_dev_photo.npz", allow_pickle=True)
            assert [str(k) for k in saved["ids"]] == keys, "P2's runs scored different photos"
            model = load_model(runs, arm, seed, device)
            whole = logits(model, images, device)
            difference = float(np.median(np.abs(whole - saved["logits"]).max(axis=1)))
            flipped = whole.argmax(1) != saved["logits"].argmax(1)
            best_two = np.sort(saved["logits"], axis=1)[:, -2:]
            margin = best_two[:, 1] - best_two[:, 0]
            assert difference < MAX_MEDIAN_DIFFERENCE and np.all(margin[flipped] < MAX_TIE_MARGIN), (
                f"{arm} seed {seed}: whole photo differs from P2's logits by {difference:.3f}, "
                f"top class flips on {flipped.sum()} photos")
            np.savez(
                out / f"{arm}_seed{seed}.npz",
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--runs", type=Path, help="P2's runs, read only when --logits has no inputs yet")
    parser.add_argument("--photos", type=Path, help="P2's PlantDoc download, read only when --logits has no inputs yet")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()

    if not all((args.logits / f"{arm}_seed{seed}.npz").exists() for arm in ARMS for seed in SEEDS):
        if args.runs is None or args.photos is None:
            parser.error(f"{args.logits} has no inputs yet, so --runs and --photos are needed to build them")
        build_inputs(args.runs, args.photos, args.logits)

    report, gate_file = fit_everything(load_seeds(args.logits))
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "gate_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "gate.json").write_text(json.dumps(gate_file, indent=2) + "\n")


if __name__ == "__main__":
    main()
