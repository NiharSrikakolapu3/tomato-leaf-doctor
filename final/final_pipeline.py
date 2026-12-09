# whole system: P3 finder -> P2 classifier -> P4 gate, advice, answerer
# run from leaf_doctor_colab.ipynb (section 6), which calls the functions below
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FINAL = Path(__file__).resolve().parent
ROOT = FINAL.parent
for folder in (ROOT / "P4", ROOT / "P2"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

# P4 modules (P4 also has a finder.py, so P3's is loaded by path below)
from finder import FINDER_MIN_SCORE, FINDER_PROMPTS, pick_device  # noqa: E402
from fit_gate import RISK_LIMITS, macro_f1  # noqa: E402
from gate import OUTCOMES, Gate, average_views, evaluate, merge_labels, shares  # noqa: E402
from labels import CLASSES  # noqa: E402
from p2_classifier import ARMS, P2_TO_P4, SEEDS, crop_box, load_model, logits, photo_file  # noqa: E402
from p2_logits import find_boxes  # noqa: E402
from pipeline import LeafDoctor, open_photo, top_classes  # noqa: E402

SPLIT = ROOT / "P2" / "splits" / "pd-split.csv"
EARLIER_DEV = FINAL / "earlier_dev_photos.txt"   # final photos that earlier P4 versions were tuned on
SERVED = "change, early blight and Septoria merged"
VIEWS = ("finder_box", "whole")
RESAMPLES = 2000


# SYSTEM

class P3LeafFinder:
    """P3's finder w/ P4's prompts + 0.10 floor, since the gate's retake cutoff was fit on those"""

    def __init__(self, device: str):
        spec = importlib.util.spec_from_file_location("p3_finder", ROOT / "P3" / "finder.py")
        p3_finder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p3_finder)
        # P3 uses fp16 on cuda but the gate was fit on fp32 scores, so load fp32 then move
        self.finder = p3_finder.LeafFinder("cpu", prompts=FINDER_PROMPTS)
        self.finder.dev = torch.device(device)
        self.finder.mod = self.finder.mod.to(self.finder.dev)

    def __call__(self, image) -> tuple[list[float] | None, float]:
        found = self.finder.detect([image], topK=1)[0]
        score = float(found["scores"][0])
        if score <= FINDER_MIN_SCORE:
            return None, 0.0
        box = [round(float(v), 1) for v in found["boxes"][0]]
        return box, round(score, 4)


class FinalLeafDoctor(LeafDoctor):
    """P4's LeafDoctor with P3's finder as stage 1"""

    def __init__(self, runs: Path, run: str = "change_ensemble", device: str | None = None):
        device = device or pick_device()
        super().__init__(runs, run, device, finder=P3LeafFinder(device))
        self.run = run


# TRACES

def scored_photos(split: str) -> tuple[list[str], list[str]]:
    """P2's single-label photos in one partition -> keys 'TRAIN/<file>', P4 class names"""
    frame = pd.read_csv(SPLIT)
    frame = frame[(frame["split"] == split) & ~frame["mixed"]]
    return list(frame["official"] + "/" + frame["filename"]), [P2_TO_P4[c] for c in frame["class_name"]]


def trace_dev(doctor: FinalLeafDoctor, photos: Path, out: Path) -> dict:
    """the 110 dev photos the gate was fit on, checked against P4's pipeline routes"""
    p4_routes = {t["photo"]: t["route"] for t in
                 json.loads((ROOT / "P4" / "results" / "dev_traces.json").read_text())["traces"]}
    traces = []
    for key, truth in zip(*scored_photos("dev")):
        trace = doctor.diagnose(open_photo(photo_file(photos, key)))
        trace.update(photo=key, true_class=truth, p4_pipeline_route=p4_routes[key])
        traces.append(trace)
        print(f"{key}: {trace['route']} (true {truth})", flush=True)
    routes = [t["route"] for t in traces]
    summary = {"run": doctor.run, "photos": len(traces),
               "routes": {r: routes.count(r) for r in ("retake", "advise", "ask", "refer")},
               "same_route_as_p4_pipeline": sum(t["route"] == t["p4_pipeline_route"] for t in traces)}
    print(json.dumps(summary, indent=2))
    out.write_text(json.dumps({"summary": summary, "traces": traces}, indent=1, ensure_ascii=False) + "\n")
    return summary


def trace_photo(doctor: FinalLeafDoctor, path: Path, question: str | None = None) -> dict:
    """one photo of your own, plus an optional question if it gets advised"""
    trace = doctor.diagnose(open_photo(path, apply_exif=True))
    trace["photo"] = path.name
    print(f"{path.name}: {trace['route']}, top classes {top_classes(trace)}")
    if not question:
        return trace
    advice = trace["stage4_advice"]
    if advice["route"] != "advise":
        print("  (questions are answered after a diagnosis, this photo was not advised)")
        return trace
    reply = doctor.answer(question, advice["class"])
    trace["question"] = {"asked": question, **reply}
    for part in reply["by_class"]:
        text = " ".join(p["shown"] for p in part["parts"]) if part["answered"] else reply["message"]
        print(f"  {part['name']}: {text}")
    return trace


# FINAL RUN
# one-time run of P2's final photos through the frozen system; nothing here is fit.
# the change arm wins if its merged-class macro-F1 gain (paired by seed) has a 95% CI above 0,
# its wrong advice is < 5%, and its right advice is >= the baseline's

def export_logits(keys: list[str], labels: np.ndarray, runs: Path, photos: Path, out: Path) -> None:
    """all six runs on the whole photo + P4 finder's box, saved like P4/p2_logits.py"""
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
            np.savez(out / f"{arm}_seed{seed}.npz", photo=np.array(keys), group=np.array(keys), label=labels,
                     whole=logits(model, images, device).astype(np.float32),
                     finder_box=logits(model, crops, device).astype(np.float32),
                     finder_score=scores, classes=np.array(CLASSES))
            print(f"{arm} seed {seed} scored", flush=True)


def score(gate: Gate, logits_: np.ndarray, labels: np.ndarray, finder_scores: np.ndarray) -> dict:
    names, probs = evaluate(gate, logits_, labels, finder_scores)
    merged = merge_labels(labels, gate.groups)
    result = shares(names)
    result["accuracy"] = float((probs.argmax(axis=1) == merged).mean())
    result["macro_f1"] = macro_f1(merged, probs.argmax(axis=1))
    result["per_photo_outcome"] = list(names)
    return result


def merged_predictions(logits_: np.ndarray, groups) -> np.ndarray:
    probs = np.exp(logits_ - logits_.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return np.stack([probs[:, members].sum(axis=1) for members in groups], axis=1).argmax(axis=1)


def f1_gain(runs: dict, labels: np.ndarray, groups, views, rows: np.ndarray) -> float:
    """change - baseline macro-F1 on merged classes, paired by seed, averaged over seeds"""
    gains = []
    for seed in SEEDS:
        f1 = {arm: macro_f1(labels[rows], merged_predictions(
            average_views([runs[(arm, seed)][v] for v in views]), groups)[rows]) for arm in ARMS}
        gains.append(f1["change"] - f1["baseline"])
    return float(np.mean(gains))


def decision_test(runs: dict, labels: np.ndarray, groups, chosen: np.ndarray, results: dict) -> dict:
    merged = merge_labels(labels, groups)
    photos = np.flatnonzero(chosen)
    rng = np.random.default_rng(0)
    by_input = {}
    for name, views in (("both views (served)", VIEWS), ("whole photo", ("whole",)), ("finder box", ("finder_box",))):
        gain = f1_gain(runs, merged, groups, views, photos)
        resampled = [f1_gain(runs, merged, groups, views, rng.choice(photos, len(photos))) for _ in range(RESAMPLES)]
        low, high = np.percentile(resampled, [2.5, 97.5])
        by_input[name] = {"macro_f1_gain": gain, "interval_95": [float(low), float(high)]}
    change = results[SERVED]["shares"]
    baseline = results["baseline, early blight and Septoria merged"]["shares"]
    checks = {"gain_interval_above_zero": by_input["both views (served)"]["interval_95"][0] > 0,
              "change_wrong_advice_under_5_percent": change["wrong_advice"] < 0.05,
              "change_right_advice_at_least_baseline": change["right_advice"] >= baseline["right_advice"]}
    return {"by_input": by_input, "checks": checks, "change_wins": all(checks.values())}


def final_run(runs_dir: Path, photos: Path, logits_dir: Path, out: Path) -> dict:
    """score the final photos (or reuse saved logits in logits_dir) and write the report to out"""
    keys, names = scored_photos("final")
    labels = np.array([CLASSES.index(n) for n in names])
    if not (logits_dir / "change_seed0.npz").exists():
        export_logits(keys, labels, runs_dir, photos, logits_dir)
    runs = {(arm, seed): dict(np.load(logits_dir / f"{arm}_seed{seed}.npz")) for arm in ARMS for seed in SEEDS}
    assert list(runs[("change", 0)]["photo"]) == keys, "the saved logits are for other photos"

    earlier = set(EARLIER_DEV.read_text().split())
    unseen = np.array([key not in earlier for key in keys])
    assert unseen.sum() == 162, unseen.sum()
    photo_sets = {"unseen_162": unseen, "all_184": np.ones(len(keys), dtype=bool)}

    served = json.loads((ROOT / "P4" / "gate.json").read_text())["runs"]
    eight = json.loads((ROOT / "P4" / "results" / "gate_fit.json").read_text())["runs"]
    gates = {}
    for arm in ARMS:
        gates[f"{arm}, 8 classes"] = Gate(**eight[f"{arm}_ensemble"]["gate"])
        gates[f"{arm}, early blight and Septoria merged"] = Gate(**served[f"{arm}_ensemble"])
    finder_scores = runs[("change", 0)]["finder_score"]

    report = {"photos": {name: int(chosen.sum()) for name, chosen in photo_sets.items()},
              "served": SERVED, "results": {}}
    for set_name, chosen in photo_sets.items():
        results = report["results"][set_name] = {}
        for gate_name, gate in gates.items():
            arm = gate_name.split(",")[0]
            ensemble = average_views([runs[(arm, s)][v] for s in SEEDS for v in VIEWS])
            result = score(gate, ensemble[chosen], labels[chosen], finder_scores[chosen])
            # one trained copy on the whole photo, as P2 reports macro-F1, averaged over seeds
            result["one_copy_whole_photo_macro_f1"] = float(np.mean(
                [macro_f1(labels[chosen], runs[(arm, s)]["whole"][chosen].argmax(1)) for s in SEEDS]))
            results[gate_name] = result
        under = {o: results[SERVED]["shares"][o] < limit for o, limit in RISK_LIMITS.items()}
        results["risk_test"] = {"limits": RISK_LIMITS, "under_limit": under, "passed": all(under.values())}
        results["decision"] = decision_test(runs, labels, gates[SERVED].groups, chosen, results)
    report["photo_keys"] = keys
    out.write_text(json.dumps(report, indent=1) + "\n")

    for set_name in photo_sets:
        results = report["results"][set_name]
        print(f"\n{set_name}")
        for gate_name in gates:
            r = results[gate_name]
            cells = "  ".join(f"{o} {r['shares'][o]:.1%}" for o in OUTCOMES)
            print(f"  {gate_name:<44} F1 one copy {r['one_copy_whole_photo_macro_f1']:.2f}  {cells}")
        print("  risk test passed:", results["risk_test"]["passed"])
        for name, d in results["decision"]["by_input"].items():
            print(f"  F1 gain, {name}: {d['macro_f1_gain']:+.3f} (95% {d['interval_95'][0]:+.3f} to {d['interval_95'][1]:+.3f})")
        print("  change wins:", results["decision"]["change_wins"], results["decision"]["checks"])
    return report
