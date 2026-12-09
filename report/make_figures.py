"""Make the report's figures, and print the report numbers that no other script prints.

Every input is a saved file in this repository, plus the one development photo of Table 3:
  figures/trace_photo.jpg              the photo with the finder box from final/traces.json
  figures/classifier_curves_2rows.png  P2/figures/loss-curves.png, its four panels as two rows of two
  figures/answerer_curves.png          P4/results/qa_train_log.json
  figures/outcomes.png                 final/final_run.json, the 162 held-back photos
It also prints Table 7 (the served gate by true class, from final/final_logits and
P4/gate.json), the 95% Wilson interval for the wrong-advice share, and the other final-run numbers
the report quotes: paired intervals for the change in right and wrong advice, the 22 earlier
development photos on their own, what the merge adds, the class mix against development, why
development and final differ, and the outcomes with a gate fitted on development photos for each
input (whole photo, box, both).

Usage, from the repository root (--photo also redraws figures/trace_photo.jpg, which needs data/plantdoc):
    python report/make_figures.py [--photo "data/plantdoc/TRAIN/TOMATO%20LATE%20BLIGHT%20ON%20LEAF.jpg"]
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "report" / "figures"
sys.path.insert(0, str(ROOT / "P4"))

from gate import Gate, average_views, fit_gate, merge_labels, outcomes  # noqa: E402
from labels import CLASSES  # noqa: E402

INK, INK_2, GRID, AXIS = "#262626", "#595959", "#e7e7e7", "#c2c2c2"
SEGMENTS = [("Right advice", "right_advice", "#257de0"), ("Wrong advice", "wrong_advice", "#e76624"),
            ("Question asked", "question", "#7b5fd6"), ("Referral to clinic", "referral", "#c4c4c4"),
            ("Retake", "retake", "#6b6b6b")]
LABEL_INK = {"referral": INK}  # number color inside each segment, white unless listed
MIN_LABELED = 7.0  # segments at least this many points wide carry their number


def trace_photo(photo):
    """The Table 3 photo with the finder's box drawn in yellow."""
    box = json.loads((ROOT / "final" / "traces.json").read_text())[0]["stage1_finder"]["box"]
    image = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for w in range(5):
        draw.rectangle([box[0] + w, box[1] + w, box[2] - w, box[3] - w], outline=(255, 214, 0))
    image.save(FIGURES / "trace_photo.jpg", quality=90)


def classifier_curves():
    """P2's loss-curve figure has four panels in a row. Put the last two under the first two."""
    image = Image.open(ROOT / "P2" / "figures" / "loss-curves.png").convert("RGB")
    width, height = image.size
    half = width // 2
    stacked = Image.new("RGB", (half, 2 * height), "white")
    stacked.paste(image.crop((0, 0, half, height)), (0, 0))
    stacked.paste(image.crop((half, 0, width, height)), (0, height))
    stacked.save(FIGURES / "classifier_curves_2rows.png")


def answerer_curves():
    history = json.loads((ROOT / "P4" / "results" / "qa_train_log.json").read_text())["history"]
    train = [(r["epoch"], r["loss"]) for r in history if "loss" in r and "eval_loss" not in r]
    valid = [(r["epoch"], r["eval_loss"]) for r in history if "eval_loss" in r]
    fig, ax = plt.subplots(figsize=(4.2, 2.5), dpi=220)
    ax.plot(*zip(*train), color="#2a6fdb", lw=1.5, label="training loss")
    ax.plot(*zip(*valid), "o", color="#e8682a", ms=5, label="validation loss (6 held-out sheets)")
    # the first label sits above and right of its point, clear of the training curve
    for (x, y), offset in zip(valid, [(5, 6), (-8, 7)]):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=offset, fontsize=8)
    ax.set_xlabel("epoch", fontsize=9)
    ax.set_ylabel("loss per answer token", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, max(loss for _, loss in train) * 1.08)
    ax.grid(alpha=0.3, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "answerer_curves.png")
    plt.close(fig)


def outcome_chart(results):
    """One 100% stacked bar per training data mix, both with early blight and Septoria merged."""
    photos = results["change, early blight and Septoria merged"]["photos"]
    systems = [("Trained on lab photos only", results["baseline, early blight and Septoria merged"]["counts"]),
               ("Trained on lab + garden photos (ours)", results["change, early blight and Septoria merged"]["counts"])]
    width_in, height_in = 6.4, 3.4
    plt.rcParams["font.family"] = "Arial"
    fig = plt.figure(figsize=(width_in, height_in), dpi=300)
    left, right = 0.02, 0.955
    ax = fig.add_axes([left, 0.2, right - left, 0.5])
    bar_h = 0.34  # inches
    ys = [float(i) for i in range(len(systems) - 1, -1, -1)]
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, len(systems) - 0.25)
    y_per_in = (len(systems) + 0.2) / (height_in * 0.5)
    x_per_in = 100 / (width_in * (right - left))
    gap, radius = 0.022 * x_per_in, 0.035 * x_per_in  # about 2 px of white between segments, 4 px corners
    for x in (25, 50, 75):
        ax.axvline(x, color=GRID, lw=0.75, zorder=0)
    for (name, counts), y in zip(systems, ys):
        h = bar_h * y_per_in
        ax.text(0, y + h / 2 + 0.07, name, ha="left", va="bottom", fontsize=14, color=INK)
        start = 0.0
        for i, (_, key, color) in enumerate(SEGMENTS):
            value = counts[key] / photos * 100
            x0, w = start + gap / 2, value - gap
            start += value
            if w <= 0:
                continue
            ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={min(radius, w / 2)}",
                                        mutation_aspect=y_per_in / x_per_in, facecolor=color, edgecolor="none", zorder=2))
            if w >= MIN_LABELED:
                ax.text(x0 + w / 2, y, f"{value:.1f}%", ha="center", va="center", fontsize=14 if w >= 12 else 11,
                        color=LABEL_INK.get(key, "#ffffff"), fontweight="bold" if i == 0 else "normal", zorder=3)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)])
    ticks = ax.get_xticklabels()
    ticks[0].set_ha("left")
    ticks[-1].set_ha("right")
    ax.tick_params(axis="x", colors=INK_2, labelsize=14, length=0, pad=6)
    ax.set_xlabel(f"Share of the {photos} held-back photos", fontsize=14, color=INK_2, labelpad=6)
    # Legend in segment order, two rows, so it reads left to right.
    for r, row in enumerate([SEGMENTS[:3], SEGMENTS[3:]]):
        x, y = 0.02, 0.93 - r * 0.085
        for label, _, color in row:
            fig.patches.append(FancyBboxPatch((x, y - 0.02), 0.028, 0.04, boxstyle="round,pad=0,rounding_size=0.004",
                                              transform=fig.transFigure, facecolor=color, edgecolor="none"))
            text = fig.text(x + 0.04, y, label, fontsize=14, color=INK_2, va="center", ha="left")
            fig.canvas.draw()
            x = text.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.05
    path = FIGURES / "outcomes.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    Image.open(path).convert("RGB").save(path)


def two_places(x):
    """x to 2 decimals, halves rounded up as in the report (10/16 = 0.625 prints as 0.63)"""
    return f"{math.floor(x * 100 + 0.5 + 1e-9) / 100:.2f}"


def per_class_table():
    """Table 7: the served gate on the 162 held-back photos, by true class."""
    logits_dir = ROOT / "final" / "final_logits"
    runs = {seed: np.load(logits_dir / f"change_seed{seed}.npz", allow_pickle=True) for seed in (0, 1, 2)}
    earlier = set((ROOT / "final" / "earlier_dev_photos.txt").read_text().split())
    keep = np.array([str(key) not in earlier for key in runs[0]["photo"]])
    gate = Gate(**json.loads((ROOT / "P4" / "gate.json").read_text())["runs"]["change_ensemble"])
    logits = average_views([runs[s][view] for s in runs for view in ("whole", "finder_box")])[keep]
    labels = merge_labels(runs[0]["label"][keep], gate.groups)
    routes, first, second, probs = gate.route(logits, runs[0]["finder_score"][keep])
    outcome = np.asarray(outcomes(routes, first, second, labels))
    predicted = probs.argmax(axis=1)
    print(f"Table 7, {keep.sum()} photos")
    print(f"{'true class':34s} photos right wrong question referral retake recall   F1")
    f1s = []
    for group, members in enumerate(gate.groups):
        truth = labels == group
        tp = int(np.sum(truth & (predicted == group)))
        fp = int(np.sum(~truth & (predicted == group)))
        fn = int(np.sum(truth & (predicted != group)))
        f1 = 2 * tp / (2 * tp + fp + fn)
        f1s.append(f1)
        counts = [int(np.sum(truth & (outcome == name))) for name in
                  ("right_advice", "wrong_advice", "question", "referral", "retake")]
        name = " or ".join(CLASSES[m] for m in members)
        print(f"{name:34s} {truth.sum():6d} " + " ".join(f"{c:5d}" for c in counts)
              + f"  {two_places(tp / truth.sum())}  {two_places(f1)}")
    print(f"macro-F1 {np.mean(f1s):.3f}")
    return int(np.sum(outcome == "wrong_advice")), int(keep.sum())


def final_run_numbers(final_run):
    """The report's other numbers about the final run, from final/final_run.json and the saved logits."""
    unseen, everything = final_run["results"]["unseen_162"], final_run["results"]["all_184"]
    served, baseline = "change, early blight and Septoria merged", "baseline, early blight and Septoria merged"

    # change in right and wrong advice, lab and garden minus baseline, photos resampled 2,000 times
    ours = np.array(unseen[served]["per_photo_outcome"])
    theirs = np.array(unseen[baseline]["per_photo_outcome"])
    rng = np.random.default_rng(0)
    picks = [rng.integers(0, len(ours), len(ours)) for _ in range(2000)]
    for outcome in ("right_advice", "wrong_advice"):
        gain = (ours == outcome).mean() - (theirs == outcome).mean()
        resampled = [(ours[i] == outcome).mean() - (theirs[i] == outcome).mean() for i in picks]
        low, high = np.percentile(resampled, [2.5, 97.5])
        print(f"{outcome} change {gain:+.1%}, 95% interval {low:+.1%} to {high:+.1%}")

    # the 22 final photos that earlier P4 versions were developed on, on their own
    earlier = set((ROOT / "final" / "earlier_dev_photos.txt").read_text().split())
    left_out = [o for key, o in zip(final_run["photo_keys"], everything[served]["per_photo_outcome"]) if key in earlier]
    print(f"the {len(left_out)} earlier development photos:", dict(sorted(Counter(left_out).items())))

    # photos that get right advice only once early blight and Septoria are merged
    eight = np.array(unseen["change, 8 classes"]["per_photo_outcome"])
    gained = np.flatnonzero((ours == "right_advice") & (eight != "right_advice"))
    logits_dir = ROOT / "final" / "final_logits"
    runs = [np.load(logits_dir / f"change_seed{seed}.npz", allow_pickle=True) for seed in (0, 1, 2)]
    keep = np.array([str(key) not in earlier for key in runs[0]["photo"]])
    top = average_views([r[view] for r in runs for view in ("whole", "finder_box")])[keep].argmax(axis=1)
    labels = runs[0]["label"][keep]
    pair = {CLASSES.index("early_blight"), CLASSES.index("septoria_leaf_spot")}
    swaps = sum(1 for i in gained if {int(labels[i]), int(top[i])} == pair)
    print(f"right advice only after merging: {len(gained)} photos, {swaps} of them early blight and Septoria mix-ups")

    # class mix of the final photos against the development photos
    dev = np.load(ROOT / "P4" / "dev_logits" / "change_seed0.npz")["label"]
    gap = max(abs(np.mean(dev == c) - np.mean(labels == c)) for c in range(len(CLASSES)))
    print(f"largest difference in a class's share, development against final: {gap:.1%}")


def gate_per_input():
    """Outcomes on the 162 held-back photos with a gate fitted on development photos for each input.
    Computed after the final run from saved logits, and no served setting depends on it."""
    groups = json.loads((ROOT / "P4" / "gate.json").read_text())["runs"]["change_ensemble"]["groups"]
    earlier = set((ROOT / "final" / "earlier_dev_photos.txt").read_text().split())
    inputs = {"whole photo": ("whole",), "finder box": ("finder_box",), "both views": ("whole", "finder_box")}
    for arm in ("baseline", "change"):
        dev = [np.load(ROOT / "P4" / "dev_logits" / f"{arm}_seed{s}.npz", allow_pickle=True) for s in (0, 1, 2)]
        final = [np.load(ROOT / "final" / "final_logits" / f"{arm}_seed{s}.npz", allow_pickle=True) for s in (0, 1, 2)]
        keep = np.array([str(key) not in earlier for key in final[0]["photo"]])
        for name, views in inputs.items():
            dev_logits = average_views([run[view] for run in dev for view in views])
            gate = fit_gate(dev_logits, dev[0]["label"], dev[0]["finder_score"], groups=groups)
            final_logits = average_views([run[view] for run in final for view in views])[keep]
            routes, first, second, _ = gate.route(final_logits, final[0]["finder_score"][keep])
            counts = Counter(outcomes(routes, first, second, merge_labels(final[0]["label"][keep], groups)))
            shares = ", ".join(f"{k} {counts[k] / keep.sum():.1%}" for k in ("right_advice", "wrong_advice", "question", "referral"))
            print(f"gate fitted per input, {arm}, {name}: {shares}")


def served_outcomes(folder, arm, gate):
    """The served gate's outcomes, merged labels and probabilities on the photos in one logits folder."""
    runs = [np.load(ROOT / folder / f"{arm}_seed{s}.npz", allow_pickle=True) for s in (0, 1, 2)]
    keys = np.array([str(key) for key in runs[0]["photo"]])
    earlier = set((ROOT / "final" / "earlier_dev_photos.txt").read_text().split())
    keep = np.array([key not in earlier for key in keys])
    logits = average_views([run[view] for run in runs for view in ("whole", "finder_box")])[keep]
    labels = merge_labels(runs[0]["label"][keep], gate.groups)
    routes, first, second, probs = gate.route(logits, runs[0]["finder_score"][keep])
    return np.asarray(outcomes(routes, first, second, labels)), labels, probs, keys[keep]


def development_against_final():
    """Why the served gate gives more right advice on the final photos than on development photos."""
    gates = json.loads((ROOT / "P4" / "gate.json").read_text())["runs"]
    for arm in ("baseline", "change"):
        gate = Gate(**gates[f"{arm}_ensemble"])
        for name, folder in (("development", "P4/dev_logits"), ("final", "final/final_logits")):
            outcome, labels, probs, keys = served_outcomes(folder, arm, gate)
            right = outcome == "right_advice"
            print(f"{arm}, {name}: right advice {right.mean():.1%}, top class right {np.mean(probs.argmax(axis=1) == labels):.1%},"
                  f" mean top probability {probs.max(axis=1).mean():.2f}")
            if arm == "change":
                per_class = ", ".join(f"{'+'.join(CLASSES[m] for m in members)} {right[labels == g].mean():.0%}"
                                      for g, members in enumerate(gate.groups))
                print(f"  right advice by class: {per_class}")
            if arm == "change" and name == "final":
                official_test = np.array([key.startswith("TEST/") for key in keys])
                print(f"  right advice on official test photos {right[official_test].mean():.1%},"
                      f" on photos from training groups {right[~official_test].mean():.1%}")


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a share."""
    share = successes / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", type=Path, help="the Table 3 development photo, to redraw its figure (needs PlantDoc)")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    if args.photo:
        trace_photo(args.photo)
    classifier_curves()
    answerer_curves()
    final_run = json.loads((ROOT / "final" / "final_run.json").read_text())
    outcome_chart(final_run["results"]["unseen_162"])
    wrong, photos = per_class_table()
    low, high = wilson(wrong, photos)
    print(f"wrong advice {wrong} of {photos}, 95% Wilson interval {low:.1%} to {high:.1%}")
    final_run_numbers(final_run)
    development_against_final()
    gate_per_input()
    for right in (41, 39):
        low, high = wilson(right, 48)
        print(f"answerer {right} of 48 right, 95% Wilson interval {low:.1%} to {high:.1%}")
    print(f"saved the figures in {FIGURES}")


if __name__ == "__main__":
    main()
