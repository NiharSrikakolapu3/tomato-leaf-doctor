"""Make the report's figures, and print the report numbers that no other script prints.

Every input is a saved file in this repository, plus the one development photo of Table 3:
  figures/trace_photo.jpg              the photo with the finder box from final/traces.json
  figures/classifier_curves_2rows.png  P2/figures/loss-curves.png, its four panels as two rows of two
  figures/answerer_curves.png          P4/results/qa_train_log.json
  figures/outcomes.png                 final/final_run.json, the 162 held-back photos
It also prints Table 6 (the served system by true class, from final/final_logits and
P4/gate.json) and the 95% Wilson interval for the wrong-advice share.

Usage, from the repository root:
    python report/make_figures.py --photo "data/plantdoc/TRAIN/TOMATO%20LATE%20BLIGHT%20ON%20LEAF.jpg"
"""
import argparse
import json
import math
import sys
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

from gate import Gate, average_views, merge_labels, outcomes  # noqa: E402
from labels import CLASSES  # noqa: E402

INK, INK_2, GRID, AXIS = "#262626", "#595959", "#e7e7e7", "#c2c2c2"
SEGMENTS = [("Right advice", "right_advice", "#257de0"), ("Wrong advice", "wrong_advice", "#e76624"),
            ("Question asked", "question", "#5e5e5e"), ("Sent to clinic", "referral", "#c4c4c4"),
            ("Retake", "retake", "#8a8a8a")]
LABELED = {0: "#ffffff", 3: INK}  # right advice and clinic segments carry their numbers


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
    ax.plot(*zip(*valid), "o-", color="#e8682a", lw=1.5, ms=5, label="validation loss (6 held-out sheets)")
    for x, y in valid:
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(-8, 7), fontsize=8)
    ax.set_xlabel("epoch", fontsize=9)
    ax.set_ylabel("loss per answer token", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0, max(loss for _, loss in train) * 1.08)
    ax.grid(alpha=0.3, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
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
            if i in LABELED:
                ax.text(x0 + w / 2, y, f"{value:.1f}%", ha="center", va="center", fontsize=14,
                        color=LABELED[i], fontweight="bold" if i == 0 else "normal", zorder=3)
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


def per_class_table():
    """Table 6: the served system on the 162 held-back photos, by true class."""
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
    print(f"Table 6, {keep.sum()} photos")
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
        print(f"{name:34s} {truth.sum():6d} " + " ".join(f"{c:5d}" for c in counts) + f"  {tp / truth.sum():.2f}  {f1:.2f}")
    print(f"macro-F1 {np.mean(f1s):.3f}")
    return int(np.sum(outcome == "wrong_advice")), int(keep.sum())


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a share."""
    share = successes / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--photo", type=Path, required=True, help="the Table 3 development photo")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    trace_photo(args.photo)
    classifier_curves()
    answerer_curves()
    outcome_chart(json.loads((ROOT / "final" / "final_run.json").read_text())["results"]["unseen_162"])
    wrong, photos = per_class_table()
    low, high = wilson(wrong, photos)
    print(f"wrong advice {wrong} of {photos}, 95% Wilson interval {low:.1%} to {high:.1%}")
    print(f"saved the figures in {FIGURES}")


if __name__ == "__main__":
    main()
