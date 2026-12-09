"""Redraw P2's figures from the six trained runs and print the development macro-F1 table.

Writes, in figures/:
    loss_curves.png                    training loss and development macro-F1, both arms, 3 seeds
    confusion_{arm}_{evalset}.png      development confusion matrices, seeds 0-2 pooled
samples.png and samples_plantdoc.png show training photos and need the datasets. The *_lab
figures belong to the earlier lab-only pilot (see the README).

Usage, from P2/ (P2's six runs restored as in the root README):
    python make_figures.py --runs ../WORK/P2/runs
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from classifier.diagnostics import EVAL_TITLES, EVALSETS, compare_arms, plot_confusion, plot_curves  # noqa: E402
from classifier.train import load_run  # noqa: E402

ARMS = ("baseline", "change")
SEEDS = (0, 1, 2)
DPI = 130


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True, help="folder holding {arm}/seed{n}/")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    runs = {arm: {seed: load_run(args.runs / arm / f"seed{seed}") for seed in SEEDS} for arm in ARMS}
    head_steps = runs["change"][0]["metrics"]["config"]["head_steps"]

    fig = plot_curves(runs, head_steps)
    fig.savefig(args.out / "loss_curves.png", dpi=DPI)

    for arm in ARMS:
        for evalset in EVALSETS:
            labels = np.concatenate([runs[arm][seed]["labels"][evalset] for seed in SEEDS])
            logits = np.concatenate([runs[arm][seed]["logits"][evalset] for seed in SEEDS])
            title = f"{arm} arm: {EVAL_TITLES[evalset]}\nseeds 0-2 pooled, row-normalized"
            fig, _ = plot_confusion(labels, logits, title=title)
            fig.savefig(args.out / f"confusion_{arm}_{evalset}.png", dpi=DPI)

    # The development macro-F1 table in the README: mean over seeds, paired 95% interval.
    for evalset in EVALSETS:
        print(EVAL_TITLES[evalset])
        print(compare_arms(runs, evalset).to_string())
        print()
    print(f"saved the figures in {args.out}")


if __name__ == "__main__":
    main()
