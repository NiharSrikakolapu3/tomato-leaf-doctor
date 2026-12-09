from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASS_NAMES, FIG_DIR, NUM_CLASSES

# plot colors
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

EVALSETS = ("pv_dev", "pd_dev_crop", "pd_dev_photo")
EVAL_TITLES = {
    "pv_dev": "LAB DEV PHOTOS (PLANTVILLAGE)",
    "pd_dev_crop": "GARDEN DEV CROPS (PLANTDOC BOXES)",
    "pd_dev_photo": "GARDEN DEV PHOTOS (PLANTDOC)",
}
# names shown in figures for the two classifiers of the controlled comparison
ARM_NAMES = {"baseline": "baseline (lab only)", "change": "lab and garden"}

ALL_LABELS = list(range(NUM_CLASSES))


# SPLIT CHECKS

def split_table(df: pd.DataFrame) -> pd.DataFrame:
    table = pd.crosstab(df["class_name"], df["split"]).reindex(CLASS_NAMES)[["train", "dev"]]
    table["groups"] = df.groupby("class_name")["group"].nunique().reindex(CLASS_NAMES)
    table["dev_share"] = (table["dev"] / (table["train"] + table["dev"])).round(3)

    train, dev = table["train"].sum(), table["dev"].sum()
    table.loc["total"] = [train, dev, table["groups"].sum(), round(dev / (train + dev), 3)]
    return table


def dhash(images: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """64-bit difference hash per image (grayscale 9x8, compare neighbours)"""
    out = []
    for start in range(0, len(images), chunk):
        x = torch.from_numpy(np.asarray(images[start : start + chunk])).float()
        gray = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).unsqueeze(1)
        small = F.interpolate(gray, size=(8, 9), mode="area").squeeze(1)

        bits = (small[:, :, 1:] > small[:, :, :-1]).reshape(len(x), 64).numpy()
        out.append(np.packbits(bits, axis=1).view(">u8").ravel())

    return np.concatenate(out)


def leakage_check(hashes: np.ndarray, split: np.ndarray, max_dist: int = 4) -> dict:
    """share of dev images with a near-identical train image (hamming distance <= max_dist)"""
    def to_bits(h):
        return torch.from_numpy(np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1).astype(np.uint8)).float()

    train_bits = to_bits(hashes[split == "train"])
    dev_bits = to_bits(hashes[split == "dev"])

    near = exact = 0
    for start in range(0, len(dev_bits), 512):
        dist = torch.cdist(dev_bits[start : start + 512], train_bits, p=1).min(dim=1).values
        near += int((dist <= max_dist).sum())
        exact += int((dist == 0).sum())

    return {
        "dev_images": len(dev_bits),
        "exact_dup_in_train": exact,
        f"near_dup_in_train(<= {max_dist} bits)": near,
        "near_dup_share": round(near / len(dev_bits), 4),
    }


# BACKGROUND SHORTCUT (as in Noyan 2022)

def background_pixels(images: np.ndarray, inset: int = 2) -> np.ndarray:
    """8 border pixels (4 corners + 4 edge midpoints) x RGB = 24 features"""
    h, w = images.shape[1], images.shape[2]
    top, bottom = inset, h - 1 - inset
    left, right = inset, w - 1 - inset

    points = [(top, left), (top, right), (bottom, left), (bottom, right),
              (top, w // 2), (bottom, w // 2), (h // 2, left), (h // 2, right)]
    features = np.stack([np.asarray(images[:, y, x, :]) for y, x in points], axis=1)
    return features.reshape(len(images), -1).astype(np.float32) / 255.0


def background_shortcut(images: np.ndarray, labels: np.ndarray, split: np.ndarray, seed: int = 0) -> pd.DataFrame:
    X = background_pixels(images)
    train, dev = split == "train", split == "dev"

    def score(name, pred):
        return {
            "model": name,
            "dev_acc": accuracy_score(labels[dev], pred),
            "dev_macro_f1": f1_score(labels[dev], pred, average="macro", labels=ALL_LABELS, zero_division=0),
        }

    rows = [score("majority class", np.full(dev.sum(), np.bincount(labels[train]).argmax()))]

    models = {
        "logistic regression (8 px)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random forest (8 px)": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed),
    }
    for name, model in models.items():
        model.fit(X[train], labels[train])
        rows.append(score(name, model.predict(X[dev])))

    return pd.DataFrame(rows).round(4)


# RESULTS

def summarize_runs(runs: dict[int, dict], evalset: str = "pd_dev_photo") -> pd.DataFrame:
    rows = []
    for seed, run in runs.items():
        metrics = run["metrics"]["final"][evalset]
        rows.append(
            {
                "seed": seed,
                "acc": metrics["acc"],
                "macro_f1": metrics["macro_f1"],
                "loss": metrics["loss"],
                "minutes": run["metrics"]["seconds"] / 60,
            }
        )

    df = pd.DataFrame(rows).set_index("seed")
    df.loc["mean"] = df.mean()
    df.loc["std"] = df.drop(index="mean").std()
    return df.round(4)


def summarize_arms(runs_by_arm: dict[str, dict[int, dict]], evalsets=EVALSETS) -> pd.DataFrame:
    out = {}
    for arm, runs in runs_by_arm.items():
        row = {}
        for evalset in evalsets:
            table = summarize_runs(runs, evalset)
            for metric in ("acc", "macro_f1"):
                row[(evalset, metric)] = f"{table.loc['mean', metric]:.3f} ± {table.loc['std', metric]:.3f}"
        out[arm] = row

    return pd.DataFrame(out).T


def per_class_f1(runs: dict[int, dict], evalset: str = "pd_dev_photo") -> pd.DataFrame:
    columns = {}
    for seed, run in runs.items():
        pred = run["logits"][evalset].argmax(1)
        columns[f"seed{seed}"] = f1_score(run["labels"][evalset], pred, average=None, labels=ALL_LABELS, zero_division=0)

    df = pd.DataFrame(columns, index=CLASS_NAMES)
    df["mean"] = df.mean(axis=1)
    df["std"] = df.drop(columns="mean").std(axis=1)
    df["support"] = np.bincount(next(iter(runs.values()))["labels"][evalset], minlength=NUM_CLASSES)
    return df.round(4)


# ARM COMPARISON

def macro_f1_batch(y: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """macro-F1 for each row of weights (B, N), same as sklearn's with zero_division=0"""
    tp = np.stack([(weights * ((y == c) & (pred == c))).sum(1) for c in ALL_LABELS], 1)
    n_true = np.stack([(weights * (y == c)).sum(1) for c in ALL_LABELS], 1)
    n_pred = np.stack([(weights * (pred == c)).sum(1) for c in ALL_LABELS], 1)

    denom = n_true + n_pred
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    return f1.mean(1)


def compare_arms(runs_by_arm: dict[str, dict[int, dict]], evalset: str = "pd_dev_photo",
                 base: str = "baseline", change: str = "change", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """seed-averaged macro-F1 per classifier + paired bootstrap CI over photos"""
    arms = (base, change)
    reference = next(iter(runs_by_arm[base].values()))
    y = reference["labels"][evalset]

    groups = reference["groups"][evalset]
    if len(groups) != len(y):   # PlantVillage has no photo ids
        groups = np.arange(len(y))

    for arm in arms:
        for run in runs_by_arm[arm].values():
            if not np.array_equal(run["labels"][evalset], y):
                raise ValueError(f"{evalset}: runs don't share the same rows - retrain on the same split")

    # resample weights per item: (B, N)
    unique, inverse = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(n_boot, len(unique)))
    group_counts = np.stack([np.bincount(draw, minlength=len(unique)) for draw in draws])
    weights = group_counts[:, inverse].astype(float)
    ones = np.ones((1, len(y)))

    point, boot, acc = {}, {}, {}
    for arm in arms:
        preds = [run["logits"][evalset].argmax(1) for run in runs_by_arm[arm].values()]
        point[arm] = float(np.mean([macro_f1_batch(y, pred, ones)[0] for pred in preds]))
        boot[arm] = np.mean([macro_f1_batch(y, pred, weights) for pred in preds], axis=0)
        acc[arm] = float(np.mean([(pred == y).mean() for pred in preds]))

    rows = []
    for arm in arms:
        low, high = np.percentile(boot[arm], [2.5, 97.5])
        rows.append({"": arm, "macro_f1": point[arm], "ci_low": low, "ci_high": high, "acc": acc[arm], "seeds": len(runs_by_arm[arm])})

    low, high = np.percentile(boot[change] - boot[base], [2.5, 97.5])
    rows.append(
        {
            "": f"gain ({change} - {base})",
            "macro_f1": point[change] - point[base],
            "ci_low": low,
            "ci_high": high,
            "acc": acc[change] - acc[base],
            "seeds": np.nan,
        }
    )

    majority = np.full_like(y, np.bincount(y, minlength=NUM_CLASSES).argmax())
    rows.append(
        {
            "": "majority-class floor",
            "macro_f1": macro_f1_batch(y, majority, ones)[0],
            "ci_low": np.nan,
            "ci_high": np.nan,
            "acc": (majority == y).mean(),
            "seeds": np.nan,
        }
    )

    df = pd.DataFrame(rows).set_index("")
    df.attrs.update(evalset=evalset, n_units=len(unique), n_items=len(y), gain_ci_above_zero=bool(low > 0))
    return df.round(4)


# PLOTS

def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)

    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save_fig(fig, name: str, dpi: int = 130):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name.replace('_', '-')}.png"
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    return path


def plot_curves(runs_by_arm: dict[str, dict[int, dict]], head_steps: int, evalsets=EVALSETS, smooth: int = 25):
    """train loss + dev macro-F1 per eval set; color = arm, line style = seed"""
    import matplotlib.pyplot as plt

    line_styles = ["-", "--", ":", "-."]
    panels = [(f"TRAIN LOSS ({smooth}-STEP MEAN)", None)]
    panels += [(f"MACRO-F1: {EVAL_TITLES.get(evalset, evalset)}", f"{evalset}_macro_f1") for evalset in evalsets]

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.2), facecolor=SURFACE)
    for ax, (title, column) in zip(axes, panels):
        style(ax)
        for arm_index, (arm, runs) in enumerate(runs_by_arm.items()):
            for seed_index, (seed, run) in enumerate(sorted(runs.items())):
                line = dict(color=SERIES[arm_index], lw=1.8, ls=line_styles[seed_index % len(line_styles)], label=f"{ARM_NAMES.get(arm, arm)} seed {seed}")
                if column is None:
                    history = run["train_history"]
                    ax.plot(history["step"], history["train_loss"].rolling(smooth, min_periods=1).mean(), **line)
                else:
                    history = run["eval_history"]
                    ax.plot(history["step"], history[column], marker="o", ms=3, **line)

        ax.axvline(head_steps, color=INK_2, lw=1, ls="--")
        # label at the top of the loss panel and at the bottom of the macro-F1 panels, clear of the curves
        label_y, label_va = (1.0, "top") if column is None else (0.02, "bottom")
        ax.text(head_steps, label_y, " unfreeze backbone", transform=ax.get_xaxis_transform(), color=INK_2, fontsize=8, va=label_va)
        ax.set_title(title.upper(), color=INK, fontsize=11, loc="left")
        ax.set_xlabel("step", color=INK_2, fontsize=9)
        ax.set_ylabel("cross-entropy" if column is None else "macro-F1", color=INK_2, fontsize=9)
        if column is not None:
            ax.set_ylim(0, 1)  # one scale for every macro-F1 panel

    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    return fig


def plot_confusion(labels: np.ndarray, logits_or_preds: np.ndarray, title: str = "CONFUSION MATRIX"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    pred = logits_or_preds.argmax(1) if logits_or_preds.ndim == 2 else logits_or_preds
    cm = confusion_matrix(labels, pred, labels=ALL_LABELS)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axis = plt.subplots(figsize=(7.5, 6.5), facecolor=SURFACE)
    image = axis.imshow(norm, cmap=LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP), vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if cm[i, j]:
                axis.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else INK)

    axis.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=40, ha="right", fontsize=8, color=INK_2)
    axis.set_yticks(range(NUM_CLASSES), CLASS_NAMES, fontsize=8, color=INK_2)
    axis.set_xlabel("predicted", color=INK_2)
    axis.set_ylabel("true", color=INK_2)
    axis.set_title(title.upper(), color=INK, fontsize=11, loc="left")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig, cm


def plot_samples(images: np.ndarray, labels: np.ndarray, title: str, index: np.ndarray, seed: int = 0):
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, NUM_CLASSES, figsize=(14.8, 4.06), facecolor=SURFACE, gridspec_kw=dict(hspace=0, wspace=0.08))
    for c in range(NUM_CLASSES):
        picks = rng.choice(np.flatnonzero(labels[index] == c), 2, replace=False)
        for row, position in enumerate(picks):
            axes[row, c].imshow(np.asarray(images[index[position]]))
            axes[row, c].axis("off")
        axes[0, c].set_title(CLASS_NAMES[c], fontsize=9, color=INK)

    fig.suptitle(title.upper(), x=0.01, ha="left", fontsize=12, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.04)
    return fig


def make_figures(runs_by_arm: dict[str, dict[int, dict]], data: dict, head_steps: int) -> None:
    import matplotlib.pyplot as plt

    def done(fig, name):
        print(save_fig(fig, name))
        plt.close(fig)

    done(plot_curves(runs_by_arm, head_steps), "loss_curves")

    # confusions pooled over seeds
    for arm, runs in runs_by_arm.items():
        for evalset in EVALSETS:
            labels = np.concatenate([run["labels"][evalset] for run in runs.values()])
            logits = np.concatenate([run["logits"][evalset] for run in runs.values()])
            done(plot_confusion(labels, logits, f"{ARM_NAMES.get(arm, arm)} - {EVAL_TITLES[evalset]}")[0], f"confusion_{arm}_{evalset}")

    for pool, name, title in (("pv", "samples", "PlantVillage samples"), ("pd", "samples_plantdoc", "PlantDoc samples")):
        subset = data["train"][pool]
        done(plot_samples(subset.images, subset.labels, title, subset.index), name)
