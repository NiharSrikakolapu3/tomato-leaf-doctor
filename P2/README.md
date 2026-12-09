# [P2] Disease Classifier

EfficientNet-B0 (ImageNet pretrained backbone) fine-tuned on 8 tomato classes. I trained using two training configurations, each with 3 random seeds each for validating consistency (0, 1, 2):

- **Baseline** (`runs/baseline`): PlantVillage only
- **Lab and garden** (`runs/change`, since it is the proposal's technical change): each batch item is a PlantDoc crop with 1/2 prob, otherwise PlantVillage, so half of each batch on average

All six trained runs are in commit 5515af7, and only `runs/change/seed2` is on main. From the repository root, `mkdir -p WORK && git archive 5515af7 P2/runs | tar -x -C WORK` puts them in `WORK/P2/runs`.

Primary code is in `classifier/` (that's dataloading, PlantDoc handling, model, training, and diagnostics). Saved splits are in `splits/`, generated plots in `figures/`, and the background check in `results/`.

## Setup

Used:  
- Cross-entropy loss
- Class-balanced sampling
- Batch 64
- AdamW optimizer (wd 0.01)
- Random 224 crop from 256, flips, 0.2 color jitter

1. 200 steps (tuning head only) with learning rate 0.001
2. 600 steps (full model) with learning rate 0.0002, 30 warmup steps, + cosine decay

| | Train | Dev | Final |
| --- | --- | --- | --- |
| PlantVillage (split by LEAF) | 12063 | 3017 | - |
| PlantDoc (split by NEAR DUPLICATE GROUP) | 447 | 113 | 186 |

**NOTE:** PlantDoc final is the official test set along with near duplicates & some held-out train groups.

## Results

Measured mean macro-F1 on the dev split over 3 seeds:

| | PlantDoc PHOTOS | PlantDoc CROPS | PlantVillage |
| --- | --- | --- | --- |
| Baseline | 0.25 (0.18-0.31) | 0.25 (0.20-0.29) | 0.99 |
| Lab and garden | 0.51 (0.42-0.58) | 0.46 (0.39-0.52) | 0.97 |
| Majority class | 0.04 | 0.05 | 0.07 |

## Running

`pyproject.toml` installs the CUDA 13 builds of torch, so `uv sync` is for Linux with an NVIDIA GPU. Elsewhere, install the root `requirements.txt` and, from `P2/`, use `python -c "from classifier.data import download_cli; download_cli()"` for `pv-download` and `python -m classifier.train` for `pv-train`. PlantDoc's tomato photos alone come from `python -c "from classifier.plantdoc import download; download()"` (into `../data/plantdoc`).

```bash
uv sync
uv run pv-download
uv run pv-train      # also downloads PlantDoc & trains both classifiers x 3 seeds into runs/
uv run python background_check.py   # do 8 border pixels of each lab photo predict its class? results/background_shortcut.csv
```