# [P2] Disease Classifier

EfficientNet-B0 (ImageNet pretrained backbone) fine-tuned on 8 tomato classes. I trained using two training configurations, each with 3 random seeds each for validating consistency (0, 1, 2):

- **Baseline** (saved in `runs/baseline`): PlantVillage only
- **Lab and garden** (saved in `runs/change`, since it is the proposal's technical change): each batch item is a PlantDoc crop with 1/2 prob, otherwise PlantVillage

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

```bash
uv sync
uv run pv-download
uv run pv-train      # also downloads PlantDoc & trains both classifiers x 3 seeds into runs/
uv run python background_check.py   # do 8 border pixels of each lab photo predict its class? results/background_shortcut.csv
```