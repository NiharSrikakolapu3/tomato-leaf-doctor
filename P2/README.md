# P2: Disease classifier

EfficientNet-B0 (ImageNet weights) fine-tuned on 8 tomato classes. Two arms, 3 seeds each (0, 1, 2):

- **Baseline:** PlantVillage only
- **Change:** each batch item is a PlantDoc crop with p=0.5, otherwise PlantVillage

Code is in `classifier/` (data loading, PlantDoc handling, model, training, diagnostics). Saved splits are in `splits/`, plots in `figures/`.

## Setup

Cross-entropy with class-balanced sampling, batch 64, bf16, AdamW (wd 0.01). Same augmentation for both arms: random 224 crop from 256, flips, 0.2 color jitter.

1. 200 steps, head only, lr 1e-3
2. 600 steps, full model, lr 2e-4 with 30 warmup steps + cosine decay

| | Train | Dev | Final |
| --- | --- | --- | --- |
| PlantVillage (split by leaf) | 12,063 | 3,017 | - |
| PlantDoc (split by near-duplicate group) | 447 | 113 | 186 |

PlantDoc final = the official test set + near duplicates + some held-out train groups.

## Results

Dev macro-F1, mean of 3 seeds (95% bootstrap CI):

| | PlantDoc photos | PlantDoc crops | PlantVillage |
| --- | --- | --- | --- |
| Baseline | 0.25 (0.18-0.31) | 0.25 (0.20-0.29) | 0.99 |
| Change | 0.51 (0.42-0.58) | 0.46 (0.39-0.52) | 0.97 |
| Majority class | 0.04 | 0.05 | 0.07 |

## Running

```bash
uv sync              # CUDA 13 by default, see pyproject.toml
uv run pv-download
uv run pv-train      # also downloads PlantDoc; trains both arms x 3 seeds into runs/
```

To redraw `figures/loss_curves.png` and the confusion matrices from the six runs, and print the development macro-F1 table above:

```bash
cd P2
python make_figures.py --runs ../WORK/P2/runs
```

To get only PlantDoc's tomato photos (about 750 files), without training:

```bash
cd P2
uv run python -c "from classifier.plantdoc import download; download()"   # into ../data/plantdoc
```

`data/plantdoc` at the repository root is the `PHOTOS` folder that P4, `final/` and `final_run.py` take.

Each run takes about 100 to 170 seconds on one GPU. The six trained runs (`runs/{arm}/seed{n}/model.pt`, with logits, histories and metrics) were committed in 5515af7 and later removed from `main`. `main` keeps `runs/change/seed2`, byte-identical to its copy in 5515af7, because P3's scripts load it. Restore all six with `mkdir -p WORK && git archive 5515af7 P2/runs | tar -x -C WORK`. This needs a `git clone`, since a ZIP download from GitHub has no history. P4 and `final/` load them from `WORK/P2/runs`. The archive also holds `runs/lab/`, three runs of an earlier lab-only pilot made with an older version of the training code. Nothing in the system uses them, and `figures/confusion_lab.png` and `figures/loss_curves_lab.png` are their figures.
