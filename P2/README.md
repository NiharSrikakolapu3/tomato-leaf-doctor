# P2: Disease classifier

EfficientNet-B0, starting from ImageNet weights, fine-tuned on 8 tomato classes: bacterial spot, early blight, late blight, leaf mold, Septoria leaf spot, mosaic virus, yellow leaf curl virus and healthy. The two arms of the controlled comparison differ only in their training data:

- **Baseline:** PlantVillage lab photos only.
- **Change:** each batch element comes from PlantDoc garden-photo crops with probability 0.5, otherwise from PlantVillage.

Each arm is trained with seeds 0, 1 and 2.

| File | Contents |
| --- | --- |
| `classifier/config.py` | Classes, paths and the training settings (`TrainConfig`) |
| `classifier/data.py` | PlantVillage download, grouping photos of the same leaf, train/dev split |
| `classifier/plantdoc.py` | PlantDoc download (tomato photos only), near-duplicate grouping, train/dev/final split, labeled-box crops |
| `classifier/model.py` | EfficientNet-B0 with an 8-way output layer, backbone freezing, prediction |
| `classifier/train.py` | Two-stage training of both arms, with evaluation every 50 steps |
| `classifier/diagnostics.py` | Arm comparison with bootstrap intervals, per-class F1, leakage and background checks |
| `splits/` | `pv-split.csv` and `pd-split.csv`, the saved splits every run uses |
| `figures/` | Loss curves, confusion matrices and sample images |

## Training

- **Loss:** cross-entropy, with class-balanced sampling within each data pool.
- **Augmentation, the same in both arms:** a random 224 crop from a 256 square, horizontal and vertical flips, and brightness, contrast and saturation jitter of 0.2.
- **Stage 1, 200 steps:** only the output layer is trained (10,248 parameters), with the backbone and its BatchNorm statistics frozen. AdamW at a learning rate of 1e-3.
- **Stage 2, 600 steps:** all 4,017,796 parameters are trained at a learning rate of 2e-4, with 30 warmup steps and cosine decay.
- **Common settings:** weight decay 0.01, batch 64, bfloat16 mixed precision.

The splits:

| Data | Train | Dev | Final |
| --- | --- | --- | --- |
| PlantVillage, split by leaf | 12,063 | 3,017 | none |
| PlantDoc tomato photos, split by near-duplicate group | 447 | 113 | 186 |

PlantDoc's final partition holds every official test photo, anything that nearly duplicates one, and held-out training groups to reach 186.

Macro-F1 on development data, as the mean of 3 seeds with a 95% interval from resampling photos. "Whole" is the 110 single-label PlantDoc dev photos:

| Arm | Garden photos, whole | Garden photos, labeled crops | Lab photos |
| --- | --- | --- | --- |
| Baseline | 0.25 (0.18 to 0.31) | 0.25 (0.20 to 0.29) | 0.99 |
| Change | 0.51 (0.42 to 0.58) | 0.46 (0.39 to 0.52) | 0.97 |
| Majority-class guess | 0.04 | 0.05 | 0.07 |

## Running it

```bash
cd P2
uv sync              # CUDA 13 wheels, see pyproject.toml for other machines
uv run pv-download   # PlantVillage's 8 tomato classes, into ../data/plantvillage
uv run pv-train      # downloads PlantDoc's tomato photos, then trains both arms x 3 seeds into runs/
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
