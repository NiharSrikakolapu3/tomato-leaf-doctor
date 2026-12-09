# P3

The leaf finder: OWLv2 (`google/owlv2-base-patch16-ensemble`), frozen, returns the best leaf box in a photo and its score (`finder.py`). With this folder's prompts ("a tomato leaf", "a photo of a tomato leaf"):

- **Box overlap**, on the 113 development photos with labeled leaves: the top box has a mean IoU of 0.51 with the labeled leaf and overlaps it (IoU at least 0.5) on 55% of photos, from 78% for bacterial spot to 9% for yellow leaf curl (`outputs/overlap_summary.csv`).
- **Non-leaf photos**: 89 of 95 score under the retake cutoff of 0.0551, the score that drops at most 5% of development leaves (`outputs/nonleaf_scores.csv`). `nonleaf_photos/` holds them and `otherleaf_photos/` holds other plants' leaves.
- **Classifier input**, P2's change/seed2 run on the 110 single-label development photos: macro-F1 0.53 on the whole photo against 0.44 on the finder's box (`outputs/role_comparison.csv`). Only change/seed2 is on `main`. With all six runs restored into `P2/runs` (`git archive 5515af7 P2/runs | tar -x -C ..` from `P3/`), `evaluate.py` compares every run.

`pipeline.py` is this folder's own finder-then-classifier harness, used by `test_handoffs.py`, with the 0.0551 cutoff. The served system is in `final/`, which runs this finder with the prompts and cutoff the gate was fitted on.


## Running it

Install the root `requirements.txt` and download PlantDoc's tomato photos into `data/plantdoc` (see `P2/README.md`). The scripts that use P2's classifier load `P2/runs/change/seed2/model.pt`, which is on `main`. From `P3/`:

```bash
python try_finder.py PHOTO [PHOTO ...]   # finder box and P2's classification, pictures in outputs/try_<name>.png
python evaluate.py --skip-roles          # box overlap on the 113 development photos: outputs/overlap_*.csv, owl_dev.npz, examples.png
python evaluate.py                       # also the box against whole-photo comparison: outputs/role_comparison.csv
python get_unrelated.py                  # non-leaf photos from Wikimedia Commons into nonleaf_photos/
python get_nonleaf_photos.py             # 30 random scenes from Lorem Picsum into nonleaf_photos/
python get_hard_negatives.py             # more non-leaf and other-plant photos
python nonleaf.py                        # non-leaf test, needs owl_dev.npz: outputs/nonleaf_scores.csv
python test_handoffs.py                  # checks the finder-to-classifier handoff and P4's hooks
```

`evaluate.py` and `nonleaf.py` use this folder's own prompts ("a tomato leaf", "a photo of a tomato leaf"). `final/` runs the same finder with the prompts the gate was fitted on.

## Use of AI tools

I used Claude (Anthropic) as a board to assist with debugging, brainstorming ways to speed up execution, and refining implementation details across my scripts finder.py, evaluate.py, pipeline.py, nonleaf.py, try_finder.py. I do not have a coding agent, just the general ai prompt is what i used. I drove the architecture, executed all runs on the p3 data, and interpreted the results myself. All numbers and metrics in the report come directly from my own experimental runs

## References

Minderer et al. Scaling Open-Vocabulary Object Detection. NeurIPS 2023. (OWLv2)
google/owlv2-base-patch16-ensemble model card, Hugging Face.
Wolf et al. Transformers: State-of-the-Art Natural Language Processing. EMNLP 2020 (Demos).
Singh et al. PlantDoc. CoDS COMAD 2020. (dev photos and labeled boxes)
Wikimedia Commons (https://commons.wikimedia.org): free-licensed negative photos, downloaded by keyword search.
Lorem Picsum (https://picsum.photos): 30 random stock scenes.
