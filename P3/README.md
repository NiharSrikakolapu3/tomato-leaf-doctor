# P3: Leaf Finder

The leaf finder runs a frozen OWLv2 model (`google/owlv2-base-patch16-ensemble`) via `finder.py` to return the highest-scoring leaf bounding box and confidence score for a photo. Using this folder's prompts ("a tomato leaf", "a photo of a tomato leaf"):

* **Box overlap (113 dev photos with labeled leaves):** The top box averages 0.51 IoU with the ground-truth leaf and hits IoU of at least 0.5 on 55% of photos—ranging from 78% for bacterial spot down to 9% for yellow leaf curl (`outputs/overlap_summary.csv`).
* **Non-leaf rejection:** The proposal called for roughly 30 non-leaf photos. All 30 random stock photos are rejected, and 89 of 95 photos in the expanded test set below are rejected. The retake threshold is `0.0551`, chosen so at most 5% of development leaves fall below it (`outputs/nonleaf_scores.csv`).
* **Classifier input (110 single-label dev photos):** Using P2's `change/seed2` classifier, whole-photo input reaches 0.53 macro-F1 compared to 0.44 on the finder's cropped box (`outputs/role_comparison.csv`). Only `change/seed2` is committed on `main`. To evaluate all six runs, restore them into `P2/runs` first (`git archive 5515af7 P2/runs | tar -x -C ..` from `P3/`), then run `evaluate.py`.

`pipeline.py` implements this folder's finder-to-classifier flow with the `0.0551` threshold for `test_handoffs.py`. The served pipeline lives in `final/`, using the prompts and threshold from the fitted gate.

## Running It

Install the root `requirements.txt` and place PlantDoc's tomato images in `data/plantdoc` (see `P2/README.md`). Scripts that run P2's classifier expect `P2/runs/change/seed2/model.pt` on `main`. Run these commands from `P3/` to run the finder, evaluate overlap and classifier input, build the non-leaf sets, score non-leaf images, and check handoffs:

```bash
python try_finder.py PHOTO [PHOTO ...]
python evaluate.py --skip-roles
python evaluate.py
python get_nonleaf_photos.py
python nonleaf.py
python test_handoffs.py
```

`evaluate.py` and `nonleaf.py` use this folder's prompts. `final/` uses the same finder with the prompts fitted for the gate.

## Extras Beyond the Proposal

The proposal only planned around 30 non-leaf photos. I added a broader set because generic stock photos are easy negatives and do not test the threshold against mistakes a gardener might actually make. None of these experiments changed the production pipeline.

* `get_hard_negatives.py` downloads garden negatives from Wikimedia Commons (bare soil, mulch, fences, pots, hoses, brick walls, sheds, hands) into `nonleaf_photos/`, plus leaves from other plants (potato, pepper, basil, maple) into `otherleaf_photos/`.
* `get_unrelated.py` adds off-topic images (anime art, cartoons, screenshots, documents, everyday objects) to `nonleaf_photos/`.

**Results:** The `0.0551` threshold rejects 89 of 95 non-leaf images (30/30 stock scenes, 20/24 garden negatives, 39/41 unrelated images). False positives include two bare-soil photos, two brick-wall photos, and two pizza photos. It also passes 8 of 12 non-tomato leaves, since a prompt like "a tomato leaf" still triggers on general foliage such as potato or pepper.

**Why I kept the threshold as-is:** No stricter score threshold solved this cleanly. Some false positives score higher than the lowest-scoring real tomato leaves—one pizza image reaches `0.37`—so raising the cutoff enough to block them would discard most valid tomato leaves. Meanwhile, score alone cannot separate other plant leaves from tomato leaves. I left the threshold tied to the development set and treat the extra test results strictly as limitations: the detector checks for a leaf-like region, not specifically a tomato leaf.

## References

* Minderer et al. *Scaling Open-Vocabulary Object Detection.* NeurIPS 2023.
* OWLv2 (`google/owlv2-base-patch16-ensemble`) model card, Hugging Face.
* Wolf et al. *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 (Demos).
* Singh et al. *PlantDoc.* CoDS COMAD 2020 (development images and bounding-box annotations).
* Wikimedia Commons (`https://commons.wikimedia.org`): free-licensed negative images retrieved by keyword search.
* Lorem Picsum (`https://picsum.photos`): 30 random stock images.
