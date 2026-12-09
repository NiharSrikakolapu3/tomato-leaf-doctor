# P3: Leaf Finder

I built the leaf finder around a frozen OWLv2 model  in `finder.py`. Given a photo, it returns the highest-scoring leaf bounding box along with its confidence score. It uses the prompts "a photo of a leaf" and "a tomato leaf" in float32, and a photo whose top score is under the gate's retake cutoff (0.170, read from `P4/gate.json`) is sent to retake. The whole system runs the finder with these same settings. Here is what I found:

* **Box overlap (113 dev photos with labeled leaves):** Across the labeled dev set, my top predicted box averages 0.60 IoU with the ground truth leaf and hits at least 0.5 IoU on 64% of the photos, ranging from 85% on early blight down to 18% on yellow leaf curl (`outputs/overlap_summary.csv`).
* **Non-leaf rejection:** The proposal called for about 30 non-leaf photos. 29 of the 30 random stock photos get rejected, and 87 of the 95 photos in my expanded test set below are rejected as well. The cutoff drops 6 of the 113 development photos (5.3%). The scores are in `outputs/nonleaf_scores.csv`.
* **Classifier input (110 single-label dev photos):** With P2's lab-and-garden classifiers (`P2/runs/change`, 3 seeds), the whole photo and the finder's box give the same mean macro-F1, 0.52. With both of P2's classifiers averaged, the whole photo is slightly ahead, 0.38 against 0.37 (`outputs/role_comparison.csv`). The whole system uses both views (`final/README.md`). Only that seed-2 network is on main, so if you want to compare all six runs, restore them into P2/runs first and then run evaluate.py.

I wired up pipeline.py as this folder's finder-to-classifier harness, which test_handoffs.py tests against. It uses the same retake cutoff as the whole system, which lives in final/.

## Running It

First, install the root requirements.txt and put PlantDoc's tomato images in `data/plantdoc` (the root README's Setup downloads them). The scripts that call P2's classifier look for `P2/runs/change/seed2/model.pt` on `main`. From `P3/`, you can run the scripts below in order to test a single image, measure overlap and whole-photo vs. cropped performance, download the non-leaf set, score those negatives, and verify the handoffs:

```bash
python try_finder.py PHOTO [PHOTO ...]
python evaluate.py --skip-roles
python evaluate.py
python get_nonleaf_photos.py
python nonleaf.py
python test_handoffs.py
```

nonleaf.py also scores the 12 leaves of other plants (`outputs/otherleaf_scores.csv`).

## Extras Beyond the Proposal

 When we did the proposal, it only called for testing the retake path on around 30 non-leaf photos. I put together a tougher set because generic stock photos are easy negatives—passing them did not convince me that the threshold would hold up against the kinds of accidental shots a gardener might actually take. None of these experiments changed the served system.

* `get_hard_negatives.py` pulls garden-related negatives from Wikimedia Commons  into `nonleaf_photos/`, alongside leaves from other plants into `otherleaf_photos/`.
* `get_unrelated.py` adds off-topic images (anime art, cartoons, screenshots, documents, everyday objects) into `nonleaf_photos/`.

**What happened:** At the 0.170 cutoff, the finder rejects 87 of the 95 non-leaf images (29/30 stock scenes, 18/24 garden negatives, and 40/41 unrelated images). The ones that slipped through were two bare-soil photos, two brick-wall photos, an empty flower pot, a wooden fence, one stock scene and a pizza photo. It also let through 10 of the 12 leaves of other plants. The finder looks for leaves in general, so it cannot tell a tomato leaf apart from basil, maple, potato or pepper.

**Why I left the threshold alone:** I tried seeing if a stricter rule would fix this, but no better threshold existed. Several false positives scored higher than my lowest-scoring real tomato leaves, for example: one pizza image hit 0.37, so raising the cutoff high enough to block them would also throw away almost half of the real tomato leaves (50 of 113). And no score threshold can separate other plant leaves from tomato leaves anyway.Because of that, I did not tune the threshold on these extra photos. I kept it fitted to the development set and documented these results strictly as limitations.

## References

* Minderer et al. *Scaling Open-Vocabulary Object Detection.* NeurIPS 2023.
* OWLv2 (`google/owlv2-base-patch16-ensemble`) model card, Hugging Face.
* Wolf et al. *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 (Demos).
* Singh et al. *PlantDoc.* CoDS COMAD 2020 (development images and bounding-box annotations).
* Wikimedia Commons (`https://commons.wikimedia.org`): free-licensed negative images retrieved by keyword search.
* Lorem Picsum (`https://picsum.photos`): 30 random stock images.
