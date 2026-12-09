# P3: Leaf Finder

I built the leaf finder around a frozen OWLv2 model  in `finder.py`. Given a photo, it returns the highest-scoring leaf bounding box along with its confidence score. When I ran it with this folder's prompts ("a tomato leaf", "a photo of a tomato leaf"), here is what I found:

* **Box overlap (113 dev photos with labeled leaves):** Across the labeled dev set, my top predicted box averages 0.51 IoU with the ground truth leaf and hits at least 0.5 IoU on 55% of the photos—ranging from 78% on bacterial spot down to 9% on yellow leaf curl (`outputs/overlap_summary.csv`).
* 
* **Non-leaf rejection:** The proposal called for about 30 non-leaf photos. Every one of the 30 random stock photos gets rejected, and 89 of the 95 photos in my expanded test set below are rejected as well. I set the retake threshold at `0.0551` so that at most 5% of development leaves get dropped. you can find these results here : outputs/nonleaf_scores.csv`
* 
* **Classifier input (110 single-label dev photos):** Passing the whole photo into P2's lab-and-garden classifier (seed 2, `P2/runs/change/seed2`) gives 0.53 macro-F1, whereas cropping to the finder's box drops it to 0.44 . Only that seed-2 network is on main, so if you want to compare all six runs, restore them into P2/runs first and then run evaluate.py.

I wired up pipeline.py as this folder's finder-to-classifier harness using the 0.0551 threshold, which test_handoffs.py tests against. The actual served pipeline lives in final/, running the same finder with the prompts and threshold fitted for the gate.

## Running It

First, install the root requirements.txt and put PlantDoc's tomato images in `data/plantdoc` (see `P2/README.md`). The scripts that call P2's classifier look for `P2/runs/change/seed2/model.pt` on `main`. From `P3/`, you can run the scripts below in order to test a single image, measure overlap and whole-photo vs. cropped performance, download the non-leaf set, score those negatives, and verify the handoffs:

```bash
python try_finder.py PHOTO [PHOTO ...]
python evaluate.py --skip-roles
python evaluate.py
python get_nonleaf_photos.py
python nonleaf.py
python test_handoffs.py
```

evaluate.py and nonleaf.py use this folder's prompts, while final/ uses the prompts fitted for the gate.

## Extras Beyond the Proposal

 When we did the proposal, it only called for testing the retake path on around 30 non-leaf photos. I put together a tougher set because generic stock photos are easy negatives—passing them did not convince me that the threshold would hold up against the kinds of accidental shots a gardener might actually take. None of these experiments changed the served system.

* `get_hard_negatives.py` pulls garden-related negatives from Wikimedia Commons  into `nonleaf_photos/`, alongside leaves from other plants into `otherleaf_photos/`.
* `get_unrelated.py` adds off-topic images (anime art, cartoons, screenshots, documents, everyday objects) into `nonleaf_photos/`.

**What happened:** With the `0.0551` threshold, the finder rejects 89 of the 95 non-leaf images (30/30 stock scenes, 20/24 garden negatives, and 39/41 unrelated images). The false positives that slipped through were two bare-soil photos, two brick-wall photos, and two pizza photos. It also let through 8 of the 12 non-tomato leaves—since prompting with "a tomato leaf" still fires on general foliage, it cannot tell a tomato leaf apart from potato or pepper.

**Why I left the threshold alone:** I tried seeing if a stricter rule would fix this, but no better threshold existed. Several false positives scored higher than my lowest-scoring real tomato leaves—one pizza image hit `0.37`—so raising the cutoff high enough to block them would also throw away most real tomato leaves. And no score threshold can separate other plant leaves from tomato leaves anyway. Because of that, I did not tune the threshold on these extra photos; I kept it fitted to the development set and documented these results strictly as limitations (the finder checks whether something looks like a leaf, not whether it is specifically a tomato leaf).

## References

* Minderer et al. *Scaling Open-Vocabulary Object Detection.* NeurIPS 2023.
* OWLv2 (`google/owlv2-base-patch16-ensemble`) model card, Hugging Face.
* Wolf et al. *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 (Demos).
* Singh et al. *PlantDoc.* CoDS COMAD 2020 (development images and bounding-box annotations).
* Wikimedia Commons (`https://commons.wikimedia.org`): free-licensed negative images retrieved by keyword search.
* Lorem Picsum (`https://picsum.photos`): 30 random stock images.
