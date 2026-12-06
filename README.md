# tomato-leaf-doctor

## Final run

`final_run.py` runs P2's final photos (`P2/splits/pd-split.csv`) once through the frozen system: the same finder, P2's six runs, and the gates from `P4/gate.json` (merged) and `P4/results/gate_fit.json` (8 classes). Nothing is fitted. 22 of P2's 184 scored final photos were development photos for earlier P4 versions (`earlier_dev_photos.txt`), so the headline numbers use the other 162:

| Classes | Arm | Retake | Right advice | Wrong advice | Question | Referral |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | Baseline (lab only) | 5.6% | 6.2% | 4.3% | 0.6% | 83.3% |
| 8 | Change (lab and real) | 5.6% | 21.0% | 1.9% | 5.6% | 66.0% |
| 7, early blight and Septoria merged (served) | Change | 5.6% | 26.5% | 3.1% | 9.9% | 54.9% |

One trained copy on the whole photo scores macro-F1 0.23 (baseline) and 0.58 (change). The proposal's decision rule holds: the change arm's macro-F1 gain on the merged classes, paired by seed and averaged, is 0.37 with a 95% interval of 0.29 to 0.44 (photos resampled 2,000 times), its wrong advice is under 5%, and its right advice beats the baseline's 16.7% with the same merge. The risk test still fails, because 55 of 100 photos are referred. The final photos did a little better than development (58 referred, 15.5 right). No final photo file is in P2's training or development sets, and the class mix is close to development's. `final_run.json` also has all 184 photos (change merged: 23.9% right, 3.8% wrong, 57.6% referred) and every photo's outcome.

Run once, after every setting is frozen, from the repository root. `PHOTOS` is P2's PlantDoc download folder and `WORK/P2/runs` holds P2's six runs (see `P4/README.md`):

```bash
python final_run.py --runs WORK/P2/runs --photos PHOTOS --logits FINAL_LOGITS
```
