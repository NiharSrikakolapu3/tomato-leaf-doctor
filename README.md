# tomato-leaf-doctor

Leaf Doctor triages a phone photo of a tomato leaf. It asks for a better photo, gives care steps from a university fact sheet, asks one question about the leaf, or refers the gardener to the UW-Madison Plant Disease Diagnostics Clinic. After a diagnosis it answers the gardener's own questions from the fact sheet.

| Folder | Contents |
| --- | --- |
| `P2/` | The data download, the splits (`P2/splits`), and the disease classifier: EfficientNet-B0 trained on lab photos only (the baseline) or on lab photos plus garden-photo crops (the lab-and-garden classifier), 3 seeds each |
| `P3/` | The leaf finder (OWLv2), its box-overlap test on development photos, and its non-leaf photo test |
| `P4/` | The triage gate, care cards, step-to-source check, the trained question answerer and the demo. Setup and run commands are in `P4/README.md` |
| `final/` | The whole system in one pipeline, the final run, and their saved outputs |
| `report/` | The final report (LaTeX source, PDF and figures) |

The proposal planned data, splits and evaluation as a separate part. The data download, splits and lab-only baseline were built into `P2/`, because the same training code makes the splits and both classifiers. The system evaluation and final run are in `final/final_pipeline.py`, run from section 6 of `leaf_doctor_colab.ipynb`.

## Setup

```bash
git clone https://github.com/NiharSrikakolapu3/tomato-leaf-doctor   # a clone, not a ZIP: P2's runs are in its history
cd tomato-leaf-doctor
pip install -r requirements.txt                                   # tested versions, Python 3.12
mkdir -p WORK && git archive 5515af7 P2/runs | tar -x -C WORK      # P2's six trained runs, into WORK/P2/runs
(cd P2 && python -c "from classifier.plantdoc import download; download()")   # PlantDoc's tomato photos, into data/plantdoc
```

`data/plantdoc` is the `PHOTOS` folder in the commands below and in each folder's README.

Or run everything at once: `leaf_doctor_colab.ipynb` does this setup, reruns every stage, checks each output against the saved one and opens the demo. Run it from the root of a fresh clone, on a GPU with bfloat16 support. A full run took about 30 minutes on an RTX 5070 Ti. It installs `requirements.txt` except torch and torchvision, and uses the CUDA build of torch already on the machine (Colab's, for example). Training P2's classifier uses P2's own environment (`P2/README.md`), and training the answerer needs `P4/qa/requirements-gpu.txt` on a GPU.

The notebook retrains into the repository's own folders, so after a run `P2/runs/change/seed2` and `P4/qa/writer_lora` hold the new weights. The notebook compares against copies of the saved results it makes first in `REFERENCE/`, and `git checkout -- P2/runs P4/qa/writer_lora` brings back the shipped weights.

## Final run

The final run (`final_run` in `final/final_pipeline.py`) runs P2's final photos (`P2/splits/pd-split.csv`) once through the frozen system: the same finder, P2's six runs, and the gates from `P4/gate.json` (merged) and `P4/results/gate_fit.json` (8 classes). Nothing is fitted. 22 of P2's 184 scored final photos were development photos for earlier P4 versions (`final/earlier_dev_photos.txt`), so the headline numbers use the other 162:

| Classes | Training data | Retake | Right advice | Wrong advice | Question | Referral |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | Baseline (lab only) | 5.6% | 6.2% | 4.3% | 0.6% | 83.3% |
| 8 | Lab and garden | 5.6% | 21.0% | 1.9% | 5.6% | 66.0% |
| 7, early blight and Septoria merged (served) | Lab and garden | 5.6% | 26.5% | 3.1% | 9.9% | 54.9% |

One trained network on the whole photo scores macro-F1 0.23 (baseline) and 0.58 (lab and garden). With the served input (finder box and whole photo averaged), the proposal's decision rule holds: the lab-and-garden classifier's macro-F1 gain on the merged classes, paired by seed and averaged, is 0.37 with a 95% interval of 0.29 to 0.44 (photos resampled 2,000 times), its wrong advice is under 5%, and its right advice beats the baseline's 16.7% with the same merge. Paired by photo, right advice rises by 9.9 points (95% interval 2.5 to 17.3) and wrong advice falls by 4.3 points (0.6 to 8.6), from `report/make_figures.py`. With the whole photo alone, the input the proposal's rule names, and a gate fitted for it on development photos, right advice is 13.0% against the baseline's 16.7%, so that version fails the right-advice condition (`report/make_figures.py` prints every input). The risk test still fails, because 55 of 100 photos are referred. The final photos did better than development, where the same gate referred 58.2% and advised rightly on 15.5% (57.3% and 16.4% when the gate is fitted on 3 of 4 folds and scored on the fourth). No final photo file is in P2's training or development sets, and the class mix is close to development's. `final/final_run.json` also has all 184 photos (change merged: 23.9% right, 3.8% wrong, 57.6% referred) and every photo's outcome.

It was run once, after every setting was frozen, and section 6 of `leaf_doctor_colab.ipynb` reruns it. `final/final_logits` holds the saved classifier outputs and finder boxes of that run, so the notebook recomputes every number above from them in about 10 seconds without rerunning any model. It also scores the photos again from scratch with the retrained classifiers. Three final images appear twice in PlantDoc's files, once under TRAIN and once under TEST, and both copies are in the final partition. So the 162 scored rows are 159 distinct images, and one of them (`tomato_V8.jpg`) has two different labels.
