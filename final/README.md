# final: the whole system

`final_pipeline.py` connects every member's stage into one system. It takes one photo and returns one of four actions: retake the photo, follow care steps, answer one question about the leaf, or send a sample to the UW-Madison Plant Disease Diagnostics Clinic. After a diagnosis, the gardener can ask their own question.

| Stage | Code | Neural | Trained by us | Output handed on |
| --- | --- | --- | --- | --- |
| 1 Leaf finder | `P3/finder.py` | Yes, OWLv2 | No, frozen | Best leaf box and its score |
| 2 Classifier | `P2/classifier`, loaded by `P4/p2_classifier.py` | Yes, EfficientNet-B0 | Yes (P2) | 8 class log-probabilities, averaged over 3 trained copies x (box, whole photo) |
| 3 Triage gate | `P4/gate.py`, settings in `P4/gate.json` | No | Fitted on development photos | Retake, advise, ask or refer, and the top two classes |
| 4 Advice | `P4/results/advice_table.json` | Text written offline by stage 5's model | Not a model | Care card or leaf-sign question, every sentence checked against the fact sheet |
| 5 Answerer | `P4/answerer.py`, adapter in `P4/qa/writer_lora` | Yes, Qwen2.5-1.5B-Instruct with LoRA | Yes (P4) | Cited answer from the diagnosed disease's fact sheet, or the clinic's contact |

The gate's retake cutoff was fitted on finder scores from two prompts, "a photo of a leaf" and "a tomato leaf", and the final run used them. P3's finder therefore runs here with those prompts, the same 0.10 score floor and float32 on every device (P3 loads it in float16 on CUDA, which lowers scores by up to 0.003). With P3's own prompts its scores are lower, and 52 of the 110 development photos were asked for a retake instead of 5.

## Check

On P2's 110 scored development photos, this pipeline gives the same action as P4's pipeline for all 110, which in turn matches the gate on the saved logits (`P4/results/dev_traces.json`). The finder scores are identical. The boxes differ on 22 photos, because P3's finder clips each box to the photo and P4's finder, which `final_run.py` used, does not. The largest change in an averaged log-probability is 0.24, and no action changes. Actions: 5 retake, 22 advise, 19 ask, 64 refer. `dev_traces.json` has every photo's stage outputs.

The held-back final photos were run once through the same frozen system by `final_run.py` at the repository root. The results are in the root README.

## Running it

Set up as in the root README (`pip install -r requirements.txt`, then P2's six runs into `WORK/P2/runs` and PlantDoc's photos into `data/plantdoc`). From the repository root:

```bash
python final/try_final.py --runs WORK/P2/runs leaf.jpg --question "Can I compost the plants?"   # writes final/my_traces.json
python final/try_final.py --runs WORK/P2/runs "data/plantdoc/TRAIN/TOMATO%20LATE%20BLIGHT%20ON%20LEAF.jpg" \
    --question "How should I get rid of the infected plants?" --out final/traces.json        # the report's example
python final/try_final.py --runs WORK/P2/runs --dev data/plantdoc     # the 110 development photos, writes dev_traces.json
```

`traces.json` is the example from the report: a development photo of late blight, advised with the late blight card, and the gardener's question answered with three cited sheet sentences. On an Apple M4 Pro one photo takes about 10 seconds, including loading the models.
