# final: the whole system

`final_pipeline.py` connects every member's stage into one system. It takes one photo and returns one of four actions: retake the photo, follow care steps, answer one question about the leaf, or send a sample to the UW-Madison Plant Disease Diagnostics Clinic. After a diagnosis, the gardener can ask their own question.

| Stage | Code | Neural | Trained by us | Output handed on |
| --- | --- | --- | --- | --- |
| 1 Leaf finder | `P3/finder.py` | Yes, OWLv2 | No, frozen | Best leaf box and its score |
| 2 Classifier | `P2/classifier`, loaded by `P4/pipeline.py` | Yes, EfficientNet-B0 | Yes (P2) | 8 class log-probabilities, averaged over 3 trained networks and 2 views (box, whole photo) |
| 3 Triage gate | `P4/gate.py`, settings in `P4/gate.json` | No | Fitted on development photos | Retake, advise, ask or refer, and the top two classes |
| 4 Care cards | `P4/results/advice_table.json` | Text written offline by stage 5's model | Not a model | Care card or A-or-B question, every sentence checked against the fact sheet |
| 5 Answerer | `P4/answerer.py`, adapter in `P4/qa/writer_lora` | Yes, Qwen2.5-1.5B-Instruct with LoRA | Yes (P4) | Cited answer from the diagnosed disease's fact sheet, or the clinic's contact |

Stage 1 is P3's finder exactly as P3 runs and tests it (`P3/finder.py`): the prompts "a photo of a leaf" and "a tomato leaf", float32 on every device, and the gate's retake cutoff. The gate's cutoff was fitted on scores from these prompts, and the final run used them.

## Check

On P2's 110 scored development photos, every stage's output (box, score, classifier outputs, gate and action) is the same as in P4's pipeline trace, which in turn matches the gate on the saved logits (`P4/results/dev_traces.json`). Actions: 5 retake, 22 advise, 19 ask, 64 refer. `dev_traces.json` has every photo's stage outputs.

The held-back final photos were run once through the same frozen system (`final_run`). The results are in the root README and `final_run.json`. `final_logits` holds that run's classifier outputs and finder boxes, and `earlier_dev_photos.txt` lists the 22 final photos that earlier P4 versions were tuned on, which the headline numbers leave out.

## Running it

Run section 6 of `leaf_doctor_colab.ipynb`. It traces the development photos (`trace_dev`, writes `dev_traces.json`), runs the report's example photo with the gardener's question (`trace_photo`; the saved one is `traces.json`), and reruns the final run (`final_run`), checking each against the saved output. The demo at the end of the notebook serves `FinalLeafDoctor` for your own photos.

`traces.json` is the example from the report: a development photo of late blight, advised with the late blight card, and the gardener's question answered with three cited sheet sentences. On an Apple M4 Pro one photo takes about 10 seconds, including loading the models.
