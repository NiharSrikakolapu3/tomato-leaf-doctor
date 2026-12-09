# P4: Triage gate, advice and the gardener's questions

P4 turns the classifier's output into what the gardener sees: a request for a clearer photo, care steps, one question between two diseases, or a referral to the UW-Madison Plant Disease Diagnostics Clinic (a university lab that identifies plant diseases from samples, 608-262-2863). It writes and checks the advice text, answers the gardener's own questions from the fact sheet, and runs the demo.

| Stage | File | Neural | What it does |
| --- | --- | --- | --- |
| Finder and classifier | `finder.py`, `p2_classifier.py`, `p2_logits.py` | Yes, OWLv2 and P2's EfficientNet-B0, both used as trained | Finds the leaf, then runs P2's three change-arm models on the leaf box and on the whole photo |
| Triage gate | `gate.py`, `fit_gate.py` | No (one fitted scalar and two thresholds) | Averages the six views, rescales their confidence on development photos, then retake, advise, ask or refer |
| Passages | `sources.py`, `passages.py` | No | Fetches the 8 fact sheets and cuts their symptom and care sections into numbered sentences |
| Writer | `answerer.py`, `build_advice.py`, `qa/` | Yes, Qwen2.5-1.5B-Instruct with a LoRA adapter trained here | Writes the care cards and leaf-sign choices ahead of time, and answers the gardener's own questions live, always from the diagnosed disease's sheet |
| Step-to-source check | `source_check.py`, `textmatch.py` | No | Passes a sentence only if it says nothing its cited sheet sentence does not. Anything else is quoted from the sheet |
| Demo | `pipeline.py`, `demo.py`, `trace_dev.py` | Runs every stage | Gradio app and a trace of every development photo |

## Inputs

The classifier is P2's EfficientNet-B0, both arms and all three seeds. Every number below uses P2's split. Everything was fitted on the 110 scored development photos, and the final partition was read once after that, by `final_run.py` at the repository root (results in the root README). P4's `finder.py` runs OWLv2 with the pilot's two prompts, which the gate's retake cutoff was fitted on. P3's finder (`P3/finder.py`) gives the same scores with those prompts, and `final/` uses it.

P2's runs were removed from `main` in 016991a, after the commit that added them (5515af7). `p2_logits.py` scores the whole photo in float32 and checks it against P2's saved logits, which were scored in bfloat16. The median difference is 0.11 to 0.17, and the few top-class changes are all photos where P2's two best classes were nearly tied.

Earlier P4 versions were tuned on the pilot's development photos. 22 of them are in P2's final partition (`earlier_dev_photos.txt` at the root), so the final run is scored without them, on 162 of P2's 184 scored final photos.

## Gate

The gate averages the log-probabilities of the three change-arm seeds, each run on the finder's box and on the whole photo. It fits a temperature on development photos, sets the finder cutoff so under 5% of photos get a retake request, and picks the thresholds with the most right advice at under 5% wrong advice and under 25% questions. The proposal's top-two rule keeps questions only if the change arm's top two classes hold the true class on at least 70% of development photos (they do on 79%). "Held out" fits the gate on 3 of 4 folds of photos and scores the fourth. The folds split single photos, and 3 near-duplicate pairs among the 110 photos (by P2's image hash) fall in different folds, which may flatter the held-out numbers slightly.

| Classes | Arm | Fit | Retake | Right advice | Wrong advice | Question | Referral |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | Baseline (lab only) | In sample | 4.5% | 6.4% | 4.5% | 0.9% | 83.6% |
| 8 | Change (lab and real) | In sample | 4.5% | 16.4% | 4.5% | 4.5% | 70.0% |
| 7, early blight and Septoria merged | Change | In sample | 4.5% | 15.5% | 4.5% | 17.3% | 58.2% |
| 7, early blight and Septoria merged | Change | Held out | 4.5% | 16.4% | 5.5% | 16.4% | 57.3% |

The risk test (referral under 50%, questions under 25%, wrong advice under 5%) fails with all 8 classes. The proposal's fallback merges the most-confused pair whose care steps overlap, early blight and Septoria leaf spot (91% shared care words), and the gate is served with that merge. It still fails, because 58 of 100 photos are referred. With the merge, the classifier's top class is right on 59 of 100 development photos, and its calibration error drops from 0.25 to 0.08 after the temperature. `results/gate_fit.json` has every run, the single-view and single-seed inputs, and the per-photo outcomes.

## Advice

`build_advice.py` builds one care card per class and one question per pair of classes. The fine-tuned writer (see the next section) writes them, with the same prompt it answers gardeners with.

- **Care steps.** The writer answers three fixed questions for each disease: "What should I do with the plants that have it?", "How do I stop it from spreading to my other plants?" and "How do I keep it from coming back next year?". A healthy plant gets three about watering, fertilizing and general care. The answer sentences, in order and without repeats, become up to 5 steps. All 32 steps pass the check. The writer mostly reuses the sheet's sentences word for word, so the steps are complete but not shorter. Every card also quotes the sheet's own prohibitions, such as "should not be composted".
- **Merged class.** Early blight or Septoria leaf spot is shown as both cards, one section each, the same way the gardener's questions are answered for it.
- **Questions.** The writer describes each disease's key leaf sign from the sentence the sheet's photo points at. All 7 signs pass. All 34 pairs get a question. "Not sure" always refers.
- **Review sheet.** `results/review_sheet_blank.md` puts every shown step beside its source sentence for the two-teammate check. `results/review_sheet.md` is the copy the two reviewers filled in.

Two page layouts are joined when the sheets are cut into sentences: a list that follows a lead-in ending with ":" (the mosaic sheet's tool-cleaning recipe), and a section label such as "Disease management for homeowners", which goes in front of the first sentence under it. The yellow leaf curl sheet (NC State) is written for commercial growers, so its card includes an insecticide step labeled for conventional growers.

The step-to-source check passes a sentence only if every content word and number is in its cited sentence, it has as many negations as that sentence, and it keeps wording such as "where allowed by local ordinance". On altered copies of all 143 care sentences (`validate_source_check.py`), it passes all 162 faithful versions and flags every removed or added negation, changed number and appended instruction, plus 16 of 21 swapped products or disposal actions. One known blind spot: swapping two words that are both in the sentence ("bury or hot compost" becoming "compost or hot compost") keeps the same words and passes.

## The gardener's questions

After the care card, the gardener can type a question such as "Can I compost the sick plants?". The answerer gets the diagnosed disease's numbered sheet sentences and the question, and replies in 1 to 3 sentences that each cite a sentence, or with exactly `NOT IN SHEET`. Every answer sentence goes through the step-to-source check, and a failing one is shown as a quote of the sentence it cites. When the sheet does not answer, the app gives the clinic's phone, email and website. For the merged class, each disease's sheet answers separately.

**Training data.** `qa/sheets.py` collects 100 other UW plant disease fact sheets with the same layout (2,136 sentences). The 8 sheets the app uses and their tomato relatives are left out, so the tomato test is unseen. A larger model, Qwen2.5-14B-Instruct, wrote 12 questions per sheet (8 the sheet answers, 4 it does not) and answered them with the app's prompt. Only answers that pass the app's own rules were kept: 752 of 800 answers whose every sentence passes the check, and 288 of 400 `NOT IN SHEET` replies. That gives 974 training and 66 validation examples. A hash of each sheet's name holds out about one sheet in ten for validation, which here picked 6 of the 100.

**Training.** LoRA trains small matrices beside every linear layer of the 1.5B model, 9.2 million numbers in all (0.6% of the model), for 2 epochs. The loss counts only the answer tokens, not the sheet and question. It took 8 minutes on an RTX 5070 Ti. Validation loss was 0.073 after the first epoch and 0.062 after the second.

**Test.** 48 tomato questions, 6 per class: 4 the sheet answers, with the answering sentences marked, and 2 it does not. They were written before any model answered them. An answer is right if every sentence passes the check and it cites a marked sentence, or, for the 2 the sheet does not answer, if it says `NOT IN SHEET`. Decoding is greedy, one question at a time, so an answer never depends on the other questions in a batch.

| Answerer | Right | Sheet answers it (of 32) | Sheet does not (of 16) | Answer sentences passing the check |
| --- | --- | --- | --- | --- |
| 1.5B as downloaded | 7 of 48 | 4 | 3 | 49 of 94 |
| 1.5B with 3 worked examples in the prompt | 25 of 48 | 10 | 15 | 17 of 24 |
| 1.5B with the adapter (served) | 41 of 48 | 26 | 15 | 48 of 48 |
| 14B teacher | 41 of 48 | 27 | 14 | 43 of 50 |

The trained 1.5B matches the 14B teacher, and every sentence it wrote passes the check. Its 7 misses: 2 questions it declined that the sheet answers, 1 it answered that the sheet does not (whether mosaic-infected fruit is safe to eat), 1 right answer that cites the wrong sentence number (the check finds the right sentence, so the app shows it correctly), and 3 answered with true sheet sentences that miss the point. One of these matters: asked whether late blight fruit that looks fine can be eaten, it quotes the rule that fruit with symptoms should not be eaten, instead of the sentence saying healthy-looking fruit is safe. `results/qa_eval.json` has every answer from all four.

**Would a better prompt do the same?** The worked-examples row tests this. Before each question, the downloaded 1.5B sees 3 examples from the training data (2 the sheet answers and 1 `NOT IN SHEET`, from 3 different sheets, drawn at random with seed 0 and saved in `qa/fewshot_examples.json`). This makes the prompt about 3 times as long. It lifts the score from 7 to 25 of 48, and it now refers 15 of the 16 unanswerable questions. But it declines 13 of the 32 questions the sheet does answer (the trained model declines 2), and it still adds claims the sheet does not make, such as "the fruit from an infected plant is not safe to eat" for mosaic, which its sheet does not say. So a better prompt gets about half way, and training gets the rest. This is one draw of examples, run once. Picking other examples by their test score would tune on the test.

On an Apple M4 Pro the served adapter answers in about 1 second. Its answers match the GPU run's word for word on 11 of 12 test questions tried.

## Running it

Install the root `requirements.txt`. Training the answerer and running the teacher need `qa/requirements-gpu.txt` on a GPU. The models download from Hugging Face on first use. The commands run from `P4/`, so P2's PlantDoc download folder is `../data/plantdoc` and P2's runs are in `../WORK/P2/runs` (see the root README). `dev_logits/` holds the classifier outputs and finder boxes for the 110 development photos, so `python fit_gate.py --logits dev_logits` reproduces `gate.json` and `results/gate_fit.json` without running any model.

```bash
cd P4
python p2_logits.py --runs ../WORK/P2/runs --photos ../data/plantdoc --out LOGITS   # or use dev_logits/
python fit_gate.py --logits LOGITS                     # gate.json and results/gate_fit.json
python passages.py                                     # fetch the 8 sheets into .cache/ (git-ignored)
python build_advice.py                                 # results/advice_table.json and review_sheet_blank.md
python validate_source_check.py                        # results/source_check_validation.json
python trace_dev.py --runs ../WORK/P2/runs --logits LOGITS --photos ../data/plantdoc
python demo.py --runs ../WORK/P2/runs --share             # Gradio app with P4's finder, --share prints a public link
python -m pytest tests

python qa/sheets.py                                    # the 100 training sheets, into .cache/
python qa/make_data.py --out DATA                      # the teacher writes examples (GPU)
python qa/rebuild_data.py --out DATA                   # or: the exact files the adapter was trained on, from qa/data
python qa/train.py --data DATA --out ADAPTER           # LoRA (GPU)
cp DATA/stats.json results/qa_data_stats.json
cp ADAPTER/train_log.json results/qa_train_log.json
python qa/to_float16.py --adapter ADAPTER --out qa/writer_lora   # the float16 copy the app loads
python qa/evaluate.py --system student --adapter ADAPTER
python qa/evaluate.py --system teacher
python qa/evaluate.py --pick-examples DATA             # qa/fewshot_examples.json
python qa/evaluate.py --system fewshot
python qa/evaluate.py --score                          # results/qa_eval.json
```

`fit_gate.py` takes 3 seconds, `build_advice.py` about 1 minute on an Apple M4 Pro, and the trace about 1 minute. The trace agrees with the gate on the saved logits for all 110 photos. `train.py` saves the adapter in float32. The copy in `qa/writer_lora` is the same adapter in float16 (18 MB), written by `qa/to_float16.py`.

## Files

| File | Contents |
| --- | --- |
| `gate.json` | Fitted gate for every run. The demo and the final run load it |
| `dev_logits/` | Classifier outputs and finder boxes for the 110 development photos, the input of `fit_gate.py` |
| `qa/writer_lora/` | The answerer's trained adapter |
| `qa/tomato_questions.json` | The 48 test questions, with the sheet sentences that answer each |
| `qa/fewshot_examples.json` | The 3 worked examples for the prompt-only comparison |
| `results/gate_fit.json` | Every gate number above, per run, with per-photo outcomes |
| `results/advice_table.json` | Every card, sign and question, with the writer's raw answers and each check result |
| `results/review_sheet.md` | The two-teammate check, filled in |
| `results/review_sheet_blank.md` | The same sheet as `build_advice.py` writes it |
| `qa/data/` | The answerer's 974 training and 66 validation examples: `make_data.py`'s output with the sheet text left out (sheet, question, teacher answer). `qa/rebuild_data.py` puts the text back |
| `results/source_check_validation.json` | The check's test on altered sentences |
| `results/dev_traces.json` | All 110 development photos through every stage |
| `results/qa_data_stats.json`, `results/qa_train_log.json` | How many training examples were kept, and the training log |
| `results/qa_answers_*.json`, `results/qa_eval.json` | Every test answer from the four answerers, and their scores |
