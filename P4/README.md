# [P4] Triage Gate, Advice and Answerer

P4 turns P2's classification into one of four actions: ask for a clearer photo (retake), give care steps (advise), ask one either-or question about what the leaves look like (ask), or refer the gardener to the UW-Madison Plant Disease Diagnostics Clinic (refer). After a diagnosis, it answers the gardener's own questions from the disease's fact sheet. Stage 1 is P3's leaf finder (`P3/finder.py`), whose two prompts ("a photo of a leaf", "a tomato leaf") are the ones the gate was fitted on.

- **Gate** (`gate.py`, `fit_gate.py`): averages P2's three lab-and-garden networks (seeds 0 to 2), each run on the finder's box and on the whole photo, then picks the action with fitted thresholds (`gate.json`)
- **Care cards and questions** (`build_advice.py`): written ahead of time by the answerer from the 8 fact sheets (`passages.py`), saved in `results/advice_table.json`
- **Step-to-source check** (`source_check.py`): passes a sentence only if every content word, number and negation is in the sheet sentence it cites. A failing sentence is shown as a quote of that sheet sentence
- **Answerer** (`answerer.py`, `qa/`): Qwen2.5-1.5B-Instruct with a LoRA adapter trained here (`qa/writer_lora`). It replies in 1 to 3 sentences that each cite the sheet, or with `NOT IN SHEET`
- **Demo** (`demo.py`): a Gradio app that runs every stage

## Setup

Gate, fitted on P2's 110 scored development photos (`dev_logits/`):
- One temperature rescales the averaged log-probabilities
- Retake cutoff: the finder score that sends under 5% of photos to retake
- Advise and ask thresholds: the most right advice with wrong advice under 5% and questions under 25%
- Questions are allowed because the top two classes hold the true class on 79% of photos (the proposal asked for 70%)
- Early blight and Septoria leaf spot are merged into one class, since their care steps share 91% of their words

Answerer:
- Data: 100 UW-Madison fact sheets on diseases the app does not cover. Qwen2.5-14B-Instruct-AWQ wrote 12 questions per sheet and answered them, and only answers that pass the app's rules were kept: 974 training examples, and 66 validation examples from 6 sheets left out of training
- Loss: next-token cross-entropy on the answer tokens only
- LoRA rank 8, alpha 16, dropout 0.05, 9.2M trained parameters, base model frozen
- 2 epochs, learning rate 0.0002, 16 examples per update, 8 minutes on one RTX 5070 Ti

## Results

Gate on the 110 development photos ("held out" fits on 3 of 4 folds and scores the fourth):

| | Retake | Right advice | Wrong advice | Question | Referral |
| --- | --- | --- | --- | --- | --- |
| Baseline, 8 classes | 4.5% | 6.4% | 4.5% | 0.9% | 83.6% |
| Lab and garden, 8 classes | 4.5% | 16.4% | 4.5% | 4.5% | 70.0% |
| Lab and garden, merged (served) | 4.5% | 15.5% | 4.5% | 17.3% | 58.2% |
| Lab and garden, merged, held out | 4.5% | 16.4% | 5.5% | 16.4% | 57.3% |

**NOTE:** the risk test (referral under 50%) still fails with the merge. The final-photo numbers are in the root README.

All 32 care steps and all 7 symptom descriptions used in questions pass the check, and all 34 class pairs get a question. On altered copies of the 143 care sentences, the check flags every changed negation or number, every added instruction, and 16 of 21 swapped products or actions (`results/source_check_validation.json`). `results/review_sheet.md` is the two-teammate check of every shown step.

Answerer on 48 questions about the app's 8 tomato sheets (32 the sheet answers, 16 it does not), written before any model answered them. An answer is right if it cites a sentence that answers the question and every sentence passes the check, or if it replies `NOT IN SHEET` when the sheet does not answer:

| Answerer | Right, of 48 |
| --- | --- |
| 1.5B as downloaded | 7 |
| 1.5B with 3 worked examples in the prompt | 25 |
| 1.5B with the adapter | 41 |
| 14B teacher | 41 |
| 1.5B with the adapter, as the app runs it (served) | 39 |

The first four rows run in vLLM (`qa/evaluate.py`), and every answer is in `results/qa_eval.json`. The app runs the model with Hugging Face Transformers, so it also works on a laptop, and there the same adapter answers 39 (`results/qa_eval_app.json`, made by the notebook's answerer test). Two answers change: one cites a symptom sentence instead of the answering one, and one replies NOT IN SHEET although the sheet answers it. The two runs also use different environments: `qa/requirements-gpu.txt` for vLLM (transformers 5.22.2) and the root `requirements.txt` for the app (transformers 5.18.0).

## Running it

Do the setup in the root README first. Training the answerer and running the teacher need `qa/requirements-gpu.txt` on a GPU. From `P4/`:

```bash
python fit_gate.py --logits dev_logits     # gate.json and results/gate_fit.json from the saved inputs, 3 seconds (fetches the 8 fact sheets for the merge's care-word overlap)
python fit_gate.py --runs ../WORK/P2/runs --photos ../data/plantdoc --logits LOGITS   # or: build the inputs into LOGITS first, then fit
python passages.py                          # the 8 fact sheets, into .cache/
python build_advice.py                      # results/advice_table.json and review_sheet_blank.md
python validate_source_check.py             # results/source_check_validation.json
python trace_dev.py --runs ../WORK/P2/runs --logits LOGITS --photos ../data/plantdoc
python demo.py --runs ../WORK/P2/runs --share   # Gradio app, --share prints a public link
python -m pytest tests

python qa/sheets.py                         # the 100 training sheets, into .cache/
python qa/make_data.py --out DATA           # the teacher writes the examples (GPU)
python qa/rebuild_data.py --out DATA        # or: the exact training files, from qa/data
python qa/train.py --data DATA --out ADAPTER
cp DATA/stats.json results/qa_data_stats.json
cp ADAPTER/train_log.json results/qa_train_log.json
python qa/to_float16.py --adapter ADAPTER --out qa/writer_lora   # the float16 copy the app loads
python qa/evaluate.py --system student --adapter ADAPTER
python qa/evaluate.py --system teacher
python qa/evaluate.py --pick-examples DATA  # qa/fewshot_examples.json
python qa/evaluate.py --system fewshot
python qa/evaluate.py --score               # results/qa_eval.json
```

## References

- Guo et al. On Calibration of Modern Neural Networks. ICML 2017. (temperature)
- Geifman, El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS 2017. (thresholds under a risk limit)
- Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024. (Qwen2.5-1.5B-Instruct and Qwen2.5-14B-Instruct-AWQ)
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
- Kim, Rush. Sequence-Level Knowledge Distillation. EMNLP 2016.
- Lin et al. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. MLSys 2024.
- Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023. (teacher runs)
- UW-Madison Plant Disease Diagnostics Clinic fact sheets D0012, D0046, D0068, D0100, D0115 and A1691, and 100 others for training. UConn IPM, Leaf Mold of Tomato. NC State Extension, Tomato Yellow Leaf Curl Virus.
