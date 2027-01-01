# Evaluation

Both model types are graded by **the same code** (`slm/evaluation/metrics.py`) on **the same questions**
(`data/processed/eval/`), so every row of the results table is directly comparable.

| Script | Evaluates |
|---|---|
| `slm/evaluation/evaluate.py` | from-scratch GPT checkpoints |
| `slm/lora/evaluate.py` | Hugging Face models: Qwen zero-shot, or Qwen + a LoRA adapter |
| `slm/evaluation/report.py` | builds `artifacts/report.md` and `artifacts/training_curves.png` from `artifacts/results/*.json` |

## What is measured

| Metric | How | Why |
|---|---|---|
| **Bits/char** (val) | Cross-entropy on the held-out domain text, converted from per-token to per-character | How well the model knows domain language. Per-character makes a 4.8k-token and a 152k-token tokenizer comparable. Lower is better. |
| **MC** accuracy | 498 four-option questions. Each option is scored by the model's average log-probability as the answer; the highest wins. Chance = 25%. | Tests knowledge without depending on wording: the model only has to prefer the right answer. |
| **Fact acc** | A generated answer is correct if it contains the reference fact (whole words), or ≥ 80% of its content words; "no" answers must say no/not. | Did the model recall the specific fact ("Class 3", "Verified Gross Mass")? |
| **Def ROUGE-L** | Word-level longest-common-subsequence F1 between the generated definition and the reference. | How close a free-text definition is to the reference. |
| **Gen pass** | Facts correct, or definitions with ROUGE-L ≥ 0.6. | One number for generated answers. |
| **Contrast probes** | 16 scenario questions on easily confused pairs. The answer's **first sentence** must contain the right concept and must not contain the confused one. | Targets the errors the main eval can't see (demurrage vs detention, DPU vs DDP, ...). |

Generation is greedy (temperature 0), so results are reproducible.

## Splits

* **seen**: the term was in finetuning, but the eval question is worded in a way never trained on.
* **unseen**: one of the 30 terms kept out of finetuning. The model only met it in the pretraining corpus, so this
  measures transfer. (For the all-terms models those terms *were* trained on; the table marks those columns †.)

Results are broken down by split and question type, e.g. `mc_accuracy["unseen/fact"]`.

## Outputs

Every evaluated model writes:

* `artifacts/results/<name>.json`: all metrics
* `eval_samples_<name>.jsonl`: every question, reference, generated answer and score, next to the checkpoint.
  **Read these.** They're how the v1 problems were found.
* `probe_samples_<name>.jsonl`: LoRA models only, the contrast-probe answers

## Running it

```powershell
# a from-scratch checkpoint
$env:SLM_RUN="v2"; python -m slm.evaluation.evaluate --ckpt artifacts/v2/finetuned.pt --name v2_finetuned

# a LoRA adapter (or omit --adapter for the zero-shot base model)
python -m slm.lora.evaluate --adapter artifacts/lora_full/adapter --name qwen_lora_full

# only the contrast probes, merged into an existing results file
python -m slm.lora.evaluate --adapter artifacts/lora_full/adapter --name qwen_lora_full --probes_only

# quick smoke test on 20 questions per set
python -m slm.lora.evaluate --adapter artifacts/lora_full/adapter --name smoke --limit 20

# rebuild the table and curves
python run_pipeline.py --only report
```

## Caveats

* The zero-shot Qwen row understates that model: it often answers correctly in different words, which ROUGE-L
  penalises.
* "Fact acc unseen" rests on 11 questions, and the contrast probes on 16. Differences of one or two questions are
  noise.
* The unit tests in `tests/test_metrics.py` pin down the grading rules above.
