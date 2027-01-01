---
language: [en]
license: apache-2.0
task_categories: [question-answering, text-generation]
tags: [logistics, ports, shipping, synthetic]
pretty_name: Port & Logistics QA
configs:
  - config_name: sft
    data_files:
      - split: train
        path: v2_full/sft_train.jsonl
      - split: validation
        path: v2_full/sft_val.jsonl
  - config_name: eval_qa
    data_files:
      - split: test
        path: v2_full/eval/eval_qa.jsonl
  - config_name: eval_mc
    data_files:
      - split: test
        path: v2_full/eval/eval_mc.jsonl
---

# Port & Logistics QA

Synthetic training and evaluation data for the port and logistics domain. It was generated from a hand-written
knowledge base of 200 terms and 98 facts across 11 categories: containers, shipping documents and EDI, Incoterms 2020,
terminal equipment, berth and yard operations, vessels, charges and chartering, parties, regulation
(SOLAS, IMDG, ISPS, customs) and port KPIs.

Code that generates it, and how the models were built: **[GitHub]({github})**

Used to train [{owner}/port-logistics-gpt-28m](https://huggingface.co/{owner}/port-logistics-gpt-28m) and
[{owner}/port-logistics-qwen2.5-0.5b-lora](https://huggingface.co/{owner}/port-logistics-qwen2.5-0.5b-lora).

## Contents

| Path | What it is |
|---|---|
| `v2_full/sft_train.jsonl`, `sft_val.jsonl` | Instruction pairs `{"prompt", "response", "term"}` (4,635 / 243), the latest version |
| `v2_full/pretrain_train.txt`, `pretrain_val.txt` | Domain corpus (~33M characters): glossary articles, FAQ pages, narratives |
| `v2_full/eval/eval_qa.jsonl` | 698 generated-answer questions, worded differently from training |
| `v2_full/eval/eval_mc.jsonl` | 498 four-option multiple-choice questions |
| `v2_full/eval/split.json` | Which terms are held out of finetuning (30 of 200) |
| `v3_full/` | v2_full plus 72 contrast pairs for easily confused concepts (experimental) |
| `v1/`, `v2/`, `eval/` | Earlier versions, kept for reproducing the reported results (`v2/` and `v3_full/` use the `v2_full/` corpus) |

Validation text uses sentence templates never seen in training. The build fails if any eval question appears in
the finetuning data or the corpus.

## Usage

```python
from datasets import load_dataset

sft = load_dataset("{owner}/port-logistics-qa", "sft")  # train / validation
eval_mc = load_dataset("{owner}/port-logistics-qa", "eval_mc")  # test
eval_qa = load_dataset("{owner}/port-logistics-qa", "eval_qa")  # test
```

## Limitations

All text is template-generated from one knowledge base, so the phrasing is repetitive. It is not a substitute for
real operational documents.

## License

Apache-2.0. Copyright 2026 Sumanth Mandavalli. See `LICENSE` and `NOTICE`.

All text is synthetic, generated from a hand-written knowledge base; none of it is copied from third-party
publications. Incoterms® is a registered trademark of the International Chamber of Commerce; this dataset
describes the Incoterms 2020 rules in its own words and is not affiliated with or endorsed by the ICC.
