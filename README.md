# Port & Logistics Small Language Models

Question-answering models for the port and logistics industry, built two ways from the same data and scored on
the same held-out evals:

1. **A 28M-parameter GPT trained from scratch**: tokenizer, transformer, pretraining and finetuning in plain
   PyTorch (pretraining ~9 min, finetuning ~1 min).
2. **Qwen2.5-0.5B-Instruct finetuned with LoRA**: 8.8M trainable parameters (1.75% of the model), ~30 min.

Everything trains on one laptop GPU (RTX 4050, 6 GB).

| | Hugging Face |
|---|---|
| Dataset | [sumanthmandavalli/port-logistics-qa](https://huggingface.co/datasets/sumanthmandavalli/port-logistics-qa) |
| LoRA model (recommended) | [sumanthmandavalli/port-logistics-qwen2.5-0.5b-lora](https://huggingface.co/sumanthmandavalli/port-logistics-qwen2.5-0.5b-lora) |
| From-scratch GPT | [sumanthmandavalli/port-logistics-gpt-28m](https://huggingface.co/sumanthmandavalli/port-logistics-gpt-28m) |

```text
$ python -m slm.inference lora -q "What does VGM stand for?"
A: Verified Gross Mass. VGM stands for Verified Gross Mass.

$ python -m slm.inference gpt -q "What is a TEU?"
A: Twenty-foot Equivalent Unit. TEU stands for Twenty-foot Equivalent Unit.
```

---

## Results

Same 698 generated-answer and 498 multiple-choice questions for every model, all worded differently from training.

| Model | Bits/char ↓ | MC all | Fact acc seen | Fact acc unseen | Gen pass all |
|---|---|---|---|---|---|
| GPT v1 (baseline) | 0.774 | 85.1% | 36.8% | 18.2% | 82.5% |
| **GPT v2 (improved)** | 0.624 | 90.8% | 67.8% | **54.5%** | 90.4% |
| Qwen2.5-0.5B zero-shot | 0.783 | 62.5% | 20.7% | 18.2% | 2.9% |
| Qwen + LoRA (30 terms held out) | 0.304 | 97.8% | 86.2% | 9.1% | 96.4% |
| **Qwen + LoRA, all 200 terms** | 0.307 | **98.8%** | **90.8%** | 81.8%† | **98.4%** |

* **MC**: 4-option multiple choice scored by log-likelihood (chance 25%). **Fact acc**: the generated answer
  contains the reference fact. **Gen pass**: correct facts, or definitions with ROUGE-L ≥ 0.6.
* **seen**: term was in finetuning, question worded differently. **unseen**: one of 30 terms held out of
  finetuning. † The all-terms model trained on those too.
* The full table (9 models, including the v3 contrast-pair experiments) is in [artifacts/report.md](artifacts/report.md),
  and the story behind every number is in [docs/MODEL_BUILDING.md](docs/MODEL_BUILDING.md).

![training curves](artifacts/training_curves.png)

---

## Quick start

No training needed: `slm.inference` downloads the published models from Hugging Face when they aren't in
`artifacts/`.

```powershell
git clone https://github.com/summusumanth/port-logistics-slm.git
```

```powershell
cd port-logistics-slm
```

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python -m slm.inference lora -q "What is demurrage?"
```

Leave out `-q` for an interactive prompt. From Python:

```python
from slm.inference import PortLogisticsGPT, PortLogisticsQwen

print(PortLogisticsQwen().ask("Which Incoterm makes the seller pay import duties?"))
print(PortLogisticsGPT().ask("What does ISPS stand for?"))
```

On a CPU-only machine, install torch without the `--index-url`. On macOS/Linux use `.venv/bin/python`.

---

## Training pipeline

One command runs everything in order (~1.5 hours on an RTX 4050):

```powershell
.venv\Scripts\python run_pipeline.py
```

| Stage | What it does | Module |
|---|---|---|
| `data` | knowledge base → corpus, instruction pairs, eval sets; leakage check | `slm.data.build_data` |
| `tokenizer` | byte-level BPE on the corpus | `slm.data.tokenizer` |
| `pretrain` | GPT next-token pretraining | `slm.scratch.pretrain` |
| `eval-base` | evaluate the pretrained GPT | `slm.evaluation.evaluate` |
| `finetune` | instruction finetuning, answer-only loss, 50% replay (v2) | `slm.scratch.finetune` |
| `eval` | evaluate the finetuned GPT | `slm.evaluation.evaluate` |
| `lora` | Qwen zero-shot eval, LoRA finetune (30 terms held out), eval | `slm.lora.finetune`, `slm.lora.evaluate` |
| `lora-full` | same recipe on all 200 terms: **the recommended model** | `slm.lora.finetune`, `slm.lora.evaluate` |
| `lora-v3` | experimental: all terms + contrast pairs | `slm.lora.finetune`, `slm.lora.evaluate` |
| `report` | results table + training curves | `slm.evaluation.report` |

```powershell
.venv\Scripts\python run_pipeline.py --versions v2                    # only the improved GPT
```

```powershell
.venv\Scripts\python run_pipeline.py --versions v2 --from finetune    # resume from a stage
```

```powershell
.venv\Scripts\python run_pipeline.py --only lora-full                 # one stage
```

The LoRA stages need the base model in `models/` (~1 GB, downloaded once):

```powershell
.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json','*.safetensors','*.txt','LICENSE'])"
```

Every script documents its options: `python -m slm.scratch.pretrain --help`.

---

## Project structure

```
port-logistics-slm/
├── run_pipeline.py              the whole pipeline in one command; version settings in VERSIONS
├── slm/                         source code (a Python package)
│   ├── paths.py                 every folder location; SLM_RUN=v1|v2 picks the version
│   ├── common.py                GPU/mixed-precision setup, JSONL helpers, portable paths for logs
│   ├── data/
│   │   ├── knowledge_base.py    200 hand-written terms, 98 facts, 11 categories: edit this to add knowledge
│   │   ├── contrasts.py         contrast pairs for confused concepts + 16 held-out probes (v3)
│   │   ├── build_data.py        corpus, instruction pairs, eval sets, leakage check
│   │   └── tokenizer.py         byte-level BPE, chat format, corpus encoding
│   ├── scratch/                 the from-scratch GPT
│   │   ├── model.py             decoder-only transformer
│   │   ├── pretrain.py          next-token pretraining
│   │   ├── finetune.py          instruction finetuning with replay
│   │   └── chat.py              ask a local checkpoint
│   ├── lora/                    LoRA on Qwen2.5-0.5B-Instruct
│   │   ├── prompting.py         system prompt + chat template, shared by training, eval and inference
│   │   ├── finetune.py          LoRA training
│   │   └── evaluate.py          evals for Hugging Face models
│   ├── evaluation/
│   │   ├── metrics.py           grading shared by every model
│   │   ├── evaluate.py          evals for GPT checkpoints
│   │   └── report.py            results table + training curves
│   └── inference/               ask either model; local checkpoints or the Hub
│       ├── gpt.py  lora.py
│       └── __main__.py          python -m slm.inference {gpt,lora}
├── tests/                       grading rules, data integrity, model, end-to-end inference
├── scripts/
│   ├── publish_hf.py            publish dataset + models to the Hugging Face Hub
│   └── hf/                      model/dataset cards and standalone inference.py for the Hub repos
├── licenses/                    third-party licenses (Qwen2.5)
├── NOTICE  LICENSE              copyright, attributions, Apache-2.0
├── docs/
│   ├── MODEL_BUILDING.md        how every model was built, and why
│   ├── DATASET.md               data generation, files and formats
│   └── EVALUATION.md            metrics, splits, how to run evals
└── artifacts/                   training outputs (only results/, report.md and the curves are in git)
```

Not in git, because they're large or generated: `data/processed/` (on the Hub as the dataset), `artifacts/v1`,
`v2`, `lora*` (on the Hub as the models), and `models/` (the Qwen base model).

---

## Development

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

```powershell
.venv\Scripts\python -m pytest
```

```powershell
.venv\Scripts\ruff format . ; .venv\Scripts\ruff check .
```

Publish to Hugging Face after retraining (needs `hf auth login`):

```powershell
.venv\Scripts\python scripts\publish_hf.py
```

---

## Limitations

* The corpus is generated from a hand-written knowledge base, so the models know these 200 terms and little else
  about the domain.
* The from-scratch GPT answers every question as if it were about logistics.
* The LoRA model invents facts for terms it never saw in finetuning, and still confuses closely related concepts
  (demurrage/detention, DPU/DDP, despatch/demurrage). See [docs/MODEL_BUILDING.md §7](docs/MODEL_BUILDING.md#7-v3-contrast-pairs-for-confused-concepts-experimental).
* Finetuning taught a terse style: asked to write an email, the LoRA model gives a two-line note.

## Next steps

1. **Real text:** SOPs, terminal operating system manuals, tariff documents, berth and yard planning notes.
2. **Fix confused pairs differently:** preference training (DPO) with the wrong answers as rejected examples, or
   retrieval from the knowledge base at answer time.
3. **Larger base:** Qwen2.5-1.5B with 4-bit QLoRA fits in 6 GB.
4. **"I don't know":** examples where the right answer is out of scope.

## License

Copyright 2026 Sumanth Mandavalli. Code, data and model weights are released under the
[Apache License 2.0](LICENSE); see [NOTICE](NOTICE) for attributions.

* The LoRA models build on [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
  Copyright 2024 Alibaba Cloud, Apache-2.0 ([licenses/Qwen2.5-LICENSE.txt](licenses/Qwen2.5-LICENSE.txt)).
* The dataset is synthetic, generated from a hand-written knowledge base; it contains no text copied from
  third-party publications.
* Incoterms® is a registered trademark of the International Chamber of Commerce. This project is not affiliated
  with or endorsed by the ICC.
