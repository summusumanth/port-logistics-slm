---
license: apache-2.0
language: [en]
pipeline_tag: text-generation
datasets: [{owner}/port-logistics-qa]
tags: [gpt, from-scratch, logistics, ports, shipping]
---

# Port & logistics GPT (28M, trained from scratch)

A small GPT (8 layers, 8 heads, 512 dimensions, 256-token context, ~28M parameters) trained from scratch to answer
port, shipping and logistics questions. It was trained on
[{owner}/port-logistics-qa](https://huggingface.co/datasets/{owner}/port-logistics-qa).

These are PyTorch checkpoints, not a `transformers` model. `inference.py` and `slm/scratch/model.py` load and run them.

* Code, training pipeline and full write-up: **[GitHub]({github})**
* Sibling LoRA model (more accurate): [{owner}/port-logistics-qwen2.5-0.5b-lora](https://huggingface.co/{owner}/port-logistics-qwen2.5-0.5b-lora)

## Files

| Path | What it is |
|---|---|
| `v2/finetuned.pt` | **Recommended.** v2 model after instruction finetuning |
| `v2/tokenizer.json` | Byte-level BPE tokenizer (4,778 tokens) with chat tokens `<|user|> <|assistant|> <|end|>` |
| `v1/` | First version, kept for comparison |
| `inference.py` | Load a checkpoint and ask questions |
| `slm/scratch/model.py` | The model code `inference.py` loads; training code is on [GitHub]({github}) |
| `results/` | Metrics per model |

## Usage

`inference.py` in this repo loads the checkpoint and answers questions. It uses local files when run from a
downloaded copy, and downloads what it needs otherwise.

```powershell
hf download {owner}/port-logistics-gpt-28m --local-dir port-logistics-gpt
cd port-logistics-gpt
pip install -r requirements.txt
python inference.py -q "What is demurrage?"
python inference.py                                   # interactive
python inference.py --version v1 -q "What does FOB stand for?"
```

With the GitHub project cloned: `python -m slm.inference gpt -q "What is demurrage?"`.

```python
from inference import PortLogisticsGPT

bot = PortLogisticsGPT()  # v2/finetuned.pt
print(bot.ask("What does VGM stand for?"))
# A: Verified Gross Mass. VGM stands for Verified Gross Mass.
```

Questions should be in the style of the training data (definitions, acronyms, short facts). Greedy decoding is the
default; pass `--temperature 0.7` for sampling.

## Results

| Model | Bits/char ↓ | MC all | MC unseen | Fact acc seen | Fact acc unseen | Gen pass all |
|---|---|---|---|---|---|---|
| v1 finetuned | 0.774 | 85.1% | 78.9% | 36.8% | 18.2% | 82.5% |
| **v2 finetuned** | **0.624** | **90.8%** | **85.9%** | **67.8%** | **54.5%** | **90.4%** |

v2 fixes over v1: more sentence templates and question phrasings, dropout 0.2, short-answer-first facts, and 50%
pretraining text replayed during finetuning, which stopped it forgetting pretraining knowledge.

## Limitations

A tiny model trained on synthetic text from one knowledge base. It knows the 200 terms it was built on and little
else.

## License

Apache-2.0. Copyright 2026 Sumanth Mandavalli. See `LICENSE` and `NOTICE`.
Incoterms® is a registered trademark of the International Chamber of Commerce; this model is not affiliated with or
endorsed by the ICC.
