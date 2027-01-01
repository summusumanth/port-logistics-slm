---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
license: apache-2.0
language: [en]
pipeline_tag: text-generation
datasets: [{owner}/port-logistics-qa]
tags: [lora, peft, logistics, ports, shipping, question-answering]
---

# Qwen2.5-0.5B-Instruct + LoRA for port & logistics Q&A

A LoRA adapter that turns [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) into a
port, shipping and logistics assistant: terminal operations, containers, Incoterms 2020, shipping documents and
EDI, vessels, chartering, regulation (SOLAS, IMDG, ISPS, customs) and port KPIs.

* Code, training pipeline and full write-up: **[GitHub]({github})**
* Training data: [{owner}/port-logistics-qa](https://huggingface.co/datasets/{owner}/port-logistics-qa)
* Sibling model trained from scratch: [{owner}/port-logistics-gpt-28m](https://huggingface.co/{owner}/port-logistics-gpt-28m)

## Usage

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

repo = "{owner}/port-logistics-qwen2.5-0.5b-lora"
model = AutoPeftModelForCausalLM.from_pretrained(repo)
tok = AutoTokenizer.from_pretrained(repo)

messages = [
    {"role": "system", "content": "You are a port and logistics domain assistant. Answer concisely."},
    {"role": "user", "content": "What does VGM stand for?"},
]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=96, do_sample=False)
print(tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True))
# Verified Gross Mass. VGM stands for Verified Gross Mass.
```

Use the same system prompt: the adapter was trained with it.

Or with the script in this repo:

```powershell
hf download {owner}/port-logistics-qwen2.5-0.5b-lora --local-dir port-logistics-lora
cd port-logistics-lora
pip install -r requirements.txt
python inference.py -q "What is demurrage?"
python inference.py                                   # interactive
python inference.py --variant v3-contrast -q "..."    # an experimental variant
python inference.py --merge-to merged_model           # standalone model without peft
```

## What's in this repo

| Path | Adapter | Use |
|---|---|---|
| *(root)* | trained on all 200 terms | **recommended** |
| `variants/heldout-30-terms/` | trained with 30 terms held out | research: measures what transfers from pretraining |
| `variants/v3-contrast/` | all terms + contrast pairs for confused concepts | experimental: better on confused pairs, worse on facts |
| `eval/` | metrics and every generated eval answer for each adapter | |

## Training

Same recipe as the from-scratch model, so the two are comparable: answer-only loss on question → answer pairs,
plus 50% domain text mixed in (replay) so finetuning doesn't erase knowledge.

LoRA rank 16, alpha 32, dropout 0.05 on all attention and MLP projections (8.8M trainable parameters, 1.75%).
AdamW lr 2e-4, 3 epochs, batch 8 × 2 gradient accumulation, about 30 minutes on an RTX 4050 laptop GPU (6 GB).

## Results

Held-out evals: 698 generated-answer and 498 multiple-choice questions, worded differently from training.

| Model | Bits/char ↓ | MC all | Fact acc seen | Gen pass all | Contrast probes |
|---|---|---|---|---|---|
| Qwen2.5-0.5B zero-shot | 0.783 | 62.5% | 20.7% | 2.9% | – |
| + LoRA, 30 terms held out | 0.304 | 97.8% | 86.2% | 96.4% | – |
| **+ LoRA, all 200 terms (this adapter)** | 0.307 | **98.8%** | **90.8%** | **98.4%** | 62.5% |
| + LoRA v3, contrast pairs | **0.286** | 97.8% | 82.8% | 96.3% | **75.0%** |

MC: 4-option multiple choice scored by log-likelihood. Fact acc: the answer contains the reference fact.
Gen pass: correct facts, or definitions with ROUGE-L ≥ 0.6. Contrast probes: 16 questions on easily confused pairs.
Definitions are on [GitHub]({github}/blob/main/docs/EVALUATION.md).

## Limitations

* It knows the 200 terms in its training data and little else about the domain.
* It still confuses closely related concepts: demurrage vs detention, DPU vs DDP, despatch vs demurrage.
* Answers are short by design; asked for an email it writes a two-line note.
* Trained on synthetic, template-generated text. Don't rely on it for operational or legal decisions.

## License

Apache-2.0. Copyright 2026 Sumanth Mandavalli. See `LICENSE` and `NOTICE`.

This adapter is trained on [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
(Copyright 2024 Alibaba Cloud, Apache-2.0), and the tokenizer files in this repo come from it; its license is in
`LICENSE-Qwen2.5.txt`. Incoterms® is a registered trademark of the International Chamber of Commerce; this model is
not affiliated with or endorsed by the ICC.
