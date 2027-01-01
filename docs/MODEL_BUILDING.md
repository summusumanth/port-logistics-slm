# How the models were built

This project builds two kinds of question-answering model for the port and logistics domain, from the same data,
and scores them with the same evals:

1. **A ~28M-parameter GPT trained from scratch**: tokenizer, architecture, pretraining and finetuning, all written
   here in plain PyTorch. Two versions: v1 (baseline) and v2 (improved after reading v1's failures).
2. **Qwen2.5-0.5B-Instruct finetuned with LoRA**: an open pretrained model adapted with the same data and the same
   recipe, so the comparison is fair. Three versions: held-out, all-terms (recommended), and v3 (contrast pairs).

Everything was trained on one laptop GPU (RTX 4050, 6 GB).

```mermaid
flowchart LR
    KB["knowledge_base.py<br/>200 terms · 98 facts"] --> BD["build_data.py"]
    CT["contrasts.py<br/>72 pairs · 16 probes"] -. v3 only .-> BD
    BD --> CORPUS["pretraining corpus<br/>~33M chars"]
    BD --> SFT["instruction pairs<br/>(SFT)"]
    BD --> EVAL["eval sets<br/>698 QA · 498 MC"]
    CORPUS --> TOK["BPE tokenizer"] --> PRE["GPT pretraining"] --> FT["GPT finetuning"]
    SFT --> FT
    CORPUS -. replay .-> FT
    QWEN["Qwen2.5-0.5B-Instruct"] --> LORA["LoRA finetuning"]
    SFT --> LORA
    CORPUS -. replay .-> LORA
    FT --> EV["evaluation<br/>same questions, same grading"]
    LORA --> EV
    EVAL --> EV
    EV --> REP["report.md<br/>training_curves.png"]
```

Contents:

1. [Domain knowledge](#1-domain-knowledge)
2. [Datasets](#2-datasets)
3. [The from-scratch GPT](#3-the-from-scratch-gpt)
4. [v1 → v2: reading the failures](#4-v1--v2-reading-the-failures)
5. [LoRA on Qwen2.5-0.5B](#5-lora-on-qwen25-05b)
6. [The all-terms LoRA model](#6-the-all-terms-lora-model-recommended)
7. [v3: contrast pairs for confused concepts](#7-v3-contrast-pairs-for-confused-concepts-experimental)
8. [Results](#8-results)
9. [What I learned](#9-what-i-learned)

---

## 1. Domain knowledge

`slm/data/knowledge_base.py`

There is no public port/logistics corpus to download, so the starting point is a hand-written knowledge base:
**200 terms in 11 categories**: containers, shipping documents and EDI messages, Incoterms 2020, terminal
equipment, berth and yard operations, vessels, charges and chartering, parties, regulation (SOLAS, IMDG, ISPS,
customs), supply chain and port KPIs.

Each entry has a definition and optional aliases. 72 terms also carry **98 facts**, and each fact is written four
ways: a training question, a differently worded eval question, a short answer, and a full sentence.

```python
E(
    "TEU",
    C,
    "the Twenty-foot Equivalent Unit, the standard unit for measuring container capacity ...",
    facts=[
        (
            "What does TEU stand for?",
            "TEU is the abbreviation of what?",
            "Twenty-foot Equivalent Unit",
            "TEU stands for Twenty-foot Equivalent Unit.",
        ),
        ...,
    ],
)
```

Everything downstream (corpus, finetuning pairs, eval sets) is generated from this file, so adding knowledge
means editing one place.

## 2. Datasets

`slm/data/build_data.py` → `data/processed/` (published as
[port-logistics-qa](https://huggingface.co/datasets/sumanthmandavalli/port-logistics-qa); details in
[DATASET.md](DATASET.md))

| Output | What it is |
|---|---|
| Pretraining corpus | ~33M characters of glossary articles, FAQ pages and narratives (a vessel port call, an import under CIF, yard congestion, a reefer, dangerous goods, a voyage charter, an LCL shipment) |
| Validation text | Written with templates **never used in training**, so its loss measures generalisation, not memorisation |
| Instruction pairs | "What is X?", "Which term describes …?", fact questions (1,375 in v1 → 3,970 in v2 → 4,635 with all terms) |
| Eval sets | 698 generated-answer and 498 multiple-choice questions, worded differently from training |
| Held-out split | 30 of the 200 terms are kept out of finetuning, to measure whether knowledge transfers from pretraining |

The build **fails if any eval question appears in the finetuning data or the corpus** (leakage check), so the
scores can't be inflated by memorised questions.

## 3. The from-scratch GPT

`slm/data/tokenizer.py`, `slm/scratch/`

**Tokenizer.** Byte-level BPE trained on the corpus. The domain vocabulary is small, so BPE stops at 4,778
tokens (v2), well below the 8,192 allowed. Special tokens define the chat format:

```
<|user|>
What does VGM stand for?
<|assistant|>
Verified Gross Mass. VGM stands for Verified Gross Mass.<|end|>
```

**Architecture** (`slm/scratch/model.py`): a decoder-only transformer.

| | |
|---|---|
| Layers / heads / width | 8 / 8 / 512 |
| Context | 256 tokens |
| Parameters | 27.6M |
| Blocks | pre-LayerNorm, causal self-attention (PyTorch SDPA), GELU MLP (4×) |
| Embeddings | learned positions; input and output embeddings tied |

**Pretraining** (`slm/scratch/pretrain.py`): next-token prediction on the corpus. AdamW (lr 6e-4 → 6e-5,
weight decay 0.1), 300-step warmup then cosine decay, batch 32 × 256 tokens, bf16 mixed precision, about 60k
tokens/s. The checkpoint with the best validation loss is kept. v2: 4,000 iterations in about 9 minutes.

**Finetuning** (`slm/scratch/finetune.py`): question → answer pairs. The loss covers **only the answer tokens**,
because the model should learn to answer, not to predict questions. lr 1e-4, batch 32, about 1 minute.

## 4. v1 → v2: reading the failures

Every generated eval answer is saved (`eval_samples_*.jsonl`), and reading v1's wrong answers showed two problems
the headline number (85% multiple choice) hid:

1. **It memorised question wording, not the subject.** Each fact had one training phrasing, so a reworded question
   pulled up an unrelated memorised answer. Asked "FOB is the abbreviation of what?", it gave the definition of AEO.
2. **Finetuning erased pretraining knowledge.** On held-out terms, generated-answer accuracy *fell* from 64% after
   pretraining to 36% after finetuning.

| Problem | v2 fix |
|---|---|
| Overfitting a repetitive corpus | 12 more sentence templates, wrapped fact statements, dropout 0.1 → 0.2 |
| Memorising question wording | More question phrasings, acronym variants, subject-centred prompts ("What do you know about X?") |
| Short facts buried in sentences | Answers start with the short answer: "Class 3. IMDG Class 3 covers flammable liquids." |
| Forgetting pretraining knowledge | 50% pretraining text mixed into finetuning (**replay**) |
| Format and knowledge disconnected | Chat-format Q&A pages inside the pretraining corpus |

Result: seen-fact accuracy 36.8% → 67.8%, held-out-term facts 18.2% → 54.5%, multiple choice 85.1% → 90.8%.

The version settings live in one place, `VERSIONS` in [`run_pipeline.py`](../run_pipeline.py).

## 5. LoRA on Qwen2.5-0.5B

`slm/lora/`

Qwen2.5-0.5B-Instruct is finetuned with **the same v2 recipe**: the same pairs with answer-only loss, plus 50%
domain text as replay. Only low-rank adapters are trained; the base weights stay frozen.

| | |
|---|---|
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | all attention and MLP projections (q, k, v, o, gate, up, down) |
| Trainable parameters | 8.8M of 503M (1.75%) |
| Optimiser | AdamW, lr 2e-4, 3 epochs, batch 8 × 2 gradient accumulation |
| Time | about 30 minutes |

A batch of 16 ran out of memory: Qwen's 152k-token vocabulary makes the output layer large. The prompt
(`slm/lora/prompting.py`) is shared by training, evaluation and inference, so they can't drift apart.

* **Best almost everywhere:** 97.8% multiple choice, 96.4% generated answers, 86% on seen facts, and it keeps
  general knowledge ("What is the capital of France?" → "Paris").
* **Weak spot: held-out facts (1 of 11).** It answers in the learned style with invented content ("BAF stands for
  Bay, Arrival and Departure"). The from-scratch v2 gets 6 of 11, because the domain text was its entire training
  rather than a thin layer on top.

## 6. The all-terms LoRA model (recommended)

The held-out split exists to measure transfer; a model you'd actually use should learn every term. The
`lora-full` stage rebuilds the v2 data with no held-out terms (`data/processed/v2_full`, 4,635 pairs; the shared
eval files are untouched) and trains the same recipe.

* Generated answers 96.4% → **98.4%**, multiple choice 97.8% → **98.8%**, seen facts 86.2% → **90.8%**.
* Facts about the 30 formerly held-out terms: 9.1% → 81.8% ("BAF" is now "Bunker Adjustment Factor").
* Still wrong on closely related pairs: demurrage/detention, DPU/DDP, despatch/demurrage.

This is the model published at the root of
[port-logistics-qwen2.5-0.5b-lora](https://huggingface.co/sumanthmandavalli/port-logistics-qwen2.5-0.5b-lora)
and the default in `slm.inference`.

## 7. v3: contrast pairs for confused concepts (experimental)

`slm/data/contrasts.py`

To fix the confused pairs, v3 adds **72 contrastive training questions** for five pairs (demurrage/detention,
DPU/DDP, demurrage/despatch, COARRI/CODECO, odd/even bays), plus extra acronym and alias phrasings. It's measured
on **16 contrast probes**: scenario questions in new wording ("The importer kept the line's container at their
factory a week past free time. What is that charge called?"), never trained on, graded on the answer's first
sentence, which must name the right concept and not the confused one.

| Attempt | Recipe | Probes | Gen pass | Seen facts |
|---|---|---|---|---|
| all-terms model | no contrast pairs | 62.5% | **98.4%** | **90.8%** |
| v3a | answers start with the conclusion ("Detention. It applies outside …") | 68.8% | 97.3% | 88.5% |
| v3 | reason before conclusion, both option orders, 3× weight | **75.0%** | 96.3% | 82.8% |

* What worked: DPU vs DDP, the acronyms NOR/CFS/TOS, and COARRI/CODECO.
* What didn't: on demurrage/detention, despatch and bay numbering the model still often reaches the wrong
  conclusion. With reason-first answers it sometimes invents a wrong premise and argues from it. That looks like
  the limit of a 0.5B model memorising facts it has to reason about.
* The cost: each attempt lowered fact accuracy on the main eval. 16 probes are too few to justify that trade, so
  the all-terms model stays the recommended one. v3 is published as a variant (`variants/v3-contrast/`).
* v3 ran out of GPU memory in its third epoch, so its numbers come from the epoch-2 checkpoint.

## 8. Results

Every row is scored on exactly the same questions, by the same grading code. Metric definitions are in
[EVALUATION.md](EVALUATION.md).

| Model | Bits/char ↓ | MC all | MC unseen | Fact seen | Fact unseen | Gen pass all | Probes |
|---|---|---|---|---|---|---|---|
| GPT v0 (pretrained only) | 0.683 | 64.7% | 70.4% | 48.3% | 36.4% | 63.7% | – |
| GPT v1 (baseline finetune) | 0.774 | 85.1% | 78.9% | 36.8% | 18.2% | 82.5% | – |
| GPT v2 (pretrained only) | 0.688 | 70.5% | 71.8% | 42.5% | 36.4% | 86.0% | – |
| **GPT v2 (improved finetune)** | 0.624 | 90.8% | 85.9% | 67.8% | **54.5%** | 90.4% | – |
| Qwen2.5-0.5B zero-shot | 0.783 | 62.5% | 66.2% | 20.7% | 18.2% | 2.9% | – |
| Qwen + LoRA (30 terms held out) | 0.304 | 97.8% | 91.5% | 86.2% | 9.1% | 96.4% | – |
| **Qwen + LoRA, all 200 terms** | 0.307 | **98.8%** | 98.6%† | **90.8%** | 81.8%† | **98.4%** | 62.5% |
| Qwen + LoRA v3a (contrast, answer-first) | 0.293 | 98.6% | 98.6%† | 88.5% | 72.7%† | 97.3% | 68.8% |
| Qwen + LoRA v3 (contrast, reason-first) | **0.286** | 97.8% | 97.2%† | 82.8% | 63.6%† | 96.3% | **75.0%** |

† The all-terms models were finetuned on the "unseen" terms too, so those columns show what training on them adds
rather than transfer.

![training curves](../artifacts/training_curves.png)

## 9. What I learned

* **Read the outputs, not just the score.** v1's 85% looked fine; its saved answers showed it was matching
  question wording. Every v2 fix came from reading failures.
* **Replay prevents forgetting.** Mixing 50% pretraining text into finetuning stopped finetuning from erasing
  what pretraining taught, for both the small GPT and LoRA.
* **Held-out splits measure; all-terms models ship.** The held-out LoRA model proved what transfers (definitions
  yes, specific facts no). The model to use is trained on everything.
* **A small pretrained model beats a smaller model trained from scratch, except where the domain is everything.**
  LoRA wins almost every column, but the from-scratch GPT recalls more facts it never saw in finetuning.
* **Some errors need a different fix than more data.** Contrast pairs fixed some confusions and cost fact accuracy
  elsewhere. A larger base model, preference training (DPO) on the wrong answers, or retrieval are the next things
  to try.
