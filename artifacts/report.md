# Evaluation report

| Model | Bits/char (val) | MC all | MC seen | MC unseen | Fact acc seen | Fact acc unseen | Def ROUGE-L seen | Def ROUGE-L unseen | Gen pass all | Contrast probes |
|---|---|---|---|---|---|---|---|---|---|---|
| v0_pretrained | 0.683 | 64.7% | 63.7% | 70.4% | 48.3% | 36.4% | 73.6% | 73.3% | 63.7% | - |
| v1_baseline | 0.774 | 85.1% | 86.2% | 78.9% | 36.8% | 18.2% | 99.7% | 50.6% | 82.5% | - |
| v2_pretrained | 0.688 | 70.5% | 70.3% | 71.8% | 42.5% | 36.4% | 94.7% | 94.4% | 86.0% | - |
| v2_finetuned | 0.624 | 90.8% | 91.6% | 85.9% | 67.8% | 54.5% | 96.1% | 86.5% | 90.4% | - |
| qwen_base_zeroshot | 0.783 | 62.5% | 61.8% | 66.2% | 20.7% | 18.2% | 19.7% | 22.0% | 2.9% | - |
| qwen_lora | 0.304 | 97.8% | 98.8% | 91.5% | 86.2% | 9.1% | 99.7% | 98.9% | 96.4% | - |
| qwen_lora_full | 0.307 | 98.8% | 98.8% | 98.6% | 90.8% | 81.8% | 99.8% | 99.4% | 98.4% | 62.5% |
| qwen_lora_v3a | 0.293 | 98.6% | 98.6% | 98.6% | 88.5% | 72.7% | 99.2% | 99.2% | 97.3% | 68.8% |
| qwen_lora_v3 | 0.286 | 97.8% | 97.9% | 97.2% | 82.8% | 63.6% | 98.7% | 99.7% | 96.3% | 75.0% |

- MC: 4-option multiple choice scored by log-likelihood (chance = 25%).
- Fact acc: the generated answer contains the reference fact.
- Def ROUGE-L: overlap of the generated definition with the reference.
- seen = term trained in SFT but asked with an unseen phrasing;
  unseen = term never in SFT (its knowledge only came from the domain corpus).
- Contrast probes: 16 held-out questions on easily confused pairs (demurrage/detention, DPU/DDP, ...);
  the first sentence must name the right concept and not the confused one.
