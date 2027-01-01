# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a Hugging Face model, optionally with a LoRA adapter, on the SAME eval sets and metrics
as slm.evaluation.evaluate, so it lands in the same comparison table. Can also just answer questions.

Usage:
  python -m slm.lora.evaluate --name qwen_base_zeroshot                                # base model
  python -m slm.lora.evaluate --adapter artifacts/lora/adapter --name qwen_lora        # finetuned
  python -m slm.lora.evaluate --adapter artifacts/lora/adapter -q "What is demurrage?" # ask
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from slm.common import load_jsonl, portable, write_jsonl
from slm.data.contrasts import CONTRAST_PROBES
from slm.evaluation.metrics import grade_generations, grade_probes, summarize
from slm.lora.prompting import BASE_MODEL, prompt_ids, prompt_text
from slm.paths import EVAL_DIR, LORA_DATA, LORA_DIR, RESULTS

hf_logging.set_verbosity_error()  # hide "generation flags are not valid" warnings for greedy decoding


def load_model(base, adapter, device):
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()  # merged = faster inference
    model.eval()
    return tok, model


@torch.no_grad()
def bits_per_char(model, tok, device, block=256, max_windows=400):
    """Loss on the held-out v2 validation text, in bits per character (comparable across tokenizers)."""
    with open(os.path.join(LORA_DATA, "pretrain_val.txt"), encoding="utf-8") as f:
        text = f.read()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    chars_per_token = len(text) / len(ids)
    n = min(max_windows, (len(ids) - 1) // block)
    losses = []
    for start in range(0, n, 16):
        x = torch.tensor([ids[i * block : (i + 1) * block] for i in range(start, min(n, start + 16))], device=device)
        losses.append(model(input_ids=x, labels=x).loss.item())
    loss = float(np.mean(losses))
    return math.exp(loss), loss / math.log(2) / chars_per_token


@torch.no_grad()
def score_options(model, tok, question, options, device):
    """Average log-probability of each option as the assistant's answer."""
    p = prompt_ids(tok, question)
    seqs = [p + tok(o, add_special_tokens=False)["input_ids"] for o in options]
    x = torch.full((len(seqs), max(map(len, seqs))), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    logp = F.log_softmax(model(input_ids=x.to(device), attention_mask=mask.to(device)).logits.float(), -1)
    scores = []
    for i, s in enumerate(seqs):
        positions = torch.arange(len(p) - 1, len(s) - 1, device=device)
        scores.append(logp[i, positions, torch.tensor(s[len(p) :], device=device)].mean().item())
    return scores


@torch.no_grad()
def generate(model, tok, questions, device, batch_size=32, max_new=64):
    """Greedy decoding with left padding."""
    tok.padding_side = "left"
    outputs = []
    for i in range(0, len(questions), batch_size):
        texts = [prompt_text(tok, q) for q in questions[i : i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        n_prompt = enc["input_ids"].shape[1]
        outputs += [tok.decode(row[n_prompt:], skip_special_tokens=True).strip() for row in out]
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", default=None, help="label for the results file (required for an eval run)")
    ap.add_argument("-q", "--question", action="append", help="just answer these questions and exit")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only N questions per set (smoke tests)")
    ap.add_argument(
        "--probes_only", action="store_true", help="only run the contrast probes; merge into existing results"
    )
    args = ap.parse_args()

    device = "cuda"
    tok, model = load_model(args.base, args.adapter, device)

    if args.question:
        for q, answer in zip(args.question, generate(model, tok, args.question, device, max_new=96)):
            print(f"Q: {q}\nA: {answer}\n")
        return

    if not args.name:
        ap.error("--name is required for an eval run")
    out_dir = os.path.dirname(os.path.abspath(args.adapter)) if args.adapter else LORA_DIR  # next to the adapter
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(RESULTS, f"{args.name}.json")

    # contrast probes: confused concept pairs, held-out wording (slm/data/contrasts.py)
    outputs = generate(model, tok, [p["question"] for p in CONTRAST_PROBES], device)
    probe_acc, probe_samples = grade_probes(CONTRAST_PROBES, outputs)
    print(f"[{args.name}] contrast probes: {json.dumps(probe_acc)}")
    write_jsonl(os.path.join(out_dir, f"probe_samples_{args.name}.jsonl"), probe_samples)
    if args.probes_only:
        with open(result_path) as f:
            res = json.load(f)
        res["contrast_probes"] = probe_acc
        with open(result_path, "w") as f:
            json.dump(res, f, indent=1)
        return
    res = dict(
        name=args.name,
        base=portable(args.base),
        adapter=portable(args.adapter),
        format="hf-chat",
        contrast_probes=probe_acc,
    )
    limit = args.limit or None

    # 1. held-out text
    ppl, bpc = bits_per_char(model, tok, device)
    res["perplexity_val"], res["bits_per_char_val"] = round(ppl, 3), round(bpc, 4)
    print(f"[{args.name}] held-out text: bits/char {res['bits_per_char_val']}")

    # 2. multiple choice
    mc_rows = []
    for item in load_jsonl(os.path.join(EVAL_DIR, "eval_mc.jsonl"))[:limit]:
        scores = score_options(model, tok, item["question"], item["options"], device)
        mc_rows.append(dict(split=item["split"], type=item["type"], correct=int(np.argmax(scores) == item["answer"])))
    res["mc_accuracy"] = summarize(mc_rows, "correct")
    print(f"[{args.name}] MC accuracy: {json.dumps(res['mc_accuracy'])}")

    # 3. generative QA
    qa = load_jsonl(os.path.join(EVAL_DIR, "eval_qa.jsonl"))[:limit]
    rows, samples = grade_generations(qa, generate(model, tok, [r["question"] for r in qa], device))
    res["gen_pass_rate"] = summarize(rows, "passed")
    res["gen_score"] = summarize(rows, "score")
    print(f"[{args.name}] generative pass rate: {json.dumps(res['gen_pass_rate'])}")

    write_jsonl(os.path.join(out_dir, f"eval_samples_{args.name}.jsonl"), samples)
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
