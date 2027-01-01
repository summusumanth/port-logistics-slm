# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a from-scratch checkpoint.

  1. held-out text    perplexity and bits per character on pretraining text written with
                      templates never used in training (bits/char is comparable across tokenizers)
  2. multiple choice  pick the option with the highest average log-likelihood
  3. generative QA    greedy answers graded by slm.evaluation.metrics

Every number is broken down by split:
  seen    term was in finetuning, but the question is phrased in a way never trained on
  unseen  term held out of finetuning; its knowledge only came from pretraining

Usage:
  set SLM_RUN=v2
  python -m slm.evaluation.evaluate --ckpt artifacts/v2/finetuned.pt --name v2_finetuned
"""

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from slm.common import device_and_autocast, load_jsonl, write_jsonl
from slm.data import tokenizer as T
from slm.evaluation.metrics import grade_generations, summarize
from slm.paths import ART, EVAL_DIR, PROC, RESULTS
from slm.scratch.model import load_ckpt


def make_prompt(question, fmt):
    """`chat` for finetuned models; `qa` (the FAQ style seen in pretraining) for base models."""
    return T.chat_prompt(question) if fmt == "chat" else f"Q: {question}\nA:"


@torch.no_grad()
def perplexity(model, data, block, device, ctx, max_windows=400):
    model.eval()
    n = min(max_windows, (len(data) - 1) // block)
    total = 0.0
    for start in range(0, n, 32):
        idx = range(start, min(n, start + 32))
        x = torch.stack([torch.from_numpy(data[i * block : (i + 1) * block].astype(np.int64)) for i in idx])
        y = torch.stack([torch.from_numpy(data[i * block + 1 : (i + 1) * block + 1].astype(np.int64)) for i in idx])
        with ctx:
            _, loss = model(x.to(device), y.to(device))
        total += loss.item() * len(idx)
    return math.exp(total / n)


@torch.no_grad()
def score_options(model, tok, prompt, options, device, ctx, pad_id, sep):
    """Average log-probability of each option's tokens given the prompt."""
    p = tok.encode(prompt).ids
    seqs = [p + tok.encode(sep + o).ids for o in options]
    x = torch.full((len(seqs), max(map(len, seqs))), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    with ctx:
        logits, _ = model(x.to(device))
    logp = F.log_softmax(logits.float(), -1)
    scores = []
    for i, s in enumerate(seqs):
        targets = torch.tensor(s[len(p) :], device=device)
        positions = torch.arange(len(p) - 1, len(s) - 1, device=device)
        scores.append(logp[i, positions, targets].mean().item())
    return scores


@torch.no_grad()
def generate_batch(model, tok, prompts, device, ctx, stop_ids, max_new=64, batch_size=48):
    """Greedy decoding. Prompts are bucketed by token length, so no padding is needed."""
    encoded = [tok.encode(p).ids for p in prompts]
    buckets = defaultdict(list)
    for i, ids in enumerate(encoded):
        buckets[len(ids)].append(i)

    outputs = [None] * len(prompts)
    for idxs in buckets.values():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start : start + batch_size]
            x = torch.tensor([encoded[i] for i in chunk], device=device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            generated = []
            for _ in range(max_new):
                with ctx:
                    logits, _ = model(x[:, -model.cfg.block_size :])
                nxt = logits[:, -1, :].argmax(-1)
                generated.append(nxt)
                x = torch.cat([x, nxt[:, None]], 1)
                for sid in stop_ids:
                    done |= nxt == sid
                if done.all():
                    break
            for row, i in zip(torch.stack(generated, 1).tolist(), chunk):
                stop = next((k for k, t in enumerate(row) if t in stop_ids), len(row))
                outputs[i] = tok.decode(row[:stop]).strip()
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(ART, "finetuned.pt"))
    ap.add_argument("--format", choices=["auto", "chat", "qa"], default="auto")
    ap.add_argument("--name", default=None, help="label for the results file")
    ap.add_argument("--no_gen", action="store_true", help="skip generative QA")
    args = ap.parse_args()

    device, ctx = device_and_autocast()
    tok = T.load()
    model, ckpt = load_ckpt(args.ckpt, device)
    model.eval()
    fmt = args.format if args.format != "auto" else ("chat" if ckpt.get("stage") == "sft" else "qa")
    name = args.name or os.path.splitext(os.path.basename(args.ckpt))[0]
    pad_id = tok.token_to_id(T.PAD)
    res = dict(name=name, ckpt=args.ckpt, format=fmt, stage=ckpt.get("stage"))

    # 1. held-out text
    val = T.encode_corpus(tok, "pretrain_val.txt")
    ppl = perplexity(model, val, model.cfg.block_size, device, ctx)
    with open(os.path.join(PROC, "pretrain_val.txt"), encoding="utf-8") as f:
        chars_per_token = len(f.read()) / len(val)
    res["perplexity_val"] = round(ppl, 3)
    res["bits_per_char_val"] = round(math.log2(ppl) / chars_per_token, 4)
    print(f"[{name}] held-out text: perplexity {res['perplexity_val']} | bits/char {res['bits_per_char_val']}")

    # 2. multiple choice
    mc_rows = []
    sep = "" if fmt == "chat" else " "
    for item in load_jsonl(os.path.join(EVAL_DIR, "eval_mc.jsonl")):
        options = item["options"]
        if fmt == "qa" and item["type"] == "term":  # base models never saw the chat phrasing
            options = [o.replace("That is called ", "") for o in options]
        scores = score_options(model, tok, make_prompt(item["question"], fmt), options, device, ctx, pad_id, sep)
        mc_rows.append(dict(split=item["split"], type=item["type"], correct=int(np.argmax(scores) == item["answer"])))
    res["mc_accuracy"] = summarize(mc_rows, "correct")
    print(f"[{name}] MC accuracy: {json.dumps(res['mc_accuracy'])}")

    # 3. generative QA
    if not args.no_gen:
        qa = load_jsonl(os.path.join(EVAL_DIR, "eval_qa.jsonl"))
        stops = [tok.token_to_id(T.END), tok.token_to_id(T.EOT)]
        if fmt == "qa":
            stops += [i for t, i in tok.get_vocab().items() if "Ċ" in t]  # stop at newline
        outputs = generate_batch(model, tok, [make_prompt(r["question"], fmt) for r in qa], device, ctx, stops)
        rows, samples = grade_generations(qa, outputs)
        res["gen_pass_rate"] = summarize(rows, "passed")
        res["gen_score"] = summarize(rows, "score")
        print(f"[{name}] generative pass rate: {json.dumps(res['gen_pass_rate'])}")
        write_jsonl(os.path.join(ART, f"eval_samples_{name}.jsonl"), samples)

    with open(os.path.join(RESULTS, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
