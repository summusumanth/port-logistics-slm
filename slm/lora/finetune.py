# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""LoRA finetuning of an open pretrained model (default Qwen2.5-0.5B-Instruct) on the v2 domain data.

The recipe matches the from-scratch v2 model so the results are comparable:
  - SFT pairs from data/processed/v2/sft_train.jsonl (loss on the answer tokens only)
  - plus domain-corpus chunks ("replay", loss on all tokens): the only place the 30 held-out terms appear
Only the LoRA adapter (~49 MB including tokenizer files) is trained and saved; the base weights stay frozen.

Base model download (once, ~1 GB):
  python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',
             local_dir='models/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json','*.safetensors','*.txt','LICENSE'])"

Usage:
  python -m slm.lora.finetune                      # defaults below
  python -m slm.lora.finetune --limit 64 --epochs 1   # quick smoke test
"""

import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from slm.common import load_jsonl, portable
from slm.lora.prompting import BASE_HUB_ID, BASE_MODEL, prompt_ids
from slm.paths import LORA_DATA, LORA_DIR

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def point_adapter_at_hub(adapter_dir, base):
    """peft records the base model's local folder in adapter_config.json; record the Hub id instead,
    so the adapter loads anywhere with AutoPeftModelForCausalLM."""
    if os.path.abspath(base) != os.path.abspath(BASE_MODEL):
        return  # a different base model: keep what peft wrote
    path = os.path.join(adapter_dir, "adapter_config.json")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["base_model_name_or_path"] = BASE_HUB_ID
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


# ----------------------------------------------------------------------------- data
def encode_sft(tok, question, answer, max_len):
    """Prompt tokens get label -100 (ignored), so the loss covers only the answer."""
    p = prompt_ids(tok, question)
    r = tok(answer + tok.eos_token, add_special_tokens=False)["input_ids"]  # eos = <|im_end|> for Qwen
    ids = (p + r)[:max_len]
    labels = ([-100] * len(p) + r)[:max_len]
    return ids, labels


def replay_chunks(tok, n, max_len, rng, data_dir):
    """Random documents from the domain corpus, trained with loss on every token."""
    with open(os.path.join(data_dir, "pretrain_train.txt"), encoding="utf-8") as f:
        docs = f.read().split("\n\n")
    chunks = []
    for doc in rng.sample(docs, n):
        ids = tok(doc, add_special_tokens=False)["input_ids"][:max_len]
        chunks.append((ids, list(ids)))
    return chunks


def collate(batch, pad_id, device):
    length = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), length), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), length), dtype=torch.long)
    for k, (i, lab) in enumerate(batch):
        ids[k, : len(i)] = torch.tensor(i)
        labels[k, : len(lab)] = torch.tensor(lab)
        mask[k, : len(i)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def length_bucketed_batches(data, batch_size, rng):
    """Group examples of similar length (less padding), then shuffle the batch order."""
    rng.shuffle(data)
    data.sort(key=lambda x: len(x[0]) // 32)
    batches = [data[i : i + batch_size] for i in range(0, len(data), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def eval_loss(model, data, pad_id, device, batch_size=32):
    model.eval()
    total = 0.0
    for i in range(0, len(data), batch_size):
        ids, labels, mask = collate(data[i : i + batch_size], pad_id, device)
        total += model(input_ids=ids, attention_mask=mask, labels=labels).loss.item() * len(data[i : i + batch_size])
    model.train()
    return total / len(data)


# ----------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--data", default=LORA_DATA, help="processed data folder (v2 = 30 terms held out, v2_full = all)")
    ap.add_argument("--out", default=os.path.join(LORA_DIR, "adapter"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2, help="effective batch = batch_size * grad_accum")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--replay_ratio", type=float, default=0.5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="use only N SFT examples (smoke tests)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"

    # model + LoRA adapter
    tok = AutoTokenizer.from_pretrained(args.base)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=LORA_TARGETS
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable LoRA params: {trainable / 1e6:.2f}M of {total / 1e6:.0f}M ({100 * trainable / total:.2f}%)")

    # data
    sft = load_jsonl(os.path.join(args.data, "sft_train.jsonl"))
    val_rows = load_jsonl(os.path.join(args.data, "sft_val.jsonl"))
    if args.limit:
        sft, val_rows = sft[: args.limit], val_rows[: max(8, args.limit // 8)]
    train = [encode_sft(tok, r["prompt"], r["response"], args.max_len) for r in sft]
    val = [encode_sft(tok, r["prompt"], r["response"], args.max_len) for r in val_rows]
    n_replay = int(len(train) * args.replay_ratio)
    print(f"SFT {len(train)} | val {len(val)} | replay chunks/epoch {n_replay}")

    # optimizer: warmup + cosine decay
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps = math.ceil((len(train) + n_replay) / (args.batch_size * args.grad_accum)) * args.epochs
    warmup = max(10, steps // 20)

    def lr_factor(step):
        return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    best, log, t0 = float("inf"), [], time.time()
    print(f"epoch 0 | sft val loss {eval_loss(model, val, pad_id, device):.3f}", flush=True)
    model.train()
    for epoch in range(1, args.epochs + 1):
        batches = length_bucketed_batches(
            train + replay_chunks(tok, n_replay, args.max_len, rng, args.data), args.batch_size, rng
        )
        losses = []
        opt.zero_grad(set_to_none=True)
        for k, batch in enumerate(batches, 1):
            ids, labels, mask = collate(batch, pad_id, device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            (loss / args.grad_accum).backward()
            losses.append(loss.item())
            del loss
            if k % args.grad_accum == 0 or k == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        val_loss = eval_loss(model, val, pad_id, device)
        train_loss = sum(losses) / len(losses)
        print(
            f"epoch {epoch} | train {train_loss:.3f} | sft val {val_loss:.3f} | {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )
        log.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))
        if val_loss < best:
            best = val_loss
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
            point_adapter_at_hub(args.out, args.base)

    with open(os.path.join(os.path.dirname(args.out), "finetuned_log.json"), "w") as f:
        json.dump(dict(args=portable(vars(args)), trainable_params=trainable, log=log, best_val=best), f, indent=1)
    print(f"done. best SFT val loss {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
