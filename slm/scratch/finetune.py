# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Stage 2: supervised instruction finetuning (SFT) of the pretrained from-scratch model.

The loss is computed only on the assistant's answer tokens. With --replay_ratio > 0, chunks of
pretraining text are mixed in so the model does not forget knowledge it only saw in pretraining.

Usage:
  set SLM_RUN=v2
  python -m slm.scratch.finetune --epochs 6 --lr 1e-4 --replay_ratio 0.5
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from slm.common import device_and_autocast, load_jsonl, portable
from slm.data import tokenizer as T
from slm.paths import ART, PROC
from slm.scratch.model import configure_optimizer, load_ckpt, save_ckpt


def encode_pair(tok, prompt, response, end_id, block):
    """Token ids and a loss mask that is 1 only on the answer (and its <|end|> token)."""
    p = tok.encode(T.chat_prompt(prompt)).ids
    r = tok.encode(response).ids + [end_id]
    ids = (p + r)[: block + 1]
    mask = ([0] * len(p) + [1] * len(r))[: block + 1]
    return ids, mask


def collate(batch, pad_id, device):
    length = max(len(ids) for ids, _ in batch) - 1
    x = torch.full((len(batch), length), pad_id, dtype=torch.long)
    y = torch.full((len(batch), length), pad_id, dtype=torch.long)
    m = torch.zeros((len(batch), length), dtype=torch.long)
    for i, (ids, mask) in enumerate(batch):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(ids[1:])
        m[i, :n] = torch.tensor(mask[1:])
    return x.to(device), y.to(device), m.to(device)


def replay_examples(data, n, block, rng):
    """`n` random windows of pretraining text, with loss on every token."""
    out = []
    for _ in range(n):
        i = rng.randrange(len(data) - block - 1)
        ids = data[i : i + block // 2 + 1].astype(np.int64).tolist()
        out.append((ids, [1] * len(ids)))
    return out


@torch.no_grad()
def eval_loss(model, examples, pad_id, device, ctx, batch_size=64):
    model.eval()
    total = 0.0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        x, y, m = collate(chunk, pad_id, device)
        with ctx:
            _, loss = model(x, y, m)
        total += loss.item() * len(chunk)
    model.train()
    return total / max(len(examples), 1)


def set_dropout(model, p):
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = p
    for block in model.blocks:
        block.attn.dropout = p  # attention dropout is passed to scaled_dot_product_attention


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=os.path.join(ART, "pretrained.pt"))
    ap.add_argument("--out", default=os.path.join(ART, "finetuned.pt"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--replay_ratio", type=float, default=0.0, help="pretraining chunks per SFT example (0 = pure SFT)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device, ctx = device_and_autocast()

    tok = T.load()
    end_id, pad_id = tok.token_to_id(T.END), tok.token_to_id(T.PAD)
    model, _ = load_ckpt(args.init, device)
    set_dropout(model, args.dropout)
    block = model.cfg.block_size

    def encode_file(name):
        return [
            encode_pair(tok, r["prompt"], r["response"], end_id, block) for r in load_jsonl(os.path.join(PROC, name))
        ]

    train, val = encode_file("sft_train.jsonl"), encode_file("sft_val.jsonl")
    pretrain_data = T.encode_corpus(tok, "pretrain_train.txt") if args.replay_ratio > 0 else None
    print(
        f"SFT train {len(train)} | val {len(val)} | replay_ratio {args.replay_ratio} | init {os.path.basename(args.init)}"
    )

    # learning rate: linear warmup, then cosine decay to 10% of the peak
    total_steps = math.ceil(len(train) * (1 + args.replay_ratio) / args.batch_size) * args.epochs
    warmup = max(10, total_steps // 20)

    def lr_at(step):
        return (
            args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total_steps)))
        )

    opt = configure_optimizer(model, args.lr, args.weight_decay)
    best, step, log, t0 = float("inf"), 0, [], time.time()
    print(f"epoch 0 | sft val loss {eval_loss(model, val, pad_id, device, ctx):.3f}")
    for epoch in range(1, args.epochs + 1):
        data = list(train)
        if pretrain_data is not None:
            data += replay_examples(pretrain_data, int(len(train) * args.replay_ratio), block, rng)
        rng.shuffle(data)

        losses = []
        for i in range(0, len(data), args.batch_size):
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            x, y, m = collate(data[i : i + args.batch_size], pad_id, device)
            with ctx:
                _, loss = model(x, y, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            step += 1

        val_loss = eval_loss(model, val, pad_id, device, ctx)
        print(
            f"epoch {epoch} | train {np.mean(losses):.3f} | sft val {val_loss:.3f} | {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )
        log.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=val_loss))
        if val_loss < best:
            best = val_loss
            save_ckpt(args.out, model, {"stage": "sft", "epoch": epoch, "val_loss": val_loss})

    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump(dict(args=portable(vars(args)), log=log, best_val=best), f, indent=1)
    print(f"done. best SFT val loss {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
