# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Stage 1: pretrain the small GPT from scratch on the domain corpus (next-token prediction).

The checkpoint with the lowest validation loss is kept. The validation text is written with
sentence templates never used in training, so it measures generalisation, not memorisation.

Usage:
  set SLM_RUN=v2
  python -m slm.scratch.pretrain --max_iters 4000 --eval_interval 250 --dropout 0.2
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from slm.common import device_and_autocast, portable
from slm.data import tokenizer as T
from slm.paths import ART
from slm.scratch.model import GPT, GPTConfig, configure_optimizer, save_ckpt


def get_batch(data, batch_size, block, device):
    """Random windows of `block` tokens; targets are the inputs shifted by one."""
    ix = torch.randint(len(data) - block - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(model, data, batch_size, block, device, iters, ctx):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block, device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model size (~28M parameters by default)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=512)
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_iters", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min_lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--eval_interval", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(ART, "pretrained.pt"))
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device, ctx = device_and_autocast()

    tok = T.load()
    train = T.encode_corpus(tok, "pretrain_train.txt")
    val = T.encode_corpus(tok, "pretrain_val.txt")
    print(f"device={device} | train tokens={len(train) / 1e6:.2f}M | val tokens={len(val) / 1e6:.2f}M")

    cfg = GPTConfig(
        vocab_size=tok.get_vocab_size(),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    print(f"params: {model.num_params() / 1e6:.2f}M")
    opt = configure_optimizer(model, args.lr, args.weight_decay)

    def lr_at(it):
        """Linear warmup, then cosine decay to min_lr."""
        if it < args.warmup:
            return args.lr * (it + 1) / args.warmup
        progress = (it - args.warmup) / max(1, args.max_iters - args.warmup)
        return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)

    log, best, t0 = [], float("inf"), time.time()
    tokens_per_iter = args.batch_size * args.block_size
    for it in range(args.max_iters + 1):
        if it % args.eval_interval == 0 or it == args.max_iters:
            train_loss = estimate_loss(model, train, args.batch_size, args.block_size, device, 50, ctx)
            val_loss = estimate_loss(model, val, args.batch_size, args.block_size, device, 50, ctx)
            elapsed = time.time() - t0
            print(
                f"iter {it:5d} | train {train_loss:.3f} | val {val_loss:.3f} (ppl {math.exp(val_loss):.2f}) | "
                f"{it * tokens_per_iter / max(elapsed, 1e-9) / 1e3:.0f}k tok/s | {elapsed / 60:.1f} min",
                flush=True,
            )
            log.append(dict(iter=it, train_loss=train_loss, val_loss=val_loss, minutes=elapsed / 60))
            if val_loss < best:
                best = val_loss
                save_ckpt(args.out, model, {"stage": "pretrain", "iter": it, "val_loss": val_loss})
        if it == args.max_iters:
            break

        for group in opt.param_groups:
            group["lr"] = lr_at(it)
        x, y = get_batch(train, args.batch_size, args.block_size, device)
        with ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump(dict(args=portable(vars(args)), params=model.num_params(), log=log, best_val=best), f, indent=1)
    print(f"done. best val loss {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
