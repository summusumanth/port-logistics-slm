# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Ask the finetuned from-scratch model questions.

Usage:
  set SLM_RUN=v2
  python -m slm.scratch.chat                         # interactive
  python -m slm.scratch.chat -q "What is demurrage?"
"""

import argparse
import os

from slm.common import device_and_autocast
from slm.data import tokenizer as T
from slm.paths import ART
from slm.scratch.model import load_ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.path.join(ART, "finetuned.pt"))
    ap.add_argument("-q", "--question", action="append")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    args = ap.parse_args()

    device, _ = device_and_autocast()
    tok = T.load()
    model, _ = load_ckpt(args.ckpt, device)
    model.eval()
    end_id = tok.token_to_id(T.END)

    def ask(question):
        import torch

        ids = torch.tensor([tok.encode(T.chat_prompt(question)).ids], device=device)
        out = model.generate(ids, 96, stop_id=end_id, temperature=args.temperature, top_k=20)
        return tok.decode([t for t in out[0, ids.shape[1] :].tolist() if t != end_id]).strip()

    if args.question:
        for q in args.question:
            print(f"Q: {q}\nA: {ask(q)}\n")
        return
    print("Port & logistics SLM. Type a question (empty line to quit).")
    while q := input("> ").strip():
        print(ask(q), "\n")


if __name__ == "__main__":
    main()
