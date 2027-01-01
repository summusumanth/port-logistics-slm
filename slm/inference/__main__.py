# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Ask either model questions from the command line.

  python -m slm.inference lora -q "What is demurrage?"          # Qwen2.5-0.5B + LoRA (recommended)
  python -m slm.inference gpt  -q "What does VGM stand for?"    # from-scratch GPT
  python -m slm.inference gpt  --version v1                     # interactive, v1 checkpoint
  python -m slm.inference lora --merge-to merged_model          # save a standalone merged model

Local checkpoints in artifacts/ are used when present; otherwise the published models are downloaded
from the Hugging Face Hub.
"""

import argparse

from slm.inference.gpt import PortLogisticsGPT
from slm.inference.lora import PortLogisticsQwen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["lora", "gpt"])
    ap.add_argument("-q", "--question", action="append", help="question to ask (repeatable); omit for interactive")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--version", default="v2", choices=["v1", "v2"], help="gpt: which version")
    ap.add_argument(
        "--checkpoint",
        default="finetuned.pt",
        choices=["finetuned.pt", "pretrained.pt"],
        help="gpt; pretrained.pt only if trained locally",
    )
    ap.add_argument("--adapter", help="lora: adapter folder or Hub id")
    ap.add_argument("--base", help="lora: base model folder or Hub id")
    ap.add_argument("--merge-to", metavar="DIR", help="lora: save the merged model to DIR and exit")
    args = ap.parse_args()

    if args.model == "gpt":
        bot = PortLogisticsGPT(args.version, args.checkpoint)
    else:
        bot = PortLogisticsQwen(args.adapter, args.base)
        if args.merge_to:
            bot.merge_and_save(args.merge_to)
            print(f"merged model saved to {args.merge_to}")
            return
    kw = {"temperature": args.temperature}
    if args.max_new_tokens:
        kw["max_new_tokens"] = args.max_new_tokens

    if args.question:
        for q in args.question:
            print(f"Q: {q}\nA: {bot.ask(q, **kw)}\n")
        return
    print(f"Port & logistics assistant ({args.model}). Type a question, empty line to quit.")
    while q := input("> ").strip():
        print(bot.ask(q, **kw), "\n")


if __name__ == "__main__":
    main()
