# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Ask the port & logistics GPT (28M, trained from scratch) questions.

Works from a downloaded copy of the repo, or downloads the files it needs:

  pip install torch tokenizers huggingface_hub
  python inference.py -q "What is demurrage?"
  python inference.py                      # interactive
  python inference.py --version v1 -q "What does FOB stand for?"

In Python:
  from inference import PortLogisticsGPT
  bot = PortLogisticsGPT()
  print(bot.ask("What is a reefer container?"))
"""

import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

REPO_ID = "{owner}/port-logistics-gpt-28m"
HERE = os.path.dirname(os.path.abspath(__file__))

USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|end|>"


def _file(name: str, repo_id: str) -> str:
    """Use the file next to this script if present, otherwise download it from the Hub."""
    local = os.path.join(HERE, name)
    if os.path.exists(local):
        return local
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, name)


def _load_model_code(repo_id: str):
    """Import GPT and load_ckpt from slm/scratch/model.py (bundled with the repo)."""
    model_py = _file("slm/scratch/model.py", repo_id)
    root = os.path.dirname(os.path.dirname(os.path.dirname(model_py)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from slm.scratch.model import load_ckpt

    return load_ckpt


class PortLogisticsGPT:
    def __init__(self, version: str = "v2", checkpoint: str = "finetuned.pt", repo_id: str = REPO_ID, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        load_ckpt = _load_model_code(repo_id)
        self.tok = Tokenizer.from_file(_file(f"{version}/tokenizer.json", repo_id))
        self.model, _ = load_ckpt(_file(f"{version}/{checkpoint}", repo_id), self.device)
        self.model.eval()
        self.end_id = self.tok.token_to_id(END)

    @torch.no_grad()
    def ask(self, question: str, max_new_tokens: int = 96, temperature: float = 0.0, top_k: int = 20) -> str:
        prompt = f"{USER}\n{question}\n{ASSISTANT}\n"
        ids = torch.tensor([self.tok.encode(prompt).ids], device=self.device)
        out = self.model.generate(ids, max_new_tokens, stop_id=self.end_id, temperature=temperature, top_k=top_k)
        new = [t for t in out[0, ids.shape[1] :].tolist() if t != self.end_id]
        return self.tok.decode(new).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--question", action="append", help="question to ask (repeatable)")
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--checkpoint", default="finetuned.pt", choices=["finetuned.pt", "pretrained.pt"])
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--repo-id", default=REPO_ID)
    args = ap.parse_args()

    bot = PortLogisticsGPT(args.version, args.checkpoint, args.repo_id)
    if args.question:
        for q in args.question:
            print(f"Q: {q}\nA: {bot.ask(q, args.max_new_tokens, args.temperature)}\n")
        return
    print("Port & logistics GPT. Type a question (empty line to quit).")
    while q := input("> ").strip():
        print(bot.ask(q, args.max_new_tokens, args.temperature), "\n")


if __name__ == "__main__":
    main()
