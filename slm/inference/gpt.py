# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Inference for the from-scratch GPT.

Uses the local checkpoint (artifacts/<version>/finetuned.pt) if it exists, otherwise downloads the published one
from the Hugging Face Hub.
"""

import os

import torch
from tokenizers import Tokenizer

from slm.paths import ROOT
from slm.scratch.model import load_ckpt

HUB_REPO = "sumanthmandavalli/port-logistics-gpt-28m"
USER, ASSISTANT, END = "<|user|>", "<|assistant|>", "<|end|>"


def _resolve(rel_path: str, repo_id: str) -> str:
    """artifacts/<rel_path> if it was trained here, else the same file from the Hub repo."""
    local = os.path.join(ROOT, "artifacts", rel_path)
    if os.path.exists(local):
        return local
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, rel_path)


class PortLogisticsGPT:
    """Ask the ~28M-parameter GPT questions.

    >>> bot = PortLogisticsGPT()          # v2, finetuned
    >>> bot.ask("What does VGM stand for?")
    'Verified Gross Mass. VGM stands for Verified Gross Mass.'
    """

    def __init__(self, version="v2", checkpoint="finetuned.pt", repo_id=HUB_REPO, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.from_file(_resolve(f"{version}/tokenizer.json", repo_id))
        self.model, _ = load_ckpt(_resolve(f"{version}/{checkpoint}", repo_id), self.device)
        self.model.eval()
        self.end_id = self.tok.token_to_id(END)

    @torch.no_grad()
    def ask(self, question, max_new_tokens=96, temperature=0.0, top_k=20):
        prompt = f"{USER}\n{question}\n{ASSISTANT}\n"
        ids = torch.tensor([self.tok.encode(prompt).ids], device=self.device)
        out = self.model.generate(ids, max_new_tokens, stop_id=self.end_id, temperature=temperature, top_k=top_k)
        return self.tok.decode([t for t in out[0, ids.shape[1] :].tolist() if t != self.end_id]).strip()
