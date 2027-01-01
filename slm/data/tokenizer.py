# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Byte-level BPE tokenizer for the from-scratch model, the chat format, and corpus encoding.

Chat format used in finetuning and in the chat-formatted pretraining documents:
  <|user|>\\n{question}\\n<|assistant|>\\n{answer}<|end|>

Usage:
  set SLM_RUN=v2
  python -m slm.data.tokenizer --vocab_size 8192
"""

import argparse
import os

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from slm.paths import PROC, TOK_PATH

EOT, USER, ASSISTANT, END, PAD = "<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"
SPECIALS = [EOT, USER, ASSISTANT, END, PAD]


def train(vocab_size, files):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train(files, trainer)
    os.makedirs(os.path.dirname(TOK_PATH), exist_ok=True)
    tok.save(TOK_PATH)
    return tok


def load():
    return Tokenizer.from_file(TOK_PATH)


def chat_prompt(question):
    """Prompt up to where the assistant's answer begins."""
    return f"{USER}\n{question}\n{ASSISTANT}\n"


def encode_corpus(tok, name):
    """Tokenize data/processed/<run>/<name> into a cached uint16 .bin (documents separated by EOT)."""
    src = os.path.join(PROC, name)
    out = src.replace(".txt", ".bin")
    if os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(src), os.path.getmtime(TOK_PATH)):
        return np.memmap(out, dtype=np.uint16, mode="r")
    with open(src, encoding="utf-8") as f:
        docs = f.read().split("\n\n")
    eot = tok.token_to_id(EOT)
    ids = []
    for i in range(0, len(docs), 2000):
        for enc in tok.encode_batch(docs[i : i + 2000]):
            ids.extend(enc.ids)
            ids.append(eot)
    np.array(ids, dtype=np.uint16).tofile(out)
    return np.memmap(out, dtype=np.uint16, mode="r")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab_size", type=int, default=8192)
    args = ap.parse_args()
    tok = train(args.vocab_size, [os.path.join(PROC, "pretrain_train.txt")])
    example = "The VGM of a 40-foot reefer container must be declared before the cut-off time."
    enc = tok.encode(example)
    print(f"vocab={tok.get_vocab_size()} | example: {len(example)} chars -> {len(enc.ids)} tokens")
    print([t.replace("\u0120", "_") for t in enc.tokens])


if __name__ == "__main__":
    main()
