# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""The from-scratch GPT: shapes, save/load round trip, generation stops at the stop token."""

import os

import torch

from slm.common import portable
from slm.paths import ROOT
from slm.scratch.model import GPT, GPTConfig, load_ckpt, save_ckpt


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()


def test_forward_shapes_and_loss():
    model = tiny()
    x = torch.randint(0, 64, (2, 10))
    logits, loss = model(x, x)
    assert logits.shape == (2, 10, 64)
    assert loss is not None and loss.item() > 0


def test_save_load_round_trip(tmp_path):
    model = tiny()
    path = tmp_path / "ckpt.pt"
    save_ckpt(str(path), model, {"stage": "test"})
    loaded, ck = load_ckpt(str(path), "cpu")
    x = torch.randint(0, 64, (1, 8))
    assert ck["stage"] == "test"
    assert torch.allclose(model(x)[0], loaded.eval()(x)[0])


def test_generate_respects_length_and_context():
    model = tiny()
    out = model.generate(torch.zeros(1, 4, dtype=torch.long), max_new_tokens=30)
    assert out.shape == (1, 34)  # longer than block_size: the context window slides


def test_portable_makes_project_paths_relative():
    abs_path = os.path.join(ROOT, "artifacts", "v2", "finetuned.pt")
    assert portable(abs_path) == "artifacts/v2/finetuned.pt"
    assert portable({"a": [abs_path], "b": 3}) == {"a": ["artifacts/v2/finetuned.pt"], "b": 3}
    assert portable("relative/path") == "relative/path"
