# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Small helpers shared by the training and evaluation scripts."""

import contextlib
import json
import os

import torch


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def portable(value):
    """Rewrite absolute paths inside the project as paths relative to it, so logs and results don't record
    where the project lives on this machine. Works on strings, lists and dicts."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, str) and os.path.isabs(value):
        try:
            rel = os.path.relpath(value, root)
        except ValueError:  # another drive on Windows
            return value
        return value if rel.startswith("..") else rel.replace(os.sep, "/")
    return value


def device_and_autocast():
    """Return (device, autocast context). Uses bfloat16 mixed precision on a GPU that supports it."""
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", torch.autocast(device_type="cuda", dtype=dtype)
    return "cpu", contextlib.nullcontext()
