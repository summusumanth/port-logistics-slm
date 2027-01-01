# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Chat prompt format used for both LoRA training and LoRA evaluation (must stay identical)."""

import os

from slm.paths import MODELS_DIR

BASE_HUB_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL = os.path.join(MODELS_DIR, "Qwen2.5-0.5B-Instruct")  # local copy of BASE_HUB_ID
SYSTEM = "You are a port and logistics domain assistant. Answer concisely."


def messages(question):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def prompt_ids(tok, question):
    """Token ids of the prompt, ending where the assistant's answer starts."""
    return tok.apply_chat_template(messages(question), add_generation_prompt=True, tokenize=True)


def prompt_text(tok, question):
    return tok.apply_chat_template(messages(question), add_generation_prompt=True, tokenize=False)
