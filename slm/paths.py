# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Project paths.

Each pipeline version (set with the SLM_RUN environment variable: v1, v2, ...) keeps its own
processed data, tokenizer and checkpoints. The eval sets are shared, so every version and every
model is scored on exactly the same questions.
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.environ.get("SLM_RUN", "v2")

DATA_ROOT = os.path.join(ROOT, "data", "processed")
PROC = os.path.join(DATA_ROOT, RUN)  # corpus + SFT data for this version
EVAL_DIR = os.path.join(DATA_ROOT, "eval")  # shared eval sets

ART = os.path.join(ROOT, "artifacts", RUN)  # tokenizer, checkpoints, logs for this version
RESULTS = os.path.join(ROOT, "artifacts", "results")  # one metrics JSON per evaluated model
TOK_PATH = os.path.join(ART, "tokenizer.json")

MODELS_DIR = os.path.join(ROOT, "models")  # downloaded open models (LoRA base)
LORA_DIR = os.path.join(ROOT, "artifacts", "lora")
LORA_DATA = os.path.join(DATA_ROOT, "v2")  # LoRA trains on the improved v2 data

for _d in (PROC, EVAL_DIR, ART, RESULTS):
    os.makedirs(_d, exist_ok=True)
