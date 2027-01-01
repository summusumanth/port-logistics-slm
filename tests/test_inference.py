# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""End-to-end inference against the trained models. Skipped when the checkpoints aren't present locally
(they are not in git; train them or let slm.inference download them). The LoRA test loads a 0.5B model, so it
only runs with SLM_SLOW_TESTS=1."""

import os

import pytest

from slm.paths import ROOT

GPT_CKPT = os.path.join(ROOT, "artifacts", "v2", "finetuned.pt")
LORA = os.path.join(ROOT, "artifacts", "lora_full", "adapter", "adapter_model.safetensors")
BASE = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct", "model.safetensors")


@pytest.mark.skipif(not os.path.exists(GPT_CKPT), reason="artifacts/v2/finetuned.pt not trained here")
def test_gpt_answers_a_known_fact():
    from slm.inference import PortLogisticsGPT

    answer = PortLogisticsGPT(device="cpu").ask("What does VGM stand for?")
    assert "Verified Gross Mass" in answer


@pytest.mark.skipif(
    not (os.path.exists(LORA) and os.path.exists(BASE) and os.environ.get("SLM_SLOW_TESTS")),
    reason="needs artifacts/lora_full, models/Qwen2.5-0.5B-Instruct and SLM_SLOW_TESTS=1",
)
def test_lora_answers_a_known_fact():
    from slm.inference import PortLogisticsQwen

    answer = PortLogisticsQwen().ask("What does VGM stand for?")
    assert "Verified Gross Mass" in answer
