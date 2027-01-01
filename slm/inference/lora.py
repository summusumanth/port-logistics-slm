# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Inference for Qwen2.5-0.5B-Instruct + the port & logistics LoRA adapter.

Uses the local adapter (artifacts/lora_full/adapter) and base model (models/Qwen2.5-0.5B-Instruct) if they exist,
otherwise downloads them from the Hugging Face Hub.
"""

import os

import torch

from slm.lora.prompting import BASE_HUB_ID, BASE_MODEL, messages
from slm.paths import ROOT

HUB_REPO = "sumanthmandavalli/port-logistics-qwen2.5-0.5b-lora"
LOCAL_ADAPTER = os.path.join(ROOT, "artifacts", "lora_full", "adapter")


def default_adapter():
    return LOCAL_ADAPTER if os.path.exists(os.path.join(LOCAL_ADAPTER, "adapter_model.safetensors")) else HUB_REPO


def default_base():
    return BASE_MODEL if os.path.exists(os.path.join(BASE_MODEL, "model.safetensors")) else BASE_HUB_ID


class PortLogisticsQwen:
    """Ask the LoRA-finetuned Qwen2.5-0.5B questions.

    >>> bot = PortLogisticsQwen()
    >>> bot.ask("What is a reefer container?")
    'A reefer container is a refrigerated container ...'
    """

    def __init__(self, adapter=None, base=None, device=None):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter, base = adapter or default_adapter(), base or default_base()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.tok = AutoTokenizer.from_pretrained(adapter)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
        self.model = PeftModel.from_pretrained(model, adapter).to(self.device).eval()

    @torch.no_grad()
    def ask(self, question, max_new_tokens=128, temperature=0.0):
        ids = self.tok.apply_chat_template(messages(question), add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.device)
        if temperature > 0:
            sampling = dict(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            sampling = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tok.eos_token_id,
            **sampling,
        )
        return self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    def merge_and_save(self, out_dir):
        """Fold the adapter into the base weights and save a model that loads without peft."""
        self.model.merge_and_unload().save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)
