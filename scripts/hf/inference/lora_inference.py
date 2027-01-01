# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Ask Qwen2.5-0.5B-Instruct + the port & logistics LoRA adapter questions.

  pip install torch transformers peft accelerate
  python inference.py -q "What is demurrage?"
  python inference.py                         # interactive
  python inference.py --variant v3-contrast   # an experimental adapter from variants/
  python inference.py --merge-to merged_model # save a standalone merged model

In Python:
  from inference import PortLogisticsQwen
  bot = PortLogisticsQwen()
  print(bot.ask("What is a reefer container?"))
"""

import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ADAPTER_ID = "{owner}/port-logistics-qwen2.5-0.5b-lora"
BASE_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HERE = os.path.dirname(os.path.abspath(__file__))

# Must match the prompt used in training.
SYSTEM = "You are a port and logistics domain assistant. Answer concisely."


def _default_adapter() -> str:
    """Use this folder if it holds the adapter (a downloaded copy of the repo), else the Hub repo."""
    return HERE if os.path.exists(os.path.join(HERE, "adapter_model.safetensors")) else ADAPTER_ID


def _variant_dir(adapter: str, variant: str) -> str:
    """Local folder holding variants/<variant>/ (the tokenizer stays at the repo root)."""
    if os.path.isdir(adapter):
        return os.path.join(adapter, "variants", variant)
    from huggingface_hub import snapshot_download

    root = snapshot_download(adapter, allow_patterns=[f"variants/{variant}/*"])
    return os.path.join(root, "variants", variant)


class PortLogisticsQwen:
    def __init__(self, adapter: str | None = None, base: str = BASE_ID, device=None, variant: str | None = None):
        adapter = adapter or _default_adapter()
        weights = _variant_dir(adapter, variant) if variant else adapter
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        self.tok = AutoTokenizer.from_pretrained(adapter)
        base_model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
        self.model = PeftModel.from_pretrained(base_model, weights).to(self.device).eval()

    @torch.no_grad()
    def ask(self, question: str, max_new_tokens: int = 128, temperature: float = 0.0) -> str:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.device)
        sampling = (
            {"do_sample": True, "temperature": temperature, "top_p": 0.9}
            if temperature > 0
            else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        )
        out = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tok.eos_token_id,
            **sampling,
        )
        return self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    def merge_and_save(self, out_dir: str) -> None:
        """Fold the adapter into the base weights and save a model that loads without peft."""
        self.model.merge_and_unload().save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--question", action="append", help="question to ask (repeatable)")
    ap.add_argument("--adapter", help="adapter folder or Hub id (default: this repo)")
    ap.add_argument("--base", default=BASE_ID, help="base model folder or Hub id")
    ap.add_argument("--variant", choices=["heldout-30-terms", "v3-contrast"], help="use an adapter from variants/")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--merge-to", metavar="DIR", help="save the merged model to DIR and exit")
    args = ap.parse_args()

    bot = PortLogisticsQwen(args.adapter, args.base, variant=args.variant)
    if args.merge_to:
        bot.merge_and_save(args.merge_to)
        print(f"Merged model saved to {args.merge_to}")
        return
    if args.question:
        for q in args.question:
            print(f"Q: {q}\nA: {bot.ask(q, args.max_new_tokens, args.temperature)}\n")
        return
    print("Port & logistics assistant (Qwen2.5-0.5B + LoRA). Type a question (empty line to quit).")
    while q := input("> ").strip():
        print(bot.ask(q, args.max_new_tokens, args.temperature), "\n")


if __name__ == "__main__":
    main()
