# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""End-to-end pipeline for the logistics & port-industry language models.

Stages (run in this order):
  data       build the corpus, SFT pairs and shared eval sets from slm/data/knowledge_base.py
  tokenizer  train a byte-level BPE tokenizer on the corpus
  pretrain   train a GPT (~28M parameters) from scratch on the domain corpus
  eval-base  evaluate the pretrained model
  finetune   supervised instruction finetuning (SFT)
  eval       evaluate the finetuned model
  lora       LoRA-finetune Qwen2.5-0.5B-Instruct on the v2 data; evaluate zero-shot and finetuned
  lora-full  LoRA on all 200 terms (data/processed/v2_full)
  lora-v3    experimental: all 200 terms + contrastive pairs for confused concepts (v3_full); see README
  report     comparison table + training curves -> artifacts/report.md, artifacts/training_curves.png

Versions of the from-scratch model:
  v1  baseline: plain templates, plain SFT
  v2  improved: richer pretraining text + chat-format docs, dropout 0.2, SFT question augmentation,
      short-answer-first facts, 50% pretraining replay during SFT

Usage (from this folder):
  .venv\\Scripts\\python run_pipeline.py                          # everything (~1.5 h)
  .venv\\Scripts\\python run_pipeline.py --versions v2            # only the improved from-scratch model
  .venv\\Scripts\\python run_pipeline.py --versions v2 --from finetune
  .venv\\Scripts\\python run_pipeline.py --only lora
  .venv\\Scripts\\python run_pipeline.py --only report
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

VERSIONS = {
    "v1": dict(
        data=["--n_docs", "30000"],
        pretrain=["--max_iters", "6000", "--eval_interval", "500", "--dropout", "0.1"],  # best val at iter 1000
        finetune=["--epochs", "8", "--lr", "1e-4", "--replay_ratio", "0"],
        base_name="v0_pretrained",
        ft_name="v1_baseline",
    ),
    "v2": dict(
        data=["--n_docs", "30000", "--rich", "--aug", "--short_first"],
        pretrain=["--max_iters", "4000", "--eval_interval", "250", "--dropout", "0.2"],
        finetune=["--epochs", "6", "--lr", "1e-4", "--replay_ratio", "0.5"],
        base_name="v2_pretrained",
        ft_name="v2_finetuned",
    ),
}
STAGES = ["data", "tokenizer", "pretrain", "eval-base", "finetune", "eval", "lora", "lora-full", "lora-v3", "report"]
REPORT_ORDER = [
    "v0_pretrained",
    "v1_baseline",
    "v2_pretrained",
    "v2_finetuned",
    "qwen_base_zeroshot",
    "qwen_lora",
    "qwen_lora_full",
    "qwen_lora_v3a",
    "qwen_lora_v3",
]


def run(version, module, *args):
    """Run `python -m <module> <args>` from the project root with SLM_RUN=<version>."""
    print(f"\n>>> [{version}] python -m {module} {' '.join(args)}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", SLM_RUN=version)
    subprocess.run([PY, "-m", module, *args], check=True, cwd=ROOT, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="*", default=list(VERSIONS), choices=list(VERSIONS))
    ap.add_argument("--from", dest="start", choices=STAGES, default="data")
    ap.add_argument("--only", choices=STAGES, default=None)
    args = ap.parse_args()
    todo = [args.only] if args.only else STAGES[STAGES.index(args.start) :]

    for version in args.versions:
        cfg = VERSIONS[version]
        art = os.path.join(ROOT, "artifacts", version)
        if "data" in todo:
            run(version, "slm.data.build_data", *cfg["data"])
        if "tokenizer" in todo:
            run(version, "slm.data.tokenizer", "--vocab_size", "8192")
        if "pretrain" in todo:
            run(version, "slm.scratch.pretrain", *cfg["pretrain"])
        if "eval-base" in todo:
            run(
                version,
                "slm.evaluation.evaluate",
                "--ckpt",
                os.path.join(art, "pretrained.pt"),
                "--name",
                cfg["base_name"],
            )
        if "finetune" in todo:
            run(version, "slm.scratch.finetune", *cfg["finetune"])
        if "eval" in todo:
            run(
                version,
                "slm.evaluation.evaluate",
                "--ckpt",
                os.path.join(art, "finetuned.pt"),
                "--name",
                cfg["ft_name"],
            )

    if "lora" in todo:
        adapter = os.path.join(ROOT, "artifacts", "lora", "adapter")
        run("v2", "slm.lora.evaluate", "--name", "qwen_base_zeroshot")
        run("v2", "slm.lora.finetune", "--out", adapter)
        run("v2", "slm.lora.evaluate", "--adapter", adapter, "--name", "qwen_lora")
    if "lora-full" in todo:
        adapter = os.path.join(ROOT, "artifacts", "lora_full", "adapter")
        full_data = os.path.join(ROOT, "data", "processed", "v2_full")
        run(
            "v2_full",
            "slm.data.build_data",
            *VERSIONS["v2"]["data"],
            "--holdout_frac",
            "0",
            "--eval_dir",
            os.path.join(full_data, "eval"),
        )
        run("v2", "slm.lora.finetune", "--data", full_data, "--out", adapter)
        run("v2", "slm.lora.evaluate", "--adapter", adapter, "--name", "qwen_lora_full")
    if "lora-v3" in todo:
        adapter = os.path.join(ROOT, "artifacts", "lora_v3", "adapter")
        v3_data = os.path.join(ROOT, "data", "processed", "v3_full")
        run(
            "v3_full",
            "slm.data.build_data",
            *VERSIONS["v2"]["data"],
            "--contrast",
            "--holdout_frac",
            "0",
            "--eval_dir",
            os.path.join(v3_data, "eval"),
        )
        run("v2", "slm.lora.finetune", "--data", v3_data, "--out", adapter)
        run("v2", "slm.lora.evaluate", "--adapter", adapter, "--name", "qwen_lora_v3")
    if "report" in todo:
        run("v2", "slm.evaluation.report", "--order", *REPORT_ORDER)


if __name__ == "__main__":
    main()
