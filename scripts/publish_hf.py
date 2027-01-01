# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Publish the dataset and the trained models to the Hugging Face Hub.

Three repos under --owner (default: the logged-in user):
  datasets/<owner>/port-logistics-qa          corpus, instruction pairs and eval sets      (data/processed)
  <owner>/port-logistics-qwen2.5-0.5b-lora    LoRA adapter for Qwen2.5-0.5B-Instruct       (artifacts/lora*)
  <owner>/port-logistics-gpt-28m              from-scratch GPT checkpoints + code          (artifacts/v1, v2)

Usage (from the project root, after `hf auth login` or with HF_TOKEN set):
  python scripts/publish_hf.py                       # everything
  python scripts/publish_hf.py --only dataset        # one part (dataset | lora | gpt), repeatable
  python scripts/publish_hf.py --private             # create new repos as private
  python scripts/publish_hf.py --squash              # afterwards, squash each repo's history to one commit

Every call is retried, because uploads over an unreliable connection fail often. Re-running is safe: files
that are already on the Hub are skipped.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
HF = Path(__file__).resolve().parent / "hf"
sys.path.insert(0, str(ROOT))
from slm.common import portable  # noqa: E402

GITHUB = "https://github.com/summusumanth/port-logistics-slm"
REPOS = {
    "dataset": ("port-logistics-qa", "dataset"),
    "lora": ("port-logistics-qwen2.5-0.5b-lora", "model"),
    "gpt": ("port-logistics-gpt-28m", "model"),
}
ART = ROOT / "artifacts"


class RetryingApi:
    """HfApi whose every method is retried on network errors (not on auth errors)."""

    def __init__(self, api, tries=15):
        self._api, self._tries = api, tries

    def __getattr__(self, name):
        fn = getattr(self._api, name)

        def call(*args, **kwargs):
            for i in range(self._tries):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    if any(code in str(e) for code in ("401", "403", "404")) or i == self._tries - 1:
                        raise
                    print(f"  {name}: retry {i + 1} after {type(e).__name__}", flush=True)
                    time.sleep(min(5 * (i + 1), 30))

        return call


class Publisher:
    def __init__(self, api, owner, private):
        self.api, self.owner, self.private = api, owner, private

    def repo(self, part):
        name, kind = REPOS[part]
        rid = f"{self.owner}/{name}"
        self.api.create_repo(rid, repo_type=kind, private=self.private, exist_ok=True)
        return rid, kind

    def fill(self, text):
        return text.replace("{owner}", self.owner).replace("{github}", GITHUB)

    def put(self, rid, kind, dest, data):
        """Upload bytes, a text template from scripts/hf, or a file (JSON files get local paths removed)."""
        if isinstance(data, Path) and data.suffix == ".json":
            data = json.dumps(portable(json.loads(data.read_text(encoding="utf-8"))), indent=1).encode("utf-8")
        elif isinstance(data, Path) and HF in data.parents:
            data = self.fill(data.read_text(encoding="utf-8")).encode("utf-8")
        elif isinstance(data, str):
            data = data.encode("utf-8")
        self.api.upload_file(path_or_fileobj=data, path_in_repo=dest, repo_id=rid, repo_type=kind)

    def folder(self, rid, kind, src, dest=None, **patterns):
        self.api.upload_folder(repo_id=rid, repo_type=kind, folder_path=src, path_in_repo=dest, **patterns)

    # ------------------------------------------------------------------------------------------------ parts
    def legal(self, rid, kind, qwen=False):
        """LICENSE and NOTICE in every repo; Qwen's license where its tokenizer files are redistributed."""
        self.put(rid, kind, "LICENSE", (ROOT / "LICENSE").read_bytes())
        self.put(rid, kind, "NOTICE", (ROOT / "NOTICE").read_bytes())
        if qwen:
            self.put(rid, kind, "LICENSE-Qwen2.5.txt", (ROOT / "licenses" / "Qwen2.5-LICENSE.txt").read_bytes())

    def dataset(self):
        rid, kind = self.repo("dataset")
        self.legal(rid, kind)
        # v2/ and v3_full/ share v2_full's corpus, so only v2_full/ and v1/ carry pretrain_*.txt;
        # .bin files are tokenized copies of the .txt files
        self.folder(
            rid,
            kind,
            ROOT / "data" / "processed",
            allow_patterns=["eval/*", "v1/*.jsonl", "v1/*.txt", "v2/*.jsonl", "v2_full/*", "v3_full/*.jsonl"],
            ignore_patterns=["*.bin"],
        )
        self.put(rid, kind, "README.md", HF / "cards" / "dataset.md")
        return rid

    def lora(self):
        rid, kind = self.repo("lora")
        self.legal(rid, kind, qwen=True)
        # root: the recommended adapter, trained on all 200 terms
        self.folder(rid, kind, ART / "lora_full" / "adapter", ignore_patterns=["README.md", "adapter_config.json"])
        self.put(rid, kind, "adapter_config.json", ART / "lora_full" / "adapter" / "adapter_config.json")
        # variants: weights + config only (they share the tokenizer at the root)
        for src, dest in [("lora", "variants/heldout-30-terms"), ("lora_v3", "variants/v3-contrast")]:
            for f in ("adapter_model.safetensors", "adapter_config.json"):
                self.put(rid, kind, f"{dest}/{f}", ART / src / "adapter" / f)
        # eval outputs and metrics for every variant
        for name, src in [("qwen_lora_full", "lora_full"), ("qwen_lora", "lora"), ("qwen_lora_v3", "lora_v3")]:
            self.put(rid, kind, f"eval/{name}.json", ART / "results" / f"{name}.json")
            for f in (ART / src).glob("*samples_*.jsonl"):
                self.put(rid, kind, f"eval/{f.name}", f)
        self.put(rid, kind, "eval/qwen_base_zeroshot.json", ART / "results" / "qwen_base_zeroshot.json")
        self.put(rid, kind, "inference.py", HF / "inference" / "lora_inference.py")
        self.put(rid, kind, "requirements.txt", "torch\ntransformers>=4.45\npeft>=0.13\naccelerate\n")
        self.put(rid, kind, "README.md", HF / "cards" / "lora.md")
        return rid

    def gpt(self):
        rid, kind = self.repo("gpt")
        self.legal(rid, kind)
        # finetuned checkpoints only; the pretraining-only checkpoints stay local
        for v in ("v1", "v2"):
            self.folder(rid, kind, ART / v, v, allow_patterns=["finetuned.pt", "tokenizer.json", "*.jsonl"])
            for log in (ART / v).glob("*_log.json"):
                self.put(rid, kind, f"{v}/{log.name}", log)
        for res in (ART / "results").glob("v*.json"):
            self.put(rid, kind, f"results/{res.name}", res)
        # the only code inference.py needs; the full project is on GitHub
        for f in ("slm/__init__.py", "slm/scratch/__init__.py", "slm/scratch/model.py"):
            self.put(rid, kind, f, (ROOT / f).read_bytes())
        self.put(rid, kind, "training_curves.png", ART / "training_curves.png")
        self.put(rid, kind, "inference.py", HF / "inference" / "gpt_inference.py")
        self.put(rid, kind, "requirements.txt", "torch\ntokenizers\nhuggingface_hub\n")
        self.put(rid, kind, "README.md", HF / "cards" / "gpt.md")
        return rid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", help="user or organization; default: the logged-in user")
    ap.add_argument("--private", action="store_true", help="create missing repos as private (default: public)")
    ap.add_argument("--only", choices=list(REPOS), action="append", help="publish only these parts")
    ap.add_argument("--squash", action="store_true", help="squash each published repo's history to one commit")
    args = ap.parse_args()

    api = RetryingApi(HfApi())
    owner = args.owner or api.whoami()["name"]
    pub = Publisher(api, owner, args.private)
    for part in args.only or list(REPOS):
        print(f"publishing {part} ...", flush=True)
        rid = getattr(pub, part)()
        kind = REPOS[part][1]
        if args.squash:
            api.super_squash_history(rid, repo_type=kind, commit_message="Release")
        prefix = "datasets/" if kind == "dataset" else ""
        print(f"  done: https://huggingface.co/{prefix}{rid}", flush=True)


if __name__ == "__main__":
    main()
