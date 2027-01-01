# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Combine artifacts/results/*.json into a comparison table and plot the training curves.

Outputs:
  artifacts/report.md            markdown table of every evaluated model
  artifacts/training_curves.png  pretraining loss and SFT validation loss per version

Usage:
  python -m slm.evaluation.report --order v0_pretrained v1_baseline v2_pretrained v2_finetuned
"""

import argparse
import glob
import json
import os

from slm.paths import RESULTS, ROOT

ARTIFACTS = os.path.join(ROOT, "artifacts")

COLUMNS = [
    ("Bits/char (val)", lambda r: r.get("bits_per_char_val")),
    ("MC all", lambda r: r["mc_accuracy"].get("all/all")),
    ("MC seen", lambda r: r["mc_accuracy"].get("seen/all")),
    ("MC unseen", lambda r: r["mc_accuracy"].get("unseen/all")),
    ("Fact acc seen", lambda r: r.get("gen_pass_rate", {}).get("seen/fact")),
    ("Fact acc unseen", lambda r: r.get("gen_pass_rate", {}).get("unseen/fact")),
    ("Def ROUGE-L seen", lambda r: r.get("gen_score", {}).get("seen/definition")),
    ("Def ROUGE-L unseen", lambda r: r.get("gen_score", {}).get("unseen/definition")),
    ("Gen pass all", lambda r: r.get("gen_pass_rate", {}).get("all/all")),
    ("Contrast probes", lambda r: r.get("contrast_probes", {}).get("all")),
]
NOTES = """
- MC: 4-option multiple choice scored by log-likelihood (chance = 25%).
- Fact acc: the generated answer contains the reference fact.
- Def ROUGE-L: overlap of the generated definition with the reference.
- seen = term trained in SFT but asked with an unseen phrasing;
  unseen = term never in SFT (its knowledge only came from the domain corpus).
- Contrast probes: 16 held-out questions on easily confused pairs (demurrage/detention, DPU/DDP, ...);
  the first sentence must name the right concept and not the confused one.
"""


def fmt(value, column):
    if value is None:
        return "-"
    return f"{value:.3f}" if column.startswith("Bits") else f"{100 * value:.1f}%"


def write_table(order):
    results = {}
    for path in glob.glob(os.path.join(RESULTS, "*.json")):
        with open(path) as f:
            results[os.path.splitext(os.path.basename(path))[0]] = json.load(f)
    names = [n for n in (order or sorted(results)) if n in results]

    lines = ["| Model | " + " | ".join(c for c, _ in COLUMNS) + " |", "|---|" + "---|" * len(COLUMNS)]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt(get(results[n]), c) for c, get in COLUMNS) + " |")
    table = "\n".join(lines)
    with open(os.path.join(ARTIFACTS, "report.md"), "w") as f:
        f.write("# Evaluation report\n\n" + table + "\n" + NOTES)
    print(table)


def plot_curves():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_pre, ax_sft) = plt.subplots(1, 2, figsize=(11, 4))
    for version in sorted(os.listdir(ARTIFACTS)):
        pre_log = os.path.join(ARTIFACTS, version, "pretrained_log.json")
        if os.path.exists(pre_log):
            with open(pre_log) as f:
                log = json.load(f)["log"]
            iters = [r["iter"] for r in log]
            ax_pre.plot(iters, [r["val_loss"] for r in log], marker=".", label=f"{version} val")
            ax_pre.plot(iters, [r["train_loss"] for r in log], ls="--", label=f"{version} train")
        sft_log = os.path.join(ARTIFACTS, version, "finetuned_log.json")
        if os.path.exists(sft_log):
            with open(sft_log) as f:
                log = json.load(f)["log"]
            ax_sft.plot([r["epoch"] for r in log], [r["val_loss"] for r in log], marker="o", label=version)

    ax_pre.set(title="Pretraining loss (val = held-out templates)", xlabel="iteration")
    ax_sft.set(title="SFT validation loss", xlabel="epoch")
    ax_pre.legend()
    ax_sft.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ARTIFACTS, "training_curves.png"), dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", nargs="*", default=None, help="result names in display order")
    args = ap.parse_args()
    write_table(args.order)
    try:
        plot_curves()
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
