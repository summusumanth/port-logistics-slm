# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Grading functions shared by the from-scratch and LoRA evaluations.

fact questions        correct if the reference answer appears in the output
                      (or >= 80% of its content words do)
definition questions  ROUGE-L F1 against the reference definition; "pass" if >= 0.6
"""

import re
from collections import defaultdict

import numpy as np

DEFINITION_PASS = 0.6
STOP_WORDS = set(
    "a an the of and or to in on for is are by with that as it its be at from this which so called".split()
)


def normalize(text):
    """Lower-case, keep only letters/digits, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _lcs_length(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_l(pred, ref):
    """ROUGE-L F1 on word tokens."""
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return 0.0
    lcs = _lcs_length(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def fact_correct(pred, ref):
    p, r = normalize(pred), normalize(ref)
    if r == "no":
        return bool(re.search(r"\b(no|not)\b", p))
    if re.search(r"(^| )" + re.escape(r) + r"( |$)", p):
        return True
    content = [w for w in r.split() if w not in STOP_WORDS]
    words = set(p.split())
    return bool(content) and sum(w in words for w in content) / len(content) >= 0.8


def grade_generations(questions, outputs):
    """Grade generated answers. Returns (rows for summarize, per-question samples for inspection)."""
    rows, samples = [], []
    for q, out in zip(questions, outputs):
        if q["type"] == "fact":
            ok = fact_correct(out, q["reference"])
            row = dict(split=q["split"], type="fact", score=float(ok), passed=int(ok))
        else:
            score = rouge_l(out, q["reference"])
            row = dict(split=q["split"], type="definition", score=score, passed=int(score >= DEFINITION_PASS))
        rows.append(row)
        samples.append(dict(**q, output=out, score=row["score"]))
    return rows, samples


def summarize(rows, key):
    """Average `key` per split/type, e.g. {"seen/fact": 0.68, "unseen/all": 0.80, "all/all": 0.90}."""
    groups = defaultdict(list)
    for r in rows:
        for split in (r["split"], "all"):
            for typ in (r["type"], "all"):
                groups[(split, typ)].append(r[key])
    return {f"{s}/{t}": round(float(np.mean(v)), 4) for (s, t), v in sorted(groups.items())}


def first_sentence(text):
    return re.split(r"(?<=[.!?;])\s", text.strip(), maxsplit=1)[0]


def contrast_correct(pred, answer, wrong=None):
    """Probe grading: the first sentence must contain the right answer and must not contain the confused one."""
    head = first_sentence(pred)
    if not fact_correct(head, answer):
        return False
    return wrong is None or not fact_correct(head, wrong)


def grade_probes(probes, outputs):
    """Returns ({pair: accuracy, ..., "all": accuracy}, per-probe samples)."""
    groups, samples = defaultdict(list), []
    for p, out in zip(probes, outputs):
        ok = contrast_correct(out, p["answer"], p["wrong"])
        groups[p["pair"]].append(ok)
        groups["all"].append(ok)
        samples.append(dict(**p, output=out, correct=int(ok)))
    return {k: round(float(np.mean(v)), 4) for k, v in sorted(groups.items())}, samples
