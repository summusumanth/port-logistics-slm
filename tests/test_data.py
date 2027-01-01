# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Integrity of the hand-written knowledge base and the contrast probes."""

from slm.data.contrasts import CONTRAST_PROBES, contrast_sft
from slm.data.knowledge_base import KB


def test_knowledge_base_size_and_unique_terms():
    terms = [e["term"] for e in KB]
    assert len(terms) == 200
    assert len(set(t.lower() for t in terms)) == len(terms), "duplicate terms"


def test_every_entry_has_a_definition_and_category():
    for e in KB:
        assert e["defn"].strip(), e["term"]
        assert e["cat"], e["term"]


def test_contrast_probes_are_never_trained_on():
    trained = {q.strip().lower() for q, _ in contrast_sft()}
    for p in CONTRAST_PROBES:
        assert p["question"].strip().lower() not in trained, p["question"]
        assert p["answer"] != p["wrong"]
