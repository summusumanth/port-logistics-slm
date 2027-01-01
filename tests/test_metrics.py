# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""The grading code decides every number in the results table, so it gets tested first."""

from slm.evaluation.metrics import contrast_correct, fact_correct, grade_generations, rouge_l, summarize


def test_rouge_l_identical_and_disjoint():
    assert rouge_l("a reefer is a refrigerated container", "A reefer is a refrigerated container.") == 1.0
    assert rouge_l("bananas", "refrigerated container") == 0.0
    assert rouge_l("", "anything") == 0.0


def test_rouge_l_partial_overlap():
    score = rouge_l("refrigerated container with cooling", "a refrigerated container")
    assert 0.0 < score < 1.0


def test_fact_correct_exact_and_content_words():
    assert fact_correct("Verified Gross Mass. VGM stands for Verified Gross Mass.", "Verified Gross Mass")
    assert fact_correct("It is IMDG Class 3.", "Class 3")
    assert not fact_correct("Class 13 cargo", "Class 3")  # whole-word match only
    assert not fact_correct("Bunker Adjustment", "Verified Gross Mass")


def test_fact_correct_no_answers():
    assert fact_correct("No, the buyer pays.", "no")
    assert not fact_correct("Yes, the seller pays.", "no")


def test_contrast_correct_uses_first_sentence():
    assert contrast_correct("Detention. Demurrage applies inside the terminal.", "detention", "demurrage")
    assert not contrast_correct("Demurrage. Detention applies outside.", "detention", "demurrage")
    assert not contrast_correct("Detention or demurrage, it depends.", "detention", "demurrage")


def test_grade_and_summarize():
    questions = [
        dict(split="seen", type="fact", term="VGM", question="q1", reference="Verified Gross Mass"),
        dict(split="unseen", type="definition", term="TEU", question="q2", reference="twenty-foot equivalent unit"),
    ]
    rows, samples = grade_generations(questions, ["Verified Gross Mass.", "nothing related"])
    assert [r["passed"] for r in rows] == [1, 0]
    assert samples[0]["output"] == "Verified Gross Mass."
    summary = summarize(rows, "passed")
    assert summary["all/all"] == 0.5
    assert summary["seen/fact"] == 1.0
    assert summary["unseen/definition"] == 0.0
