# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Contrastive training pairs for concepts the models confuse, and a held-out probe set to measure the fix.

The all-terms LoRA model (v2_full) mixed up closely related answers:
  demurrage vs detention      (inside vs outside the terminal)
  DPU vs DDP                  (seller unloads vs seller pays import duty)
  demurrage vs despatch       (finishing late vs early under a charter party)
  COARRI vs CODECO            (vessel discharge/load report vs gate in/out report)
  odd vs even bays            (20-foot vs 40-foot stowage)

Attempt 1 (v3a) taught these answer-first ("Inside the terminal. ...") and fixed only DPU/DDP: the model
committed to the first word, often the option the question mentioned first, and explained correctly afterwards.
So contrast_sft() now:
  - answers reason-first: the deciding condition, then the conclusion, in one sentence
    ("The container is outside the terminal, so the charge is detention.")
  - asks every either/or question in both option orders, to break the bias towards the first option
  - mentions only the correct concept in the first sentence; the confused one comes in the second

CONTRAST_PROBES use different wording and scenarios, are never trained on (build_data.py checks this), and are
graded on the answer's first sentence: it must contain `answer` and must not contain `wrong`.
"""


def _both_orders(template, a, b):
    """'Is it {} or {}?' asked as 'a or b' and as 'b or a'."""
    return [template.format(a, b), template.format(b, a)]


def contrast_sft():
    """(question, answer) pairs used for training when build_data.py runs with --contrast."""
    pairs = []

    def add(questions, answer):
        pairs.extend((q, answer) for q in questions)

    # demurrage vs detention ------------------------------------------------------------------------------
    where = {"demurrage": "inside", "detention": "outside"}
    for charge, other in (("demurrage", "detention"), ("detention", "demurrage")):
        loc, other_loc = where[charge], where[other]
        add(
            _both_orders(f"Is {charge} charged {{}} or {{}} the terminal?", "inside", "outside"),
            f"{charge.capitalize()} is charged while the container is {loc} the terminal after free time. "
            f"{other.capitalize()} applies while it is {other_loc} the terminal.",
        )
        add(
            _both_orders(f"Which charge applies {loc} the terminal, {{}} or {{}}?", "demurrage", "detention"),
            f"The charge that applies {loc} the terminal is {charge}. {other.capitalize()} applies {other_loc} it.",
        )
    scenarios = [
        ("A container stays in the terminal yard after free time ends.", "inside", "demurrage"),
        (
            "Import containers wait at the port past free time because customs clearance is delayed.",
            "inside",
            "demurrage",
        ),
        ("A full container sits on the quay for two weeks after discharge.", "inside", "demurrage"),
        ("A consignee keeps the carrier's container at their warehouse after free time ends.", "outside", "detention"),
        ("An exporter takes an empty container to their factory and returns it late.", "outside", "detention"),
        ("A trucker returns the empty container to the depot after free time has ended.", "outside", "detention"),
    ]
    for situation, loc, charge in scenarios:
        answer = f"The container is {loc} the terminal, so the charge is {charge}."
        add([f"{situation} Which charge applies?"], answer)
        add(_both_orders(f"{situation} Is that {{}} or {{}}?", "demurrage", "detention"), answer)

    # DPU vs DDP ------------------------------------------------------------------------------------------
    add(
        _both_orders("Who pays import duties under DPU, the {} or the {}?", "seller", "buyer"),
        "Under DPU the buyer pays import duties. The seller only has to unload the goods at destination.",
    )
    add(
        _both_orders("Who pays import duties under DDP, the {} or the {}?", "seller", "buyer"),
        "Under DDP the seller pays import duties. The buyer unloads the goods.",
    )
    add(
        _both_orders("Which Incoterm makes the seller pay import duties, {} or {}?", "DPU", "DDP"),
        "The seller pays import duties under DDP (Delivered Duty Paid). Under DPU the buyer pays them.",
    )
    add(
        _both_orders("Which Incoterm makes the seller unload at destination, {} or {}?", "DPU", "DDP"),
        "The seller unloads at destination under DPU (Delivered at Place Unloaded). Under DDP the buyer unloads.",
    )
    add(
        ["Under which Incoterm does the seller pay the import duties?"],
        "The seller pays import duties under DDP. Under DPU and DAP the buyer pays them.",
    )
    add(
        ["Does the seller pay import duties under DPU?", "Is the seller responsible for import duty on DPU terms?"],
        "No. Under DPU the buyer pays import duties; only DDP makes the seller pay them.",
    )
    add(
        ["Does the seller pay import duties under DDP?"],
        "Yes. Under DDP the seller pays import duties, unlike DPU where the buyer pays them.",
    )
    add(
        ["What is the difference between DPU and DDP?"],
        "Under DPU the seller unloads at destination and the buyer pays import duties. "
        "Under DDP the seller pays import duties and the buyer unloads.",
    )

    # demurrage vs despatch (charter party) ---------------------------------------------------------------
    add(
        _both_orders("Is despatch paid for finishing cargo operations {} or {}?", "early", "late"),
        "Despatch is paid for finishing early, before laytime ends. Demurrage is paid for finishing late.",
    )
    add(
        _both_orders("Under a charter party, is demurrage paid for finishing {} or {}?", "early", "late"),
        "Demurrage is paid for finishing late, after laytime has run out. Despatch is paid for finishing early.",
    )
    charter = [
        (
            "Loading was completed in 3 days with 5 days of laytime allowed.",
            "early",
            "the shipowner pays despatch to the charterer",
        ),
        (
            "The vessel finished discharging a day before laytime ended.",
            "early",
            "the shipowner pays despatch to the charterer",
        ),
        (
            "Discharging needed 7 days but the laytime was 4 days.",
            "late",
            "the charterer pays demurrage to the shipowner",
        ),
        (
            "Slow cargo delivery kept loading going beyond the laytime.",
            "late",
            "the charterer pays demurrage to the shipowner",
        ),
    ]
    for situation, timing, outcome in charter:
        answer = f"Cargo operations finished {timing}, so {outcome}."
        add([f"{situation} What payment is due?"], answer)
        add(_both_orders(f"{situation} Is that {{}} or {{}}?", "despatch", "demurrage"), answer)
    add(
        ["What is despatch in chartering?"],
        "Despatch is money the shipowner pays the charterer when cargo operations finish before laytime ends. "
        "It is the opposite of demurrage.",
    )

    # COARRI vs CODECO ------------------------------------------------------------------------------------
    add(
        _both_orders("Which EDI message reports vessel discharge and loading, {} or {}?", "COARRI", "CODECO"),
        "Vessel discharge and loading are reported with COARRI. Gate-in and gate-out use CODECO.",
    )
    add(
        _both_orders("Which EDI message reports gate-in and gate-out, {} or {}?", "COARRI", "CODECO"),
        "Gate-in and gate-out are reported with CODECO. Vessel discharge and loading use COARRI.",
    )

    # odd vs even bays ------------------------------------------------------------------------------------
    add(
        _both_orders("Do 20-foot containers use {} or {} bay numbers?", "odd", "even"),
        "20-foot containers use odd bay numbers. 40-foot containers use even bay numbers.",
    )
    add(
        _both_orders("Do 40-foot containers use {} or {} bay numbers?", "odd", "even"),
        "40-foot containers use even bay numbers. 20-foot containers use odd bay numbers.",
    )
    for bay, size, parity in (("03", "20-foot", "odd"), ("05", "20-foot", "odd"), ("06", "40-foot", "even"),
                              ("10", "40-foot", "even")):  # fmt: skip
        add(
            _both_orders(f"Bay {bay} on a container ship holds which size, {{}} or {{}}?", "20-foot", "40-foot"),
            f"Bay {bay} is an {parity} bay, so it holds {size} containers.",
        )

    return pairs


CONTRAST_SFT = contrast_sft()

# Held-out probes. Graded on the first sentence of the answer.
CONTRAST_PROBES = [
    dict(
        pair="demurrage/detention",
        answer="demurrage",
        wrong="detention",
        question="My container is still in the terminal yard three days after free time ended. What charge applies?",
    ),
    dict(
        pair="demurrage/detention",
        answer="detention",
        wrong="demurrage",
        question="The importer kept the line's container at their factory a week past free time. What is that charge called?",
    ),
    dict(
        pair="demurrage/detention",
        answer="outside",
        wrong="inside",
        question="For detention to be charged, is the box inside or outside the port terminal?",
    ),
    dict(
        pair="demurrage/detention",
        answer="inside",
        wrong="outside",
        question="For demurrage to be charged, is the box inside or outside the port terminal?",
    ),
    dict(pair="DPU/DDP", answer="DDP", wrong="DPU", question="Which Incoterm makes the seller pay import duties?"),
    dict(
        pair="DPU/DDP",
        answer="no",
        wrong="yes",
        question="If I sell on DPU terms, am I responsible for paying the import duty?",
    ),
    dict(
        pair="DPU/DDP",
        answer="DPU",
        wrong="DDP",
        question="Name the Incoterm where the seller is the one who unloads the cargo at the destination.",
    ),
    dict(
        pair="demurrage/despatch",
        answer="despatch",
        wrong="demurrage",
        question="Loading finished two days before laytime ran out. What may the owner pay the charterer?",
    ),
    dict(
        pair="demurrage/despatch",
        answer="demurrage",
        wrong="despatch",
        question="Discharging took longer than the laytime allowed. What does the charterer owe the owner?",
    ),
    dict(
        pair="COARRI/CODECO",
        answer="COARRI",
        wrong="CODECO",
        question="Which EDIFACT message tells the shipping line which boxes were discharged and loaded at the quay?",
    ),
    dict(
        pair="COARRI/CODECO",
        answer="CODECO",
        wrong="COARRI",
        question="Which EDIFACT message reports trucks bringing containers in and out through the gate?",
    ),
    dict(
        pair="odd/even bays",
        answer="odd",
        wrong="even",
        question="Is a twenty-foot box stowed in an odd-numbered or even-numbered bay?",
    ),
    dict(
        pair="odd/even bays",
        answer="even",
        wrong="odd",
        question="Is a forty-foot box stowed in an odd-numbered or even-numbered bay?",
    ),
    dict(pair="acronyms", answer="Notice of Readiness", wrong=None, question="Spell out NOR as used in chartering."),
    dict(
        pair="acronyms", answer="Container Freight Station", wrong=None, question="Spell out CFS as used in shipping."
    ),
    dict(pair="acronyms", answer="Terminal Operating System", wrong=None, question="Spell out TOS as used in ports."),
]
