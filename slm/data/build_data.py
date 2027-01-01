# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Build every dataset from slm/data/knowledge_base.py.

Per version (data/processed/<SLM_RUN>/):
  pretrain_train.txt   domain corpus for pretraining (training templates)
  pretrain_val.txt     text written with held-out templates, for perplexity / bits-per-char
  sft_train.jsonl      instruction pairs for finetuning
  sft_val.jsonl        small validation slice of the SFT pairs

Shared by all versions (data/processed/eval/):
  eval_qa.jsonl        generative QA eval (held-out phrasings)
  eval_mc.jsonl        multiple-choice eval (scored by log-likelihood)
  split.json           which terms are held out of finetuning

Splits:
  seen     term appears in SFT, but the eval uses paraphrased questions never trained on
  unseen   term is held out of SFT completely; its knowledge exists only in the pretraining
           corpus, so this measures pretrain -> finetune transfer

Version flags (v1 = none, v2 = all three):
  --rich         more definition templates, wrapped fact statements, chat-format docs in pretraining
  --aug          SFT question augmentation and entity-centred prompts
  --short_first  fact answers begin with the short answer ("Class 3. IMDG Class 3 covers ...")
  --contrast     v3: contrastive pairs for confused concepts (slm/data/contrasts.py), acronym augmentation
                 that also covers "What does X stand for in shipping?", and questions that use aliases

A leakage check asserts that no eval question appears in the SFT data or the pretraining text.

Usage:
  set SLM_RUN=v2
  python -m slm.data.build_data --n_docs 30000 --rich --aug --short_first
"""

import argparse
import json
import os
import random
import re

from slm.data.contrasts import CONTRAST_PROBES, CONTRAST_SFT
from slm.data.knowledge_base import CATEGORY_TITLES, KB
from slm.paths import EVAL_DIR, PROC

OUT = PROC


def cap(s):
    return s[0].upper() + s[1:] if s else s


# --------------------------------------------------------------- templates
DEF_TRAIN = [
    "{T} is {d}.",
    "In port logistics, {t} refers to {d}.",
    "The term {t} means {d}.",
    "{T}: {d}.",
    "In shipping, {t} is {d}.",
    "{T} can be defined as {d}.",
    "Terminal staff use the term {t} for {d}.",
    "When people in logistics talk about {t}, they mean {d}.",
    "Glossary entry. {T} - {d}.",
    "By definition, {t} is {d}.",
    "In the container industry, {t} describes {d}.",
    "{T} is {d}. It is a common term in port operations.",
]
# v2: extra phrasings so the model learns the facts rather than one sentence pattern
DEF_TRAIN_RICH = DEF_TRAIN + [
    "{T} refers to {d}.",
    "What is {t}? {T} is {d}.",
    "Every logistics professional should know that {t} is {d}.",
    "{T} is the name given to {d}.",
    "In maritime trade, the expression {t} stands for {d}.",
    "You will often hear the term {t} in a terminal. It means {d}.",
    "Note: {t} is {d}.",
    "Key concept - {t}. Meaning: {d}.",
    "If someone mentions {t}, they are talking about {d}.",
    "The word {t} is used for {d}.",
    "Training module. Today we learn about {t}. {T} is {d}.",
    "Remember: {t} means {d}.",
]
FACT_WRAP = [
    "{s}",
    "Fact: {s}",
    "Remember that {sl}",
    "It is worth knowing that {sl}",
    "Note that {sl}",
    "A useful fact for port staff: {s}",
]

DEF_VAL = [  # never used in training text -> honest perplexity
    "Put simply, {t} is {d}.",
    "Our port handbook explains that {t} is {d}.",
    "A planner would describe {t} as {d}.",
]
ALIAS_TPL = [
    "{T} is also known as {a}.",
    "Another name for {t} is {a}.",
    "{A} is another term for {t}.",
]

Q_DEF_TRAIN = [
    "What is {t}?",
    "Define {t}.",
    "What does {t} mean?",
    "Explain {t}.",
    "What is meant by {t}?",
    "Can you explain what {t} is?",
]
Q_DEF_AUG = [
    "Give me the definition of {t}.",
    "Describe {t}.",
    "What is {t} in shipping?",
    "Briefly explain {t}.",
    "{t} - what is that?",
    "Tell me what {t} means.",
    "What is {t} in port operations?",
    "Please define the term {t}.",
]
Q_TERM_AUG = ["What is the term for {d}?", "Name the concept: {d}.", "Which word is used for {d}?"]
Q_WRAP = ["{q}", "Quick question: {q}", "{q} Please answer briefly.", "Tell me, {ql}", "{ql}", "I need to know: {q}"]

Q_DEF_EVAL = [
    "Could you describe {t} in simple words?",
    "I keep hearing about {t}. What is it?",
    "In logistics, what does the term {t} refer to?",
]
Q_TERM_TRAIN = ["Which term describes {d}?", "What is the name for {d}?"]
Q_TERM_EVAL = ["What do we call {d}?"]

T_USER, T_ASSISTANT, T_END = "<|user|>", "<|assistant|>", "<|end|>"
SYSTEM_INTRO = ["", "Port operations guide. ", "Logistics training notes. ", "Terminal handbook. "]

VESSELS = [
    "MV Ocean Pearl",
    "MV Blue Horizon",
    "MSC Aurora",
    "MV Coral Star",
    "MV Northern Light",
    "MV Eastern Dawn",
    "MV Silver Wave",
    "MV Delta Pride",
    "MV Sea Falcon",
    "MV Golden Gate",
    "MV Indus Express",
    "MV Bengal Bay",
    "MV Arabian Sky",
    "MV Pacific Trader",
    "MV Atlantic Hope",
]
PORTS = [
    "Singapore",
    "Rotterdam",
    "Shanghai",
    "Jebel Ali",
    "Nhava Sheva",
    "Mundra",
    "Chennai",
    "Colombo",
    "Hamburg",
    "Antwerp",
    "Busan",
    "Port Klang",
    "Los Angeles",
    "Felixstowe",
    "Kolkata",
    "Visakhapatnam",
    "Tanjung Pelepas",
    "Salalah",
    "Durban",
    "Santos",
]
CARGO = [
    "auto parts",
    "garments",
    "frozen shrimp",
    "bananas",
    "machinery",
    "electronics",
    "rice",
    "cotton yarn",
    "pharmaceuticals",
    "furniture",
    "steel coils",
    "tiles",
    "chemicals",
    "tyres",
    "spices",
]
COMPANIES = [
    "Apex Traders",
    "Sunrise Exports",
    "Global Foods Ltd",
    "Metro Industries",
    "Delta Retail",
    "Orion Pharma",
    "Kestrel Motors",
    "Lotus Textiles",
    "Harbor Steel",
    "Zenith Electronics",
]
LINES = ["the shipping line", "the carrier", "the ocean carrier", "the line"]


def sample_defs(e, templates, rng, k):
    out = []
    for tpl in rng.sample(templates, min(k, len(templates))):
        out.append(tpl.format(T=cap(e["term"]), t=e["term"], d=e["defn"]))
    return out


def alias_lines(e, rng):
    out = []
    for a in e["aliases"]:
        tpl = rng.choice(ALIAS_TPL)
        out.append(tpl.format(T=cap(e["term"]), t=e["term"], A=cap(a), a=a))
    return out


# --------------------------------------------------------------- narratives
def narrative(rng):
    kind = rng.randrange(7)
    v, p1, p2 = rng.choice(VESSELS), *rng.sample(PORTS, 2)
    c, co = rng.choice(CARGO), rng.choice(COMPANIES)
    n_dis, n_load = rng.randint(300, 2500), rng.randint(300, 2500)
    cranes, rate = rng.randint(2, 6), rng.randint(22, 38)
    berth = rng.randint(1, 12)
    if kind == 0:
        s = [
            f"The container ship {v} arrived at the anchorage of {p1} and waited for its berth window.",
            "A licensed pilot boarded the vessel to guide it into the port.",
            f"Two tugboats assisted with towage while the crew completed mooring at berth {berth}.",
            f"{cranes} ship-to-shore cranes worked the vessel, discharging {n_dis} containers and loading {n_load} containers.",
            f"The gross crane rate was {rate} moves per hour.",
            "The stowage plan was shared with the terminal using a BAPLIE message.",
            "After loading, lashing gangs secured the deck containers with rods and twistlocks.",
            f"The vessel then sailed for {p2}, and the terminal sent a COARRI report to the shipping line.",
        ]
    elif kind == 1:
        inc = rng.choice(["FOB", "CIF", "EXW", "DAP", "CFR", "DDP"])
        s = [
            f"{co} imported {c} from {p1} to {p2} under {inc} terms.",
            {
                "FOB": "Under FOB, the buyer arranged the ocean freight and took the risk once the goods were on board the vessel.",
                "CIF": "Under CIF, the seller paid the ocean freight and marine insurance, but risk passed to the buyer once the goods were on board at origin.",
                "EXW": "Under EXW, the buyer collected the goods at the seller's premises and handled export clearance and all freight.",
                "DAP": "Under DAP, the seller delivered the goods to the named place, ready for unloading, and the buyer paid import duties.",
                "CFR": "Under CFR, the seller paid freight to the destination port, but risk passed to the buyer once the goods were on board.",
                "DDP": "Under DDP, the seller paid freight and import duties and carried the risk until delivery to the buyer.",
            }[inc],
            "The shipment moved as an FCL in a 40-foot high cube container, which counts as 2 TEU.",
            "The carrier issued a bill of lading, and the consignee received an arrival notice before the vessel reached port.",
            "A customs broker filed the bill of entry using the commercial invoice, packing list and certificate of origin.",
            "After customs clearance and payment of duty, the shipping agent issued a delivery order.",
            f"The container was collected within free time, so {co} avoided demurrage and detention charges.",
        ]
    elif kind == 2:
        util = rng.randint(55, 95)
        s = [
            f"At the {p1} terminal, yard utilisation reached {util} percent this week.",
            "Above about 80 percent utilisation, rehandles increase and productivity starts to drop."
            if util > 80
            else "At this level the yard has enough space, so rehandles stay low.",
            "The yard planner grouped export containers by vessel, port of discharge and weight class to reduce rehandles.",
            "RTG cranes stacked containers up to five high in each yard block.",
            f"The average dwell time for import containers was {rng.randint(2, 9)} days.",
            "The terminal operating system assigned each truck a slot through the truck appointment system.",
            "OCR cameras at the gate read container numbers and the terminal sent CODECO messages for every gate-in and gate-out.",
        ]
    elif kind == 3:
        t = rng.choice([-18, -20, 2, 4, 13])
        s = [
            f"A reefer container carrying {rng.choice(['frozen shrimp', 'bananas', 'pharmaceuticals', 'frozen meat'])} was discharged at {p1}.",
            "Reefer containers need electrical power, so the yard team connected it to a reefer plug immediately.",
            f"The set temperature was {t} degrees Celsius.",
            "Reefer monitoring staff checked the temperature and power status every few hours as part of the cold chain.",
        ]
    elif kind == 4:
        cls = rng.choice(
            [
                ("Class 3", "flammable liquids", "1993"),
                ("Class 8", "corrosive substances", "1760"),
                ("Class 2", "gases", "1075"),
                ("Class 9", "miscellaneous dangerous goods", "3077"),
            ]
        )
        s = [
            f"An ISO tank container with {cls[1]} was booked from {p1} to {p2}.",
            f"Under the IMDG Code the cargo was {cls[0]}, declared with UN number {cls[2]} on the dangerous goods declaration.",
            "The IMDG Code divides dangerous goods into 9 classes.",
            "The vessel planner stowed the container according to segregation rules, away from incompatible cargo.",
        ]
    elif kind == 5:
        days = rng.randint(3, 8)
        s = [
            f"A bulk carrier was chartered on a voyage charter to load {rng.choice(['coal', 'iron ore', 'grain', 'cement'])} at {p1}.",
            f"The charter party allowed {days} days of laytime for loading.",
            "When the vessel arrived, the master tendered the notice of readiness.",
            "Grab cranes discharged the cargo into hoppers on the quay.",
            rng.choice(
                [
                    "Loading took longer than laytime, so the charterer paid demurrage to the owner.",
                    "Loading finished early, so the owner paid despatch to the charterer.",
                ]
            ),
        ]
    else:
        s = [
            f"{co} shipped {c} from {p1} to {p2} as LCL cargo.",
            "Its pallets were consolidated with cargo from other shippers at a container freight station.",
            "The forwarder, acting as an NVOCC, issued a house bill of lading to the shipper.",
            "The shipping line issued a master bill of lading to the forwarder.",
            "Before the cut-off time, the stuffed container's VGM was declared by the shipper, as required by SOLAS.",
            f"At {p2}, the container was transshipped from the mainline vessel to a feeder vessel.",
            "At destination, the container was destuffed at the CFS and each consignee collected their cargo.",
        ]
    return " ".join(s)


# --------------------------------------------------------------- documents
def fact_line(f, rng, rich):
    s = f[3]
    if not rich:
        return s
    sl = s if s.split()[0].isupper() else s[0].lower() + s[1:]
    return rng.choice(FACT_WRAP).format(s=s, sl=sl)


def article(entries, rng, templates, k_def=2, rich=False):
    cat = entries[0]["cat"]
    head = rng.choice(SYSTEM_INTRO) + CATEGORY_TITLES[cat] + "."
    body = []
    for e in rng.sample(entries, k=min(len(entries), rng.randint(4, 9))):
        lines = sample_defs(e, templates, rng, k=rng.randint(1, k_def)) + alias_lines(e, rng)
        lines += [fact_line(f, rng, rich) for f in e["facts"] if rng.random() < 0.8]
        body.append(" ".join(lines))
    return head + "\n" + "\n".join(body)


def faq_doc(entries, rng):
    lines = ["Frequently asked questions about " + CATEGORY_TITLES[entries[0]["cat"]].lower() + "."]
    for e in rng.sample(entries, k=min(len(entries), rng.randint(3, 6))):
        q = rng.choice(Q_DEF_TRAIN).format(t=e["term"])
        lines.append(f"Q: {q}\nA: {cap(e['term'])} is {e['defn']}.")
        for f in e["facts"]:
            if rng.random() < 0.6:
                lines.append(f"Q: {f[0]}\nA: {f[3]}")
    return "\n".join(lines)


def chat_doc(entries, rng, a):
    """v2: instruction-formatted text inside pretraining, so the chat format and the domain knowledge connect."""
    parts = []
    for e in rng.sample(entries, k=min(len(entries), rng.randint(2, 4))):
        q, r = rng.choice(base_pairs(e, a))
        parts.append(T_USER + "\n" + q + "\n" + T_ASSISTANT + "\n" + r + T_END)
    return "\n".join(parts)


def build_pretrain(entries, rng, n_docs, templates, with_faq, a=None):
    by_cat = {}
    for e in entries:
        by_cat.setdefault(e["cat"], []).append(e)
    cats = list(by_cat)
    docs = []
    for _ in range(n_docs):
        r = rng.random()
        rich = bool(a and a.rich)
        if r < 0.45:
            docs.append(article(by_cat[rng.choice(cats)], rng, templates, rich=rich))
        elif r < 0.55 and with_faq and rich:
            docs.append(chat_doc(by_cat[rng.choice(cats)], rng, a))
        elif r < 0.65 and with_faq:
            docs.append(faq_doc(by_cat[rng.choice(cats)], rng))
        else:
            docs.append(narrative(rng))
    return docs


# --------------------------------------------------------------- SFT + eval
def def_answer(e):
    return f"{cap(e['term'])} is {e['defn']}."


def norm_txt(s):
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())


def fact_answer(ans, stmt, a):
    """v2 short_first: lead with the short answer unless the statement already starts with it."""
    if a is not None and a.short_first and not norm_txt(stmt).startswith(norm_txt(ans)):
        return f"{cap(ans)}. {stmt}"
    return stmt


def base_pairs(e, a=None):
    pairs = [(q.format(t=e["term"]), def_answer(e)) for q in Q_DEF_TRAIN]
    pairs += [(q.format(d=e["defn"]), f"That is called {e['term']}.") for q in Q_TERM_TRAIN]
    for qt, _qe, ans, stmt in e["facts"]:
        pairs.append((qt, fact_answer(ans, stmt, a)))
    return pairs


def sft_pairs(e, a=None, rng=None):
    pairs = base_pairs(e, a)
    if a is None or not a.aug:
        return pairs
    # v2 augmentation: more question phrasings + entity-centred prompts
    t, d = e["term"], e["defn"]
    pairs += [(q.format(t=t), def_answer(e)) for q in Q_DEF_AUG]
    pairs += [(q.format(d=d), f"That is called {t}.") for q in Q_TERM_AUG]
    for qt, _qe, ans, stmt in e["facts"]:
        for w in rng.sample(Q_WRAP, 3):
            pairs.append((w.format(q=qt, ql=qt[0].lower() + qt[1:]), fact_answer(ans, stmt, a)))
        acronym = acronym_of(qt, a)
        if acronym:
            x = acronym
            for q in (
                f"What is the full form of {x}?",
                f"Expand the abbreviation {x}.",
                f"What is {x} an abbreviation for?",
            ):
                pairs.append((q, fact_answer(ans, stmt, a)))
    know = def_answer(e) + "".join(" " + f[3] for f in e["facts"])
    pairs += [(f"What do you know about {t}?", know), (f"Tell me about {t}.", know)]
    for f in e["facts"]:
        pairs.append((f"Tell me a fact about {t}.", f[3]))
    for al in e["aliases"]:
        pairs.append((f"What is another name for {t}?", f"{cap(t)} is also known as {al}."))
        if a.contrast:  # v3: questions that use the alias itself ("What is a reshuffle?")
            pairs.append((f"What is {al}?", f"{cap(al)} is another name for {t}. {def_answer(e)}"))
    return pairs


def acronym_of(question, a):
    """The X in "What does X stand for?". v3 (--contrast) also matches "What does X stand for in shipping?"."""
    if a.contrast:
        m = re.match(r"^What does (\S+) stand for( (in|at) [^?]+)?\?$", question)
        return m.group(1) if m else None
    if question.startswith("What does ") and question.endswith(" stand for?"):
        return question[len("What does ") : -len(" stand for?")]
    return None


def contrast_pairs(rng):
    """v3: the CONTRAST_SFT pairs, upweighted 3x, each also with two wrapped phrasings."""
    pairs = []
    for q, ans in CONTRAST_SFT:
        pairs += [(q, ans)] * 3
        for w in rng.sample(Q_WRAP[1:], 2):
            pairs.append((w.format(q=q, ql=q[0].lower() + q[1:]), ans))
    return pairs


def answer_kind(a):
    if any(ch.isdigit() for ch in a) and len(a.split()) <= 3:
        return "num"
    if all(w[:1].isupper() or w in ("and", "of", "at", "in", "for") for w in a.replace(",", "").split()):
        return "name"
    return "phrase"


def build_eval(entries, split_of, rng):
    qa, mc = [], []
    all_facts = [(e, f) for e in entries for f in e["facts"]]
    by_cat = {}
    for e in entries:
        by_cat.setdefault(e["cat"], []).append(e)
    for e in entries:
        sp = split_of[e["term"]]
        others = [o for o in by_cat[e["cat"]] if o is not e] or [o for o in entries if o is not e]
        # definition questions (generative + MC)
        for q in Q_DEF_EVAL:
            qtext = q.format(t=e["term"])
            qa.append(dict(split=sp, type="definition", term=e["term"], question=qtext, reference=def_answer(e)))
        q = rng.choice(Q_DEF_EVAL).format(t=e["term"])
        dis = rng.sample(others, min(3, len(others)))
        opts = [def_answer(e)] + [f"{cap(e['term'])} is {o['defn']}." for o in dis]
        mc.append(dict(split=sp, type="definition", term=e["term"], question=q, options=opts, answer=0))
        # term identification (MC)
        q = Q_TERM_EVAL[0].format(d=e["defn"])
        opts = [f"That is called {e['term']}."] + [f"That is called {o['term']}." for o in dis]
        mc.append(dict(split=sp, type="term", term=e["term"], question=q, options=opts, answer=0))
        # facts
        for _qt, qe, ans, stmt in e["facts"]:
            qa.append(dict(split=sp, type="fact", term=e["term"], question=qe, reference=ans, statement=stmt))
            kind = answer_kind(ans)
            pool = [f2[2] for (_e2, f2) in all_facts if f2[2] != ans and answer_kind(f2[2]) == kind]
            pool = sorted(set(pool))
            if len(pool) >= 3:
                opts = [ans] + rng.sample(pool, 3)
                mc.append(dict(split=sp, type="fact", term=e["term"], question=qe, options=opts, answer=0))
    for item in mc:  # shuffle option order, track gold
        gold = item["options"][item["answer"]]
        rng.shuffle(item["options"])
        item["answer"] = item["options"].index(gold)
    return qa, mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--n_docs", type=int, default=60000, help="pretraining documents")
    ap.add_argument("--holdout_frac", type=float, default=0.15, help="terms held out of SFT (0 = train on all)")
    ap.add_argument("--eval_dir", default=EVAL_DIR, help="where to write the eval sets (keep the shared ones intact)")
    ap.add_argument("--rich", action="store_true", help="v2: more pretraining templates + chat-format docs")
    ap.add_argument("--aug", action="store_true", help="v2: SFT question augmentation + entity prompts")
    ap.add_argument("--short_first", action="store_true", help="v2: fact answers start with the short answer")
    ap.add_argument(
        "--contrast",
        action="store_true",
        help="v3: contrastive pairs for confused concepts, full acronym augmentation, alias questions",
    )
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(OUT, exist_ok=True)

    terms = [e["term"] for e in KB]
    held = set(random.Random(args.seed + 1).sample(terms, int(len(terms) * args.holdout_frac)))
    split_of = {t: ("unseen" if t in held else "seen") for t in terms}

    train_docs = build_pretrain(KB, rng, args.n_docs, DEF_TRAIN_RICH if args.rich else DEF_TRAIN, with_faq=True, a=args)
    val_docs = build_pretrain(KB, random.Random(args.seed + 7), max(800, args.n_docs // 40), DEF_VAL, with_faq=False)
    with open(os.path.join(OUT, "pretrain_train.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(train_docs))
    with open(os.path.join(OUT, "pretrain_val.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(val_docs))

    sft = []
    for e in KB:
        if split_of[e["term"]] == "seen":
            sft += [dict(prompt=q, response=r, term=e["term"]) for q, r in sft_pairs(e, args, rng)]
    if args.contrast:
        sft += [dict(prompt=q, response=r, term="contrast") for q, r in contrast_pairs(rng)]
    rng.shuffle(sft)
    n_val = max(50, len(sft) // 20)
    with open(os.path.join(OUT, "sft_train.jsonl"), "w", encoding="utf-8") as f:
        for r in sft[n_val:]:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT, "sft_val.jsonl"), "w", encoding="utf-8") as f:
        for r in sft[:n_val]:
            f.write(json.dumps(r) + "\n")

    # eval sets: own RNG, independent of the version flags -> identical for every version
    qa, mc = build_eval(KB, split_of, random.Random(args.seed + 99))
    eval_qs = {r["question"] for r in qa} | {r["question"] for r in mc} | {p["question"] for p in CONTRAST_PROBES}
    sft_qs = {r["prompt"] for r in sft}
    corpus = "\n".join(train_docs)
    leak_sft = [q for q in eval_qs if q in sft_qs]
    leak_pre = [q for q in eval_qs if q in corpus]
    assert not leak_sft and not leak_pre, f"eval leakage: {leak_sft[:3]} {leak_pre[:3]}"
    print(f"leakage check passed: none of {len(eval_qs)} eval questions appear in SFT data or pretraining text")
    os.makedirs(args.eval_dir, exist_ok=True)
    for name, rows in (("eval_qa.jsonl", qa), ("eval_mc.jsonl", mc)):
        with open(os.path.join(args.eval_dir, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.eval_dir, "split.json"), "w") as f:
        json.dump(dict(unseen=sorted(held), seen=sorted(set(terms) - held)), f, indent=1)

    chars = sum(len(d) for d in train_docs)
    print(f"KB entries: {len(KB)} | held out of SFT: {len(held)}")
    print(f"pretrain train: {len(train_docs)} docs, {chars / 1e6:.1f}M chars | val: {len(val_docs)} docs")
    print(f"SFT train/val: {len(sft) - n_val}/{n_val} | eval QA: {len(qa)} | eval MC: {len(mc)}")


if __name__ == "__main__":
    main()
