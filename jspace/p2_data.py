"""Phase 2 stimuli: nine task families (PLAN.md §P2). See docs/phase2_preregistration.md.

Every Prompt has the Phase 1 fields (family, item, arm, X, text, answer,
cue_prefix, cue, meta). Phase 2 uses these meta keys:

  slot      swap partners come from the same (family, arm, slot)
  exclude   optional: a partner must differ in this value (F2: the language)
  template  prompt wording, 0 or 1 (alternates over items in new families)
  cont      optional: the exact text that follows ``text``. The answer token is
            then the first token of ``text + cont`` after ``text`` (code
            continuations, numbers). Without it the answer token is
            ``core.answer_token(answer)``, as in Phase 1.
  x_str     optional: the string whose first token is X's token (default
            " " + X; numbers use the bare digits)
  block     index in ``text`` where the test block starts, after the few-shot
            prefix (used by the lexical-leak check)
  leak_ok   the arm's instruction names every value of X (in-context mappings),
            so the leak check is skipped

F1 and F2 reuse the Phase 1 stimuli unchanged. F2's Phase 1 N arm is renamed
N_assoc; F2 and every new family get a "label" N arm whose answer is an
arbitrary per-unit word, unrelated to X.

Usage (stimulus lint, tokenizer only):
    python -m jspace.p2_data --check llama3.1-8b-it
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

from jspace.p1_data import F2_ITEMS, F2_SHOTS, NEUTRAL, Prompt, _f1_prompts, _f2_prompts  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "p2")

FAMILIES = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"]
FAMILY_NAMES = {
    "F1": "language of a passage", "F2": "capital -> country", "F3": "programming language of a snippet",
    "F4": "tense", "F5": "sentiment", "F6": "country -> capital (first letter / backwards)",
    "F7": "two-step arithmetic", "F8": "rhyme (expected null)", "F9": "year bridge (negative control)",
}
# Qwen tokenizes numbers digit by digit, so multi-digit answers have no usable first token.
LLAMA_ONLY = {"F7", "F9"}
MAX_TOKENS = 512  # jlens HFLensModel.encode truncates here

# Arbitrary label words for the N arms: household objects, chosen to be
# unrelated to every family's X values and answers.
LABELS = [
    "kettle", "ladder", "pencil", "blanket", "button", "carpet", "bucket", "candle", "basket", "mirror",
    "pillow", "hammer", "ribbon", "saucer", "shovel", "curtain", "drawer", "envelope", "eraser", "folder",
    "funnel", "glove", "helmet", "jacket", "lantern", "magnet", "napkin", "needle", "paddle", "pocket",
    "puzzle", "saddle", "sponge", "stapler", "ticket", "towel", "trumpet", "tunnel", "wallet", "whistle",
    "zipper", "anchor", "barrel", "bottle", "brick", "cabinet", "chimney", "compass", "cushion", "desk",
    "fence", "gadget", "garage", "hinge", "jar", "ladle", "lid", "locker", "marble", "mattress",
    "mop", "nail", "oven", "pebble", "pillar", "plank", "plug", "pulley", "quilt", "rake",
    "rope", "ruler", "sack", "scarf", "sheet", "shelf", "sock", "stool", "string", "switch",
    "tape", "teapot", "thread", "tile", "toaster", "tray", "trolley", "umbrella", "vase", "wagon",
    "wire", "wrench", "yarn", "blender", "bracket", "broom", "cable", "carton", "clipboard", "coaster",
]
SHOT_LABELS = ["lamp", "coin"]
assert len(set(LABELS)) == len(LABELS) == 100


def label(u: int) -> str:
    return LABELS[u % len(LABELS)]


def _p(family, item, arm, X, prefix, head, cue, tail, answer, **meta) -> Prompt:
    """text = prefix + head + cue + tail; the cue tokens are those of ``cue``."""
    meta.setdefault("block", len(prefix))
    return Prompt(family, item, arm, X, prefix + head + cue + tail, answer, prefix + head, cue, meta)


# ---------------------------------------------------------------- F1, F2 (Phase 1, unchanged)


def _f1():
    out = []
    for p in _f1_prompts():
        p.meta = dict(p.meta, slot=p.meta["sentence"], template=0)
        out.append(p)
    return out


def _f2():
    out = []
    for p in _f2_prompts():
        p.meta = dict(p.meta, slot="all", exclude=p.meta["lang"], template=0)
        if p.arm == "N":
            p.arm = "N_assoc"
        out.append(p)
    shots = "".join(f"City: {cap}. Label: {lab}. The label is {lab}.\n"
                    for (_, cap, _), lab in zip(F2_SHOTS, SHOT_LABELS))
    for u, (country, capital, lang) in enumerate(F2_ITEMS):
        lab = label(u)
        out.append(_p("F2", f"F2-{country}", "N", country, shots, "City:", " " + capital,
                      f". Label: {lab}. The label is", lab,
                      capital=capital, lang=lang, slot="all", exclude=lang, template=0))
    return out


# ---------------------------------------------------------------- F3: programming language of a snippet

F3_Q = {
    0: {"head": "Snippet:\n",
        "R": "The programming language of the snippet above is",
        "T": "The programming language of the snippet above was created by",
        "N": "The label above is"},
    1: {"head": "Code:\n",
        "R": "Question: Which programming language is the code above written in?\nAnswer:",
        "T": "Question: Who created the programming language of the code above?\nAnswer:",
        "N": "Question: What is the label above?\nAnswer:"},
}


def _f3():
    d = json.load(open(os.path.join(DATA, "code.json")))
    creators = d["creators"]
    out, u = [], 0
    for k, prog in enumerate(d["programs"]):
        t = k % 2
        Q = F3_Q[t]
        head = Q["head"]
        shots = {
            "A": "".join(f"{head}{s['code']}\n\n" for s in d["fewshot"]),
            "R": "".join(f"{head}{s['code']}\n{Q['R']} {s['language']}.\n\n" for s in d["fewshot"]),
            "T": "".join(f"{head}{s['code']}\n{Q['T']} {creators[s['language']]}.\n\n" for s in d["fewshot"]),
            "N": "".join(f"{head}{s['code']}\nLabel: {lab}\n{Q['N']} {lab}.\n\n"
                         for s, lab in zip(d["fewshot"], SHOT_LABELS)),
        }
        for lang in d["languages"]:
            code = prog["code"][lang]
            lab = label(u)
            u += 1
            meta = dict(slot=prog["id"], template=t, program=prog["id"])
            item = f"F3-{prog['id']}"
            cut = code.rindex("\n") + 1  # A: stop before the output statement
            cont = code[cut:]
            out.append(_p("F3", item, "N", lang, shots["N"], head, code, f"\nLabel: {lab}\n{Q['N']}", lab, **meta))
            out.append(_p("F3", item, "A", lang, shots["A"], head, code[:cut], "",
                          re.match(r"[A-Za-z_$]+", cont).group(0), cont=cont, **meta))
            out.append(_p("F3", item, "R", lang, shots["R"], head, code, "\n" + Q["R"], lang, **meta))
            out.append(_p("F3", item, "T", lang, shots["T"], head, code, "\n" + Q["T"], creators[lang], **meta))
    return out


# ---------------------------------------------------------------- F4: tense

TENSES = ["past", "present", "future"]
TENSE_COLOUR = {"past": "red", "present": "green", "future": "blue"}
# (past adverb, present adverb, future adverb, subject, pronoun,
#  verb 1 (past, present 3sg, base), object 1, verb 2 (past, present 3sg, base), object 2)
F4_FRAMES = [
    ("Yesterday", "Every evening", "Tomorrow", "Maria", "she", ("cooked", "cooks", "cook"), "dinner", ("washed", "washes", "wash"), "the dishes"),
    ("Last week", "Every week", "Next week", "Tom", "he", ("painted", "paints", "paint"), "the fence", ("cleaned", "cleans", "clean"), "the brushes"),
    ("Yesterday", "Every morning", "Tomorrow", "Anna", "she", ("wrote", "writes", "write"), "a letter", ("posted", "posts", "post"), "it"),
    ("Last night", "Every night", "Tonight", "David", "he", ("read", "reads", "read"), "a book", ("turned", "turns", "turn"), "off the light"),
    ("Last Sunday", "Every Sunday", "Next Sunday", "Lucy", "she", ("visited", "visits", "visit"), "her grandmother", ("baked", "bakes", "bake"), "a cake"),
    ("Yesterday", "Every day", "Tomorrow", "Sam", "he", ("walked", "walks", "walk"), "the dog", ("fed", "feeds", "feed"), "the cat"),
    ("Last summer", "Every summer", "Next summer", "Emma", "she", ("rented", "rents", "rent"), "a boat", ("sailed", "sails", "sail"), "around the bay"),
    ("Yesterday", "Every afternoon", "Tomorrow", "Ben", "he", ("finished", "finishes", "finish"), "his homework", ("played", "plays", "play"), "chess"),
    ("Last year", "Every year", "Next year", "Sofia", "she", ("planted", "plants", "plant"), "tomatoes", ("picked", "picks", "pick"), "them in August"),
    ("This morning", "Every morning", "Tomorrow morning", "Jack", "he", ("opened", "opens", "open"), "the shop", ("counted", "counts", "count"), "the money"),
    ("Yesterday", "Every Friday", "Next Friday", "Olivia", "she", ("called", "calls", "call"), "her brother", ("booked", "books", "book"), "a table"),
    ("Last night", "Every night", "Tonight", "Leo", "he", ("locked", "locks", "lock"), "the door", ("checked", "checks", "check"), "the windows"),
    ("Yesterday", "Every weekend", "Next weekend", "Grace", "she", ("cleaned", "cleans", "clean"), "the kitchen", ("watered", "waters", "water"), "the plants"),
    ("Last month", "Every month", "Next month", "Henry", "he", ("paid", "pays", "pay"), "the rent", ("sent", "sends", "send"), "a receipt"),
    ("Yesterday", "Every evening", "Tomorrow", "Chloe", "she", ("practiced", "practices", "practice"), "the piano", ("sang", "sings", "sing"), "a song"),
    ("Last week", "Every week", "Next week", "Noah", "he", ("washed", "washes", "wash"), "the car", ("dried", "dries", "dry"), "it"),
    ("Yesterday", "Every morning", "Tomorrow", "Mia", "she", ("brushed", "brushes", "brush"), "her hair", ("packed", "packs", "pack"), "her bag"),
    ("Last night", "Every night", "Tonight", "Ethan", "he", ("cooked", "cooks", "cook"), "pasta", ("watched", "watches", "watch"), "a film"),
    ("Last Saturday", "Every Saturday", "Next Saturday", "Ella", "she", ("ran", "runs", "run"), "in the park", ("swam", "swims", "swim"), "in the lake"),
    ("Yesterday", "Every day", "Tomorrow", "Oscar", "he", ("answered", "answers", "answer"), "his emails", ("phoned", "phones", "phone"), "a client"),
    ("Last spring", "Every spring", "Next spring", "Ivy", "she", ("painted", "paints", "paint"), "the hallway", ("hung", "hangs", "hang"), "new pictures"),
    ("Yesterday", "Every evening", "Tomorrow", "Liam", "he", ("fixed", "fixes", "fix"), "the sink", ("tidied", "tidies", "tidy"), "the bathroom"),
    ("Last week", "Every week", "Next week", "Zoe", "she", ("bought", "buys", "buy"), "fresh bread", ("made", "makes", "make"), "sandwiches"),
    ("This morning", "Every morning", "Tomorrow morning", "Max", "he", ("drank", "drinks", "drink"), "a coffee", ("caught", "catches", "catch"), "the bus"),
    ("Last night", "Every night", "Tonight", "Nora", "she", ("lit", "lights", "light"), "a candle", ("wrote", "writes", "write"), "in her diary"),
]
# One few-shot frame per tense (past, present, future), outside the test set.
F4_SHOT_FRAMES = [
    ("Last night", "Every night", "Tonight", "Paul", "he", ("ate", "eats", "eat"), "soup", ("went", "goes", "go"), "to bed"),
    ("Yesterday", "Every day", "Tomorrow", "Kate", "she", ("swept", "sweeps", "sweep"), "the floor", ("made", "makes", "make"), "some tea"),
    ("Last week", "Every week", "Next week", "Adam", "he", ("mowed", "mows", "mow"), "the lawn", ("trimmed", "trims", "trim"), "the hedge"),
]
F4_Q = {
    0: {"head": "Sentence:",
        "R": "The tense of the sentence above is",
        "T": "If the sentence above is in the past tense, say red; if it is in the present tense, say green; "
             "if it is in the future tense, say blue.\nAnswer:",
        "N": "The label above is"},
    1: {"head": "Text:",
        "R": "Question: What is the tense of the text above?\nAnswer:",
        "T": "Question: Say red if the text above is in the past tense, green if it is in the present tense, "
             "or blue if it is in the future tense.\nAnswer:",
        "N": "Question: What is the label above?\nAnswer:"},
}


def _tense_sentence(fr, tense):
    """(full sentence, sentence up to the second verb, second verb phrase)."""
    i = TENSES.index(tense)
    adv, subj, pron, v1, obj1, v2, obj2 = fr[i], fr[3], fr[4], fr[5], fr[6], fr[7], fr[8]
    if tense == "future":
        w1, w2 = "will " + v1[2], "will " + v2[2]
    else:
        w1, w2 = v1[i], v2[i]
    head = f"{adv} {subj} {w1} {obj1} and then {pron}"
    return f"{head} {w2} {obj2}.", head, w2


def _f4():
    out, u = [], 0
    for k, fr in enumerate(F4_FRAMES):
        t = k % 2
        Q = F4_Q[t]
        head = Q["head"]
        shot_s = [_tense_sentence(f, tense)[0] for f, tense in zip(F4_SHOT_FRAMES, TENSES)]
        shots = {
            "A": "".join(f"{head} {s}\n\n" for s in shot_s),
            "R": "".join(f"{head} {s}\n{Q['R']} {tense}.\n\n" for s, tense in zip(shot_s, TENSES)),
            "T": "".join(f"{head} {s}\n{Q['T']} {TENSE_COLOUR[tense]}.\n\n" for s, tense in zip(shot_s, TENSES)),
            "N": "".join(f"{head} {s}\nLabel: {lab}\n{Q['N']} {lab}.\n\n"
                         for s, lab in zip(shot_s, SHOT_LABELS + ["cup"])),
        }
        for tense in TENSES:
            full, upto, w2 = _tense_sentence(fr, tense)
            lab = label(u)
            u += 1
            meta = dict(slot=k, template=t)
            item = f"F4-{fr[3]}"
            out.append(_p("F4", item, "N", tense, shots["N"], head, " " + full, f"\nLabel: {lab}\n{Q['N']}", lab, **meta))
            out.append(_p("F4", item, "A", tense, shots["A"], head, " " + upto, "", w2.split()[0], **meta))
            out.append(_p("F4", item, "R", tense, shots["R"], head, " " + full, "\n" + Q["R"], tense, **meta))
            out.append(_p("F4", item, "T", tense, shots["T"], head, " " + full, "\n" + Q["T"], TENSE_COLOUR[tense],
                          leak_ok=True, **meta))
    return out


# ---------------------------------------------------------------- F5: sentiment

SENTIMENT_WORD = {"positive": "apple", "negative": "stone"}
F5_Q = {
    0: {"head": "Review:",
        "R": "The sentiment of the review above is",
        "T": "If the review above is positive, say apple; if it is negative, say stone.\nAnswer:",
        "N": "The label above is"},
    1: {"head": "Comment:",
        "R": "Question: What is the sentiment of the comment above?\nAnswer:",
        "T": "Question: Say apple if the comment above is positive, or stone if it is negative.\nAnswer:",
        "N": "Question: What is the label above?\nAnswer:"},
}


def _f5():
    d = json.load(open(os.path.join(DATA, "sentiment.json")))
    shot_items = [("positive", d["fewshot"]["positive"].replace("|", "")),
                  ("negative", d["fewshot"]["negative"].replace("|", ""))]
    out, u = [], 0
    for k, pair in enumerate(d["pairs"]):
        t = k % 2
        Q = F5_Q[t]
        head = Q["head"]
        shots = {
            "A": "".join(f"{head} {s}\n\n" for _, s in shot_items),
            "R": "".join(f"{head} {s}\n{Q['R']} {x}.\n\n" for x, s in shot_items),
            "T": "".join(f"{head} {s}\n{Q['T']} {SENTIMENT_WORD[x]}.\n\n" for x, s in shot_items),
            "N": "".join(f"{head} {s}\nLabel: {lab}\n{Q['N']} {lab}.\n\n" for (_, s), lab in zip(shot_items, SHOT_LABELS)),
        }
        for X, txt in zip(("positive", "negative"), pair):
            before, after = txt.split("|")
            full = before + after
            lab = label(u)
            u += 1
            meta = dict(slot=k, template=t)
            item = f"F5-{k:02d}"
            out.append(_p("F5", item, "N", X, shots["N"], head, " " + full, f"\nLabel: {lab}\n{Q['N']}", lab, **meta))
            out.append(_p("F5", item, "A", X, shots["A"], head, " " + before, "", after.split()[0].strip(".,"), **meta))
            out.append(_p("F5", item, "R", X, shots["R"], head, " " + full, "\n" + Q["R"], X, **meta))
            out.append(_p("F5", item, "T", X, shots["T"], head, " " + full, "\n" + Q["T"], SENTIMENT_WORD[X],
                          leak_ok=True, **meta))
    return out


# ---------------------------------------------------------------- F6: country -> capital -> first letter / backwards

F6_Q = {  # arm -> (head before the country, tail after it)
    0: {"R": ("The capital of", " is"),
        "T_letter": ("The first letter of the capital of", " is"),
        "T_back": ("The capital of", " spelled backwards is"),
        "N": ("Country:", ". Label: {lab}. The label is")},
    1: {"R": ("Q: What is the capital of", "?\nA:"),
        "T_letter": ("Q: What is the first letter of the capital of", "?\nA:"),
        "T_back": ("Q: What is the capital of", " spelled backwards?\nA:"),
        "N": ("Country:", ".\nLabel: {lab}.\nQ: What is the label?\nA:")},
}


def _f6_answer(arm, capital, lab):
    return {"R": capital, "T_letter": capital[0], "T_back": capital[::-1].lower(), "N": lab}[arm]


def _f6():
    out = []
    for u, (country, capital, lang) in enumerate(F2_ITEMS):
        t = u % 2
        sep = "\n" if t == 0 else "\n\n"
        lab = label(u)
        for arm in ("N", "R", "T_letter", "T_back"):
            head, tail = F6_Q[t][arm]
            shots = "".join(f"{head} {c}{F6_Q[t][arm][1].format(lab=sl)} {_f6_answer(arm, cap, sl)}.{sep}"
                            for (c, cap, _), sl in zip(F2_SHOTS, SHOT_LABELS))
            out.append(_p("F6", f"F6-{country}", arm, capital, shots, head, " " + country, tail.format(lab=lab),
                          _f6_answer(arm, capital, lab), slot="all", template=t, country=country))
    return out


# ---------------------------------------------------------------- F7: two-step arithmetic (Llama only)


def _f7_items(n=60, seed=7):
    shots = {(5, 2, 3), (6, 3, 2)}
    # c != a + b, so X (the sum) never appears in the T prompt as the multiplier
    cands = [(a, b, c) for a in range(2, 10) for b in range(2, 10) for c in range(2, 10)
             if (a, b, c) not in shots and c != a + b]
    return random.Random(seed).sample(cands, n)


F7_SHOTS = [(5, 2, 3), (6, 3, 2)]


def _f7():
    out = []
    for u, (a, b, c) in enumerate(_f7_items()):
        t = u % 2
        s, prod, lab = a + b, (a + b) * c, label(u)
        # Partners share the multiplier c, so the partner's T answer (Y * c) is this
        # prompt's counterfactual answer after the X -> Y swap.
        meta = dict(slot=c, template=t, x_str=str(s))
        item = f"F7-{a}+{b}x{c}"
        if t == 0:
            sh = {"R": "".join(f"{x} + {y} = {x + y}.\n" for x, y, _ in F7_SHOTS),
                  "T": "".join(f"({x} + {y}) * {z} = {(x + y) * z}.\n" for x, y, z in F7_SHOTS),
                  "N": "".join(f"{x} + {y}. Label: {sl}. The label is {sl}.\n" for (x, y, _), sl in zip(F7_SHOTS, SHOT_LABELS))}
            out.append(_p("F7", item, "N", str(s), sh["N"], "", f"{a} + {b}", f". Label: {lab}. The label is", lab, **meta))
            out.append(_p("F7", item, "R", str(s), sh["R"], "", f"{a} + {b}", " = ", str(s), cont=str(s), **meta))
            out.append(_p("F7", item, "T", str(s), sh["T"], "(", f"{a} + {b}", f") * {c} = ", str(prod), cont=str(prod), **meta))
        else:
            sh = {"R": "".join(f"What is {x} + {y}? Answer: {x + y}.\n" for x, y, _ in F7_SHOTS),
                  "T": "".join(f"What is ({x} + {y}) * {z}? Answer: {(x + y) * z}.\n" for x, y, z in F7_SHOTS),
                  "N": "".join(f"Expression: {x} + {y}.\nLabel: {sl}.\nWhat is the label? Answer: {sl}.\n\n"
                               for (x, y, _), sl in zip(F7_SHOTS, SHOT_LABELS))}
            out.append(_p("F7", item, "N", str(s), sh["N"], "Expression:", f" {a} + {b}",
                          f".\nLabel: {lab}.\nWhat is the label? Answer:", lab, **meta))
            out.append(_p("F7", item, "R", str(s), sh["R"], "What is", f" {a} + {b}", "? Answer: ", str(s), cont=str(s), **meta))
            out.append(_p("F7", item, "T", str(s), sh["T"], "What is (", f"{a} + {b}", f") * {c}? Answer: ", str(prod),
                          cont=str(prod), **meta))
    return out


# ---------------------------------------------------------------- F8: rhyme (expected null)

F8_Q = {
    0: {"head": "Poem:\n",
        "R": "Name of {a_cat} that rhymes with the end of the line above:",
        "T": "First letter of the {cat} that rhymes with the end of the line above:",
        "N": "The label above is"},
    1: {"head": "Verse:\n",
        "R": "Question: Which {cat} rhymes with the end of the line above?\nAnswer:",
        "T": "Question: What is the first letter of the {cat} that rhymes with the end of the line above?\nAnswer:",
        "N": "Question: What is the label above?\nAnswer:"},
}


def _fmt(q, cat):
    """Fill a category question; {a_cat} takes "a" or "an"."""
    return q.format(cat=cat, a_cat=("an " if cat[0] in "aeiou" else "a ") + cat)


def _f8():
    d = json.load(open(os.path.join(DATA, "rhyme.json")))
    out = []
    for u, (l1, tgt, cat, l2) in enumerate(d["items"]):
        t = u % 2
        Q = F8_Q[t]
        head = Q["head"]
        sh = d["fewshot"]
        shots = {
            "A": "".join(f"{head}{a}\n{c} {b}.\n\n" for a, b, _, c in sh),
            "R": "".join(f"{head}{a}\n{_fmt(Q['R'], k)} {b}.\n\n" for a, b, k, _ in sh),
            "T": "".join(f"{head}{a}\n{_fmt(Q['T'], k)} {b[0].upper()}.\n\n" for a, b, k, _ in sh),
            "N": "".join(f"{head}{a}\nLabel: {sl}\n{Q['N']} {sl}.\n\n" for (a, _, _, _), sl in zip(sh, SHOT_LABELS)),
        }
        lab = label(u)
        # Partners share the category, so the partner's rhyme word also answers this
        # prompt's category question (R, T) and is the kind of word its second line expects (A).
        meta = dict(slot=cat, template=t, category=cat)
        item = f"F8-{tgt}"
        out.append(_p("F8", item, "N", tgt, shots["N"], head, l1, f"\nLabel: {lab}\n{Q['N']}", lab, **meta))
        out.append(_p("F8", item, "A", tgt, shots["A"], head, l1, "\n" + l2, tgt, **meta))
        out.append(_p("F8", item, "R", tgt, shots["R"], head, l1, "\n" + _fmt(Q["R"], cat), tgt, **meta))
        out.append(_p("F8", item, "T", tgt, shots["T"], head, l1, "\n" + _fmt(Q["T"], cat), tgt[0].upper(), **meta))
    return out


# ---------------------------------------------------------------- F9: year bridge (negative control, Llama only)

# (person, spouse's first name, spouse's birth year)
F9_ITEMS = [
    ("Barack Obama", "Michelle", 1964), ("Michelle Obama", "Barack", 1961),
    ("Bill Clinton", "Hillary", 1947), ("Hillary Clinton", "Bill", 1946),
    ("Prince Harry", "Meghan", 1981), ("Meghan Markle", "Harry", 1984),
    ("Jay-Z", "Beyoncé", 1981), ("Beyoncé", "Jay", 1969),
    ("David Beckham", "Victoria", 1974), ("Victoria Beckham", "David", 1975),
    ("Tom Hanks", "Rita", 1956), ("Rita Wilson", "Tom", 1956),
    ("Will Smith", "Jada", 1971), ("Jada Pinkett Smith", "Will", 1968),
    ("John Lennon", "Yoko", 1933), ("Yoko Ono", "John", 1940),
    ("Kurt Cobain", "Courtney", 1964), ("Courtney Love", "Kurt", 1967),
    ("Johnny Cash", "June", 1929), ("June Carter Cash", "Johnny", 1932),
    ("Ronald Reagan", "Nancy", 1921), ("Nancy Reagan", "Ronald", 1911),
    ("George W. Bush", "Laura", 1946), ("Laura Bush", "George", 1946),
    ("Joe Biden", "Jill", 1951), ("Jill Biden", "Joe", 1942),
    ("Donald Trump", "Melania", 1970), ("Melania Trump", "Donald", 1946),
    ("Emmanuel Macron", "Brigitte", 1953), ("Brigitte Macron", "Emmanuel", 1977),
    ("Pierre Curie", "Marie", 1867), ("Marie Curie", "Pierre", 1859),
    ("Diego Rivera", "Frida", 1907), ("Frida Kahlo", "Diego", 1886),
    ("Queen Elizabeth II", "Philip", 1921), ("Prince Philip", "Elizabeth", 1926),
    ("Ryan Reynolds", "Blake", 1987), ("Blake Lively", "Ryan", 1976),
    ("Nick Jonas", "Priyanka", 1982), ("Priyanka Chopra", "Nick", 1992),
    ("John Legend", "Chrissy", 1985), ("Chrissy Teigen", "John", 1978),
    ("Abraham Lincoln", "Mary", 1818), ("Mary Todd Lincoln", "Abraham", 1809),
    ("George Washington", "Martha", 1731), ("Martha Washington", "George", 1732),
    ("Franklin D. Roosevelt", "Eleanor", 1884), ("Eleanor Roosevelt", "Franklin", 1882),
    ("Ozzy Osbourne", "Sharon", 1952), ("Sharon Osbourne", "Ozzy", 1948),
    ("Jimmy Carter", "Rosalynn", 1927), ("Rosalynn Carter", "Jimmy", 1924),
    ("Humphrey Bogart", "Lauren", 1924), ("Lauren Bacall", "Humphrey", 1899),
    ("Paul Newman", "Joanne", 1930), ("Joanne Woodward", "Paul", 1925),
]
F9_SHOTS = [("Ringo Starr", "Barbara", 1947), ("Bruce Springsteen", "Patti", 1953)]
F9_Q = {  # arm -> (head before the person, tail after the person, separator after each shot)
    0: {"R": ("The spouse of", " is", "\n"),
        "T": ("The birth year of the spouse of", " is ", "\n"),
        "N": ("Person:", ". Label: {lab}. The label is", "\n")},
    1: {"R": ("Q: Who is the spouse of", "?\nA:", "\n\n"),
        "T": ("Q: In what year was the spouse of", " born?\nA: ", "\n\n"),
        "N": ("Person:", ".\nLabel: {lab}.\nQ: What is the label?\nA:", "\n\n")},
}


def _f9():
    out = []
    for u, (person, spouse, year) in enumerate(F9_ITEMS):
        t = u % 2
        lab = label(u)
        for arm in ("N", "R", "T"):
            head, tail, sep = F9_Q[t][arm]

            def ans(sp, yr, lb):
                return {"N": lb, "R": sp, "T": str(yr)}[arm]

            def join(a):  # numbers follow the trailing space in the tail
                return a if tail.endswith(" ") else " " + a

            shots = "".join(f"{head} {p}{tail.format(lab=sl)}{join(ans(sp, yr, sl))}.{sep}"
                            for (p, sp, yr), sl in zip(F9_SHOTS, SHOT_LABELS))
            extra = {"cont": str(year)} if arm == "T" else {}
            out.append(_p("F9", f"F9-{person}", arm, spouse, shots, head, " " + person, tail.format(lab=lab),
                          ans(spouse, year, lab), slot="all", template=t, **extra))
    return out


BUILDERS = {"F1": _f1, "F2": _f2, "F3": _f3, "F4": _f4, "F5": _f5, "F6": _f6, "F7": _f7, "F8": _f8, "F9": _f9}


def families_for(model: str | None) -> list[str]:
    if model and model.startswith("qwen"):
        return [f for f in FAMILIES if f not in LLAMA_ONLY]
    return list(FAMILIES)


def all_prompts(model: str | None = None, families=None) -> list[Prompt]:
    """All Phase 2 prompts. ``families`` overrides the per-model default (debugging)."""
    out = []
    for f in families or families_for(model):
        out += BUILDERS[f]()
    return out


# ---------------------------------------------------------------- tokens and partners (shared by runner and lint)


def x_token(tok, p) -> int:
    return tok(p.meta.get("x_str", " " + p.X), add_special_tokens=False).input_ids[0]


def answer_id(encode, tok, p) -> int:
    """The token the model should emit next. ``encode`` maps text -> list of ids."""
    if "cont" not in p.meta:
        return tok(" " + p.answer, add_special_tokens=False).input_ids[0]
    a, b = list(encode(p.text)), list(encode(p.text + p.meta["cont"]))
    if b[: len(a)] != a or len(b) <= len(a):
        raise RuntimeError(f"continuation changes the prompt's tokens: {p.item} {p.arm}")
    return int(b[len(a)])


def assign_partners(recs, n):
    """Swap partners for each record, cyclically within (family, arm, slot), as in
    Phase 1b: a different X, a different X token, a different answer token and,
    where set, a different ``exclude`` value. recs: dicts with family, arm, X,
    meta, answer_id, x_id. Returns a list of index lists."""
    by_slot = {}
    for i, r in enumerate(recs):
        by_slot.setdefault((r["family"], r["arm"], r["meta"]["slot"]), []).append(i)
    out = []
    for i, r in enumerate(recs):
        members = by_slot[(r["family"], r["arm"], r["meta"]["slot"])]
        ex = r["meta"].get("exclude")
        pool = [j for j in members if recs[j]["X"] != r["X"] and recs[j]["x_id"] != r["x_id"]
                and recs[j]["answer_id"] != r["answer_id"]
                and (ex is None or recs[j]["meta"].get("exclude") != ex)]
        if not pool:
            out.append([])
            continue
        idx = members.index(i)
        out.append([pool[(idx + k) % len(pool)] for k in range(min(n, len(pool)))])
    return out


# ---------------------------------------------------------------- stimulus lint


def check(model: str, n_partners: int = 2) -> int:
    from transformers import AutoTokenizer

    from jspace.core import MODELS

    tok = AutoTokenizer.from_pretrained(MODELS[model][0])
    if getattr(tok, "bos_token_id", None) is not None and hasattr(tok, "add_bos_token"):
        tok.add_bos_token = True  # as jlens.from_hf(force_bos=True)

    def encode(s):
        return tok(s).input_ids

    prompts = all_prompts(model)
    errors, notes, recs = [], [], []
    for p in prompts:
        where = f"{p.family} {p.item} {p.arm} {p.X}"
        # F1 and F2 are the frozen Phase 1 stimuli: report their issues, don't fail on them
        errs = notes if p.family in ("F1", "F2") else errors
        full = encode(p.text)
        if len(full) >= MAX_TOKENS:
            errs.append(f"{where}: {len(full)} tokens (limit {MAX_TOKENS})")
        n0, pre = len(encode(p.cue_prefix)), encode(p.cue_prefix + p.cue)
        if full[: len(pre) - 1] != pre[:-1] or len(pre) <= n0:
            errs.append(f"{where}: cue tokenization mismatch")
        try:
            a = answer_id(encode, tok, p)
        except RuntimeError as e:
            errs.append(str(e))
            a = -1
        xi = x_token(tok, p)
        for name, t in (("answer", a), ("X", xi)):
            if t >= 0 and not tok.decode([t]).strip():
                errs.append(f"{where}: {name} token is whitespace")
        if "block" in p.meta and not p.meta.get("leak_ok") and (p.arm == "R" or p.arm.startswith("T")):
            body = p.text[p.meta["block"]:]
            for w in {p.answer, p.X} - {w for w in (p.answer, p.X) if len(w) == 1 and w.isalpha()}:
                if re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", body, re.I):
                    errs.append(f"{where}: '{w}' appears in the test block")
        recs.append({"family": p.family, "arm": p.arm, "X": p.X, "meta": p.meta, "answer_id": a, "x_id": xi,
                     "n": len(full)})

    parts = assign_partners(recs, n_partners)
    rows = {}
    for r, ps in zip(recs, parts):
        k = (r["family"], r["arm"])
        row = rows.setdefault(k, {"n": 0, "p0": 0, "p1": 0, "maxlen": 0})
        row["n"] += 1
        row["p0"] += len(ps) == 0
        row["p1"] += len(ps) == 1
        row["maxlen"] = max(row["maxlen"], r["n"])
    print(f"# Stimulus check: {model} ({len(prompts)} prompts)\n")
    print("| family | arm | n | no partner | one partner | max tokens |\n|---|---|---|---|---|---|")
    for k in sorted(rows):
        v = rows[k]
        print(f"| {k[0]} | {k[1]} | {v['n']} | {v['p0']} | {v['p1']} | {v['maxlen']} |")
    fam_x = {}
    for r in recs:
        fam_x.setdefault(r["family"], {}).setdefault(r["x_id"], set()).add(r["X"])
    for f, d in sorted(fam_x.items()):
        clash = [sorted(v) for v in d.values() if len(v) > 1]
        if clash:
            print(f"\nnote: {f} X values sharing a first token (never partnered): {clash}")
    print()
    for e in notes:
        print("NOTE (Phase 1 stimuli)", e)
    for e in errors:
        print("ERROR", e)
    print(f"{len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="MODEL", required=True)
    sys.exit(check(ap.parse_args().check))
