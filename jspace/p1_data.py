"""Phase 1 pilot stimuli. See docs/phase1_preregistration.md.

Each Prompt has: family, item (base item id), arm, X (intermediate concept
word), text, answer (the correct next word), cue_prefix/cue (the text right
before the cue and the cue itself, to locate cue token positions), and
alt (a parallel prompt for the same arm with a different X, used as the swap
partner / counterfactual source).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
FLORES = os.path.join(HERE, "..", "data", "p1", "flores_subset.json")


@dataclass
class Prompt:
    family: str
    item: str
    arm: str
    X: str
    text: str
    answer: str
    cue_prefix: str
    cue: str
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- F1
F1_LANGS = ["Spanish", "French", "German", "Italian", "Portuguese", "Dutch", "Polish", "Swedish"]
ENDONYM = {
    "English": "English", "Finnish": "Suomi",
    "Spanish": "Español", "French": "Français", "German": "Deutsch", "Italian": "Italiano",
    "Portuguese": "Português", "Dutch": "Nederlands", "Polish": "Polski", "Swedish": "Svenska",
}
F1_ARMS = ["N", "A", "R", "T"]


def _f1_prompts():
    d = json.load(open(FLORES))
    fs = [str(i) for i in d["fewshot_indices"]]
    S = d["sentences"]
    shots = [("English", S["English"][fs[0]].strip()), ("Finnish", S["Finnish"][fs[1]].strip())]

    def block(lang, passage, arm, final=True):
        if arm == "N":
            q, a = "The first word of the passage above is", passage.split()[0]
        elif arm == "R":
            q, a = "The language of the passage above is", lang
        elif arm == "T":
            q, a = "The name of this language, written in that language itself, is", ENDONYM[lang]
        else:
            raise ValueError(arm)
        return f"Passage: {passage}\n{q}" + ("" if final else f" {a}.\n\n"), a

    out = []
    for idx in [str(i) for i in d["test_indices"]]:
        for lang in F1_LANGS:
            sent = S[lang][idx].strip()
            for arm in F1_ARMS:
                if arm == "A":
                    words = sent.split()
                    k = max(4, int(0.6 * len(words)))
                    passage, answer = " ".join(words[:k]), words[k]
                    prefix = "".join(f"Passage: {p}\n\n" for _, p in shots)
                    text = prefix + f"Passage: {passage}"
                    cue_prefix = prefix + "Passage:"
                    cue = " " + passage
                else:
                    prefix = "".join(block(l, p, arm, final=False)[0] for l, p in shots)
                    last, answer = block(lang, sent, arm)
                    text = prefix + last
                    cue_prefix = prefix + "Passage:"
                    cue = " " + sent
                out.append(Prompt("F1", f"F1-{idx}", arm, lang, text, answer.strip(".,;:"), cue_prefix, cue,
                                  {"sentence": idx}))
    return out


# ---------------------------------------------------------------- F2
F2_ITEMS = [
    ("Peru", "Lima", "Spanish"), ("Brazil", "Brasília", "Portuguese"), ("Germany", "Berlin", "German"),
    ("Italy", "Rome", "Italian"), ("China", "Beijing", "Chinese"), ("Russia", "Moscow", "Russian"),
    ("Greece", "Athens", "Greek"), ("Turkey", "Ankara", "Turkish"), ("Poland", "Warsaw", "Polish"),
    ("Netherlands", "Amsterdam", "Dutch"), ("Sweden", "Stockholm", "Swedish"), ("Norway", "Oslo", "Norwegian"),
    ("Finland", "Helsinki", "Finnish"), ("Hungary", "Budapest", "Hungarian"), ("Egypt", "Cairo", "Arabic"),
    ("Iran", "Tehran", "Persian"), ("Thailand", "Bangkok", "Thai"), ("Vietnam", "Hanoi", "Vietnamese"),
    ("Korea", "Seoul", "Korean"), ("Indonesia", "Jakarta", "Indonesian"), ("Israel", "Jerusalem", "Hebrew"),
    ("Spain", "Madrid", "Spanish"), ("Portugal", "Lisbon", "Portuguese"), ("Denmark", "Copenhagen", "Danish"),
    ("Ukraine", "Kyiv", "Ukrainian"), ("Romania", "Bucharest", "Romanian"), ("Czechia", "Prague", "Czech"),
    ("Austria", "Vienna", "German"), ("Argentina", "Buenos Aires", "Spanish"), ("Chile", "Santiago", "Spanish"),
    ("Colombia", "Bogotá", "Spanish"), ("Cuba", "Havana", "Spanish"), ("Venezuela", "Caracas", "Spanish"),
    ("Iceland", "Reykjavik", "Icelandic"), ("Croatia", "Zagreb", "Croatian"), ("Serbia", "Belgrade", "Serbian"),
    ("Bulgaria", "Sofia", "Bulgarian"), ("Slovakia", "Bratislava", "Slovak"), ("Lithuania", "Vilnius", "Lithuanian"),
    ("Latvia", "Riga", "Latvian"), ("Estonia", "Tallinn", "Estonian"), ("Albania", "Tirana", "Albanian"),
    ("Armenia", "Yerevan", "Armenian"), ("Georgia", "Tbilisi", "Georgian"), ("Mongolia", "Ulaanbaatar", "Mongolian"),
    ("Pakistan", "Islamabad", "Urdu"), ("Bangladesh", "Dhaka", "Bengali"), ("Nepal", "Kathmandu", "Nepali"),
    ("Philippines", "Manila", "Filipino"), ("Malaysia", "Kuala Lumpur", "Malay"), ("Ethiopia", "Addis Ababa", "Amharic"),
    ("Saudi Arabia", "Riyadh", "Arabic"), ("Iraq", "Baghdad", "Arabic"), ("Cambodia", "Phnom Penh", "Khmer"),
    ("Laos", "Vientiane", "Lao"),
]
F2_ARMS = ["N", "R", "T_latent", "T_instr", "T_letter"]
F2_SHOTS = [("France", "Paris", "French"), ("Japan", "Tokyo", "Japanese")]


def _f2_line(arm, country, capital, lang):
    """(text before the capital, text after the capital up to the answer, answer)."""
    if arm == "N":
        return "Word:", " ->", capital
    if arm == "R":
        return "", " is the capital of", country
    if arm == "T_latent":
        return "The official language of the country whose capital is", " is", lang
    if arm == "T_instr":
        return "Take the country whose capital is", ". Its official language is", lang
    if arm == "T_letter":
        return "The first letter of the name of the country whose capital is", " is", country[0]
    raise ValueError(arm)


def _f2_prompts():
    out = []
    for country, capital, lang in F2_ITEMS:
        for arm in F2_ARMS:
            prefix = ""
            for c, cap, l in F2_SHOTS:
                pre, post, a = _f2_line(arm, c, cap, l)
                prefix += f"{pre} {cap}{post} {a}.\n".lstrip() if pre == "" else f"{pre} {cap}{post} {a}.\n"
            pre, post, ans = _f2_line(arm, country, capital, lang)
            if pre == "":
                cue_prefix, cue = prefix, capital
                text = prefix + capital + post
            else:
                cue_prefix, cue = prefix + pre, " " + capital
                text = cue_prefix + cue + post
            out.append(Prompt("F2", f"F2-{country}", arm, country, text, ans, cue_prefix, cue,
                              {"capital": capital, "lang": lang}))
    return out


# ---------------------------------------------------------------- neutral prompts (false-positive base rates)
NEUTRAL = [
    "The meeting was moved to Thursday because several people were travelling.",
    "She poured the coffee, opened the window and sat down to read the letter.",
    "Our team spent most of the afternoon fixing a bug in the billing system.",
    "The recipe calls for two cups of flour, a pinch of salt and some butter.",
    "After the storm passed, the children ran outside to look at the puddles.",
    "He forgot his umbrella at the station and had to walk home in the rain.",
    "The museum is closed on Mondays, but the garden stays open all week.",
    "A small dog barked at the delivery van until it drove away.",
    "The report summarises the survey results and recommends three changes.",
    "They planted tomatoes, beans and peppers along the south side of the house.",
    "The train was late again, so I listened to a podcast about astronomy.",
    "Please remember to bring your own water bottle to the workshop.",
    "The novel follows a young engineer who moves to a quiet coastal town.",
    "Prices for fresh fruit usually fall at the end of the summer.",
    "The printer on the second floor has been out of paper since yesterday.",
    "We watched the sunset from the hill and then walked back for dinner.",
    "The software update adds a dark mode and fixes several small issues.",
    "My neighbour plays the piano every evening for about an hour.",
    "The library offers free classes on photography and basic coding.",
    "It took them three attempts to assemble the bookshelf correctly.",
]


def all_prompts():
    return _f1_prompts() + _f2_prompts()
