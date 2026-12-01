"""Balanced geography practice on the P1b capital-to-country inventory."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import chain, repeat
from random import Random

from jsr.tasks import Item

RULES = ("language", "first_letter")
SCREEN_RULES = (*RULES, "last_letter")
TRAIN_TEMPLATES = (0, 1)
TEST_TEMPLATE = 2
STUDY_TEST_TEMPLATES = (2, 3)
SHOTS = (("France", "Paris", "French"), ("Japan", "Tokyo", "Japanese"))
# P1b's F2 inventory, at 46261a3:jspace/p1_data.py.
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

# Common English country and capital names, with a canonical national language.
# The confirmatory design explicitly filters this inventory before sampling.
ADDITIONAL_ITEMS = [
    ("Angola", "Luanda", "Portuguese"), ("Australia", "Canberra", "English"),
    ("Azerbaijan", "Baku", "Azerbaijani"), ("Bahrain", "Manama", "Arabic"),
    ("Belize", "Belmopan", "English"), ("Bhutan", "Thimphu", "Dzongkha"),
    ("Botswana", "Gaborone", "English"), ("Brunei", "Bandar Seri Begawan", "Malay"),
    ("Dominica", "Roseau", "English"), ("Ecuador", "Quito", "Spanish"),
    ("Fiji", "Suva", "English"), ("Gabon", "Libreville", "French"),
    ("Ghana", "Accra", "English"), ("Grenada", "St. George's", "English"),
    ("Guatemala", "Guatemala City", "Spanish"), ("Guinea", "Conakry", "French"),
    ("Guyana", "Georgetown", "English"), ("Honduras", "Tegucigalpa", "Spanish"),
    ("Jamaica", "Kingston", "English"), ("Jordan", "Amman", "Arabic"),
    ("Kuwait", "Kuwait City", "Arabic"), ("Lebanon", "Beirut", "Arabic"),
    ("Liberia", "Monrovia", "English"), ("Libya", "Tripoli", "Arabic"),
    ("Malawi", "Lilongwe", "English"), ("Mauritania", "Nouakchott", "Arabic"),
    ("Micronesia", "Palikir", "English"), ("Monaco", "Monaco", "French"),
    ("Mozambique", "Maputo", "Portuguese"), ("Namibia", "Windhoek", "English"),
    ("Nicaragua", "Managua", "Spanish"), ("Nigeria", "Abuja", "English"),
    ("Oman", "Muscat", "Arabic"), ("Panama", "Panama City", "Spanish"),
    ("Qatar", "Doha", "Arabic"), ("Senegal", "Dakar", "French"),
    ("Slovenia", "Ljubljana", "Slovenian"), ("Somalia", "Mogadishu", "Somali"),
    ("Suriname", "Paramaribo", "Dutch"), ("Syria", "Damascus", "Arabic"),
    ("Tajikistan", "Dushanbe", "Tajik"), ("Togo", "Lomé", "French"),
    ("Tonga", "Nukuʻalofa", "Tongan"), ("Tunisia", "Tunis", "Arabic"),
    ("Turkmenistan", "Ashgabat", "Turkmen"), ("Tuvalu", "Funafuti", "English"),
    ("Uruguay", "Montevideo", "Spanish"), ("Uzbekistan", "Tashkent", "Uzbek"),
    ("Yemen", "Sana'a", "Arabic"), ("Zambia", "Lusaka", "English"),
    ("Algeria", "Algiers", "Arabic"), ("Andorra", "Andorra la Vella", "Catalan"),
    ("Bahamas", "Nassau", "English"), ("Barbados", "Bridgetown", "English"),
    ("Belarus", "Minsk", "Belarusian"), ("Benin", "Porto-Novo", "French"),
    ("Djibouti", "Djibouti City", "French"), ("Gambia", "Banjul", "English"),
    ("Haiti", "Port-au-Prince", "French"), ("Kiribati", "South Tarawa", "English"),
    ("Liechtenstein", "Vaduz", "German"), ("Maldives", "Malé", "Dhivehi"),
    ("Morocco", "Rabat", "Arabic"), ("Palau", "Ngerulmud", "English"),
    ("Samoa", "Apia", "Samoan"), ("Singapore", "Singapore", "English"),
    ("Sudan", "Khartoum", "Arabic"), ("Vanuatu", "Port Vila", "French"),
    ("Zimbabwe", "Harare", "English"),
    ("Cyprus", "Nicosia", "Greek"), ("Ireland", "Dublin", "English"),
    ("Kenya", "Nairobi", "Swahili"), ("Madagascar", "Antananarivo", "French"),
    ("Malta", "Valletta", "English"), ("Tanzania", "Dodoma", "Swahili"),
]
# Exclude ambiguous country names or cue cities, and unstable or underspecified labels.
STUDY_EXCLUSIONS = {"Australia", "Bhutan", "Ethiopia", "Indonesia", "Israel", "Korea",
                    "Micronesia", "Monaco", "Singapore", "Syria", "Yemen"}


@dataclass(frozen=True)
class GeoProblem:
    country: str
    capital: str
    language: str
    rule: str
    continent: str | None = None

    @property
    def answer(self):
        if self.rule == "language":
            return self.language
        if self.rule == "continent":
            if self.continent is None:
                raise ValueError(f"Missing UN geographic region for {self.country}")
            return self.continent
        return (self.country[0] if self.rule == "first_letter" else self.country[-1]).upper()


def _parts(rule, template):
    if rule == "language":
        return (
            ("The official language of the country whose capital is ", " is"),
            ("Take the country whose capital is ", ". Its official language is"),
            ("Identify the country with capital ", ". The official language of that country is"),
            ("Use this capital city to locate its country: ", ". Give one official language of the country:"),
        )[template]
    if rule == "continent":
        return (
            ("The UN geographic region of the country whose capital is ", " is"),
            ("Take the country whose capital is ", ". Its UN geographic region is"),
            ("Identify the country with capital ", ". The UN geographic region of that country is"),
            ("Use this capital city to locate its country: ", ". Give its UN geographic region:"),
        )[template]
    which = "first" if rule == "first_letter" else "last"
    return (
        (f"The {which} letter of the name of the country whose capital is ", " is"),
        ("Take the country whose capital is ", f". The {which} letter of its name is"),
        ("Identify the country with capital ", f". The {which} letter in that country's name is"),
        ("Use this capital city to locate its country: ", f". Give the {which} letter of the country name:"),
    )[template]


def geography_item(problem: GeoProblem, template: int) -> Item:
    left, right = _parts(problem.rule, template)
    if problem.rule == "continent":
        prefix = "Use one label: Africa, Americas, Asia, Europe. Use Americas for North and South America.\n"
        examples = (*SHOTS, ("Canada", "Ottawa", "English"))
        answers = ("Europe", "Asia", "Americas")
    else:
        prefix = ""
        examples = SHOTS
        answers = tuple(GeoProblem(country, capital, lang, problem.rule).answer
                        for country, capital, lang in SHOTS)
    prefix += "".join(f"{left}{capital}{right} {answer}.\n"
                      for (_, capital, _), answer in zip(examples, answers, strict=True))
    cue_start = len(prefix) + len(left) - 1  # include the capital's leading space
    cue_stop = len(prefix) + len(left) + len(problem.capital)
    meta = {"cue": [cue_start, cue_stop], "problem": asdict(problem)}
    return Item("p3_geography", "transform", problem.country, problem.rule, template, "",
                prefix + left + problem.capital + right, " " + problem.answer, " " + problem.country, meta)


def copy_item(item):
    lead = ("Copy the word", "Repeat this text exactly")[item.template]
    prefix = f"{lead}: Circle. Answer: Circle.\n{lead}: Garden. Answer: Garden.\n"
    target = item.answer.strip()
    return Item("p3_geography_copy", "transform", item.entity, item.rule, item.template, "",
                f"{prefix}{lead}: {target}. Answer:", item.answer, "")


def geography_foils(problems, seed):
    """Pick two alternate countries with distinct answers for the same operation."""
    rng = Random(seed)
    result = []
    for p in problems:
        pool = [j for j, other in enumerate(problems) if other.rule == p.rule
                and other.country != p.country and other.answer != p.answer]
        rng.shuffle(pool)
        # Prefer two different foil answers when possible.
        if len(pool) < 2:
            raise ValueError(f"Need two distinct country foils for {p}")
        second = next((j for j in pool[1:] if problems[j].answer != problems[pool[0]].answer), pool[1])
        result.append((pool[0], second))
    return result


def validate_item(tok, item):
    """Check the exact answer IDs used for both cross-entropy and experiments."""
    prompt = tok(item.prefix, add_special_tokens=True).input_ids
    answer = tok(item.answer, add_special_tokens=False).input_ids
    if len(answer) != 1 or tok(item.prefix + item.answer, add_special_tokens=True).input_ids != prompt + answer:
        raise ValueError(f"Unsupported answer token boundary: {item.prefix[-100:]}{item.answer}")
    if item.intermediate and len(tok(item.intermediate, add_special_tokens=False).input_ids) != 1:
        raise ValueError(f"Intermediate is not one token: {item.intermediate!r}")


@dataclass(frozen=True)
class GeographyDesign:
    fixed: list[GeoProblem]
    varied: list[GeoProblem]
    evaluation: dict[str, list[GeoProblem]]
    test_templates: tuple[int, ...] = (TEST_TEMPLATE,)

    @classmethod
    def from_manifest(cls, data):
        return cls([GeoProblem(**p) for p in data["fixed"]], [GeoProblem(**p) for p in data["varied"]],
                   {name: [GeoProblem(**p) for p in ps] for name, ps in data["evaluation"].items()},
                   tuple(data.get("test_templates", (data.get("test_template", TEST_TEMPLATE),))))

    def manifest(self):
        return {**asdict(self), "train_templates": TRAIN_TEMPLATES, "test_template": TEST_TEMPLATE,
                "shots": SHOTS}

    def training_stream(self, condition, seed):
        if condition == "control":
            fixed = self.training_stream("fixed", seed)
            varied = self.training_stream("resampled", seed)
            while True:
                yield copy_item(next(fixed))
                yield copy_item(next(varied))
        if condition not in {"fixed", "resampled"}:
            raise ValueError(f"Unknown training condition: {condition}")
        pool = self.fixed if condition == "fixed" else self.varied
        per_country = max(Counter(p.country for p in self.varied).values())
        # Match country exposure when some varied-stream countries have a reserved rule.
        by_country = {p.country: [] for p in self.fixed}
        for p in pool:
            by_country[p.country].append(p)
        items = [geography_item(p, t) for ps in by_country.values() for t in TRAIN_TEMPLATES
                 for p in chain.from_iterable(repeat(p, per_country // len(ps)) for p in ps)]
        rng = Random(seed)
        while True:
            rng.shuffle(items)
            yield from items


def make_geography_design(tok, seed, *, include_last=False):
    def one(value):
        return len(tok(" " + value, add_special_tokens=False).input_ids) == 1

    eligible = [triple for triple in F2_ITEMS if one(triple[0]) and one(triple[2])]
    if len(eligible) < 42:
        raise ValueError("Expected at least 42 single-token countries and languages")
    Random(seed).shuffle(eligible)
    rules = SCREEN_RULES if include_last else RULES
    fixed, varied, reserved, practiced, anchors = [], [], [], [], []
    for i, triple in enumerate(eligible[:24]):
        repeated, other = rules[i % len(rules)], rules[(i + 1) % len(rules)]
        base = GeoProblem(*triple, repeated)
        fixed.append(base)
        if include_last:
            reserved.append(GeoProblem(*triple, other))
            varied.extend(GeoProblem(*triple, rule) for rule in rules if rule != other)
            practiced.append(base)
        elif i < 16:
            varied.extend(GeoProblem(*triple, rule) for rule in rules)
            practiced.append(base)
        else:
            varied.append(base)
            anchors.append(base)
            reserved.append(GeoProblem(*triple, other))
    evaluation = {"practiced": practiced, "held_operation": reserved,
                  "new_country": [GeoProblem(*triple, rule) for triple in eligible[33:] for rule in rules],
                  "development": [GeoProblem(*triple, rule) for triple in eligible[24:33] for rule in rules]}
    if anchors:
        evaluation["matched_exposure"] = anchors
    for problems in evaluation.values():
        geography_foils(problems, seed)
    for problem in set(varied).union(*evaluation.values()):
        for template in (*TRAIN_TEMPLATES, TEST_TEMPLATE):
            item = geography_item(problem, template)
            validate_item(tok, item)
            if template in TRAIN_TEMPLATES:
                validate_item(tok, copy_item(item))
    return GeographyDesign(fixed, varied, evaluation)


def make_study_design(tok, seed, *, flip=False):
    """Assign the cohort and both counterbalanced schedules before viewing outcomes."""
    rng = Random(seed)
    eligible = []
    for country, capital, language in (*F2_ITEMS, *ADDITIONAL_ITEMS):
        if country in STUDY_EXCLUSIONS:
            continue
        triple = (country, capital, language)
        try:
            for rule in RULES:
                for template in (*TRAIN_TEMPLATES, *STUDY_TEST_TEMPLATES):
                    item = geography_item(GeoProblem(*triple, rule), template)
                    validate_item(tok, item)
                    if template in TRAIN_TEMPLATES:
                        validate_item(tok, copy_item(item))
        except ValueError:
            continue
        eligible.append(triple)
    if len(eligible) < 72:
        raise ValueError(f"Need 72 eligible geography items, found {len(eligible)}")
    rng.shuffle(eligible)
    train, dev, new = eligible[:48], eligible[48:60], eligible[60:72]
    fixed, varied = [], []
    evaluation = {name: [] for name in ("practiced", "held_operation", "matched_exposure")}
    for i, triple in enumerate(train):
        practiced_index = (i + flip) % 2
        base = GeoProblem(*triple, RULES[practiced_index])
        other = GeoProblem(*triple, RULES[1 - practiced_index])
        fixed.append(base)
        varied.append(base)
        if i < 32:
            varied.append(other)
            evaluation["practiced"].append(base)
        else:
            evaluation["matched_exposure"].append(base)
            evaluation["held_operation"].append(other)
    for name, triples in (("development", dev), ("new_country", new)):
        evaluation[name] = [GeoProblem(*triple, rule) for triple in triples for rule in RULES]
    for problems in evaluation.values():
        geography_foils(problems, seed)
    return GeographyDesign(fixed, varied, evaluation, STUDY_TEST_TEMPLATES)
