"""Balanced P3 arithmetic exposures and strictly separated evaluation sets."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations_with_replacement
from random import Random

from jsr.tasks import Item

MULTIPLIERS = tuple(range(2, 8))
TRAIN_TEMPLATES = (0, 1)
TEST_TEMPLATE = 2
SHOTS = ((5, 2, 3), (6, 3, 2))


@dataclass(frozen=True)
class Problem:
    a: int
    b: int
    multiplier: int

    @property
    def operands(self):
        return (self.a, self.b)

    @property
    def total(self):
        return self.a + self.b

    @property
    def answer(self):
        return self.total * self.multiplier


def render(a, b, c, template):
    cue = f"{a} + {b}"
    return (
        f"({cue}) * {c} = ",
        f"What is ({cue}) * {c}? Answer: ",
        f"Calculate ({cue}) * {c}. Result: ",
    )[template]


def arithmetic_item(problem: Problem, template: int) -> Item:
    a, b, c = problem.a, problem.b, problem.multiplier
    prefix = "".join(render(x, y, z, template) + f"{(x + y) * z}.\n" for x, y, z in SHOTS)
    query = render(a, b, c, template)
    cue = f"{a} + {b}"
    start = len(prefix) + query.index(cue)
    return Item("p3_arithmetic", "transform", f"{a}+{b}", f"times{c}", template,
                "", prefix + query, str(problem.answer), str(problem.total),
                {"cue": [start, start + len(cue)], "problem": asdict(problem)})


def control_item(item: Item) -> Item:
    prompts = (
        "Number: {n}. Copy that number exactly. Answer: ",
        "Given the number {n}, write that number. Answer: ",
    )
    pattern = prompts[item.template]
    prefix = "".join(pattern.format(n=(a + b) * c) + f"{(a + b) * c}.\n" for a, b, c in SHOTS)
    return Item("p3_number_copy", "transform", item.entity, item.rule, item.template,
                "", prefix + pattern.format(n=item.answer), item.answer, "")


@dataclass(frozen=True)
class ArithmeticDesign:
    fixed: list[Problem]
    varied: list[Problem]
    evaluation: dict[str, list[Problem]]

    def manifest(self):
        return {**asdict(self), "train_templates": TRAIN_TEMPLATES, "test_template": TEST_TEMPLATE,
                "shots": SHOTS}

    def training_stream(self, condition: str, seed: int):
        if condition == "control":
            fixed = self.training_stream("fixed", seed)
            varied = self.training_stream("resampled", seed)
            while True:
                yield control_item(next(fixed))
                yield control_item(next(varied))
        if condition not in {"fixed", "resampled"}:
            raise ValueError(f"Unknown training condition: {condition}")
        pool = self.fixed if condition == "fixed" else self.varied
        items = [arithmetic_item(p, t) for p in pool for t in TRAIN_TEMPLATES]
        rng = Random(seed)
        while True:
            rng.shuffle(items)
            yield from items


def make_design(seed: int) -> ArithmeticDesign:
    rng = Random(seed)
    sums = list(range(12, 48))
    rng.shuffle(sums)
    by_sum = {s: [] for s in range(12, 64)}
    for a, b in combinations_with_replacement(range(2, 41), 2):
        if a + b in by_sum:
            by_sum[a + b].append((a, b))
    for pairs in by_sum.values():
        rng.shuffle(pairs)

    fixed, varied, held, novel_pairs = [], [], [], []
    for i, total in enumerate(sums):
        a, b = by_sum[total][0]
        repeated = MULTIPLIERS[i % 6]
        withheld = MULTIPLIERS[(i + 1) % 6]
        fixed.append(Problem(a, b, repeated))
        held.append(Problem(a, b, withheld))
        varied.extend(Problem(a, b, c) for c in MULTIPLIERS if c != withheld)
        novel_pairs.append(Problem(*by_sum[total][1], repeated))
    unseen = [Problem(*by_sum[s][0], c) for s in range(56, 64) for c in MULTIPLIERS]
    development = [Problem(*by_sum[s][0], c) for s in range(48, 56) for c in MULTIPLIERS]
    return ArithmeticDesign(fixed, varied, {"practiced": fixed, "held_multiplier": held,
                                            "new_pair": novel_pairs, "new_sum": unseen,
                                            "development": development})


def foil_assignments(problems: list[Problem], seed: int) -> list[tuple[int, int]]:
    """Two reciprocal partners with the same multiplier. Bootstrap by operand pair."""
    rng = Random(seed)
    partners = [None] * len(problems)
    for c in MULTIPLIERS:
        indices = [i for i, p in enumerate(problems) if p.multiplier == c]
        if not indices:
            continue
        if len(indices) < 3 or len({problems[i].total for i in indices}) != len(indices):
            raise ValueError(f"Multiplier {c} needs at least three distinct sums")
        rng.shuffle(indices)
        for k, i in enumerate(indices):
            partners[i] = (indices[(k - 1) % len(indices)], indices[(k + 1) % len(indices)])
    if any(p is None for p in partners):
        raise ValueError("Problem multiplier is outside the design")
    return partners
