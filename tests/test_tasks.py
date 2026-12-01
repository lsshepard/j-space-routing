from itertools import islice

import pytest

from jsr.tasks import ARMS, FAMILIES, get_family, make_split, training_stream


@pytest.mark.parametrize("name", list(FAMILIES))
def test_family_makes_items(name):
    fam = get_family(name)
    for arm in fam.arms():
        items = fam.items(arm, fam.entities[:3])
        assert items and all(it.arm == arm and it.answer for it in items)
        assert all(it.user or it.prefix for it in items)
    assert set(fam.arms()) <= set(ARMS)


def test_known_answers():
    cap = get_family("capital_letter")
    it = cap.make("transform", "France", "first_letter", 0)
    assert (it.answer, it.intermediate) == ("P", "Paris")
    assert cap.make("transform", "Norway", "last_letter", 1).answer == "O"
    ar = get_family("arithmetic")
    it = ar.make("transform", "3+4", "times2", 0)
    assert (it.answer, it.intermediate) == ("14", "7")
    assert ar.make("transform", "10+5", "minus9", 2).answer == "6"
    lang = get_family("passage_language")
    it = lang.make("transform", "German:0", "bread", 0)
    assert (it.answer, it.intermediate) == ("Brot", "German")
    sen = get_family("sentiment")
    assert sen.make("transform", "food|awful", "green_red", 0).answer == "red"


@pytest.mark.parametrize("name", ["capital_letter", "arithmetic", "passage_language", "sentiment"])
def test_split_and_streams(name):
    fam = get_family(name)
    split = make_split(fam, seed=0)
    assert not set(split.train_entities) & set(split.test_entities)
    fixed = {c for c in split.fixed}
    for it in islice(training_stream(split, "fixed", seed=0), 3 * len(fixed)):
        assert (it.entity, it.rule, it.template) in fixed
    seen = set()
    for it in islice(training_stream(split, "resampled", seed=0), 500):
        assert it.entity in split.train_entities
        seen.add(it.composition)
    assert len(seen) > min(50, len(fixed))  # resampled covers more than a tiny set
    assert all(it.entity in split.test_entities for it in split.novel_items())


def test_control_stream():
    split = make_split(get_family("capital_letter"), seed=0)
    ctrl = make_split(get_family("copy_upper"), seed=0)
    it = next(training_stream(split, "control", seed=0, control=ctrl))
    assert it.family == "copy_upper"
