"""Unit tests of the SpeciesNet night check's rules (birdbrain/night_names.py): reading its classes, one answer per
visit, what becomes of a visit, and the clock."""
import json
from datetime import datetime

import pytest

from birdbrain import config, night_names as nn

RACCOON = "id;mammalia;carnivora;procyonidae;procyon;lotor;northern raccoon"
SQUIRREL = "id;mammalia;rodentia;sciuridae;sciurus;carolinensis;eastern gray squirrel"
MAMMAL, BIRD, ANIMAL = "id;mammalia;;;;;mammal", "id;aves;;;;;bird", "id;;;;;;animal"
BLANK, HUMAN = "id;;;;;;blank", "id;mammalia;primates;hominidae;homo;sapiens;human"
NO_RESULT = "id;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result"


def seen(cls, score=0.9, conf=0.9):
    return {"class": cls, "score": score, "conf": conf}


@pytest.mark.parametrize("cls, visitor, species, name", [
    (RACCOON, "raccoon", None, "raccoon"),
    (SQUIRREL, "squirrel", "eastern gray squirrel", "eastern gray squirrel"),
    ("id;mammalia;rodentia;sciuridae;tamias;townsendii;townsend's chipmunk", "other", None, "townsend's chipmunk"),
    ("id;mammalia;didelphimorphia;didelphidae;didelphis;virginiana;virginia opossum", "possum", None, "possum"),
    ("id;mammalia;carnivora;felidae;felis;catus;domestic cat", "other", None, "domestic cat"),
    ("id;mammalia;rodentia;;;;rodent", None, None, "rodent"),
    (MAMMAL, None, None, "mammal"), (BIRD, "bird", None, "bird"), (ANIMAL, None, None, "animal"),
])
def test_read_class(cls, visitor, species, name):
    assert nn.read_class(cls) == {"visitor": visitor, "species": species, "name": name}


@pytest.mark.parametrize("cls", [BLANK, HUMAN, NO_RESULT, "garbled"])
def test_people_blanks_and_garbled_classes_are_no_animal(cls):
    assert nn.read_class(cls) is None


def test_one_named_photo_beats_many_that_only_say_mammal():
    photos = [[seen(MAMMAL, 0.99)]] * 5 + [[seen(RACCOON, 0.72)]]
    assert nn.combine(photos) == {"visitor": "raccoon", "species": None, "name": "raccoon", "score": 0.72, "photos": 6}


def test_between_two_names_the_one_seen_in_more_photos_wins():
    assert nn.combine([[seen(RACCOON, 0.95)], [seen(SQUIRREL, 0.7)], [seen(SQUIRREL, 0.7)]])["visitor"] == "squirrel"


def test_a_faint_detection_does_not_count():
    assert nn.combine([[seen(ANIMAL, 0.66, conf=0.14)], [seen(BLANK)], []]) is None  # the one false alarm in testing


@pytest.mark.parametrize("stored, review, answer, want", [
    ("none", 0, RACCOON, "flagged"), ("none", 0, MAMMAL, "flagged"), ("none", 0, None, "noted"),
    ("raccoon", 0, RACCOON, "noted"), ("raccoon", 0, SQUIRREL, "flagged"), ("raccoon", 0, MAMMAL, "noted"),
    ("bird", 0, MAMMAL, "flagged"), ("bird", 0, ANIMAL, "noted"), ("bird", 0, None, "noted"),
    ("other", 1, RACCOON, "noted"),
])
def test_decide(stored, review, answer, want):
    assert nn.decide({"visitor": stored, "needs_review": review}, answer and nn.read_class(answer)) == want


def test_species_get_the_sites_spelling(monkeypatch):
    monkeypatch.setattr(nn.names, "canonical", lambda name, known, fetch: {"dark-eyed junco": "Dark-eyed Junco"}.get(name))
    answer = {"visitor": "bird", "species": "dark-eyed junco", "name": "dark-eyed junco"}
    assert nn.official(answer, [])["species"] == "Dark-eyed Junco"
    assert nn.official({**answer, "species": "made-up bird"}, []) == {"visitor": "bird", "species": None, "name": "bird"}
    assert nn.official(nn.read_class(SQUIRREL), [])["name"] == "Eastern Gray Squirrel"


@pytest.mark.parametrize("hours, hour, night", [
    ((1, 6), 0, None), ((1, 6), 1, "2026-12-05"), ((1, 6), 6, None),
    ((22, 6), 23, "2026-12-05"), ((22, 6), 3, "2026-12-04"), ((22, 6), 12, None),
])
def test_night_of(hours, hour, night):
    assert nn.night_of(datetime(2026, 12, 5, hour), hours) == night


def test_due_once_a_night_with_retries_half_an_hour_apart(monkeypatch):
    monkeypatch.setattr(config, "SPECIESNET_HOURS", (1, 6))
    now = datetime(2026, 12, 5, 3)
    tried = {"night": "2026-12-05", "at": "2026-12-05T02:45:00", "done": False}
    assert nn.due(None, now) and nn.due({**tried, "night": "2026-12-04"}, now)
    assert not nn.due(tried, now) and nn.due({**tried, "at": "2026-12-05T02:30:00"}, now)
    assert not nn.due({**tried, "at": "2026-12-05T01:00:00", "done": True}, now)
    assert not nn.due(None, datetime(2026, 12, 5, 12))


@pytest.mark.parametrize("raw", ["", "1", "a-b", "6-6", "1-25"])
def test_bad_hours_are_refused(raw):
    with pytest.raises(ValueError, match="SPECIESNET_HOURS"):
        config.parse_hours(raw, "SPECIESNET_HOURS")


@pytest.mark.parametrize("stored", [None, "not json", "{}", json.dumps({"answer": None})])
def test_no_suggestion_without_an_animal(stored):
    assert nn.suggestion({"night_name": stored}) is None
