"""Unit tests of the night review's pure parts (birdbrain/night_review.py): the clock, the request and the answer."""
from datetime import datetime

import pytest

from birdbrain import config, night_review as nr


@pytest.mark.parametrize("hours, at, night", [
    ((1, 6), "2026-01-05T00:59", None),
    ((1, 6), "2026-01-05T01:00", "2026-01-05"),
    ((1, 6), "2026-01-05T05:59", "2026-01-05"),
    ((1, 6), "2026-01-05T06:00", None),
    ((22, 6), "2026-01-04T22:00", "2026-01-04"),
    ((22, 6), "2026-01-05T03:00", "2026-01-04"),  # past midnight is still last evening's night
    ((22, 6), "2026-01-05T06:00", None),
    ((22, 24), "2026-01-05T23:30", "2026-01-05"),
])
def test_night_of(hours, at, night):
    assert nr.night_of(datetime.fromisoformat(at), hours) == night


def test_due_once_a_night_with_a_pause_after_a_failed_try():
    now = datetime(2026, 1, 5, 2, 0)
    assert nr.due(None, now)
    assert nr.due({"night": "2026-01-04", "done": True, "at": "2026-01-04T01:10:00"}, now)
    assert not nr.due({"night": "2026-01-05", "done": True, "at": "2026-01-05T01:10:00"}, now)
    assert not nr.due({"night": "2026-01-05", "done": False, "at": "2026-01-05T01:45:00"}, now)
    assert nr.due({"night": "2026-01-05", "done": False, "at": "2026-01-05T01:30:00"}, now)
    assert not nr.due(None, datetime(2026, 1, 5, 12, 0))


@pytest.mark.parametrize("raw", ["", "6", "1-25", "3-3", "a-b", "24-6"])
def test_parse_hours_refuses_nonsense(raw):
    with pytest.raises(ValueError, match="NIGHT_REVIEW_HOURS"):
        config.parse_hours(raw, "NIGHT_REVIEW_HOURS")


ANSWER = '{"animal": true, "kind": "squirrel", "where": "on the ground", "confidence": "high"}'


@pytest.mark.parametrize("text", [ANSWER, f"```json\n{ANSWER}\n```", f"<think>a {{bird}}?</think>\n{ANSWER}"])
def test_parse_reads_the_answer_however_it_is_wrapped(text):
    assert nr.parse(text).sees == "squirrel"


@pytest.mark.parametrize("text", ["", None, "no animal", '{"animal": true}', ANSWER.replace("squirrel", "dragon")])
def test_parse_refuses_anything_else(text):
    with pytest.raises(nr.BadAnswer):
        nr.parse(text)


def test_an_animal_wins_when_the_answer_contradicts_itself():
    look = lambda animal, kind: nr.Look(animal=animal, kind=kind, where="", confidence="low").sees
    assert look(True, "none") == "other" and look(False, "bird") == "bird" and look(False, "none") == "none"


@pytest.mark.parametrize("stored, waiting, sees, how, result", [
    ("none", 0, "squirrel", "flag", "flagged"),
    ("none", 0, "none", "flag", "noted"),
    ("none", 0, "none", "empties", "cleared"),
    ("bird", 0, "bird", "empties", "noted"),
    ("bird", 0, "bird", "all", "cleared"),
    ("bird", 0, "none", "all", "flagged"),
    ("bird", 0, "squirrel", "empties", "flagged"),
    ("other", 1, "other", "all", "noted"),   # held for a name: only the owner can give it
    ("none", 1, "squirrel", "all", "noted"),
])
def test_decide(stored, waiting, sees, how, result):
    assert nr.decide({"visitor": stored, "needs_review": waiting}, sees, how) == result


def test_the_effort_field_can_be_left_out_for_a_server_that_refuses_it(monkeypatch):
    monkeypatch.setattr(config, "NIGHT_REVIEW_EFFORT", "default")
    assert "reasoning_effort" not in nr.request_body(["x"], night=False)


def test_flagging_only_is_the_default():
    assert config.NIGHT_REVIEW == "flag"
