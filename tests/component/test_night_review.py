"""The night review (birdbrain/night_review.py) on a temp database, with the server faked at the HTTP layer."""
import io
import json
from datetime import datetime, timedelta

import httpx
import pytest
from PIL import Image

from helpers.clock import FROZEN_NOW
from birdbrain import config, db, images, mirror, night_review as nr

URL, TOKEN = "http://llm.test/v1", "secret-token"


@pytest.fixture(autouse=True)
def set_up(monkeypatch):
    monkeypatch.setattr(config, "NIGHT_REVIEW_URL", URL)
    monkeypatch.setattr(config, "NIGHT_REVIEW_MODEL", "eyes")
    monkeypatch.setattr(config, "NIGHT_REVIEW_TOKEN", TOKEN)
    monkeypatch.setattr(config, "NIGHT_REVIEW_HOURS", (11, 13))  # the frozen clock says noon


@pytest.fixture
def visit(add_visit):
    def add(visitor="none", burst=0, **fields):
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (90, 120, 200)).save(buf, "JPEG")
        image, thumb = images.store_frame(buf.getvalue(), FROZEN_NOW)
        if burst:
            images.store_burst([buf.getvalue()] * burst, image)
        species = {"bird": "Bushtit"}.get(visitor)
        return add_visit(image_path=image, thumb_path=thumb, visitor=visitor, species=species, **fields)
    return add


def server(*kinds, seen=None, during=None):
    """A client whose server answers these kinds in turn (an int is a status code, a str that isn't a kind is sent as is)."""
    queue = list(kinds)

    def handle(request):
        if seen is not None:
            seen.append((request, json.loads(request.content)))
        if during:
            during()
        kind = queue.pop(0) if len(queue) > 1 else queue[0]
        if kind is None:
            raise httpx.ConnectError("off", request=request)
        if isinstance(kind, int):
            return httpx.Response(kind)
        text = kind if kind not in db.VISITORS else json.dumps(
            {"animal": kind != "none", "kind": kind, "where": "" if kind == "none" else "by the rock", "confidence": "high"})
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})
    return httpx.Client(transport=httpx.MockTransport(handle))


def test_an_animal_in_an_empty_visit_goes_to_needs_review_even_past_the_ripple_test(conn, visit):
    vid = visit(burst=6, skip_review=1)
    assert db.pool_counts(conn)["all"] == 0
    seen = []
    out = nr.run(conn, "flag", client=server("squirrel", seen=seen))
    assert (out["looked"], out["flagged"], out["done"]) == (1, 1, True)
    row = db.get_visit(conn, vid)
    assert db.pool_counts(conn)["review"] == 1 and row["visitor"] == "none" and row["confirmed_at"] is None
    request, body = seen[0]
    assert str(request.url) == f"{URL}/chat/completions" and request.headers["authorization"] == f"Bearer {TOKEN}"
    assert body["reasoning_effort"] == "none"  # LM Studio otherwise lets Qwen think until the answer is cut off
    assert [p["type"] for p in body["messages"][1]["content"]] == ["image_url"] * 6 + ["text"]
    assert json.loads(row["night_review"])["sees"] == "squirrel"
    assert nr.pending(conn) == []  # looked at once


@pytest.mark.parametrize("how, left", [("flag", (1, 1)), ("empties", (0, 1)), ("all", (0, 0))])
def test_what_agreeing_clears_depends_on_the_mode(conn, visit, how, left):
    empty, bird = visit(), visit("bird")
    nr.run(conn, how, client=server("bird", "none"))  # newest first: the bird, then the empty
    counts = db.pool_counts(conn)
    assert (counts["false"], counts["visits"]) == left and counts["review"] == 0
    for vid in (empty, bird):
        row = db.get_visit(conn, vid)
        assert row["confirmed_at"] is None and row["corrected_visitor"] is None  # never the owner's label
    assert db.count_visits(conn) == 1  # the bird still shows in the gallery


def test_visits_the_owner_checked_are_neither_sent_nor_changed(conn, visit):
    confirmed, corrected, racing = visit(), visit(), visit()
    db.confirm_visits(conn, [confirmed])
    db.correct_visit(conn, corrected, "squirrel", None, None)
    out = nr.run(conn, "all", client=server("raccoon", during=lambda: db.mark_reviewed(conn, racing)))
    assert out["looked"] == 1 and out["flagged"] == 0
    for vid in (confirmed, corrected, racing):
        row = db.get_visit(conn, vid)
        assert row["night_review"] is None and row["needs_review"] == 0


@pytest.mark.parametrize("answer", [None, 401, 404, 500])
def test_a_server_that_cannot_be_used_stops_the_run_and_loses_nothing(conn, visit, answer, caplog):
    visit(), visit()
    out = nr.run(conn, "all", client=server(answer))
    assert out["done"] is False and out["left"] == 2 and out["looked"] == 0 and out["error"]
    assert len(nr.pending(conn)) == 2 and TOKEN not in out["error"] + caplog.text


def test_one_bad_answer_is_skipped_and_many_end_the_run(conn, visit):
    for _ in range(nr.MAX_BAD + 1):
        visit()
    out = nr.run(conn, "empties", client=server("a nice garden", "none"))
    assert out["done"] and out["skipped"] == 1 and out["cleared"] == nr.MAX_BAD
    for _ in range(nr.MAX_BAD + 1):
        visit()
    out = nr.run(conn, "empties", client=server("a nice garden"))
    assert not out["done"] and out["looked"] == 0


def test_dry_run_and_missing_photos_store_nothing(conn, visit, add_visit):
    vid, gone = visit(), add_visit(visitor="none", species=None, image_path="gone.jpg")
    out = nr.run(conn, "all", client=server("bird"), dry_run=True)
    assert out["flagged"] == 1 and out["skipped"] == 1
    assert all(db.get_visit(conn, v)["night_review"] is None for v in (vid, gone))


def test_tick_runs_once_a_night_and_retries_after_a_failure(conn, visit):
    db.set_value(conn, nr.MODE_KEY, "empties")
    visit(), visit()
    first = nr.tick(conn, client=server("squirrel", None))
    assert first["looked"] == 1 and not first["done"]
    assert nr.tick(conn, client=server("none")) is None  # too soon
    last = db.get_json(conn, nr.LAST_KEY)
    db.set_value(conn, nr.LAST_KEY, json.dumps({**last, "at": (FROZEN_NOW - timedelta(minutes=31)).isoformat()}))
    second = nr.tick(conn, client=server("none"))
    assert second["done"] and (second["looked"], second["flagged"], second["cleared"]) == (2, 1, 1)
    visit()
    assert nr.tick(conn, client=server("none")) is None


def test_tick_does_nothing_when_off_not_set_up_or_out_of_hours(conn, visit, monkeypatch):
    visit()
    assert nr.tick(conn, now=datetime(2026, 1, 5, 15), client=server("none")) is None
    db.set_value(conn, nr.MODE_KEY, "off")
    assert nr.tick(conn, client=server("none")) is None
    db.set_value(conn, nr.MODE_KEY, "all")
    monkeypatch.setattr(config, "NIGHT_REVIEW_URL", "")
    assert nr.tick(conn, client=server("none")) is None and nr.start_background() is None


def test_the_public_mirror_never_gets_the_answers(conn, visit):
    vid = visit("bird")
    nr.run(conn, "all", client=server("bird"))
    mirror.trim(conn)
    assert db.get_visit(conn, vid)["night_review"] is None
