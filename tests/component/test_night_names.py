"""Component tests of the SpeciesNet night check (birdbrain/night_names.py) on a temp database: which visits it looks
at, what it writes, when it stops, the child process (a stand-in for SpeciesNet's Python) and the web pages."""
import json
import os
import re
import sys
import threading
from datetime import datetime

import pytest

from birdbrain import config, db, mirror, night_names as nn

RACCOON = [{"class": "id;mammalia;carnivora;procyonidae;procyon;lotor;northern raccoon", "score": 0.9, "conf": 0.9}]
NIGHT = datetime(2026, 12, 5, 3)


class Fake:
    """Stands in for nn.Worker: answers by photo name, or raises."""

    def __init__(self, answers=None, hook=None):
        self.answers, self.hook, self.asked = answers or {}, hook, []

    def __call__(self, busy=None):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def look(self, photo):
        self.asked.append(photo.name)
        if self.hook:
            self.hook()
        answer = self.answers.get(photo.name, [])
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def night_visit(add_visit, monkeypatch):
    monkeypatch.setattr(nn, "free_mb", lambda: 6000)

    def add(name, burst=0, **fields):
        config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        for f in [f"{name}.jpg", *(f"{name}_b{i}.jpg" for i in range(1, burst + 1))]:
            (config.IMAGES_DIR / f).write_bytes(b"jpeg")
        return add_visit(**{"image_path": f"{name}.jpg", "visitor": "none", "species": None, "is_night": 1, **fields})
    return add


def row(conn, vid):
    return conn.execute("SELECT * FROM visits WHERE id = ?", (vid,)).fetchone()


def test_an_animal_in_an_empty_visit_goes_to_review_and_is_looked_at_once(conn, night_visit):
    vid = night_visit("a", burst=3)
    conn.execute("UPDATE visits SET skip_review = 1")
    conn.commit()
    fake = Fake({"a_b2.jpg": RACCOON})
    assert nn.run(conn, start=fake)["flagged"] == 1
    assert fake.asked == ["a_b1.jpg", "a_b2.jpg", "a_b3.jpg"]  # every burst photo, not the main one again
    v = row(conn, vid)
    assert (v["needs_review"], v["skip_review"], v["visitor"], v["corrected_visitor"], v["confirmed_at"]) == \
        (1, 0, "none", None, None)  # sent to the owner; the answer itself is untouched
    s = nn.suggestion(v)
    assert (s["name"], s["visitor"], s["photos"], s["of"], s["result"]) == ("raccoon", "raccoon", 1, 3, "flagged")
    assert nn.run(conn, start=fake)["looked"] == 0


def test_only_unchecked_night_visits_are_looked_at(conn, night_visit):
    night_visit("day", is_night=0)
    db.correct_visit(conn, night_visit("corrected"), "bird", None, None)
    conn.execute("UPDATE visits SET confirmed_at = 'x' WHERE id = ?", (night_visit("confirmed"),))
    conn.execute("UPDATE visits SET photo_deleted_at = 'x' WHERE id = ?", (night_visit("gone"),))
    conn.commit()
    night_visit("todo")
    fake = Fake()
    out = nn.run(conn, start=fake)
    assert fake.asked == ["todo.jpg"] and (out["looked"], out["flagged"], out["left"]) == (1, 0, 0)


def test_the_owners_answer_given_meanwhile_stands(conn, night_visit):
    vid = night_visit("a")
    fake = Fake({"a.jpg": RACCOON}, hook=lambda: db.correct_visit(conn, vid, "squirrel", None, None))
    assert nn.run(conn, start=fake)["flagged"] == 0
    v = row(conn, vid)
    assert (v["corrected_visitor"], v["needs_review"], v["night_name"]) == ("squirrel", 0, None)


def test_dry_run_stores_nothing(conn, night_visit):
    vid = night_visit("a")
    assert nn.run(conn, start=Fake({"a.jpg": RACCOON}), dry_run=True)["flagged"] == 1
    assert row(conn, vid)["night_name"] is None and row(conn, vid)["needs_review"] == 0


def test_a_run_stops_when_the_model_dies_or_memory_is_short(conn, night_visit, monkeypatch):
    vid = night_visit("a")
    out = nn.run(conn, start=Fake({"a.jpg": nn.Unavailable("it stopped")}))
    assert (out["done"], out["error"]) == (False, "it stopped") and row(conn, vid)["night_name"] is None
    monkeypatch.setattr(nn, "free_mb", lambda: 1000)
    fake = Fake()
    assert "1000 MB" in nn.run(conn, start=fake)["error"] and not fake.asked


def test_tick_runs_once_a_night_and_not_when_off(conn, night_visit, monkeypatch):
    night_visit("a")
    assert nn.tick(conn, NIGHT, start=Fake()) is None  # not installed
    monkeypatch.setattr(config, "SPECIESNET_HOME", "/x")
    monkeypatch.setattr(nn, "night_of", lambda now, hours=None: "2026-12-05")
    db.set_value(conn, nn.MODE_KEY, "off")
    assert nn.tick(conn, NIGHT, start=Fake()) is None
    db.set_value(conn, nn.MODE_KEY, "on")
    assert nn.tick(conn, NIGHT, start=Fake())["looked"] == 1
    assert db.get_json(conn, nn.LAST_KEY)["done"] is True and nn.tick(conn, NIGHT, start=Fake()) is None


# --- the child process ------------------------------------------------------------------------------------------

@pytest.fixture
def home(tmp_path, monkeypatch):
    """A SPECIESNET_HOME whose "Python" runs this body for each photo (`line`), after saying it is ready."""
    def make(body):
        exe = tmp_path / "home/venv/bin/python"
        exe.parent.mkdir(parents=True)
        exe.write_text(f"#!{sys.executable}\nimport json, os, sys, time\nsay = lambda d: print(json.dumps(d), flush=True)\n"
                       f"say({{'ready': True}})\nfor line in sys.stdin:\n    {body}\n")
        exe.chmod(0o755)
        monkeypatch.setattr(config, "SPECIESNET_HOME", str(tmp_path / "home"))
    return make


def test_the_child_answers_photo_by_photo_and_sees_no_secrets(home, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    home("say({'error': 'bad'} if 'bad' in line else {'detections': [line.strip(), 'ANTHROPIC_API_KEY' in os.environ]})")
    with nn.Worker() as w:
        assert w.look(tmp_path / "a b.jpg") == [str(tmp_path / "a b.jpg"), False]
        with pytest.raises(nn.BadPhoto, match="bad"):
            w.look(tmp_path / "bad.jpg")
        assert w.look(tmp_path / "c.jpg")[0].endswith("c.jpg")
    assert w.process.returncode is not None  # gone, and its memory with it


def test_a_child_that_dies_or_hangs_ends_the_run(home, tmp_path, monkeypatch):
    home("time.sleep(60) if 'slow' in line else sys.exit()")
    with nn.Worker() as w, pytest.raises(nn.Unavailable, match="unexpectedly"):
        w.look(tmp_path / "a.jpg")
    monkeypatch.setattr(nn, "PHOTO_SECONDS", 0.3)
    with nn.Worker() as w, pytest.raises(nn.Unavailable, match="too long"):
        w.look(tmp_path / "slow.jpg")


def test_the_child_is_frozen_while_a_capture_runs(home, tmp_path):
    home("time.sleep(0.5); say({'detections': []})")
    busy = threading.Event()
    with nn.Worker(busy) as w:
        states = []
        freeze = w._freeze
        w._freeze = lambda on: (freeze(on), states.append(w.frozen))
        threading.Timer(0.1, busy.set).start()
        threading.Timer(1.0, busy.clear).start()
        assert w.look(tmp_path / "a.jpg") == []
        assert True in states and w.frozen is False


def test_no_speciesnet_there_is_unavailable(monkeypatch, conn, night_visit, tmp_path):
    night_visit("a")
    monkeypatch.setattr(config, "SPECIESNET_HOME", str(tmp_path / "nowhere"))
    out = nn.run(conn)
    assert out["done"] is False and out["error"].startswith("SpeciesNet")


# --- the pages --------------------------------------------------------------------------------------------------

def test_the_visit_page_offers_the_name_until_the_owner_answers(conn, night_visit, client):
    vid = night_visit("a", raw_json=json.dumps({"calls": {"presence": {
        "model": "bioclip-presence", "score": 0.0, "threshold": 0.02, "empty": True}, "skipped_claude": True}}))
    nn.run(conn, start=Fake({"a.jpg": RACCOON}))
    html = client.get(f"/visit/{vid}").text
    button = re.search(r'<button[^>]*id="night-name-use"[^>]*>', html).group(0)
    assert 'data-visitor="raccoon"' in button and "data-species" not in button  # that one opens a species card
    assert "Yes, save raccoon" in html and "saw a raccoon, so it was sent to you" in html
    assert f'data-id="{vid}"' in client.get("/review?only=review").text
    client.post(f"/visit/{vid}/correct", data={"visitor": "raccoon", "species": ""})
    assert 'id="night-name"' not in client.get(f"/visit/{vid}").text


def test_settings_switch(conn, client, monkeypatch):
    assert "scripts/get_speciesnet.sh" in client.get("/settings").text
    monkeypatch.setattr(config, "SPECIESNET_HOME", "/x")
    assert 'action="/settings/night-names"' in client.get("/settings").text
    assert "SpeciesNet at night" in client.get("/about").text
    client.post("/settings/night-names", data={"mode": "off"})
    assert nn.mode(conn) == "off" and "SpeciesNet at night" not in client.get("/about").text
    assert client.post("/settings/night-names", data={"mode": "maybe"}).status_code == 400


def test_the_mirror_never_gets_the_suggestion(conn, night_visit, tmp_path):
    vid = night_visit("a", visitor="squirrel")
    conn.execute("UPDATE visits SET night_name = ? WHERE id = ?", (json.dumps({"answer": None}), vid))
    conn.commit()
    mirror.copy_db(config.DB_PATH, tmp_path / "copy.db")
    with db.session(tmp_path / "copy.db") as copy:
        assert row(copy, vid)["night_name"] is None
    assert os.path.exists(nn.WORKER)
