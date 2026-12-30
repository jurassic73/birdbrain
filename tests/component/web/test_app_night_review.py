"""The night review (birdbrain/night_review.py) on the Settings page and the visit page."""
import json

from birdbrain import config, db, night_review

LOOK = {"at": "2026-01-05T02:00:00", "model": "eyes", "sees": "squirrel", "where": "by the rock", "confidence": "high",
        "result": "flagged"}


def test_settings_says_how_to_set_it_up_until_it_is(client):
    html = client.get("/settings").text
    assert "NIGHT_REVIEW_URL" in html and 'action="/settings/night-review"' not in html


def test_settings_shows_and_saves_the_mode(client, conn, monkeypatch):
    monkeypatch.setattr(config, "NIGHT_REVIEW_URL", "http://llm.test/v1")
    monkeypatch.setattr(config, "NIGHT_REVIEW_MODEL", "eyes")
    db.set_value(conn, night_review.LAST_KEY, json.dumps(
        {"night": "2026-01-05", "at": "2026-01-05T02:00:00", "done": False, "looked": 9, "flagged": 2, "cleared": 3,
         "left": 4, "error": "couldn't reach the computer (ConnectError)"}))
    html = client.get("/settings").text
    assert "looked at 9, sent 2 to you, took 3 off the list" in html and "4 left for the next try" in html
    r = client.post("/settings/night-review", data={"mode": "all"}, follow_redirects=False)
    assert r.status_code == 303 and night_review.mode(conn) == "all"
    assert client.post("/settings/night-review", data={"mode": "delete"}).status_code == 400


def test_visit_page_says_what_it_saw(client, conn, add_visit):
    vid = add_visit(visitor="none", species=None, needs_review=1, raw_json=json.dumps(
        {"calls": {"presence": {"model": "bioclip-presence", "score": 0.01, "threshold": 0.02, "empty": True}}}))
    assert "Still unsure, so it was sent" in client.get(f"/visit/{vid}").text
    conn.execute("UPDATE visits SET night_review = ? WHERE id = ?", (json.dumps(LOOK), vid))
    conn.commit()
    html = client.get(f"/visit/{vid}").text
    assert "Thinks there is a squirrel, by the rock." in html and "Still unsure, so it was sent" not in html
