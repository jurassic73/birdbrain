"""The day's rarest visitor, for a tile on a home dashboard (Home Assistant reads /api/rarest-visitor).

Rarest means fewest visits ever at this bath, among the species seen that day. Today when anything has visited,
else yesterday. Ties go to the species the season data finds least expected now, then to the newest visit. The
photo is cut out around the animal's circle (the owner's, else Claude's), so a small bird fills the tile.
"""
from __future__ import annotations

import io
import json
import sqlite3
from datetime import date, timedelta

from . import config, db

# Least expected first (species_info.season_badge's words); no badge means in season.
BADGE_RANK = {"Rarely reported here": 0, "Unusual this time of year": 1, "Early arrival": 2, "Late departure": 2}
ASPECT = 16 / 9  # the tile's photo shape
CROP_RADII = 6.0  # the cut-out is this many circle radii tall
MIN_HEIGHT = 0.25  # but at least this share of the frame's height
OUT_WIDTH = 960  # pixels; plenty for a dashboard card


def pick(rows, totals: dict[str, int], badges: dict[str, str | None]) -> dict | None:
    """The rarest species among one day's sightings. `rows` are (id, captured_at, label), oldest first, as
    db.seen_labels gives them; `totals` is visits ever per label; `badges` the season badge per label (or none).
    Returns label, the day's visit count, visits ever, badge and the newest visit of it that day."""
    day: dict[str, dict] = {}
    for vid, captured_at, label in rows:
        d = day.setdefault(label, {"ids": set(), "id": vid, "captured_at": captured_at})
        d["ids"].add(vid)
        if captured_at >= d["captured_at"]:
            d["id"], d["captured_at"] = vid, captured_at
    if not day:
        return None

    def key(label: str):
        d = day[label]
        return (totals.get(label, len(d["ids"])), BADGE_RANK.get(badges.get(label) or "", 9),
                _neg(d["captured_at"]), label)

    label = min(day, key=key)
    d = day[label]
    return {"label": label, "visits_that_day": len(d["ids"]), "visits_ever": totals.get(label, len(d["ids"])),
            "season": badges.get(label), "visit_id": d["id"], "captured_at": d["captured_at"]}


def _neg(text: str) -> tuple[int, ...]:
    """Sorts timestamps newest first inside an ascending sort."""
    return tuple(-ord(c) for c in text)


def find(conn: sqlite3.Connection, today: date, badge=None) -> dict:
    """The tile's data: today's rarest visitor, else yesterday's; `which` says which day ("today", "yesterday")
    and is None (with no label) when neither day had a visitor. `badge(label, captured_at)` gives a season badge;
    the default reads only cached species cards, never the network."""
    if badge is None:
        from .species_info import visit_badge as badge
    totals = db.species_visit_counts(conn)
    for which, day in (("today", today), ("yesterday", today - timedelta(days=1))):
        rows = [(r["id"], r["captured_at"], r["label"]) for r in db.seen_labels(conn, day.isoformat(), day.isoformat())]
        newest = {}
        for vid, at, label in rows:
            newest[label] = at
        best = pick(rows, totals, {label: badge(label, at) for label, at in newest.items()})
        if best:
            return {"which": which, "day": day.isoformat(), **best,
                    "page_url": f"/visit/{best['visit_id']}",
                    "photo_url": "/api/rarest-visitor/photo?" + _query(best["visit_id"], best["label"])}
    return {"which": None, "day": today.isoformat(), "label": None, "visits_that_day": 0, "visits_ever": 0,
            "season": None, "visit_id": None, "captured_at": None, "page_url": "/", "photo_url": None}


def _query(visit_id: int, label: str) -> str:
    from urllib.parse import urlencode
    return urlencode({"visit": visit_id, "label": label})


def circle_for(visit, label: str) -> dict | None:
    """Where `label` is in the visit's photo: the owner's circle marked with that label (or their first unlabelled
    one, for the main animal), else Claude's circle for it (calls.circle for the main animal, the `also` entry's
    circle for another one). Only circles on the photo Claude saw count, since that is the photo cut from."""
    marks = [m for m in db.parse_marks(visit["marks"]) if not db.mark_frame(m)]
    main = visit["label"] == label
    for m in marks:
        if m.get("label") == label or (main and not m.get("label")):
            return m
    if main:
        raw = json.loads(visit["raw_json"] or "{}") or {}
        return (raw.get("calls") or {}).get("circle")
    for entry in _also(visit):
        if db.also_label(entry) == label and entry.get("circle"):
            return entry["circle"]
    return None


def _also(visit) -> list[dict]:
    for text in (visit["corrected_also"], visit["also"]):
        if text:
            try:
                return [e for e in json.loads(text) if isinstance(e, dict)]
            except ValueError:
                return []
    return []


def crop_box(circle: dict, width: int, height: int) -> tuple[int, int, int, int]:
    """A 16:9 box (left, top, right, bottom in pixels) centred on the circle and slid inside the frame. The circle's
    x, y are fractions of the frame, r a fraction of its width."""
    h = min(max(circle["r"] * width * CROP_RADII, MIN_HEIGHT * height), height, width / ASPECT)
    w = h * ASPECT
    cx, cy = circle["x"] * width, circle["y"] * height
    left = min(max(cx - w / 2, 0), width - w)
    top = min(max(cy - h / 2, 0), height - h)
    return round(left), round(top), round(left + w), round(top + h)


def photo(conn: sqlite3.Connection, visit_id: int, label: str) -> bytes | None:
    """The tile's JPEG: the visit's photo cut out around `label`, or the whole photo (its thumbnail once only that is
    left) when there is no circle. None when the visit isn't one the gallery shows with that animal, or has no file."""
    if not db.shows_label(conn, visit_id, label):
        return None
    visit = conn.execute(f"SELECT *, {db.LABEL} AS label FROM visits WHERE id = ?", (visit_id,)).fetchone()
    from PIL import Image

    circle = circle_for(visit, label)
    full = config.IMAGES_DIR / visit["image_path"]
    path = full if circle and circle.get("r") and full.is_file() and visit["photo_level"] != "thumb" \
        else config.IMAGES_DIR / db.photo_rel(visit)
    if not path.is_file():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        if path == full and circle and circle.get("r"):
            im = im.crop(crop_box(circle, *im.size))
        if im.width > OUT_WIDTH:
            im = im.resize((OUT_WIDTH, round(im.height * OUT_WIDTH / im.width)), Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=85)
    return out.getvalue()
