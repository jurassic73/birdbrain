"""The rarest-visitor tile's choice and photo cut-out (birdbrain/rarest.py): pure functions only."""
import json

from birdbrain import rarest


def test_fewest_visits_ever_wins_and_its_newest_visit_is_shown():
    rows = [(1, "2026-12-01T08:00:00", "Dark-eyed Junco"), (2, "2026-12-01T09:00:00", "Red-breasted Nuthatch"),
            (3, "2026-12-01T10:00:00", "Red-breasted Nuthatch"), (4, "2026-12-01T11:00:00", "Dark-eyed Junco")]
    got = rarest.pick(rows, {"Dark-eyed Junco": 157, "Red-breasted Nuthatch": 8}, {})
    assert got == {"label": "Red-breasted Nuthatch", "visits_that_day": 2, "visits_ever": 8, "season": None,
                   "visit_id": 3, "captured_at": "2026-12-01T10:00:00"}


def test_ties_go_to_the_least_expected_then_the_newest():
    rows = [(1, "2026-12-01T08:00:00", "A"), (2, "2026-12-01T09:00:00", "B"), (3, "2026-12-01T10:00:00", "C")]
    totals = {"A": 3, "B": 3, "C": 3}
    assert rarest.pick(rows, totals, {"A": "Rarely reported here", "B": "Early arrival"})["label"] == "A"
    assert rarest.pick(rows, totals, {})["label"] == "C"


def test_no_sightings_no_pick():
    assert rarest.pick([], {}, {}) is None


def test_crop_is_16_by_9_around_the_circle_and_inside_the_frame():
    box = rarest.crop_box({"x": 0.58, "y": 0.43, "r": 0.03}, 1920, 1080)
    left, top, right, bottom = box
    assert abs((right - left) / (bottom - top) - 16 / 9) < 0.01
    assert left <= 0.58 * 1920 <= right and top <= 0.43 * 1080 <= bottom
    edge = rarest.crop_box({"x": 0.99, "y": 0.01, "r": 0.05}, 1920, 1080)
    assert edge[0] >= 0 and edge[1] == 0 and edge[2] == 1920 and edge[3] <= 1080
    huge = rarest.crop_box({"x": 0.5, "y": 0.5, "r": 1.0}, 1920, 1080)
    assert huge == (0, 0, 1920, 1080)


def _visit(label="Bushtit", marks=None, circle=None, also=None):
    return {"label": label, "marks": json.dumps(marks) if marks else None,
            "raw_json": json.dumps({"calls": {"circle": circle}} if circle else {}),
            "also": json.dumps(also) if also else None, "corrected_also": None}


def test_circle_prefers_the_owners_then_claudes_and_finds_other_animals():
    claude, owner = {"x": 0.1, "y": 0.2, "r": 0.05}, {"x": 0.5, "y": 0.5, "r": 0.04}
    assert rarest.circle_for(_visit(circle=claude), "Bushtit") == claude
    assert rarest.circle_for(_visit(circle=claude, marks=[owner]), "Bushtit")["x"] == 0.5
    sq = {"x": 0.7, "y": 0.7, "r": 0.06}
    v = _visit(circle=claude, also=[{"visitor": "squirrel", "species": "Eastern Gray Squirrel", "circle": sq}])
    assert rarest.circle_for(v, "Eastern Gray Squirrel") == sq
    assert rarest.circle_for(v, "Steller's Jay") is None
