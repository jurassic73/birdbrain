"""/api/rarest-visitor and its photo: the home dashboard tile (birdbrain/rarest.py)."""
import io
import json
from datetime import timedelta

from PIL import Image

from birdbrain import config
from helpers.clock import FROZEN_NOW


def _jpeg(name: str, size=(1920, 1080)) -> str:
    path = config.IMAGES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (90, 120, 60)).save(path, "JPEG")
    return name


def test_today_rarest_else_yesterday_else_nothing(client, add_visit):
    empty = client.get("/api/rarest-visitor").json()
    assert (empty["which"], empty["label"], empty["photo_url"]) == (None, None, None)

    yesterday = (FROZEN_NOW - timedelta(days=1)).isoformat()
    older = (FROZEN_NOW - timedelta(days=30)).isoformat()
    for _ in range(3):
        add_visit(species="Dark-eyed Junco", captured_at=older)
    add_visit(species="Dark-eyed Junco", captured_at=yesterday)
    nut = add_visit(species="Red-breasted Nuthatch", captured_at=yesterday)
    add_visit(visitor="none", species=None, captured_at=yesterday)  # a false trigger never counts
    got = client.get("/api/rarest-visitor").json()
    assert (got["which"], got["label"], got["visits_ever"], got["visit_id"]) == ("yesterday", "Red-breasted Nuthatch", 1, nut)
    assert got["page_url"] == f"/visit/{nut}"
    assert got["photo_url"] == f"/api/rarest-visitor/photo?visit={nut}&label=Red-breasted+Nuthatch"

    add_visit(species="Dark-eyed Junco")
    today = client.get("/api/rarest-visitor").json()
    assert (today["which"], today["label"], today["visits_ever"]) == ("today", "Dark-eyed Junco", 5)


def test_photo_is_cut_around_the_circle(client, add_visit):
    raw = json.dumps({"calls": {"circle": {"x": 0.58, "y": 0.43, "r": 0.03}}})
    vid = add_visit(species="Bushtit", image_path=_jpeg("2026/12/01/a.jpg"), raw_json=raw)
    r = client.get("/api/rarest-visitor/photo", params={"visit": vid, "label": "Bushtit"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    w, h = Image.open(io.BytesIO(r.content)).size
    assert w <= 960 and abs(w / h - 16 / 9) < 0.02 and h < 1080 * 960 / 1920 + 1


def test_photo_without_a_circle_is_the_whole_frame_and_strangers_get_404(client, add_visit):
    vid = add_visit(species="Bushtit", image_path=_jpeg("2026/12/01/b.jpg", (640, 360)))
    r = client.get("/api/rarest-visitor/photo", params={"visit": vid, "label": "Bushtit"})
    assert Image.open(io.BytesIO(r.content)).size == (640, 360)
    assert client.get("/api/rarest-visitor/photo", params={"visit": vid, "label": "Steller's Jay"}).status_code == 404
    fake = add_visit(visitor="none", species=None, image_path=_jpeg("2026/12/01/c.jpg"))
    assert client.get("/api/rarest-visitor/photo", params={"visit": fake, "label": "None"}).status_code == 404
