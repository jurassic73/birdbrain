"""Night review: a vision model on another computer at home looks through the day's visits after hours.

The daily review was the owner's job: confirm the empties, spot the animal the Pi missed. Once a night, inside
NIGHT_REVIEW_HOURS, this sends every photo of each visit nobody has checked yet to an OpenAI-compatible server on the
home network (LM Studio, Ollama, llama.cpp: NIGHT_REVIEW_URL) and asks one question: is an animal there, and what
kind? It never names a species: BioCLIP 2 does that, and a general vision model is much worse at it.

What it does with the answer (settle(); the mode is picked on Settings > Pi checks, else NIGHT_REVIEW in .env):
- it disagrees (an animal in a visit filed as empty, nothing or another kind of animal in a real one): the visit goes
  to the owner's Needs review list with what it saw. Every mode but off does this, and that is all "flag" does.
- it agrees a visit is empty: "empties" and "all" take it off the Review list (visits.skip_review, like the ripple
  test). It stays a false trigger, listed under False triggers > Show confirmed.
- it agrees on the kind of animal: only "all" takes the visit off the list, with its species unchecked.
Visits already in Needs review only get its opinion: a visit held for a name still needs the owner.

"flag" is the default because the model misses some animals: on 58 visits the owner had reviewed (2026-12-30, Qwen4 35B
without thinking) it called 7 of 40 animals the Pi had missed empty, and saw an animal in 3 of 18 empties.

It never confirms, corrects or deletes anything, so nothing it says counts as the owner's label: the Pi animal check
does not train on it and the scorecards do not count it. A visit the owner checks while it is being looked at is left
alone. The answer is kept in visits.night_review, so each visit is looked at once.

The other computer may be off, asleep or busy. Then the run stops and is tried again every RETRY_MINUTES until the
window closes; whatever is left waits for the next night. The watcher runs start_background(), which pauses between
visits while a capture is running. By hand, at any hour:
    uv run python -m birdbrain.night_review [--limit N] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Literal

import httpx
from pydantic import BaseModel, ValidationError

from . import config, db, identify, images

log = logging.getLogger("birdbrain.night_review")

MODES = ("off", "flag", "empties", "all")
MODE_KEY = "night_review_mode"    # the settings row the Settings page writes
LAST_KEY = "night_review_last"    # JSON {night, at, done, looked, flagged, cleared, skipped, left, error}
CHECK_EVERY = 300                 # seconds between looks at the clock
RETRY_MINUTES = 30                # after a run that could not finish
MAX_FRAMES = 6                    # a burst is 6 photos
MAX_BAD = 5                       # unusable answers in a row that end a run: the model, not the photo, is the problem
TIMEOUT = httpx.Timeout(180, connect=10)  # the first call waits while the server loads the model

SYSTEM = """You check photos from a fixed backyard camera pointed at a birdbath and the ground around it.
The photos you get are one visit: a burst taken within about a second or two, in order. Look at all of them, including
the edges and the ground. A small animal may show in only one photo, and comparing them shows what moved.

Answer in JSON:
- animal: true when an animal (bird, mammal, cat, person) is visible in at least one photo. Leaves, mulch, rocks,
  shadows, ripples, raindrops, reflections and insects are not animals.
- kind: "bird", "squirrel", "raccoon", "possum", "other" (any other animal, or a person), or "none" when animal is false.
- where: a few words saying where it is, for example "on the ground, left of the bath". Empty when there is none.
- confidence: "high", "medium" or "low".
Do not name a species."""


class Look(BaseModel):
    animal: bool
    kind: Literal["bird", "squirrel", "raccoon", "possum", "other", "none"]
    where: str
    confidence: Literal["high", "medium", "low"]

    @property
    def sees(self) -> str:
        """The kind of animal seen, "none" for none. The two fields can contradict each other: an animal wins."""
        if self.kind != "none":
            return self.kind
        return "other" if self.animal else "none"


class Unavailable(Exception):
    """The server can't be used right now (off, unreachable, refusing the token, failing): stop and retry later."""


class BadAnswer(Exception):
    """This one answer can't be used; the next visit may still work."""


def configured() -> bool:
    return bool(config.NIGHT_REVIEW_URL and config.NIGHT_REVIEW_MODEL)


def mode(conn) -> str:
    """The mode picked on Settings > Pi checks, else NIGHT_REVIEW from .env (like pi_only.mode)."""
    value = db.get_value(conn, MODE_KEY)
    return value if value in MODES else config.NIGHT_REVIEW


def night_of(now: datetime, hours: tuple[int, int] | None = None) -> str | None:
    """The night `now` belongs to, as the date its window opened, or None outside the window. The window may cross
    midnight: with 22-6, 3 AM on the 5th belongs to the night of the 4th."""
    start, end = hours or config.NIGHT_REVIEW_HOURS
    if start < end:
        return now.date().isoformat() if start <= now.hour < end else None
    if now.hour >= start:
        return now.date().isoformat()
    return (now.date() - timedelta(days=1)).isoformat() if now.hour < end else None


def due(last: dict | None, now: datetime) -> bool:
    """Whether a run should start now: inside the window, not finished tonight, and not tried a moment ago."""
    night = night_of(now)
    if night is None:
        return False
    if not last or last.get("night") != night:
        return True
    if last.get("done"):
        return False
    try:
        return now - datetime.fromisoformat(last["at"]) >= timedelta(minutes=RETRY_MINUTES)
    except (KeyError, TypeError, ValueError):
        return True


def pending(conn, limit: int | None = None) -> list:
    """Visits to look at, newest first: a photo left, nobody has checked them, and not looked at before. That includes
    the empties the ripple test kept off the Review list."""
    return conn.execute(
        f"SELECT * FROM visits WHERE night_review IS NULL AND {db.UNCHECKED} AND {db.FULL_FRAME} "
        "ORDER BY captured_at DESC, id DESC LIMIT ?", (-1 if limit is None else limit,)).fetchall()


def frames_of(visit) -> list[str]:
    """The visit's photos as base64 JPEGs: its burst when one was kept, else its one photo. Whole frames, not the
    crop box: the animals the Pi misses are mostly on the ground outside it."""
    rels = images.burst_paths(visit["image_path"])[:MAX_FRAMES] or [visit["image_path"]]
    out = []
    for rel in rels:
        try:
            out.append(identify.prepare((config.IMAGES_DIR / rel).read_bytes()))
        except OSError:  # deleted to save space since the row was read, or damaged
            continue
    return out


def request_body(frames: list[str], night: bool) -> dict:
    text = f"{len(frames)} photo{'s' if len(frames) != 1 else ''} from one visit."
    if night:
        text += " Taken at night in infrared, so there is no color."
    effort = {} if config.NIGHT_REVIEW_EFFORT == "default" else {"reasoning_effort": config.NIGHT_REVIEW_EFFORT}
    return {
        "model": config.NIGHT_REVIEW_MODEL,
        "temperature": 0,
        "max_tokens": 8000,  # room for a model that thinks anyway; an answer alone is about 40
        **effort,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                *({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in frames),
                {"type": "text", "text": text}]},
        ],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "look", "strict": True, "schema": {**Look.model_json_schema(), "additionalProperties": False}}},
    }


def parse(text: str) -> Look:
    """The answer in the model's text. Local servers may wrap it in a code fence or put thinking in front."""
    text = (text or "").rpartition("</think>")[2]
    start, end = text.find("{"), text.rfind("}")
    try:
        return Look.model_validate_json(text[start:end + 1] if start >= 0 else "")
    except ValidationError:
        raise BadAnswer("the answer was not the JSON asked for") from None


def ask(client: httpx.Client, frames: list[str], night: bool) -> Look:
    """One visit's photos to the model. Errors carry no request details: the token travels in a header."""
    headers = {"Authorization": f"Bearer {config.NIGHT_REVIEW_TOKEN}"} if config.NIGHT_REVIEW_TOKEN else {}
    try:
        r = client.post(f"{config.NIGHT_REVIEW_URL}/chat/completions", json=request_body(frames, night), headers=headers)
    except httpx.HTTPError as e:
        raise Unavailable(f"couldn't reach the computer ({type(e).__name__})") from None
    if r.status_code in (401, 403):
        raise Unavailable("the server refused the token (NIGHT_REVIEW_TOKEN)")
    if r.status_code in (404, 408, 429) or r.status_code >= 500:
        raise Unavailable(f"the server answered {r.status_code}")
    if r.status_code != 200:
        raise BadAnswer(f"the server answered {r.status_code}")
    try:
        content = r.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise BadAnswer("the server's reply had no answer in it") from None
    return parse(content)


def decide(visit, sees: str, how: str) -> str:
    """What becomes of a visit: "flagged" (to Needs review), "cleared" (off the Review list) or "noted" (only the
    answer is kept)."""
    if visit["needs_review"]:
        return "noted"  # already waiting for the owner, for a reason this look doesn't settle
    if sees != visit["visitor"]:
        return "flagged"
    if how == "all" or (how == "empties" and sees == "none"):
        return "cleared"
    return "noted"


def settle(conn, visit, look: Look, how: str, seconds: float, frames: int) -> str | None:
    """Store the answer and act on it. One UPDATE that only touches a visit still unchecked, so a Confirm or a
    correction made while the model was looking always stands. Returns decide()'s word, None when the owner was first."""
    result = decide(visit, look.sees, how)
    record = {"at": datetime.now().isoformat(timespec="seconds"), "model": config.NIGHT_REVIEW_MODEL,
              "sees": look.sees, "where": look.where.strip()[:200], "confidence": look.confidence, "frames": frames,
              "seconds": round(seconds, 1), "result": result}
    # A flagged ripple empty comes back to the list; the skip mark must not outlive the doubt.
    act = {"flagged": ", needs_review = 1, skip_review = 0", "cleared": ", skip_review = 1"}.get(result, "")
    with db.writing(conn):
        done = conn.execute(f"UPDATE visits SET night_review = ?{act} WHERE id = ? AND night_review IS NULL "
                            f"AND needs_review = ? AND {db.UNCHECKED}",
                            (json.dumps(record), visit["id"], visit["needs_review"])).rowcount
    return result if done else None


def run(conn, how: str, *, limit: int | None = None, dry_run: bool = False, busy: threading.Event | None = None,
        until=lambda: True, client: httpx.Client | None = None, say=None) -> dict:
    """Look at every pending visit, one at a time (the model is shared with the family). Stops when the server can't
    be used, after MAX_BAD unusable answers in a row, or once until() says the window has closed. Never raises for
    either. Returns the counts; "done" is False when it stopped early."""
    visits = pending(conn, limit)
    out = {"looked": 0, "flagged": 0, "cleared": 0, "skipped": 0, "left": len(visits), "done": True, "error": None}
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT)
    bad = 0
    try:
        for visit in visits:
            if not until():
                out.update(done=False, error="the hours were over before the list was")
                break
            while busy is not None and busy.is_set():
                time.sleep(1)
            frames = frames_of(visit)
            if not frames:
                out["skipped"] += 1
                out["left"] -= 1
                continue
            started = time.monotonic()
            try:
                look = ask(client, frames, bool(visit["is_night"]))
            except Unavailable as e:
                out.update(done=False, error=str(e))
                break
            except BadAnswer as e:
                log.warning("visit %d: %s; it is tried again another night", visit["id"], e)
                out["skipped"] += 1
                out["left"] -= 1
                bad += 1
                if bad >= MAX_BAD:
                    out.update(done=False, error=f"{bad} unusable answers in a row: {e}")
                    break
                continue
            bad = 0
            seconds = time.monotonic() - started
            result = decide(visit, look.sees, how) if dry_run else settle(conn, visit, look, how, seconds, len(frames))
            out["looked"] += 1
            out["left"] -= 1
            if result in ("flagged", "cleared"):
                out[result] += 1
            if say:
                say(f"visit {visit['id']}: stored as {visit['visitor']}, model sees {look.sees} "
                    f"({look.confidence}{', ' + look.where if look.where else ''}): {result or 'you were first'}")
    finally:
        if own:
            client.close()
    return out


def tick(conn, now: datetime | None = None, busy: threading.Event | None = None,
         client: httpx.Client | None = None) -> dict | None:
    """One look at the clock: run when it is time (due) and keep the outcome for the Settings page. A retry the same
    night adds to that night's counts."""
    now = now or datetime.now()
    how = mode(conn)
    if how == "off" or not configured():
        return None
    last = db.get_json(conn, LAST_KEY)
    if not due(last, now):
        return None
    night = night_of(now)
    out = run(conn, how, busy=busy, client=client, until=lambda: night_of(datetime.now()) == night)
    if last and last.get("night") == night:
        for key in ("looked", "flagged", "cleared"):
            out[key] += last.get(key) or 0
    record = {"night": night, "at": datetime.now().isoformat(timespec="seconds"), **out}
    db.set_value(conn, LAST_KEY, json.dumps(record))
    log.info("night review: looked at %d, flagged %d, cleared %d, %d left%s", out["looked"], out["flagged"],
             out["cleared"], out["left"], "" if out["done"] else f"; stopped: {out['error']}")
    return record


def words(visit) -> dict | None:
    """The stored answer for the visit page: {"model", "text", "result"}; None when there is none."""
    try:
        record = json.loads(visit["night_review"] or "null")
    except (ValueError, IndexError, KeyError):
        return None
    if not isinstance(record, dict) or record.get("sees") not in db.VISITORS:
        return None
    sees = record["sees"]
    where = f", {record['where']}" if record.get("where") else ""
    text = "Saw no animal" if sees == "none" else \
        f"Thinks there is {'an animal or a person' if sees == 'other' else 'a ' + sees}{where}"
    after = {"flagged": "That differs from the answer here, so it was sent to you for review.",
             "cleared": "That matches, so it was taken off the Review list."}.get(record.get("result"), "")
    return {"model": record.get("model") or "", "at": record.get("at") or "", "confidence": record.get("confidence"),
            "text": f"{text}. {after}".strip(), "result": record.get("result")}


def _loop(busy: threading.Event | None) -> None:
    while True:
        time.sleep(CHECK_EVERY)
        try:
            with db.session() as conn:
                tick(conn, busy=busy)
        except Exception:
            log.exception("night review failed")


def start_background(busy: threading.Event | None = None) -> threading.Thread | None:
    """Watch the clock in a daemon thread. None when no server is set up."""
    if not configured():
        return None
    t = threading.Thread(target=_loop, args=(busy,), name="night-review", daemon=True)
    t.start()
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="Have the vision model at home look through the unchecked visits now.")
    parser.add_argument("--limit", type=int, help="only the newest N")
    parser.add_argument("--dry-run", action="store_true", help="ask and print, store nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not configured():
        print("the night review is not set up: set NIGHT_REVIEW_URL and NIGHT_REVIEW_MODEL in .env")
        return
    with db.session() as conn:
        db.init_db(conn)
        how = mode(conn)
        if how == "off" and not args.dry_run:
            print("the night review is off (Settings > Pi checks)")
            return
        out = run(conn, how, limit=args.limit, dry_run=args.dry_run, say=print)
    print(f"looked at {out['looked']}, flagged {out['flagged']}, cleared {out['cleared']}, skipped {out['skipped']}, "
          f"{out['left']} left" + ("" if out["done"] else f"; stopped: {out['error']}"))


if __name__ == "__main__":
    main()
