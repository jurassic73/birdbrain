"""Night names: SpeciesNet, Google's camera trap model, suggests what is in the night photos nobody has checked.

BioCLIP 2 may not name anything at night (it once called rain glints an opossum), so night animals wait for the owner.
Once a night, inside SPECIESNET_HOURS, this has SpeciesNet look at every photo of each unchecked night visit, on this
machine and at the lowest priority. On the yard's reviewed night photos (2026-12-29) it noticed 8 of 9 animals and
named 5, none wrongly, with one false alarm in 197 empties, which MIN_DETECTION now leaves out. That is a small sample,
so it only ever suggests:
- an animal in a visit filed as empty, or another kind than the one stored: the visit goes to Needs review;
- otherwise the answer is only kept, and shown on the visit page when it is an animal;
- a photo where it sees nothing changes nothing: it misses some.
The visit page has a button that saves the suggestion as the owner's correction. Nothing here confirms, corrects or
deletes a visit, so nothing trains on it. The answer is in visits.night_name; each visit is looked at once.

SpeciesNet needs PyTorch (about 2.5 GB), so it lives in its own environment (SPECIESNET_HOME, made by
scripts/get_speciesnet.sh) and runs as a child process (scripts/speciesnet_worker.py) only while there is work: about
1.7 GB of memory and 11 seconds a photo on a Pi 5. The child is frozen while the watcher captures a visit. By hand:
    python -m birdbrain.night_names [--limit N] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import select
import signal
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import config, db, images, names

log = logging.getLogger("birdbrain.night_names")

MODE_KEY = "night_names_mode"   # the settings row the Settings page writes: "on" (the default) or "off"
LAST_KEY = "night_names_last"   # JSON {night, at, done, looked, flagged, skipped, left, error}
CHECK_EVERY = 300               # seconds between looks at the clock
RETRY_MINUTES = 30              # after a run that could not finish
MIN_DETECTION = 0.2             # the detector's own score; the one false alarm in testing had 0.14, real animals 0.35+
MIN_FREE_MB = 2500              # free memory needed to start: the models take about 1.7 GB
LOAD_SECONDS = 300
PHOTO_SECONDS = 120
MAX_BAD = 5                     # failed visits in a row that end a run
WORKER = Path(__file__).resolve().parent.parent / "scripts" / "speciesnet_worker.py"
NOT_ANIMALS = {"blank", "human", "vehicle", "unknown", "no cv result"}
# Genera of the squirrel family that nobody calls a squirrel: chipmunks and marmots.
NOT_SQUIRRELS = {"tamias", "neotamias", "eutamias", "marmota"}
GROUPS = {"aves": "bird", "mammalia": "mammal"}


class Unavailable(Exception):
    """SpeciesNet can't run right now: stop and try again later."""


class BadPhoto(Exception):
    """This one photo can't be used."""


def configured() -> bool:
    return bool(config.SPECIESNET_HOME)


def mode(conn) -> str:
    return "off" if db.get_value(conn, MODE_KEY) == "off" else "on"


def night_of(now: datetime, hours: tuple[int, int] | None = None) -> str | None:
    """The night `now` belongs to, as the date its window opened; None outside the window, which may cross midnight."""
    start, end = hours or config.SPECIESNET_HOURS
    if start < end:
        return now.date().isoformat() if start <= now.hour < end else None
    if now.hour >= start:
        return now.date().isoformat()
    return (now.date() - timedelta(days=1)).isoformat() if now.hour < end else None


def due(last: dict | None, now: datetime) -> bool:
    """Whether a run should start: inside the window, not finished tonight, and not tried a moment ago."""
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
    """Night visits to look at, newest first: a photo left, unchecked, and not looked at before."""
    return conn.execute(
        f"SELECT * FROM visits WHERE is_night = 1 AND night_name IS NULL AND {db.UNCHECKED} AND {db.FULL_FRAME} "
        "ORDER BY captured_at DESC, id DESC LIMIT ?", (-1 if limit is None else limit,)).fetchall()


def photos_of(visit) -> list[Path]:
    """Every photo of the visit: its burst when one was kept, else its one photo. The main photo often misses the
    animal another one shows."""
    rels = images.burst_paths(visit["image_path"]) or [visit["image_path"]]
    return [p for p in (config.IMAGES_DIR / rel for rel in rels) if p.is_file()]


def read_class(text: str) -> dict | None:
    """SpeciesNet's class ("id;class;order;family;genus;species;common name") as {"visitor", "species", "name"}: our
    visitor type (None for "some mammal"), a species name when it gave one, and words for it. None if not an animal."""
    parts = [p.strip().lower() for p in text.split(";")]
    if len(parts) != 7 or parts[6] in NOT_ANIMALS:
        return None
    _, klass, _, family, genus, species, common = parts
    if klass == "aves":
        return {"visitor": "bird", "species": common if species else None, "name": common if species else "bird"}
    if klass != "mammalia":
        return {"visitor": "other" if species else None, "species": None, "name": common or "animal"}
    if family == "procyonidae" and genus == "procyon":
        return {"visitor": "raccoon", "species": None, "name": "raccoon"}
    if family == "didelphidae":
        return {"visitor": "possum", "species": None, "name": "possum"}
    if family == "sciuridae" and genus not in NOT_SQUIRRELS:
        return {"visitor": "squirrel", "species": common if species else None, "name": common if species else "squirrel"}
    return {"visitor": "other" if species else None, "species": None, "name": common or "mammal"}


def combine(photos: list[list[dict]]) -> dict | None:
    """One answer for a visit from its photos' detections, or None for no animal. The most detailed answer wins (a
    species over a kind of visitor over "mammal"), then the one with the highest scores added up over the photos."""
    best: dict[tuple, dict] = {}
    seen = 0
    for detections in photos:
        here = {}
        for d in detections:
            a = read_class(d["class"]) if d["conf"] >= MIN_DETECTION else None
            if a:
                key = (a["visitor"], a["species"], a["name"])
                here[key] = max(here.get(key, 0), d["score"])
        seen += bool(here)
        for key, score in here.items():
            e = best.setdefault(key, {"total": 0, "score": 0})
            e["total"] += score
            e["score"] = max(e["score"], score)
    if not best:
        return None
    (visitor, species, name), e = max(best.items(), key=lambda kv: (
        kv[0][1] is not None or kv[0][0] in ("raccoon", "possum", "other"), kv[0][0] is not None, kv[1]["total"]))
    return {"visitor": visitor, "species": species, "name": name, "score": round(e["score"], 2), "photos": seen}


def official(answer: dict, known: list[str]) -> dict:
    """The answer with its species in the site's own spelling; a bird no list knows is only "bird"."""
    species = answer["species"]
    if not species:
        return answer
    spelled = names.canonical(species, known, fetch=False)
    if spelled is None and answer["visitor"] == "bird":
        return {**answer, "species": None, "name": "bird"}
    spelled = spelled or species.title()
    return {**answer, "species": spelled, "name": spelled}


def decide(visit, answer: dict | None) -> str:
    """"flagged" (to Needs review) or "noted" (only kept)."""
    if visit["needs_review"] or answer is None:
        return "noted"
    if visit["visitor"] == "none":
        return "flagged"
    if answer["visitor"]:
        return "noted" if answer["visitor"] == visit["visitor"] else "flagged"
    # Only a group: "mammal" contradicts a bird, and nothing else we store.
    return "flagged" if visit["visitor"] == "bird" and answer["name"] != "animal" else "noted"


def settle(conn, visit, answer: dict | None, seconds: float, photos: int) -> str | None:
    """Keep the answer and act on it, in one UPDATE that only touches a visit still unchecked: whatever the owner did
    meanwhile stands. Returns decide()'s word, None when the owner was first."""
    result = decide(visit, answer)
    record = {"at": datetime.now().isoformat(timespec="seconds"), "answer": answer, "of": photos,
              "seconds": round(seconds, 1), "result": result}
    act = ", needs_review = 1, skip_review = 0" if result == "flagged" else ""
    with db.writing(conn):
        done = conn.execute(f"UPDATE visits SET night_name = ?{act} WHERE id = ? AND night_name IS NULL "
                            f"AND {db.UNCHECKED}", (json.dumps(record), visit["id"])).rowcount
    return result if done else None


class Worker:
    """The SpeciesNet child process. Frozen (SIGSTOP) while `busy` is set, so a capture has the whole machine."""

    def __init__(self, busy: threading.Event | None = None):
        home = Path(config.SPECIESNET_HOME)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", str(home)),
               "KAGGLEHUB_CACHE": str(home / "cache"), "MPLCONFIGDIR": str(home / "cache")}  # none of .env's secrets
        self.busy, self.buffer, self.frozen = busy, b"", False
        try:
            self.process = subprocess.Popen(
                ["nice", "-n", "19", str(home / "venv/bin/python"), "-I", str(WORKER), config.SPECIESNET_COUNTRY,
                 config.SPECIESNET_STATE],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        except OSError as e:
            raise Unavailable(f"SpeciesNet could not start ({type(e).__name__})") from None

    def __enter__(self) -> Worker:
        try:
            if not self._answer(LOAD_SECONDS).get("ready"):
                raise Unavailable("SpeciesNet did not get ready")
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _freeze(self, on: bool) -> None:
        if on != self.frozen and self.process.poll() is None:
            self.process.send_signal(signal.SIGSTOP if on else signal.SIGCONT)
            self.frozen = on

    def _answer(self, limit: float) -> dict:
        """The next line from the child. Time it spends frozen does not count against the limit."""
        left = limit
        while b"\n" not in self.buffer:
            busy = self.busy is not None and self.busy.is_set()
            self._freeze(busy)
            started = time.monotonic()
            if select.select([self.process.stdout], [], [], 0.2)[0]:
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise Unavailable("SpeciesNet stopped unexpectedly")
                self.buffer += chunk
            if not busy:
                left -= time.monotonic() - started
            if left <= 0:
                raise Unavailable("SpeciesNet took too long")
        line, _, self.buffer = self.buffer.partition(b"\n")
        try:
            return json.loads(line)
        except ValueError:
            raise Unavailable("SpeciesNet's answer could not be read") from None

    def look(self, photo: Path) -> list[dict]:
        while self.busy is not None and self.busy.is_set():
            time.sleep(0.5)
        try:
            self.process.stdin.write(f"{photo}\n".encode())
            self.process.stdin.flush()
        except OSError:
            raise Unavailable("SpeciesNet stopped unexpectedly") from None
        answer = self._answer(PHOTO_SECONDS)
        if "detections" not in answer:
            raise BadPhoto(str(answer.get("error") or "no answer"))
        return answer["detections"]

    def close(self) -> None:
        self.process.kill()  # it holds nothing worth saving, and SIGKILL works on a frozen process too
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except OSError:
                pass


def free_mb() -> int | None:
    """Memory available, in MB; None where the system doesn't say (a Mac)."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError):
        return None


def run(conn, *, limit: int | None = None, dry_run: bool = False, busy: threading.Event | None = None,
        until=lambda: True, start=Worker, say=None) -> dict:
    """Look at every pending visit. Never raises for a model that can't run: "done" is then False, with "error"."""
    visits = pending(conn, limit)
    out = {"looked": 0, "flagged": 0, "skipped": 0, "left": len(visits), "done": True, "error": None}
    if not visits:
        return out
    free = free_mb()
    if free is not None and free < MIN_FREE_MB:
        return {**out, "done": False, "error": f"only {free} MB of memory was free"}
    known = [n for n, _ in db.species_kinds(conn)]
    bad = 0
    try:
        with start(busy) as worker:
            for visit in visits:
                if not until():
                    out.update(done=False, error="the hours were over before the list was")
                    break
                started, looks = time.monotonic(), []
                for photo in photos_of(visit):
                    try:
                        looks.append(worker.look(photo))
                    except BadPhoto as e:
                        log.warning("visit %d: a photo could not be read (%s)", visit["id"], e)
                out["left"] -= 1
                if not looks:
                    out["skipped"] += 1
                    bad += 1
                    if bad >= MAX_BAD:
                        out.update(done=False, error=f"{bad} visits in a row could not be read")
                        break
                    continue
                bad = 0
                answer = combine(looks)
                answer = official(answer, known) if answer else None
                result = decide(visit, answer) if dry_run else \
                    settle(conn, visit, answer, time.monotonic() - started, len(looks))
                out["looked"] += 1
                out["flagged"] += result == "flagged"
                if say:
                    say(f"{out['looked']}/{len(visits)} visit {visit['id']}: stored as {visit['visitor']}, SpeciesNet "
                        f"says {answer['name'] if answer else 'nothing'}: {result or 'you were first'} "
                        f"({time.monotonic() - started:.0f} s)")
    except Unavailable as e:
        out.update(done=False, error=str(e))
    return out


def tick(conn, now: datetime | None = None, busy: threading.Event | None = None, start=Worker) -> dict | None:
    """One look at the clock: run when it is time and keep the outcome for the Settings page."""
    now = now or datetime.now()
    if not configured() or mode(conn) == "off":
        return None
    last = db.get_json(conn, LAST_KEY)
    if not due(last, now):
        return None
    night = night_of(now)
    out = run(conn, busy=busy, start=start,
              until=lambda: night_of(datetime.now()) == night and mode(conn) == "on")
    if last and last.get("night") == night:
        for key in ("looked", "flagged"):
            out[key] += last.get(key) or 0
    record = {"night": night, "at": datetime.now().isoformat(timespec="seconds"), **out}
    db.set_value(conn, LAST_KEY, json.dumps(record))
    log.info("night names: looked at %d, flagged %d, %d left%s", out["looked"], out["flagged"], out["left"],
             "" if out["done"] else f"; stopped: {out['error']}")
    return record


def suggestion(visit) -> dict | None:
    """What the visit page shows: {"name", "article", "visitor", "species", "score", "photos", "of", "at", "result"}.
    None when it saw no animal, or has not looked. "visitor" is None when it only knows the group."""
    try:
        record = json.loads(visit["night_name"] or "null")
        answer = record and record["answer"]
        if not answer:
            return None
        return {"name": answer["name"], "article": "an" if answer["name"][:1].lower() in "aeiou" else "a",
                "visitor": answer["visitor"], "species": answer["species"] or "",
                "score": answer["score"], "photos": answer["photos"], "of": record["of"], "at": record["at"],
                "result": record["result"]}
    except (ValueError, TypeError, KeyError, IndexError):
        return None


def _loop(busy: threading.Event | None) -> None:
    while True:
        time.sleep(CHECK_EVERY)
        try:
            with db.session() as conn:
                tick(conn, busy=busy)
        except Exception:
            log.exception("night names failed")


def start_background(busy: threading.Event | None = None) -> threading.Thread | None:
    """Watch the clock in a daemon thread. None when SpeciesNet is not installed."""
    if not configured():
        return None
    t = threading.Thread(target=_loop, args=(busy,), name="night-names", daemon=True)
    t.start()
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="Have SpeciesNet look through the unchecked night visits now.")
    parser.add_argument("--limit", type=int, help="only the newest N")
    parser.add_argument("--dry-run", action="store_true", help="look and print, store nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not configured():
        print("SpeciesNet is not set up: run scripts/get_speciesnet.sh and set SPECIESNET_HOME in .env")
        return
    with db.session() as conn:
        db.init_db(conn)
        out = run(conn, limit=args.limit, dry_run=args.dry_run, say=lambda s: print(s, flush=True))
    print(f"looked at {out['looked']}, flagged {out['flagged']}, skipped {out['skipped']}, {out['left']} left"
          + ("" if out["done"] else f"; stopped: {out['error']}"))


if __name__ == "__main__":
    main()
