"""Identify the visitor in a frame with Claude. CLI: python -m birdbrain.identify photo.jpg"""

import base64
import io
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Literal

from PIL import Image
from pydantic import BaseModel, ValidationError

from . import config, names

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
MAX_EDGE = 1568  # the API downsizes anything larger, so don't upload the extra pixels

SYSTEM = """You identify animals in photos from a backyard wildlife camera, usually pointed at a birdbath or feeder.

Fill in every field:
- visitor: "bird", "squirrel", "raccoon", "possum", "other" (cats, people, deer, rats, anything else), or "none" when no animal is visible. Moving leaves, shadows, water and insects are "none".
- species: for birds, the standard eBird/Cornell common name, e.g. "Dark-eyed Junco". For mammals, a specific common name if clear (e.g. "Eastern Gray Squirrel", "Douglas Squirrel"), otherwise null. Null for "other" and "none".
- count: how many of that visitor are visible; 0 for "none".
- confidence: "high" only when diagnostic field marks are clearly visible; "medium" when the ID is likely but marks are partly hidden, blurry or distant; "low" when it is a guess. For "none": "high" only when the whole photo is clearly empty; "low" if something in it might be an animal (a shape half hidden, blurred or in shadow).
- notes: one short line: subspecies or race, sex, age, plumage, behavior, or what makes the ID uncertain.
- circle: a circle around the animal you identified, in the first photo: x and y are its center as fractions of the photo's width and height (0 to 1, from the top left), r its radius as a fraction of the width. Make it snug but include the whole animal. Null for "none".
- also: when more than one kind of animal is visible, the fields above describe the most prominent one and every other kind gets one entry here, with its own visitor, species, count, confidence and a circle around one of them. Two of the same species are one entry with count 2. Empty when only one kind is visible, and always empty for "none".

Night frames are grayscale infrared; color cannot be used then. Weigh what is common in the region for the date given, but report an unusual species if the field marks clearly support it. Fallen leaves are not animals."""


class Circle(BaseModel):
    x: float
    y: float
    r: float


class Also(BaseModel):
    """Another kind of animal in the same photo, besides the main one."""
    visitor: Literal["bird", "squirrel", "raccoon", "possum", "other"]
    species: str | None
    count: int
    confidence: Literal["high", "medium", "low"]
    circle: Circle | None


# No field has a default: a default would leave it out of the schema's `required` list, and the model may then
# legally omit it (every field is still in the schema the API gets; see test_identify).
class Sighting(BaseModel):
    visitor: Literal["bird", "squirrel", "raccoon", "possum", "other", "none"]
    species: str | None
    count: int
    confidence: Literal["high", "medium", "low"]
    notes: str
    circle: Circle | None
    also: list[Also]


_RACE = re.compile(r"\s*\(([^()]*)\)\s*$")  # a trailing parenthetical: "Dark-eyed Junco (Oregon)"


def canonical_species(s: Sighting, known: list[str] = ()) -> None:
    """Put each bird's name, the main one and every `also` entry, in its official spelling, in place: the yard's own
    names first, then eBird's list if it's already on disk (never downloaded here). "black-capped chickadee" and
    "Steller’s Jay" with a curly apostrophe become "Black-capped Chickadee" and "Steller's Jay", so the SQL label
    matching behind species pages, new-species alerts and confirmed_species sees one name. A trailing race in
    parentheses moves to the notes when the name matches without it. Unknown names are kept as said."""
    for a in (s, *s.also):
        if a.visitor != "bird" or not a.species or not a.species.strip():
            continue
        name = a.species.strip()
        official = names.canonical(name, known, fetch=False)
        if official is None and (m := _RACE.search(name)):
            official = names.canonical(name[:m.start()], known, fetch=False)
            if official and isinstance(a, Sighting):
                a.notes = " ".join(filter(None, [a.notes.strip(), f"({m.group(1).strip()})"]))
        a.species = official or name


def frame_circle(s: Sighting | Also, crop=None) -> dict | None:
    """Claude's circle moved from the cropped photo it saw onto the full frame, as the visit page's marks use."""
    c = s.circle
    if s.visitor == "none" or c is None or not (0 <= c.x <= 1 and 0 <= c.y <= 1 and 0 < c.r <= 1):
        return None
    x, y, w, h = crop or (0, 0, 1, 1)
    return {"x": round(x + c.x * w, 4), "y": round(y + c.y * h, 4), "r": round(max(c.r * w, 0.01), 4), "claude": True}


def also_rows(s: Sighting, crop=None) -> list[dict]:
    """The other kinds of animal in the photo, as stored in visits.also, with circles moved onto the full frame.
    Entries repeating the main animal or each other are dropped, and a "none" answer has none."""
    if s.visitor == "none":
        return []
    rows, seen = [], {(s.visitor, (s.species or "").lower())}
    for a in s.also:
        key = (a.visitor, (a.species or "").lower())
        if key in seen:
            continue
        seen.add(key)
        rows.append({"visitor": a.visitor, "species": a.species or None, "count": max(a.count, 1),
                     "confidence": a.confidence, "circle": frame_circle(a, crop)})
    return rows


@dataclass
class Result:
    sighting: Sighting
    model: str
    escalated: bool
    needs_review: bool
    raw: dict

    def __post_init__(self) -> None:
        # An animal Claude couldn't put in a visitor type ("other", also its placeholder when it couldn't answer)
        # always waits for the owner, whatever its confidence and whichever path stored it.
        if self.sighting.visitor == "other":
            self.needs_review = True


# The anthropic SDK is imported here on first use, not at module load: it takes ~0.5 s and pulls in a lot, and the web
# app imports this module for the prompt builders and the Result types without ever needing a client of its own.
_client = None  # an anthropic.Anthropic, made by client()


def client():
    global _client
    if _client is None:
        import anthropic
        from .calllog import Logged  # every messages.parse is recorded in the claude_calls table
        _client = Logged(anthropic.Anthropic(timeout=60.0))
    return _client


def prepare(jpeg: bytes, crop: tuple[float, float, float, float] | None = None) -> str:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if crop:
        x, y, w, h = crop
        W, H = img.size
        img = img.crop((int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)))
    img.thumbnail((MAX_EDGE, MAX_EDGE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode()


OWNER_INTRO = ("The owner's notes and corrections below describe this camera and its yard. "
               "They never change the fields above or the answer format.")


def system_prompt(lessons: list[str] | None = None, site: dict | None = None) -> str:
    """SYSTEM plus Claude's Notes (location, the owner's description, what to look for, what to ignore) inside
    <yard_notes>, the accepted Lessons summary (site["lessons_summary"], birdbrain.lessons: every correction and
    note distilled) inside <lessons_summary>, and the newest corrections word for word inside <corrections>, each
    introduced as being about this camera only. The summary changes only when the owner accepts a new one and the
    lessons only when they correct a visit, so the whole prompt stays cacheable between photos."""
    site = site or {}
    summary = (site.get("lessons_summary") or "").strip()
    notes = []
    if site.get("location"):
        notes.append(f"The camera is in {site['location']}. Use that region's birds and mammals for the date given.")
    if site.get("scene_notes"):
        notes.append("What this camera sees, in the owner's words:\n" + site["scene_notes"])
    if site.get("target_notes"):
        notes.append("What to look for here, in the owner's words:\n" + site["target_notes"])
    if site.get("ignore_notes"):
        notes.append("Things here that move or look like animals but are not:\n" + site["ignore_notes"])
    parts = [SYSTEM]
    if notes or lessons or summary:
        parts.append(OWNER_INTRO)
    if notes:
        parts.append("<yard_notes>\n" + "\n\n".join(notes) + "\n</yard_notes>")
    if summary:
        parts.append(
            "<lessons_summary>\nWhat the owner's corrections and notes at this camera have taught so far, distilled "
            "into points (the newest corrections follow in full):\n" + summary + "\n</lessons_summary>"
        )
    if lessons:
        parts.append(
            "<corrections>\nCorrections the owner made to recent answers at this camera, newest first: yours, or the "
            "Pi's where a line says you weren't asked. Learn from them, especially about what is not an animal here:\n" + "\n".join(lessons) + "\n</corrections>"
        )
    return "\n\n".join(parts)


def user_content(images_b64: list[str], captured_at: datetime, note: str = "", night: bool = False) -> list[dict]:
    when = f"{captured_at:%B %-d, %Y at %-I:%M %p} local time"
    if len(images_b64) == 1:
        text = f"Photo taken {when}."
    else:
        text = (f"These {len(images_b64)} photos are from the same visit, taken a fraction of a second apart "
                f"on {when}. Combine what each one shows (face, breast, wings, tail) into one identification.")
    if night:
        text += (" This is a night infrared frame: grayscale, no color." if len(images_b64) == 1
                 else " These are night infrared frames: grayscale, no color.")
    if note:
        text += " " + note
    blocks = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}} for b in images_b64]
    return [*blocks, {"type": "text", "text": text}]


def ask(
    model: str,
    images_b64: list[str],
    captured_at: datetime,
    lessons: list[str] | None = None,
    site: dict | None = None,
    note: str = "",
    night: bool = False,
) -> tuple[Sighting | None, dict]:
    """(answer, call details). The answer is None when the model declined or didn't finish: a refusal, an answer
    cut off at max_tokens, or output the SDK couldn't parse into a Sighting (it raises before stop_reason can be
    checked). Those escalate like a refusal; API errors (timeouts, 5xx) are left to the caller.
    The details' "model" is the model that actually answered: with the server-side fallback, Sonnet's refusals
    can be answered by another model. Haiku 5.5 has no fallback, so the option is only sent for Sonnet.
    The system prompt is the same from one call to the next (until the owner edits a note or corrects a visit),
    so it's marked for prompt caching; the photo and the date come after it and never are."""
    fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if model == SONNET else {}
    try:
        response = client().beta.messages.parse(
            model=model,
            max_tokens=4000,
            **fallback,
            output_config={"effort": "low" if model == HAIKU else "medium"},
            system=[{"type": "text", "text": system_prompt(lessons, site), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_content(images_b64, captured_at, note, night)}],
            output_format=Sighting,
        )
    except ValidationError as e:
        return None, {"model": model, "stop_reason": "unparsable", "error": error_text(e)}
    usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    for key in ("cache_read_input_tokens", "cache_creation_input_tokens"):
        if (n := getattr(response.usage, key, None)) is not None:
            usage[key] = n
    if response.stop_reason in ("refusal", "max_tokens") or response.parsed_output is None:
        return None, {"model": response.model, "stop_reason": response.stop_reason, **usage}
    return response.parsed_output, {"model": response.model, **usage}


def error_text(e: BaseException) -> str:
    """An exception as one short line for raw_json: its type and the start of its message."""
    return f"{type(e).__name__}: {e}".splitlines()[0][:300]


def needs_second_look(s: Sighting | None, confirmed: set[str] = frozenset()) -> bool:
    """Escalate anything short of a confident answer about an actual animal, except a medium answer
    naming a species already confirmed here several times (db.confirmed_species): on 2026-10-27 Sonnet
    agreed with every such Haiku answer, while the wrong Haiku guesses were all new names.
    A low-confidence guess at a second animal in the photo gets the second look too. "No animal" never does,
    whatever its confidence: until 2026-11-17 a low one went to Sonnet (something in the photo might be an
    animal), but against the owner's check of every stored photo the 31 such second looks found no animal
    (Sonnet agreed 30 times and made one up) while costing most of the bill. A low "no animal" still waits for
    the owner (identify's needs_review), who is the second look now."""
    if s is None:
        return True
    if s.visitor == "none":
        return False
    if any(a.confidence == "low" for a in s.also):
        return True
    if s.confidence == "high":
        return False
    return not (s.confidence == "medium" and s.species in confirmed)


def local_disagrees(s: Sighting, guess: dict | None) -> str | None:
    """The local classifier's first guess when it names a different species than Claude, else None. A generic
    label agrees with a species ending in it ("Raccoon": Common Raccoon), as in db.classifier_report."""
    top = (guess or {}).get("top") or []
    if not top or not s.species:
        return None
    name, said = top[0]["name"].casefold(), s.species.strip().casefold()
    if name == said or name.endswith(" " + said):
        return None
    return top[0]["name"]


def local_confirms(s: Sighting, guess: dict | None, confirmed: set[str]) -> bool:
    """Whether the local classifier on Haiku's circle backs Haiku's answer strongly enough to stand without
    Sonnet: one bird of a species confirmed here, no other animals, the same species at the tight look's bar
    (classifier.GATE_MIN_SCORE_TIGHT) and mostly on local species. Only the circle's square is judged, the wide
    view (63-70% right in the 2026-11-04 study) never is. Visits 1024 and 1027 (2026-11-06) were juncos that
    BioCLIP named at 0.995 and 0.996 on the circle, but the tight look never ran and Claude was asked."""
    from . import classifier  # imported late: the model code stays out of the identify prompt's import path
    top = (guess or {}).get("top") or []
    if not top or s.visitor != "bird" or not s.species or s.count != 1 or s.also or s.species not in confirmed:
        return False
    return (local_disagrees(s, guess) is None and top[0]["score"] >= classifier.GATE_MIN_SCORE_TIGHT
            and classifier.local_enough(guess))


def identify(
    jpeg: bytes,
    captured_at: datetime,
    crop=None,
    lessons: list[str] | None = None,
    extra_frames: list[bytes] = (),
    site: dict | None = None,
    confirmed: set[str] = frozenset(),
    local_check: Callable[[dict | None], dict | None] | None = None,
    night: bool = False,
) -> Result:
    """Haiku looks at the best frame; if unsure, Sonnet gets that frame plus the next-best burst frames.
    `local_check(circle)` is the local classifier on Haiku's circle (full-frame fractions), asked only when a
    medium answer about a confirmed species would skip Sonnet: if it names a different species, Sonnet is asked
    anyway (2026-11-02: three such skips in one morning were wrong, juncos called a House Finch and a
    chickadee, while BioCLIP on the circle said junco). Its guess is kept as raw["classifier"].
    `night`: the frame is infrared, which the prompt says. `confirmed` doubles as the yard's names for putting
    bird names in their official spelling (canonical_species), before the confirmed check and the stored answer.
    The result's model is the one that answered (a fallback model when Sonnet's refusal was passed on)."""
    known = sorted(confirmed)
    image_b64 = prepare(jpeg, crop)
    sighting, meta = ask(HAIKU, [image_b64], captured_at, lessons, site, night=night)
    if sighting is not None:
        canonical_species(sighting, known)
    raw = {"haiku": {**meta, "answer": sighting.model_dump() if sighting else None}, "lessons": len(lessons or [])}
    model, escalated = meta.get("model") or HAIKU, False
    second = needs_second_look(sighting, confirmed)
    if not second and needs_second_look(sighting):
        guess = local_check(frame_circle(sighting, crop)) if local_check else None
        if guess:
            raw["classifier"] = guess
        if other := local_disagrees(sighting, guess):
            raw["local_disagreed"] = other
            second = True
        else:
            raw["skipped_sonnet"] = "confirmed species"
            if guess and guess.get("top"):
                raw["local_agreed"] = True
            if local_confirms(sighting, guess, confirmed):
                sighting.confidence = "high"  # two independent looks agree: the owner shouldn't see "medium"
    elif (second and local_check and sighting is not None and sighting.confidence == "low" and sighting.circle
          and sighting.visitor == "bird" and sighting.species in confirmed):
        # A guess Haiku wasn't sure of, at a species confirmed here: BioCLIP on Haiku's circle can settle it.
        guess = local_check(frame_circle(sighting, crop))
        if guess:
            raw["classifier"] = guess
        if local_confirms(sighting, guess, confirmed):
            second = False
            raw["skipped_sonnet"] = "confirmed species"
            raw["local_agreed"] = raw["local_confirmed"] = True
            sighting.confidence = "high"
    unsettled = False  # Sonnet was asked and gave no answer, so whatever Haiku said stands unchecked
    if second:
        images = [image_b64, *(prepare(f, crop) for f in extra_frames)]
        try:
            second, meta2 = ask(SONNET, images, captured_at, lessons, site, night=night)
        except Exception as e:
            # The second look failed (a 529 or a timeout past the SDK's retries). Haiku's answer is still good,
            # so keep it and send the visit to review rather than lose it.
            second, meta2 = None, {"model": SONNET, "error": error_text(e)}
        if second is not None:
            canonical_species(second, known)
        raw["sonnet"] = {**meta2, "frames": len(images), "answer": second.model_dump() if second else None}
        if second is not None:
            sighting, model, escalated = second, meta2.get("model") or SONNET, True
        else:
            unsettled = True
    if sighting is None:
        sighting = Sighting(visitor="other", species=None, count=0, confidence="low", notes="Model declined to answer",
                            circle=None, also=[])
    also = also_rows(sighting, crop)
    # Low answers wait for the owner, "no animal" included: low there means something might be an animal.
    needs_review = unsettled or sighting.confidence == "low" or any(a["confidence"] == "low" for a in also)
    if circle := frame_circle(sighting, crop):
        raw["circle"] = circle
    if also:
        raw["also"] = also
    return Result(sighting, model, escalated, needs_review, raw)


def unanswered(error: BaseException) -> Result:
    """Claude couldn't be asked at all (the API down, unreachable or timing out past the SDK's retries, or an
    unexpected error on the way): the visit is kept as "other" for the owner's review instead of being lost. It
    counts as a Haiku visit for the daily budget, since Haiku is always the first call."""
    s = Sighting(visitor="other", species=None, count=0, confidence="low",
                 notes="Claude couldn't answer (an error, not a refusal); please check the photo.", circle=None, also=[])
    return Result(s, HAIKU, escalated=False, needs_review=True, raw={"error": error_text(error)})


LOCAL_MODEL = "yolox-tiny"


def settled_locally(det: dict) -> Result:
    """Gate mode: the local detector found nothing, so Claude isn't asked."""
    notes = "Local detector found no animal; Claude was not asked."
    s = Sighting(visitor="none", species=None, count=0, confidence="medium", notes=notes, circle=None, also=[])
    return Result(s, LOCAL_MODEL, escalated=False, needs_review=False, raw={"detector": det, "skipped_claude": True})


def settled_by_presence(check: dict, det: dict | None, rain: float | None = None) -> Result:
    """Gate mode of the local animal check (birdbrain.presence): it judged the frame empty, so Claude isn't
    asked. Stored as a false trigger for the owner's daily review. `rain` (watch.rain_on_water's score limit): the
    check didn't call the frame empty, but it scored low and nothing new showed on land, so it is taken for rain or
    ripples on the water (calls.settled_by "rain")."""
    if rain is None:
        notes = (f"Pi animal check found nothing (score {check['score']:.3f}, threshold {check['threshold']:.3f}); "
                 "Claude was not asked.")
    else:
        notes = (f"Taken for rain or ripples on the water: nothing new showed on land and the Pi animal check scored "
                 f"it {check['score']:.3f} (under {rain:.2f}); Claude was not asked.")
    s = Sighting(visitor="none", species=None, count=0, confidence="medium", notes=notes, circle=None, also=[])
    raw = {"presence": check, "skipped_claude": True, **({"detector": det} if det is not None else {}),
           **({"settled_by": "rain", "rain": {"score_max": rain}} if rain is not None else {})}
    return Result(s, check["model"], escalated=False, needs_review=False, raw=raw)


# What the tight look's square was drawn around, by the finder that pointed at it (birdbrain/finder.py); the
# Motion detector's wording is also the one for visits from before the chain.
TIGHT_WHERE = {"motion": "around the patch that moved", "blob": "around the crowd counter's outline",
               "yolox": "around the box a small object detector drew",
               "search": "around a patch that moved, found by searching the whole burst"}


def settled_by_classifier(guess: dict, pick: tuple[str, str], check: dict | None) -> Result:
    """Gate mode of the local species classifier: a confident daytime guess of a species already settled here
    names the visit, and Claude isn't asked. It can't count or see a second kind of animal."""
    species, visitor = pick
    score = guess["top"][0]["score"]
    look = f" on a tight look {TIGHT_WHERE.get(guess.get('finder'), TIGHT_WHERE['motion'])}" if guess.get("crop") == "motion" else ""
    notes = (f"Named on the Pi by the BioCLIP 2 species check ({score:.0%} sure{look}); Claude was not asked, "
             "so the count and any other animals weren't checked.")
    s = Sighting(visitor=visitor, species=species, count=1, confidence="high", notes=notes, circle=None, also=[])
    raw = {"classifier": guess, "skipped_claude": True, "settled_by": "classifier",
           **({"presence": check} if check else {})}
    return Result(s, guess["model"], escalated=False, needs_review=False, raw=raw)


PI_ONLY_MODEL = "bioclip-presence"  # presence.MODEL_NAME: the Pi animal check's score decided both results below


def settled_by_pi_only(verdict: dict, check: dict | None) -> Result:
    """Pi only "on" (pi_only.mode): Claude is not asked and nothing on the Pi could name the frame (birdbrain.pi_only's
    verdict "held" or "empty"; a "named" one goes through settled_by_classifier). Held: stored as "other", which
    always waits for the owner in the review queue and is hidden from visitors until they name it. Empty: a false
    trigger, like one the Pi animal check judged empty."""
    score = verdict.get("score")
    scored = f"scored it {score:.3f}" if score is not None else "gave no verdict"
    if verdict["verdict"] == "held":
        notes = (f"Held for you: the Pi animal check {scored}, so something is probably there, but the BioCLIP 2 "
                 "species check could not name it and Claude is switched off (Settings > Pi checks).")
        s = Sighting(visitor="other", species=None, count=0, confidence="low", notes=notes, circle=None, also=[])
    else:
        notes = (f"Filed as a false trigger: the Pi animal check {scored} (under the {config.PI_ONLY_HOLD_SCORE:.2f} "
                 "that holds a frame for you), nothing could be named, and Claude is switched off (Settings > Pi checks).")
        s = Sighting(visitor="none", species=None, count=0, confidence="medium", notes=notes, circle=None, also=[])
    raw = {"skipped_claude": True, "settled_by": "pi_only", "pi_only": verdict, **({"presence": check} if check else {})}
    return Result(s, (check or {}).get("model") or PI_ONLY_MODEL, escalated=False, needs_review=False, raw=raw)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m birdbrain.identify photo.jpg [more.jpg ...]")
    from . import db  # the CLI uses the same Settings and lessons as the live pipeline

    with db.session() as conn:
        db.init_db(conn)
        site, lessons = db.prompt_site(conn), db.recent_lessons(conn)
    for path in sys.argv[1:]:
        result = identify(open(path, "rb").read(), datetime.now(), config.CROP_ROI, lessons, site=site)
        print(path)
        print(json.dumps({"answer": result.sighting.model_dump(), "model": result.model,
                          "escalated": result.escalated, "needs_review": result.needs_review,
                          "calls": result.raw}, indent=2))


if __name__ == "__main__":
    main()
