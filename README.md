# Birdbrain

A backyard birdbath camera that spots visitors and identifies them with Claude, then shows them on a website on your home network: latest visitors, species, stats, and a Live tab with the camera's view right now.

![The home page: the latest visitor with the spot where it was found circled, a live view of the bath, today's visitors and the newest visits](docs/screenshots/home.jpg)

<table>
<tr>
<td width="50%"><img src="docs/screenshots/visit.jpg" alt="A visit page: a Steller's Jay circled on the rim, Claude's answer and notes, and the steps that decided it"><br><b>Every visit</b> shows the photo (with the Pi animal check's view and the motion zone that took it drawn on), where the animal was spotted, and each step that decided it: motion zone, local detector, Claude Haiku, the local BioCLIP 2 guess.</td>
<td width="50%"><img src="docs/screenshots/species.jpg" alt="A species card for Steller's Jay with a reference photo, description, behavior notes, three local recordings and a monthly chart"><br><b>Species cards</b> with a reference photo, behavior notes, songs and calls recorded nearby, and when the species is usually around in your county.</td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/stats.jpg" alt="The stats page: visits per day and by hour, top visitors, new species and scorecards for the Pi animal check and the BioCLIP 2 species check"><br><b>Stats</b>: visits by day and hour, top visitors, new arrivals, how the weather lines up with visits, and scorecards that show how well the Pi animal check and the BioCLIP 2 species check would do without Claude.</td>
<td width="50%"><img src="docs/screenshots/about.jpg" alt="The About page: a diagram of the whole pipeline from camera to the owner"><br><b>How it works</b>, built into the site: the trip from splash to photo at a glance, the zones over the live view, what learns from your corrections, and credits for every outside source.</td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/ntfy.jpg" alt="Phone push alerts from the ntfy app: New species Steller's Jay and New species American Crow, each with the photo"></td>
<td width="50%"><b>Phone alerts</b> through the free <a href="https://ntfy.sh">ntfy</a> app, with the photo attached: a species seen for the first time, any raccoon or possum, and birds showing up outside their usual season. Quiet hours and each kind of alert are set on the Settings page.</td>
</tr>
</table>

- A cheap Wi-Fi camera watches the birdbath.
- Motion on the rim (not ripples in the water) triggers a burst of photos.
- Claude Haiku identifies the visitor from the sharpest photo. If it isn't sure which animal it is, Claude Sonnet takes a second look at three photos. If it's still unsure, the visit waits for you on the Review page (so does a doubtful "nothing there", which is not sent to Sonnet). An animal Claude can't put a name to ("Other": a cat, a person, a deer) always waits there first and stays hidden from guests (read-only mode) and the public copy, unless you relabel it as a bird or mammal.
- When you correct a mistake, your correction is shown to Claude on future photos, so it learns your birdbath's quirks.
- Did it miss an animal? Circle it on the visit page and ask the Pi's own model what's in the circle (free); only if the Pi isn't sure, ask Claude Haiku, then Sonnet, about just that part of the photo.
- Phone alerts come through [ntfy.sh](https://ntfy.sh), a notification service that takes minutes to set up: install the free ntfy app, subscribe to a topic name you make up, and put the same name on the Settings page. No account or server needed, and the free tier allows 250 notifications a day, far more than a birdbath sends.

> **A note on Claude tokens:** a big part of this project is spending as few Claude API tokens as possible. Claude is very good at naming birds, but most motion at a birdbath is rain, leaves and ripples, and on busy days nearly every call was an empty frame. So the work is steadily moving onto a stronger local model running on the Pi itself: [BioCLIP 2](#bioclip-2-species-check) already decides whether anything is there at all (the [Pi animal check](#pi-animal-check), which keeps empty frames off Claude) and makes its own species guess on every visit (the BioCLIP 2 species check), scored against Claude's answers (25 of the first 28 birds right on its first guess). The goal is for the Pi to name the everyday visitors by itself and to save Claude for the hard cases: new species, odd angles, night visitors and anything the Pi animal check and the BioCLIP 2 species check aren't sure about.

## What you need

| Part | Notes |
|---|---|
| Camera with RTSP | Tested with a Wyze Cam v3 (~$30) flashed with [Thingino](https://thingino.com) open firmware (no soldering: SD-card installer from [wltechblog/thingino-installers](https://github.com/wltechblog/thingino-installers)). Any camera with an RTSP main stream and a smaller substream should work. |
| Always-on computer | A Raspberry Pi 4 (2 GB+) on your network runs the watcher and the website. A Mac or Linux PC works for trying it out. |
| Anthropic API key | Pay-as-you-go. A typical backyard costs a few dollars a month (see below). |
| Software | Python 3.11+, [uv](https://docs.astral.sh/uv/), ffmpeg. |

<details>
<summary>Set it up with Claude Code</summary>

Install [Claude Code](https://claude.com/claude-code), clone this repo, run `claude` inside it, and paste the prompt below. Claude walks you through setup one checkpoint at a time and checks each before moving on.

```text
Help me set up Birdbrain, a backyard birdbath camera, from this repo. Read README.md, .env.example
and scripts/deploy.sh first, and use only the settings, scripts and commands they describe.

Work through these checkpoints in order. Ask me ONE question at a time, wait for my answer, and
verify each checkpoint before moving on. If a check fails, help me fix it before continuing.

1. Camera: which model is it, and is Thingino (or another firmware with RTSP) already flashed?
   If not, point me at the flashing notes in the README's "What you need" table and wait.
2. Camera access: ask for its hostname or IP, RTSP port and user. Ask me to type the RTSP
   password into .env myself, or write it there without ever printing it back. Create .env from
   .env.example, set CAM_HOST, RTSP_PORT, RTSP_USER, RTSP_PASS and the stream paths, then verify
   with scripts/snap.sh main and scripts/snap.sh sub and show me the frames.
3. Where it runs: a Raspberry Pi (which model, how much RAM, free disk) or a Mac/PC to try it
   out first. Check Python 3.11+, uv and ffmpeg are installed, then run uv sync. For a Pi, ask
   for the SSH user and address, confirm key-based ssh works, and set DEPLOY_HOST and DEPLOY_USER.
4. Claude API: walk me through the README's "Set up the Anthropic API key safely" section
   (prepaid credits, auto-reload off, a key just for Birdbrain). I paste it into .env as
   ANTHROPIC_API_KEY; never echo it.
5. Try it locally: start the website and the watcher (README "Try it locally") and confirm the
   site loads.
6. Aim and calibrate: follow the README's "Aim and calibrate". Help me place the camera, run
   birdbrain.calibrate on a fresh frame, look at the preview, and copy the values that fit
   (MOTION_RING, MOTION_SPOTS, CROP_ROI, optionally GROUND_ZONE) into .env.
7. Deploy (Pi only): run scripts/deploy.sh, then check that birdbrain-web and birdbrain-watch are
   active and read the watcher's journalctl output for errors. Make .env edits on this machine
   and redeploy, never by editing the copy on the Pi.
8. Optional extras, offering each and skipping any I decline: ntfy phone alerts, XC_API_KEY
   (xeno-canto sounds), INAT_PLACE_ID for my county (the .env.example comment shows how to look
   it up), SITE_LAT and SITE_LON, SITE_URL, and ADMIN_PASSWORD for read-only mode.
9. Finally, point me to Claude's Notes on the site to describe what the camera sees, and tell me
   what to check after the first rain or first visitor.

Never commit .env or anything with my address, passwords or keys.
```

</details>

## Set up the Anthropic API key safely

1. Create an account at [console.anthropic.com](https://console.anthropic.com) and add **prepaid credits**. About **$20** is plenty to start.
2. **Turn auto-reload off.** Then a leaked key can never spend more than what's left on the balance.
3. Create an API key for Birdbrain only. A key that doesn't expire is fine here, because the small prepaid balance is what limits your exposure.
4. Put the key in `.env` (below), never in code, chat, or a commit.

Cost per photo is tiny: Haiku on a cropped photo is about $0.00015; a Sonnet second look with three photos is under a cent. `MAX_CALLS_PER_DAY` (default 500) is a hard daily cap.

## Install

```bash
git clone <this repo> birdbrain && cd birdbrain
uv sync
cp .env.example .env      # then edit .env: camera address and password, API key, Pi address
```

Check the camera stream:

```bash
scripts/snap.sh main      # saves a full-resolution frame to snapshots/
```

Try it locally:

```bash
uv run uvicorn birdbrain.web.app:app --port 8000      # the website: http://localhost:8000
uv run python -m birdbrain.watch                       # the watcher (Ctrl-C to stop)
```

## Aim and calibrate

1. Mount the camera 2 to 3 feet from the bath, above it and angled down 30 to 45 degrees. That shows the whole rim, makes the water reflect sky instead of your house, and keeps moving background out of view.
2. Draw the areas to watch and to send to Claude, and check them on a real frame:

   ```bash
   uv run python -m birdbrain.calibrate preview.jpg --ring cx,cy,orx,ory,irx,iry --crop x,y,w,h --spots cx,cy,rx,ry
   ```

   Green is watched for motion (the rim, plus spots like rocks birds land on). Orange is what Claude sees. Adjust until they fit, then copy the values into `.env`.
3. Optional: watch the ground around the bath too, for critters passing by that never climb onto it. Add `--ground "x,y;x,y;x,y;..."` (the corners of the area, as fractions of the frame) to the command above. Blue is the ground zone (the bath itself is left out) and yellow is what Claude sees for ground visits (the box around the zone, or `--ground-crop x,y,w,h`). Leave out shrubs and plants that sway and the camera's clock overlay. Save the values as `GROUND_ZONE` (and `GROUND_CROP` if you set one) in `.env`. See [The ground zone](#the-ground-zone) below for how it avoids false alarms.
4. After that the zones look after themselves. Twice a day (10:30 and 14:30 by default; change or turn off under **Settings > Zones**) the watcher spends about a minute studying the bath and takes the middle value of each pixel, so ripples, drifting leaves and birds drop out. If the camera has shifted a few pixels, every zone moves with it; a big move is only reported, since that needs a fresh hand calibration. Then each rock spot moves back onto its rocks, which by day are dark against the sky reflected in the water. **Recalibrate now** runs it right away, every run is listed with a before/after picture, and **Undo** takes a change back, and you can drag any zone by hand. It only runs by daylight. The adjusted zones live in the database, not `.env`, so redeploying never undoes them; editing the zones in `.env` by hand makes those the starting point again.
5. Open **Claude's Notes** on the website and describe your setup in three boxes: what the camera sees, what to look for (the visitors you expect and their sizes), and what to ignore (a branch that sways, rocks poking out of the water, a cord). **Refine with Claude** tidies them into short lines. Claude reads this with every photo. You can see exactly what it's told at the bottom of that page, along with the lessons from your corrections. Only the newest 15 lessons go into the prompt word for word, so the page also keeps a **Lessons summary**: Claude (Sonnet, about a cent) reads every correction and note you ever saved and distills them into short points that go with every photo for good. A draft is made on its own after every 10 new notes (a pop-up asks you to review it the next time you open the site as admin), or press **Distill now**; nothing changes until you read it, edit it if you like, and press Accept. The zones (where the camera watches, and the crop Claude is sent) are set only on **Settings > Zones**; Claude's Notes shows them with a link there.

## The four steps a photo goes through

Every photo meets four components in this order. The website says the same thing in the same words on the Review tab ("What trains what?"), each visit's "What this photo trains" box and the About page. The Review tab is the owner's one to-do list: visits Claude was unsure about, false triggers to check and visits nobody has confirmed yet, each a chip at the top, and Confirm always moves on to the next one still to do.

1. **Motion detector** (OpenCV frame differencing on the camera's small stream). Takes a burst of photos when enough pixels change inside the zones for 3 frames in a row. It can't be trained; you control it with the zones (Settings > Zones) and the thresholds.
2. **Pi animal check** ("Anything there?": BioCLIP 2 turns the dashed box into an embedding (like a fingerprint), and a small yes/no scorer judges it). On "no", the photo goes to False triggers and Claude isn't asked. It *is* trained, from your labels: Confirm labels a photo empty, picking an animal labels it animal, and your labels count 3 times as much as Claude's. It retrains about a minute after labels change. Notes, names, circles on an empty photo and the Ask BioCLIP 2 button don't train it.
3. **BioCLIP 2 species check.** Names the animal on the Pi without Claude, only by day, with a top guess of at least 93%, at least half the belief on local species, a species settled here (3 or more visits Claude was sure of or you labelled; visits it named itself count once you've checked them) and one animal in view. It isn't trained (BioCLIP 2 never changes); confirming and correcting visits grows the settled list.
4. **Claude** (Haiku, with Sonnet for a second look). Gets the photo only when the BioCLIP 2 species check didn't settle the visit, plus all of Claude's Notes: the Your yard boxes, the Lessons summary and the newest 15 lessons word for word. Not trained. A Note for Claude describing each numbered circle becomes a lesson; circles alone don't.

## Keeping rain and leaves cheap

Rain and wind can trigger motion every few seconds. Three things keep that cheap:

- **Backoff (always on):** each false trigger in a row doubles the wait before the next try (20 s, 40 s, ... up to 5 minutes), and a real visitor resets it. Motion during a backoff still gets a free look on the Pi from the [Pi animal check](#pi-animal-check), and only goes to Claude if it finds an animal.
- **Birds in the water:** besides the rim, the open water is watched with a stricter rule: one solid, bird-sized blob that stays put for over half a second. Ripples and raindrops never qualify, and anything that does is checked by the Pi animal check before Claude. This zone sleeps at night (nothing flies in to land after dark).
- **Pi animal check:** BioCLIP 2 on the Pi decides whether anything is there before Claude is asked (see below). An earlier object detector (YOLOX-tiny) was retired in its favour.

## Species card facts

Each species card keeps a pool of 10 to 15 short "hook" facts (each with a one or two word lead shown on its tile, which the code checks against the fact), written by Claude Sonnet in the same call as the behavior notes, from the whole Wikipedia article (about 3 cents per species, once when the card is built and again at its monthly refresh). The facts are spread over topics: migration, size and weight, song, calls, behavior, colors, how the sexes differ, rivals and flock mates, lookalikes, food, nesting, lifespan, the name, numbers. The code drops blanks, runaway sentences, repeats of a note or of an earlier fact, a fourth fact on one topic and anything past 15, and a monthly refresh that comes back with fewer facts keeps the bigger pool.

The pages show a few of the pool at a time and rotate them, so the same bird does not always come with the same facts: the species page shows 4 tiles and the home page 3 facts about the latest visitor at the bottom of the Today panel (from the cached card only, it never fetches; the box hides itself when the visitors list needs the room, and on phones). The ones on show move on every 10 minutes, and on the home page with every new visit too; facts on the same topic are not shown together when there are enough others.

A newly discovered species gets its full pool automatically, when its card is built. For cards you already have:

```bash
uv run python -m birdbrain.species_info --facts --dry-run   # list the cards with fewer than 10 facts
uv run python -m birdbrain.species_info --facts             # fill them (--redo for all, --name "House Finch" for one)
```

## BioCLIP 2 species check

A second small model guesses each bird's species on the Pi, so you can see whether birds could one day be named without Claude. It's [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) (Imageomics Institute, MIT), with its image encoder converted to an 8-bit ONNX file (300 MB) and its names precomputed for every species in the eBird list; set `CLASSIFIER_RELEASE_URL` in `.env` to the folder URL where the model files are hosted (only needed once; without it, and with the files missing, the classifier logs a clear message and stays off, and you can copy the files into the data folder's `models` directory instead). It downloads itself into the data folder the first time it's needed (checked by SHA-256), takes about 6 seconds per photo on a Pi 4 and uses about 400 MB of RAM. Guesses are limited to birds reported to iNaturalist in your `INAT_PLACE_ID` (the list is cached and refreshed monthly).

In **gate** mode (the default, `CLASSIFIER=gate`) it names a visit itself, without asking Claude, when it is sure: daytime only, mostly on local species, a species already settled in your yard (3 or more visits Claude was sure of or you labelled), and only one animal in view (the Pi counts separate changes from the empty scene just before the motion, in colour so that a grey squirrel or a grey-blue jay standing on the pale rim stays one animal rather than a head and a tail, ignoring the open water; a group goes to Claude, which counts it and names any other kind; `GROUP_GAP` sets how close two changes can be and still count as one, `COUNT_COLOR=0` counts in grey). It takes up to two looks. The first look reuses the Pi animal check's embedding of the whole bowl, so it costs nothing, and names the visit from a first guess of at least 80% (`GATE_MIN_SCORE_BOWL`). That wide view is the weak spot (on 197 real visits its first guess was right 63 to 70% of the time, against 92 to 97% on a tight square around the bird), so when it falls short the Pi takes one tight look at a square around the patch that moved (the same circle from the motion described below, about 6 s more on a Pi 4, only on visits the first look didn't name) and names the visit from a first guess of at least 90% there (`GATE_MIN_SCORE_TIGHT`). "Mostly on local species" counts the top guess's close relatives elsewhere (the same genus, or a name ending in the same kind, such as "... Squirrel"): the model knows every species on Earth, and a clear photo of a gray squirrel spreads much of its belief over squirrels of other continents. No patch of motion, night, or a group: straight to Claude. Those visits show a "pi named" pill (a tight look adds a "tight look" pill); correct any it gets wrong. Everything else goes to Claude. With `CLASSIFIER=shadow` it only records its top 3 guesses and Claude (or your correction) is always the label. Each visit page shows the guesses under "How it was decided", and the Stats page scores them against the final labels, overall and species by species. To score the visits you already have:

```bash
uv run python -m birdbrain.classifier --backfill            # every real visit without a guess yet
uv run python -m birdbrain.classifier --backfill --limit 50 # just the newest 50
```

**Pi only** (`birdbrain/pi_only.py`) answers the question "could Claude be switched off?". The switch is on Settings > Pi checks, under step 3 (Claude): On, On keeping score, or Off; the watcher follows it within 15 seconds. `PI_ONLY` in `.env` (off, shadow or on) only sets the mode until you pick one there. For every photo that goes to Claude, the Pi also works out what it would do alone, from what it already has in hand: name the visit when the tight look reaches a lower bar (`PI_ONLY_MIN_SCORE`, default 0.75, a species settled here), hold the photo for you when nothing names it but the Pi animal check scores `PI_ONLY_HOLD_SCORE` (default 0.9) or more, or file it as a false trigger. With "On, keeping score" (`PI_ONLY=shadow`, the default) that verdict is only stored beside Claude's answer and scored on the Stats page ("Pi only (shadow)") and on each visit page; nothing changes. With Claude "Off" (`PI_ONLY=on`) the Pi acts on it and the watcher never asks Claude: held photos wait in the review queue as "Other", hidden from visitors until you name them, which is also how a species new to the yard or a night visitor arrives (the Pi names neither on its own, and sends no alert for them). Plain "On" (`PI_ONLY=off`) does neither. The Ask buttons and species cards still use Claude when you press them. While Claude is off, no Lessons summary is drafted on its own and a draft already waiting doesn't pop up; your notes are saved, and switching Claude back on in Settings drafts from everything saved meanwhile (at least 10 new notes, as always). **Distill now** still works.

In gate mode the guess made before Claude (the "first look", from the Pi animal check's own view of the photo) is kept when it didn't name the visit, with the reason (`raw_json.calls.classifier_gate`), and the visit page shows it as a step before Haiku; a tight look that didn't name it either is kept the same way (`raw_json.calls.classifier_tight`, with the circle it looked around) and shown after the first look. When the tight look names the visit, it is the stored guess (`raw_json.calls.classifier`, crop "motion") and its circle is the visit's, with the first look kept beside it. The guess made afterwards on Claude's circle stays as the scorecard ("second look"). Visits from before this existed can get a first look worked out from their stored embeddings (text side only, no image is read, a few seconds in all; it uses today's settled species, says so, and skips night, Pi-named and Pi-empty visits):

```bash
uv run python -m birdbrain.classifier --backfill-gate --dry-run   # count, write nothing
uv run python -m birdbrain.classifier --backfill-gate             # write them (--limit N, --redo)
```

Training data for later: each tight look's embedding is also kept (like a fingerprint: 768 numbers, about 1.5 KB) in the `embeddings` table, as `tight_vec` for the square around the motion's circle and `circle_vec` for the square around Claude's circle on the final answer (`circle_model` says whether Haiku's or Sonnet's circle). Nothing reads them yet; they are collected so a species model trained on your own yard's photos can be built once there are enough. They are only kept next to the Pi animal check's own embedding of the visit (so not with `CLASSIFIER=off`), are deleted with the visit, and never reach the public mirror. If `CIRCLE_MARGINS` ever holds several margins, the first one's square is the one kept. To make `circle_vec` for older visits from their stored photos (about 6 s each on a Pi 4, progress every 25):

```bash
uv run python -m birdbrain.classifier --backfill-circle-embeddings            # --limit N, --redo
```

It knows mammals too (every iNaturalist mammal, limited to your place's), so squirrels get a species.

The species model says what, not where, so on a visit the Pi named itself it also **circles the animal from the motion** (`birdbrain/motion_circle.py`, plain OpenCV, a fraction of a second on a Pi 4): it compares the photo with the empty scene from just before the motion, matches the exposure, ignores changes that keep the scene's pattern (a patch of sun), leaves out the open water (it mirrors the moving sky; one small, solid patch there still counts, for a bathing bird) and circles the biggest solid patch of change that touches the zone that fired. Two patches of a similar size, or one too big for an animal, give no circle. The circle is stored like Claude's (`raw_json.calls.circle`, with `"pi": true`) and drawn like Claude's (a faded white ring); without one the photo says "Named on the Pi, no circle". `CIRCLE_FROM_MOTION=0` turns it off. For visits named before this existed (the empty view is then the median of the nearest stored photos of the same view and light):

```bash
uv run python -m birdbrain.motion_circle --backfill --dry-run  # say what it would draw
uv run python -m birdbrain.motion_circle --backfill            # store the circles (--limit N, --redo)
```

### Pi animal check

The same model also answers "is anything there?" for every trigger, using a small check trained on your own labelled frames (Claude's answers, your corrections, and frames you mark "Confirm: this is correct" or confirm on the False triggers page). It retrains itself in the background whenever labels change (a few seconds on a Pi 4; the watcher looks for changes every minute, so a correction or confirm counts within about a minute), while triggers keep using the model it already has, so they never wait for it. In **gate** mode (Settings > Pi checks) a frame it judges empty skips Claude and is kept as a false trigger marked "pi only" for you to check; correct any with an animal and it learns from that. Deleting false-trigger photos (the Delete button, which takes only photos you confirmed empty, or the storage limit, which takes confirmed ones first) deletes only the image files: the record stays, and so does what the check learned from it until its view changes (a redo, below, can't re-embed a frame whose photo is gone, so that frame stops training it). It needs at least 10 visitors and 30 empty frames with embeddings before it judges anything. It looks at a square around the whole bowl (the outer rim plus a bird's length above it and beyond each end), so a bird perched on the rim's far left or right is in view; for ground triggers it looks at the ground crop padded to a square. On the visit page this is the dashed box. To embed frames you already have (about 6 s each on a Pi 4):

```bash
uv run python -m birdbrain.presence --backfill
```

Embeddings record which view they were made of. Ones from an older view (before 2026-11-04 the check saw only the middle square of the crop box, which cut off both ends of the rim) don't train or score it. Re-embed them, newest first, with a progress line every 25 frames (frames whose photos are gone are left as they were and counted in the last line). While the redo runs the check is held: gate mode switches to shadow, and the watcher sends no rain probes and picks no burst frames, so a model trained on part of the frames can't skip Claude or drop a probe. Gate comes back only from a complete redo: every frame with a photo redone, then the bursts waiting to be looked through (corrected false triggers, frames you circled) picked by the redo itself, and the check retrained. After a partial run (`--limit`, Ctrl-C, an error, or the process killed) the check stays in shadow (Settings > Pi checks shows it), and rain probes and burst picks stay paused for 3 hours after the run stops (or its last progress line, if it was killed), when the hold lapses; running `--backfill --redo` again finishes the work and puts gate back. If you change the mode yourself meanwhile, your choice stays:

```bash
uv run python -m birdbrain.presence --backfill --redo   # add --limit N to do part of it
```

It looks at the sharpest frame of the burst and, when that one looks empty, at the burst's last frame too (a landing bird is usually in the bowl by then, while sharpness can favour ripples or mulch). The higher score counts, and if only the last frame shows an animal it becomes the photo Claude sees. This adds about 6 s on a Pi 4 to empty-looking triggers; `PRESENCE_LAST_FRAME=0` in `.env` turns it off.

A visitor only teaches it "animal" with a frame that shows the animal inside what the check looks at (the dashed box on the visit page: the square around the bowl, or the ground crop), because one empty-looking crop labelled as an animal would make every empty frame look possible. When you correct a false trigger to an animal, the watcher looks through its saved burst within a few minutes (one visit a minute, about 36 s each on a Pi 4, never during a capture) and trains on the frame that looks most like an animal. You can also pick the frame yourself: the visit page lets you circle on any burst frame, and when your first circle is on another frame than the photo, that frame's dashed box is the example (embedded in the background, about 6 s on a Pi 4, and again whenever you move the circle to another frame and save), provided the circle is mostly inside the dashed box; your pick wins over the automatic one. If no burst frame shows the animal, it trains on the photo only when your circle is mostly inside the dashed box; with no circle, or a circle outside it (a dove whose tail alone dipped into the box), the visit is left out of training. So circle the animal when you correct one. As a backstop, a single visitor that scores far below all the others of its kind (more than 7 times less likely than the next one, with at least 10 of its kind already learned) doesn't set the threshold; a first-of-its-kind visitor, such as the first possum at night, always does. To look through the bursts now instead of waiting:

```bash
uv run python -m birdbrain.presence --pick
```

Set `CLASSIFIER=off` in `.env` to skip the BioCLIP 2 species check and the Pi animal check (both need BioCLIP 2's embedding). The BioCLIP 2 species check hasn't been checked on infrared night photos yet.

### Manual circle and ask

On any visit page (most useful on a false trigger that missed an animal), circle the animal by dragging on the photo (no button to press first; a plain click still opens the full-size photo; on a false trigger, on whichever burst frame shows it best: pick the frame in the filmstrip, or press the play button beside its arrows to watch the burst at 3 frames a second (any click, arrow key or drag on the photo stops it); the **Auto** button left of play makes every visit with a burst start playing by itself when it opens, remembered per browser and off until you turn it on, and frames with circles show their numbers), and press **Ask BioCLIP 2** under "Manual circle and ask" (the Ask buttons stay dimmed until a circle of your own is on the photo; Claude's dashed circle doesn't count). The BioCLIP 2 species check looks at just the circle's square (a little bigger than the circle) and gives its top 3 with scores, plus the Pi animal check's view of the same square: "Looks like X", "Maybe X", or "BioCLIP 2 didn't find an animal here". It's free, runs on the Pi, and takes 5 to 20 seconds on a Pi 4 (it runs at low priority, one at a time, and the web process lets go of the model after 10 idle minutes). If it isn't sure, **Ask Haiku** (a fraction of a cent) and then **Ask Sonnet** (about half a cent) look at the same square with the usual prompt, Claude's Notes and your lessons. The Pi's guesses each show an iNaturalist reference photo (from the species card if cached, else a one-off photo lookup, never a Claude call) so you can compare markings with your own; tap it for the species card. Each answer has a **Use** button that fills in the correction form; nothing changes until you press Save. Leaving the page with unsaved changes (the form or the circles) asks Save, Discard or Keep editing, in the False triggers pop-up too; a reload or closed tab gets the browser's own prompt. The checks look at the frame your first circle is on (the photo if that frame is gone, or the thumbnail once the photo budget has left only that). Every check is kept with the visit (`raw_json.calls.owner_checks`, with the frame), listed under "How it was decided", and the Claude ones count toward the all-time Claude spend (`db.totals`). Saving an animal on a false trigger is what teaches the Pi: the Pi animal check then trains on that visit as an animal, counted 3 times, from the frame your circle is on. It learns whether an animal is in the dashed box, not where, and no species names.

### The ground zone

With `GROUND_ZONE` set, the ground around the bath is watched for animals walking by. Blowing leaves, rain splashes and changing light are the hard part, so it only counts one sizable blob that stays in view for about half a second and moves at walking pace; a change across the whole zone at once (clouds, headlights, the camera switching to night vision) is ignored.

- **By day** a ground-bird-sized blob is enough, and the local detector looks first: if it sees no animal, the photo is dropped and nothing is stored or sent. Without the detector, daytime ground motion goes to Claude.
- **At night** (infrared) the blob must be about cat-sized, since night visitors are raccoons, possums, cats and the like, and moths at the infrared lights are the usual false alarm. Night ground motion goes to Claude, because the detector hasn't proven it recognizes these animals in grayscale.
- It has its own budget, `GROUND_MAX_CALLS_PER_DAY` (default 100), and its own backoff, so a windy day on the ground never uses up the birdbath's calls or makes the watcher miss a bird at the bath.

Tuning (all optional, fractions of the frame): `GROUND_MIN_BLOB` (day, 0.003), `GROUND_MIN_BLOB_NIGHT` (0.006), `GROUND_DIFF` (20), `GROUND_PERSIST_FRAMES` (8). The visit page says which zone saw the motion and draws it, with the Pi animal check's view (the dashed box), on the photo.

## Optional: night review by a model at home

If another computer on your network runs a vision model behind an OpenAI-compatible server (LM Studio, Ollama, llama.cpp), it can do the daily review for you (`birdbrain/night_review.py`). Set `NIGHT_REVIEW_URL`, `NIGHT_REVIEW_MODEL` and, if the server wants one, `NIGHT_REVIEW_TOKEN` in `.env`. Once a night, between 1 and 6 AM (`NIGHT_REVIEW_HOURS=1-6`), the watcher sends it every photo of each visit nobody has checked and asks whether an animal is there and what kind. It is not asked for a species: that stays with BioCLIP 2.

What it disagrees with goes to **Review > Needs review**, with what it saw on the visit page. What happens when it agrees is set on **Settings > Pi checks**, step 4: *Only flag* (the default) leaves your list as it is, *Clear empties* takes agreed empties off the Review list, including any animal it missed, and *Clear all it agrees with* does the same for real visits, whose species then goes unchecked. It never confirms, corrects or deletes a visit, so the Pi never trains on its answers, and a visit you check meanwhile is left alone. If the computer is off, the watcher tries again every 30 minutes and then the next night. The photos stay on your network.

```bash
uv run python -m birdbrain.night_review --dry-run --limit 10   # ask about the newest 10 now, store nothing
uv run python -m birdbrain.night_review                        # a full run now
```

## Optional: name suggestions for night visits

BioCLIP 2 isn't trusted to name anything at night, so night animals wait for you. [SpeciesNet](https://github.com/google/cameratrapai), a model made for camera traps, can look at every photo of each unchecked night visit once a night and suggest a name (`birdbrain/night_names.py`). An animal in a visit filed as empty, or a different kind of animal than the stored one, sends the visit to **Needs review**; the visit page shows the suggestion with a button to save it. It never names a visit itself.

On the machine that runs the watcher, run `scripts/get_speciesnet.sh` (about 2.5 GB, in its own folder), then set `SPECIESNET_HOME`, `SPECIESNET_COUNTRY` and, in the USA, `SPECIESNET_STATE` in `.env`. It takes about 11 seconds a photo and 1.7 GB of memory on a Pi 5, at the lowest priority, and is frozen while a visit is being captured. A run is put off when less than 2.5 GB of memory is free. The switch is on Settings > Pi checks. To run it now: `python -m birdbrain.night_names --limit 5 --dry-run`.

## Optional: Hailo-8 shadow detector (Raspberry Pi AI HAT+)

A prototype that runs beside the watcher on a Pi 5 with an AI HAT+ (Hailo-8) and keeps score, nothing more: it
never makes visits, never calls Claude and never changes what the Motion detector does. It opens its own connection
to the substream, runs one of the ready-made COCO YOLO models that ship with `hailo-all`
(`/usr/share/hailo-models/yolov8s_h8.hef` by default), follows each detection over frames so one animal is one
event, keeps the last few seconds of frames so an event's arrival shots can be saved, and writes events to its own
database (`hailo_shadow.db` beside `birdbrain.db`) with a few snapshots per event (capped by `HAILO_SNAPSHOT_MAX_MB`)
and a heartbeat file (frame rate, chip temperature). COCO has no squirrel, raccoon or possum class, so it only
answers "is something animal-like there?" plus the raw class; the point is to compare that with Birdbrain's own
labels over a few days before deciding whether it could gate anything.

Setup on the Pi (the system `python3-hailort` package must import; the venv shares the system packages for it):

```bash
sudo mkdir -p /opt/birdbrain-hailo && sudo chown $USER /opt/birdbrain-hailo
rsync -a birdbrain deploy pyproject.toml /opt/birdbrain-hailo/   # or scp from your machine
python3 -m venv --system-site-packages /opt/birdbrain-hailo/venv
/opt/birdbrain-hailo/venv/bin/pip install python-dotenv pillow
cp /opt/birdbrain/.env /opt/birdbrain-hailo/.env && chmod 600 /opt/birdbrain-hailo/.env
sed "s/__USER__/$USER/" deploy/birdbrain-hailo.service | sudo tee /etc/systemd/system/birdbrain-hailo.service
sudo systemctl daemon-reload && sudo systemctl enable --now birdbrain-hailo
```

Then, from `/opt/birdbrain-hailo` with `BIRDBRAIN_DATA=/var/lib/birdbrain`:

- `venv/bin/python -m birdbrain.hailo_detect --status`: fps, last frame age, chip temperature, event counts.
- `venv/bin/python -m birdbrain.hailo_detect --evaluate`: scores every stored visit photo (read-only) against the
  final labels and writes `docs/hailo-shadow-scorecard.md`; `--hef` picks other models to compare.
- `venv/bin/python -m birdbrain.hailo_detect --report --since 24h`: joins the detector's events to the watcher's
  visits by time: visits it saw first (and by how much), events with no visit (possible motion misses, with
  snapshot paths to look at), visits it missed, false triggers it would have left alone.
- `journalctl -u birdbrain-hailo -f` follows it; `sudo systemctl disable --now birdbrain-hailo` stops it.

With the detector's database present, the admin's Stats page gets a "Hailo detector" card (health, a scorecard for
24 h / 3 days / 7 days / all, and the detector-only events with their arrival snapshots); visitors and the public
mirror never see it. Knobs are the `HAILO_*` keys in `.env.example`. `HAILO_VIEW=crop` (the default) looks at the crop box cut from the
substream frame, which found about twice as many visitors as the whole frame on the stored photos; `frame` sees
the ground zone too. The monitors that read the chip temperature with a short-lived `Device()` keep working while
the service holds the device (checked with HailoRT 4.23).

## Photo budget and thinning

All photos (real visits, false triggers and their bursts, thumbnails) share one budget. Visits are never deleted: only photo files shrink, and every visit keeps its thumbnail. Each day after 3 AM the watcher thins real visits older than `PHOTO_FULL_DAYS` to `PHOTO_THIN_EDGE` px, except each species' sharpest `PHOTO_FULL_PER_DAY` photos of the day. Over the budget, or below the disk floor, it frees space in this order: oldest false triggers, more thinning, then the oldest keep only a thumbnail. Favorites (blue star), species covers (yellow star), corrected or annotated visits, first sightings and species seen fewer than `RARE_UNDER` times are never touched.

**Visit clips.** Each real visit also keeps a short video clip (`CLIP_SECONDS`, 5 by default), saved as the camera sends it by the same connection as the burst: nothing is re-encoded, and there is never any sound. Expect about 0.5 MB at night and up to 2.5 MB by day at 1080p. Clips live in the data folder's `clips` directory, outside the photo budget. A public mirror gets a clip only after the person check (`birdbrain/privacy.py`) has looked through it, two frames of every second plus the last one, and seen nobody; a clip with a person, or not checked yet, stays on the Pi while its visit still goes out, and the admin's visit page shows a `clip private` pill with **Make clip public** for false alarms. Each day, clips older than `CLIP_DAYS` (21) are deleted, except those of starred visits (favorites and species covers) and the newest `CLIP_KEEP_PER_SPECIES` (20) of each species, however old; a starred visit's clip is kept on top of those and takes none of the 20 places. The visit page plays the clip (**Play clip** under the photo), cards with one carry a `clip` pill, and the **Clips** chip lists them. A false trigger's clip is kept `CLIP_FALSE_MINUTES` (30, 0 = none) in case you correct the visit to a real animal, then deleted; a night one is kept until `CLIP_NIGHT_UNTIL` o'clock after it (12, noon, so the morning review still has it; 0 = just the minutes). `CLIP_SECONDS=0` turns clips off; `python -m birdbrain.clips --prune --dry-run` shows what pruning would delete.

`.env` keys (all optional; defaults in `.env.example`): `PHOTO_BUDGET_MB` (10000, 0 = none), `PHOTO_THIN` (1), `PHOTO_FULL_DAYS` (90), `PHOTO_FULL_PER_DAY` (2), `PHOTO_THIN_EDGE` (960, 1280 or 1920 = don't thin), `PHOTO_WARN_PCT` (80, phone alert), `RARE_UNDER` (10), `DISK_FLOOR_MB` (5000, 0 = off). **Settings > Storage** shows a usage bar and overrides all of them (the watcher picks changes up within about 10 minutes); its Preview button lists what thinning would do and Run now does it. From a shell: `python -m birdbrain.retention --thin [--dry-run]`. Only one run goes at a time (the watcher's, Run now or the shell command: a lock file in the data folder); the others say it's already running and skip.

## Run it on a Raspberry Pi

Set `DEPLOY_HOST` and `DEPLOY_USER` in `.env`, make sure you can `ssh` to the Pi with a key, then:

```bash
scripts/deploy.sh
```

This copies the code to `/opt/birdbrain`, installs Python packages, copies `.env` (readable only by that user), and starts two services that also start at boot: `birdbrain-web` (the site on port 8000) and `birdbrain-watch`. Photos and the database live in `/var/lib/birdbrain`, separate from the code, so redeploying never touches them. Logs: `journalctl -u birdbrain-watch -f`.

## Weather

When `SITE_LAT` and `SITE_LON` are set, the watcher keeps hourly weather for the bath (temperature, rain, cloud, wind, humidity) in the database, from the day of your first visit on, so visits can be compared with the weather on the **Weather & visits** page (`/weather`, linked from Stats): a diary strip with each day's weather, visitors and species, a chart of rain against visitors per daylight hour, and visitors per hour in rainy vs dry, overcast vs clearer, calm vs windy hours and by temperature, each with its sample size. The page only reads the database, so the public mirror shows it too. It comes from [Open-Meteo](https://open-meteo.com) (free, no key; weather data by Open-Meteo.com, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), the first time shortly after the watcher starts (which fills in the past) and then once an hour in a background thread; a failed fetch is logged and retried an hour later. `WEATHER=off` in `.env` skips it. To fetch by hand:

```bash
uv run python -m birdbrain.weather               # whatever is missing, like the watcher does
uv run python -m birdbrain.weather --backfill    # refetch every day from the first visit (fills humidity and wind on older days)
uv run python -m birdbrain.weather --days 7      # refetch the last 7 days
```

## Guided tour

The first time a browser opens the home page, a short tour points at the latest photo, the eye button that hides circles and zones, today's numbers, the menus (the Live tab among them), the Clips filter (where there are clips) and the species cards. It is the same for everyone, admins included. Whether it has run is remembered in that browser's local storage (`bb_tour_seen`); if storage is blocked it never starts by itself. **Run the tour again** is a button in Settings and on the About page (or open `/?tour=1`). Code: `birdbrain/web/static/tour.js`.

A one-time "what's new" pop-up can announce a new feature to everyone who opens the site (`birdbrain/web/news.py`, `static/news.js`). Each notice has a last day, after which it is no longer sent; before that a browser shows it once and remembers the dismissal in its local storage (`bb_news_<id>`). The tour's step about the same feature counts as having seen it. The current notice (visit clips) shows on a public mirror too.

## Optional: read-only mode for guests

Set `ADMIN_PASSWORD` in `.env` and the site becomes read-only for everyone else: they can browse visits, species, stats and the About page, but can't correct, delete, change settings or ask Claude anything. The Admin button at the top logs you in on that device for 30 days. Leave it blank to keep the site fully open (fine on a home LAN). Before putting the site on the internet, put HTTPS in front of it so the password isn't sent in the clear.

On Android, open the site in Chrome and choose Add to Home screen (or Install app on an https site) for a round app icon; on iOS use Share, Add to Home Screen. The installed app's bottom bar follows the phone's light or dark mode. Android fixes an app's icon and bar colors when it's added, so if you change the icon (or update from a version whose app had a white bottom bar in dark mode), remove the old shortcut and add it again.

## Optional: a public read-only copy

`scripts/push_public.sh` (cron on the Pi, every 5 minutes; one push at a time, never longer than 5 minutes) sends the database and photos to a server running the same code with `BIRDBRAIN_PUBLIC=1`; set `PUBLIC_DEST` and `PUBLIC_KEY` in `.env`. The copy is trimmed to what the public pages read (`birdbrain/mirror.py`: no Claude's Notes, alert topics, your notes on visits or the Pi's training data), and only the photo files it refers to are sent; anything else on the mirror is removed. The mirror exposes no admin features at all: there is no login, and every admin page, setting, correction, Claude or camera call and every change (anything but the friends & family sign-in) answers 404 as if it didn't exist, while its pages carry no admin buttons, links or scripts (`auth.MIRROR_ROUTES` lists the only routes it serves; `tests/test_public_no_admin.py` holds it to that). False triggers and "Other" visits (an animal Claude couldn't name, unless you correct it to one it could) are for the admin only: they and their bursts never go to the mirror, they don't show up in the lists, counts or arrows visitors see, and a visitor on the Pi gets a 404 for their visit pages or burst frames. Your circle checks (the Ask BioCLIP 2 / Haiku / Sonnet answers under "How it was decided") go along by default; **Settings > Public mirror** has a switch to keep them on the Pi, read while the copy is built, so the next push drops them everywhere (every push rebuilds the whole copy). Photos of people never go: `birdbrain/privacy.py` runs the YOLOX-tiny detector (`scripts/get_model.sh`) over each frame and its four quarters, and a visit with a person in any frame, or not checked yet, is left out of the copy (the Pi's own site still shows it, with a `private` pill). When the detector is wrong, an admin can press **Make public** beside the pill after looking at the photos: the scores they cleared are stored with the visit (`visits.public_ok`), and the next push includes it. A new photo for that visit, or a higher score on a re-check, holds it back again; Undo takes it back. The live frame gets the same check; if it fails, the copy keeps its last clean frame. Scores are cached in `privacy.json` in the data folder. `PRIVACY_MIN_SCORE` (0.25) sets how sure the detector must be; check a photo by hand with `python -m birdbrain.privacy check photo.jpg`.

**Who may read the files on the mirror.** The pushes set absolute modes: folders 2770 (setgid), files 660, nothing for anyone else (`--chmod=D2770,F660`, applied on the Pi, so the rrsync lock never sees the option). The files belong to the push user, and the service reads them through its group (`Group=` in `deploy/birdbrain-public.service`), so every pushed file and folder must carry that group. The pushes never send a group (`-rtpz`, not `-a`, which would add `-o` and `-g`; a push user that isn't root couldn't give files away anyway): on Linux a new file or folder takes the group of the folder it lands in when that folder has the setgid bit, else the creating user's own group. So set the tree up once, as root, before the first push, with the push user and the service's group filled in:

```sh
install -d -o pushuser -g servicegroup -m 2775 /var/lib/birdbrain
install -d -o pushuser -g servicegroup -m 2770 /var/lib/birdbrain/images
```

(The data folder stays listable by others; the files in it aren't readable by them. `images/` must be the push user's: rsync sets its mode on every push and can only do that to a folder it owns.) From then on the pushes keep the bit on every folder they make (`images/2026`, `images/2026/11`, each day) and the group follows. Three things undo it: a tree that was created some other way (a push from an old version of the script, a `cp` or `mv` as another user, or the service itself: it never creates `images/` on the mirror for this reason), a `chmod` with a numeric mode on a folder, and a push user whose group differs from the service's over a folder without the bit. Repair a tree once with

```sh
chown -R pushuser:servicegroup /var/lib/birdbrain/images
find /var/lib/birdbrain/images -type d -exec chmod 2770 {} +
find /var/lib/birdbrain/images -type f -exec chmod 660 {} +
```

Each push ends with a self-check: a small listing of the mirror's photo folders (modes only; the rrsync lock allows listing and rsync's listing carries no owner or group), and any folder without `rws` for its group is named on stderr and in the Pi's system log (`journalctl -t push_public`, where a failed push step is logged too). A photo the service can't read shows as a broken image (401 or 500 from `/images/...`) while the pages still load. `rsync --chown=:servicegroup` is not used: rrsync does pass it on (`--groupmap`), but a push user that isn't root can only hand files to a group it belongs to, and when it can't, rsync keeps quiet; the setgid folder works for any push user. Behind the friends & family gate, photos and pages are sent with `Cache-Control: private` and the sign-in redirect with `no-store`, so a CDN in front (Cloudflare caches `.jpg` URLs by default, whatever cookie the request carried) neither keeps a guest's photo for others nor keeps a redirect that would show as broken images to everyone.

### Public mirror in Docker

The `Dockerfile` builds only the mirror (`BIRDBRAIN_PUBLIC=1`, `BIRDBRAIN_BASE=/birdbrain`): Python 3.11, the locked dependencies without OpenCV and ONNX Runtime (the web process never loads them; `tests/integration/test_mirror_image.py` keeps it so), a non-root user (uid 10001) and a health check. `.dockerignore` keeps `.env`, private notes, data and models out of the image. Build on the machine that runs it (a Raspberry Pi is arm64):

```bash
docker build -t birdbrain-mirror .
docker run -d --name birdbrain-mirror --restart unless-stopped \
  -p 127.0.0.1:8000:8000 --group-add <gid of the group that owns the pushed files> \
  -v /srv/birdbrain-data:/data -v birdbrain-state:/state birdbrain-mirror
```

- **Data:** mount the folder the pushes write to at `/data`, read-write: the database is opened in WAL mode, which writes `-wal` and `-shm` files beside it (a `:ro` mount makes the site fail to start with "unable to open database file"). The pushed folders are 2770 and the files 660 for their group, so name that group with `--group-add` (compose: `group_add`); without it the site cannot open the database.
- **Port:** publish on `127.0.0.1` only and put the tunnel or reverse proxy in front (Docker bypasses ufw for a bare `-p 8000:8000`). The app serves at `/` and expects the proxy to strip the `/birdbrain` prefix, as `deploy/nginx-birdbrain.conf` does. A proxy on another address goes in `VIEWER_TRUSTED_PROXIES`, so the real client IP is read from `CF-Connecting-IP`.
- **Friends & family password and invite links:** kept in the `/state` volume (`VIEWER_PASSWORD_FILE`, `VIEWER_INVITE_FILE`). Set them with `docker exec -it birdbrain-mirror python -m birdbrain.web.viewer` (and `... viewer link <site URL>`).
- **Updates:** rebuild the image and recreate the container; the data and state live outside it.
- **Guests counts:** kept in `/state/audience.db`; pass `-e AUDIENCE_TOKEN=...` so the Pi can fetch them (below).

### Guests: who visits the public copy

The mirror counts anonymous page views, visitors (once a day), returning browsers, countries (Cloudflare's `CF-IPCountry`) and clicks on the public buttons (`birdbrain/audience.py`; buttons carry `data-track`, sent by `static/track.js`), and the admin's **Guests** tab on the Pi shows them. No IP address is stored: people are told apart by a hash of address and browser with a salt drawn anew each UTC day. Only requests that came through Cloudflare count, never bots or link previewers, and never the Pi's own site. To leave your own browsers out, open any mirror page once with `?count=no` (`?count=yes` undoes it). Counts are written about once a minute to `AUDIENCE_DB`, which on the mirror must sit outside the pushed data. To connect the two, put the same long random `AUDIENCE_TOKEN` on both, and on the Pi set `AUDIENCE_SOURCE_URL` to the mirror's `/api/audience-counts`; the Pi fetches new counts when the Guests page opens (at most every 2 minutes). Without the token the feed is a 404.

## What stays out of git

Everything specific to your installation stays on your machines (see `.gitignore`):

| Path | What it is |
|---|---|
| `.env` | Camera password, API key, addresses, calibration. Start from `.env.example`. |
| `data/` | The database (visits, your Settings, corrections) and photos. On the Pi: `/var/lib/birdbrain`. |
| `snapshots/` | Test frames from `scripts/snap.sh`. |
| `firmware-backup/` | Your camera's factory firmware backup, if you flashed Thingino. It's unique to that camera; keep a copy somewhere safe. |

The code itself has no addresses, passwords or locations in it.

## Develop

```bash
uv run pytest tests/unit                        # fast feedback, a few seconds; pure tests only
uv run pytest                                   # everything (unit, component, integration); never calls the camera or the API
uv run pytest -n 4                              # the same, in parallel
uv run python -m birdbrain.devseed --reset      # fill the local database with fake visits for UI work
```

Tests are in tiers (`tests/unit`, `tests/component`, `tests/integration`); where a new test goes and what CI runs is in [TESTING.md](TESTING.md).

The code is small: `birdbrain/config.py` (settings from `.env`), `db.py` (all database queries), `identify.py` (Claude calls), `watch.py` (motion and capture), `web/` (FastAPI site with Jinja templates and htmx, no build step).

If you use [Claude Code](https://claude.com/claude-code) to change it: `CLAUDE.md` holds the original author's working notes and decisions, which are specific to their setup. Read it for context, and keep your own setup details in `.env` and Claude's Notes and Settings pages.

## Credits

The Guests page's world map uses country outlines from [Natural Earth](https://www.naturalearthdata.com/) (1:110m, public domain).

The light/dark toggle uses the sun and crescent moon from [Twemoji](https://github.com/jdecked/twemoji) (© Twitter and contributors, [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## License

MIT, see [LICENSE](LICENSE). The BioCLIP 2 model files are MIT (Imageomics Institute) and keep their own license.
