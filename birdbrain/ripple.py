"""Ripple test: is there anything in a burst besides ripples on the water?

Ripples, raindrops and floating leaves make change on the open water and none off it, and never one solid patch. A
bird on the rim, the rocks or the lawn behind the bath makes a solid patch of change off the water (it turns its
head, hops, flicks its tail within the burst's 1.5 s), and a bathing bird makes a solid patch on the water. So the
test measures, across the burst frames against their own median, the biggest solid patch of change off the water and
on it. Under both bars the burst is "ripples" when the water changed and "still" when nothing moved at all (whatever
tripped the Motion detector had gone by the time the burst ran).

It decides nothing alone: the watcher acts on it only for a rim photo the Pi already settled as empty (the Pi
animal check, the rain rule or Pi only), by day or night, and then only keeps that false trigger out of the Review
list (visits.skip_review); it is still stored, with its burst.

Bars first set on 2026-12-09 (off the water 0.00005, on it 0.0002), loosened on 2026-12-11 after a replay on odin
of every rim false trigger since 2026-11-20 with its burst (254 by day, 127 at night) and the real visits (15
false-trigger bursts the owner corrected to an animal, 128 clips sampled like a burst). Only an animal the Pi
animal check missed can reach this test: every clip animal under the bars had scored 1.0 there. Of the ones it
missed, the closest on the rim were a bird by day (2043: a patch of 0.00022 off the water, 2.2x the bar) and a
junco at dawn (1850: 0.00063). The bars take 108 of the daytime false triggers (the old ones 84) and 70 of the
night ones (not tested at night before), none of those animals. The night's rest is mostly rain and insects
glinting in the infrared right in front of the lens: solid patches, so they still wait for Review.

Pure numpy and OpenCV on the decoded frames, a fraction of a second on a Pi.
"""

from __future__ import annotations

import cv2
import numpy as np

from birdbrain import config

WIDTH = 640               # frames are scaled to this width first (the substream's), so bursts of any size agree
DIFF = 25                 # a pixel changed when it differs from the burst's median by this much (gray levels)
LAND_PAD = 1.6            # off the water: the rim's ellipse scaled by this (the land a perched bird stands out
                          # against), minus the open water
OFF_WATER_MAX = 0.0001    # the biggest solid patch off the water must stay under this fraction of the frame
WATER_PATCH_MAX = 0.0003  # and the biggest one on the water under this
WATER_MIN = 0.0003        # the open water changed at least this much (mean fraction): "ripples", else "still"
LIGHT_MAX = 0.35          # more than this fraction of the frame changed at once is a light change: no verdict
RIPPLES, STILL = "ripples", "still"


def masks(shape: tuple[int, int], ring, spots=()) -> tuple[np.ndarray, np.ndarray]:
    """(water, off-water) masks: the open water (the ring's inner ellipse minus the rocks), and the rim, the rocks
    and the band of land around the bath."""
    outer, inner = config.ring_ellipses(ring)
    water = np.zeros(shape, np.uint8)
    config.draw_ellipse(water, inner, 255)
    for s in spots:
        config.draw_ellipse(water, s, 0)
    off = np.zeros(shape, np.uint8)
    config.draw_ellipse(off, outer, 255, scale=(LAND_PAD, LAND_PAD))
    off[water > 0] = 0
    return water, off


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape
    if w != WIDTH:
        frame = cv2.resize(frame, (WIDTH, max(1, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(frame, (5, 5), 0)


def _biggest(changed: np.ndarray, kernel: np.ndarray, knit: np.ndarray) -> float:
    """Pixels in the biggest solid patch of change, once speckle (drops, glints, noise) is dropped and a bird's body
    is knit together."""
    patch = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
    patch = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, knit)
    n, _, stats, _ = cv2.connectedComponentsWithStats(patch, connectivity=8)
    return float(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0.0


def measure(frames: list[np.ndarray], ring, spots=()) -> dict | None:
    """The burst's numbers, as fractions: water (mean share of the open water changed), off_water and water_patch
    (the biggest solid patch of change off and on the water, of the whole frame, in any one frame), light (the most
    of the frame changed in any one frame). None without a ring or 3 frames of one size."""
    if not ring or len(frames) < 3:
        return None
    grays = [_gray(f) for f in frames]
    shape = grays[0].shape
    grays = [g for g in grays if g.shape == shape]
    if len(grays) < 3:
        return None
    water, off = masks(shape, ring, spots)
    w_area, size = max(cv2.countNonZero(water), 1), shape[0] * shape[1]
    median = np.median(np.stack(grays), axis=0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    knit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    water_frac, off_patch, water_patch, light = [], 0.0, 0.0, 0.0
    for g in grays:
        changed = cv2.threshold(cv2.absdiff(g, median), DIFF, 255, cv2.THRESH_BINARY)[1]
        light = max(light, cv2.countNonZero(changed) / size)
        wet = cv2.bitwise_and(changed, water)
        water_frac.append(cv2.countNonZero(wet) / w_area)
        water_patch = max(water_patch, _biggest(wet, kernel, knit) / size)
        off_patch = max(off_patch, _biggest(cv2.bitwise_and(changed, off), kernel, knit) / size)
    return {"water": round(float(np.mean(water_frac)), 5), "off_water": round(off_patch, 5),
            "water_patch": round(water_patch, 5), "light": round(light, 4)}


def verdict(m: dict | None) -> str | None:
    """RIPPLES (only the water changed, in specks), STILL (nothing moved) or None (something solid moved, the light
    changed, or no numbers)."""
    if not m or m["light"] > LIGHT_MAX or m["off_water"] >= OFF_WATER_MAX or m["water_patch"] >= WATER_PATCH_MAX:
        return None
    return RIPPLES if m["water"] >= WATER_MIN else STILL


def check(frames_jpeg: list[bytes], ring, spots=()) -> dict | None:
    """The ripple test on a burst as JPEG bytes: its numbers plus "kind" (verdict). None when it can't measure."""
    frames = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in frames_jpeg if b]
    m = measure([f for f in frames if f is not None], ring, spots)
    return None if m is None else {**m, "kind": verdict(m)}
