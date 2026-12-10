"""The ripple test (birdbrain/ripple.py) on synthetic bursts: specks on the water are ripples, a burst where nothing
moved is still, and a solid patch moving on the rim or in the water, or the light changing, gets no verdict."""
import numpy as np
import pytest

from birdbrain import ripple

W, H = ripple.WIDTH, 360
RING = (0.5, 0.5, 0.25, 0.4, 0.18, 0.3)  # rim and water ellipses around the middle of the frame
WATER_CENTER = (W // 2, H // 2)
RIM_TOP = (W // 2, H // 2 - int(0.35 * H))  # on the rim, between the water's and the rim's edges


def burst(paint=None, n=6):
    """n gray frames of a plain scene; paint(frame, i) changes frame i in place."""
    frames = []
    for i in range(n):
        f = np.full((H, W), 120, np.uint8)
        if paint:
            paint(f, i)
        frames.append(f)
    return frames


def specks_on_water(f, i):
    rng = np.random.default_rng(i)
    cx, cy = WATER_CENTER
    for _ in range(30):
        x, y = cx + rng.integers(-80, 80), cy + rng.integers(-70, 70)
        f[y:y + 2, x:x + 2] = 255


def square(at):
    def paint(f, i):
        x, y = at[0] + 5 * i, at[1]
        f[y - 10:y + 10, x - 10:x + 10] = 20
    return paint


def test_specks_on_the_water_are_ripples():
    m = ripple.measure(burst(specks_on_water), RING)
    assert m["water"] >= ripple.WATER_MIN and m["off_water"] < ripple.OFF_WATER_MAX
    assert ripple.verdict(m) == ripple.RIPPLES


def test_a_burst_where_nothing_moved_is_still():
    assert ripple.verdict(ripple.measure(burst(), RING)) == ripple.STILL


@pytest.mark.parametrize("where", [RIM_TOP, WATER_CENTER], ids=["on the rim", "in the water"])
def test_a_solid_patch_moving_is_not_ripples(where):
    assert ripple.verdict(ripple.measure(burst(square(where)), RING)) is None


def test_the_light_changing_everywhere_is_no_verdict():
    m = ripple.measure(burst(lambda f, i: f.__iadd__(np.uint8(60 if i % 2 else 0))), RING)
    assert m["light"] > ripple.LIGHT_MAX and ripple.verdict(m) is None


def test_it_needs_a_ring_and_three_frames_of_one_size():
    assert ripple.measure(burst(), None) is None
    assert ripple.measure(burst(n=2), RING) is None
    assert ripple.measure(burst(n=2) + [np.zeros((100, 200), np.uint8)], RING) is None
    assert ripple.verdict(None) is None


def test_bytes_that_are_not_photos_give_no_answer():
    assert ripple.check([b"not a jpeg"] * 6, RING) is None
