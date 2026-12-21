import numpy as np

from visqc.presence import EMPTY, PRESENT, PartPresenceTracker


def scene(part_x=None, size=(240, 320)):
    img = np.full((*size, 3), 90, dtype=np.uint8)
    if part_x is not None:
        img[60:180, part_x : part_x + 100] = 230
    return img


def make():
    return PartPresenceTracker(stable_frames=3, empty_frames=4)


def feed(tracker, frames):
    return [tracker.update(f) for f in frames]


def test_empty_scene_produces_no_events():
    t = make()
    t.set_background(scene())
    assert feed(t, [scene()] * 20) == [None] * 20
    assert t.state == EMPTY


def test_part_is_inspected_once_and_then_leaves():
    t = make()
    t.set_background(scene())
    events = feed(t, [scene(100)] * 15)
    assert events.count("part_ready") == 1  # parça beklerken ikinci kayıt yok
    assert t.state == PRESENT
    events = feed(t, [scene()] * 6)
    assert events.count("part_left") == 1
    assert t.state == EMPTY
    # ikinci parça yeniden algılanır
    assert feed(t, [scene(150)] * 5).count("part_ready") == 1


def test_moving_part_is_not_inspected_until_it_stops():
    t = make()
    t.set_background(scene())
    moving = [scene(10 + 15 * i) for i in range(10)]
    assert "part_ready" not in feed(t, moving)
    assert "part_ready" in feed(t, [scene(160)] * 5)


def test_first_frame_becomes_background_when_not_set():
    t = make()
    assert t.update(scene()) is None
    assert t.background is not None
