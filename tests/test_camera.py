import numpy as np

from app.stability import StabilityFilter
from preprocessing.crop_hand import track_landmarks


def test_hold_and_repeat():
    stable = StabilityFilter(window=7)
    events = [stable.update("L", 0.95) for _ in range(30)]
    assert events.count("L") == 1
    stable.update(None, 0)
    assert not any(stable.update("L", 0.95) for _ in range(10))
    for _ in range(3):
        stable.update(None, 0)
    assert [stable.update("L", 0.95) for _ in range(7)][-1] == "L"
    assert [stable.update("O", 0.95) for _ in range(7)][-1] == "O"


def test_unstable_and_missing_hand():
    stable = StabilityFilter(window=7)
    assert not any(stable.update("A", 0.2) for _ in range(20))
    assert not any(stable.update(letter, 0.9) for letter in "AB" * 12)
    assert not any(stable.update(None, 0) for _ in range(10))


def test_one_missed_frame_is_allowed():
    stable = StabilityFilter(window=7)
    frames = ["H", "H", "H", None, "H", "H", "H"]
    assert [stable.update(letter, 0.95) for letter in frames][-1] == "H"


def test_three_missed_frames_restart_the_count():
    stable = StabilityFilter(window=7)
    frames = ["H"] * 6 + [None] * 3 + ["H"] * 6
    assert not any(stable.update(letter, 0.95) for letter in frames)
    assert stable.update("H", 0.95) == "H"


def type_frames(letters, fps=20):
    stable = StabilityFilter(window=7, hold=0.8, release=0.2)
    events = [stable.update(letter, 0.95, i / fps) for i, letter in enumerate(letters)]
    return "".join(event for event in events if event)


def test_passing_shape_is_not_typed():
    assert type_frames(["A"] * 24 + ["E"] * 10 + ["B"] * 24) == "AB"


def test_double_letter_without_hiding_the_hand():
    assert type_frames(["B"] * 24 + ["C"] * 8 + ["B"] * 24) == "BB"
    assert type_frames(["B"] * 24 + ["C"] * 2 + ["B"] * 24) == "B"


def test_tracking_empty_frames():
    frame = np.zeros((360, 640, 3), np.uint8)
    assert all(track_landmarks(frame) is None for _ in range(3))
