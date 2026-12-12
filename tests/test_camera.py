from app.stability import StabilityFilter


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
