"""Stability check: accept a letter only when it is steady."""
from collections import deque, Counter


class StabilityFilter:
    def __init__(self, window=15, ratio=0.8, min_conf=0.8):
        self.window = window
        self.ratio = ratio
        self.min_conf = min_conf
        self.history = deque(maxlen=window)

    def update(self, letter, confidence):
        """Call once per frame. Returns a letter when confirmed, else None."""
        self.history.append(letter if confidence >= self.min_conf else None)
        if len(self.history) < self.window:
            return None
        letter, count = Counter(self.history).most_common(1)[0]
        if letter is not None and count / self.window >= self.ratio:
            self.history.clear()  # avoid adding the same letter many times
            return letter
        return None
