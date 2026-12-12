"""A held sign commits once. A deliberate gap re-arms the same sign."""
from collections import deque
from math import ceil


class StabilityFilter:
    def __init__(self, window=15, ratio=0.8, min_conf=0.8):
        self.window = window
        self.ratio = ratio
        self.min_conf = min_conf
        self.history = deque(maxlen=window)
        self.last = None
        self.missing = 0

    def update(self, letter, confidence):
        if letter is None:
            self.history.clear()
            self.missing += 1
            if self.missing >= 3:
                self.last = None
            return None
        self.missing = 0
        candidate = letter if confidence >= self.min_conf else None
        self.history.append(candidate)
        if not candidate or candidate == self.last or len(self.history) < self.window:
            return None
        if self.history.count(candidate) < ceil(self.window * self.ratio):
            return None
        self.last = candidate
        self.history.clear()
        return candidate
