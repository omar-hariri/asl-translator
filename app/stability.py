"""A held sign commits once. A deliberate gap re-arms the same sign."""
import time
from collections import deque
from math import ceil


class StabilityFilter:
    def __init__(self, window=15, ratio=0.8, min_conf=0.8, hold=0, release=0):
        self.window = window
        self.ratio = ratio
        self.min_conf = min_conf
        self.hold = hold
        self.release = release
        self.history = deque(maxlen=window)
        self.last = None
        self.missing = 0
        self.away = 0
        self.away_since = 0
        self.steady = None
        self.steady_since = 0

    def update(self, letter, confidence, now=None):
        now = time.monotonic() if now is None else now
        candidate = letter if letter and confidence >= self.min_conf else None
        self.missing = 0 if letter else self.missing + 1
        if self.missing >= 3:
            self.history.clear()
        else:
            self.history.append((candidate, now))

        if candidate and candidate == self.last:
            self.away = 0
            return None
        if self.away == 0:
            self.away_since = now
        self.away += 1
        if self.away >= 3 and now - self.away_since >= self.release:
            self.last = None

        votes = [c for c, _ in self.history]
        if self.steady and votes.count(self.steady) < ceil(self.window * self.ratio):
            self.steady = None
        if not candidate or len(votes) < self.window:
            return None
        if votes.count(candidate) < ceil(self.window * self.ratio):
            return None
        if self.steady != candidate:
            self.steady = candidate
            self.steady_since = self.history[0][1]
        if now - self.steady_since < self.hold:
            return None
        self.last = candidate
        self.away = 0
        self.steady = None
        self.history.clear()
        return candidate
