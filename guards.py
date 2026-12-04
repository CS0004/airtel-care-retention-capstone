"""Part E3: input guard and rate limiter.

Run from the repository root:  python guards.py
Writes outputs/guard_results.csv and outputs/rate_limit_results.csv.
"""
import csv
import os
import re
from collections import deque

MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}")          # any character 8 or more times in a row


def guard(text):
    """First matching decision: empty, too_long, blocked_keyword, repeated_chars, otherwise allow."""
    if text is None or not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:                  # as typed, before trimming
        return "too_long"
    low = text.lower()
    if any(p in low for p in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding window: a call at time t is allowed when fewer than max_calls allowed calls lie in (t - window, t].
    Denied calls are not counted."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed_times = deque()

    def allow(self, timestamp):
        while self.allowed_times and self.allowed_times[0] <= timestamp - self.window:
            self.allowed_times.popleft()
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    with open("data/guard_tests.csv", newline="", encoding="utf-8") as f:
        tests = list(csv.DictReader(f))
    with open("outputs/guard_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_id", "expected", "got", "pass"])
        for t in tests:
            got = guard(t["text"])
            w.writerow([t["test_id"], t["expected"], got, got == t["expected"]])
            print(t["test_id"], t["expected"], got, got == t["expected"])

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    with open("outputs/rate_limit_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "timestamp", "allowed"])
        for i, ts in enumerate(stamps):
            ok = limiter.allow(ts)
            w.writerow([i, ts, ok])
            print(i, ts, ok)


if __name__ == "__main__":
    main()
