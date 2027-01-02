"""Quiet hours: a nightly window (local time, e.g. "22:00-07:00") in which batch GPU work waits.

The gateway enforces it through the GPU lock the machine's GPU jobs already flock: it takes the lock
when the window opens (behind whoever holds it then) and keeps it until the window closes, without
giving it to jobs that wait for it. Batch jobs that flock the lock therefore wait until morning, while
requests to the gateway keep working. Clients mark batch requests with the header
`X-LLMgate-Class: batch`; those get 503 with Retry-After during the window.
"""
from __future__ import annotations

import re
import time

BATCH_HEADER = "X-LLMgate-Class"


def parse(spec: str | None) -> tuple[int, int] | None:
    """ "22:00-07:00" -> (1320, 420) in minutes after midnight; None or "" -> None."""
    if not spec:
        return None
    mo = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", spec)
    if not mo:
        raise ValueError(f"quiet_hours: expected HH:MM-HH:MM, got {spec!r}")
    h1, m1, h2, m2 = map(int, mo.groups())
    if not (h1 < 24 and h2 < 24 and m1 < 60 and m2 < 60) or (h1, m1) == (h2, m2):
        raise ValueError(f"quiet_hours: bad window {spec!r}")
    return h1 * 60 + m1, h2 * 60 + m2


def local_minute() -> float:
    t = time.localtime()
    return t.tm_hour * 60 + t.tm_min + t.tm_sec / 60


def active(window: tuple[int, int] | None, minute: float) -> bool:
    if window is None:
        return False
    start, end = window
    if start < end:
        return start <= minute < end
    return minute >= start or minute < end           # spans midnight


def seconds_left(window: tuple[int, int], minute: float) -> int:
    """Seconds until the window closes (for Retry-After)."""
    return int(((window[1] - minute) % 1440) * 60) + 1


def fmt(window: tuple[int, int] | None) -> str | None:
    if window is None:
        return None
    return "-".join(f"{m // 60:02d}:{m % 60:02d}" for m in window)
