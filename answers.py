"""Reads the models' answers and turns percentiles into a distribution.

The library joins percentiles with straight lines and always puts 5% beyond an
open bound. smooth_cdf() draws a smooth curve instead, which did slightly better
on past questions.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()
SMOOTH_ABOVE = 30  # with fewer possible values than this, use the library's method
TAIL = 0.7  # a bit fatter than normal


def drop_source_list(text: str) -> str:
    """Cuts the list of sources OpenRouter adds at the end."""
    return re.sub(r"\s*\*\*Sources:\*\*\s*(?:\n- \[\d+\]\([^\n]*)+\s*$", "", text)


def read_probability(text: str) -> float | None:
    found = re.findall(r"probability\W{0,6}\s*(\d{1,3}(?:\.\d+)?)\s*%", text, re.I)
    if not found:
        return None
    value = float(found[-1]) / 100
    return value if 0 <= value <= 1 else None


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def read_options(text: str, options: list[str]) -> list[float] | None:
    """Probabilities in the order of the options, None if they can't be read."""
    lines = [line.strip().strip("*-• ").strip() for line in text.strip().splitlines()]
    pattern = re.compile(r"^(.*\S)\s*[:=–—-]\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*(%?)\s*\**$")
    rows = [m.groups() for m in map(pattern.match, lines) if m][-len(options):]
    if len(rows) != len(options):
        return None
    values = []
    for (name, number, _), option in zip(rows, options):
        a, b = _key(re.sub(r"^option[_ ]?[a-z0-9]?\W+", "", name, flags=re.I)), _key(option)
        if not a or not (a == b or a.endswith(b) or b.startswith(a) or a.startswith(b)):
            return None
        values.append(float(number))
    total = sum(values)
    if not (0.97 <= total <= 1.03 or 97 <= total <= 103):
        return None
    return [v / total for v in values]


def read_percentiles(
    text: str, low: float, high: float
) -> list[tuple[float, float]] | None:
    """Reads the "Percentile 10: XX" lines, None if something looks off."""
    rows = re.findall(r"percentile\s*(\d{1,2})\W{0,4}:\W{0,4}?(-?[^\n]*)", text, re.I)
    values: dict[float, float] = {}
    for level, rest in rows[-20:]:
        cleaned = rest.replace("−", "-").replace(",", "").replace("*", "").strip()
        m = re.match(r"^[$€£]?\s*(-?)\s*[$€£]?\s*(\d*\.?\d+)\s*(.*)$", cleaned)
        if not m:
            return None
        tail = re.sub(r"\(.*?\)", "", m.group(3)).strip().lower()
        if re.match(r"(million|billion|trillion|thousand|bn|mn|k|m|b|t|e[+-]?\d|x ?10)\b", tail):
            return None  # "2 million" etc., leave it to the parser
        values[int(level) / 100] = float(m.group(1) + m.group(2))
    points = sorted(values.items())
    if len(points) < 5:
        return None
    numbers = [v for _, v in points]
    if any(b < a for a, b in zip(numbers, numbers[1:])):
        return None
    span = high - low
    if all(v < low - span or v > high + span for v in numbers):
        return None
    return points


def read_dates(text: str) -> list[tuple[float, datetime]] | None:
    """Reads the "Percentile 10: YYYY-MM-DD" lines, None if something looks off."""
    rows = re.findall(
        r"percentile\s*(\d{1,2})\W{0,4}:\W{0,4}?(\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?)?)", text, re.I
    )
    days: dict[float, datetime] = {}
    for level, day in rows[-20:]:
        try:
            days[int(level) / 100] = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    points = sorted(days.items())
    if len(points) < 5 or any(b[1] < a[1] for a, b in zip(points, points[1:])):
        return None
    return points


def _location(value: float, low: float, high: float, zero: float | None) -> float:
    """Position on the question's axis, 0 to 1."""
    if zero is None:
        return (value - low) / (high - low)
    ratio = (high - zero) / (low - zero)
    inside = (value - low) * (ratio - 1) / (high - low) + 1
    return math.log(inside) / math.log(ratio) if inside > 0 else -5.0


def _curve(xs: list[float], ys: list[float]):
    """Monotone curve through the points (PCHIP)."""
    x, y = np.array(xs, float), np.array(ys, float)
    h = np.diff(x)
    slope = np.diff(y) / h
    n = len(x)
    m = np.zeros(n)
    for i in range(1, n - 1):
        if slope[i - 1] * slope[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / slope[i - 1] + w2 / slope[i])
    m[0], m[-1] = slope[0], slope[-1]

    def at(point: float) -> float:
        i = int(np.clip(np.searchsorted(x, point) - 1, 0, n - 2))
        t = (point - x[i]) / h[i]
        return float(
            (2 * t**3 - 3 * t**2 + 1) * y[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i]
            + (-2 * t**3 + 3 * t**2) * y[i + 1] + (t**3 - t**2) * h[i] * m[i + 1]
        )

    return at


def pull_in(
    values: list[float], low: float, high: float, open_low: bool, open_high: bool
) -> list[float]:
    """Moves values far past an open bound close to it.

    The library rejects them, but "well after the last date" is a valid answer.
    """
    reach = 0.2 * (high - low)
    near = []
    for value in values:
        if open_high and value > high:
            value = high + (value - high) / (1 + (value - high) / reach)
        elif open_low and value < low:
            value = low - (low - value) / (1 + (low - value) / reach)
        near.append(value)
    return near


def smooth_cdf(
    points: list[tuple[float, float]], low: float, high: float, zero: float | None,
    open_low: bool, open_high: bool, size: int,
) -> list[float] | None:
    """CDF at `size` evenly spaced points, None if it can't be drawn."""
    levels: dict[float, list[float]] = {}
    for level, value in points:
        levels.setdefault(_location(value, low, high, zero), []).append(level)
    xs: list[float] = []
    zs: list[float] = []
    for x in sorted(levels):
        z = _NORMAL.inv_cdf(float(np.mean(levels[x])))
        if xs and x - xs[-1] < 1e-9:
            continue
        xs.append(x)
        zs.append(max(z, zs[-1] + 1e-6) if zs else z)
    if len(xs) < 3:
        return None
    inside = _curve(xs, zs)
    overall = (zs[-1] - zs[0]) / (xs[-1] - xs[0])
    left = TAIL * min((zs[1] - zs[0]) / (xs[1] - xs[0]), 2 * overall)
    right = TAIL * min((zs[-1] - zs[-2]) / (xs[-1] - xs[-2]), 2 * overall)
    heights = []
    for i in range(size):
        x = i / (size - 1)
        if x < xs[0]:
            z = zs[0] + left * (x - xs[0])
        elif x > xs[-1]:
            z = zs[-1] + right * (x - xs[-1])
        else:
            z = inside(x)
        heights.append(0.5 * (1 + math.erf(z / math.sqrt(2))))
    curve = np.array(heights)
    if not open_low:
        curve = (curve - curve[0]) / (1 - curve[0])
    if not open_high:
        curve = curve / curve[-1]
    if not np.isfinite(curve).all():
        return None
    # Keep it strictly increasing. The library rejects steps under 5e-5. It adds 1% spread
    # evenly itself, which is only enough up to 200 steps.
    even = max(1e-6, (5e-5 * (size - 1) * 1.01 - 0.01) / 0.98)
    ramp = np.linspace(0, 1, size)
    curve = (1 - even - 1e-6) * curve + even * ramp + (1e-6 if open_low else 0.0)
    return np.clip(np.maximum.accumulate(curve), 0, 1).tolist()
