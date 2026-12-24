"""Market Pulse bot. Forecasts from market data, no LLM.

Handles return spreads ("How much will X exceed Y"), end of period yields and
credit spreads, and the max intraday VIX.

Filtered historical simulation: scale past daily moves by their volatility (EWMA),
resample them, scale back up with a volatility forecast.

Modes: discover, backtest, dry_run, live
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
from forecasting_tools import MetaculusClient, NumericDistribution, Percentile
from forecasting_tools.helpers.metaculus_client import ApiFilter

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("market_pulse")
log.setLevel(logging.INFO)

N_SIMS = 20_000
EWMA_LAMBDA = 0.94  # RiskMetrics
VOL_DECAY = 0.97  # fades towards the long-run level
VOL_UNCERTAINTY = 0.15
# from the backtest
SIGMA_SCALE = 1.1  # widens everything a bit
VIX_KAPPA_CAP = 0.05  # max daily mean reversion
LONG_RUN_DAYS = 756  # 3 years
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) metac-market-pulse-bot"}

# NYSE holidays
NYSE_HOLIDAYS = {
    date(2025, 1, 1), date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17),
    date(2025, 4, 18), date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4),
    date(2025, 9, 1), date(2025, 11, 27), date(2025, 12, 25),
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
    date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
    date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
    date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
    date(2027, 11, 25), date(2027, 12, 24),
}

# names in the titles -> Yahoo tickers, longest match first
ASSET_TICKERS = {
    "nasdaq-100 futures": "NQ=F",
    "s&p 500 futures": "ES=F",
    "russell 2000 futures": "RTY=F",
    "dow jones futures": "YM=F",
    "dow futures": "YM=F",
    "gold futures": "GC=F",
    "silver futures": "SI=F",
    "crude oil futures": "CL=F",
    "natural gas futures": "NG=F",
    "copper futures": "HG=F",
    "bitcoin": "BTC-USD",
    "ethereum": "ETH-USD",
    "nvidia": "NVDA",
    "microsoft": "MSFT",
    "apple": "AAPL",
    "amazon": "AMZN",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "meta": "META",
    "tesla": "TSLA",
    "amd": "AMD",
    "broadcom": "AVGO",
    "netflix": "NFLX",
}

# if Yahoo fails
ASSET_FALLBACKS = {
    "ES=F": ("fred", "SP500"),
    "NQ=F": ("fred", "NASDAQ100"),
    "GC=F": ("kraken", "PAXGUSD"),
    "CL=F": ("fred", "DCOILWTICO"),
}

LEVEL_SERIES = {
    "ust 10y yield": ("fred", "DGS10"),
    "ust 2y yield": ("fred", "DGS2"),
    "ust 30y yield": ("fred", "DGS30"),
    "ust 5y yield": ("fred", "DGS5"),
    "ice bofa us high yield option-adjusted spread": ("fred", "BAMLH0A0HYM2"),
    "ice bofa us corporate index option-adjusted spread": ("fred", "BAMLC0A0CM"),
    "vix": ("cboe", "VIX"),
}

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# calendar


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def trading_days_between(after: date, through: date) -> list[date]:
    """Trading days d with after < d <= through."""
    days = []
    d = after + timedelta(days=1)
    while d <= through:
        if is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)
    return days


def last_trading_day_on_or_before(d: date) -> date:
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def first_trading_day_on_or_after(d: date) -> date:
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


# data


@dataclass
class Series:
    """Daily values, oldest first."""

    name: str
    dates: list[date]
    close: np.ndarray
    high: np.ndarray | None = None

    def up_to(self, last_day: date) -> "Series":
        n = sum(1 for d in self.dates if d <= last_day)
        return Series(
            self.name,
            self.dates[:n],
            self.close[:n],
            None if self.high is None else self.high[:n],
        )

    def value_on_or_before(self, d: date) -> tuple[date, float] | None:
        for i in range(len(self.dates) - 1, -1, -1):
            if self.dates[i] <= d:
                return self.dates[i], float(self.close[i])
        return None


_cache: dict[tuple[str, str], Series] = {}


def _get(url: str, tries: int = 4) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=30)
            if r.status_code == 200:
                return r
            last_error = RuntimeError(f"HTTP {r.status_code} from {url}")
        except requests.RequestException as e:
            last_error = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not fetch {url}: {last_error}")


def fetch_yahoo(ticker: str) -> Series:
    last_error: Exception | None = None
    for host in ("query1", "query2"):
        url = (f"https://{host}.finance.yahoo.com/v8/finance/chart/"
               f"{requests.utils.quote(ticker)}?range=5y&interval=1d&includePrePost=false")
        try:
            result = _get(url, tries=2).json()["chart"]["result"][0]
            offset = int(result["meta"].get("gmtoffset", 0))
            quote = result["indicators"]["quote"][0]
            dates, closes, highs = [], [], []
            for ts, c, h in zip(result["timestamp"], quote["close"], quote["high"]):
                if c is None:
                    continue
                d = datetime.fromtimestamp(ts + offset, tz=timezone.utc).date()
                if dates and d == dates[-1]:
                    closes[-1], highs[-1] = c, (h if h is not None else c)
                    continue
                dates.append(d)
                closes.append(c)
                highs.append(h if h is not None else c)
            if len(dates) < 300:
                raise RuntimeError(f"only {len(dates)} rows")
            return Series(ticker, dates, np.array(closes, float), np.array(highs, float))
        except Exception as e:
            last_error = e
    raise RuntimeError(f"Yahoo failed for {ticker}: {last_error}")


def fetch_fred(series_id: str) -> Series:
    text = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}").text
    dates, values = [], []
    for row in list(csv.reader(io.StringIO(text)))[1:]:
        if len(row) < 2 or row[1] in ("", "."):
            continue
        dates.append(date.fromisoformat(row[0]))
        values.append(float(row[1]))
    return Series(series_id, dates, np.array(values, float))


def fetch_cboe_vix() -> Series:
    url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    text = _get(url).text
    dates, highs, closes = [], [], []
    for row in list(csv.reader(io.StringIO(text)))[1:]:
        if len(row) < 5:
            continue
        m, d, y = (int(x) for x in row[0].split("/"))
        dates.append(date(y, m, d))
        highs.append(float(row[2]))
        closes.append(float(row[4]))
    return Series("VIX", dates, np.array(closes, float), np.array(highs, float))


def fetch_kraken(pair: str) -> Series:
    data = _get(f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval=1440").json()
    rows = next(v for k, v in data["result"].items() if k != "last")
    dates = [datetime.fromtimestamp(int(r[0]), tz=timezone.utc).date() for r in rows]
    return Series(pair, dates, np.array([float(r[4]) for r in rows]),
                  np.array([float(r[2]) for r in rows]))


# Keep a copy of everything fetched (cached between runs) in case a source is down.
DISK_CACHE = Path(os.getenv("MARKET_CACHE_DIR", ".market-cache"))
DISK_CACHE_MAX_AGE_DAYS = 5


def _disk_path(source: str, ident: str) -> Path:
    return DISK_CACHE / (re.sub(r"[^A-Za-z0-9_.-]", "_", f"{source}_{ident}") + ".csv")


def _save_to_disk(source: str, ident: str, series: Series) -> None:
    try:
        DISK_CACHE.mkdir(parents=True, exist_ok=True)
        rows = ["date,close,high"]
        for i, day in enumerate(series.dates):
            high = "" if series.high is None else repr(float(series.high[i]))
            rows.append(f"{day.isoformat()},{float(series.close[i])!r},{high}")
        _disk_path(source, ident).write_text("\n".join(rows) + "\n")
    except Exception as e:
        log.warning(f"Couldn't save {source}:{ident} to {DISK_CACHE}: {e}")


def _load_from_disk(source: str, ident: str, name: str) -> Series | None:
    path = _disk_path(source, ident)
    if not path.exists():
        return None
    dates, closes, highs = [], [], []
    for row in list(csv.reader(io.StringIO(path.read_text())))[1:]:
        dates.append(date.fromisoformat(row[0]))
        closes.append(float(row[1]))
        highs.append(float(row[2]) if len(row) > 2 and row[2] else math.nan)
    if not dates or (date.today() - dates[-1]).days > DISK_CACHE_MAX_AGE_DAYS:
        return None
    high = np.array(highs, float) if not np.isnan(highs).all() else None
    return Series(name, dates, np.array(closes, float), high)


def _fetch(source: str, ident: str) -> Series:
    if source == "yahoo":
        try:
            return fetch_yahoo(ident)
        except Exception as e:
            if ident not in ASSET_FALLBACKS:
                raise
            log.warning(f"{e}; falling back to {ASSET_FALLBACKS[ident]}")
            return load(*ASSET_FALLBACKS[ident])
    if source == "fred":
        return fetch_fred(ident)
    if source == "cboe":
        return fetch_cboe_vix()
    if source == "kraken":
        return fetch_kraken(ident)
    raise ValueError(source)


def load(source: str, ident: str) -> Series:
    key = (source, ident)
    if key not in _cache:
        try:
            series = _fetch(source, ident)
            _save_to_disk(source, ident, series)
        except ValueError:
            raise
        except Exception as e:
            saved = _load_from_disk(source, ident, "VIX" if source == "cboe" else ident)
            if saved is None:
                raise
            log.warning(f"{e}; using the saved copy up to {saved.dates[-1]}")
            series = saved
        _cache[key] = series
    return _cache[key]


# model


def ewma_variance(x: np.ndarray) -> np.ndarray:
    """Variance for each day from the days before, the last one is for tomorrow."""
    v = np.empty(len(x) + 1)
    v[0] = np.var(x[: min(30, len(x))]) + 1e-12
    for t in range(len(x)):
        v[t + 1] = EWMA_LAMBDA * v[t] + (1 - EWMA_LAMBDA) * x[t] ** 2
    return v


@dataclass
class VolModel:
    shocks: np.ndarray
    sigma_now: float
    sigma_long: float  # 3-year average

    @classmethod
    def fit(cls, changes: np.ndarray) -> "VolModel":
        changes = changes[-(LONG_RUN_DAYS + 30):]
        # cap single jumps (earnings, bad ticks) so they don't blow up the estimate
        capped = changes.copy()
        for t in range(len(changes)):
            window = changes[max(0, t - 60):t] if t >= 20 else changes[:60]
            mad = np.median(np.abs(window - np.median(window))) * 1.4826 + 1e-12
            capped[t] = np.clip(changes[t], -4 * mad, 4 * mad)
        v = ewma_variance(capped)
        shocks = changes[30:] / np.sqrt(v[30:-1])
        # no drift, cap extreme shocks
        shocks = np.clip((shocks - shocks.mean()) / shocks.std(), -6.0, 6.0)
        shocks = (shocks - shocks.mean()) / shocks.std()
        return cls(shocks, float(np.sqrt(v[-1])), float(capped[-LONG_RUN_DAYS:].std()))

    def sigma_path(self, horizon: int) -> np.ndarray:
        k = np.arange(horizon)
        var = self.sigma_long**2 + (VOL_DECAY**k) * (self.sigma_now**2 - self.sigma_long**2)
        return SIGMA_SCALE * np.sqrt(np.maximum(var, 1e-12))

    def draw(self, horizon: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.integers(0, len(self.shocks), size=(N_SIMS, horizon))
        mult = np.exp(VOL_UNCERTAINTY * rng.standard_normal((N_SIMS, 1)) - VOL_UNCERTAINTY**2 / 2)
        return self.shocks[idx] * self.sigma_path(horizon)[None, :] * mult, idx


@dataclass
class Forecast:
    samples: np.ndarray
    notes: str


def forecast_return_spread(a: Series, b: Series, start: date, end: date, as_of: date,
                           rng: np.random.Generator) -> Forecast:
    """A's return minus B's over the period, in percentage points."""
    a, b = a.up_to(as_of), b.up_to(as_of)
    common = sorted(set(a.dates) & set(b.dates))
    if len(common) < 300:
        raise RuntimeError(f"only {len(common)} shared days for {a.name}/{b.name}")
    ia = {d: i for i, d in enumerate(a.dates)}
    ib = {d: i for i, d in enumerate(b.dates)}
    la = np.log([a.close[ia[d]] for d in common])
    lb = np.log([b.close[ib[d]] for d in common])
    spread = np.diff(la) - np.diff(lb)
    model = VolModel.fit(spread)

    period_days = trading_days_between(last_trading_day_on_or_before(start - timedelta(days=1)),
                                       last_trading_day_on_or_before(end))
    lead_days = trading_days_between(common[-1], period_days[0] - timedelta(days=1))
    total = len(lead_days) + len(period_days)
    changes, _ = model.draw(total, rng)
    period_sum = changes[:, len(lead_days):].sum(axis=1)
    samples = 100.0 * period_sum
    notes = (f"{a.name} minus {b.name} returns over {len(period_days)} trading days "
             f"({period_days[0]} to {period_days[-1]}). Daily spread volatility: "
             f"{100 * model.sigma_now:.2f}% now vs {100 * model.sigma_long:.2f}% three-year "
             f"average (data to {common[-1]}). Centred on zero.")
    return Forecast(samples, notes)


def forecast_level_end(s: Series, end: date, as_of: date, rng: np.random.Generator) -> Forecast:
    """Level at the end of the period."""
    s = s.up_to(as_of)
    model = VolModel.fit(np.diff(s.close))
    end_day = last_trading_day_on_or_before(end)
    steps = trading_days_between(s.dates[-1], end_day)
    last = float(s.close[-1])
    if not steps:
        samples = np.full(N_SIMS, last)
    else:
        changes, _ = model.draw(len(steps), rng)
        samples = last + changes.sum(axis=1)
    notes = (f"{s.name} last value {last:.2f} on {s.dates[-1]}; {len(steps)} trading days to "
             f"{end_day}. Daily volatility {model.sigma_now:.3f} now vs "
             f"{model.sigma_long:.3f} three-year average. No drift assumed.")
    return Forecast(samples, notes)


def forecast_vix_max(v: Series, start: date, end: date, as_of: date,
                     rng: np.random.Generator) -> Forecast:
    """Highest intraday VIX in the period."""
    v = v.up_to(as_of)
    assert v.high is not None
    x = np.log(v.close[-(LONG_RUN_DAYS + 31):])
    hi = np.log(v.high[-(LONG_RUN_DAYS + 31):])
    # mean reversion of log VIX: dx = a + b * x_prev + e
    dx, xp = np.diff(x), x[:-1]
    b, a = np.polyfit(xp, dx, 1)
    kappa = float(np.clip(-b, 0.005, VIX_KAPPA_CAP))
    mu = float(np.clip(-a / b if b < 0 else np.median(x), math.log(10), math.log(40)))
    resid = dx - (a + b * xp)
    model = VolModel.fit(resid)
    # how far the intraday high goes above the closes
    poke = np.maximum(hi[1:] - np.maximum(x[1:], x[:-1]), 0.0)[-len(model.shocks):]

    end_day = last_trading_day_on_or_before(end)
    days = trading_days_between(v.dates[-1], end_day)
    in_period = np.array([d >= start for d in days])
    if not days or not in_period.any():
        raise RuntimeError("period already over or no trading days")
    changes, idx = model.draw(len(days), rng)
    path = np.empty((N_SIMS, len(days)))
    prev = np.full(N_SIMS, x[-1])
    for k in range(len(days)):
        cur = prev + kappa * (mu - prev) + changes[:, k]
        path[:, k] = np.maximum(prev, cur) + poke[idx[:, k]]
        prev = cur
    samples = np.exp(path[:, in_period].max(axis=1))
    observed = [h for d, h in zip(v.dates, v.high) if d >= start]
    if observed:  # part of the period is over
        samples = np.maximum(samples, max(observed))
    notes = (f"VIX closed {v.close[-1]:.2f} on {v.dates[-1]}; long-run level "
             f"{math.exp(mu):.1f} with {100 * kappa:.1f}%/day mean reversion. Daily volatility "
             f"of log VIX {model.sigma_now:.3f} now vs {model.sigma_long:.3f} average. Period "
             f"{start} to {end_day} ({int(in_period.sum())} trading days); intraday spikes "
             f"resampled from history.")
    return Forecast(samples, notes)


# questions


@dataclass
class Plan:
    kind: str  # "spread" | "level" | "vix_max"
    a: tuple[str, str] | None = None
    b: tuple[str, str] | None = None
    level: tuple[str, str] | None = None


def _asset(name: str) -> tuple[str, str] | None:
    name = name.lower().replace("’", "'").strip()
    for key in sorted(ASSET_TICKERS, key=len, reverse=True):
        if key in name:
            return ("yahoo", ASSET_TICKERS[key])
    return None


def plan_for(title: str) -> Plan | None:
    t = title.lower().replace("’", "'")
    t = re.sub(r"\s*\([^)]*\)\s*$", "", t)  # drop "(Dec 7 - Dec 18)"
    if "maximum intraday value of the vix" in t:
        return Plan("vix_max", level=("cboe", "VIX"))
    m = re.search(r"how much will (.+?) returns? exceed (.+?)(?: in | over | during |\?|$)", t)
    if m:
        a = _asset(re.sub(r"('s)?( stock| total)? price$|'s$", "", m.group(1).strip()))
        b = _asset(re.sub(r"('s)?( stock| total)? price$|'s$", "", m.group(2).strip()))
        return Plan("spread", a=a, b=b) if a and b else None
    m = re.search(r"ending value of the (.+?) for ", t)
    if m:
        series = LEVEL_SERIES.get(m.group(1).strip())
        return Plan("level", level=series) if series else None
    return None


def parse_period(option: str | None, close_time: datetime | None,
                 resolve_time: datetime | None) -> tuple[date, date]:
    """Dates from a label like "Dec 7 - Dec 18", year from the close date."""
    if close_time is None or resolve_time is None:
        raise ValueError("question has no close/resolution time")
    start_guess, end_guess = close_time.date(), resolve_time.date()
    m = re.search(r"([A-Za-z]{3})[a-z]*\.? (\d{1,2})\s*[-–]\s*(?:([A-Za-z]{3})[a-z]*\.? )?(\d{1,2})",
                  option or "")
    if not m:
        return start_guess, end_guess
    m1, d1 = MONTHS[m.group(1).lower()], int(m.group(2))
    m2, d2 = MONTHS[(m.group(3) or m.group(1)).lower()], int(m.group(4))

    def nearest(month: int, day: int, guess: date) -> date:
        options = [date(y, month, day) for y in (guess.year - 1, guess.year, guess.year + 1)]
        return min(options, key=lambda d: abs((d - guess).days))

    return nearest(m1, d1, start_guess), nearest(m2, d2, end_guess)


def build_forecast(q, plan: Plan, as_of: date) -> tuple[Forecast, date, date]:
    start, end = parse_period(q.group_question_option, q.close_time, q.scheduled_resolution_time)
    seed = int(hashlib.sha256(f"{q.id_of_question}-{as_of}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    if plan.kind == "spread":
        f = forecast_return_spread(load(*plan.a), load(*plan.b), start, end, as_of, rng)
    elif plan.kind == "level":
        f = forecast_level_end(load(*plan.level), end, as_of, rng)
    else:
        f = forecast_vix_max(load(*plan.level), start, end, as_of, rng)
    return f, start, end


def simulate(question) -> str | None:
    """Simulated range for a question in the main tournament, as input for main.py."""
    title = question.question_text
    plan = plan_for(title)
    if plan is None:
        return None
    label = getattr(question, "group_question_option", None) or title[title.rfind("?") + 1:]
    q = SimpleNamespace(
        group_question_option=label,
        close_time=question.close_time,
        scheduled_resolution_time=question.scheduled_resolution_time,
        id_of_question=question.id_of_question,
    )
    f, start, end = build_forecast(q, plan, datetime.now(timezone.utc).date())
    points = (1, 5, 10, 20, 40, 50, 60, 80, 90, 95, 99)
    values = ", ".join(f"{p}%: {v:.3g}" for p, v in zip(points, np.percentile(f.samples, points)))
    return (
        f"Simulation of this quantity for {start} to {end} from daily market moves (a statistical "
        f"model, no AI).\nPercentiles: {values}.\n{f.notes}\nOn 265 past questions of these types "
        "its 80% ranges contained the outcome 80% of the time."
    )


UNIFORM_MIX = 0.002


def to_cdf(samples: np.ndarray, q) -> list[float]:
    """CDF in the format Metaculus wants."""
    lo, hi = float(q.lower_bound), float(q.upper_bound)
    helper = NumericDistribution(
        declared_percentiles=[Percentile(percentile=p, value=lo + (hi - lo) * p)
                              for p in (0.1, 0.5, 0.9)],
        open_upper_bound=q.open_upper_bound,
        open_lower_bound=q.open_lower_bound,
        upper_bound=hi,
        lower_bound=lo,
        zero_point=q.zero_point,
        cdf_size=q.cdf_size,
        strict_validation=False,
    )
    n = q.cdf_size or 201
    grid = np.array([helper._cdf_location_to_nominal_location(i / (n - 1)) for i in range(n)])
    # light smoothing
    bandwidth = 0.5 * (hi - lo) / (n - 1)
    jittered = samples + bandwidth * np.random.default_rng(0).standard_normal(len(samples))
    raw = np.searchsorted(np.sort(jittered), grid, side="right") / len(jittered)
    # a bit of uniform probability, otherwise Metaculus rejects it for being too flat
    raw = (1 - UNIFORM_MIX) * raw + UNIFORM_MIX * np.linspace(0, 1, n)
    cdf = helper._standardize_cdf(raw.astype(float))
    min_step = 0.01 / (n - 1)
    steps = np.diff(cdf)
    if not (all(0 <= c <= 1 for c in cdf) and steps.min() >= 1.01 * min_step):
        raise RuntimeError(f"CDF failed validation (smallest step {steps.min():.4g})")
    return cdf


def describe(samples: np.ndarray) -> str:
    p = np.percentile(samples, [1, 10, 50, 90, 99])
    return (f"median {p[2]:.3g}; 80% interval {p[1]:.3g} to {p[3]:.3g}; "
            f"98% interval {p[0]:.3g} to {p[4]:.3g}")


# tournaments


def tournament_slugs(today: date) -> list[str]:
    """This and next quarter's slugs, e.g. market-pulse-26q4."""
    q = (today.month - 1) // 3 + 1
    nxt_year, nxt_q = (today.year, q + 1) if q < 4 else (today.year + 1, 1)
    return [f"market-pulse-{today.year % 100:02d}q{q}", f"market-pulse-{nxt_year % 100:02d}q{nxt_q}"]


def get_questions(slugs: list[str], statuses: list[str]) -> list:
    client = MetaculusClient()
    out = []
    for slug in slugs:
        try:
            api_filter = ApiFilter(allowed_tournaments=[slug], allowed_statuses=statuses,
                                   group_question_mode="unpack_subquestions")
            out += asyncio.run(client.get_questions_matching_filter(api_filter))
        except Exception as e:
            log.info(f"No questions from {slug}: {e}")
    return out


# modes


def run_forecasts(post: bool) -> None:
    today = datetime.now(timezone.utc).date()
    questions = get_questions(tournament_slugs(today), ["open", "upcoming"])
    client = MetaculusClient()
    posted, skipped, failed = 0, 0, 0
    print(f"{len(questions)} open or upcoming questions")
    for q in questions:
        is_open = str(q.state).upper().endswith("OPEN")
        plan = plan_for(q.question_text)
        if plan is None or not hasattr(q, "lower_bound"):
            skipped += 1
            print(f"SKIP q{q.id_of_question}: not a supported question: {q.question_text[:90]}")
            continue
        try:
            f, start, end = build_forecast(q, plan, today)
            cdf = to_cdf(f.samples, q)
        except Exception as e:
            failed += 1
            print(f"FAIL q{q.id_of_question}: {type(e).__name__}: {e}")
            continue
        status = "open" if is_open else "upcoming"
        if is_open:
            status += ", forecast before" if q.already_forecasted else ", first forecast"
        elif q.open_time:
            status += f", opens {q.open_time.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
        print(f"FORECAST q{q.id_of_question} [{status}] {q.question_text[:70]} | {start}..{end} | "
              f"{describe(f.samples)} | bounds [{q.lower_bound}, {q.upper_bound}]")
        print(f"   {f.notes}")
        if post and is_open:
            try:
                client.post_numeric_question_prediction(q.id_of_question, cdf)
            except Exception as e:
                failed += 1
                print(f"   POST FAILED: {type(e).__name__}: {str(e)[:300]}")
                continue
            if not q.already_forecasted:
                comment = ("Forecast from a statistical model of daily market moves (no AI model). "
                           f"{f.notes} Forecast: {describe(f.samples)}. Updated daily.")
                try:
                    client.post_question_comment(q.id_of_post, comment)
                except Exception as e:
                    print(f"   comment failed: {e}")
            posted += 1
            print("   POSTED")
    print(f"SUMMARY posted={posted} skipped={skipped} failed={failed} (post={post})")
    for (source, ident), s in _cache.items():
        tail = ", ".join(f"{d:%m-%d} {c:.4g}" for d, c in zip(s.dates[-6:], s.close[-6:]))
        print(f"DATA {source}:{ident} rows={len(s.dates)} first={s.dates[0]} | {tail}")


def realised_value(q, plan: Plan) -> float | None:
    """The answer worked out from market data."""
    start, end = parse_period(q.group_question_option, q.close_time, q.scheduled_resolution_time)
    end_day = last_trading_day_on_or_before(end)
    if plan.kind == "spread":
        a, b = load(*plan.a), load(*plan.b)
        before = last_trading_day_on_or_before(start - timedelta(days=1))
        ra = a.value_on_or_before(end_day)[1] / a.value_on_or_before(before)[1] - 1
        rb = b.value_on_or_before(end_day)[1] / b.value_on_or_before(before)[1] - 1
        return 100 * (ra - rb)
    if plan.kind == "level":
        found = load(*plan.level).value_on_or_before(end_day)
        return found[1] if found else None
    v = load(*plan.level)
    highs = [h for d, h in zip(v.dates, v.high) if start <= d <= end_day]
    return max(highs) if highs else None


def resolutions_by_question(post_ids: set[int]) -> dict[int, str]:
    """Resolutions are only on the post's own page."""
    import os

    headers = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
    found: dict[int, str] = {}
    for post_id in sorted(post_ids):
        try:
            data = _get_json_with_auth(f"https://www.metaculus.com/api/posts/{post_id}/", headers)
        except Exception as e:
            print(f"BT-FAIL post {post_id}: {e}")
            continue
        group = data.get("group_of_questions") or {}
        subs = group.get("questions", []) + ([data["question"]] if data.get("question") else [])
        for sub in subs:
            if sub.get("resolution") is not None:
                found[sub["id"]] = str(sub["resolution"])
        time.sleep(0.3)
    return found


def _get_json_with_auth(url: str, headers: dict) -> dict:
    for attempt in range(4):
        r = requests.get(url, headers={**HTTP_HEADERS, **headers}, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"HTTP {r.status_code} from {url}")


_backtest_inputs: tuple[list, dict[int, str]] | None = None


def backtest() -> None:
    global _backtest_inputs
    if _backtest_inputs is None:
        slugs = [f"market-pulse-{y:02d}q{q}"
                 for y, q in [(25, 3), (25, 4), (26, 1), (26, 2), (26, 3), (26, 4)]]
        found = [q for q in get_questions(slugs, ["resolved"]) if plan_for(q.question_text)]
        _backtest_inputs = (found, resolutions_by_question({q.id_of_post for q in found}))
    questions, resolutions = _backtest_inputs
    print(f"BACKTEST {len(questions)} resolved questions of supported types; "
          f"{len(resolutions)} resolutions found")
    pits, inside80, inside98, rows = [], 0, 0, 0
    by_kind: dict[str, list[float]] = {}
    for q in questions:
        plan = plan_for(q.question_text)
        if q.close_time is None:
            continue
        as_of = q.close_time.date() - timedelta(days=1)
        try:
            f, start, end = build_forecast(q, plan, as_of)
            mine = realised_value(q, plan)
            # bots can't see the resolution, so use our own
            official = resolutions.get(q.id_of_question)
            outcome = float(official) if official not in (None, "") else float(mine)
            bits = score_bits(f.samples, q, outcome)
        except Exception as e:
            print(f"BT-FAIL q{q.id_of_question}: {type(e).__name__}: {e}")
            continue
        pit = float((f.samples <= outcome).mean())
        p = np.percentile(f.samples, [1, 10, 90, 99])
        rows += 1
        inside80 += int(p[1] <= outcome <= p[2])
        inside98 += int(p[0] <= outcome <= p[3])
        pits.append(pit)
        by_kind.setdefault(plan.kind, []).append((pit, bits))
        print(f"BT q{q.id_of_question} {plan.kind:7s} {start}..{end} official={outcome:.3f} "
              f"ours={mine if mine is None else round(mine, 3)} pit={pit:.2f} bits={bits:.2f} "
              f"| {describe(f.samples)} | {q.question_text[:60]}")
    if rows:
        print(f"BACKTEST {rows} questions: inside 80% interval {inside80 / rows:.0%}, "
              f"inside 98% interval {inside98 / rows:.0%}, mean PIT {np.mean(pits):.2f}")
        for kind, values in by_kind.items():
            kp = [v[0] for v in values]
            print(f"   {kind}: n={len(values)} mean PIT {np.mean(kp):.2f}, "
                  f"80% coverage {np.mean([(0.1 <= v <= 0.9) for v in kp]):.0%}, "
                  f"98% coverage {np.mean([(0.01 <= v <= 0.99) for v in kp]):.0%}, "
                  f"mean score {np.mean([v[1] for v in values]):.2f} bits vs uniform")


def score_bits(samples: np.ndarray, q, outcome: float) -> float:
    """Log score in bits against a uniform forecast."""
    cdf = to_cdf(samples, q)
    pmf = np.diff(np.concatenate([[0.0], cdf, [1.0]]))
    lo, hi, n_bins = float(q.lower_bound), float(q.upper_bound), len(cdf) - 1
    if outcome < lo:
        idx = 0
    elif outcome > hi:
        idx = n_bins + 1
    else:
        idx = 1 + min(int((outcome - lo) / (hi - lo) * n_bins), n_bins - 1)
    return float(np.log2(max(pmf[idx], 1e-9) * n_bins))


def discover() -> None:
    today = datetime.now(timezone.utc).date()
    questions = get_questions(tournament_slugs(today), ["open", "upcoming", "closed", "resolved"])
    for q in questions:
        plan = plan_for(q.question_text)
        print(f"Q q{q.id_of_question} {str(q.state)[14:]:9s} close={q.close_time} "
              f"plan={plan.kind if plan else None} | {q.question_text[:100]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["discover", "backtest", "dry_run", "live"],
                        default="dry_run")
    args = parser.parse_args()
    if args.mode == "discover":
        discover()
    elif args.mode == "backtest":
        backtest()
    else:
        run_forecasts(post=args.mode == "live")


if __name__ == "__main__":
    main()
