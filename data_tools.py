"""Weather, sports and prediction market data for the research.

Open-Meteo, ESPN, Kalshi, Polymarket and Manifold. All free, no keys.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone

import httpx

logger = logging.getLogger(__name__)


def _day(value, default: date) -> date:
    match = re.search(r"\d{4}-\d{2}-\d{2}", str(value or ""))
    try:
        return date.fromisoformat(match.group(0)) if match else default
    except ValueError:
        return default


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    spot = (len(ordered) - 1) * p / 100
    low = int(spot)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (spot - low)


# weather

# measure: (daily variable, unit, how days combine, second unit and conversion)
MEASURES = {
    "snowfall": ("snowfall_sum", "cm", sum, "in", lambda v: v / 2.54),
    "snow_depth": ("snow_depth_max", "cm", max, "in", lambda v: v / 2.54),
    "precipitation": ("precipitation_sum", "mm", sum, "in", lambda v: v / 25.4),
    "min_temperature": ("temperature_2m_min", "°C", min, "°F", lambda v: v * 9 / 5 + 32),
    "max_temperature": ("temperature_2m_max", "°C", max, "°F", lambda v: v * 9 / 5 + 32),
    "wind": ("wind_speed_10m_max", "km/h", max, "mph", lambda v: v / 1.609),
    "wind_gusts": ("wind_gusts_10m_max", "km/h", max, "mph", lambda v: v / 1.609),
}
# forecast models and their column names
SYSTEMS = {
    "ecmwf_ifs025": ("ecmwf_ifs025_ensemble", "ECMWF"),
    "ecmwf_aifs025": ("ecmwf_aifs025_ensemble", "ECMWF AI"),
    "gfs_seamless": ("ncep_gefs_seamless", "GFS"),
    "icon_seamless": ("icon_seamless_eps", "ICON"),
    "gem_global": ("gem_global_ensemble", "GEM"),
}
YEARS_BACK = 20


def _measure(name: str) -> str | None:
    text = str(name or "").lower().replace("-", "_").replace(" ", "_")
    if text in MEASURES:
        return text
    for words, measure in (
        (("depth", "on_the_ground", "cover"), "snow_depth"),
        (("snow",), "snowfall"),
        (("gust",), "wind_gusts"),
        (("wind",), "wind"),
        (("rain", "precip"), "precipitation"),
        (("max", "high"), "max_temperature"),
        (("min", "low", "temp"), "min_temperature"),
    ):
        if any(word in text for word in words):
            return measure
    return None


def _threshold(value, measure: str) -> float | None:
    """Threshold like "0.1 inch" or "32 F" in the measure's unit."""
    text = str(value if value is not None else "").replace("−", "-")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    number, unit = float(match.group(0)), text[match.end():].strip().lower()
    base = MEASURES[measure][1]
    if base == "°C":
        return (number - 32) * 5 / 9 if re.match(r"(°|deg\w*)?\s*f", unit) else number
    if base in ("cm", "mm"):
        size = {"in": 25.4, '"': 25.4, "cm": 10.0, "mm": 1.0, "m": 1000.0}
        key = next((k for k in ("in", '"', "cm", "mm") if unit.startswith(k)), None)
        key = key or ("m" if re.match(r"m\b", unit) else base)
        return number * size[key] / size[base]
    return number * 1.609 if unit.startswith(("mph", "mi")) else number


async def _json(client: httpx.AsyncClient, url: str, params: dict | None = None):
    """GET json, waits once if it's rate limited."""
    for attempt in (1, 2):
        response = await client.get(url, params=params, timeout=30)
        if response.status_code == 429 and attempt == 1 and "aily" not in response.text:
            await asyncio.sleep(20)
            continue
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} {response.text[:120]}")
        return response.json()


async def _locate(client: httpx.AsyncClient, place: str) -> tuple[str, float, float] | None:
    numbers = re.findall(r"-?\d+\.\d+|-?\d+", place)
    if len(numbers) >= 2 and re.fullmatch(r"[\s\d.,;°NnEeSsWw-]+", place):
        return place.strip(), float(numbers[0]), float(numbers[1])
    # the geocoder wants a bare name, so try shorter versions too
    parts = [part.strip() for part in place.split(",") if part.strip()]
    tries = [place, *parts[:1]]
    tries.append(re.sub(r"\b(international|intl|airport|station|city|port|regional)\b", "", parts[0], flags=re.I).strip())
    for name in dict.fromkeys(t for t in tries if len(t) > 1):
        data = await _json(
            client, "https://geocoding-api.open-meteo.com/v1/search", {"name": name, "count": 10}
        )
        found = data.get("results") or []
        if not found:
            continue
        hints = " ".join(parts[1:]).lower()

        def fit(result: dict) -> tuple:
            area = " ".join(
                str(result.get(k) or "") for k in ("country", "admin1", "admin2", "country_code")
            ).lower()
            matches = sum(1 for word in re.findall(r"[a-z]{2,}", hints) if word in area)
            return (matches, result.get("population") or 0)

        best = max(found, key=fit)
        label = ", ".join(str(best[k]) for k in ("name", "admin1", "country") if best.get(k))
        return label, best["latitude"], best["longitude"]
    return None


def _members(daily: dict, variable: str, scale: float) -> dict[str, list[dict[str, float]]]:
    """{day: value} for every ensemble member, per model."""
    days = daily.get("time") or []
    out: dict[str, list[dict[str, float]]] = {}
    for column, name in SYSTEMS.values():
        runs = []
        for key, values in daily.items():
            if re.fullmatch(rf"{variable}(_member\d+)?_{column}", key):
                run = {d: v * scale for d, v in zip(days, values) if v is not None}
                if run:
                    runs.append(run)
        if runs:
            out[name] = runs
    return out


async def weather(
    client: httpx.AsyncClient, place: str, start=None, end=None, measure: str = "", threshold=None
) -> str:
    """Ensemble forecast for a place and dates, plus the same dates in past years."""
    kind = _measure(measure)
    if kind is None:
        return f"No such weather measure {measure!r}; use one of {', '.join(MEASURES)}."
    spot = await _locate(client, str(place or ""))
    if spot is None:
        return f"No place found for {place!r}; give its latitude and longitude instead."
    label, lat, lon = spot
    variable, unit, combine, unit2, convert = MEASURES[kind]
    today = datetime.now(timezone.utc).date()
    first = _day(start, today)
    last = min(max(_day(end, first), first), first + timedelta(days=30))
    limit = _threshold(threshold, kind)
    # snow depth is in metres
    scale = 100.0 if kind == "snow_depth" else 1.0

    def number(value: float) -> str:
        value = value + 0.0  # no -0.0
        return f"{value:.2f}" if 0 < abs(value) < 1 and unit != "°C" else f"{value:.1f}"

    def show(value: float) -> str:
        return f"{number(value)} {unit} ({number(convert(value))} {unit2})"

    def spread(values: list[float]) -> str:
        return f"{number(_percentile(values, 10))} to {number(_percentile(values, 90))} {unit}"

    def share(values: list[float]) -> str:
        if limit is None or not values:
            return ""
        above = sum(v >= limit for v in values) / len(values)
        text = f"; {above:.0%} at or above {show(limit)}"
        return text + (f", {1 - above:.0%} below" if unit == "°C" else "")

    lines = [
        f"Weather at {label} ({lat:.2f}, {lon:.2f}), local dates, from Open-Meteo. "
        f"{kind.replace('_', ' ').capitalize()}, {unit}:"
    ]
    period = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]

    async def forecast() -> list[str]:
        if last < today:
            return ["(These dates have passed; see the official record.)"]
        data = await _json(
            client, "https://ensemble-api.open-meteo.com/v1/ensemble",
            {
                "latitude": lat, "longitude": lon, "daily": variable, "timezone": "auto",
                "models": ",".join(SYSTEMS), "past_days": 5,
                "forecast_days": min(max((last - today).days + 2, 3), 35),
            },
        )
        systems = _members(data.get("daily") or {}, variable, scale)
        runs = [run for group in systems.values() for run in group]
        ahead = [d for d in period if any(d in run for run in runs)]
        if not ahead:
            return ["No forecast reaches those dates yet; use the past years below."]
        out = [f"Forecast: {len(runs)} simulated futures from {', '.join(systems)}."]
        for d in ahead[:14]:
            values = [run[d] for run in runs if d in run]
            out.append(
                f"- {d}: median {show(_percentile(values, 50))}, 80% range {spread(values)}{share(values)}"
            )
        if len(ahead) > 1:
            whole = [combine(run[d] for d in ahead) for run in runs if all(d in run for d in ahead)]
            word = {sum: "Total over", min: "Lowest over", max: "Highest over"}[combine]
            if whole:
                out.append(
                    f"- {word} {ahead[0]} to {ahead[-1]}: median {show(_percentile(whole, 50))}, "
                    f"80% range {spread(whole)}{share(whole)}"
                )
            if limit is not None:
                # for "how many days will..." questions
                counts = [
                    sum(run[d] >= limit for d in ahead) for run in runs if all(d in run for d in ahead)
                ]
                if counts:
                    tally = ", ".join(
                        f"{n}: {counts.count(n) / len(counts):.0%}" for n in sorted(set(counts))[:12]
                    )
                    out.append(f"- Number of these {len(ahead)} days at or above {show(limit)}: {tally}")
        if limit is not None and len(systems) > 1:
            per_system = []
            for name, group in systems.items():
                best = [combine(run[d] for d in ahead) for run in group if all(d in run for d in ahead)]
                if best:
                    per_system.append(f"{name} {sum(v >= limit for v in best) / len(best):.0%}")
            out.append(f"- Share at or above {show(limit)} over the whole period, by system: {', '.join(per_system)}")
        if ahead[-1] < period[-1]:
            out.append(f"- The forecasts stop at {ahead[-1]}; later days are not covered.")
        past = []
        for i in range(5, 0, -1):
            d = (today - timedelta(days=i)).isoformat()
            values = [run[d] for run in runs if d in run]
            if values:
                past.append(f"{d[5:]} {number(_percentile(values, 50))}")
        if past:
            out.append(f"- Last days as the models saw them ({unit}): {', '.join(past)}")
        return out

    async def past_years() -> list[str]:
        slots = asyncio.Semaphore(5)

        async def year(back: int) -> dict[str, float]:
            def shift(d: date) -> date:
                try:
                    return d.replace(year=d.year - back)
                except ValueError:  # 29 Feb
                    return d.replace(year=d.year - back, day=28)

            begin, finish = shift(first) - timedelta(days=3), shift(last) + timedelta(days=3)
            if finish > today - timedelta(days=6):
                return {}
            async with slots:
                data = await _json(
                    client, "https://archive-api.open-meteo.com/v1/archive",
                    {
                        "latitude": lat, "longitude": lon, "daily": variable, "timezone": "auto",
                        "start_date": begin.isoformat(), "end_date": finish.isoformat(),
                    },
                )
            daily = data.get("daily") or {}
            rows = {
                d: v * scale for d, v in zip(daily.get("time") or [], daily.get(variable) or [])
                if v is not None
            }
            rows["_from"], rows["_to"] = shift(first).isoformat(), shift(last).isoformat()
            return rows if any(rows["_from"] <= d <= rows["_to"] for d in rows) else {}

        years = await asyncio.gather(
            *(year(back) for back in range(1, YEARS_BACK + 1)), return_exceptions=True
        )
        years = [y for y in years if isinstance(y, dict) and len(y) > 2]
        if len(years) < 5:
            return ["(Past years: not available.)"]
        near = [v for y in years for d, v in y.items() if not d.startswith("_")]
        exact = {
            y["_from"][:4]: combine(
                v for d, v in y.items() if not d.startswith("_") and y["_from"] <= d <= y["_to"]
            )
            for y in years
        }
        out = [
            f"Past weather ({len(years)} of the last {YEARS_BACK} years): single days within 3 days of "
            f"these dates had a median of {show(_percentile(near, 50))}, 80% range {spread(near)}{share(near)}."
        ]
        if len(period) > 1 or limit is not None:
            word = {sum: "total", min: "lowest", max: "highest"}[combine]
            newest = ", ".join(f"{year} {number(v)}" for year, v in list(exact.items())[:10])
            when = f"{first:%b %d}" + (f" to {last:%b %d}" if last > first else "")
            out.append(f"{when} by year ({word}): {newest} {unit}{share(list(exact.values()))}.")
        return out

    results = await asyncio.gather(forecast(), past_years(), return_exceptions=True)
    for part, result in zip(("Forecast", "Past years"), results):
        if isinstance(result, BaseException):
            lines.append(f"({part}: couldn't load, {type(result).__name__}: {str(result)[:100]})")
        else:
            lines.extend(result)
    if all(isinstance(r, BaseException) for r in results):
        return "Couldn't load the weather data. " + " ".join(lines[1:])
    lines.append(
        "These are averages over a model grid square, not the station's own reading. "
        + (
            "Snow depth is the least reliable: in hilly country the square holds far more snow than a "
            "valley airport. Take the station's latest measured depth and only the change from here."
            if kind == "snow_depth"
            else "Temperatures can be 1-3 °C off, and rain and snow totals differ locally, more so near "
            "coasts, hills and cities."
        )
    )
    return "\n".join(lines)


# sports

LEAGUES = {
    "nfl": "football/nfl", "ncaaf": "football/college-football", "cfb": "football/college-football",
    "nba": "basketball/nba", "wnba": "basketball/wnba", "ncaab": "basketball/mens-college-basketball",
    "mlb": "baseball/mlb", "nhl": "hockey/nhl",
    "epl": "soccer/eng.1", "premier league": "soccer/eng.1", "championship": "soccer/eng.2",
    "fa cup": "soccer/eng.fa", "la liga": "soccer/esp.1", "laliga": "soccer/esp.1",
    "serie a": "soccer/ita.1", "bundesliga": "soccer/ger.1", "ligue 1": "soccer/fra.1",
    "champions league": "soccer/uefa.champions", "ucl": "soccer/uefa.champions",
    "europa league": "soccer/uefa.europa", "mls": "soccer/usa.1", "world cup": "soccer/fifa.world",
    "atp": "tennis/atp", "wta": "tennis/wta", "ufc": "mma/ufc", "pga": "golf/pga", "f1": "racing/f1",
}
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
ESPN_WEB = "https://site.web.api.espn.com/apis"


def _chance(moneyline) -> float | None:
    """Implied probability of an American moneyline."""
    try:
        odds = float(str(moneyline).replace("+", ""))
    except ValueError:
        return 0.5 if str(moneyline).upper() == "EVEN" else None
    if not odds:
        return None
    return 100 / (odds + 100) if odds > 0 else -odds / (-odds + 100)


def _game_line(event: dict) -> str:
    game = (event.get("competitions") or [{}])[0]
    sides = {t.get("homeAway"): t for t in game.get("competitors") or []}
    home, away = sides.get("home"), sides.get("away")
    status = ((event.get("status") or {}).get("type") or {})
    if not home or not away:
        return f"- {event.get('name')} | {str(event.get('date'))[:16]} UTC | {status.get('detail', '')}"

    def name(side: dict) -> str:
        record = next((r.get("summary") for r in side.get("records") or [] if r.get("summary")), "")
        return side["team"].get("displayName", "?") + (f" ({record})" if record else "")

    line = f"- {name(away)} at {name(home)} | {str(event.get('date'))[:16]} UTC | {status.get('description', '')}"
    if status.get("state") in ("in", "post"):
        line += f" {away.get('score')}-{home.get('score')}"
    odds = next((o for o in game.get("odds") or [] if o), None)
    if odds:
        money = odds.get("moneyline") or {}

        def price(side: str):
            quotes = money.get(side) or {}
            quote = quotes.get("close") or quotes.get("open") or {}
            return quote.get("odds") or (odds.get(f"{side}TeamOdds") or {}).get("moneyLine")

        chances = {
            "home": _chance(price("home")), "away": _chance(price("away")),
            "draw": _chance((odds.get("drawOdds") or {}).get("moneyLine") or price("draw")),
        }
        known = {k: v for k, v in chances.items() if v}
        if "home" in known and "away" in known:
            total = sum(known.values())
            line += f" | betting odds: {away['team'].get('abbreviation')} {known['away'] / total:.0%}, "
            line += f"{home['team'].get('abbreviation')} {known['home'] / total:.0%}"
            if "draw" in known:
                line += f", draw {known['draw'] / total:.0%}"
        if odds.get("details"):
            line += f" | line {odds['details']}"
        if odds.get("overUnder"):
            line += f" | total {odds['overUnder']}"
    return line


async def _table(client: httpx.AsyncClient, path: str) -> list[str]:
    data = await _json(client, f"{ESPN_WEB}/v2/sports/{path}/standings")
    groups = data.get("children") or [data]
    rows = []
    for group in groups[:4]:
        for entry in ((group.get("standings") or {}).get("entries") or [])[:24]:
            stats = {s.get("name"): s.get("displayValue") for s in entry.get("stats") or []}
            rows.append(
                f"{stats.get('rank', '?')}. {entry['team'].get('displayName')} "
                f"P{stats.get('gamesPlayed', '?')} {stats.get('points', '?')} pts "
                f"GD {stats.get('pointDifferential', '?')}"
            )
    return ["Table: " + "; ".join(rows)] if rows else []


async def _player(client: httpx.AsyncClient, name: str) -> str:
    found = await _json(
        client, f"{ESPN_WEB}/common/v3/search", {"query": name, "limit": 3, "type": "player"}
    )
    items = found.get("items") or []
    if not items:
        return f"No player found for {name!r}."
    who = items[0]
    path = f"{who['sport']}/{who['league']}"
    log = await _json(client, f"{ESPN_WEB}/common/v3/sports/{path}/athletes/{who['id']}/gamelog")
    labels = log.get("labels") or []
    games = log.get("events") or {}
    lines = [f"{who.get('displayName')} ({who['league'].upper()}), game log from ESPN:"]
    for season in (log.get("seasonTypes") or [])[:3]:
        rows = []
        for group in season.get("categories") or []:
            for event in group.get("events") or []:
                game = games.get(str(event.get("eventId"))) or {}
                rows.append((str(game.get("gameDate"))[:10], game, event.get("stats") or []))
        if not rows:
            continue
        rows.sort(key=lambda r: r[0], reverse=True)
        lines.append(f"{season.get('displayName')}: {len(rows)} games. Columns: {' '.join(labels)}")
        for day, game, stats in rows[:10]:
            opponent = (game.get("opponent") or {}).get("abbreviation", "?")
            lines.append(f"- {day} {game.get('atVs', '')} {opponent}: {' '.join(map(str, stats))}")
        for key in ("PTS", "YDS", "G", "SOG"):
            if key in labels:
                i = labels.index(key)
                values = [r[2][i] for r in rows if len(r[2]) > i]
                lines.append(f"{key} in every game, newest first: {', '.join(map(str, values))}")
                break
    return "\n".join(lines)


async def sports(client: httpx.AsyncClient, league: str = "", day=None, team: str = "", player: str = "") -> str:
    """Games and odds for a date, a league table, or a player's games."""
    if player:
        return await _player(client, str(player)[:60])
    text = str(league or "").strip().lower()
    path = LEAGUES.get(text) or (text if re.fullmatch(r"[a-z-]+/[a-z0-9.-]+", text) else None)
    if path is None:
        return f"No such league {league!r}; use one of {', '.join(sorted(LEAGUES))}."
    when = _day(day, datetime.now(timezone.utc).date())
    data = await _json(client, f"{ESPN}/{path}/scoreboard", {"dates": f"{when:%Y%m%d}", "limit": 60})
    events = data.get("events") or []
    if team:
        chosen = [e for e in events if str(team).lower() in json.dumps(e.get("name", "")).lower()
                  or str(team).lower() in str(e.get("shortName", "")).lower()]
        events = chosen or events
    lines = [f"{path} games on {when} (US date), from ESPN; odds are the bookmaker's with its margin removed:"]
    lines += [_game_line(event) for event in events[:20]] or ["(no games that day)"]
    if path.startswith("soccer/"):
        try:
            lines += await _table(client, path)
        except Exception as e:
            logger.info(f"No table for {path}: {type(e).__name__}")
    return "\n".join(lines)


# prediction markets

_COMMON = set(
    "the and for will with from that this than what when which who how many much more less least most "
    "before after during between above below over under any are was were has have had been being not "
    "december january february march april may june july august september october november week month "
    "year end day date daily total number new next first last market markets price report reported "
    "2025 2026 2027 2028".split()
)


def _key_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9&]+(?:[.'-][a-z0-9]+)*", str(text).lower())
        if len(w) > 1 and w not in _COMMON and not w.isdigit()
    }


def _hits(query: str, text: str) -> float:
    wanted, low = _key_words(query), str(text).lower()
    if not wanted:
        return 1.0
    found = sum(1 for w in wanted if (w[:-1] if len(w) > 4 and w.endswith("s") else w) in low)
    return found / len(wanted)


def _best(query: str, items: list, title, everything) -> list:
    """Keeps the results that are really about the query, title matches first."""
    for text in (title, everything):
        scored = [(_hits(query, text(item)), item) for item in items]
        top = max((score for score, _ in scored), default=0)
        if top >= 0.5:
            return [item for score, item in scored if score >= min(top, 0.99)]
    return []


def _odds(bid: float, ask: float, last: float) -> str | None:
    """Price as a probability, a range if the spread is wide, None without quotes."""
    if bid <= 0.001 and ask >= 0.999 or ask - bid >= 0.9:
        return None
    if ask - bid <= 0.2:
        return f"{(bid + ask) / 2:.0%}"
    return f"{bid:.0%}-{ask:.0%}" + (f" (last {last:.0%})" if last else "")


def _closes(value) -> str:
    return str(value or "")[:10] or "?"


async def kalshi(client: httpx.AsyncClient, query: str) -> list[str]:
    data = await _json(
        client, "https://api.elections.kalshi.com/v1/search/series", {"query": query, "page_size": 12}
    )
    live = [
        item for item in data.get("current_page") or []
        if any(
            (m.get("yes_bid") or 0) > 0 or 0 < (m.get("yes_ask") or 100) < 100
            for m in item.get("markets") or []
        )
    ]

    def title(item: dict) -> str:
        return f"{item.get('series_title')} {item.get('event_title')} {item.get('event_subtitle')}"

    def everything(item: dict) -> str:
        return title(item) + " ".join(str(m.get("yes_subtitle")) for m in item.get("markets") or [])

    picked = _best(query, live, title, everything)

    async def describe(item: dict) -> str:
        event = await _json(
            client, f"https://api.elections.kalshi.com/trade-api/v2/events/{item['event_ticker']}",
            {"with_nested_markets": "true"},
        )
        event = event.get("event") or {}
        rows = []
        for m in event.get("markets") or []:
            if m.get("status") not in ("active", "open"):
                continue
            bid, ask = float(m.get("yes_bid_dollars") or 0), float(m.get("yes_ask_dollars") or 1)
            last = float(m.get("last_price_dollars") or 0)
            odds = _odds(bid, ask, last)
            if odds is None:
                continue
            strike = m.get("floor_strike")
            strike = strike if strike is not None else m.get("cap_strike")
            order = float(strike) if isinstance(strike, (int, float)) else None
            rows.append((order, -(bid + ask), f"{m.get('yes_sub_title') or m.get('title')} {odds}", m))
        if not rows:
            return ""
        if all(r[0] is not None for r in rows):
            rows.sort(key=lambda r: r[0])
            if len(rows) > 14:  # keep the middle of the ladder
                middle = min(range(len(rows)), key=lambda i: abs(-rows[i][1] - 1.0))
                rows = rows[max(0, middle - 7): middle + 7]
        else:
            rows.sort(key=lambda r: r[1])
        ends = _closes(rows[0][3].get("close_time"))
        subtitle = event.get("sub_title") or item.get("event_subtitle") or ""
        return (
            f"- Kalshi: {event.get('title') or item.get('event_title')} [{subtitle}] | "
            + ", ".join(r[2] for r in rows[:14])
            + f" | closes {ends} | volume ${float(item.get('total_volume') or 0):,.0f}"
        )

    described = await asyncio.gather(*(describe(i) for i in picked[:5]), return_exceptions=True)
    return [d for d in described if isinstance(d, str) and d]


async def polymarket(client: httpx.AsyncClient, query: str) -> list[str]:
    data = await _json(
        client, "https://gamma-api.polymarket.com/public-search",
        {"q": query, "limit_per_type": 8, "events_status": "active"},
    )
    def everything(event: dict) -> str:
        return f"{event.get('title')} " + " ".join(
            f"{m.get('question')} {m.get('groupItemTitle')}" for m in event.get("markets") or []
        )

    events = [e for e in data.get("events") or [] if not e.get("closed")]
    lines = []
    for event in _best(query, events, lambda e: str(e.get("title")), everything):
        rows = []
        for m in event.get("markets") or []:
            if m.get("closed"):
                continue
            try:
                names = json.loads(m.get("outcomes") or "[]")
                price = float(json.loads(m.get("outcomePrices") or "[]")[0])
                bid = float(m["bestBid"]) if m.get("bestBid") is not None else price
                ask = float(m["bestAsk"]) if m.get("bestAsk") is not None else price
            except (TypeError, ValueError, IndexError):
                continue
            odds = _odds(bid, ask, float(m.get("lastTradePrice") or 0))
            if odds is None:
                continue
            option = m.get("groupItemTitle") or ("" if m.get("question") == event.get("title") else m.get("question"))
            if names[:1] != ["Yes"]:  # two teams, over/under
                option = f"{option}: {names[0]}".strip(": ")
            rows.append((m.get("question") != event.get("title"), -price, f"{option or 'Yes'} {odds}"))
        if rows:
            rows.sort(key=lambda r: r[:2])
            lines.append(
                f"- Polymarket: {event.get('title')} | " + ", ".join(r[2] for r in rows[:14])
                + f" | ends {_closes(event.get('endDate'))} | volume ${float(event.get('volume') or 0):,.0f}"
            )
    return lines[:6]


async def manifold(client: httpx.AsyncClient, query: str) -> list[str]:
    data = await _json(
        client, "https://api.manifold.markets/v0/search-markets",
        {"term": query, "limit": 8, "filter": "open"},
    )
    lines = []
    for m in data:
        if m.get("isResolved") or m.get("probability") is None or _hits(query, m.get("question")) < 0.99:
            continue
        closes = m.get("closeTime")
        closes = (
            datetime.fromtimestamp(closes / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            if closes and closes < 4e12 else "?"
        )
        lines.append(
            f"- Manifold (play money): {m.get('question')} | Yes {m['probability']:.0%} "
            f"| closes {closes} | {m.get('uniqueBettorCount', 0)} traders"
        )
    return lines[:5]


async def prediction_markets(client: httpx.AsyncClient, query: str) -> str:
    """Open markets on a topic with their odds."""
    query = " ".join(str(query).split())[:80]
    if not query:
        return "No topic given."
    results = await asyncio.gather(
        kalshi(client, query), polymarket(client, query), manifold(client, query),
        return_exceptions=True,
    )
    lines: list[str] = []
    for name, result in zip(("Kalshi", "Polymarket", "Manifold"), results):
        if isinstance(result, BaseException):
            logger.info(f"{name} search failed: {result!r}"[:200])
        else:
            lines += result
    if not lines:
        return f"No open prediction markets found for {query!r}. Shorter topics (2-3 words) find more."
    return "\n".join(lines)[:6000]
