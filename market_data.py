"""Current prices for questions about a traded market (free, no keys).

The research step only has news headlines, which often lack today's price: in
the first MiniBench round the bot lost 155 points on a share-price threshold
(Norse Atlantic) and others on a Treasury yield and Argentina's country risk,
partly for want of the current value and how much it usually moves.

Here the model names a Yahoo Finance ticker when a question is about something
that trades (a share, index, currency pair, crypto, commodity future or bond
yield); the daily closes then give a short block for the research: the latest
close, recent changes, and the range typical moves would cover by the time the
question resolves. Anything that fails just leaves the block out.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone

import httpx

logger = logging.getLogger(__name__)

TICKER_PROMPT = """Is this forecasting question about the price or level of something that trades on a market and has a Yahoo Finance ticker: a share, stock index, currency pair, cryptocurrency, commodity future, or government bond yield?
If yes, the answer is its Yahoo Finance ticker, for example AAPL, NORSE.OL, ^GSPC, EURUSD=X, BTC-USD, GC=F or ^TNX.
Shares listed outside the US need Yahoo's exchange suffix: .OL Oslo, .L London, .PA Paris, .DE Germany, .AS Amsterdam, .MI Milan, .MC Madrid, .ST Stockholm, .NS India (NSE), .T Tokyo, .HK Hong Kong, .KS Korea, .AX Australia, .TO Toronto, .SA Brazil.
If not, or if you're not sure which ticker it is, the answer is NONE.

End your reply with a last line in exactly this form: "TICKER: <ticker>" or "TICKER: NONE".

Question: {question}"""

TICKER_PATTERN = re.compile(r"^[\^A-Za-z0-9][A-Za-z0-9.=\-^]{0,19}$")
Z_90 = 1.2816  # standard normal 90th percentile


@dataclass
class Quote:
    ticker: str
    name: str
    currency: str
    dates: list[date]
    closes: list[float]


def parse_ticker(answer: str) -> str | None:
    """The ticker in the model's reply, or None for NONE or anything odd."""
    marked = re.findall(r"TICKER:\s*\**\s*([^\s*`\"']+)", str(answer), re.I)
    if marked:
        word = marked[-1].strip(" .")
        if word.upper() == "NONE" or not TICKER_PATTERN.match(word):
            return None
        return word if word.startswith("^") else word.upper()
    for line in reversed(str(answer).strip().splitlines()):
        word = line.strip().strip("`*\"' .")
        if not word:
            continue
        if word.upper() == "NONE" or not TICKER_PATTERN.match(word):
            return None
        return word.upper() if not word.startswith("^") else word
    return None


async def fetch_quote(ticker: str) -> Quote | None:
    """Daily closes for the last 6 months from Yahoo Finance's chart API."""
    async with httpx.AsyncClient(
        timeout=20, headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True
    ) as client:
        for host in ("query1", "query2"):
            url = f"https://{host}.finance.yahoo.com/v8/finance/chart/{ticker}"
            try:
                response = await client.get(url, params={"range": "6mo", "interval": "1d"})
                response.raise_for_status()
                result = response.json()["chart"]["result"][0]
            except Exception as e:  # noqa: BLE001
                logger.info(f"Yahoo quote for {ticker} from {host} failed: {e!r}")
                continue
            meta = result.get("meta") or {}
            offset = int(meta.get("gmtoffset") or 0)
            dates: list[date] = []
            closes: list[float] = []
            quote = (result.get("indicators") or {}).get("quote") or [{}]
            for ts, close in zip(result.get("timestamp") or [], quote[0].get("close") or []):
                if close is None:
                    continue
                day = datetime.fromtimestamp(ts + offset, tz=timezone.utc).date()
                if dates and day == dates[-1]:
                    closes[-1] = float(close)
                else:
                    dates.append(day)
                    closes.append(float(close))
            if not closes:
                return None
            name = meta.get("longName") or meta.get("shortName") or ticker
            return Quote(ticker, name, meta.get("currency") or "", dates, closes)
    return None


def trading_days_until(end: date, today: date) -> int:
    """Weekdays after today up to and including end."""
    days = 0
    ordinal = today.toordinal() + 1
    while ordinal <= end.toordinal():
        if date.fromordinal(ordinal).weekday() < 5:
            days += 1
        ordinal += 1
    return days


def _number(value: float) -> str:
    if value == 0:
        return "0"
    digits = max(2, 4 - int(math.floor(math.log10(abs(value)))) - 1)
    return f"{value:,.{min(digits, 8)}f}"


def describe(quote: Quote, resolves: date | None, today: date) -> str | None:
    """The research block for a quote, or None if the data is too old or thin."""
    if len(quote.closes) < 25 or (today - quote.dates[-1]).days > 10:
        return None
    closes = quote.closes
    last = closes[-1]
    returns = [
        math.log(b / a) for a, b in zip(closes[-61:-1], closes[-60:]) if a > 0 and b > 0
    ]
    if len(returns) < 20:
        return None
    mean = sum(returns) / len(returns)
    daily_sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / (len(returns) - 1))

    def change(n: int) -> str:
        return f"{(last / closes[-1 - n] - 1) * 100:+.1f}%" if len(closes) > n else "n/a"

    lines = [
        f"#### Market data (Yahoo Finance {quote.ticker}: {quote.name}"
        + (f", {quote.currency}" if quote.currency else "") + ")",
        f"- Latest close: {_number(last)} on {quote.dates[-1].isoformat()}",
        f"- Change: {change(5)} over 5 trading days, {change(20)} over 20",
        f"- Range over the last 60 trading days: {_number(min(closes[-60:]))} to "
        f"{_number(max(closes[-60:]))}",
        f"- Typical daily move over the last 60 trading days: {daily_sd * 100:.1f}%",
    ]
    if resolves and resolves > today:
        n = trading_days_until(resolves, today)
        if n > 0:
            spread = daily_sd * math.sqrt(n)
            low, high = last * math.exp(-Z_90 * spread), last * math.exp(Z_90 * spread)
            lines.append(
                f"- If it keeps moving like that, over the {n} trading days to "
                f"{resolves.isoformat()} the close would land between {_number(low)} and "
                f"{_number(high)} about 80% of the time (one standard deviation: "
                f"{spread * 100:.1f}%)."
            )
    lines.append(
        "- Check that this ticker is the instrument the question asks about; "
        "ignore this block if it isn't."
    )
    return "\n".join(lines)


async def market_block(question, llm) -> str:
    """A market-data block for the research, or "" if not a market question.
    Never raises: research must not fail because of it."""
    try:
        return await _market_block(question, llm)
    except Exception as e:  # noqa: BLE001
        logger.info(f"Market data failed for {question.page_url}: {e!r}")
        return ""


async def _market_block(question, llm) -> str:
    answer = await llm.invoke(TICKER_PROMPT.format(question=question.question_text))
    ticker = parse_ticker(answer)
    if not ticker:
        logger.info(f"No ticker for {question.page_url}: {str(answer)[-60:]!r}")
        return ""
    quote = await fetch_quote(ticker)
    if quote is None:
        logger.info(f"No Yahoo data for {ticker} ({question.page_url})")
        return ""
    resolves = question.scheduled_resolution_time or question.close_time
    today = datetime.now(timezone.utc).date()
    block = describe(quote, resolves.date() if resolves else None, today)
    if not block:
        logger.info(f"Market data for {ticker} too old or thin (last {quote.dates[-1]})")
    else:
        logger.info(f"Market data for {question.page_url}: {ticker} last {quote.closes[-1]}")
    return block or ""


async def _demo() -> None:  # pragma: no cover - manual check
    quote = await fetch_quote("BTC-USD")
    print(describe(quote, None, datetime.now(timezone.utc).date()) if quote else "no data")


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_demo())
