"""Free news search for the bot's research step.

The bot runs on OpenRouter's free models, which can't browse the web. On their
own they "research" from memory, which can be months out of date. This module
pulls recent headlines from Google News and Bing News RSS search (no API keys,
no cost), so the research step can work from real, dated news.

Everything here fails soft: if a source is down or blocks us, it returns
nothing and the bot carries on as before.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import httpx

import market_data

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
PER_SOURCE_PER_QUERY = 8  # keep each source's top hits (its own relevance order)
MAX_ITEMS = 30
MAX_AGE_DAYS = 730


@dataclass
class NewsItem:
    title: str
    source: str
    published: datetime | None
    snippet: str
    link: str
    found_by: str

    def line(self) -> str:
        date = self.published.strftime("%Y-%m-%d") if self.published else "undated"
        text = f"- {date} | {self.source or 'unknown source'} | {self.title}"
        if self.snippet and _key(self.snippet)[:40] != _key(self.title)[:40]:
            text += f" — {self.snippet[:300]}"
        return text


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _clean(text: str | None) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


async def _fetch(client: httpx.AsyncClient, url: str) -> str | None:
    try:
        response = await client.get(url)
    except Exception as e:  # noqa: BLE001 - any network problem means "no results"
        logger.info(f"News search failed for {url[:90]}: {e!r}")
        return None
    if response.status_code != 200:
        logger.info(f"News search got HTTP {response.status_code} from {url[:90]}")
        return None
    return response.text


def _rss_items(text: str | None) -> list[ET.Element]:
    if not text:
        return []
    try:
        return list(ET.fromstring(text).iter("item"))
    except ET.ParseError:
        return []


async def google_news(client: httpx.AsyncClient, query: str) -> list[NewsItem]:
    url = (
        "https://news.google.com/rss/search?q="
        f"{quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    )
    items = []
    for item in _rss_items(await _fetch(client, url))[:PER_SOURCE_PER_QUERY]:
        title = _clean(item.findtext("title"))
        source_el = item.find("source")
        source = _clean(source_el.text) if source_el is not None else ""
        if source and title.endswith(f" - {source}"):  # Google appends " - Source"
            title = title[: -len(source) - 3]
        items.append(
            NewsItem(
                title=title,
                source=source,
                published=_parse_date(item.findtext("pubDate")),
                snippet="",
                link=item.findtext("link") or "",
                found_by="google",
            )
        )
    return items


async def bing_news(client: httpx.AsyncClient, query: str) -> list[NewsItem]:
    url = f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss"
    items = []
    for item in _rss_items(await _fetch(client, url))[:PER_SOURCE_PER_QUERY]:
        source = ""
        for child in item:  # <News:Source> sits in Bing's own namespace
            if child.tag.lower().endswith("source"):
                source = _clean(child.text)
        items.append(
            NewsItem(
                title=_clean(item.findtext("title")),
                source=source,
                published=_parse_date(item.findtext("pubDate")),
                snippet=_clean(item.findtext("description")),
                link=item.findtext("link") or "",
                found_by="bing",
            )
        )
    return items


async def search_news(queries: list[str]) -> list[NewsItem]:
    """Search every query on both sources; return unique items, newest first."""
    async with httpx.AsyncClient(
        timeout=20,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
    ) as client:
        tasks = []
        for query in queries:
            tasks.append(google_news(client, query))
            tasks.append(bing_news(client, query))
        results = await asyncio.gather(*tasks, return_exceptions=True)

    cutoff = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_DAYS)
    seen: set[str] = set()
    unique: list[NewsItem] = []
    for result in results:
        if not isinstance(result, list):
            continue
        for item in result:
            key = _key(item.title)[:70]
            if not key or key in seen:
                continue
            if item.published and item.published < cutoff:
                continue
            seen.add(key)
            unique.append(item)
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    unique.sort(key=lambda i: i.published or oldest, reverse=True)
    return unique[:MAX_ITEMS]


def title_query(question_text: str) -> str:
    """A plain search query made from the question title, no model needed."""
    text = re.sub(r"\([^)]*\)", " ", question_text)
    text = re.sub(r"['’]s\b", "", text)  # possessives: "Merck's" -> "Merck"
    text = re.sub(
        r"^\s*(will|what will|what|how many|how much|when will|which|who will|"
        r"is|are|does|do|did|has|have)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b(be|the|a|an|of|on|in|by|before|after|than|at)\b", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"[?\"'“”‘’:]", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:120]


QUERY_PROMPT = """\
Write 3 short news search queries (3 to 7 words each) that would find the
latest news needed to forecast the question below. Use the key names,
organisations, products and terms from the question. Write one query per
line, with no numbering, quotes or other text.

Question: {question}
"""


async def make_queries(question_text: str, llm) -> list[str]:
    """The title query plus up to 3 queries written by the model."""
    queries = [title_query(question_text)]
    try:
        answer = await llm.invoke(QUERY_PROMPT.format(question=question_text))
        for line in str(answer).splitlines():
            line = re.sub(r"^[\s\-\*\d\.\)]+", "", line).strip().strip("\"'")
            if 2 <= len(line.split()) <= 10 and len(queries) < 4:
                if _key(line) not in {_key(q) for q in queries}:
                    queries.append(line)
    except Exception as e:  # noqa: BLE001 - the title query alone still works
        logger.info(f"Couldn't get search queries from the model: {e!r}")
    return [q for q in queries if q]


def format_items(items: list[NewsItem]) -> str:
    return "\n".join(item.line() for item in items)


WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_ARTICLES = 2
WIKI_CHARS = 1500


async def wikipedia_background(queries: list[str]) -> list[tuple[str, str]]:
    """Intro paragraphs of the Wikipedia articles that best match the queries.

    A second, different kind of source: background facts and past numbers
    (the base rates a forecaster starts from) that news headlines don't give.
    Fails soft: returns [] on any problem.
    """
    titles: list[str] = []
    try:
        async with httpx.AsyncClient(
            timeout=20, headers={"User-Agent": "metac-bot-template (forecasting bot)"}
        ) as client:
            for query in queries:
                r = await client.get(
                    WIKI_API,
                    params={"action": "query", "list": "search", "srsearch": query,
                            "srlimit": 2, "format": "json"},
                )
                for hit in r.json().get("query", {}).get("search", []):
                    if hit["title"] not in titles:
                        titles.append(hit["title"])
                if len(titles) >= WIKI_ARTICLES:
                    break
            if not titles:
                return []
            r = await client.get(
                WIKI_API,
                params={"action": "query", "prop": "extracts", "exintro": 1,
                        "explaintext": 1, "redirects": 1, "format": "json",
                        "titles": "|".join(titles[:WIKI_ARTICLES])},
            )
            pages = r.json().get("query", {}).get("pages", {}).values()
            return [
                (page["title"], re.sub(r"\s+", " ", page.get("extract", ""))[:WIKI_CHARS])
                for page in pages
                if page.get("extract")
            ]
    except Exception as e:  # noqa: BLE001
        logger.info(f"Wikipedia lookup failed: {e!r}")
        return []


def format_background(articles: list[tuple[str, str]]) -> str:
    return "\n".join(f"- {title}: {extract}" for title, extract in articles)


def research_prompt(
    question, headlines: str, wiki_background: str = "", market: str = ""
) -> str:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    background = (question.background_info or "")[:2500]
    return (
        "You are an assistant to a superforecaster. The superforecaster will "
        "give you a question they intend to forecast on. Write a concise but "
        "detailed rundown of the most relevant news, including how the "
        "question would resolve based on current information. "
        "You do not produce forecasts yourself.\n\n"
        f"Today is {today}. Below are news headlines from a web search, with "
        "their dates and sources. Base the rundown on them where they are "
        "relevant, and give dates. Your own knowledge may be out of date: "
        "where it conflicts with dated headlines, trust the headlines. If the "
        "headlines don't cover something important, say it is unknown rather "
        "than guessing. Ignore headlines that aren't about this question.\n\n"
        f"Question:\n{question.question_text}\n\n"
        "This question's outcome will be determined by the specific criteria "
        f"below:\n{question.resolution_criteria}\n\n"
        f"{question.fine_print or ''}\n\n"
        f"Background:\n{background}\n\n"
        f"News headlines (newest first):\n{headlines}\n"
        + (
            "\nBackground from Wikipedia (for context and past numbers, "
            f"which may be out of date):\n{wiki_background}\n"
            if wiki_background
            else ""
        )
        + (
            "\nCurrent market data (more up to date than the headlines for "
            f"prices):\n{market}\n"
            if market
            else ""
        )
    )


async def research(question, llm, fallback_prompt: str) -> str:
    """Research a question from free news headlines.

    If the search finds nothing, falls back to the model's own knowledge
    (what the template did before), using fallback_prompt.
    """
    queries: list[str] = []
    articles: list[tuple[str, str]] = []
    market = ""
    try:
        queries, market = await asyncio.gather(
            make_queries(question.question_text, llm),
            market_data.market_block(question, llm),
        )
        items, articles = await asyncio.gather(
            search_news(queries), wikipedia_background(queries)
        )
    except Exception as e:  # noqa: BLE001 - never let search break a forecast
        logger.info(f"News search failed for {question.page_url}: {e!r}")
        items = []
    if not items:
        logger.info(
            f"No news found for {question.page_url} (queries {queries}); "
            "researching from the model's own knowledge"
        )
        answer = await llm.invoke(fallback_prompt)
        return f"{answer}\n\n{market}" if market else answer

    logger.info(
        f"News search for {question.page_url}: {len(items)} headlines, "
        f"{len(articles)} Wikipedia articles, from queries {queries}"
    )
    headlines = format_items(items)
    background = format_background(articles)
    summary = await llm.invoke(research_prompt(question, headlines, background, market))
    return (
        f"{summary}\n\n"
        + (f"{market}\n\n" if market else "")
        + f"#### News headlines found by search (newest first)\n{headlines}"
    )
