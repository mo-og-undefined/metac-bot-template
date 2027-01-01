"""News articles from AskNews, if there's an ASKNEWS_API_KEY.

Their Pro plan has about 500 credits a month and takes a request every 2 seconds.
Searching the last 48 hours costs 1 credit, going back further costs 5.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time

logger = logging.getLogger(__name__)

SECONDS_BETWEEN = 2.2
ARTICLES = 10  # the most Pro allows
SUMMARY_CHARS = 700
GIVE_UP_AFTER = 2  # failures in a row, then no more for this run

_next_start = 0.0
_failures = 0
credits_used = 0


def available() -> bool:
    return bool((os.getenv("ASKNEWS_API_KEY") or "").strip()) and _failures < GIVE_UP_AFTER


def _line(article) -> str:
    day = article.pub_date.strftime("%Y-%m-%d") if article.pub_date else "undated"
    title = re.sub(r"\s+", " ", article.eng_title or article.title or "").strip()
    summary = re.sub(r"\s+", " ", article.summary or "").strip()
    if len(summary) > SUMMARY_CHARS:
        summary = summary[:SUMMARY_CHARS].rsplit(" ", 1)[0] + " ..."
    return f"- {day} | {article.source_id} | {title} | {article.article_url}\n  {summary}"


async def _search(question: str, hours_back: int):
    from asknews_sdk import AsyncAskNewsSDK

    global _next_start
    now = time.monotonic()
    start = max(now, _next_start)
    _next_start = start + SECONDS_BETWEEN
    await asyncio.sleep(start - now)
    key = os.environ["ASKNEWS_API_KEY"].strip()
    async with AsyncAskNewsSDK(api_key=key, scopes={"news"}, timeout=40) as client:
        return await client.news.search_news(
            query=question[:1000],
            n_articles=ARTICLES,
            hours_back=hours_back,
            method="nl",  # takes whole questions
            return_type="dicts",
        )


async def news(question: str, hours_back: int = 48) -> str:
    """Summaries of the best matching articles, newest first."""
    global _failures, credits_used
    if not available():
        return "No AskNews this time."
    for attempt in (1, 2):
        try:
            reply = await _search(question, hours_back)
            break
        except Exception as e:
            if "Limit Exceeded" in str(e) and attempt == 1:
                await asyncio.sleep(3)
                continue
            _failures += 1
            logger.info(
                f"AskNews failed ({type(e).__name__}: {str(e)[:160]})"
                + ("; not asking again in this run" if _failures >= GIVE_UP_AFTER else "")
            )
            return f"Couldn't search AskNews ({type(e).__name__})."
    _failures = 0
    cost = reply.usage.credits if reply.usage else (1 if hours_back <= 48 else 5)
    credits_used += cost
    articles = sorted(reply.as_dicts or [], key=lambda a: str(a.pub_date), reverse=True)
    logger.info(f"AskNews: {len(articles)} articles for {cost} credits, {credits_used} in this run")
    return "\n".join(map(_line, articles)) or "No articles found."
