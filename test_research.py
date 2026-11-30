"""Check the free news research without posting anything to Metaculus.

1. Searches one query on each news source separately and shows what came back.
2. For a few tournament questions the bot has already forecast, runs the new
   research step and prints it.
3. Shows how long recent tournament and MiniBench questions stayed open, and
   how often new ones appear, to check the bot runs often enough.
"""

import asyncio
import logging
import statistics
from datetime import timezone

import httpx
from forecasting_tools import GeneralLlm, MetaculusClient
from forecasting_tools.helpers.metaculus_client import ApiFilter

import free_news
from main import FallTemplateBot2026

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
POST_IDS = [46760, 46761]


async def check_sources() -> None:
    async with httpx.AsyncClient(
        timeout=20, follow_redirects=True, headers={"User-Agent": free_news.USER_AGENT}
    ) as client:
        for name, search in [
            ("Google News", free_news.google_news),
            ("Bing News", free_news.bing_news),
        ]:
            items = await search(client, "Federal Reserve interest rate decision")
            print(f"\n{name}: {len(items)} items")
            for item in items[:4]:
                print("   ", item.line())


def check_research() -> None:
    llm = GeneralLlm(
        model="openrouter/openrouter/free", temperature=0.3, timeout=120, allowed_tries=3
    )
    client = MetaculusClient()
    for post_id in POST_IDS:
        question = client.get_question_by_post_id(post_id)
        print("\n" + "=" * 100)
        print(f"Question {post_id}: {question.question_text}")
        print(f"Opened {question.open_time}, closes {question.close_time}")
        fallback = FallTemplateBot2026._get_research_prompt(question, "free")
        research = asyncio.run(free_news.research(question, llm, fallback))
        print(research)


def check_open_windows() -> None:
    client = MetaculusClient()
    for label, tournament in [
        ("Fall tournament", client.CURRENT_AI_COMPETITION_ID),
        ("MiniBench", client.CURRENT_MINIBENCH_ID),
    ]:
        api_filter = ApiFilter(
            allowed_tournaments=[tournament],
            allowed_statuses=["open", "closed", "resolved"],
            group_question_mode="unpack_subquestions",
        )
        try:
            questions = asyncio.run(client.get_questions_matching_filter(api_filter))
        except Exception as e:  # noqa: BLE001
            print(f"\n{label}: couldn't list questions: {e!r}")
            continue
        timed = [q for q in questions if q.open_time and q.close_time]
        print(f"\n{label}: {len(questions)} questions, {len(timed)} with open/close times")
        if not timed:
            continue
        hours_open = sorted(
            (q.close_time - q.open_time).total_seconds() / 3600 for q in timed
        )
        print(
            "  Hours open: min {:.1f}, median {:.1f}, max {:.1f}".format(
                hours_open[0], statistics.median(hours_open), hours_open[-1]
            )
        )
        opens = sorted({q.open_time.astimezone(timezone.utc) for q in timed})
        print(f"  Distinct opening times: {len(opens)}; most recent:")
        for opened in opens[-12:]:
            batch = [q for q in timed if q.open_time.astimezone(timezone.utc) == opened]
            hours = (batch[0].close_time - batch[0].open_time).total_seconds() / 3600
            print(f"    {opened:%Y-%m-%d %H:%M} UTC: {len(batch)} question(s), open {hours:.1f} h")


def check_full_forecast(post_ids: list[int]) -> None:
    """Run the bot exactly as main.py configures it, but with posting off."""
    import time

    from main import free_model_llms

    bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=5,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        llms=free_model_llms(),
    )
    client = MetaculusClient()
    questions = [client.get_question_by_post_id(post_id) for post_id in post_ids]
    for question in questions:
        print(f"{question.page_url} closes {question.close_time}")
    start = time.monotonic()
    reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    print(f"\n{len(questions)} questions in {(time.monotonic() - start) / 60:.1f} minutes")
    for report in reports:
        if isinstance(report, BaseException):
            print(f"FAILED: {report!r}"[:400])
        else:
            print("=" * 100)
            print(report.explanation[:1500])


if __name__ == "__main__":
    import sys

    if "--full" in sys.argv:
        ids = sys.argv[sys.argv.index("--full") + 1]
        check_full_forecast([int(i) for i in ids.split(",")])
    else:
        asyncio.run(check_sources())
        check_open_windows()
        check_research()
