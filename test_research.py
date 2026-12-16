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
from datetime import datetime, timezone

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
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        required_successful_predictions=0.3,  # as main.py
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


def check_open_questions(tournament: str) -> None:
    """Forecast one open question of each type in a tournament, posting off."""
    client = MetaculusClient()
    picked: dict[str, int] = {}
    for question in client.get_all_open_questions_from_tournament(tournament):
        kind = type(question).__name__
        if kind not in picked and question.id_of_post:
            picked[kind] = question.id_of_post
    print(f"Open questions picked from {tournament}: {picked}")
    check_full_forecast(list(picked.values())[:4])


def check_market(post_ids: list[int]) -> None:
    """The market-data block research would add for each question."""
    import market_data
    from main import FREE_MODEL, STRONG_FREE_MODEL, PacedLlm

    llm = PacedLlm(model=STRONG_FREE_MODEL, fallback_models=[FREE_MODEL])
    client = MetaculusClient()
    for post_id in post_ids:
        try:
            question = client.get_question_by_post_id(post_id)
        except Exception as e:  # noqa: BLE001
            print(f"== {post_id}: can't load ({type(e).__name__})")
            continue
        block = asyncio.run(market_data.market_block(question, llm))
        print(f"== {post_id}: {question.question_text[:90]}")
        print(block or "(no market block)")


def ping(model: str) -> None:
    """One tiny request to a model, with and without a system prompt."""
    import litellm

    for messages in (
        [{"role": "user", "content": "Reply with the single word OK."}],
        [{"role": "system", "content": "You are terse."},
         {"role": "user", "content": "Reply with the single word OK."}],
    ):
        try:
            reply = asyncio.run(litellm.acompletion(model=model, messages=messages, max_tokens=300))
            print(f"{model} ({len(messages)} messages): {str(reply.choices[0].message.content)[:30]!r} "
                  f"usage={reply.usage.total_tokens if reply.usage else '?'}")
        except Exception as e:  # noqa: BLE001
            print(f"{model} ({len(messages)} messages): {type(e).__name__}: {str(e)[:200]}")


def list_free_models() -> None:
    """Which free models OpenRouter offers right now, and whether the strong
    ones answer. Then check that a fallback list (extra_body models) works."""
    import os
    import time

    import litellm

    data = httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    free = sorted((m for m in data if m["id"].endswith(":free")), key=lambda m: m["id"])
    print(f"{len(free)} free models:")
    for m in free:
        print(f"  {m['id']:<62} context={m.get('context_length')}")

    key = os.environ["OPENROUTER_API_KEY"]
    families = ("deepseek", "kimi", "qwen", "nemotron", "glm", "gpt-oss", "llama",
                "gemini", "mistral", "grok", "minimax", "hermes")
    candidates = [m["id"] for m in free if any(f in m["id"].lower() for f in families)]
    print(f"\nPinging {len(candidates)} candidates:")
    for model_id in candidates:
        start = time.monotonic()
        try:
            r = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "What is 17 + 25? Answer with the number only."}],
                    "max_tokens": 400,
                },
                timeout=90,
            )
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            answer = ""
            if r.status_code == 200 and body.get("choices"):
                answer = (body["choices"][0]["message"].get("content") or "").strip()[:40]
            err = body.get("error", {}).get("message", "")[:80] if isinstance(body.get("error"), dict) else ""
            print(f"  {model_id:<62} HTTP {r.status_code} {time.monotonic() - start:5.1f}s  {answer!r} {err}")
        except Exception as e:  # noqa: BLE001
            print(f"  {model_id:<62} failed: {e!r}"[:200])
        time.sleep(4)

    if candidates:
        print("\nFallback-list test through litellm:")
        first = candidates[0]
        response = asyncio.run(
            litellm.acompletion(
                model=f"openrouter/{first}",
                messages=[{"role": "user", "content": "Say hi."}],
                extra_body={"models": [first, "openrouter/free"]},
                max_tokens=200,
            )
        )
        print(f"  asked for {first} (+ router fallback); answered by {response.model}")


def list_model_prices() -> None:
    """Prices of the strongest paid models on OpenRouter (USD per million tokens)."""
    data = httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    families = ("openai/gpt-5", "openai/o", "anthropic/claude", "google/gemini-3",
                "deepseek/", "x-ai/grok", "qwen/qwen3", "moonshotai/kimi", "nvidia/nemotron",
                "z-ai/glm", "minimax/")
    rows = []
    for m in data:
        mid = m["id"]
        if mid.endswith(":free") or not mid.startswith(families):
            continue
        pricing = m.get("pricing", {})
        try:
            prompt = float(pricing.get("prompt", 0)) * 1e6
            completion = float(pricing.get("completion", 0)) * 1e6
        except (TypeError, ValueError):
            continue
        rows.append((mid, prompt, completion, m.get("created", 0)))
    for mid, prompt, completion, created in sorted(rows, key=lambda r: (r[0].split("/")[0], -r[3])):
        print(f"  {mid:<55} in ${prompt:7.3f}/M  out ${completion:7.3f}/M")


def probe_seasons() -> None:
    """Which FutureEval season tournaments exist, and how many questions each has."""
    from main import seasonal_tournament_slugs

    client = MetaculusClient()
    slugs = ["summer-futureeval-2026", "fall-futureeval-2026",
             "spring-futureeval-2027", "summer-futureeval-2027"]
    print("Slugs the bot will try now:", seasonal_tournament_slugs(datetime.now(timezone.utc)))
    for slug in seasonal_tournament_slugs(datetime.now(timezone.utc)) + ["minibench"]:
        try:  # exactly what main.py's tournament mode calls
            n = len(client.get_all_open_questions_from_tournament(slug))
            print(f"  get_all_open_questions_from_tournament({slug!r}): {n}")
        except Exception as e:  # noqa: BLE001
            print(f"  get_all_open_questions_from_tournament({slug!r}): error {type(e).__name__}")
    for slug in slugs:
        for statuses in (["open"], ["upcoming"], ["closed", "resolved"]):
            api_filter = ApiFilter(allowed_tournaments=[slug], allowed_statuses=statuses)
            try:
                questions = asyncio.run(
                    client.get_questions_matching_filter(api_filter, num_questions=5)
                )
                print(f"  {slug:<26} {'/'.join(statuses):<16} {len(questions)} question(s)")
            except Exception as e:  # noqa: BLE001
                print(f"  {slug:<26} {'/'.join(statuses):<16} error {type(e).__name__}: {str(e)[:120]}")


def gemini_quota() -> None:
    """List the Gemini models this key can call, then send one tiny request to
    each Flash or Pro model and print whether the free tier allows it."""
    import json
    import os
    import re
    import urllib.request

    import litellm

    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        models = json.load(response)["models"]
    names = sorted(
        m["name"].removeprefix("models/")
        for m in models
        if "generateContent" in m.get("supportedGenerationMethods", [])
    )
    print("Models:", ", ".join(names))
    skip = ("lite", "image", "tts", "audio", "live", "embedding", "robotics", "computer")
    for name in names:
        if not ("flash" in name or "pro" in name) or any(k in name for k in skip):
            continue
        try:
            asyncio.run(litellm.acompletion(
                model=f"gemini/{name}",
                messages=[{"role": "user", "content": "Say OK."}],
                max_tokens=200,
            ))
            print(f"{name}: OK")
        except Exception as e:  # noqa: BLE001
            text = str(e)
            limit = re.search(r"limit: (\d+)", text)
            quota = re.search(r'"quotaId": "([^"]+)"', text)
            status = re.search(r'"status": "([^"]+)"', text)
            counted_as = re.search(r'"quotaDimensions": \{[^}]*"model": "([^"]+)"', text)
            print(
                f"{name}: {type(e).__name__} "
                f"status={status.group(1) if status else '-'} "
                f"limit={limit.group(1) if limit else '-'} "
                f"quota={quota.group(1) if quota else '-'} "
                f"counted_as={counted_as.group(1) if counted_as else '-'}"
            )

def tournament_activity() -> None:
    """Questions each tournament opened in the last 10 days, and which ones the
    bot forecast (Metaculus reports our forecasts back), to spot misses."""
    from collections import Counter
    from datetime import timedelta

    client = MetaculusClient()
    now = datetime.now(timezone.utc)
    since = now - timedelta(days=12)
    for slug in ["minibench", "fall-futureeval-2026", "market-pulse-26q4"]:
        api_filter = ApiFilter(
            allowed_tournaments=[slug],
            allowed_statuses=["open", "closed", "resolved", "upcoming"],
            open_time_gt=since,
        )
        try:
            questions = asyncio.run(client.get_questions_matching_filter(
                api_filter, num_questions=300, error_if_question_target_missed=False))
        except Exception as e:  # noqa: BLE001
            print(f"== {slug}: error {type(e).__name__}: {str(e)[:200]}")
            continue
        def t(d):
            return d.astimezone(timezone.utc).strftime("%m-%d %H:%M") if d else "?"
        opened = [q for q in questions if q.open_time and q.open_time <= now]
        upcoming = sorted((q for q in questions if q.open_time and q.open_time > now), key=lambda q: q.open_time)
        done = [q for q in opened if q.already_forecasted]
        print(f"== {slug}: {len(opened)} opened since {since:%m-%d}, bot forecast {len(done)}; "
              f"{len(upcoming)} upcoming" + (f", first opens {t(upcoming[0].open_time)} UTC" if upcoming else ""))
        by_day = Counter(q.open_time.astimezone(timezone.utc).strftime("%m-%d") for q in opened)
        by_day_done = Counter(q.open_time.astimezone(timezone.utc).strftime("%m-%d") for q in done)
        print("   opened/forecast by day: " + ", ".join(f"{d} {by_day[d]}/{by_day_done[d]}" for d in sorted(by_day)))
        windows = sorted(((q.close_time - q.open_time).total_seconds() / 3600) for q in opened if q.close_time)
        if windows:
            print(f"   open window hours: min {windows[0]:.1f}, median {windows[len(windows)//2]:.1f}")
        missed = sorted((q for q in opened if not q.already_forecasted), key=lambda q: q.open_time)
        for q in missed[:8]:
            print(f"   MISSED q{q.id_of_question} open {t(q.open_time)} close {t(q.close_time)} "
                  f"{q.state.value if q.state else '?'} {q.question_text[:50]}")


def _api(path: str, params: dict | None = None) -> dict:
    """GET from the Metaculus API, waiting out its rate limit (429)."""
    import os
    import time

    for attempt in range(1, 7):
        time.sleep(1.5)
        response = httpx.get(
            f"https://www.metaculus.com/api{path}", params=params, timeout=60,
            headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"},
        )
        if response.status_code != 429 or attempt == 6:
            response.raise_for_status()
            return response.json()
        wait = int(response.headers.get("Retry-After") or 20 * attempt)
        print(f"  (rate limited; waiting {wait}s)")
        time.sleep(min(wait, 120))
    raise RuntimeError("unreachable")


def _questions_in(post: dict) -> list[dict]:
    """The question dicts inside a post (one, or several for a group)."""
    found = [post["question"]] if isinstance(post.get("question"), dict) else []
    found += (post.get("group_of_questions") or {}).get("questions") or []
    return found


def bot_scores() -> None:
    """The bot's peer scores on resolved questions, and its leaderboard place."""
    me = _api("/users/me/")
    my_id = me.get("id")
    print(f"bot account: {me.get('username')} (id {my_id})")
    projects: dict[str, int] = {"fall-futureeval-2026": 33121, "market-pulse-26q4": 33131}
    # Each MiniBench round is its own project: find them from one of their posts
    # (46850 is from the Nov 30 round, 47086 from the Dec 14 round).
    for post_id in (46850, 47086):
        try:
            post = _api(f"/posts/{post_id}/")
            groups = post.get("projects") or {}
            found = list(groups.get("tournament") or [])
            if isinstance(groups.get("default_project"), dict):
                found.append(groups["default_project"])
            for project in found:
                projects[project.get("slug")] = project.get("id")
            if not found:
                print(f"  post {post_id}: projects keys {list(post.get('projects') or {})}")
        except Exception as e:  # noqa: BLE001
            print(f"  post {post_id}: {type(e).__name__}: {str(e)[:100]}")
    print("projects:", projects)
    for slug, project_id in projects.items():
        print(f"== {slug} (project {project_id})")
        try:
            data = _api(f"/leaderboards/project/{project_id}/")
            boards = data if isinstance(data, list) else [data]
            if boards and isinstance(boards[0], dict) and "entries" not in boards[0]:
                boards = [{"entries": boards}]  # a bare list of entries
            for board in boards:
                if not isinstance(board, dict):
                    print(f"   (leaderboard item type {type(board).__name__})")
                    continue
                entries = board.get("entries") or []
                ranked = [e for e in entries if isinstance(e, dict) and e.get("score") is not None]
                mine = next((e for e in ranked if (e.get("user") or {}).get("id") == my_id), None)
                mine = mine or board.get("userEntry") or board.get("user_entry")
                label = board.get("name") or board.get("score_type") or board.get("leaderboard_type") or ""
                print(f"   leaderboard {label}: {len(ranked)} ranked; bot: " + (
                    f"rank {mine.get('rank')}, score {mine.get('score')}, "
                    f"prize {mine.get('prize') or mine.get('take') or mine.get('percent_prize')}"
                    if mine else "not listed"))
                for e in ranked[:3]:
                    print(f"     top: rank {e.get('rank')} {(e.get('user') or {}).get('username')} "
                          f"score {e.get('score')} prize {e.get('prize') or e.get('take')}")
                if not ranked:
                    print(f"   (keys: {list(board)[:14]})")
        except Exception as e:  # noqa: BLE001
            print(f"   leaderboard error {type(e).__name__}: {str(e)[:120]}")


def paid_check() -> None:
    """The OpenRouter key's spending, then one tiny request to paid Gemini."""
    import litellm

    from main import PAID_GEMINI_MODEL, openrouter_key_info, paid_gemini_allowed

    keys = ("usage", "usage_daily", "limit", "limit_remaining", "is_free_tier",
            "free_model_daily_requests")
    info = openrouter_key_info() or {}
    print("key before:", {k: info.get(k) for k in keys})
    print("paid Gemini allowed:", paid_gemini_allowed())
    try:
        reply = asyncio.run(litellm.acompletion(
            model=PAID_GEMINI_MODEL,
            messages=[{"role": "user", "content": "Reply with the single word OK."}],
            max_tokens=400,
        ))
        print(f"model: {reply.model} | reply: {str(reply.choices[0].message.content)[:40]!r} "
              f"| usage: {reply.usage}")
    except Exception as e:  # noqa: BLE001
        print(f"paid request failed: {type(e).__name__}: {str(e)[:300]}")
    print("key after:", {k: (openrouter_key_info() or {}).get(k) for k in ("usage", "usage_daily")})


if __name__ == "__main__":
    import sys

    if "--ping" in sys.argv:
        ping(sys.argv[sys.argv.index("--ping") + 1])
    if "--market" in sys.argv:
        check_market([int(x) for x in sys.argv[sys.argv.index("--market") + 1].split(",")])
    elif "--full-open" in sys.argv:
        check_open_questions(sys.argv[sys.argv.index("--full-open") + 1])
    elif "--paid-check" in sys.argv:
        paid_check()
    elif "--scores" in sys.argv:
        bot_scores()
    elif "--tournament-activity" in sys.argv:
        tournament_activity()
        bot_scores()
    elif "--gemini-quota" in sys.argv:
        gemini_quota()
    elif "--seasons" in sys.argv:
        probe_seasons()
    elif "--prices" in sys.argv:
        list_model_prices()
    elif "--list-free-models" in sys.argv:
        list_free_models()
    elif "--full" in sys.argv:
        ids = sys.argv[sys.argv.index("--full") + 1]
        check_full_forecast([int(i) for i in ids.split(",")])
    else:
        asyncio.run(check_sources())
        check_open_windows()
        check_research()
