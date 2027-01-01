"""Checks. Nothing gets posted, except --posting in the bot testing area."""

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
        except Exception as e:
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
    """Full forecast, posting off."""
    import time

    import main
    import research_agent
    from main import free_model_llms, openrouter_key_info

    if "--partners" in sys.argv:
        main.ONE_PARTNER_ABOVE_USD = main.TWO_PARTNERS_ABOVE_USD = 0
    if "--free" in sys.argv:  # free models only, like MiniBench when credit is short
        main.SEASON_FIRST_USD = 1e9
    if "--cheap-reserves" in sys.argv:  # as if the free models are used up
        main.RESERVE_REVIEWERS = main.CHEAP_REVIEWERS
        main.RESERVE_FORECASTERS = main.CHEAP_FORECASTERS
    bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        required_successful_predictions=0.3,
        llms=free_model_llms(),
    )
    bot.is_minibench = "--free" in sys.argv
    client = MetaculusClient()
    questions = [client.get_question_by_post_id(post_id) for post_id in post_ids]
    for question in questions:
        print(f"{question.page_url} closes {question.close_time}")
    start = time.monotonic()
    reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    print(f"\n{len(questions)} questions in {(time.monotonic() - start) / 60:.1f} minutes")
    print("OpenRouter spending now:", (openrouter_key_info() or {}).get("usage"))
    print(f"This run: ${main.PacedLlm._paid_usd:.3f} on models, "
          f"${research_agent.spent_usd:.3f} on searches")
    for report in reports:
        if isinstance(report, BaseException):
            print(f"FAILED: {report!r}"[:400])
        else:
            print("=" * 100)
            print(report.explanation[:1500])


def check_open_questions(tournament: str) -> None:
    """One open question of each type, posting off."""
    client = MetaculusClient()
    picked: dict[str, int] = {}
    for question in client.get_all_open_questions_from_tournament(tournament):
        kind = type(question).__name__
        if kind not in picked and question.id_of_post:
            picked[kind] = question.id_of_post
    print(f"Open questions picked from {tournament}: {picked}")
    check_full_forecast(list(picked.values())[:4])


def check_posting() -> None:
    """Posts one forecast of each type in the testing area."""
    import main
    from main import free_model_llms

    llms = free_model_llms()
    llms["researcher"] = "no_research"
    llms["default"]._free_models = []
    bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=True,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        required_successful_predictions=0.3,
        llms=llms,
    )
    bot.can_pay = False
    if "--free" in sys.argv:
        main.SEASON_FIRST_USD, bot.is_minibench = 1e9, True
    picked: dict[tuple, object] = {}
    for question in MetaculusClient().get_all_open_questions_from_tournament("bot-testing-area"):
        kind = (type(question).__name__, getattr(question, "open_upper_bound", None),
                getattr(question, "open_lower_bound", None), getattr(question, "cdf_size", None))
        picked.setdefault(kind, question)
    print(f"{len(picked)} kinds of question in the testing area")
    questions = list(picked.values())[:12]
    reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    done = {r.question.id_of_question: r for r in reports if not isinstance(r, BaseException)}
    for kind, question in list(picked.items())[:12]:
        print(f"{'POSTED' if question.id_of_question in done else 'FAILED'} {kind} "
              f"{question.page_url} {question.question_text[:70]}")
    for report in reports:
        if isinstance(report, BaseException):
            print(f"FAILED: {report!r}"[:700])


def list_tournaments(slugs: list[str]) -> None:
    """Dates, prizes and newest questions."""
    for slug in slugs:
        try:
            info = _api(f"/projects/tournaments/{slug}/")
            print(f"== {slug}: " + str({
                k: info.get(k) for k in (
                    "id", "name", "start_date", "close_date", "forecasting_end_date", "prize_pool",
                    "questions_count", "forecasts_count", "forecasters_count", "is_ongoing",
                    "bot_leaderboard_status", "score_type",
                )
            }))
            print("   description:", str(info.get("description") or info.get("subtitle") or "")[:1500])
        except Exception as e:
            print(f"== {slug}: {type(e).__name__}: {str(e)[:200]}")
        try:
            posts = _api("/posts/", {"tournaments": slug, "limit": 60, "order_by": "-published_at"})
        except Exception as e:
            print(f"   posts: {type(e).__name__}: {str(e)[:200]}")
            continue
        print(f"   {posts.get('count', len(posts.get('results', [])))} posts; newest:")
        for post in (posts.get("results") or [])[:60]:
            others = [t.get("slug") for t in (post.get("projects") or {}).get("tournament") or []]
            for q in _questions_in(post)[:1]:
                print(f"   {post['id']} open {str(q.get('open_time'))[:16]} close "
                      f"{str(q.get('scheduled_close_time'))[:16]} {q.get('status')} {q.get('type')} "
                      f"in {others} | {str(post.get('title'))[:80]}")


def check_market(post_ids: list[int]) -> None:
    import market_data
    from main import helper_llm

    llm = helper_llm()
    client = MetaculusClient()
    for post_id in post_ids:
        try:
            question = client.get_question_by_post_id(post_id)
        except Exception as e:
            print(f"== {post_id}: can't load ({type(e).__name__})")
            continue
        block = asyncio.run(market_data.market_block(question, llm))
        print(f"== {post_id}: {question.question_text[:90]}")
        print(block or "(no market block)")


def ping(model: str) -> None:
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
        except Exception as e:
            print(f"{model} ({len(messages)} messages): {type(e).__name__}: {str(e)[:200]}")


def check_agent(post_ids: list[int]) -> None:
    """Research only."""
    import logging
    import time

    import os

    import research_agent
    from main import helper_llm, independent_researcher, reviewer_llm

    logging.getLogger("research_agent").setLevel(logging.INFO)
    client = MetaculusClient()
    questions = [client.get_question_by_post_id(post_id) for post_id in post_ids]

    async def one(question) -> str:
        started = time.monotonic()
        try:
            text = await research_agent.investigate(
                question, helper_llm(timeout=120, think=True), reviewer_llm(),
                independent_researcher(), os.getenv("OPENROUTER_API_KEY"),
            )
        except Exception as e:
            text = f"FAILED {type(e).__name__}: {str(e)[:300]}"
        return (f"\n==== {question.page_url} {question.question_text}\n"
                f"({(time.monotonic() - started) / 60:.1f} min)\n{text}")

    async def everything() -> list[str]:
        return await asyncio.gather(*(one(q) for q in questions))

    print("\n".join(asyncio.run(everything())))


def list_free_models() -> None:
    """Free models on OpenRouter and whether they answer."""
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
        except Exception as e:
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
    """Dollars per million tokens."""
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
    """Which seasons exist."""
    from main import market_pulse_leftovers, seasonal_tournament_slugs

    client = MetaculusClient()
    slugs = ["summer-futureeval-2026", "fall-futureeval-2026",
             "spring-futureeval-2027", "summer-futureeval-2027"]
    print("Slugs the bot will try now:", seasonal_tournament_slugs(datetime.now(timezone.utc)))
    print("Market Pulse questions for main.py now:", len(market_pulse_leftovers(datetime.now(timezone.utc))))
    for slug in seasonal_tournament_slugs(datetime.now(timezone.utc)) + ["minibench"]:
        try:
            n = len(client.get_all_open_questions_from_tournament(slug))
            print(f"  get_all_open_questions_from_tournament({slug!r}): {n}")
        except Exception as e:
            print(f"  get_all_open_questions_from_tournament({slug!r}): error {type(e).__name__}")
    for slug in slugs:
        for statuses in (["open"], ["upcoming"], ["closed", "resolved"]):
            api_filter = ApiFilter(allowed_tournaments=[slug], allowed_statuses=statuses)
            try:
                questions = asyncio.run(
                    client.get_questions_matching_filter(api_filter, num_questions=5)
                )
                print(f"  {slug:<26} {'/'.join(statuses):<16} {len(questions)} question(s)")
            except Exception as e:
                print(f"  {slug:<26} {'/'.join(statuses):<16} error {type(e).__name__}: {str(e)[:120]}")


def gemini_quota() -> None:
    """Which Gemini models the free key can use."""
    import json
    import os
    import re
    import time
    import urllib.request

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
    skip = ("image", "tts", "audio", "live", "embedding", "robotics", "computer", "banana")
    for name in names:
        if not re.search(r"gemini-(3\.[5-9]|[4-9])", name) or any(k in name for k in skip):
            continue
        started = time.monotonic()
        try:
            # Google's own API says which model really answered
            reply = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent",
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"parts": [{"text": "Say OK."}]}]},
                timeout=90,
            )
            if reply.status_code != 200:
                raise RuntimeError(f"{reply.status_code} {reply.text}")
            print(f"{name}: OK in {time.monotonic() - started:.1f}s, "
                  f"answered by {reply.json().get('modelVersion')}")
        except Exception as e:
            text = str(e)
            limit = re.search(r"limit: (\d+)", text)
            quota = re.search(r'"quotaId": "([^"]+)"', text)
            status = re.search(r'"status": "([^"]+)"', text)
            counted_as = re.search(r'"quotaDimensions": \{[^}]*"model": "([^"]+)"', text)
            print(
                f"{name}: {type(e).__name__} {text[:3]} "
                f"status={status.group(1) if status else '-'} "
                f"limit={limit.group(1) if limit else '-'} "
                f"quota={quota.group(1) if quota else '-'} "
                f"counted_as={counted_as.group(1) if counted_as else '-'}"
            )


def tournament_activity() -> None:
    """Recent questions and which ones the bot forecast."""
    from collections import Counter
    from datetime import timedelta

    client = MetaculusClient()
    now = datetime.now(timezone.utc)
    since = now - timedelta(days=12)
    for slug in ["minibench", "spring-futureeval-2027", "market-pulse-27q1"]:
        api_filter = ApiFilter(
            allowed_tournaments=[slug],
            allowed_statuses=["open", "closed", "resolved", "upcoming"],
            open_time_gt=since,
        )
        try:
            questions = asyncio.run(client.get_questions_matching_filter(
                api_filter, num_questions=300, error_if_question_target_missed=False))
        except Exception as e:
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
    """GET from Metaculus, waits on 429."""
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
    found = [post["question"]] if isinstance(post.get("question"), dict) else []
    found += (post.get("group_of_questions") or {}).get("questions") or []
    return found


def bot_scores() -> None:
    """Scores and rank so far."""
    me = _api("/users/me/")
    my_id = me.get("id")
    print(f"bot account: {me.get('username')} (id {my_id})")
    projects: dict[str, int] = {"fall-futureeval-2026": 33121, "market-pulse-26q4": 33131}
    # every MiniBench round is its own project, look it up from one of its posts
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
        except Exception as e:
            print(f"  post {post_id}: {type(e).__name__}: {str(e)[:100]}")
    print("projects:", projects)
    for slug, project_id in projects.items():
        print(f"== {slug} (project {project_id})")
        try:
            data = _api(f"/leaderboards/project/{project_id}/")
            boards = data if isinstance(data, list) else [data]
            if boards and isinstance(boards[0], dict) and "entries" not in boards[0]:
                boards = [{"entries": boards}]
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
        except Exception as e:
            print(f"   leaderboard error {type(e).__name__}: {str(e)[:120]}")


def paid_check() -> None:
    """Spending, and one tiny request to each paid model."""
    import litellm

    from main import PAID_MODELS, openrouter_balance, openrouter_key_info, paid_funds

    keys = ("usage", "usage_daily", "limit", "limit_remaining", "is_free_tier",
            "free_model_daily_requests")
    info = openrouter_key_info() or {}
    print("key before:", {k: info.get(k) for k in keys})
    print("balance:", openrouter_balance(), "| dollars this run may spend:", paid_funds())
    for model in PAID_MODELS:
        try:
            reply = asyncio.run(litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": "Reply with the single word OK."}],
                max_tokens=400,
            ))
            print(f"model: {reply.model} | reply: {str(reply.choices[0].message.content)[:40]!r} "
                  f"| usage: {reply.usage}")
        except Exception as e:
            print(f"paid request failed: {type(e).__name__}: {str(e)[:300]}")
    print("key after:", {k: (openrouter_key_info() or {}).get(k) for k in ("usage", "usage_daily")})


def grounding_probe() -> None:
    """Can the free key use Google Search?"""
    import json
    import os
    import time

    question = "What was the total number of southwest land border encounters CBP reported for October 2026 (all: between ports and at ports of entry)? Quote the figure and its source."
    url = "https://www.cbp.gov/newsroom/stats/southwest-land-border-encounters"
    for model in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-4-hydrogen"):
        for name, tools in (("search", [{"googleSearch": {}}]), ("url", [{"urlContext": {}}])):
            text = question + (f" Read {url}" if name == "url" else "")
            started = time.monotonic()
            try:
                r = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                    json={"contents": [{"role": "user", "parts": [{"text": text}]}], "tools": tools},
                    timeout=120,
                )
                took = time.monotonic() - started
                body = r.json()
                if r.status_code != 200:
                    err = body.get("error", {})
                    quota = [v for d in err.get("details", []) for v in d.get("violations", [])]
                    print(f"{model} {name}: HTTP {r.status_code} in {took:.0f}s {err.get('message', '')[:160]!r} {json.dumps(quota)[:300]}")
                    continue
                c = body["candidates"][0]
                answer = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []))
                g = c.get("groundingMetadata", {})
                print(f"{model} {name}: OK in {took:.0f}s | queries {g.get('webSearchQueries')} | "
                      f"sources {len(g.get('groundingChunks', []))} | url {json.dumps(c.get('urlContextMetadata'))[:200]} | {answer[:500]!r}")
            except Exception as e:
                print(f"{model} {name}: {type(e).__name__}: {str(e)[:200]}")


def metac_bots() -> None:
    """Scores of Metaculus's own bots."""
    for project in (33121, 33204):
        data = _api(f"/leaderboards/project/{project}/", {"with_entries": "true"})
        for board in data if isinstance(data, list) else [data]:
            if not board.get("is_primary_leaderboard", True):
                continue
            entries = board.get("entries") or []
            print(f"== project {project}: {len(entries)} entries; keys {list(entries[0])[:14] if entries else ''}")
            for e in entries:
                user = (e.get("user") or {}).get("username") or ""
                n = e.get("contribution_count")
                if any(k in user for k in ("gemini", "nemotron", "gemma", "glm", "kimi", "uniform", "opus-5", "gpt-6")) or (e.get("rank") or 99) <= 12 or user.startswith("mo-og"):
                    each = f"{e['score'] / n:+.1f}" if n and e.get("score") is not None else "?"
                    print(f"  rank {e.get('rank')} {user} score {e.get('score') and round(e['score'], 1)} n {n} per question {each}")


if __name__ == "__main__":
    import sys

    if "--reserve" in sys.argv:
        # as if the free models are used up
        import main

        main.PacedLlm._out_for_today.update(main.STRONG_FREE)
    if "--tournaments" in sys.argv:
        list_tournaments(sys.argv[sys.argv.index("--tournaments") + 1].split(","))
        raise SystemExit
    if "--posting" in sys.argv:
        check_posting()
        raise SystemExit
    if "--agent" in sys.argv:
        check_agent([int(x) for x in sys.argv[sys.argv.index("--agent") + 1].split(",")])
        sys.exit()
    if "--grounding" in sys.argv:
        grounding_probe()
        metac_bots()
        sys.exit()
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
