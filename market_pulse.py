"""Market Pulse bot: forecasts market questions from price data, without an LLM.

Modes:
    discover  print every open question in the current Market Pulse tournament
"""

import argparse
import asyncio
import json
import logging

from forecasting_tools import MetaculusClient
from forecasting_tools.helpers.metaculus_client import ApiFilter

logging.basicConfig(level=logging.WARNING)


def discover(tournament_id: str) -> None:
    client = MetaculusClient()
    api_filter = ApiFilter(
        allowed_tournaments=[tournament_id],
        allowed_statuses=["open", "upcoming", "closed", "resolved"],
        group_question_mode="unpack_subquestions",
    )
    questions = asyncio.run(client.get_questions_matching_filter(api_filter))
    print(f"DISCOVER {tournament_id}: {len(questions)} questions (any status)")
    seen_groups = set()
    for q in questions:
        group = (q.api_json or {}).get("group_of_questions") or {}
        if group and q.id_of_post not in seen_groups and str(q.state).endswith("UPCOMING"):
            seen_groups.add(q.id_of_post)
            group_text = {
                k: group.get(k) for k in ("description", "resolution_criteria", "fine_print")
            }
            print(
                "GROUP "
                + json.dumps(
                    {"post_id": q.id_of_post, "title": (q.api_json or {}).get("title"), **group_text},
                    default=str,
                )
            )
        info = {
            "type": getattr(q, "question_type", type(q).__name__),
            "question_id": q.id_of_question,
            "post_id": q.id_of_post,
            "url": q.page_url,
            "title": q.question_text,
            "group_option": q.group_question_option,
            "open_time": str(q.open_time),
            "close_time": str(q.close_time),
            "resolve_time": str(q.scheduled_resolution_time),
            "unit": q.unit_of_measure,
            "lower": getattr(q, "lower_bound", None),
            "upper": getattr(q, "upper_bound", None),
            "open_lower": getattr(q, "open_lower_bound", None),
            "open_upper": getattr(q, "open_upper_bound", None),
            "zero_point": getattr(q, "zero_point", None),
            "cdf_size": getattr(q, "cdf_size", None),
            "options": getattr(q, "options", None),
            "state": str(q.state),
            "tournaments": q.tournament_slugs,
            "already_forecasted": q.already_forecasted,
            "resolution_criteria": q.resolution_criteria,
            "fine_print": q.fine_print,
        }
        print("QUESTION " + json.dumps(info, default=str))


PROBE_URLS = {
    "yahoo_vix": "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX?range=1mo&interval=1d",
    "yahoo_nvda": "https://query1.finance.yahoo.com/v8/finance/chart/NVDA?range=1mo&interval=1d",
    "yahoo_es": "https://query1.finance.yahoo.com/v8/finance/chart/ES=F?range=1mo&interval=1d",
    "yahoo2_gc": "https://query2.finance.yahoo.com/v8/finance/chart/GC=F?range=1mo&interval=1d",
    "stooq_nvda": "https://stooq.com/q/d/l/?s=nvda.us&i=d",
    "stooq_vix": "https://stooq.com/q/d/l/?s=%5Evix&i=d",
    "fred_dgs10": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
    "fred_hyoas": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2",
    "fred_vixcls": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
    "fred_sp500": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
    "fred_ndx": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQ100",
    "fred_wti": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO",
    "kraken_paxg": "https://api.kraken.com/0/public/OHLC?pair=PAXGUSD&interval=1440",
    "cboe_vix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
}


def probe_sources() -> None:
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) metac-bot"}
    for name, url in PROBE_URLS.items():
        try:
            r = requests.get(url, headers=headers, timeout=20)
            body = r.text
            print(f"PROBE {name}: http {r.status_code}, {len(body)} bytes, tail={body[-160:]!r}")
        except Exception as e:  # noqa: BLE001
            print(f"PROBE {name}: FAILED {type(e).__name__}: {e}")


def print_post_rules(post_ids: list[int]) -> None:
    """Print the resolution rules stored on each group post."""
    import os

    import requests

    headers = {"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"}
    for post_id in post_ids:
        r = requests.get(
            f"https://www.metaculus.com/api/posts/{post_id}/", headers=headers, timeout=30
        )
        data = r.json()
        group = data.get("group_of_questions") or {}
        rules = {
            "post_id": post_id,
            "title": data.get("title"),
            "description": (group.get("description") or "")[:1500],
            "resolution_criteria": (group.get("resolution_criteria") or "")[:1500],
            "fine_print": (group.get("fine_print") or "")[:1500],
            "keys": sorted(group.keys()),
        }
        print("RULES " + json.dumps(rules, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["discover"], default="discover")
    parser.add_argument("--tournament", default=MetaculusClient.CURRENT_MARKET_PULSE_ID)
    args = parser.parse_args()
    if args.mode == "discover":
        discover(args.tournament)
        print_post_rules([46015, 46014, 46013, 46011, 46010, 46008, 46007])


if __name__ == "__main__":
    main()
