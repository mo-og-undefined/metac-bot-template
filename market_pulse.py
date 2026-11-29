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
    for q in questions:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["discover"], default="discover")
    parser.add_argument("--tournament", default=MetaculusClient.CURRENT_MARKET_PULSE_ID)
    args = parser.parse_args()
    if args.mode == "discover":
        for tournament in [args.tournament, "market-pulse-26q3"]:
            discover(tournament)


if __name__ == "__main__":
    main()
