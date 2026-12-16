"""Save the reports the bot posted on the questions worth reading.

Reads the table that `bot-review review --output` wrote, picks the scored
questions and saves the comment that was standing when each was scored, so the review can search them
without refetching. Read-only: no forecasting, no posting.

Usage: python fetch_reports.py review.json out_dir
"""

import json
import sys
import time
from pathlib import Path

from metaculus_bot_review.client import ReviewClient


def score_of(question: dict) -> float | None:
    scores = question.get("scores") or {}
    for key in ("spot_peer_score", "peer_score"):
        if scores.get(key) is not None:
            return scores[key]
    return None


def standing_run(question: dict) -> dict | None:
    """The run whose forecast was standing when the question was scored: the
    latest one before spot_scoring_time (the table's own "trace" field isn't
    always written to the json)."""
    runs = sorted(question.get("traces") or [], key=lambda run: run["run_time"])
    spot = question.get("spot_scoring_time")
    if spot:
        runs = [run for run in runs if run["run_time"] <= spot]
    return runs[-1] if runs else None


def main() -> None:
    table = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    scored = [q for q in table["questions"] if score_of(q) is not None and standing_run(q)]
    scored.sort(key=score_of)
    picked = scored  # all of them: a round is ~60 questions, and reports are searched, not read
    client = ReviewClient()
    done: set[int] = set()
    for question in picked:
        comment_id = standing_run(question)["comment_id"]
        if comment_id in done:
            continue
        done.add(comment_id)
        try:
            comment = client.get_comment(comment_id)
            (out / f"{question['post_id']}_{comment_id}.md").write_text(comment.text)
            print(f"saved {question['post_id']} comment {comment_id} score {score_of(question):.1f}")
        except Exception as e:  # noqa: BLE001
            print(f"failed {question['post_id']} comment {comment_id}: {type(e).__name__}: {e}")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
