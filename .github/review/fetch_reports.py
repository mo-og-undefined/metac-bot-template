"""Save the reports the bot posted on the questions worth reading.

Reads the table that `bot-review review --output` wrote, picks the worst-scored
questions (plus a couple of the best, to test ideas against), and saves the
comment that was standing when each was scored, so the review can search them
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


def main() -> None:
    table = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    scored = [q for q in table["questions"] if score_of(q) is not None and q.get("trace")]
    scored.sort(key=score_of)
    picked = scored[:16] + scored[-2:]
    client = ReviewClient()
    done: set[int] = set()
    for question in picked:
        comment_id = question["trace"]["comment_id"]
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
