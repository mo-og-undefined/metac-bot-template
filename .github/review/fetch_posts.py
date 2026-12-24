"""Saves the full data of a list of questions. Read only.

python fetch_posts.py out_dir <review.json | post id> ...
"""

import json
import os
import sys
import time
from pathlib import Path

import requests

API = "https://www.metaculus.com/api"


def get_post(post_id: int) -> dict:
    for attempt in range(5):
        time.sleep(0.7)
        response = requests.get(
            f"{API}/posts/{post_id}/",
            headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"},
            timeout=60,
        )
        if response.status_code == 429:
            time.sleep(20 * (attempt + 1))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("still rate limited")


def trimmed(question: dict) -> dict:
    """Without the long forecast histories."""
    question = dict(question)
    for key in ("aggregations", "my_forecasts"):
        value = question.get(key)
        if key == "my_forecasts" and isinstance(value, dict):
            question[key] = {k: value.get(k) for k in ("latest", "score_data")}
        elif isinstance(value, dict):
            question[key] = {
                name: {k: (agg or {}).get(k) for k in ("latest", "score_data")}
                for name, agg in value.items()
            }
    return question


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ids: list[int] = []
    for arg in sys.argv[2:]:
        if arg.endswith(".json"):
            table = json.loads(Path(arg).read_text())
            ids += [q["post_id"] for q in table["questions"] if q.get("forecasted")]
        else:
            ids.append(int(arg))
    for post_id in dict.fromkeys(ids):
        try:
            post = get_post(post_id)
            keep = {k: post.get(k) for k in ("id", "title", "status", "open_time", "scheduled_close_time")}
            if isinstance(post.get("question"), dict):
                keep["question"] = trimmed(post["question"])
            group = post.get("group_of_questions")
            if isinstance(group, dict):
                keep["group_of_questions"] = {
                    **{k: v for k, v in group.items() if k != "questions"},
                    "questions": [trimmed(q) for q in group.get("questions") or []],
                }
            (out / f"{post_id}.json").write_text(json.dumps(keep))
        except Exception as e:
            print(f"failed post {post_id}: {type(e).__name__}: {str(e)[:120]}")
    print(f"saved {len(list(out.glob('*.json')))} posts")


if __name__ == "__main__":
    main()
