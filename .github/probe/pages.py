"""Pages the research has opened, as a browser and as a bot, and the Market Pulse questions. Read only."""
import asyncio, os, sys, time
from pathlib import Path
from urllib.parse import urlparse
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import httpx
import research_agent as ra

BOT = "metac-bot-template (forecasting bot)"

def verdict(r):
    kind = r.headers.get("content-type", "").lower()
    if r.status_code != 200:
        return f"{r.status_code}"
    if "html" in kind or "xml" in kind or not kind:
        return "ok" if len(ra.html_to_text(r.text)) >= 600 else "ok-empty"
    return "ok"

async def pages():
    slots = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"Accept-Language": "en-US,en;q=0.9"}) as client:
        async def one(url):
            out = []
            async with slots:
                for agent in (ra.UA, BOT):
                    try:
                        out.append(verdict(await client.get(url, headers={"User-Agent": agent})))
                    except Exception as e:
                        out.append(type(e).__name__)
                    await asyncio.sleep(1)
            return url, out
        rows = await asyncio.gather(*(one(u) for u in (HERE / "urls.txt").read_text().split()))
    for url, (a, b) in sorted(rows, key=lambda r: (r[1][0] == r[1][1], r[1])):
        print(f"PAGE {a:>16} | {b:>16} | {url[:150]}")

def market_pulse():
    def api(path, params=None):
        for attempt in range(6):
            time.sleep(1.2)
            r = httpx.get(f"https://www.metaculus.com/api{path}", params=params, timeout=60,
                          headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"})
            if r.status_code != 429:
                return r.json() if r.status_code == 200 else {"error": r.status_code}
            time.sleep(25)
    for slug in ("market-pulse-27q1", "market-pulse-26q4"):
        info = api(f"/projects/tournaments/{slug}/")
        print("MP", slug, {k: info.get(k) for k in ("id", "start_date", "forecasting_end_date", "close_date", "prize_pool", "questions_count", "error")})
        posts = (api("/posts/", {"tournaments": slug, "limit": 60}) or {}).get("results") or []
        for p in posts:
            post = api(f"/posts/{p['id']}/")
            qs = (post.get("group_of_questions") or {}).get("questions") or ([post["question"]] if post.get("question") else [])
            print(f"MP   post {p['id']} {post.get('title')!r} ({len(qs)})")
            for q in qs:
                s, mine = q.get("scaling") or {}, q.get("my_forecasts") or {}
                score = (mine.get("score_data") or {}).get("spot_peer_score")
                print(f"MP      {q['id']} {str(q.get('label'))[:45]!r} {q.get('type')} open {str(q.get('open_time'))[:16]} close {str(q.get('scheduled_close_time'))[:16]} "
                      f"{q.get('status')} range {s.get('range_min')}..{s.get('range_max')} unit {q.get('unit')!r} forecast {bool(mine.get('latest'))} score {score and round(score, 1)}")
    me = api("/users/me/").get("id")
    for project in (33131,):
        data = api(f"/leaderboards/project/{project}/", {"with_entries": "true"})
        for board in data if isinstance(data, list) else [data]:
            entries = board.get("entries") or []
            total = sum(e["score"] ** 2 for e in entries if (e.get("score") or 0) > 0)
            print("MP board", board.get("score_type"), len(entries), "entries, sum of squares", round(total))
            for e in entries:
                if (e.get("rank") or 999) <= 8 or (e.get("user") or {}).get("id") == me:
                    print("MP   rank", e.get("rank"), (e.get("user") or {}).get("username"), "score", e.get("score") and round(e["score"], 1), "n", e.get("contribution_count"), "prize", e.get("prize"))

market_pulse()
asyncio.run(pages())
