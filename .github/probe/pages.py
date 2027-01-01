"""Lowest score that still wins money, per tournament. Read only."""
import os, time
import httpx

def api(path, params=None):
    for attempt in range(6):
        time.sleep(1.5)
        r = httpx.get(f"https://www.metaculus.com/api{path}", params=params, timeout=90,
                      headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}"})
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        time.sleep(25)

me = api("/users/me/").get("id")
for project in (33131, 33121, 33204, 33228):
    data = api(f"/leaderboards/project/{project}/", {"with_entries": "true"})
    for board in data if isinstance(data, list) else [data]:
        if not board.get("is_primary_leaderboard", True):
            continue
        rows = board.get("entries") or []
        paid = sorted((e for e in rows if (e.get("prize") or 0) > 0 and not e.get("excluded")), key=lambda e: e["score"])
        mine = next((e for e in rows if (e.get("user") or {}).get("id") == me), {})
        print(f"CUT {board.get('project_name')}: {len(rows)} entries, {len(paid)} with a prize, finalized {board.get('finalized')}, pool {board.get('prize_pool')}")
        for e in paid[:3] + paid[-2:]:
            n = e.get("contribution_count") or 1
            print(f"CUT    score {e['score']:.0f} over {n} questions ({e['score'] / n:+.1f} each) -> ${e['prize']:.0f}")
        print(f"CUT    bot: rank {mine.get('rank')} score {mine.get('score') and round(mine['score'])} n {mine.get('contribution_count')} prize {mine.get('prize')}")
