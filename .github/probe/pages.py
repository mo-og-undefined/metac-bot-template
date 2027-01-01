"""Which pages open from GitHub's servers, and with which client."""
import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import httpx, requests
import research_agent as ra

URLS = """https://fred.stlouisfed.org/graph/fredgraph.csv?id=ICSA&cosd=2026-01-01
https://www.dol.gov/ui/data.pdf
https://www.dol.gov/newsroom/releases/eta
https://www.cdc.gov/fluview/surveillance/2026-week-52.html
https://www.cdc.gov/fluview/surveillance/index.html
https://raja.fi/uutiset-ja-tiedotteet
https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001045810&type=8-K
https://ec.europa.eu/eurostat/databrowser/view/sts_inppd_m/default/table?lang=en
https://apnews.com/hub/serbia
https://www.korea.kr/briefing/policyBriefingView.do?newsId=156791716
https://www.bls.gov/news.release/empsit.nr0.htm
https://gasprices.aaa.com/
https://www.reuters.com/markets/
https://tradingeconomics.com/united-states/initial-jobless-claims""".split("\n")
AGENTS = {"chrome": ra.UA, "plain": "Mozilla/5.0 (X11; Linux x86_64) metac-bot", "bot": "metac-bot-template (forecasting bot)"}

async def main():
    async with httpx.AsyncClient(timeout=25, headers={"User-Agent": ra.UA, "Accept-Language": "en-US,en;q=0.9"}) as client:
        for url in URLS:
            print(f"\n== {url}", flush=True)
            t = time.monotonic()
            text = await ra.open_page(client, url, "initial claims latest total")
            print(f"  open_page: {len(text)} chars in {time.monotonic() - t:.0f}s: {text[:190]!r}", flush=True)
            for name, agent in AGENTS.items():
                t = time.monotonic()
                try:
                    r = await client.get(url, headers={"User-Agent": agent}, follow_redirects=True, timeout=20)
                    print(f"  httpx {name}: {r.status_code} {len(r.content)} bytes {time.monotonic() - t:.0f}s {r.headers.get('content-type')}", flush=True)
                except Exception as e:
                    print(f"  httpx {name}: {type(e).__name__} after {time.monotonic() - t:.0f}s", flush=True)
            t = time.monotonic()
            try:
                r = requests.get(url, headers={"User-Agent": AGENTS["plain"]}, timeout=20)
                print(f"  requests plain: {r.status_code} {len(r.content)} bytes {time.monotonic() - t:.0f}s", flush=True)
            except Exception as e:
                print(f"  requests plain: {type(e).__name__} after {time.monotonic() - t:.0f}s", flush=True)
            t = time.monotonic()
            try:
                r = await client.get(f"https://r.jina.ai/{url}", timeout=45, follow_redirects=True)
                print(f"  reader: {r.status_code} {len(r.text)} chars {time.monotonic() - t:.0f}s {r.text[:110]!r}", flush=True)
            except Exception as e:
                print(f"  reader: {type(e).__name__} after {time.monotonic() - t:.0f}s", flush=True)

asyncio.run(main())
