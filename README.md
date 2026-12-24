# Metaculus forecasting bots

My fork of [Metaculus's bot template](https://github.com/Metaculus/metac-bot-template). There are two bots in here:

- `main.py` forecasts in the FutureEval tournament and MiniBench
- `market_pulse.py` forecasts in Market Pulse, from past prices only (no LLM)

Both run on GitHub Actions about every 85 minutes.

## How main.py works

First it does the research (`research_agent.py`). It opens the pages the question links to, searches the web and news, and looks up weather, sports, prices or prediction market odds if they matter. A second model researches the question on its own, then it all gets written up in a brief.

Then three forecasts from different models, and it posts the median. Gemini does most of the work on its free tier. GPT and Claude come in through OpenRouter when there's credit for it.

## Settings

The models and spending limits are near the top of `main.py`. It leaves the last $1 of OpenRouter credit alone and spends at most $4 per run.

Secrets: `METACULUS_TOKEN`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, and `HEALTHCHECK_URL` for an email when something breaks.

## Running it

`heartbeat.yaml` keeps itself going. To start it by hand, push a change to `.github/run-now/request.txt`.

To try something without posting, push it to the `next` branch with the options you want in `test_research.yaml`.

On your own machine:

```bash
uv sync
uv run python main.py --mode test_questions
```

The rest of the setup is the same as in the [template's README](https://github.com/Metaculus/metac-bot-template#readme). Changes and results are in [notes.md](notes.md).
