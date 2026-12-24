"""Asks a model past questions again with the research from back then. Never posts.

python replay.py <model> <arms> <samples> <seconds between requests> [types]
"""

import asyncio
import base64
import gzip
import json
import sys
import time
from pathlib import Path

import litellm

litellm.suppress_debug_info = True
HERE = Path(__file__).parent

STATUS_QUO = "You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time."
PENDING = "With only days or weeks left, pending events usually take longer than announced: check exactly which steps must happen before the deadline (for example a final vote or a publication scheduled after it), and don't assume they all happen in time."
PRICE = "For a market price or rate against a threshold, start from how far the current value is from the threshold compared with its usual moves over the time left. Markets have already priced in scheduled events, so a known catalyst alone is no reason to move far from that starting point."
MEASURE = "Start by restating exactly what is being measured: the source, the definition and the dates. If your research gives a similar but different figure (a narrower definition, another agency's count, an older period), say so, and estimate the figure the question asks for rather than treating them as the same."

BINARY = {
    "old": [STATUS_QUO],
    "current": [STATUS_QUO, PENDING, PRICE, "Avoid probabilities below 10% or above 90% when your own scenarios include a realistic path to the other outcome."],
    "revised": [STATUS_QUO, MEASURE, PENDING, PRICE, "Match your confidence to the evidence: go below 5% or above 95% only when no realistic path to the other outcome remains, and don't stay near the middle when the evidence is clear."],
}
MC = {
    "old": ["You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes."],
    "current": ["You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes, and (3) official forecasts and base rates outweigh a single dramatic story, and with only days or weeks left pending events usually take longer than announced."],
}
MC["revised"] = [MEASURE] + MC["current"]
CALIBRATED = "You remind yourself that good forecasters are calibrated: the real outcome should land outside your 10th-90th percentile range only about 1 time in 5, so make the range as wide as the evidence supports and no wider. Centre it on the outcome if nothing changed unless you have a specific reason to move it, and size it from how much this kind of value has actually moved over a similar span of time. A count or amount that can't be negative never goes below zero."
NUMERIC = {
    "old": ["You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns."],
    "current": [CALIBRATED],
    "revised": [MEASURE, CALIBRATED],
}
SIX = [10, 20, 40, 60, 80, 90]
NINE = [5, 10, 20, 40, 50, 60, 80, 90, 95]


def make_prompt(d: dict, arm: str) -> str:
    head = "You are a professional forecaster interviewing for a job.\n\nYour interview question is:\n" + d["title"] + "\n\n"
    research = f"\nYour research assistant says:\n{d['research']}\n\nToday is {d['day']}.\n\n"
    if d["type"] == "binary":
        return (
            head + f"Question background:\n{d['background']}\n\n\nThis question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:\n{d['criteria']}\n\n{d['fine']}\n\n"
            + research
            + "Before answering you write:\n(a) The time left until the outcome to the question is known.\n(b) The status quo outcome if nothing changed.\n(c) A brief description of a scenario that results in a No outcome.\n(d) A brief description of a scenario that results in a Yes outcome.\n\n"
            + "\n".join(BINARY[arm])
            + '\n\nThe last thing you write is your final answer as: "Probability: ZZ%", 0-100\n'
        )
    if d["type"] == "multiple_choice":
        return (
            head + f"The options are: {d['options']}\n\n\nBackground:\n{d['background']}\n\n{d['criteria']}\n\n{d['fine']}\n\n"
            + research
            + "Before answering you write:\n(a) The time left until the outcome to the question is known.\n(b) The status quo outcome if nothing changed.\n(c) A description of a scenario that results in an unexpected outcome.\n\n"
            + "\n".join(MC[arm])
            + f"\n\nThe last thing you write is your final probabilities for the N options in this order {d['options']} as:\nOption_A: Probability_A\nOption_B: Probability_B\n...\nOption_N: Probability_N\n"
        )
    lo, hi = (d["nlo"] if d["nlo"] is not None else d["lo"]), (d["nhi"] if d["nhi"] is not None else d["hi"])
    unit = d["unit"] or ""
    bounds = (
        (f"The question creator thinks the number is likely not lower than {lo} {unit}.\n" if d["ol"] else f"The outcome can not be lower than {lo} {unit}.\n")
        + (f"The question creator thinks the number is likely not higher than {hi} {unit}.\n" if d["ou"] else f"The outcome can not be higher than {hi} {unit}.\n")
    )
    levels = NINE if arm == "revised" else SIX
    answer = "\n".join(
        f"Percentile {p}: XX" + (" (lowest number value)" if p == levels[0] else " (highest number value)" if p == levels[-1] else "")
        for p in levels
    )
    return (
        head + f"Background:\n{d['background']}\n\n{d['criteria']}\n\n{d['fine']}\n\nUnits for answer: {unit or 'Not stated (please infer this)'}\n"
        + research + bounds
        + "\nFormatting Instructions:\n- Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).\n- Never use scientific notation.\n- Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.\n\n"
        + "Before answering you write:\n(a) The time left until the outcome to the question is known.\n(b) The outcome if nothing changed.\n(c) The outcome if the current trend continued.\n(d) The expectations of experts and markets.\n(e) A brief description of an unexpected scenario that results in a low outcome.\n(f) A brief description of an unexpected scenario that results in a high outcome.\n\n"
        + "\n".join(NUMERIC[arm])
        + f'\n\nThe last thing you write is your final answer as:\n"\n{answer}\n"\n'
    )


async def main() -> None:
    model, arms, samples, gap = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), float(sys.argv[4])
    types = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    extra = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    data = json.loads(gzip.open(HERE / "data.json.gz", "rt").read())
    jobs = [(d, arm, k) for k in range(samples) for d in data for arm in arms if not types or d["type"] in types]
    gate, state, out = asyncio.Lock(), {"next": 0.0, "cost": 0.0, "failed": 0}, []

    async def run(d, arm, k):
        for attempt in range(4):
            async with gate:
                wait = max(0.0, state["next"] - time.monotonic())
                state["next"] = max(state["next"], time.monotonic()) + gap
            await asyncio.sleep(wait)
            try:
                r = await litellm.acompletion(
                    model=model, messages=[{"role": "user", "content": make_prompt(d, arm)}],
                    temperature=0.3, timeout=240, **extra)
                text = r.choices[0].message.content or ""
                usage = r.usage
                cost = getattr(usage, "cost", None) or 0
                state["cost"] += float(cost or 0)
                out.append(dict(id=d["id"], arm=arm, k=k, model=model, text=text[-1500:],
                                tin=usage.prompt_tokens, tout=usage.completion_tokens))
                return
            except Exception as e:
                if attempt == 3:
                    state["failed"] += 1
                    print(f"failed {d['id']} {arm}: {type(e).__name__}: {str(e)[:160]}", flush=True)
                await asyncio.sleep(15 * (attempt + 1))

    started = time.monotonic()
    await asyncio.gather(*(run(*job) for job in jobs))
    print(f"{model} {arms}: {len(out)} answers, {state['failed']} failed, "
          f"{(time.monotonic() - started) / 60:.1f} min, cost ${state['cost']:.3f}", flush=True)
    print("=====REPLAY-START=====")
    print(base64.encodebytes(gzip.compress(json.dumps(out).encode())).decode())
    print("=====REPLAY-END=====")


if __name__ == "__main__":
    asyncio.run(main())
