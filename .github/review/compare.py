"""Which model did best in a round, and would another way of combining them score more?

python compare.py out_dir [target]    after fetch_reports.py and fetch_posts.py

Takes the three forecasts from the bot's own comments. Each one's score follows from the
score the bot got: 100 x ln(its probability / the posted one) higher, 50 x for numbers.
"""

import json
import logging
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)

import answers  # noqa: E402
from main import FallTemplateBot2026, Percentile  # noqa: E402


def outcome_bin(scaling: dict, resolution: str, steps: int) -> int:
    """Place of the outcome in np.diff([0, *curve, 1])."""
    low, high, zero = (scaling[k] for k in ("range_min", "range_max", "zero_point"))
    if resolution in ("below_lower_bound", "above_upper_bound"):
        return 0 if resolution.startswith("below") else steps + 1
    value = float(resolution)
    if not low <= value <= high:
        return 0 if value < low else steps + 1
    place = math.ceil(answers._location(value, low, high, zero) * steps - 1e-9)
    return min(max(place, 1), steps)


def read(question: dict, text: str):
    """One forecast as probabilities, and how to look up the outcome's."""
    kind, result = question["type"], question["resolution"]
    if kind == "binary":
        p = answers.read_probability(text)
        return None if p is None else np.array([1 - p, p]).clip(0.01, 0.99), int(result == "yes")
    if kind == "multiple_choice":
        found = answers.read_options(text, question["options"])
        return None if found is None else np.array(found), question["options"].index(result)
    s = question["scaling"]
    shape = SimpleNamespace(
        lower_bound=s["range_min"], upper_bound=s["range_max"], zero_point=s["zero_point"],
        open_lower_bound=s["open_lower_bound"], open_upper_bound=s["open_upper_bound"],
        cdf_size=(s["inbound_outcome_count"] or 200) + 1,
    )
    place = outcome_bin(s, result, shape.cdf_size - 1)
    points = answers.read_percentiles(text, shape.lower_bound, shape.upper_bound)
    if points is None:
        return None, place
    curve = FallTemplateBot2026._distribution(
        [Percentile(percentile=p, value=v) for p, v in points], shape
    )
    return np.array([p.percentile for p in curve.get_cdf()]), place


def main() -> None:
    out = Path(sys.argv[1])
    folders = [out / sys.argv[2]] if len(sys.argv) > 2 else [d for d in out.iterdir() if d.is_dir()]
    for folder in folders:
        scores: dict[str, list[float]] = defaultdict(list)
        posted: dict[str, list[float]] = defaultdict(list)
        mixes: dict[str, list[float]] = defaultdict(list)
        for report in sorted((folder / "reports").glob("*.md")):
            try:
                post = json.loads((out / "posts" / f"{report.name.split('_')[0]}.json").read_text())
                question = post["question"]
                mine = question["my_forecasts"]
                peer = mine["score_data"]["spot_peer_score"]
                own = np.array(mine["latest"]["forecast_values"], float)
                numbers = question["type"] in ("numeric", "discrete", "date")

                def chance(forecast: np.ndarray, place: int) -> float:
                    if numbers:
                        forecast = np.diff(np.concatenate([[0.0], forecast, [1.0]]))
                    return max(float(forecast[place]), 1e-4)

                group = "numbers" if numbers else question["type"]
                singles = []
                for part in re.split(r"^## R\d+: Forecaster \d+ Reasoning", report.read_text(), flags=re.M)[1:]:
                    forecast, place = read(question, part)
                    if forecast is not None:
                        name = re.search(r"\*Forecast by (.+?)\*", part)
                        singles.append((name.group(1) if name else "unsigned", forecast))
                if not singles:
                    continue

                def points(forecast: np.ndarray) -> float:
                    ratio = chance(forecast, place) / chance(own, place)
                    return peer + (50 if numbers else 100) * math.log(ratio)

                for name, forecast in singles:
                    scores[name].append(points(forecast))
                    posted[name].append(peer)
                together = np.array([forecast for _, forecast in singles])
                mixes[f"{group}: posted"].append(peer)
                mixes[f"{group}: average"].append(points(together.mean(axis=0)))
                mixes[f"{group}: median"].append(points(np.median(together, axis=0)))
            except Exception as e:
                print(f"  {report.name}: {type(e).__name__}: {str(e)[:100]}")
        if not scores:
            continue
        print(f"\n== {folder.name}: points a question if each model had forecast alone")
        for name, values in sorted(scores.items(), key=lambda row: -statistics.mean(row[1])):
            print(f"  {name:<26} {statistics.mean(values):+6.1f}  ({len(values)} forecasts; "
                  f"the bot got {statistics.mean(posted[name]):+.1f} on the same questions)")
        print("   ways of combining them")
        for name, values in sorted(mixes.items()):
            print(f"  {name:<26} {statistics.mean(values):+6.1f}  ({len(values)} questions)")


if __name__ == "__main__":
    main()
