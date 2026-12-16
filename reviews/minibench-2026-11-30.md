# Review: MiniBench round of 30 Nov 2026 (project 33204)

Reviewed 16 Dec 2026 with `bot-review` (workflow "Review bot (read-only)"). Bot: mo-og371.

## Summary

- **Score −271.6 (spot peer), rank 456 of 679, no prize.** Winner: +1,526, about $116.
- 60 questions, 52 forecast and scored. Of the 8 without a forecast, 7 opened on 30 Nov
  while the bot was still being set up. The 8th
  ([46879](https://www.metaculus.com/questions/46879/)) shows no scored forecast.
- **46 of the 52 were forecast mostly by Nemotron (free)**, because Gemini's free 20
  requests a day ran out on 1 Dec (37 questions that day). Paid Gemini now covers this.
- What moved the score:
  1. **One binary blow-up: Norse Atlantic, −154.5**, more than half the total.
  2. **Predicting change too often on short windows.** 21 of 25 binaries resolved No, but
     the bot averaged 39% Yes (about 2.6 standard deviations more Yes than a calibrated
     forecaster would expect). Same pattern on the Kp question (−82.4).
  3. **Numeric/discrete ranges too wide**: only 1 of 24 outcomes fell outside the bot's
     10th–90th percentile range, where about 5 would for a calibrated forecaster. 20 of
     the 24 rationales cite the prompt's "set wide 90/10 intervals for unknown unknowns".
     Numeric + discrete: −127.6 over 24 questions; only 6 were positive.
- Binaries other than Norse were net **+85**: the bot is not bad at binaries, it is
  overconfident on a few.

## By type

| Type | Questions | Spot peer total |
|---|---|---|
| Binary | 25 | −69.3 (+85.2 without Norse) |
| Multiple choice | 3 | −74.8 (Kp alone −82.4) |
| Numeric | 12 | −41.2 |
| Discrete | 12 | −86.4 |

## Per question

- [Norse Atlantic close ≥ NOK 0.020 on 11 Dec](https://www.metaculus.com/questions/46875/) **−154.5**.
  Forecast 8%, resolved Yes. The research had the 30 Nov close, NOK 0.0237, *above* the
  threshold, and a price that had swung from 0.0106 (27 Nov) to 0.0237 (30 Nov). The forecasters bet
  on a bankruptcy crash. Each listed "trading suspended at the 0.0237 close" as a Yes path,
  then gave it almost no weight. This is overconfidence on a coin-flip price threshold.
- [Highest Kp on 10 Dec](https://www.metaculus.com/questions/46863/) **−82.4** (MC). Only 15% on
  "Kp ≤ 2.67" (the outcome), 38% on Kp 4–4.67. The research quoted the official forecasts:
  "only 'active' (Kp 4) conditions", plus that forecasts "over-predict G1 storms (a 27 Nov
  G1 watch verified only at Kp 2.33)". The forecasters leaned on a 27-day recurrence story.
- [Assemblée nationale adopts the foreign-interference bill by 11 Dec](https://www.metaculus.com/questions/46884/)
  **−51.3**. 72%, resolved No. The research noted that the floor debate was set for 8–11 Dec,
  that no date for the final vote had been published, and that the vote can be a *scrutin
  public solennel*. The Assembly usually schedules a solemn vote for a later sitting, which
  would fall outside the window. The forecasters didn't weigh that route to No.
- [Bangladesh PM's formal dialogue with Jamaat before 12 Dec](https://www.metaculus.com/questions/46891/)
  **−43.8**. 70%, resolved No. The research said no meeting had been held yet, that it was
  "when, not whether", and that there was a venue dispute and a packed December. That is a
  pending event that needed scheduling inside 10 days.
- [Spot bitcoin ETFs: > $400M net outflows on 10 Dec](https://www.metaculus.com/questions/46888/)
  **−43.6**. 58%, resolved No. The bot extrapolated a record outflow streak, but the latest
  daily figure in the research was $389M. A single named day above a high bar is unlikely
  even during a streak.
- [10-year Treasury par yield ≥ 5.00% on 11 Dec](https://www.metaculus.com/questions/46850/) **−31.9**.
  58%, resolved No. The yield was 4.94%, 6 basis points below the threshold with 9 trading
  days left; a simple random-walk estimate on typical daily moves gives roughly 35–45%. The
  bot added weight for a December FOMC hike that the research itself called "nearly fully
  priced in (approximately 96% probability)".
- [Centre Party MPs no longer listed](https://www.metaculus.com/questions/46846/) **−34.3**,
  [daily sunspot number](https://www.metaculus.com/questions/46853/) **−28.8**,
  [orbital launches](https://www.metaculus.com/questions/46865/) **−20.5**,
  [attack drones](https://www.metaculus.com/questions/46859/) **−20.4**. Outcomes inside wide ranges
  (sunspots 12–130, drones 5–430), so the field's narrower forecasts scored better. Centre
  Party: "I keep the upper tail wide to respect the unknown unknowns."
- [UKHSA COVID admission rate](https://www.metaculus.com/questions/46855/) **−25.2**. Latest hard
  figure 2.96 (rising); the bot's median was 4.05 and the outcome 3.2. It extrapolated the
  rise and kept a wide range.
- [Argentina riesgo país](https://www.metaculus.com/questions/46857/) **−30.8**. The newest figure the
  research found was from 6 Nov (930). The outcome was 940 and the bot's median 885. This is
  a **research gap**: no current value for a market indicator.

## Patterns

- **Change over status quo.** Norse, Treasury, ETF outflows, Assemblée, Bangladesh and Kp
  all lost by betting that something would move or happen inside a ~10-day window. The
  binary prompt already mentions the status quo, but it isn't enough. This is tested across
  every binary, not just the losses: 4 Yes out of 25 against an average forecast of 39%.
- **Width advice in the numeric prompt.** Twenty of 24 rationales echo it, and the outcome
  data says the ranges are too wide.
- **No model stands out.** Only 6 questions were mostly Gemini, which is too few to compare.
  Norse and Kp were both Nemotron.

## Suggestions (need Mohammed's OK before changing forecasting code)

1. **Numeric prompt**: replace "set wide 90/10 intervals to account for unknown unknowns"
   with: centre on the latest known value unless there's a specific reason to move, make the
   10–90 range miss about 1 time in 5, and put no probability below zero for counts. Would
   have helped 46846, 46853, 46855, 46859, 46865, 46848.
2. **Binary/MC prompts**: with days left, a pending step usually slips. Check the exact
   procedure the resolution needs (e.g. a solemn vote after the window). For a market price
   against a threshold, start from the current price and typical daily moves, because
   markets already price in scheduled events. Keep forecasts out of the extremes when your
   own scenarios include a live path to the other side. Would have helped 46875, 46884,
   46891, 46888, 46850, 46863.
3. **Later, bigger**: give research a current price for market questions. Market Pulse
   already downloads market data. Would have helped 46857 and 46875, and would make
   suggestion 2 concrete.

Already done: paid Gemini top-up (covers burst days), one readable forecast is enough to
post (the Dec 14 loss), and the run chain is steady (the 30 Nov misses).

**Status, 16 Dec:** suggestions 1, 2 and 3 are in (commits 593cb8a and b8ac719 onwards):
the new instructions, and a Yahoo Finance block in research (`market_data.py`). Checked on
one open question of each type in bot-testing-area: all four forecast and parsed. Judge them
on the next MiniBench round (late December) and the Spring tournament, by re-running this
review with `.github/review/request.txt`.
