# Notes

## Changes

- 29 Nov 2026: first version, the template on free OpenRouter models with news headlines for research. Added the Market Pulse bot.
- 30 Nov: Gemini for the forecasts. One long workflow instead of lots of short runs, because GitHub paused the fork.
- 3 Dec: email alerts through healthchecks.io.
- 16 Dec: paid Gemini when the free quota runs out. New instructions (narrower ranges, more weight on nothing changing, start from the current price) and prices in the research.
- 22 Dec: Market Pulse keeps a copy of its data for when a source is down.
- 24 Dec: rebuilt the research, with step by step lookups, paid search, weather/sports/odds data and a second researcher. Forecasts from Gemini, GPT and Claude. Smooth curves for number questions. Forecasts far outside an open range no longer get lost.
- 29 Dec: limit per run up from $4 to $8. On the 28th it ran out with 7 questions waiting and one of them only got the weakest model. GitHub paused the fork again ("compute that is wasted"), off from 00:17 to 09:18. That cost about 12 questions of the 28 Dec MiniBench (posts 47379-47390). Made it a standalone repo the same day so that doesn't happen again.

## Results

MiniBench 30 Nov: -271.6, 456th of 679, 52 of 60 questions.

| type | questions | points |
|---|---|---|
| yes/no | 25 | -69.3 |
| multiple choice | 3 | -74.8 |
| numeric | 12 | -41.2 |
| discrete | 12 | -86.4 |

The two worst were a share price (-154.5) and the Kp index (-82.4). The average yes/no forecast was 39% but only 4 of 25 were yes. Ranges were too wide: 1 of 24 answers fell outside the 10-90 range, should be about 5.

Fall 2026 so far (24 Dec): +124 from 21 questions, 341st of 1,156.

## Worth remembering

- Research matters more than the model. Metaculus runs the same models with and without their own research, and the ones that do it mostly score 10-20 points more per question.
- The free Bing search only really uses the first word of a query.
- For the free quota Gemini 3.7 Flash counts as 3.8, and 3.5 as 3.6.
- A season pays roughly 2 x (average points per question)^2 dollars, so +5 is about $50 and +10 about $200. MiniBench needs about +17 to win anything, +12 for the top 5%.
- Cost per question on 28 Dec: about $0.40. Claude Opus $0.18, paid Gemini $0.10 (the free one was overloaded most of the day), GPT $0.07, research $0.05.

## To check in January

- MiniBench from 28 Dec against the 30 Nov numbers
- whether GPT and Claude beat Gemini on the same questions (every forecast is signed with its model)
