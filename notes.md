# Notes

## Changes

- 29 Nov 2026: first version, the template on free OpenRouter models with news headlines for research. Added the Market Pulse bot.
- 30 Nov: Gemini for the forecasts. One long workflow instead of lots of short runs, because GitHub paused the fork.
- 3 Dec: email alerts through healthchecks.io.
- 16 Dec: paid Gemini when the free quota runs out. New instructions (narrower ranges, more weight on nothing changing, start from the current price) and prices in the research.
- 22 Dec: Market Pulse keeps a copy of its data for when a source is down.
- 24 Dec: rebuilt the research, with step by step lookups, paid search, weather/sports/odds data and a second researcher. Forecasts from Gemini, GPT and Claude. Smooth curves for number questions. Forecasts far outside an open range no longer get lost.
- 29 Dec: limit per run up from $4 to $8. On the 28th it ran out with 7 questions waiting and one of them only got the weakest model. GitHub paused the fork again ("compute that is wasted"), off from 00:17 to 09:18. That cost about 12 questions of the 28 Dec MiniBench (posts 47379-47390). Made it a standalone repo the same day so that doesn't happen again.

<<<<<<< HEAD
- 1 Jan 2027: pages are opened as a bot and not as Chrome. FRED had failed every single time, and BLS, SEC, CDC and the Labor Department were blocked too. Numbers: average of the three curves instead of the median, no more flattening twice, and the chance of a zero isn't cut any more. Company results in Market Pulse (revenue, EPS, guidance) in their last 24 hours. MiniBench only with free models unless there's more than $40. AskNews as soon as there's a key.
=======
- 1 Jan 2027: pages are opened as a bot and not as Chrome. FRED had failed every single time since 24 Dec, and BLS, SEC, CDC and the Labor Department were blocked too. Data feeds come through row by row. Numbers: average of the three curves instead of the median, no more flattening twice, and the chance of a zero isn't cut any more. Company results in Market Pulse (revenue, EPS, guidance) in their last 24 hours. MiniBench only with free models unless there's more than $40. AskNews as soon as there's a key.
>>>>>>> jan

## Results

MiniBench 30 Nov: -271.6, 456th of 679, 52 of 60 questions.

| type | questions | points |
|---|---|---|
| yes/no | 25 | -69.3 |
| multiple choice | 3 | -74.8 |
| numeric | 12 | -41.2 |
| discrete | 12 | -86.4 |

The two worst were a share price (-154.5) and the Kp index (-82.4). The average yes/no forecast was 39% but only 4 of 25 were yes. Ranges were too wide: 1 of 24 answers fell outside the 10-90 range, should be about 5.

MiniBench 14 Dec: -460.4, 641st of 816, 59 of 60 questions. Still the old research.

| type | questions | points |
|---|---|---|
| yes/no | 24 | -271.4 |
| multiple choice | 7 | -34.3 |
| numeric | 14 | -228.4 |
| discrete | 13 | +73.7 |

The worst was an aftershock question (-127), forecast at 12%.

Fall 2026 so far (1 Jan): +147 from 47 questions, 436th of 1,380.

<<<<<<< HEAD
Market Pulse 26Q4 so far (1 Jan): +9 from 8 questions, 229th of 449. Joined in December. Winning something took about +9 a question there, and 19 of the questions were company results, which it skipped.
=======
Market Pulse 26Q4 so far (1 Jan): +9 from 8 questions, 229th of 449. Joined at the end of November. 19 of that quarter's questions were company results, which it can't do.
>>>>>>> jan

## Worth remembering

- Research matters more than the model. Metaculus runs the same models with and without their own research, and the ones that do it mostly score 10-20 points more per question.
- The free Bing search only really uses the first word of a query.
- For the free quota Gemini 3.7 Flash counts as 3.8, and 3.5 as 3.6.
- A season pays roughly 2 x (average points per question)^2 dollars, so +5 is about $50 and +10 about $200. MiniBench needs about +17 to win anything, +12 for the top 5%.
<<<<<<< HEAD
=======
- No prize is smaller than $50. On 1 Jan that took 834 points in the Fall season (first place 4,233, $1,295), 384 in Market Pulse (1,146, $446) and 945 in the last MiniBench (1,236, $86). Points add up, so answering every question counts as much as the average.
- In Metaculus's survey of bot makers (summer 2026) the clearest links with a good score were strong models, also for the research, more spent per question, and opening pages. AskNews alone had none.
>>>>>>> jan
- Average against median on 46 past number questions, same three forecasts: +2.3 a question, better on 29. No real difference for yes/no.
- AskNews: about 500 credits a month on Pro, 1 for a search of the last 48 hours and 5 for older. Metaculus's own bots do worse with AskNews alone than with their own searches, so it's one more source and doesn't replace anything.
- Before 16 Dec 7 of 63 number answers fell outside the 10-90 range, should be about 13. Narrower ranges would only have given 2-3 points.
- Cost per question on 28 Dec: about $0.40. Claude Opus $0.18, paid Gemini $0.10 (the free one was overloaded most of the day), GPT $0.07, research $0.05.

## To check in January

- MiniBench from 28 Dec against the 30 Nov numbers (nothing resolved yet on 1 Jan)
- whether GPT and Claude beat Gemini on the same questions. Every forecast is signed with its model and the review now prints the comparison. They are most of the cost, so this decides whether more credit is worth it for the season.
- that the company results in Market Pulse get a forecast, the first ones close around 20 Jan
