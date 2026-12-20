---
name: metrics
description: "Read the user's product numbers from the local metrics db: what moved on the latest day, a metric's series, the analytics loop's hypotheses against their baseline, how fresh videos are doing. Use for what changed in the numbers, how is the product doing, did the change work, did the short take off."
---

# Metrics: what moved, and whether a bet paid off

All four tools read a local database of daily snapshots; nothing is fetched live.

| Question | Tool |
|---|---|
| what changed on the latest day | `metrics_digest` (start here) |
| one metric or family over a window | `metrics_query` |
| did a change move the number it was meant to | `hypotheses` (`status: "due"` for verdicts) |
| how fresh videos are doing, did a short take off | `youtube_fresh` |

## Order of work

1. `metrics_digest` lists every metric whose latest value differs from the mean of the
   days before by at least `min_pct` and `min_abs`, biggest relative move first.
2. For a move that matters, `metrics_query` with `product` and `metric_like` (a SQL
   `LIKE` on the key, e.g. `traffic.%.web.%`) and `days` gives first and last value,
   delta, delta % and points.
3. For "did it work": `hypotheses` shows each bet (the change, its metric, direction,
   baseline, deadline) with the current value. A verdict is one of: moved the right way,
   did not move, moved the wrong way, no data. Not "needs more time" once the deadline
   has passed.

## Rules that keep the numbers honest

- Never sum families. Traffic is sampled and `people_*` keys are people-days; store
  numbers are the store's exact totals. Each family is read on its own.
- A move of a few percent on small counts is noise, not a finding. Say the absolute
  numbers next to the percentage.
- Every answer ends with how fresh each source is. A stale source is reported as stale,
  not read as a drop.
- Name the cause only when the data shows it (a release date, a campaign, an outage).
  Otherwise say the move and that its cause is unknown.
