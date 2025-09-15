## NFL Play‑By‑Play with a Semantic Layer: Why it matters

This example shows why a thin semantic layer over Dremio is valuable for advanced sports analytics, using a play‑by‑play (PBP) model. It focuses on a subtle but critical metric: NFL passer rating.

### The problem with raw SQL or fixed views
- Correct definitions are easy to get wrong. In this dataset, a sack counts as an attempt unless you explicitly exclude it, and two‑point conversion plays must be excluded as well. Many generic models miss this nuance and compute an inflated or deflated rating.
- Non‑additive metrics require recomputation at query time. Passer rating is non‑additive: you can’t sum/avg pre‑aggregated values to get a correct value at a different grain. You need the raw inputs (completions, attempts, yards, TDs, INTs) at the query grain.
- Fixed SQL views bake in one grain. If you hard‑code a view to season‑level, you can’t correctly get weekly, team, or game splits from that same pre‑rolled output.

A semantic model solves this by:
- Encoding the correct business logic (filters, exclusions) once.
- Deferring aggregation so measures are computed at the grain you query (week/team/QB/season/etc.).
- Letting you ask ad‑hoc questions at different grains without rewriting SQL each time.

### Model highlights (YAML excerpts)
These snippets illustrate the key ideas. Your full model lives at:
~/.config/dremioai/models/play_by_play.yaml

- Attempts: exclude sacks and two‑point conversions when counting pass attempts.

````yaml
attempts: _.pass_attempt.sum(where=((_.sack == 0) & (_.two_point_attempt == 0)))
````


- Passer rating: computed at the query grain using sums and safe divisions; works at any grouping (QB, team, week, season).

````yaml
passer_rating:
  expr: |
    ( (((_.complete_pass.sum() / _.pass_attempt.sum(where=((_.sack == 0) & (_.two_point_attempt == 0))).nullif(0)) - 0.3) * 5).clip(0, 2.375)
    + (((_.passing_yards.sum() / _.pass_attempt.sum(where=((_.sack == 0) & (_.two_point_attempt == 0))).nullif(0)) - 3) * 0.25).clip(0, 2.375)
    + (((_.pass_touchdown.sum() / _.pass_attempt.sum(where=((_.sack == 0) & (_.two_point_attempt == 0))).nullif(0)) * 20)).clip(0, 2.375)
    + ((2.375 - ((_.interception.sum() / _.pass_attempt.sum(where=((_.sack == 0) & (_.two_point_attempt == 0))).nullif(0)) * 25))).clip(0, 2.375) ) / 6 * 100
````


Tip: If a source column is a Python keyword (like pass), use bracket syntax in BSL expressions: _["pass"].

### What you can ask (and why it’s correct)

1) Top weekly passers by success rate, requiring workload (HAVING attempts ≥ 15)
- Grain: passer_name × week × team_offense × season
- Guarantees per‑row rating is computed with sacks and two‑pt plays excluded and that each row represents a meaningful workload

````json
{
  "name": "pbp",
  "dimensions": ["passer_name", "week", "team_offense", "season"],
  "measures": ["success_rate", "passer_rating", "epa_sum", "epa_avg",
                "attempts", "completions", "pass_yards", "pass_tds", "interceptions"],
  "filters": [
    {"field": "season_type", "operator": "=",  "value": "REG"},
    {"field": "season",      "operator": ">=", "value": 2014}
  ],
  "having": [ {"field": "attempts", "op": ">=", "value": 15 } ],
  "order_by": [["success_rate", "desc"]],
  "limit": 15
}
````


2) Season‑level passer rating by QB
- Grain: passer_name × season
- Same formula; measures recompute correctly at season level.

````json
{
  "name": "pbp",
  "dimensions": ["passer_name", "season"],
  "measures": ["passer_rating", "attempts", "completions", "pass_yards"],
  "filters": [{"field": "season_type", "operator": "=", "value": "REG"}],
  "order_by": [["passer_rating", "desc"]],
  "limit": 25
}
````


3) Weekly EPA trend by offense
- Grain: team_offense × season × week
- Explore efficiency trends over a season while the model handles aggregation details.

````json
{
  "name": "pbp",
  "dimensions": ["team_offense", "season", "week"],
  "measures": ["epa_avg", "play_count"],
  "filters": [{"field": "season_type", "operator": "=", "value": "REG"}],
  "order_by": [["season", "asc"], ["week", "asc"]]
}
````


4) Team success rate leaderboard (season‑to‑date)
- Grain: team_offense
- Non‑additive metrics (like passer rating) are safe to include here since they’re recomputed at team grain.

````json
{
  "name": "pbp",
  "dimensions": ["team_offense"],
  "measures": ["success_rate", "epa_avg", "play_count"],
  "filters": [
    {"field": "season_type", "operator": "=", "value": "REG"},
    {"field": "season", "operator": "=", "value": 2024}
  ],
  "order_by": [["success_rate", "desc"]],
  "limit": 20
}
````


### Why a semantic layer beats ad‑hoc SQL here
- One definition of truth: The model encodes nuanced rules (exclude sacks/two‑pt) once, so every query is consistent.
- Grain‑flexible metrics: Non‑additive metrics like passer rating recompute correctly at any grain.
- Less boilerplate: Analysts can focus on questions (dimensions/measures/filters) rather than fragile SQL.
- Safer evolution: You can improve definitions centrally (e.g., better success criteria) without changing dashboards.

### Running from an MCP client
Call the tool named semantic_query_model. Example payloads above can be passed as args. Key fields:
- name: model name (e.g., "pbp")
- dimensions: group‑by columns
- measures: metrics to compute at the current grain
- filters: pre‑aggregation filters (strings or simple dicts)
- having: post‑aggregation filters (e.g., attempts ≥ 15)
- order_by: [[field, "asc"|"desc"]]
- time_range: optional ({start, end, grain})
- limit: max rows

### Takeaways
- Passer rating is easy to get wrong; the semantic layer makes it correct and reusable.
- Because metrics are recomputed at the query grain, you can slice by QB, team, week, or season with the same model.
- HAVING‑style thresholds (like attempts ≥ N) keep results meaningful without pre‑baking logic in SQL views.



### Real example: Top 10 QBs by avg EPA (2025, min 30 attempts)
Prompt to assistant:
- list the top 10 quarterbacks so far for the 2025 season by avg epa, minimum 30 attempts. also include total epa, passer rating, total yards total tds, total ints

Tool payload sent (semantic_query_model):

````json
{
  "name": "pbp",
  "dimensions": ["passer_name"],
  "measures": ["epa_avg", "epa_sum", "passer_rating", "pass_yards", "pass_tds", "interceptions", "attempts"],
  "filters": [{"field": "season", "operator": "=", "value": 2025}, {"field": "play_type", "operator": "=", "value": "pass"}],
  "having": [{"field": "attempts", "op": ">=", "value": 30}],
  "order_by": [["epa_avg", "desc"]],
  "limit": 10
}
````


Compiled SQL (excerpt):

````sql
SELECT *
FROM (
  SELECT "t1"."passer_player_name" AS "passer_name",
         AVG("t1"."epa") AS "epa_avg",
         SUM("t1"."epa") AS "epa_sum",
         ... AS "passer_rating",
         SUM("t1"."passing_yards") AS "pass_yards",
         ... AS "attempts"
  FROM "myData"."pbp" AS "t0"
  WHERE "t0"."season" = 2025 AND "t0"."play_type" = 'pass'
  GROUP BY 1
) AS "t2"
WHERE "t2"."attempts" >= 30
ORDER BY "t2"."epa_avg" DESC
LIMIT 10
````


Why this is good:
- The model’s passer_rating embeds the correct exclusions (no sacks or 2PT) and recomputes at the requested grain (QB), so results are correct without hand-written SQL.
- HAVING is applied post-aggregation to enforce the workload threshold (attempts ≥ 30) before ranking.
