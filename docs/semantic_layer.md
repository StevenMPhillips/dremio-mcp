# Semantic Layer (BSL) for Dremio MCP

This optional feature lets you drop YAML models in a folder and use MCP tools
to list and query semantic models backed by Dremio.

## Enable

1) Install extras (optional deps):
```
uv sync --extra semantic
```

2) Add to your MCP server config (default: `~/.config/dremioai/config.yaml`):
```
semantic_layer:
  enabled: true
  models_dir: "~/.config/dremioai/models"
  reflect_schema: true
  flight:
    host: "data.dremio.cloud" # or your software host
    port: 443                 # 32010 for software by default
```

Dremio connection (PAT for Cloud or user/password for Software) is taken
from the existing `dremio:` section of this config.

## Model YAML

- The loader now delegates YAML parsing to Boring Semantic Layer (BSL). You can use BSL syntax, including multi-line expressions and filters.
- We require schema reflection; there is no synthetic/fallback schema mode.
- If a column name collides with a Python keyword or isn’t a valid identifier, use bracket syntax: `_["pass"]` instead of `_.pass`.

Create files like `~/.config/dremioai/models/flights.yaml`:
```yaml
version: 0.1
name: flights
table: MySpace.MyFolder.flights
description: Demo flight model

time_dimension: dep_time

dimensions:
  origin: { expr: "origin" }
  destination: { expr: "dest" }
  carrier: { expr: "carrier" }

measures:
  total_flights: { agg: count }
  avg_distance:  { agg: avg, expr: "distance" }
```

More examples are available in `examples/models`.

## Tools

- `semantic/list_models`
- `semantic/get_model {name}`
- `semantic/query_model { name, dimensions, measures, where, time_range, order_by, limit }`

The server compiles queries with Ibis/SQLGlot and executes them through
Arrow Flight SQL (ADBC) against Dremio.

## Notes
- BSL parses the YAML; we no longer maintain a custom YAML parser in this project.
- Schema reflection is required (no degraded/fallback mode). Failures will surface so you can fix auth/network/table issues.
- If you use column names like `pass`, prefer `_["pass"]` in expressions.
- Dependencies: use the `semantic` extra (`uv sync --extra semantic`). On recent ibis, `pyarrow-hotfix` is required and is included in the extra.
- Works with Dremio Cloud (PAT) and Software (user/password).
- Feature is optional; if extras aren’t installed or `enabled: false`, nothing loads.


## Examples

- See `examples/models/flights_delays.yaml` for a simple model with boolean means and a multi-line computed metric.

Example query (on-time performance by carrier):
```json
{
  "name": "flights_delays",
  "dimensions": ["carrier"],
  "measures": ["on_time_rate", "performance_index"],
  "order_by": [["on_time_rate", "desc"]],
  "limit": 10
}
```

### Invoking the MCP tool

If your client supports MCP tools directly, call the tool named `semantic_query_model` with an args object matching the fields below:

- name: string (model name)
- dimensions: string[]
- measures: string[]
- filters or where: array of simple conditions or a single condition (implementation-dependent; strings or dicts)
- time_range: { start?: string, end?: string, grain?: string }
- order_by: [[field, direction]] where direction is "asc" | "desc"
- having: post-aggregation filters on measures; either an array of simple dicts like `{ "measure": "avg_distance", "op": ">", "value": 500 }` or strings like `"avg_distance > 500"`. Internally, we apply these as HAVING (or a WHERE on an aggregated subquery).

- limit: number

Example invocation:
```json
{
  "tool": "semantic_query_model",
  "args": {
    "name": "flights_delays",
    "dimensions": ["carrier"],
    "measures": ["on_time_rate", "performance_index"],
    "order_by": [["on_time_rate", "desc"]],
    "limit": 10
  }
}
```


