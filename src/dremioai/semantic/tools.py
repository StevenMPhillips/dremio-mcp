from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

# Lazy import types so tests pass without optional deps installed

def register_semantic_tools(server, models: Dict[str, Any], flight_cfg: dict[str, Any]):
    """
    Register MCP tools on the provided FastMCP-like server:
      - semantic_list_models
      - semantic_get_model
      - semantic_query_model
    """

    # Implement using add_tool to avoid relying on a decorator API
    def list_models() -> Dict[str, List[str]]:
        return {"models": sorted(models.keys())}

    def get_model(name: str) -> Dict[str, Any]:
        m = models.get(name)
        if not m:
            return {"error": f"Unknown model '{name}'"}
        return {
            "name": m.name,
            "description": getattr(m, "description", None),
            "dimensions": list(m.dimensions.keys()),
            "measures": list(m.measures.keys()),
            "time_dimension": getattr(m, "time_dimension", None),
        }

    def query_model(
        name: str,
        dimensions: Optional[List[str]] = None,
        measures: Optional[List[str]] = None,
        filters: Optional[List[Any]] = None,
        where: Optional[Any] = None,  # Back-compat alias for filters (pre-agg)
        time_range: Optional[Dict[str, str]] = None,
        order_by: Optional[List[Tuple[str, str]]] = None,
        limit: Optional[int] = 100,
        chart_spec: Optional[Dict[str, Any]] = None,
        having: Optional[List[Any]] = None,  # post-aggregation filters
    ) -> Dict[str, Any]:
        from boring_semantic_layer import QueryExpr  # lazy import
        from .runner import execute_sql, compile_to_sql
        import re
        import ibis

        m = models.get(name)
        if not m:
            return {"error": f"Unknown model '{name}'"}

        # Normalize filters: prefer `filters`; accept a single `where` dict/string
        if filters is None and where is not None:
            if isinstance(where, list):
                filters_arg = where
            else:
                filters_arg = [where]
        else:
            filters_arg = filters

        # Build base query; if HAVING is requested, avoid pushing LIMIT to BSL so we can
        # filter post-aggregation before limiting (proper HAVING semantics).
        q: QueryExpr = m.query(
            dimensions=dimensions or [],
            measures=measures or [],
            filters=filters_arg,
            time_range=time_range,
            order_by=None if having else order_by,
            limit=None if having else limit,
        )

        # Helper to build predicates from simple dict or string conditions against a table
        def _ibis_predicate(table, cond):
            # dict form: {field|measure, op, value}
            if isinstance(cond, dict):
                field = cond.get("field") or cond.get("measure") or cond.get("name")
                op = (cond.get("op") or "").lower()
                val = cond.get("value")
                if field is None or not op:
                    raise ValueError("Invalid having condition dict; expected field/op/value")
                col = table[field]
                if op in ("gt", ">"):
                    return col > val
                if op in ("gte", ">="):
                    return col >= val
                if op in ("lt", "<"):
                    return col < val
                if op in ("lte", "<="):
                    return col <= val
                if op in ("eq", "="):
                    return col == val
                if op in ("neq", "!=", "<>"):
                    return col != val
                if op == "between":
                    lo, hi = val
                    return (col >= lo) & (col <= hi)
                if op in ("in", "not_in"):
                    vals = val if isinstance(val, (list, tuple)) else [val]
                    pred = col.isin(vals)
                    return ~pred if op == "not_in" else pred
                raise ValueError(f"Unsupported op in having: {op}")
            # string form: "measure OP literal"
            if isinstance(cond, str):
                m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|=|!=|<>|>|<)\s*(.+?)\s*$", cond)
                if not m:
                    raise ValueError(f"Unsupported having string: {cond}")
                field, op, raw = m.groups()
                # Try to parse numeric; else strip quotes
                try:
                    if raw.lower().endswith('f'):
                        raw = raw[:-1]
                    val = float(raw) if ("." in raw or "e" in raw.lower()) else int(raw)
                except Exception:
                    val = raw.strip().strip("'\"")
                col = table[field]
                return {
                    ">": col > val,
                    ">=": col >= val,
                    "<": col < val,
                    "<=": col <= val,
                    "=": col == val,
                    "!=": col != val,
                    "<>": col != val,
                }[op]
            raise ValueError(f"Unsupported having condition type: {type(cond)}")

        # Try to obtain an ibis expression so we can apply HAVING-like filters as a post-agg filter
        sql: str | None = None
        expr = None
        try:
            expr = q.to_expr()  # newer API
        except Exception:
            try:
                expr = q.to_ibis()  # older API
            except Exception:
                expr = None
        if expr is not None and having:
            preds = [_ibis_predicate(expr, c) for c in (having if isinstance(having, list) else [having])]
            from functools import reduce
            import operator
            predicate = reduce(operator.and_, preds)
            expr = expr.filter(predicate)
            # Apply order_by and limit after HAVING if provided
            if order_by:
                sort_exprs = []
                for name2, dirn in order_by:
                    col = expr[name2]
                    sort_exprs.append(col.desc() if str(dirn).lower() == "desc" else col.asc())
                expr = expr.order_by(sort_exprs)
            if limit:
                expr = expr.limit(limit)
            sql = compile_to_sql(expr)
        else:
            # Obtain SQL from QueryExpr across BSL versions
            sql_attr = getattr(q, "sql", None)
            if callable(sql_attr):
                base_sql = str(sql_attr())
            elif isinstance(sql_attr, str):
                base_sql = sql_attr
            else:
                # Fallback: compile from expression/ibis
                if expr is None:
                    try:
                        expr = q.to_expr()
                    except Exception:
                        expr = q.to_ibis()
                base_sql = compile_to_sql(expr)
            if having:
                # Wrap as subquery and apply WHERE on aggregated columns (equivalent to HAVING)
                def _sql_pred(cond):
                    if isinstance(cond, dict):
                        field = cond.get("field") or cond.get("measure") or cond.get("name")
                        op = cond.get("op") or ":"
                        val = cond.get("value")
                        if isinstance(val, str) and not (val.startswith("'") or val.startswith('"')):
                            val = f"'{val}'"
                        return f'"{field}" {op} {val}'
                    if isinstance(cond, str):
                        return cond
                    raise ValueError("Unsupported having condition type for SQL")
                where_sql = " AND ".join(_sql_pred(c) for c in (having if isinstance(having, list) else [having]))
                sql = f"SELECT * FROM ({base_sql}) sub WHERE {where_sql}"
                # Apply order_by and limit after HAVING
                if order_by:
                    ob = ", ".join(f'"{f}" {d.upper()}' for f, d in order_by)
                    sql += f" ORDER BY {ob}"
                if limit:
                    sql += f" LIMIT {limit}"
            else:
                sql = str(base_sql)
        # Ensure plain str and execute
        sql = str(sql)
        df = execute_sql(sql, **flight_cfg)
        out = {"records": df.to_dict(orient="records")}
        if chart_spec:
            out["chart"] = chart_spec
        return out

    # Register with names without '/' to satisfy clients like Claude
    add = getattr(server, "add_tool", None)
    if callable(add):
        add(list_models, name="semantic_list_models", description="List available semantic models")
        add(get_model, name="semantic_get_model", description="Get details for a semantic model")
        add(
            query_model,
            name="semantic_query_model",
            description=(
                "Query a semantic model. Args: name, dimensions[], measures[], "
                "filters[]/where (pre-agg), time_range{start,end,grain}, "
                "order_by[[field,dir]], having[] (post-agg), limit, chart_spec."
            ),
        )
    else:
        # Fallback: try decorator API if present
        tool = getattr(server, "tool", None)
        if callable(tool):
            tool("semantic_list_models")(list_models)
            tool("semantic_get_model")(get_model)
            tool("semantic_query_model")(query_model)

