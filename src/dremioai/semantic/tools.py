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
        where: Optional[Any] = None,  # Back-compat alias for filters
        time_range: Optional[Dict[str, str]] = None,
        order_by: Optional[List[Tuple[str, str]]] = None,
        limit: Optional[int] = 100,
        chart_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from boring_semantic_layer import QueryExpr  # lazy import
        from .runner import execute_sql, compile_to_sql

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

        q: QueryExpr = m.query(
            dimensions=dimensions or [],
            measures=measures or [],
            filters=filters_arg,
            time_range=time_range,
            order_by=order_by,
            limit=limit,
        )
        # Obtain SQL from QueryExpr across BSL versions
        sql_attr = getattr(q, "sql", None)
        if callable(sql_attr):
            sql = sql_attr()
        elif isinstance(sql_attr, str):
            sql = sql_attr
        else:
            # Fallback: compile from expression/ibis
            try:
                expr = q.to_expr()  # newer API
            except Exception:
                expr = q.to_ibis()  # older API
            sql = compile_to_sql(expr)
        # Ensure plain str (some libs return SQLString-like objects)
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
            description="Query a semantic model (dimensions/measures/filters)",
        )
    else:
        # Fallback: try decorator API if present
        tool = getattr(server, "tool", None)
        if callable(tool):
            tool("semantic_list_models")(list_models)
            tool("semantic_get_model")(get_model)
            tool("semantic_query_model")(query_model)

