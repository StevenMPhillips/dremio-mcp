from __future__ import annotations
import os
import glob
from typing import Any, Dict

# Lazy imports inside functions to avoid hard deps during normal test runs


def _flight_connect(host: str, port: int, token: str | None = None, user: str | None = None, password: str | None = None, prefer_token: bool = True):
    from adbc_driver_flightsql.dbapi import connect as flightsql_connect
    from adbc_driver_flightsql import DatabaseOptions

    # adbc_driver_flightsql.dbapi.connect(uri, db_kwargs=None, conn_kwargs=None, **kwargs)
    scheme = "grpc+tls" if int(port) == 443 else "grpc"
    uri = f"{scheme}://{host}:{port}"
    db_kwargs: dict = {}
    # Auth precedence can be controlled by prefer_token flag
    if prefer_token and token:
        # Use the standard authorization header for bearer PATs
        db_kwargs[DatabaseOptions.AUTHORIZATION_HEADER.value] = f"Bearer {token}"
    elif user and password:
        # Use the correct option names for Flight SQL username/password auth
        db_kwargs["username"] = user
        db_kwargs["password"] = password
    elif token:
        # If only token present and prefer_token is False, still attempt token
        db_kwargs[DatabaseOptions.AUTHORIZATION_HEADER.value] = f"Bearer {token}"
    # No conn_kwargs used currently; defaults are fine
    return flightsql_connect(uri, db_kwargs=db_kwargs)


def _reflect_pyarrow_schema(conn, table_name: str, db_schema: str | None):
    return conn.adbc_get_table_schema(table_name, db_schema_filter=db_schema)


def _ibis_table_from_path(path: str, reflect: bool, flight_kwargs: Dict[str, Any], override_schema=None):
    import ibis
    from ibis.expr.schema import from_pyarrow_schema

    parts = path.split(".")
    db_schema = ".".join(parts[:-1]) or None
    table = parts[-1]
    if reflect:
        # Try PAT first (Authorization header); on UNAUTHENTICATED, retry with username/password
        from adbc_driver_manager import ProgrammingError
        try:
            conn = _flight_connect(prefer_token=True, **flight_kwargs)
            try:
                pa_schema = _reflect_pyarrow_schema(conn, table, db_schema)
                sch = from_pyarrow_schema(pa_schema)
            finally:
                conn.close()
        except ProgrammingError as e:
            if "UNAUTHENTICATED" in str(e):
                conn = _flight_connect(prefer_token=False, **flight_kwargs)
                try:
                    pa_schema = _reflect_pyarrow_schema(conn, table, db_schema)
                    sch = from_pyarrow_schema(pa_schema)
                finally:
                    conn.close()
            else:
                raise
        return ibis.table(name=path, schema=sch)
    # Non-reflection mode: use provided override schema when available
    if override_schema is not None:
        return ibis.table(name=path, schema=override_schema)
    # Fallback minimal schema
    return ibis.table(name=path, schema=ibis.schema({"placeholder": "string"}))




def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml  # lazy import

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_models(models_dir: str, reflect_schema: bool, flight_kwargs: Dict[str, Any]):
    """
    Thin loader that defers YAML parsing to Boring Semantic Layer and only resolves
    Dremio-backed ibis tables by reflecting schema via Flight SQL.

    - Scans models_dir for *.yml/*.yaml
    - Collects all referenced table names
    - Reflects schemas from Dremio and builds ibis tables
    - Delegates model parsing to SemanticModel.from_yaml(tables=...)
    """
    from boring_semantic_layer import SemanticModel
    import ibis
    import yaml

    root = os.path.expanduser(models_dir)
    yaml_paths = sorted(glob.glob(os.path.join(root, "*.yaml")) + glob.glob(os.path.join(root, "*.yml")))
    # 1) Collect table names referenced by YAML files
    table_names: set[str] = set()
    for path in yaml_paths:
        try:
            cfg = _load_yaml(path)
        except Exception:
            cfg = {}
        if isinstance(cfg, dict) and ("table" in cfg or "name" in cfg):
            # Single model at root
            tbl = cfg.get("table")
            if isinstance(tbl, str) and tbl:
                table_names.add(tbl)
        if isinstance(cfg, dict):
            for _k, v in cfg.items():
                if isinstance(v, dict) and "table" in v and isinstance(v["table"], str):
                    table_names.add(v["table"])
    # 2) Build ibis tables by reflecting schema from Dremio (no synthetic schemas)
    tables: Dict[str, object] = {}
    for tbl_name in sorted(table_names):
        # Always reflect to ensure correctness
        t = _ibis_table_from_path(tbl_name, reflect=True, flight_kwargs=flight_kwargs, override_schema=None)
        tables[tbl_name] = t
    # 3) Let BSL parse YAMLs with our tables mapping
    merged: Dict[str, SemanticModel] = {}
    for path in yaml_paths:
        models_from_file = SemanticModel.from_yaml(str(path), tables=tables)
        merged.update(models_from_file)  # later files override on name collisions
    return merged

