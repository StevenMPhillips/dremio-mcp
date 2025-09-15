from __future__ import annotations
from typing import Any
import re

# Keep heavy deps lazy to avoid import errors during normal runs

def execute_sql(sql: str, host: str, port: int, token: str | None, user: str | None, password: str | None):
    from adbc_driver_flightsql.dbapi import connect as flightsql_connect
    from adbc_driver_flightsql import DatabaseOptions
    from adbc_driver_manager import ProgrammingError

    # Build Flight SQL URI and db kwargs matching the loader
    scheme = "grpc+tls" if int(port) == 443 else "grpc"
    uri = f"{scheme}://{host}:{port}"

    def _connect(use_token: bool):
        db_kwargs: dict[str, Any] = {}
        if use_token and token:
            db_kwargs[DatabaseOptions.AUTHORIZATION_HEADER.value] = f"Bearer {token}"
        elif user and password:
            db_kwargs["username"] = user
            db_kwargs["password"] = password
        return flightsql_connect(uri, db_kwargs=db_kwargs)

    # Prefer PAT; on UNAUTHENTICATED and if creds exist, retry with user/password
    try:
        conn = _connect(use_token=True)
        try:
            cur = conn.cursor()
            try:
                sql = _fix_dotted_identifiers(str(sql))
                cur.execute(sql)
                tbl = cur.fetch_arrow_table()
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
            return tbl.to_pandas()
        finally:
            conn.close()
    except ProgrammingError as e:
        if "UNAUTHENTICATED" in str(e) and user and password:
            conn = _connect(use_token=False)
            try:
                cur = conn.cursor()
                try:
                    sql = _fix_dotted_identifiers(str(sql))
                    cur.execute(sql)
                    tbl = cur.fetch_arrow_table()
                finally:
                    try:
                        cur.close()
                    except Exception:
                        pass
                return tbl.to_pandas()
            finally:
                conn.close()
        raise


def _fix_dotted_identifiers(sql: str) -> str:
    # Replace cases like "foo.bar" with "foo"."bar" (and more segments) for identifiers
    def repl(m):
        content = m.group(1)
        if "." not in content:
            return m.group(0)
        parts = content.split(".")
        return ".".join(f'"{p}"' for p in parts)

    return re.sub(r'"([A-Za-z0-9_\.]+)"', repl, sql)


def compile_to_sql(ibis_expr) -> str:
    # Ibis (>=9) compiles via SQLGlot; rely on the selected dialect bound to the table
    # Ensure we always return a plain string; some versions return SQLString objects
    try:
        sql = ibis_expr.to_sql()
    except Exception:
        # Fallback: older API or different name
        sql = str(ibis_expr)
    sql = str(sql)
    # Post-process to handle dotted identifiers quoted as a single name
    return _fix_dotted_identifiers(sql)

