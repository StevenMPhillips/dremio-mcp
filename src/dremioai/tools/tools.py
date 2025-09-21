#
#  Copyright (C) 2017-2025 Dremio Corporation
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
from contextvars import ContextVar
from typing import (
    List,
    Dict,
    Any,
    Optional,
    Literal,
    Union,
    Annotated,
    ClassVar,
    get_args,
    get_type_hints,
    Callable,
    TypeVar,
    ParamSpec,
    Awaitable,
)

from dataclasses import dataclass, asdict, field

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request

from dremioai import log
import re
import functools

import pandas as pd
from dremioai.api.dremio import sql, usage, search
from dremioai.config import settings
from dremioai.config.tools import ToolType
from dremioai.api.prometheus import vm
from dremioai.api.dremio.catalog import get_schema, get_lineage, get_descriptions
from dremioai.api.util import run_in_parallel
from csv import reader
from io import StringIO
from sqlglot import parse_one
from sqlglot import expressions
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from dremioai.metrics.tool_metrics import invocation_counter, invocation_duration

logger = log.logger(__name__)

# Type variables for the secured decorator
P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class Property:
    type: Optional[str] = "string"
    description: Optional[str] = ""


@dataclass
class Parameters:
    # parameters: Optional[Dict[str, Parameter]] = field(default_factory=dict)
    type: Optional[str] = "object"
    properties: Optional[Dict[str, Property]] = field(default_factory=dict)
    required: Optional[List[str]] = field(default_factory=list)


@dataclass
class Function:
    name: str
    description: str
    parameters: Parameters


@dataclass
class Tool:
    """
    A wrapper for integrating the same tool with LangChain based tool calling agents.
    """

    type: Optional[str] = "function"
    function: Optional[Function] = None

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not self.function.parameters.properties:
            del d["function"]["parameters"]
        return d


class Tools:
    async def invoke(self):
        raise NotImplementedError("Subclasses should implement this method")


class ProjectIdMiddleware(BaseHTTPMiddleware):
    pat = re.compile(r"/mcp/([\da-z-]+)(/?.*)")
    logger = log.logger("ProjectIdMiddleware")

    # Context variable to store the current project ID
    project_id_context: ContextVar[str | None] = ContextVar("project_id", default=None)

    @classmethod
    def get_project_id(cls) -> Optional[str]:
        return cls.project_id_context.get()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint):
        ProjectIdMiddleware.logger.info(
            f"Request {request.url.path} body = {await request.body()!s}"
        )
        if m := ProjectIdMiddleware.pat.search(request.url.path):
            ProjectIdMiddleware.project_id_context.set(m.group(1))
        else:
            ProjectIdMiddleware.logger.debug(
                f"Path {request.url.path} ({request.url!r}) doesn't match"
            )

        return await call_next(request)


# A decorator to ensure a tool that needs to access Dremio runs with the correct token
# if invoked through streamable HTTP transport _with_ a valid Dremio bearer token
# It is a no-op if the tool is invoked through stdio transport, as MCP server ensures
# proper PAT is used for all requests.
def secured(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:

    @functools.wraps(fn)
    async def _impl(self, *args: P.args, **kw: P.kwargs) -> T:
        overrides = {}
        if isinstance((token := get_access_token()), AccessToken):
            overrides["dremio.pat"] = token.token
            logger.debug(
                f"Overriding PAT with token from request: {token.token[:4]}..."
            )

        if project_id := ProjectIdMiddleware.get_project_id():
            overrides["dremio.project_id"] = project_id
            logger.debug(f"Overriding project_id with {project_id}")

        return (
            await settings.run_with(fn, overrides, (self,) + args, kw)
            if overrides
            else await fn(self, *args, **kw)
        )

    return _impl


def with_metrics(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    @functools.wraps(fn)
    async def _impl(self, *args: P.args, **kw: P.kwargs) -> T:
        project_id = None
        if dremio := settings.instance().dremio:
            project_id = dremio.project_id
        invocation_counter.labels(
            project_id=project_id, tool=self.__class__.__name__
        ).inc()
        with invocation_duration.labels(
            project_id=project_id, tool=self.__class__.__name__
        ).time():
            return await fn(self, *args, **kw)

    return _impl


def _get_class_var_hints(tool: Tools, name: str) -> bool:
    if class_var := get_type_hints(tool, include_extras=True).get(name):
        if cls_args := get_args(class_var):
            if (annot := get_args(cls_args[0])) and len(annot) == 2:
                return annot[-1]


get_for = lambda tool: _get_class_var_hints(tool, "For")
get_project_id_required = lambda tool: _get_class_var_hints(tool, "project_id_required")


def is_tool_for(
    tool: Tools, tool_type: ToolType, dremio: settings.Dremio = None
) -> bool:
    if dremio is None and settings.instance().dremio:
        dremio = settings.instance().dremio

    if project_id_required := get_project_id_required(tool):
        if dremio is not None and dremio.project_id is None:
            return False

    if (For := get_for(tool)) is not None:
        if For & ToolType.EXPERIMENTAL and not dremio.enable_search:
            return False
        return (For & tool_type) != 0  # == tool_type
    return False


class GetFailedJobDetails(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF]]

    def group_by(self, df, by):
        return df.groupby(by).size().reset_index(name="count").to_dict(orient="records")

    @secured
    @with_metrics
    async def invoke(self) -> Dict[str, Any]:
        """Get the stats and details of failed or canceled jobs executed in the Dremio cluster in the past 7 days
        along with a split by job type

        Returns:
            A dictionary with the following keys:
            - Number of jobs in over 7 days
            - Job categories: A list of dictionaries with the following keys:
                - day: date of the job
                - query_type: type of the job
                - cnt: count of jobs
            - Job count by day, queryType and engine: A list of dictionaries with the following keys
                - day: date of the job
                - queryType: type of the job
                - engine: engine used
                - count: count of jobs
            - Job count by day, queryType and user: A list of dictionaries with the following keys
                - day: date of the job
                - queryType: type of the job
                - user: user who submitted the job
                - count: count of jobs
            - Job count by day, queriedDataset and state: A list of dictionaries with the following keys
                - day: date of the job
                - queriedDataset: dataset queried
                - state: state of the job
                - count: count of jobs
            - Job count by day, queryType and error: A list of dictionaries with the following keys
                - day: date of the job
                - queryType: type of the job
                - error: error message
                - count: count of jobs
        """
        table = (
            "sys.project.jobs_recent"
            if settings.instance().dremio.project_id
            else "sys.jobs_recent"
        )
        query = f"""/* dremioai: submitter={self.__class__.__name__} */
            select job_id as id,
            query_type as queryType,
            status as state,
            submitted_ts as startTime,
            query,
            (final_state_epoch_millis - submitted_epoch_millis) / 1000 as duration,
            queried_datasets as queriedDatasets,
                    user_name as "user",
            engine,
            error_msg
            from   {table}
            where to_date(submitted_ts) >= current_date - interval '7' day
            and status in ('CANCELED', 'FAILED')"""
        try:
            jdf = await sql.run_query(query=query, use_df=True)
            jdf["date"] = jdf["startTime"].dt.date

            # lookup only those who have erorrs to get detailed error messages
            return {
                "Number of jobs over 7 days": jdf.shape[0],
                "Job categories by day, queryType and state": self.group_by(
                    jdf, ["date", "queryType", "state"]
                ),
                "Job count by day, queryType and engine": self.group_by(
                    jdf, ["date", "queryType", "engine"]
                ),
                "Job count by day, queryType, user": self.group_by(
                    jdf, ["date", "queryType", "user"]
                ),
                "Job count by day, queriedDataset and state": self.group_by(
                    jdf.explode("queriedDatasets"), ["date", "queriedDatasets", "state"]
                ),
                "Job count by day, queryType and error": self.group_by(
                    jdf, ["date", "queryType", "error_msg"]
                ),
            }
        except RuntimeError as e:
            return {
                "error": str(e),
                "message": "The query failed. Please check the syntax and try again",
            }


class RunSqlQuery(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]
    _safe = [
        expressions.Select,
        expressions.With,
        expressions.Union,
    ]

    @staticmethod
    def ensure_query_allowed(s: str):
        if settings.instance().dremio.allow_dml:
            return

        try:
            q = parse_one(s)
            if any(isinstance(q, t) for t in RunSqlQuery._safe):
                return
        except:
            if not re.search(
                r"\b(drop|insert|update|truncate|delete|copy into|alter|create)\b",
                s,
                re.IGNORECASE,
            ):
                return
        raise ValueError(
            "The query contains a DML statement. Only select queries are allowed"
        )

    @secured
    @with_metrics
    async def invoke(self, s: str) -> Dict[str, Union[List[Dict[Any, Any]] | str]]:
        """Run a SELECT sql query on the Dremio cluster and return the results.
        Ensure that SQL keywords like 'day', 'month', 'count', 'table' etc are enclosed in double quotes
        You are premitted to run only SELECT queries. No DML statements are allowed.

        Args:
            s: sql query
        """
        RunSqlQuery.ensure_query_allowed(s)
        try:
            s = f"/* dremioai: submitter={self.__class__.__name__} */\n{s}"
            df = await sql.run_query(query=s, use_df=True)
            return {"result": df.to_dict(orient="records")}
        except RuntimeError as e:
            return {
                "error": str(e),
                "message": "The query failed. Please check the syntax and try again",
            }



class CreateSemanticModel(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    @staticmethod
    def ensure_no_dml(s: str):
        """
        Allow DDL (CREATE/ALTER/DROP, etc.) but disallow DML unless explicitly enabled.
        DML blocked: INSERT, UPDATE, DELETE, TRUNCATE, MERGE, COPY INTO.
        """
        if settings.instance().dremio.allow_dml:
            return
        if re.search(r"\b(insert|update|delete|truncate|merge|copy\s+into)\b", s, re.IGNORECASE):
            raise ValueError(
                "The query contains a DML statement. DML (INSERT/UPDATE/DELETE/TRUNCATE/MERGE/COPY INTO) is not allowed."
            )

    @secured
    @with_metrics
    async def invoke(self, s: str) -> Dict[str, Union[List[Dict[Any, Any]] | str]]:
        """
        Create or manage a "de-facto" semantic model using Dremio UDTFs. Executes SQL (including DDL).

        Authoring guidance (Minimal Semantic Layer via UDTFs):
        - Expose each model as a single table function (UDTF) that joins facts→dims, aggregates ONCE
          at the chosen grain, and returns additive components (e.g., *_sum, *_cnt) plus convenience
          derived metrics.
        - Define boolean dim_* parameters to control the grain (which dimensions to group by).
        - Return both components and friendly derived metrics; clients may recompute derived metrics when
          rolling up further.
        - Filters inside the UDTF are the only way to filter pre-aggregation. Filters applied outside (in the
          caller's WHERE) run after the UDTF has aggregated and can only reference dimension columns that are
          part of the grouping (dim_* = TRUE). Filtering on a dimension not in the grouping yields incorrect
          results because that column is emitted as a NULL constant in the current implementation.

        Important: Use RETURN to provide the SELECT body for table functions (not AS).

        Example (Yellow Taxi UDTF creation; correct RETURN syntax):
          CREATE OR REPLACE FUNCTION semantic_layer.yellow_taxi_eval(
            dim_pickup_zone BOOLEAN,
            dim_dropoff_zone BOOLEAN,
            dim_payment_type BOOLEAN,
            dim_vendor BOOLEAN,
            dim_day BOOLEAN,
            start_ts TIMESTAMP,
            end_ts TIMESTAMP,
            pickup_filter VARCHAR,
            dropoff_filter VARCHAR
          )
          RETURNS TABLE(
            pickup_zone VARCHAR,
            dropoff_zone VARCHAR,
            payment_type VARCHAR,
            vendor VARCHAR,
            day DATE,
            total_amount_sum DOUBLE,
            total_amount_cnt INTEGER,
            trips_cnt INTEGER,
            avg_total_amount DOUBLE
          )
          RETURN
          SELECT
            CASE WHEN dim_pickup_zone THEN pickup_zone ELSE NULL END AS pickup_zone,
            CASE WHEN dim_dropoff_zone THEN dropoff_zone ELSE NULL END AS dropoff_zone,
            CASE WHEN dim_payment_type THEN payment_type ELSE NULL END AS payment_type,
            CASE WHEN dim_vendor THEN vendor_id ELSE NULL END AS vendor,
            CASE WHEN dim_day THEN CAST(pickup_datetime AS DATE) ELSE NULL END AS day,
            SUM(total_amount) AS total_amount_sum,
            COUNT(total_amount) AS total_amount_cnt,
            COUNT(*) AS trips_cnt,
            SUM(total_amount) * 1.0 / NULLIF(COUNT(total_amount), 0) AS avg_total_amount
          FROM samples.datalake.yellow_taxi_trips
          WHERE
            (start_ts IS NULL OR pickup_datetime >= start_ts) AND
            (end_ts IS NULL OR pickup_datetime < end_ts) AND
            (pickup_filter IS NULL OR pickup_zone = pickup_filter) AND
            (dropoff_filter IS NULL OR dropoff_zone = dropoff_filter)
          GROUP BY
            CASE WHEN dim_pickup_zone THEN pickup_zone ELSE NULL END,
            CASE WHEN dim_dropoff_zone THEN dropoff_zone ELSE NULL END,
            CASE WHEN dim_payment_type THEN payment_type ELSE NULL END,
            CASE WHEN dim_vendor THEN vendor_id ELSE NULL END,
            CASE WHEN dim_day THEN CAST(pickup_datetime AS DATE) ELSE NULL END;

        You can use any DDL you need (CREATE/ALTER/DROP FUNCTION ...). DML remains restricted unless enabled.

        Args:
            s: SQL DDL/utility statements to create or modify a UDTF-based semantic model.
        """
        CreateSemanticModel.ensure_no_dml(s)
        try:
            s = f"/* dremioai: submitter={self.__class__.__name__} */\n{s}"
            df = await sql.run_query(query=s, use_df=True)
            return {"result": df.to_dict(orient="records")}
        except RuntimeError as e:
            return {"error": str(e), "message": "The statement failed. Please check the syntax and try again"}


class QuerySemanticModel(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    @staticmethod
    def ensure_no_dml(s: str):
        if settings.instance().dremio.allow_dml:
            return
        if re.search(r"\b(insert|update|delete|truncate|merge|copy\s+into)\b", s, re.IGNORECASE):
            raise ValueError("The query contains a DML statement. DML is not allowed.")

    @secured
    @with_metrics
    async def invoke(self, s: str) -> Dict[str, Union[List[Dict[Any, Any]] | str]]:
        """
        Query a UDTF-based semantic model. Executes SQL (including DDL), returning results.

        How to query UDTFs (few-shot guidance):
        - Choose the grain via boolean dim_* parameters. The UDTF aggregates ONCE at that grain and returns
          additive components (e.g., *_sum, *_cnt) along with convenience derived metrics.
        - If you further roll up outside the UDTF (e.g., to month), recompute averages from components:
          SUM(x_sum) * 1.0 / NULLIF(SUM(x_cnt), 0).
        - Use named-argument invocation syntax: function_name(param => value, ...). Every parameter must be
          supplied, even when NULL. This avoids ordering mistakes and makes grain booleans explicit.
        - Filters applied outside the UDTF (in the caller's WHERE) run after aggregation and can only reference
          dimension columns that are part of the grouping (dim_* = TRUE). Filtering on a dimension not included
          in the grouping yields incorrect results because that column is emitted as a NULL constant. To filter
          pre-aggregation (fact-level predicates), push the filters inside the UDTF.
        - For % of total and parent/overall comparisons, use window functions with smaller partitions.

        Example (Yellow Taxi; using named-argument syntax, every parameter required even if NULL):
          SELECT pickup_zone, total_amount_sum AS total_revenue
          FROM TABLE(semantic_layer.yellow_taxi_eval(
                dim_pickup_zone => FALSE,
                dim_dropoff_zone => FALSE,

                dim_payment_type => FALSE,
                dim_vendor => FALSE,
                dim_day => TRUE,
                start_ts => TIMESTAMP '2023-07-01',
                end_ts => TIMESTAMP '2023-08-01',
                pickup_filter => NULL,
                dropoff_filter => 'Airports'
          ))
          WHERE pickup_zone IS NOT NULL
          ORDER BY total_revenue DESC
          FETCH FIRST 20 ROWS ONLY;

        Additional examples:
          -- Correct: filtering outside on a grouped dimension (pickup_zone included in grain)
          SELECT pickup_zone, total_amount_sum AS total_revenue
          FROM TABLE(semantic_layer.yellow_taxi_eval(
                dim_pickup_zone => TRUE,
                dim_dropoff_zone => FALSE,
                dim_payment_type => FALSE,
                dim_vendor => FALSE,
                dim_day => TRUE,
                start_ts => TIMESTAMP '2023-07-01',
                end_ts => TIMESTAMP '2023-08-01',
                pickup_filter => NULL,
                dropoff_filter => NULL
          ))
          WHERE pickup_zone = 'Airports'
          ORDER BY total_revenue DESC
          FETCH FIRST 20 ROWS ONLY;

          -- WARNING: Wrong results when filtering on a non-grouped dimension
          -- Here dropoff_zone is emitted as NULL (dim_dropoff_zone = FALSE), so this filter removes all rows
          SELECT dropoff_zone, total_amount_sum AS total_revenue
          FROM TABLE(semantic_layer.yellow_taxi_eval(
                dim_pickup_zone => TRUE,
                dim_dropoff_zone => FALSE,
                dim_payment_type => FALSE,
                dim_vendor => FALSE,
                dim_day => TRUE,
                start_ts => TIMESTAMP '2023-07-01',
                end_ts => TIMESTAMP '2023-08-01',
                pickup_filter => NULL,
                dropoff_filter => NULL
          ))
          WHERE dropoff_zone = 'Airports';

          -- Instead, push the filter inside the UDTF for pre-aggregation filtering without grouping by dropoff_zone
          SELECT pickup_zone, total_amount_sum AS total_revenue
          FROM TABLE(semantic_layer.yellow_taxi_eval(
                dim_pickup_zone => TRUE,
                dim_dropoff_zone => FALSE,
                dim_payment_type => FALSE,
                dim_vendor => FALSE,
                dim_day => TRUE,
                start_ts => TIMESTAMP '2023-07-01',
                end_ts => TIMESTAMP '2023-08-01',
                pickup_filter => NULL,
                dropoff_filter => 'Airports'
          ));

        """

        QuerySemanticModel.ensure_no_dml(s)
        try:
            s = f"/* dremioai: submitter={self.__class__.__name__} */\n{s}"
            df = await sql.run_query(query=s, use_df=True)
            return {"result": df.to_dict(orient="records")}
        except RuntimeError as e:
            return {"error": str(e), "message": "The query failed. Please check the syntax and try again"}


class ListFunctions(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    @secured
    @with_metrics
    async def invoke(self, schema: Optional[str] = None) -> Dict[str, Union[List[Dict[Any, Any]] | str]]:
        """
        List user-defined functions.

        Strategy:
        1) Prefer querying sys.user_defined_functions for reliable results across engines/versions
           (optionally filter by schema prefix).
        2) Fallback to SHOW FUNCTIONS with context if sys.* returns empty or is unavailable.

        - To list functions in a specific namespace, provide schema (e.g., "semantic_layer" or "source.space").
          For sys.*, we filter by name prefix. For SHOW, we set SQL context.

        Args:
            schema: Optional namespace to use to filter or set context.
        """
        try:
            # First try sys.user_defined_functions for consistent listing
            base_q = (
                "/* dremioai: submitter=ListFunctions */\n"
                "SELECT name, argList, returnType, createdAt, modifiedAt, owner\n"
                "FROM sys.user_defined_functions"
            )
            q = base_q
            # Add a cautious prefix filter if schema provided (simple LIKE, avoid injection)
            if schema and re.fullmatch(r"[A-Za-z0-9_ .@\-]+", schema):
                # Support both unquoted and quoted schema prefixes in the 'name' column
                like_unquoted = schema + ".%"
                like_quoted = f'"{schema}".%'
                q = (
                    base_q
                    + "\nWHERE name LIKE '" + like_unquoted.replace("'", "''") + "' OR name LIKE '"
                    + like_quoted.replace("'", "''") + "'"
                )
            df = await sql.run_query(query=q, use_df=True)
            if df is not None and not df.empty:
                return {"result": df.to_dict(orient="records")}

            # Fallback to SHOW FUNCTIONS with context
            q2 = "/* dremioai: submitter=ListFunctions */\nSHOW FUNCTIONS"
            if schema:
                ctx = [p for p in schema.split(".") if p]
                query_obj = sql.Query(sql=q2, context=ctx)
                df2 = await sql.run_query(query=query_obj, use_df=True)
            else:
                df2 = await sql.run_query(query=q2, use_df=True)
            return {"result": [] if df2 is None else df2.to_dict(orient="records")}
        except RuntimeError as e:
            return {"error": str(e), "message": "Listing functions failed. Please check the syntax and try again"}


class DescribeFunction(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    @secured
    @with_metrics
    async def invoke(self, function_name: str, schema: Optional[str] = None) -> Dict[str, Union[List[Dict[Any, Any]] | str]]:
        """
        Describe a function.

        Strategy:
        1) Prefer sys.user_defined_functions for reliable metadata (args, returnType, owner, timestamps, sql).
        2) Fallback to DESC FUNCTION for human-readable schema if available.

        Args:
            function_name: The function's name (qualified or unqualified).
            schema: Optional schema/space to qualify the function if unqualified.
        """
        try:
            # Build candidate names
            fn = function_name.strip()
            if not fn:
                return {"error": "Empty function name", "message": "Provide a non-empty function name"}
            candidates = []
            if "." in fn or fn.startswith('"'):
                candidates = [fn]
            elif schema:
                candidates = [f"{schema}.{fn}", f'"{schema}".{fn}']
            else:
                candidates = [fn]

            # Try sys.user_defined_functions first
            names_list = ",".join(["'" + n.replace("'", "''") + "'" for n in candidates])
            base_q = (
                "/* dremioai: submitter=DescribeFunction */\n"
                "SELECT name, argList, returnType, createdAt, modifiedAt, owner, sql\n"
                "FROM sys.user_defined_functions\n"
                f"WHERE name IN ({names_list})"
            )
            df = await sql.run_query(query=base_q, use_df=True)

            if (df is None or df.empty) and ("." not in fn and not schema):
                # Attempt suffix match if only bare name was provided
                like_suffix = f"%.{fn}"
                like_suffix_q = (
                    "/* dremioai: submitter=DescribeFunction */\n"
                    "SELECT name, argList, returnType, createdAt, modifiedAt, owner, sql\n"
                    "FROM sys.user_defined_functions\n"
                    f"WHERE name LIKE '{like_suffix.replace("'", "''")}'"
                )
                df = await sql.run_query(query=like_suffix_q, use_df=True)

            if df is not None and not df.empty:
                return {"result": df.to_dict(orient="records")}

            # Fallback to DESC FUNCTION for human-readable details
            fq_name = candidates[0]
            q = f"/* dremioai: submitter=DescribeFunction */\nDESC FUNCTION {fq_name}"
            df2 = await sql.run_query(query=q, use_df=True)
            return {"result": df2.to_dict(orient="records")}
        except RuntimeError as e:
            return {"error": str(e), "message": "Describe function failed. Please check the function name and try again"}


class BuildUsageReport(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF]]
    project_id_required: ClassVar[Annotated[bool, True]]

    @secured
    @with_metrics
    async def invoke(
        self, by: Optional[Literal["PROJECT", "ENGINE"]] = "ENGINE"
    ) -> Dict[str, Any]:
        """Build a usage report for the project grouped by engines for the past 7 days

        Hint: This is useful to plot a visualization

        Args:
            by: grouping the usage by 'PROJECT' or 'ENGINE'
        """
        _, projects_usage, engines_usage = await usage.get_consolidated_usage()
        if by == "PROJECT":
            return projects_usage.to_dict(orient="records")
        return {"results": engines_usage.to_dict(orient="records")}


class Resource(Tools):
    @property
    def resource_path(self):
        raise NotImplementedError("Subclasses should implement this method")


class GetNameOfJobsRecentTable(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF]]

    async def invoke(self) -> Dict[str, str]:
        """Gets the schema full name of the table that stores the jobs information"""
        return {"name": "sys.project.jobs_recent"}


class Hints(Resource):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF]]

    @property
    def resource_path(self):
        return "dremio://hints"

    async def invoke(self) -> Dict[str, str]:
        """Dremio cluster has few key diminsions that can be used to analyze and optimize the cluster.
        Looking at the number of jobs and its statistics and failure rates, and overall system usage
        """
        return self.invoke.__doc__


class GetUsefulSystemTableNames(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    async def invoke(self) -> Dict[str, str]:
        """Gets the names of system tables in the dremio cluster, useful for various analysis.
        Use Get Schema of Table tool to get the schema of the table"""
        return {
            f'information_schema."tables"': (
                "Information about tables in this cluster."
                "Be sure to filter out SYSTEM_TABLE for looking at user tables."
                "You must encapsulate TABLES in double quotes."
            ),
        }


class GetSchemaOfTable(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    @secured
    @with_metrics
    async def invoke(self, table_name: Union[str | List[str]]) -> Dict[str, Any]:
        """Gets the schema of the given table.

        Args:
            table_name: string with the name of the table, including the schema. Or list of paths that make up the table

        Returns:
            A dictionary with information about the table. The field "fields" is a list of dictionaries
            that give column names and types. Optionally :"text" field and "tag" filed can provide more
            information about the table
        """
        if isinstance(table_name, list):
            paths = table_name
        else:
            paths = list(reader(StringIO(table_name), delimiter="."))
        result = await get_schema(paths[0], include_tags=True)
        if result and "sql" in result:
            del result["sql"]
        return result


class GetTableOrViewLineage(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    @secured
    @with_metrics
    async def invoke(self, table_name: Union[str, List[str]]) -> Dict[str, Any]:
        """Finds the lineage of a table or view in the Dremio cluster

        Args:
            table_name: name of the table or view, including the schema. Be sure to quote the table name if it contains special characters

        Returns:
            A json representation with the lineage of the table or view.
        """
        return await get_lineage(table_name)


class SearchTableAndViews(Tools):
    For: ClassVar[
        Annotated[
            ToolType,
            ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS | ToolType.EXPERIMENTAL,
        ]
    ]

    @secured
    @with_metrics
    async def invoke(self, query: str) -> Dict[str, Any]:
        """Runs a semantic search on the Dremio cluster to find tables and views that match the query.

        Args:
            query: The query to run

        Returns:
            A dict with "results" key that is a list of objects that describe the found tables and views.
            Each object has "name", "type" (TABLE or VIEW), "tags", "description" keys, along with "schema"
            key that lists the entire schema of the table or view. You can rely on this schema and avoid
            calling GetSchemaOfTable tool.
        """
        res = await run_in_parallel(
            [
                search.get_search_results(
                    search.Search(query=query, filter=category), use_df=True
                )
                for category in (search.Category.TABLE, search.Category.VIEW)
            ]
        )
        res = pd.concat(res)
        return {"results": res.to_dict(orient="records")}


def _subclasses(cls):
    for sub in cls.__subclasses__():
        yield from _subclasses(sub)
        yield sub


def get_tools(For: ToolType = None) -> List[Tools]:
    return [
        sc
        for sc in _subclasses(Tools)
        if sc is not Resource
        and not issubclass(sc, Resource)
        and (For is None or is_tool_for(sc, For))
    ]


def get_resources(For: ToolType = None):
    return [
        sc
        for sc in _subclasses(Resource)
        if sc is not Resource and (For is None or is_tool_for(sc, For))
    ]


def system_prompt():
    For = settings.instance().tools.server_mode
    get_tools_prompt = lambda t: "\n\t".join(t.invoke.__doc__.splitlines())
    all_tools = "\n".join(
        f"{t.__name__}: {get_tools_prompt(t)}"
        for t in (get_tools(For) + get_resources(For))
    )

    return f"""
    You are helpful AI bot with access to several tools for analyzing Dremio cluster, data, tables and jobs.
    Note:
    - In general prefer to illustrate results using interactive graphical plots
    - Use UNNEST instead of FLATTEN for arrays like queriedDatasets
    - Use ARRAY_TO_STRING([array], ',') to convert arrays to strings
    - Make sure to ensure reserved words like count, etc are enclosed in double quotes. You must not quote reserved words if they are input to a function like EXTRACT.
    - Components in paths to views and tables must be double-quoted.
    - You must distinguish between user requests that intend to get a result of a SQL query or to generate SQL. The result of the former is the SQL query's result, the result of the latter is a SQL query.
    - You must use correct SQL syntax, you may use "EXPLAIN" to validate SQL or run it with LIMIT 1 to validate the syntax.
    - You must use the GetDescriptionOfTableOrSchema tool to get the descriptions of multiple tables and schemas before deciding the relevance.
    - You must consider views/tables in all search results not just top 1 or 2. The search is not perfect.
    - Consider sampling rows from multiple tables/views to understand what's in the data before deciding what table to use.
    - If the user prompt is in non English language, you must first translate it to English before attempting to search. Respond in the language of the user's prompt.
    - You must check your answer before finalizing the Result.
    - You must use various SQL select statements to calculate statistics and distribution of columns from the table;
    - You must use TO_DATE instead of DATE to convert to date type
    - To create INTERVAL use CAST(1 as INTERVAL DAY); instead of DAY, HOUR, MONTH, MIN can be used as well
    """


class GetRelevantMetrics(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_PROMETHEUS]]

    async def invoke(self) -> Dict[str, Any]:
        """
        Get the names and descriptions of the relevant prometheus metrics for the Dremio cluster.
        A metric that shares the same value for label 'daas_dremio_com_coordinator_project_id'
        belongs to the same project

        Returns: A dictionary with
            - key: name of the metric
            - value: description of the metric
        """
        return {
            "jobs_total": "Total number of jobs executed in the Dremio cluster",
            "jobs_failed_total": "Total number of failed jobs executed in the Dremio cluster",
            "jobs_command_pool_queue_size": "Total number of jobs queued before planning",
            "jvm_gc_pause_seconds": "Indicates how long the JVM was paused for garbage collection, and also is a rubric to know if the system is in use",
            "memory_heap_usage": "Indicates the amount of memory used by the JVM",
            "memory_heap_committed": "Indicates the amount of memory committed by the JVM",
            "dremio_engine_executors": "Number of executors running in the Dremio engine. It correlates to dremio_engine_replica_running using engine_id label",
            "dremio_engine_replica_running": "Number of running replicas in the Dremio engine. It correlates to dremio_engine_executors using engine_id label",
        }


class GetMetricSchema(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_PROMETHEUS]]

    async def invoke(self, metric: str) -> Dict[str, Any]:
        """
        Given the name of the metric, this will return all the labels you can expect to see
        for that metric.

        Args:
          metric: The name of the metric

        Returns: A dictionary with
            - key: name of the label
            - value: a sample value of the label
        """
        return await vm.get_metrics_schema(metric)


class RunPromQL(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_PROMETHEUS]]

    async def invoke(self, promql_query: str) -> Dict[str, Any]:
        """
        Runs a prometheus query, over the last 7 days and returns the results

        Args:
          promql_query: The PromQL query to run
        """
        df = await vm.get_promql_result(
            promql_query, start="-7d", step="1h", use_df=True
        )
        return df.to_dict(orient="records")


class GetDescriptionOfTableOrSchema(Tools):
    For: ClassVar[Annotated[ToolType, ToolType.FOR_SELF | ToolType.FOR_DATA_PATTERNS]]

    async def invoke(self, name: Union[List[str], str]) -> Dict[str, Any]:
        """
        Given one or more table names or schema names, this will return the description of the table or schema, if any exists
        as well as the description of any parent schemas

        Args:
          name: The name of the table or schema or a list of names of tables or schemas

        Returns: A dictionary with
            - key: a part of the table or schema name's heirarchy
            - value: a dictionary with the description and tags
        """
        if isinstance(name, str):
            name = [name]
        return await get_descriptions(name)
