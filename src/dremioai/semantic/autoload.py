from __future__ import annotations
import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

_log = logging.getLogger("dremioai.semantic")


def _load_yaml_cfg(default_path: Path) -> Dict[str, Any]:
    """Load ~/.config/dremioai/config.yaml (or the path given by DREMIOAI_CONFIG)."""
    try:
        # Prefer our existing settings system when available to avoid duplicating logic
        from dremioai.config import settings as dset
        s = dset.instance()
        if s is not None and (s.dremio or s.tools):
            # Settings already configured by the server path; mirror the minimal
            # structure we expect below
            out: Dict[str, Any] = {}
            if s.dremio is not None:
                out["dremio"] = s.dremio.model_dump(exclude_none=True, by_alias=True)
            if getattr(s, "semantic_layer", None) is not None:
                out["semantic_layer"] = s.semantic_layer.model_dump(exclude_none=True, by_alias=True)
            return out
    except Exception:  # pragma: no cover
        pass

    cfg_env = os.getenv("DREMIOAI_CONFIG")
    cfg_path = Path(os.path.expanduser(cfg_env)) if cfg_env else default_path
    if not cfg_path.exists():
        return {}
    try:
        import yaml  # type: ignore
    except Exception:  # pragma: no cover
        _log.warning("PyYAML not installed; semantic_layer disabled")
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _flight_cfg_from(dremio_cfg: Dict[str, Any], sem_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Derive Flight SQL connection args for Cloud or Software.

    Rules:
    - Prefer PAT (token) over username/password when both are configured (auth precedence only)
    - Do NOT assume PAT implies Cloud; both Cloud and Software can use PAT
    - Host/port resolution order:
      1) semantic_layer.flight.{host,port} if provided
      2) If dremio.uri indicates Cloud, default host=data.dremio.cloud, port=443
      3) Otherwise, derive host from dremio.uri hostname (if any), default port=32010
      4) Fallback to localhost:32010
    """
    raw_uri = (dremio_cfg.get("uri") or "").strip()
    uri_l = raw_uri.lower()
    is_cloud_uri = "dremio.cloud" in uri_l or "/api.dremio.cloud" in uri_l
    token = dremio_cfg.get("pat")
    user = dremio_cfg.get("user")
    password = dremio_cfg.get("password")

    # 1) Explicit overrides
    flight_over = sem_cfg.get("flight", {}) or {}
    host = flight_over.get("host")
    port = flight_over.get("port")

    if not host:
        if is_cloud_uri:
            # 2) Cloud defaults from URI
            host = "data.dremio.cloud"
            port = 443
        else:
            # 3) Derive host from URI for Software, default port 32010
            host = "localhost"
            try:
                from urllib.parse import urlparse
                parsed = urlparse(raw_uri)
                if parsed.hostname:
                    host = parsed.hostname
            except Exception:
                pass
            port = 32010

    # Normalize port
    port = int(port or (443 if is_cloud_uri else 32010))

    return dict(host=host, port=port, token=token, user=user, password=password)


def _load_semantic_models(cfg: Dict[str, Any]):
    from .loader import load_models

    sem_cfg = cfg.get("semantic_layer") or {}
    dremio_cfg = cfg.get("dremio") or {}
    models_dir = sem_cfg.get("models_dir", "~/.config/dremioai/models")
    reflect_schema = bool(sem_cfg.get("reflect_schema", True))
    flight_kwargs = _flight_cfg_from(dremio_cfg, sem_cfg)
    auth = (
        "token"
        if flight_kwargs.get("token")
        else ("userpwd" if flight_kwargs.get("user") and flight_kwargs.get("password") else "none")
    )
    _log.info(
        "semantic: models_dir=%s reflect_schema=%s flight.host=%s flight.port=%s auth=%s",
        models_dir,
        reflect_schema,
        flight_kwargs.get("host"),
        flight_kwargs.get("port"),
        auth,
    )
    return load_models(models_dir=models_dir, reflect_schema=reflect_schema, flight_kwargs=flight_kwargs), flight_kwargs


def _register_tools(server, models, flight_cfg):
    from .tools import register_semantic_tools

    register_semantic_tools(server, models, flight_cfg)


def _load_cfg_anyhow() -> Dict[str, Any]:
    # Default path used in README/config commands
    default_cfg = Path(os.path.expanduser("~/.config/dremioai/config.yaml"))
    cfg = _load_yaml_cfg(default_cfg)
    # also allow JSON via env if embedding server
    if not cfg:
        env_json = os.getenv("DREMIOAI_CONFIG_JSON")
        if env_json:
            try:
                cfg = json.loads(env_json)
            except Exception:
                pass
    return cfg or {}


def maybe_register_semantic(server) -> Tuple[bool, int]:
    """
    If config enables the semantic layer, load models and register MCP tools on the
    provided FastMCP server instance.

    Returns (enabled, num_models)
    """
    cfg = _load_cfg_anyhow()
    sem_cfg = (cfg.get("semantic_layer") or {})
    dremio_cfg = (cfg.get("dremio") or {})
    if not sem_cfg or not sem_cfg.get("enabled"):
        _log.info("semantic: disabled or missing in config; skipping registration")
        return False, 0

    # Compute flight cfg once for reuse in fallbacks
    flight_cfg = _flight_cfg_from(dremio_cfg, sem_cfg)

    # First attempt: respect configured reflect_schema
    _log.info("semantic: attempting to load models and register tools")
    try:
        models, _ = _load_semantic_models(cfg)
    except Exception as e:
        _log.exception("semantic: model load failed (no degraded fallback): %s", e)
        return False, 0

    _log.info("semantic: loaded %d models; registering tools", len(models))
    try:
        _register_tools(server, models, flight_cfg)
        _log.info("semantic: registration complete")
        return True, len(models)
    except Exception as e:
        _log.exception("semantic: failed during tool registration: %s", e)
        return False, 0

