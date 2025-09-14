"""
Semantic layer (BSL) integration for Dremio MCP.

This package can register optional MCP tools backed by the Boring Semantic Layer
when enabled via config. Imports are lazy and the feature is fully optional.
"""

from .autoload import maybe_register_semantic  # noqa: F401

