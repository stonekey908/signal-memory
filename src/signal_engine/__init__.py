"""Signal Engine — agent-level automated long-term memory engine.

Public entrypoints:
  - ``Memory`` — embed the local-first memory directly in a Python app/agent (no MCP host).
  - the memory server (``python -m signal_engine.dumb_mcp_server``) — drive it from any MCP host
    on your own model.

See the README.
"""

__version__ = "0.2.1"      # the release; a test keeps it equal to the published pyproject.toml


def __getattr__(name):
    # Lazy so ``import signal_engine`` stays cheap and dependency-light; ``Memory`` pulls the
    # engine (and, if used, the local embedder) only when actually referenced.
    if name == "Memory":
        from signal_engine.memory_api import Memory
        return Memory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Memory", "__version__"]
