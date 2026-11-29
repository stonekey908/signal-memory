"""Start the signal-memory MCP server for the Claude Code plugin.

Run by the plugin as ``python3 <plugin root>/plugin/launch.py``. It installs nothing, downloads
nothing and starts no package manager. The memory server is standard-library Python, so this file
only has to:

  1. Check the Python is new enough (3.10+), and say so on stderr if it is not.
  2. Pick where memory lives: the user's PROJECT folder (``<project>/.signal_engine/memory.json``),
     never the plugin's own folder, falling back to the plugin's data folder.
  3. Decide the search mode. Full search is a manual opt-in (the ``full_search`` option, default
     off). It is used only if ``sentence_transformers`` is already importable by this Python;
     otherwise memory runs on keyword search and the reason goes to stderr. The server is started
     with ``HF_HUB_OFFLINE=1``, so the plugin never downloads the search model: the user fetches it
     once by hand (see the README).
  4. Replace itself with the server (``python -m signal_engine.dumb_mcp_server`` from the shipped
     ``src``), handing it an ALLOW-LIST of environment variables (paths, locale, model cache, the
     plugin's own settings), never the whole environment.

Nothing here writes to stdout: stdout is the MCP channel.
"""
import importlib.util
import os
import sys

MIN_PYTHON = (3, 10)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CLAUDE_PLUGIN_ROOT") or os.path.dirname(HERE)
DATA = os.environ.get("CLAUDE_PLUGIN_DATA") or os.path.join(os.path.expanduser("~"), ".signal_engine", "plugin")


def _say(msg):
    sys.stderr.write(f"signal-memory: {msg}\n")
    sys.stderr.flush()


# Variables the server may see. An ALLOW-LIST, never the whole environment: API keys and tokens set
# in the user's shell must not reach it. Paths and locale are enough for Python; HF_HOME and the
# XDG cache tell the optional search library where the user already saved the model.
_PASS_THROUGH = (
    "PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    # Windows
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "PATHEXT", "APPDATA", "LOCALAPPDATA", "USERPROFILE",
    "HOMEDRIVE", "HOMEPATH",
    # where a manually downloaded search model is cached (read only: the server runs offline)
    "HF_HOME", "HF_HUB_CACHE", "SENTENCE_TRANSFORMERS_HOME", "XDG_CACHE_HOME",
    # the plugin's own and the memory server's settings (set by Claude Code, or by the user)
    "CLAUDE_PLUGIN_ROOT", "CLAUDE_PLUGIN_DATA", "CLAUDE_PROJECT_DIR", "SIGNAL_MEMORY_FULL_SEARCH",
    "SIGNAL_MEMORY_PATH", "SIGNAL_MEMORY_SCOPE", "SIGNAL_MEMORY_LOCK", "SIGNAL_MEMORY_AUTONOMY",
    "SIGNAL_MEMORY_MANUAL", "SIGNAL_EMBED_MODEL", "SIGNAL_DUMB_WIKI",
)


def _child_env(**extra):
    env = {k: os.environ[k] for k in _PASS_THROUGH if k in os.environ}
    # The plugin never downloads the model: with these set, a missing model fails fast and the
    # server falls back to keyword search (and says so) instead of fetching it.
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.update(extra)
    return env


def _wants_full_search():
    """The plugin's ``full_search`` option: a manual opt-in, off unless set to true."""
    val = (os.environ.get("SIGNAL_MEMORY_FULL_SEARCH") or "").strip().lower()
    return val in ("true", "1", "yes", "on")


def _search_library_present():
    """True when ``sentence_transformers`` can be imported by this Python. Checked without
    importing it (that takes seconds); the server loads it on first use."""
    try:
        return importlib.util.find_spec("sentence_transformers") is not None
    except (ImportError, ValueError):
        return False


def _embed_mode():
    """``local`` (search by meaning) only when asked for AND already installed; else ``none``."""
    if not _wants_full_search():
        return "none"
    if not _search_library_present():
        _say(f"full search is on, but sentence-transformers is not installed for {sys.executable}; "
             "using keyword search. See the README to enable full search.")
        return "none"
    return "local"


def _project_dir():
    """Where memory lives. A plugin's server is not guaranteed to start in the user's project, so
    prefer what the host says the project is, then the working folder unless it is the plugin's own
    folder (memory there would be lost on every plugin update)."""
    for candidate in (os.environ.get("CLAUDE_PROJECT_DIR"), os.getcwd()):
        if candidate and os.path.isdir(candidate):
            real = os.path.realpath(candidate)
            root = os.path.realpath(ROOT)
            if real != root and not real.startswith(root.rstrip(os.sep) + os.sep):
                return real
    return None


def main():
    if sys.version_info < MIN_PYTHON:
        _say(f"needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer, but python3 on PATH is "
             f"{sys.version.split()[0]} ({sys.executable}). Install a newer Python and restart Claude Code.")
        return 1

    env = _child_env(SIGNAL_DUMB_EMBED=_embed_mode(),
                     PYTHONPATH=os.path.join(ROOT, "src"))        # the server runs from source
    project = _project_dir()
    if project is None and not env.get("SIGNAL_MEMORY_PATH") and not env.get("SIGNAL_MEMORY_SCOPE"):
        os.makedirs(DATA, exist_ok=True)
        env["SIGNAL_MEMORY_PATH"] = os.path.join(DATA, "memory.json")    # never inside the plugin
    argv = [sys.executable, "-m", "signal_engine.dumb_mcp_server"]
    if os.name == "posix":
        if project:
            os.chdir(project)
        os.execve(sys.executable, argv, env)
    import subprocess
    return subprocess.call(argv, env=env, cwd=project)


if __name__ == "__main__":
    sys.exit(main())
