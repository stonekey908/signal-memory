# Signal Memory

Long-term memory for Claude Code that runs entirely on your machine.

Claude forgets everything between sessions. Signal Memory gives it a memory it manages itself: as you
work, it saves the things worth keeping (decisions and why they were made, commands, gotchas, your
preferences) as small cards, and recalls them the next time they matter. No account and no API key.
The plugin itself sends nothing anywhere: a recalled card goes to your Claude session, like any file
Claude reads.

## What you get

- **Recall that finds what a question is about.** Cards are ranked by meaning, words and names, and a
  search that finds nothing says so instead of guessing.
- **Standing rules.** Important cards can be pinned so they always apply, and they are named in the
  first memory reply of each session.
- **Facts that know how they are known.** Each card records whether it was seen, told or assumed, and
  whether it can change. Recall flags the ones to re-check before relying on them.
- **A lifecycle that never deletes.** When memory fills up, older cards are folded into summaries and
  archived. They stay searchable.
- **Memory per project.** Each project gets its own memory, stored in that project's folder.
- **Works with any model your Claude Code uses.** Your agent does the thinking; memory just stores and
  ranks, so there is no extra model cost.

## Requirements

- Claude Code (terminal, or the Code tab in the Claude desktop app).
- **Python 3.10 or newer, available as `python3` on your PATH.** The memory server is plain Python with
  no other packages, so nothing else is needed. If `python3` is older, the server stops at start and
  says so.
- macOS or Linux. Windows is not supported yet: it has not been tested, and both the start command
  (`python3`) and the way the launcher hands over to the server are written for macOS and Linux.

## What the plugin runs

One thing: `python3 plugin/launch.py`, from the plugin's own folder. That file picks your project
folder, then starts the memory server (`src/signal_engine`, shipped as readable source) with the same
Python. The plugin **installs nothing, downloads nothing and sends nothing**: no package manager, no
background job, no network access. The server is given a short, fixed list of settings from your
environment (paths, locale, model cache location, the plugin's own options), never your API keys or
tokens.

## Install

```text
/plugin marketplace add stonekey908/signal-memory
/plugin install signal-memory@signal-engine
```

Then restart Claude Code.

## The first session

1. **Memory starts straight away** with keyword search (words and names).
2. **Your agent sets itself up.** On a new project it chooses a sensible setup, tells you what it chose,
   and starts saving.

## Full search (optional, manual)

Full search also ranks cards by meaning, using a small model that runs on your computer. It is **off
by default**, and the plugin never installs or downloads it for you. To turn it on:

1. Install the library for the same `python3` the plugin uses. With its dependencies it is about
   800 to 900 MB on a Mac, and several GB on Linux, where the standard install brings GPU libraries:

   ```bash
   python3 -m pip install --user sentence-transformers
   ```

   If your Python refuses with "externally-managed-environment" (Homebrew and some Linux Pythons do),
   install it into whatever Python you manage packages for, and make sure that Python is the
   `python3` Claude Code finds on its PATH.

2. Save the model (`all-MiniLM-L6-v2`, about 90 MB) once. This is the only step that uses the
   internet:

   ```bash
   python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
   ```

3. Turn **Full search** on in the plugin's settings (`/plugin`, then configure Signal Memory) and
   start a new session.

The server runs with the model libraries set to offline, so it only uses a model already saved on
your computer. If full search is on but the library is missing, memory uses keyword search and says
why in the server's log; if the model is missing, recall reports `embedder_error` and keeps working on
keywords. Search results always say which ran (`ranked: "hybrid"` or `"keyword"`).

## Tested

Signal Memory is developed with an automated test suite of over 600 tests. The tests are kept with
the development code, not in this repository. Each release is also run end to end, including a clean
install from this repository.

## Where your memory lives

| What | Where |
|---|---|
| Each project's memory | `<your project>/.signal_engine/memory.json` |
| Its settings | `<your project>/.signal_engine/memory.json.config.json` |
| Memory when no project folder is known | Claude Code's plugin data folder for Signal Memory |

Add `.signal_engine/` to your project's `.gitignore` unless you want memory committed with the code.
Memory is plain JSON: you can read it, back it up or delete it like any other file.

## Asking for things

You can talk to your agent about its memory in plain words:

- "Remember that we deploy with `make release`."
- "What do you remember about the billing work?"
- "Pin that, it always applies." / "That shouldn't be pinned."
- "Forget that." (the one permanent delete)
- "What can I change about how you remember things?"

## Who controls the settings

Memory has about twenty settings, such as how much stays to hand and how strict recall is.

- **Guided mode (the default).** Your agent does not change the settings on its own. It changes one
  when you ask for it.
- **Auto mode.** Your agent may tune the settings itself. Ask it to manage its own memory settings
  to switch, and to go back to guided to return.
- **A lock from outside.** To put a setting beyond your agent's reach, name it in the
  `SIGNAL_MEMORY_LOCK` environment variable before you start Claude Code, for example
  `SIGNAL_MEMORY_LOCK=hot_cap=80,relevance_floor` (or `all`). A locked setting takes the value
  written there, or its built-in default, and ignores the settings file. Your agent's role
  (`importance_policy`) can be locked against changes too, but it is still read from that file.

These are guard rails for a helpful agent, not a security boundary: your agent can read and edit
the files in your project, memory files included.

## Privacy

Everything is stored on your computer, and the plugin sends nothing. See [PRIVACY.md](PRIVACY.md)
for exactly what is downloaded and when. Licence: MIT.

## Troubleshooting

- **Memory never switches to full search.** Check that `python3 -c "import sentence_transformers"`
  works in a terminal, that step 2 above saved the model, and that Full search is on. The server
  writes the reason it fell back to its log (`claude --debug`, or `/mcp` in Claude Code).
- **The server does not start.** Check that `python3 --version` prints 3.10 or newer, then restart
  Claude Code.

## Uninstall

`/plugin uninstall signal-memory@signal-engine`. Your project memory files are not touched; delete
the `.signal_engine` folders yourself if you want them gone. If you installed sentence-transformers or
saved the model for full search, remove them the same way you added them.
