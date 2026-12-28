# Signal Memory

Long-term memory for Claude Code. It is an MCP server that runs on your own computer.

Claude forgets everything between sessions. Signal Memory gives it a memory it manages itself: as you
work, it saves the things worth keeping (decisions and why they were made, commands, gotchas, your
preferences) as small cards, and recalls them when they matter. It finds them **by meaning**, not only
by matching words. No account, no API key, and your memory never leaves your computer, apart from the
cards your own Claude session reads.

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), a small tool that installs
Python programs. Then run these two commands in a terminal, once:

```bash
uv tool install --python 3.12 "signal-memory[local] @ git+https://github.com/stonekey908/signal-memory"
claude mcp add signal-memory --scope user --env SIGNAL_DUMB_EMBED=local -- signal-memory-mcp
```

Start a new Claude Code session, and memory is on in every project. There is nothing else to switch on.

The first command downloads the search library: about 800 to 900 MB on a Mac, and several GB on
Linux, where the standard install brings GPU libraries. The first search then saves a small language
model (`all-MiniLM-L6-v2`, about 90 MB), so it takes a little longer than the ones after it. From
then on it works without the internet.

**To update:** `uv tool upgrade signal-memory`, then restart every open Claude session.

**Requirements:** macOS or Linux, and Claude Code (terminal, or the Code tab in the Claude desktop
app). Windows has not been tested. The server speaks standard MCP, so other MCP apps can run the same
command, `signal-memory-mcp`; it is tested with Claude Code.

## What you get

- **Recall by meaning.** Cards are ranked by meaning, words and names, so a question worded
  differently from the card can still find it. A search that finds nothing says so instead of guessing.
- **Whole cards.** The best matches come back in full, fifteen unless your agent asks for more. Only a
  reply too big to send in one piece shortens or leaves out cards, and it says so.
- **Standing rules.** Pin a card and it always applies: your agent is told about it at the start of
  each session and before each task.
- **Facts that know how they are known.** Each card records whether it was seen, told or assumed, and
  whether it can change. Recall flags the ones to check again.
- **Nothing is deleted by itself.** When memory fills up, older cards are folded into summaries. They
  stay searchable, and come back in their place when they match.
- **Memory per project.** Each project gets its own memory, stored in that project's folder.
- **No extra model cost.** Your agent does the thinking. Memory stores and ranks.

Search is built for English and other languages written in the Latin alphabet. Cards in other scripts
are stored and can be read, but search does not work well for them.

## Asking for things

Talk to your agent about its memory in plain words:

- "Remember that we release on Tuesdays."
- "What do you remember about the billing work?"
- "Pin that, it always applies." / "That shouldn't be pinned."
- "Forget that." (the one permanent delete)
- "Be stricter when you look things up."
- "What can I change about how you remember things?"

## Where your memory lives

| What | Where |
|---|---|
| Each project's memory | `<your project>/.signal_engine/memory.json` |
| Its settings | `<your project>/.signal_engine/memory.json.config.json` |
| A copy of a file that could not be read | beside it, with `.unreadable-<number>` added to its name |
| A memory shared between projects under a name | `~/.signal_engine/scopes/<name>.json` |

It is plain JSON: you can read it, back it up or delete it. Add `.signal_engine/` to your project's
`.gitignore` unless you want memory committed with the code.

## Who controls the settings

Memory has about twenty settings, such as how much stays to hand and how strict recall is.

- **Guided mode (the default).** The server refuses a change to the settings that shape how memory
  behaves unless your agent says you asked for it.
- **Auto mode.** Your agent may tune the settings itself. Ask it to manage its own memory, or to go
  back to guided.
- **A lock from outside.** Name a setting in the `SIGNAL_MEMORY_LOCK` environment variable to put it
  beyond your agent's reach, for example `SIGNAL_MEMORY_LOCK=hot_cap=80,relevance_floor=0.45`, or
  `all`. Write the value as well: a setting locked without one follows the built-in default, which
  can change between versions.

These are guard rails for a helpful agent, not a security boundary: your agent can read and edit the
files in your project, memory files included.

## Another way: the Claude Code plugin

The same memory is also available as a plugin:

```text
/plugin marketplace add stonekey908/signal-memory
/plugin install signal-memory@signal-engine
```

The plugin installs and downloads nothing, so it needs no uv, only Python 3.10 or newer as `python3`.
The price is that it starts with **matching by words and names only**. To match by meaning as well:

1. Install the library for the `python3` the plugin uses:
   `python3 -m pip install --user sentence-transformers`
2. Save the model once:
   `python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"`
3. Turn on **Full search** in the plugin's settings (`/plugin`), and start a new session.

If step 1 answers "externally-managed-environment", as Homebrew's Python does, use the two commands at
the top instead. Use one way or the other, not both: they share each project's memory, and your agent
would see every tool twice.

## Troubleshooting

- **Is it matching by meaning?** Ask your agent "is memory using full search?". If the model could not
  be downloaded, that session matches by words, says why, and the next session tries again.
- **`signal-memory-mcp` is not found.** Run `uv tool update-shell`, then open a new terminal.
- **Claude Code does not show the server.** Run `claude mcp list`. It should say
  `signal-memory ... Connected`.

## Privacy and tests

Your memory stays on your computer. [PRIVACY.md](PRIVACY.md) says exactly what is stored and what is
downloaded. Signal Memory is developed with an automated test suite, kept with the development code,
and each release is run end to end from a clean install.

## Uninstall

```bash
claude mcp remove signal-memory --scope user
uv tool uninstall signal-memory
```

For the plugin: `/plugin uninstall signal-memory@signal-engine`. Your memory files are not touched;
delete the `.signal_engine` folders yourself if you want them gone. The saved model is in
`~/.cache/huggingface`.

Licence: MIT.
