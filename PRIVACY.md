# Signal Memory privacy policy

Signal Memory is a local program. It has no online service, no account and no telemetry.

## What it stores

The memory cards your agent saves while you work, and their settings. They are written as plain JSON
files in the project you are working in (`<project>/.signal_engine/`). If the plugin is given no
project folder, they go in Claude Code's plugin data folder on your computer instead. If you ask your
agent to share one memory between projects under a name, that memory is kept in
`~/.signal_engine/scopes/` in your home folder, or in the file you name. If a memory file or its settings file cannot be read, a copy
of it is kept beside it in the same folder. Nothing is stored anywhere else.

## What it sends

Your memory, your code and your conversations are never sent anywhere by Signal Memory. Searching by
meaning runs on your own computer with a local model. A card your agent recalls goes to your Claude
session, like any file it reads.

## What it downloads

**The MCP server** (the two commands in the README). uv downloads the program from GitHub and its
libraries from the Python package index. The first search downloads the `all-MiniLM-L6-v2` model
(about 90 MB) from Hugging Face, huggingface.co. After that, the model library still asks
huggingface.co about the model's files each time it loads the model. That request carries the model's
name and the versions of the software asking, and nothing from your memory. To stop it once the model
is saved, add `--env HF_HUB_OFFLINE=1` to the `claude mcp add` command.

**The plugin** installs no packages and downloads no files. If you choose to turn on full search, you
install the library and save the model yourself. The plugin then runs with the model libraries set to
offline.

## What the server can see

Started as an MCP server, it runs like any other program you start: Claude Code gives it your
environment settings, and Signal Memory reads only its own (`SIGNAL_...`) and where a saved model is
kept. Started by the plugin, it is given a short, fixed list of settings, and API keys, tokens and
other credentials set in your shell are never passed to it.

## Credentials

Memory tries not to keep secrets. Before anything your agent stores is written (cards, summaries,
agent profiles, settings), these are replaced with a `[redacted]` mark, and your agent is told:

- keys in well-known formats (those that start `sk-`, `ghp_` or `AKIA`, for example), private key
  blocks, and a password inside a web address;
- a long value set plainly against a name such as `token`, `password` or `api_key`, as in
  `password: ...` or `PASSWORD=...`;
- a long value held under such a name in structured data, including JSON pasted into a note.

The names it knows are English ones.

This is a safety net, not a guarantee. These can get through: a short password; a password
written into a sentence ("the password is ..."); a name written in quotes or Markdown marks
(`**Password:** ...`); a value written in backticks or brackets (`password: <...>`); a name and
its value sent as separate items of a list; a secret with no name beside it; an unusual format.
So treat a memory file like any other file in your project.

## Deleting your data

Ask your agent to forget a card, or delete a project's `.signal_engine` folder. Uninstalling
removes the program but leaves project memory files alone.

## Contact

Questions and reports: <https://github.com/stonekey908/signal-memory/issues>
