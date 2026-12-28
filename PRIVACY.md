# Signal Memory privacy policy

Signal Memory is a local program. It has no server, no account and no telemetry.

## What it stores

The memory cards your agent saves while you work, and their settings. They are written as plain JSON
files in the project you are working in (`<project>/.signal_engine/`). If no project folder is known,
they go in Claude Code's plugin data folder on your computer instead. If you ask your agent to share
one memory between projects under a name, that memory is kept in `~/.signal_engine/scopes/` in your
home folder, or in the file you name. If a memory file or its settings file cannot be read, a copy
of it is kept beside it in the same folder. Nothing is stored anywhere else.

## What it sends

Nothing. Signal Memory never sends your memory, your code or your conversations anywhere. Searching
by meaning runs on your own computer with a local model.

## What it downloads

Nothing. The plugin installs no packages and downloads no files. It runs the memory server with the
`python3` already on your computer (3.10 or newer).

Full search is optional and off by default. If you choose to turn it on, you install the
sentence-transformers library and save the `all-MiniLM-L6-v2` model (about 90 MB, from Hugging Face,
huggingface.co) yourself, with the commands in the README. The server then runs with the model
libraries set to offline, so it reads the saved model and never fetches it.

## What the server can see

The memory server is started with a short, fixed list of settings from your environment: paths,
locale, where a saved model is cached, and the plugin's own options. API keys, tokens and other
credentials set in your shell are never passed to it, and it makes no network connections.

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

Ask your agent to forget a card, or delete a project's `.signal_engine` folder. Uninstalling the
plugin removes its files but leaves project memory files alone.

## Contact

Questions and reports: <https://github.com/stonekey908/signal-memory/issues>
