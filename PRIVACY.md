# Signal Memory privacy policy

Signal Memory is a local program. It has no server, no account and no telemetry.

## What it stores

The memory cards your agent saves while you work, and their settings. They are written as plain JSON
files in the project you are working in (`<project>/.signal_engine/`). If no project folder is known,
they go in Claude Code's plugin data folder on your computer instead. Nothing is stored anywhere else.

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

Memory refuses to keep secrets: an obvious API key, token, password or private key in anything your
agent tries to store is replaced with `[redacted]` before it is written, and your agent is told.
That covers cards, summaries, agent profiles and settings.

This is a safety net, not a guarantee. It recognises well-known key formats and long values set
against a name such as `token` or `password`. A short password or an unusual format can get
through, so treat a memory file like any other file in your project.

## Deleting your data

Ask your agent to forget a card, or delete a project's `.signal_engine` folder. Uninstalling the
plugin removes its files but leaves project memory files alone.

## Contact

Questions and reports: <https://github.com/stonekey908/signal-memory/issues>
