"""The one-time import of a notes file into cards (``DumbMemory.import_notes``).

It reads a markdown file's list items under the headings that look like rules, puts each through
the key guard, and stores them through the memory it is handed, so the near-copy check, the
salience filter and the fold all apply as they do to any save."""
from __future__ import annotations

import os
import re

from signal_engine.guard import _guard_note, _redact_secrets
from signal_engine.words import _STOP

_IMPORT_DEFAULT_SECTIONS = ("gotcha", "rule", "convention", "decision", "command", "build", "test",
                            "setup", "how to", "how-to", "learned", "tooling", "git", "quality",
                            "process", "workflow", "known issue", "way of working", "ways of working")
_IMPORT_MAX_BYTES = 1_000_000  # import_notes(): refuse anything bigger than a big instruction file
_IMPORT_MIN_CHARS = 40         # ...and skip list items too short to be a rule
_IMPORT_PREVIEW = 8            # titles shown back so the agent can sanity-check before applying


def import_notes(memory, path: str, sections=None, apply: bool = True) -> dict:
    """One-time import of a markdown notes file into cards, so a fresh scope is useful from the
    first session. Field report: "an empty memory gave no value in the first session... a
    one-time import from CLAUDE.md and your learned rules would have made it useful from the
    start". Host-agnostic: it takes a path; the agent names whatever its host keeps.

    It imports MARKDOWN LIST ITEMS only ("- ", "* " or "1. "). An item runs on over the lines
    that follow it until a blank line, takes in a short sub-item (a longer one is an item of
    its own), and keeps a fenced command written inside it. Narrative paragraphs are the
    project's story for humans and stay in the file — see the memory-vs-instruction-file rule
    in the manual. Which sections: ``sections`` (case-insensitive substring match on
    headings), or by default the headings that look like rules (gotchas, rules, conventions,
    decisions, commands, build/test, setup, learned...). A file with no headings imports all
    its items. A fenced block outside any item is skipped, and so is an item under
    ``_IMPORT_MIN_CHARS``; the reply counts both under ``left_out``. (Until 0.1.7 the second
    line of an item that was not indented, numbered items, short sub-items and fenced
    commands were all dropped, and nothing said so: found by review, 2026-12-26.)

    Each item becomes ONE fact card: title from its bold lead (or first words), the item text as
    content (bold markers stripped, backticks KEPT so commands survive), keywords from the heading
    + 'imported' + the file name, importance 0.6, volatility 'decision' under a decisions heading
    else 'invariant', NOT pinned (pins are explicit), and the source recorded in the description.
    Everything goes through store_signals, so the credential guard, salience and dedup all apply;
    an item whose title is already in the store is skipped. ``apply=False`` previews without
    writing anything."""
    raw_path = str(path or "").strip()
    p = os.path.expanduser(raw_path)
    if not raw_path or not os.path.isfile(p):
        return {"error": f"not a readable file: {raw_path!r}", "imported": 0}
    if os.path.getsize(p) > _IMPORT_MAX_BYTES:
        return {"error": f"{raw_path!r} is over {_IMPORT_MAX_BYTES:,} bytes — import one section "
                         f"(sections=[...]) or a smaller file", "imported": 0}
    with open(p, encoding="utf-8-sig", errors="replace") as fh:     # a byte-order mark is not a heading's first letter
        text = fh.read()
    wanted = [str(w).lower() for w in (sections or []) if str(w).strip()]
    has_headings = bool(re.search(r"^#{1,6}\s+\S", text, re.M))

    def selected(heading: str) -> bool:
        h = heading.lower()
        if wanted:
            return any(w in h for w in wanted)
        if not has_headings:
            return True
        return any(w in h for w in _IMPORT_DEFAULT_SECTIONS)

    heading, sel = "", (not has_headings)
    used, skipped, items = [], [], []          # items: (heading, raw item text)
    cur, cur_indent = None, 0
    in_code, code_in_item, code = False, False, []
    left_out = {"too_short": 0, "code_blocks": 0}

    def flush():
        nonlocal cur
        if cur is not None:
            items.append(tuple(cur))
            cur = None

    gap = False                                # a blank line has been seen since the item's last line
    for line in text.splitlines():
        if not in_code and not line.strip():
            gap = cur is not None
            continue
        if gap:
            # After a blank line an item goes on only with an indented line: its second
            # paragraph. Anything else ends it (it used to end at the blank line, and the
            # second paragraph was dropped without a word).
            gap = False
            indent = len(line) - len(line.lstrip(" \t"))
            if not (indent > cur_indent and not re.match(r"^\s*#{1,6}\s", line)):
                flush()
        if line.strip().startswith(("```", "~~~")):
            if not in_code:
                in_code, code_in_item, code = True, cur is not None, []
            else:
                in_code = False
                if code_in_item and cur is not None and code:
                    cur[1] += " `" + "; ".join(code) + "`"      # the command stays with its item
                elif sel and code:
                    left_out["code_blocks"] += 1
            continue
        if in_code:
            if line.strip():
                code.append(line.strip())
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            heading = m.group(2).strip()
            sel = selected(heading)
            (used if sel else skipped).append(heading)
            continue
        m = re.match(r"^(\s*)(?:[-*+]|\d{1,3}[.)])\s+(.*)", line)
        if m:
            indent, body = len(m.group(1).expandtabs(4)), m.group(2).strip()
            if cur is not None and indent > cur_indent and len(body) < _IMPORT_MIN_CHARS:
                cur[1] += " - " + body                 # a short sub-item belongs to its parent
                continue
            flush()
            if sel:
                cur, cur_indent = [heading, body], indent
            continue
        if cur is not None and line.strip():
            cur[1] += " " + line.strip()               # the item runs on until a blank line
            continue
        flush()
    flush()

    base = os.path.basename(p)
    sigs, found = [], []
    for head, body in items:
        # Read by the key guard BEFORE a title is cut from it. A title is the first 80
        # characters of the item, and half an object ('{"api_key": {"value": "Zq7...')
        # is not read as one: the title kept the key, whole or in part, while the reply
        # said "redacted" for the text (review, 2026-12-27). And read AFTER the bold marks
        # are taken out: "**Password:** ..." is "Password: ..." in the card.
        plain = re.sub(r"\*\*|__", "", body)
        plain = re.sub(r"\s+", " ", plain).strip()
        plain, hit = _redact_secrets(plain)                # the text the card is made from, marks gone
        found += hit
        if len(plain) < _IMPORT_MIN_CHARS:
            left_out["too_short"] += 1
            continue
        lead = re.match(r"\*\*(.+?)\*\*", body)
        title = (_redact_secrets(lead.group(1))[0] if lead else plain).strip().rstrip(".:→- ")[:80]
        head_words = [w for w in re.findall(r"[a-z][a-z0-9_-]{2,}", head.lower())
                      if w not in _STOP][:4]
        sigs.append({"kind": "fact", "title": title, "content": plain,
                     "keywords": head_words + ["imported", base],
                     "importance": 0.6,
                     "volatility": "decision" if "decision" in head.lower() else "invariant",
                     "basis": "told",                       # a document said so
                     "description": f"imported from {base} § {head or 'top'}"})
    # Already present means the same title AND the same text. Two items under one bold lead
    # ("**Fix:** ...") share a title, and the second used to be reported as present and dropped.
    same = lambda t: " ".join(t.lower().split())                     # noqa: E731
    existing = {(same(x.title or ""), same(x.content or "")) for x in memory.store.all_signals()}
    fresh = [x for x in sigs if (same(x["title"]), same(x["content"])) not in existing]
    already = len(sigs) - len(fresh)
    result = {"file": base, "apply": bool(apply),
              "sections_used": used, "sections_skipped": skipped,
              "candidates": len(sigs), "already_present": already, "imported": 0,
              "preview": [{"title": x["title"], "section": x["description"].split("§ ", 1)[-1]}
                          for x in fresh[:_IMPORT_PREVIEW]],
              **_guard_note(found)}
    if any(left_out.values()):
        result["left_out"] = {k: v for k, v in left_out.items() if v}
        result["left_out_note"] = (
            f"Under the sections used, these were not imported and stay in the file: list items "
            f"under {_IMPORT_MIN_CHARS} characters (too_short) and fenced blocks outside any "
            "list item (code_blocks). Store one by hand with store_signals if it is a rule.")
    if not apply or not fresh:
        result["instruction"] = (
            f"Preview only — nothing written. {len(fresh)} item(s) would be imported from "
            f"{base} (sections_used); call again with apply=true, or pass sections=[...] to "
            f"choose headings." if fresh else
            f"Nothing to import from {base}: {already} item(s) already present, and no other "
            f"list items under the selected headings (sections_used / sections_skipped).")
        return result
    res = memory.store_signals(fresh)
    result["imported"] = int(res.get("stored", 0))
    result["deduplicated"] = len(fresh) - result["imported"]
    for k in ("redacted", "warning", "please_summarise", "possible_supersedes",
              "long_cards", "long_cards_more", "long_cards_note"):
        if k in res:
            result[k] = res[k]
    result["instruction"] = (
        f"Imported {result['imported']} card(s) from {base} as ordinary (unpinned) cards. If some "
        f"are genuine standing rules, re-store those with pinned:true. Tell the user in ONE line "
        f"what was imported. Do not import the same file again — re-runs skip what is present.")
    return result
