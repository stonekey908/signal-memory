"""Intake: a card as it was sent, put into the form a save expects, whatever was sent.

Part of the product: it ships in the plugin, and imports nothing outside it."""

from __future__ import annotations

import re

from signal_engine.signal import BASES, VOLATILITIES

# One word that names a secret and nothing else: "password", "API_KEY", "db-token".
_JUST_A_NAME = re.compile(r"(?i)[\w.-]*(?:api[_-]?key|secret|password|passwd|token|access[_-]?key|private[_-]?key)[\w.-]*:?")


def _text_of(value) -> str:
    """What was sent, as text. Nothing for None and for true/false; a number as it is spelt; a
    list as its items in a row; an object as "name: value; name: value", so that the key guard
    reads a password under a key named password exactly as it reads one written out."""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        return "; ".join(f"{_text_of(k).strip()}: {t}" for k, v in value.items()
                         for t in [_text_of(v).strip()] if t)
    if isinstance(value, (list, tuple, set, frozenset)):
        parts, out = [t for t in (_text_of(v).strip() for v in value) if t], ""
        for i, t in enumerate(parts):
            # ["password", "<value>"]: a name and its value sent as two items are written as one
            # line, "password: <value>", which is the form the key guard reads.
            out += ("" if not i else ": " if _JUST_A_NAME.fullmatch(parts[i - 1]) else " ") + t
        return out.replace(":: ", ": ")
    return str(value)


def _list_of(value) -> list:
    """What was sent, as a list of texts: one item for a bare value, none for nothing."""
    if value is None or isinstance(value, bool):
        return []
    items = value if isinstance(value, (list, tuple, set, frozenset)) else [value]
    return [t for t in (_text_of(v).strip() for v in items) if t]


def _importance_of(value) -> float:
    """The importance sent, kept between 0 and 1, or the middle (0.5) when it is not a number."""
    if isinstance(value, bool) or value is None:
        return 0.5
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    return min(1.0, max(0.0, number)) if number == number else 0.5


_CARD_TEXT_FIELDS = ("kind", "title", "description", "sentiment", "friction", "tool_choice", "interaction",
                     "volatility", "basis")


def _plain_card(d: dict) -> dict:
    """A card as it was sent, with every field in the form the rest of a save expects. The key
    guard reads the card on BOTH sides of this: as it was sent, where a password under a key
    named password is still under it, and again as the text made here, which is what is
    written. With the guard only before, a password inside an object or a list sent as
    ``content`` went to disk unread; with it only after, one held two levels down did
    (reviews, 2026-12-27)."""
    out = dict(d)
    for f in _CARD_TEXT_FIELDS:
        if f in out:
            out[f] = _text_of(out[f]).strip()
    # The text of a card is words. A bare number or true/false in its place is no content.
    content = out.get("content")
    out["content"] = "" if isinstance(content, (int, float)) else _text_of(content).strip()
    out["keywords"] = _list_of(out.get("keywords"))
    if out.get("supersedes") is not None:
        out["supersedes"] = _list_of(out["supersedes"])
    out["importance"] = _importance_of(out.get("importance"))
    pinned = out.get("pinned")
    # Any text pins, as it always has ("on", "yes"), except text that says no.
    out["pinned"] = (pinned.strip().lower() not in ("", "false", "no", "0", "off", "none", "null")
                     if isinstance(pinned, str) else bool(pinned))
    for label, allowed in (("volatility", VOLATILITIES), ("basis", BASES)):
        if label in out and out[label].lower() not in allowed:
            out[label] = None                              # not a label: the reply names the card as unlabelled
        elif label in out:
            out[label] = out[label].lower()
    return out
