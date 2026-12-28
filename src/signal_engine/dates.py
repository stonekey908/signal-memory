"""Dates: the first date a card's text gives, and the day a card was saved.

Part of the product: it ships in the plugin, and imports nothing outside it."""

from __future__ import annotations

from typing import Optional


_MONTH = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


# What may stand before a day that is written before its month's name: the start of the text, an
# opening bracket, or a word that only a date follows. The number itself is one or two figures,
# with "st", "nd", "rd" or "th" if it has one, and not "1." (a list number) or "3.12" (a version).
_DAY_BEFORE = None


def _day_before():
    import re
    global _DAY_BEFORE
    if _DAY_BEFORE is None:
        _DAY_BEFORE = re.compile(
            r"(?:^\s*[(\[\"']?|[(\[]\s*"
            r"|(?<![\w-])(?:on|dated|monday|tuesday|wednesday|thursday|friday|saturday|sunday),?\s+(?:the\s+)?)"
            r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?$")
    return _DAY_BEFORE


def _read_date(text: str):
    """The first date a text gives, three ways: ``(key, first, last)``, else None.

    ``key`` is a sortable (year, month, day) with 1 where the text does not say. ``first`` and
    ``last`` are the first and the last day the date can be: the same day for "13 July 2026",
    the ends of the month for "July 2026", the ends of the year for "in 2026", and the two
    readings of a date that can be read either way round ("01/05/2026" is 5 January or 1 May).

    The YEAR, and the month where the text is read for one, are found exactly as the published
    version finds them: 2026-07-13 or 2026/7; a word that starts like a month and then a year
    ("March 2026", and so "Juli 2026" and "novembre 2026"); else the first bare year from 1900
    on. Two things are added, and neither can move a card to another year:
      * the day and month, where they stand inside the date and are not in doubt: between
        the month's name and the year ("July 13, 2026"), or as figures ("13/07/2026",
        "12/25/2026");
      * a number that is a sum of money or a percentage ("$2000", "2000%") is passed over.
    A number BEFORE a month's name is the day only where nothing else can own it
    (``_DAY_BEFORE``): where the text or a bracket opens with it, or after "on", "dated" or a
    weekday. "On 13 July 2026" and "13 July 2026: cutover" are read to the day; "moved to
    Elasticsearch 8 March 2026" is March 2026, as it always was. Read to the day wherever a
    number stood there, a version, a sprint, a time or a list number was taken for one, and
    that card, saved after "signed on 12 March 2026", was listed before it (review,
    2026-12-27).
    Three attempts to tell more numbers from years (sizes, counts, labels such as "error 2002",
    years far ahead, strict month names) each lost real dates the published version read:
    "In 2018 users complained", "status 2023", "expires 2033", "im Juli 2026". A number that
    looks like a year is read as one, as it always was."""
    import re
    t = text or ""
    m = re.search(r"\b(20\d{2}|19\d{2})[-/](\d{1,2})(?:[-/](\d{1,2}))?", t)
    if m and 1 <= int(m.group(2)) <= 12:
        year, month = int(m.group(1)), int(m.group(2))
        if m.group(3):
            day = (year, month, int(m.group(3)))
            return day, day, day
        return (year, month, 1), (year, month, 1), (year, month, 31)
    low = t.lower()
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(20\d{2}|19\d{2})", low)
    if m:
        year, month = int(m.group(2)), _MONTH[m.group(1)]
        before = low[max(0, m.start() - 60):m.start()]
        day = _day_before().search(before if m.start() <= 60 else "\x00" + before)
        if day and 1 <= int(day.group(1)) <= 31:
            day = (year, month, int(day.group(1)))
            return day, day, day
        return (year, month, 1), (year, month, 1), (year, month, 31)
    for m in re.finditer(r"\b(20\d{2}|19\d{2})\b", t):
        if t[:m.start()].endswith(("$", "£", "€")) or t[m.end():m.end() + 1] == "%":
            continue                                       # money or a percentage: look at the next
        year, before = int(m.group(1)), low[:m.start()]
        named = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+$", before)
        if named and 1 <= int(named.group(2)) <= 31:
            day = (year, _MONTH[named.group(1)], int(named.group(2)))
            return day, day, day
        figures = re.search(r"(?<![\d/.-])(\d{1,2})[/.-](\d{1,2})[/.-]$", before)
        if figures:
            a, b = int(figures.group(1)), int(figures.group(2))
            if 12 < a <= 31 and 1 <= b <= 12:
                day = (year, b, a)                         # 13/07/2026: the day comes first
                return day, day, day
            if 12 < b <= 31 and 1 <= a <= 12:
                day = (year, a, b)                         # 12/25/2026: the month comes first
                return day, day, day
            if 1 <= a <= 12 and 1 <= b <= 12:              # 01/05/2026: one of two days, not any day of the year
                return (year, 1, 1), min((year, a, b), (year, b, a)), max((year, a, b), (year, b, a))
        return (year, 1, 1), (year, 1, 1), (year, 12, 31)
    return None


def _parse_date(text: str):
    """The first date a text gives, as a sortable (year, month, day), else None: ``_read_date``'s
    key, with 1 for a month or a day the text does not give."""
    read = _read_date(text)
    return read[0] if read else None


def _date_span(text: str):
    """(first, last): the first and the last day the first date in a text can be, else None."""
    read = _read_date(text)
    return read[1:] if read else None


def _time_order(cards) -> list:
    """A timeline. ``cards`` is a list of (first day, last day, order saved), one for each card;
    the answer is their positions in the order to list them.

    Cards are mostly saved as things happen, so the order they were saved in is where this
    starts, and a card is moved from it only as far as its own date requires:

      * each card, taken in the order saved, is put right after the latest card saved before
        it that it can follow, which is one that is not placed after the card's own last day;
      * and never before its own first day.

    So what the texts say always wins: a card whose date ends before another's begins is
    listed before it (2 March before 5 March, March 2025 before 2026). Where they do not
    settle it, the cards stay as they were saved: "in 2024 the limits were raised" does not
    say when in 2024, so it stays behind "11 January 2024" if it was saved after it. And an
    early event written down late goes back to its own place without moving the others.

    The published version sorted by one date for each card, with 1 January for "in 2024" and
    the 1st for "March 2024", so such a card came first in its year or month however late it
    was saved. Two rules tried in its place each listed cards against dates both texts give,
    and a review found each: sorting by the more exact date alone ("13/02", "05/06", "20/09",
    "03/11", saved in that order, came back 2 4 1 3), and holding a card behind the cards it
    used to tie with, which put a card dated to the day behind a later one (2026-12-27)."""
    import bisect
    placed, at = [], [None] * len(cards)
    for i in sorted(range(len(cards)), key=lambda i: (cards[i][2], i)):
        first, last = cards[i][0], cards[i][1]
        before = bisect.bisect_right(placed, last)
        at[i] = max(first, placed[before - 1]) if before else first
        bisect.insort(placed, at[i])
    return sorted(range(len(cards)), key=lambda i: (at[i], cards[i][2], i))


def _saved_on(s) -> Optional[tuple]:
    """(year, month, day) a card was saved, from its ``created_at``; None when it has none."""
    stamp = getattr(s, "created_at", "") or ""
    try:
        return (int(stamp[0:4]), int(stamp[5:7]), int(stamp[8:10]))
    except (ValueError, IndexError):
        return None


def _saved_by(s) -> Optional[tuple]:
    """The latest day it can have been, anywhere, when a card was saved: the day after the day
    in its stamp. The stamp is in UTC, and for a writer ahead of UTC the date is already the
    next one for part of every day (in Tokyo until nine in the morning, in Auckland from
    eleven). Read without that day of give, a card that said "shipped on" today's date, as
    its writer knows it, was dated after the day the cards that followed it were saved, and
    came back behind them all."""
    import datetime
    day = _saved_on(s)
    try:
        after = datetime.date(*day) + datetime.timedelta(days=1)
    except (TypeError, ValueError, OverflowError):
        return day
    return (after.year, after.month, after.day)
