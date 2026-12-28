"""Words: how a text is cut into words for ranking, for the relevance bar and for telling a
restatement from a change.

Part of the product: it ships in the plugin, and imports nothing outside it. Two vocabularies
live here on purpose and must stay apart: ``_tokens`` and ``_STOP`` feed ranking, the near-copy
check and the living-card loop; ``_bar_words``, ``_BAR_FILLER`` and ``_stem`` feed the
relevance bar only. A word added to one does nothing for the other."""

from __future__ import annotations

import re


def _words(t):
    import re
    return set(re.findall(r"[a-z0-9]+", (t or "").lower()))


_NEGATIONS = frozenset("not no never without cannot don doesn didn isn aren won shouldn mustn".split())


_ORDER_WORDS = frozenset("not no never without over instead than rather before after then from versus vs".split())


# Words that pad a sentence without changing what it says: "we really prefer", "is currently",
# "copy it onto the server". Kept short on purpose: a word missing from this list costs one extra
# card that the reply offers as a replacement; a word wrongly on it could hide a real change.
_PADDING = frozenset("really very just quite simply basically actually definitely certainly absolutely "
                     "strongly highly truly also please now currently generally usually typically still "
                     "always onto upon via using through".split())



def _detail_changed(new_text, old_text) -> bool:
    """Two near-identical sentences that do NOT say the same thing. Field check, 2026-12-25: the
    duplicate check dropped 'The deploy region is Osaka' as a copy of '... is Tokyo', and the
    changed value was lost without a word. A second check the same day found the first fix only
    covered one- and two-word changes: 'run the release script' against 'press Deploy in the
    dashboard', or the same rule with 'on a Tuesday' added, were still dropped. With filler and
    padding words set aside and plurals folded:

      one or two words replaced in place   'region is Tokyo' / 'region is Osaka'       -> changed
      two words trading places, where order
      carries meaning (not, over, before)  'tabs, not spaces' / 'spaces, not tabs'     -> changed
      a negation on one side only          'we deploy on Fridays' / 'we do not deploy' -> changed
      the same sentence with one stretch   'run the script' / 'press Deploy in the
      of it replaced, added or removed     dashboard'; '... on a Tuesday' added        -> changed
      anything else                        the same words reshuffled or padded out     -> a restatement

    The last-but-one rule looks for a frame: the words the two sentences open and close with,
    which must cover at least half of the shorter one. A sentence rebuilt around the same words
    ('X holds the secrets' / 'the secrets live in X') has no such frame, so it stays a
    restatement. A wrongly kept restatement costs one extra card, which the reply offers as a
    replacement; a wrongly dropped change loses what the user said. So when unsure, keep."""
    import re

    def raw(t):
        return re.findall(r"[a-z0-9]+", (t or "").lower())
    ra, rb = raw(new_text), raw(old_text)
    a = [_stem(w) for w in ra if w not in _STOP and w not in _PADDING]
    b = [_stem(w) for w in rb if w not in _STOP and w not in _PADDING]
    if a == b:
        return False
    order_matters = bool((set(ra) | set(rb)) & _ORDER_WORDS)
    if len(a) == len(b):
        moved = [i for i in range(len(a)) if a[i] != b[i]]
        if len(moved) <= 2:
            if sorted(a[i] for i in moved) != sorted(b[i] for i in moved):
                return True                                # a different word in the same place
            return order_matters                           # two words swapped: only if order matters
    if (set(a) ^ set(b)) & _NEGATIONS:
        return True                                        # a negation on one side only
    n = min(len(a), len(b))
    head = 0
    while head < n and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < n - head and a[len(a) - 1 - tail] == b[len(b) - 1 - tail]:
        tail += 1
    mine, theirs = a[head:len(a) - tail], b[head:len(b) - tail]
    if sorted(mine) == sorted(theirs):
        return order_matters                               # the same words in another order
    return head + tail >= max(2, (n + 1) // 2)             # one stretch differs inside a shared frame



def _distinctive(t):
    """Identifier-shaped tokens: filenames, paths, versions, ports, numbers — anything carrying a
    digit or a separator (. / - _). Two facts that differ on one of these are about DIFFERENT things
    (``.env.production`` vs ``.env.staging``, ``port 8080`` vs ``9090``, ``v1.2`` vs ``v1.3``), so
    lexical dedup must NOT merge them however much prose they share. Plain prose has none, so genuine
    restatements are unaffected."""
    import re
    toks = re.findall(r"[a-z0-9][a-z0-9._/\-]*[a-z0-9]|[0-9]+", (t or "").lower())
    return {w for w in toks if any(c.isdigit() for c in w) or any(c in "._/-" for c in w)}



def _jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


_STOP = set(
    "the a an of to in on for and or is are was were be been being with at by from as it this that "
    "these those i you my your our their his her its how many much between till until do does did "
    "have has had will would can could should about into over under have get got need want "
    # Interrogatives carry no topic but appear in almost every query. Leaving them in meant
    # "what is the capital of France" shared a token with a card about sabotage runners, and
    # "change impact when a new asset arrives" scored a PERFECT lexical match on "when" alone
    # (the IDF mass is normalised over query tokens present in the store, so one incidental
    # common word can be 100% of it). Measured on a real 20-card store.
    "what when where which why who whom whose whether".split()
)



def _tokens(text):
    """Significant tokens for lexical matching: words 3+ chars (minus stopwords) and any number
    2+ digits (keeps years/day-numbers like 2024, 25). This is what carries entity/date identity."""
    out = set()
    import re
    for t in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if t.isdigit():
            if len(t) >= 2:
                out.add(t)
        elif len(t) >= 3 and t not in _STOP:
            out.add(t)
    return out


# --- the relevance BAR's own vocabulary ----------------------------------------------------------
# Used ONLY by DumbMemory._relevance (the pass/fail bar). Ranking, dedup and the wiki-loop keep
# using _tokens/_STOP untouched, so none of them move. Measured on real chat lines: "Yes off
# you go" cleared the bar on 'yes'/'off', and "agree on all of the above please go ahead on 1,2,3
# and 4" matched five cards on 'all'/'agree' plus the single digits. Grammar and conversation words
# only — nothing here can be a card's subject.
_BAR_FILLER = frozenset(
    "yes yeah yep nope okay thanks thank please all but not off also just really very then than too "
    "here there now again some any more most other such each both either anything everything "
    "something nothing let lets sure maybe else out above below ahead going gone goes went see say "
    "said tell told know think thought thing things stuff cant dont doesn isn aren wasn won didn "
    "couldn shouldn wouldn whilst while ok "
    # Pronouns and time-fillers (field report, Oct 2026): "What's the weather like where they
    # live?" counted "they" and "like" as topic words, so the one real word was a quarter of the
    # evidence and the Home card missed the bar.
    "they them we you me us like today tonight tomorrow yesterday".split())



def _stem(t: str) -> str:
    """A deliberately small stemmer so 'carry' meets 'carries', 'fix' meets 'fixes' and 'decide'
    meets 'decided'. One suffix, an undoubled consonant ('pinned' -> 'pin'), a trailing 'e'.
    Numbers and short tokens are left alone — they are identifiers, not words."""
    if t.isdigit() or len(t) <= 3:
        return t
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if t.endswith(suf) and len(t) - len(suf) + len(rep) >= 3:
            t = t[:len(t) - len(suf)] + rep
            if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "slz":
                t = t[:-1]
            break
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t



def _bar_words(text) -> set:
    """Stems of the meaningful words in ``text``, minus conversational filler."""
    return {_stem(t) for t in _tokens(text) if t not in _BAR_FILLER}


_STANDING_WORDS = frozenset(
    {_stem(t) for t in "standing decision decisions rule rules preference preferences convention "
                       "conventions staple staples pinned pin pins always guideline guidelines principle "
                       "principles policy policies".split()})



def _is_standing_query(query: str) -> bool:
    """A query made only of orientation words ("standing decisions rules preferences") asks for the
    standing rules, not for cards that happen to contain those words. Field report 2026-10-02: that
    exact query, which session-start instructions tell agents to run, returned one old data-model
    decision from a store with 11 pinned rules."""
    words = _bar_words(query)
    return bool(words) and words <= _STANDING_WORDS



def _orphan_entities(text) -> set:
    """Identifiers the word tokeniser cannot carry at all — 'CI', 'v1.2' — so a query made of one
    still has something to match on. An entity with any part that survives ``_tokens`` ('gpt-4',
    'PROJ-2911', 'CLAUDE.md') is already carried by its words and is not counted twice. A bare
    number is never an orphan: two or more digits are a word already, and one digit is noise."""
    import re
    out = set()
    for e in _entities(text):
        if e.isdigit() or e in _BAR_FILLER or e in _STOP:
            continue
        if not _tokens(" ".join(re.findall(r"[a-z0-9]+", e))):
            out.add(e)
    return out



def _entities(text: str):
    """Entity-like tokens (case-sensitive source): proper nouns / acronyms (Capitalised or ALLCAPS)
    and anything carrying a digit (versions, years, dates — v3, gpt-4, 2026-07). Lowercased for match.
    These are the exact handles ('Railway', 'JWT', '2026-03') a precise/temporal question turns on."""
    out = set()
    import re
    for i, raw in enumerate(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-./]*", text or "")):
        tok = raw.strip("-./")
        if not tok:
            continue
        low = tok.lower()
        if any(ch.isdigit() for ch in tok):
            out.add(low)                                  # versions / years / dates
        elif tok[0].isupper() and len(tok) >= 2 and low not in _STOP:
            if tok.isupper() or i > 0:                    # keep acronyms + mid-text proper nouns;
                out.add(low)                              # skip a Title-case FIRST word (sentence noise)
    return out
