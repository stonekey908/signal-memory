"""Dumb-server memory (approach A) — storage + hierarchy orchestration with ZERO LLM calls.

The engine and every feature are identical to the smart path (index cards + full metadata,
hierarchy of summaries-as-index, dedup, salience, decay, versioning). The ONLY difference: the
three LLM touchpoints — **extract, route, summarise** — are performed by the HOST AGENT (the user's
Claude), guided by ``OPERATING_MANUAL`` that the server ships. So the intelligence (schema, rules,
orchestration) lives here; the compute runs on the user's own model — no API calls, no embedder.

Tools the agent uses:
  store(signals)            agent-extracted signals -> dedup + salience + store; may return a
                            'please_summarise' instruction when the hot tier is full (decay).
  candidates(query)         return the hot cards' + summaries' MANIFESTS (id/title/keywords) for
                            the agent to route over. No LLM here.
  drill(summary_id)         return the source cards a summary folded (for the agent to search).
  store_summary(text, ids)  the agent summarised a decayed batch -> store it, archive the sources.
"""

from __future__ import annotations

import json
import re
from array import array
from typing import List, Optional

from signal_engine.keyword_store import KeywordStore
from signal_engine.salience import SalienceFilter
from signal_engine.dates import _date_span, _parse_date, _saved_by, _saved_on, _time_order  # noqa: F401  (re-exported)
from signal_engine.guard import (_REDACTED_WARNING, _guard_note, _redact_any,  # noqa: F401
                                 _redact_secrets)
from signal_engine.intake import _list_of, _plain_card, _text_of
from signal_engine.words import (_BAR_FILLER, _NEGATIONS, _ORDER_WORDS, _PADDING, _STANDING_WORDS, _STOP,  # noqa: F401
                                 _bar_words, _detail_changed, _distinctive, _entities, _is_standing_query,
                                 _jaccard, _orphan_entities, _stem, _tokens, _words)
from signal_engine.signal import Signal, behavioural_signal, fact_signal
from signal_engine.operating_manual import OPERATING_MANUAL  # noqa: F401  (re-exported)

_SUMMARY_TITLE = "[summary]"
_CONTEXT_TITLE = "[context]"   # a per-agent swarm profile card (who I am / focus / priorities)
_SUMMARY_K = 12               # most-relevant summary manifests candidates() hands the agent (bounded)
_RECALL_SUMMARY_K = 3
_RECALL_MAX = 15              # auto-widen ceiling: never make an agent ask twice for cards that
                              # already cleared the relevance bar (it should not do arithmetic to
                              # reach its own memory) — but do not hand back an unbounded dump
_IMBALANCE_AFTER = 3          # consecutive stores with no recall before the result says so —
                              # and ONLY if there are cards the agent has not seen this session
_ALREADY_NAMED = 5            # store reply: how many already-stored cards a "stored: 0" names
_RECALL_ARCHIVE_ROOM = 3      # recall(): places kept for the best archived matches when active ones fill the reply
_UNLABELLED_NAMED = 20        # unlabelled cards a save reply names; list(unlabelled=true) has the rest
_NEXT_BEST = 20               # cards after the best that keep their text until every card past them is counted
_IDS_ECHOED = 500             # ids get() names back as not sent; _UNKNOWN_ECHOED as not known
_UNKNOWN_ECHOED = 50
_ID_SHOWN = 80                # characters of an id memory does not know that a reply says back
_KEYWORD_SHOWN = 80           # characters of one keyword a reply shows (the keyword is kept whole)
_SLOT_NAME = 200              # characters of the name of a knowledge slot
_ECHO = 300                   # characters of a task description a briefing repeats back
_KEYWORDS_SHOWN = 40          # keywords of one card a reply carries; all of them are kept and searched
_FULL_TEXT_TOP = 3            # recall(): the best cards are the likely ANSWER; they are shortened last
# How big ONE reply may be. A card that cleared the bar is context the reader asked for, so it is
# sent whole. The only reason left to shorten one is the size of the reply: the host sets a tool
# result aside in a file past 50,000 characters (and past 25,000 tokens), and the reader then gets
# a pointer in place of its cards. So the FINISHED reply is measured, with everything in it, in
# bytes: a byte count is never under the character count, and it also keeps text written in
# Japanese or Russian under the token limit. History, both found by review on 2026-12-26: the
# first cut was 240 characters INCLUDING the card's warning and date, so a relevant
# 720-character card arrived with 56 of its own; the second counted card text only, so replies
# still passed 50,000 and a tight briefing sent task cards with no text at all.
_REPLY_LIMIT = 46000          # bytes of one finished reply
_EXCERPT = 600                # chars of a card's OWN words kept when it does have to be shortened
_MIN_SAVING = 300             # an excerpt has to save at least this, or the card stays whole: a
                              # 601-character card "shortened" to 530 made the reply longer
_CODE_REACH = 120             # an excerpt runs on this far to finish a command it ended inside
_ROW_BYTES = 250              # about what a card's labels (id, title, keywords, flags) take in a reply
_LONG_CARD_WORDS = 150        # A card over this is named in the save reply as one to split. One card,
                              # one point: a card is matched, replaced and handed over as a unit.
                              # Measured, same fifteen facts and nine questions: one card of 3,100
                              # characters, three of about 1,000, fifteen of about 210 scored the same
                              # fact 0.10, 0.36 and 0.52 when each card was read whole. Reading by
                              # sentence (see _PIECE_LIMIT) recovers the match; it does not make a long
                              # card cheaper to send or possible to replace one point at a time
_PIN_SATURATION_MIN = 8       # warn about pins only once there are enough cards for it to matter
_PIN_SATURATION_RATIO = 0.5   # ...and at least this share of current cards is pinned
_IMPORT_DEFAULT_SECTIONS = ("gotcha", "rule", "convention", "decision", "command", "build", "test",
                            "setup", "how to", "how-to", "learned", "tooling", "git", "quality",
                            "process", "workflow", "known issue", "way of working", "ways of working")
_IMPORT_MAX_BYTES = 1_000_000  # import_notes(): refuse anything bigger than a big instruction file
_IMPORT_MIN_CHARS = 40         # ...and skip list items too short to be a rule
_IMPORT_PREVIEW = 8            # titles shown back so the agent can sanity-check before applying
_CLOSEST_K = 3                # when NOTHING is relevant, show only a few, clearly labelled closest
# The relevance BAR (see DumbMemory._relevance). Field report, 2026-09-29: "it returns about a
# quarter of the store for any question and always says it matched" — 7 to 15 cards of ~50, about
# half on topic. Cause, measured on two real stores: a card passed for MENTIONING one query word
# anywhere in its body ("run" appears somewhere in 8 of 22 cards). These set what counts instead.
_BAR_BODY_WEIGHT = 0.5        # a query word only in a card's BODY is a mention: half a topical match
_BAR_SUPPORT_SHARE = 2 / 3    # weak word evidence must be backed by meaning >= this share of
                              # relevance_floor (0.45 -> 0.30) whenever the embedder is live
_BAR_STANDOUT_SHARE = 0.75    # A card that is clearly the BEST match by meaning passes a little under
_BAR_STANDOUT_GAP = 0.10      # the floor: at this share of it or more, and ahead of every other current
_BAR_STANDOUT_MIN_CARDS = 5   # card by this much. Measured on three labelled stores (106 cards, 91
                              # answerable questions, 45 off-topic or chat lines): a reworded question
                              # often puts the right card first at 0.34-0.44 with nothing else near
                              # it, and the fixed floor called that a miss. With this rule 69 of 91
                              # were answered against 61, no wrong card was let through and no
                              # off-topic line matched (their best score was 0.29). Too few cards and
                              # "ahead of the rest" means nothing, so small stores are left alone.
_MEANING_LONG_WORDS = 120     # the embedding model reads a limited length of text (256 word pieces
                              # for the default model). A longer card had its title and keywords cut
                              # off, because they came last: measured 0.10 against 0.34 for the same
                              # card. Past this many words they go first.
# A SECOND LOOK, SENTENCE BY SENTENCE, WHEN NOTHING PASSED. One vector has to stand for
# everything a card says, and the model stops reading after 256 word pieces (about 200 words).
# Measured with the model the product uses: the same fifteen facts as one 3,100-character card
# answered 3 of 9 questions (the model had read 38% of it), as fifteen cards 8 of 9; on three
# labelled stores with the facts stored one, four, six, twelve and forty to a card, 39, 22, 13, 7
# and 5 of 61 reworded questions.
# The first build read every card a sentence at a time and let a sentence's score stand in for
# the card's everywhere: in the order of the cards and in every way over the bar. A review ran
# that on a project of 150 long cards that mention each other's subjects: 14.7 cards a question
# where 9.8 had come back, 40% of them on the subject where 74% had been, the first recall five
# times the work. One matching sentence says a card MENTIONS the subject, which is what the bar
# exists to tell from being about it.
# So the order and the usual test go by the whole card, as they always have, and sentences are
# read only when NO card passed: when the reply would otherwise be "nothing stored is about
# this". Then the closest long cards are read a sentence at a time, and the one card whose best
# sentence is the closest of all is handed over, if that sentence clears the pass mark with
# room to spare: marked as found that way, with the sentence. Each number below was chosen by
# measurement (699 such recalls on eleven stores, 370 off-topic lines among them):
#   * the sentence must score ``_SENTENCE_MARGIN`` over the pass mark. There are many more
#     sentences than cards, so more of them pass by accident. At the pass mark itself 128
#     answers were found, 27 wrong cards handed over and 5 off-topic lines answered; at 0.10
#     over it, 86, 4 and none.
#   * only the ``_SENTENCE_LOOK`` closest long cards are read, and ``_SENTENCE_BUDGET`` sentences
#     in a session. Measured on one store of 164 long cards: the closest five within that
#     allowance found 15 answers of 61, the closest ten with no allowance 16, every long card
#     18; reading every card also answered an off-topic line by a sentence, which five and ten
#     did not. On the smaller labelled stores five and ten gave the same answers. With no
#     limit a review counted 6,086 texts handed to the model over 140 questions that found
#     nothing, on 300 long cards, where the published version handed it 280.
#   * a card of ``_SENTENCE_CARD_WORDS`` words or fewer is left alone: one vector covers it, and
#     its short sentences are what matched by accident (five of six cards handed over on stores
#     of short cards were wrong).
#   * a sentence is read without the card's title in front: with it, a weak sentence under a
#     title that suits the question passed.
_SENTENCE_ROOM = 1            # recall(): cards handed over on the strength of one sentence
_SENTENCE_MARGIN = 0.10       # ...which has to clear the pass mark by this much
_SENTENCE_LOOK = 5            # ...among this many of the closest long cards
_SENTENCE_BUDGET = 2000       # sentences read in one session; after that, only the cards already read
_SENTENCE_CARD_WORDS = 40     # ...a long card being one of more than this many words
_SENTENCE_CARDS_HELD = 1000   # cards whose sentences stay in memory; the first read are dropped first
_PIECE_MIN_WORDS = 4          # a shorter sentence ("Note:", "e.g.") joins the one after it
_PIECE_MAX_WORDS = 80         # a longer one (a list, a block of code) is read in overlapping windows
_PIECE_WINDOW = 60            # ...of this many words,
_PIECE_STEP = 40              # ...each starting this many words after the last
_PIECE_LIMIT = 40             # most parts one card is read in; past it, sentences are grouped
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])|\n+")
_BAR_KEYWORD_ONLY = 0.5       # no embedder to back it up: body-only evidence must cover this much
_BAR_UBIQUITY_MIN_CARDS = 8   # a word on the title/keywords of MORE THAN HALF the cards (a
_BAR_UBIQUITY_SHARE = 0.5     # project's own name) tells cards apart from nothing. Half, not a
                              # third: in a store with two big subjects each one's name sits on
                              # ~50% of the cards and is exactly what a question is asking about
_RELATED_MAX = 3              # store_signals(): titles of existing cards on the same subject
_RELATED_BATCH_MAX = 5        # ...only for a hand-written batch, never a bulk import
_UNCONSULTED_NAMED = 5        # the imbalance note NAMES this many unread cards, closest first
_ORIENT_RULES_MAX = 12        # first reply of a session: titles of the standing rules, no bodies
_FOLD_KEEP_IMPORTANCE = 0.7   # a fold-batch card with its OWN importance this high, or recalled
_FOLD_KEEP_USES = 2           # this often, is flagged as standing reference, not silently archived
_BAR_COMMON_SHARE = 0.25      # a word on the title/keywords of more than a quarter of the cards (a
                              # person's name, "decision") cannot carry a match on its own: field
                              # report 2026-10-02: a first name sat on 30% of the titles and carried matches
_FOLD_MIN_AGE_HOURS = 6       # please_summarise never folds a card younger than this. Field report
                              # 2026-10-02: the batch held a decision saved seconds earlier, and two
                              # cards written at 10:14 were archived at 11:49
_SUMMARY_KEYWORDS_SHOWN = 15  # a summary's manifest shows its 15 most shared keywords (they carried
                              # 54 to 80 each, ~3,000 chars on every recall); all are kept for search
_POLICY_STALE_DAYS = 7        # before_you_start asks whether the role is still right after this long

# The generic "what a project scope usually needs answered" slot schema. Each slot -> the
# trigger terms that count a card as FILLING it. An agent can replace this per scope for its role
# (configure(knowledge_slots={...})). Kept simple on purpose: a slot is filled if a current fact card
# mentions any trigger term (substring over title/content/keywords). It's a first cut at surfacing the
# unknown-unknowns — "you have no card about the DELIVERABLE" — not a semantic classifier.
_DEFAULT_KNOWLEDGE_SLOTS = {
    "audience": ["audience", "who for", "who is it for", "stakeholder", "user", "customer", "reader"],
    "deliverable": ["deliverable", "deliver", "demo", "ship", "output", "artefact", "artifact",
                    "what we're building", "what we are building"],
    "deadline": ["deadline", "due", "by when", "timeline", "launch date", "ship date", "when is it"],
    "success_criteria": ["success", "criteria", "done when", "acceptance", "goal", "definition of done",
                         "what good looks like"],
    "constraints": ["constraint", "must not", "budget", "limit", "requirement", "non-negotiable"],
}

# The engine knobs an agent may set at runtime via configure() — name -> caster. These control the
# lifecycle (decay/capacity), what stays pinned, and how retrieval weighs its signals. importance_policy
# and wiki_link are handled separately (dict / bool). Anything not here is not agent-settable.
_CONFIGURABLE = {
    "decay_half_life": float, "hot_cap": int, "cards_per_summary": int, "pin_threshold": float,
    "behavioural_pin_boost": float, "usage_boost": float, "usage_boost_cap": float,
    "dedup_threshold": float, "lex_weight": float, "entity_weight": float, "recency_weight": float,
    "wiki_link_sim": float, "narrow_k": int, "broad_k": int, "relevance_floor": float, "relevance_coverage": float,
    "trust_weight": float, "retire_after_failures": int, "fold_min_age_hours": float,
    "wiki_surface_sim": float,
}


# A run of letters or digits that are not Latin: Greek, Cyrillic, Arabic, Hebrew, Hindi, Thai, Chinese,
# Japanese, Korean, and digits written in another script. Accented Latin letters are Latin (French,
# German, Polish, Vietnamese), and so are the signs written with it: µ, ª, º, ², ³, ½.
_OTHER_SCRIPT = re.compile("[^\\W_a-zA-Z0-9\u00aa\u00b2\u00b3\u00b5\u00b9\u00ba\u00bc-\u024f\u1e00-\u1eff]+")


# Sane ranges for the runtime dials — configure() casts freely, so a nonsensical value (a weaker
# agent setting cards_per_summary=0, a negative hot_cap, a >1 weight) must be clamped, not stored raw
# where it would crash a later op or silently break the lifecycle.
_MIN_ONE = {"hot_cap", "cards_per_summary", "narrow_k", "broad_k", "retire_after_failures"}
_UNIT = {"dedup_threshold", "lex_weight", "entity_weight", "recency_weight",
         "trust_weight", "behavioural_pin_boost", "usage_boost", "wiki_link_sim",
         "relevance_floor", "relevance_coverage", "wiki_surface_sim"}
# pin_threshold is compared against a card's UNCAPPED importance, which can exceed 1.0 when
# boosts stack (base + behavioural + usage + policy + trust). So it is NOT a [0,1] unit dial — it may
# go above 1.0 to be more selective (and split cards a bad policy pinned). Ceiling comfortably above
# the max stacked importance (~2.2); a value that high just means "nothing derives a pin".
_PIN_THRESHOLD_MAX = 5.0
# The pass mark for meaning cannot go lower than this. At 0 every card tested clears the bar, so a
# chat line ("ok") came back with fifteen cards under the words "these cards are about your query"
# (found by review, 2026-12-26). Measured on three labelled stores, 102 cards and 45 off-topic or
# chat lines: none of the 45 got a card at 0.30, five did at 0.25, 28 at 0.15 and all 45 at 0.05.
_RELEVANCE_FLOOR_MIN = 0.30
# Dials that act only while matching by meaning is on. Without a working embedder the bar goes by
# words alone, so setting one of these changes nothing, and the reply has to say so.
_NEEDS_MEANING = ("relevance_floor", "wiki_link_sim", "wiki_surface_sim")
_NO_EFFECT_NOW = ("Saved, but it changes nothing at present: matching by meaning is off, and this "
                  "setting only acts when it is on. Until then words alone decide what clears the "
                  "bar. Tell the user.")


def _clamp_dial(key, val):
    if key in _MIN_ONE and val is not None:
        return max(1, int(val))
    if key == "relevance_floor" and val is not None:
        return min(1.0, max(_RELEVANCE_FLOOR_MIN, float(val)))
    if key in _UNIT and val is not None:
        return min(1.0, max(0.0, float(val)))
    if key == "pin_threshold" and val is not None:
        return min(_PIN_THRESHOLD_MAX, max(0.0, float(val)))
    if key == "decay_half_life" and val is not None:
        return max(1.0, float(val))
    if key == "fold_min_age_hours" and val is not None:
        return min(168.0, max(0.0, float(val)))           # 0 = fold at once, at most a week
    return val


def _now_iso() -> str:
    """Wall-clock ISO timestamp: stamps when a card was stored and last used (episodic time +
    staleness), and when the role settings were set."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _age_days(ts: str, now=None) -> Optional[float]:
    if not ts:
        return None
    try:
        from datetime import datetime, timezone
        when = datetime.fromisoformat(ts)
        now = now or datetime.now(timezone.utc)
        return (now - when).total_seconds() / 86400.0
    except Exception:
        return None


# (The key guard lives in ``guard.py``.)


def _verify_note(s: Signal) -> Optional[str]:
    """A 'verify before acting' marker for a volatile fact. A decision or external fact can
    be freshly written, pinned, and already WRONG (the decider changed their mind, the third party moved)
    — decay never catches that, because it's an age problem and this is a dependency problem. So on
    recall we flag it, with the date it was written, so the agent hedges instead of asserting. Invariant
    and unclassified facts get nothing (unchanged behaviour)."""
    notes = []
    v = getattr(s, "volatility", None)
    when = f", written {s.created_at[:10]}" if getattr(s, "created_at", "") else ""
    if v in ("decision", "external"):
        why = ("a decision that holds only until it's changed" if v == "decision"
               else "external — a third party (a service, another person) gets a vote")
        notes.append(f"[verify before acting — {v}{when}: {why}. Confirm it's still true before "
                     f"you rely on it.]")
    elif v is None and _is_labelable(s):
        # "everything should have a label". A fact with none is not known to be safe, so
        # it reads as unverified until someone says what it depends on (relabel).
        notes.append(f"[unlabelled{when}: no volatility set, so it is not known whether this can "
                     f"change — treat as unverified; relabel([id], volatility=...) to fix.]")
    if getattr(s, "basis", None) == "assumed":
        # The card that held "the CI emails had stopped" was labelled; it held the agent's own
        # conclusion. A label for WHAT a fact depends on cannot flag HOW it was known.
        notes.append(f"[assumed{when}: a conclusion the agent drew, not something seen or told. "
                     f"Check it before you rely on it.]")
    return " ".join(notes) if notes else None


def _is_labelable(s: Signal) -> bool:
    """Only ordinary fact cards take labels: not behavioural notes, summaries or context cards."""
    return s.kind == "fact" and s.title not in (_SUMMARY_TITLE, _CONTEXT_TITLE)


def _missing_labels(s: Signal) -> list:
    """Which of the two labels a fact card lacks (empty for a fully labelled card)."""
    if not _is_labelable(s):
        return []
    return [name for name, val in (("volatility", getattr(s, "volatility", None)),
                                   ("basis", getattr(s, "basis", None))) if not val]


_SENTENCE_STOPS = (". ", "! ", "? ", ".\n", "!\n", "?\n", "\n", "。", "！", "？")
_FENCE = "```"
_FENCE_LINE = re.compile(r"(?m)^[ \t]*(`{3,}|~{3,})")       # a line that opens or closes a block of code


def _word_end(text: str, floor: int, limit: int) -> int:
    """Where a cut can fall between words, at or before ``limit``."""
    gap = max(text.rfind(ch, floor, limit) for ch in (" ", "\t"))
    if gap >= floor:
        return gap
    comma = max(text.rfind(ch, floor, limit) for ch in ("、", "，", "；"))
    if comma >= floor:
        return comma + 1
    # No gap in the last third: one long run, a web address or a path. Leave it out whole
    # sooner than stop in the middle of it, where it would read as complete.
    gap = max(text.rfind(ch, limit // 3, limit) for ch in (" ", "\t", "\n"))
    if gap >= limit // 3:
        return gap
    # No gap anywhere near. Writing that has none between words (Japanese, Thai) is cut where
    # the count falls: there is nowhere better. A run of plain letters and digits (base64, a
    # minified file) is one thing, and part of it is worse than none: no excerpt.
    return limit if ord(text[limit - 1]) > 127 or ord(text[limit]) > 127 else -1


def _outside_code(text: str, cut: int, limit: int) -> int:
    """A cut that fell inside code moves to the code's end when that is near, and otherwise to
    before its start: half a command is worse than none. Covers `inline code` and fenced blocks."""
    blocks = [(m.start(1), m.end(1)) for m in _FENCE_LINE.finditer(text)]
    fences = [a for a, _ in blocks]
    marks = fences
    width = len(_FENCE)
    if len([f for f in fences if f < cut]) % 2 == 0:       # not in a block: look at inline code
        fenced = {i for a, b in blocks for i in range(a, b)}
        marks = [i for i, ch in enumerate(text) if ch == "`" and i not in fenced]
        width = 1
    opened = [m for m in marks if m < cut]
    if len(opened) % 2 == 0:
        return cut
    start = opened[-1]
    later = [m for m in marks if m >= cut]
    end = later[0] + width if later else -1
    if 0 < end <= cut + _CODE_REACH:
        return end
    if start >= limit // 3:
        return start
    return end if end > 0 else cut                         # the code IS the card: all of it


def _whole(value, default: int) -> int:
    """A whole number that was sent, or ``default`` when what was sent is not one."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):         # nothing, a word, or a number without end
        return default


def _nbytes(text: str) -> int:
    """Bytes of ``text`` as it goes down the pipe. Half an emoji (a lone surrogate, which JSON
    can carry) has no UTF-8 form: counted strictly it stopped recall and the briefing dead."""
    return len(text.encode("utf-8", "surrogatepass"))


def _word_count(text: str) -> int:
    """About how many words a text holds. Text written without spaces (Japanese, Chinese) has
    few or none to count, so where the pieces between spaces run past 20 characters on
    average, six characters stand for a word."""
    text = text or ""
    words = len(text.split())
    return max(words, len(text) // 6) if words and len(text) / words > 20 else words


def _snip(text: str, limit: int = _EXCERPT) -> str:
    """Shorten ``text`` to about ``limit`` chars. It ends at a sentence where one finishes in the
    last third, otherwise between words, and never inside code, so a command ("run `make test
    PYTEST_ARGS=-x`") is shown whole or not at all. Field report: recall cut card bodies
    mid-sentence, so "what command do I run" needed a second call. Review, 2026-12-26: a command
    that ran more than 120 characters past the cut was left open, and text with no spaces (a web
    address, Japanese) was cut wherever the count fell."""
    if len(text) <= limit:
        return text
    floor = limit - limit // 3
    stop = max(text.rfind(mark, floor, limit) for mark in _SENTENCE_STOPS)
    cut = stop + 1 if stop >= floor else _word_end(text, floor, limit)    # +1 keeps the full stop
    if cut < 0:
        return text                                       # nowhere to stop: all of it, or its name
    cut = _outside_code(text, cut, limit)
    if cut >= len(text):
        return text
    return text[:cut].rstrip() + "…"


_SHORTENED_NOTE = ("{n} of these are SHORTENED to keep this reply a safe size: they are listed under "
                   "'shortened' with how much of each is missing. get([id]) returns a card whole — "
                   "read it that way before you rely on a shortened one. ")
_NOT_SENT = ('[not sent: this reply is at its size limit. get(["{id}"]) returns this card whole. '
             'Read it before you rely on it.]')


_FIRST_RUN_APPROACH = {
    "do": "infer -> apply -> tell -> offer to adjust",
    "detail": ("Work out a sensible setup from what you can see — the project, the tools in use, what "
               "the user asked you to do — apply it, then tell the user in ONE line what you chose and "
               "that they can change any of it. That is the default. Ask a question only when you "
               "genuinely cannot infer the answer; first_run_questions are the menu of choices, not a "
               "script to read out. Field report: the questions were 'a lot for someone who just wants "
               "to start', and inferring-then-telling felt like the right default."),
}


def _manifest(s: Signal) -> dict:
    """The sharp, cheap card the agent routes over — no full content, no embedding."""
    man = {"id": s.signal_id, "title": s.title,
           "keywords": [k if len(k) <= _KEYWORD_SHOWN else k[:_KEYWORD_SHOWN] + "…" for k in list(s.keywords or [])[:_KEYWORDS_SHOWN]],
           "kind": s.kind, "older": bool(s.superseded_by)}
    if len(s.keywords or []) > _KEYWORDS_SHOWN:            # one card with 6,000 keywords made every
        man["keywords_total"] = len(s.keywords)            # reply that carried it 90,000 bytes
    # Only carry validation evidence when it EXISTS — an unvalidated card's manifest is
    # byte-for-byte what it was before the feature, so routing/token cost is unchanged by default.
    if getattr(s, "has_outcome_evidence", False):
        man.update(trust=round(s.trust, 3), wins=s.wins, fails=s.fails)
        if getattr(s, "retired", False):
            man["retired"] = True
    # Volatility marker — only when the agent classified the fact, so an unclassified card's
    # manifest is unchanged. 'verify' flags a decision/external fact the agent should re-check on use.
    if getattr(s, "volatility", None):
        man["volatility"] = s.volatility
        if s.volatility in ("decision", "external"):
            man["verify"] = True
    if getattr(s, "basis", None):
        man["basis"] = s.basis
        if s.basis == "assumed":
            man["verify"] = True
    missing = _missing_labels(s)
    if missing:
        man["unlabelled"] = missing
        if "volatility" in missing:
            man["verify"] = True
    return man


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# Coverage questions (summarise / order events / reason across sessions) need MANY cards; precise
# questions get distracted by them. Depth is inferred from the QUESTION WORDING.
_BREADTH_HINTS = (
    "summar", "what order", "order in which", "order did", "chronolog", "sequence", "timeline",
    "first to last", "evolve", "over the course", "over time", "across", "overall", "all the",
    "everything", "each time", "how did", "progress", "how many", "list ",
)


def wants_breadth(query: str) -> bool:
    q = (query or "").lower()
    return any(h in q for h in _BREADTH_HINTS)


# --- temporal reasoning: entity matching (the 3rd retrieval signal) + time awareness -----------
# The hybrid ranker fuses cosine (meaning) + IDF-keyword (lexical) + ENTITY overlap. Entities are the
# specific handles a temporal/precise question keys on — proper nouns, versions, and dates. Separately,
# cards are time-ordered (by any date they carry, else insertion order) so "what order / before / after
# / most recent" questions can be answered by REASONING over the sequence, not just recalling a fact.


_ORDER_HINTS = ("what order", "in order", "order did", "order in which", "sequence", "chronolog",
                "timeline", "first to last", "step by step", "what happened after", "list the steps")
_RECENCY_HINTS = ("most recent", "latest", "currently", "right now", "as of now", "current ",
                  "these days", "nowadays", "last thing", "recently", "up to date")
_TEMPORAL_HINTS = _ORDER_HINTS + _RECENCY_HINTS + (
    "before", "after", "prior", "earlier", "later", "when did", "when i", "since ", "until ",
    "how long", "over time", "evolve", "changed from", "used to", "back then", "first ", "last ")


def wants_ordering(query: str) -> bool:
    q = (query or "").lower()
    return any(h in q for h in _ORDER_HINTS)


def wants_recency(query: str) -> bool:
    q = (query or "").lower()
    return any(h in q for h in _RECENCY_HINTS)


def wants_temporal(query: str) -> bool:
    q = (query or "").lower()
    return any(h in q for h in _TEMPORAL_HINTS)


def _from_disk(fn):
    """Start a call from what the memory file holds NOW. Two sessions on one project share the
    file, and each used to work from the copy it read when it started: it did not see what the
    other had saved, and its next save wrote its old copy of every card back, which undid a pin,
    a reported outcome or a replacement made in the other session and brought a deleted card
    back. Only the outermost call reloads: by then nothing in memory is unsaved."""
    import functools

    @functools.wraps(fn)
    def call(self, *args, **kwargs):
        depth = getattr(self, "_call_depth", 0)
        if depth == 0:
            self._catch_up()
        self._call_depth = depth + 1
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._call_depth = depth
    return call


def _role_words(value) -> list:
    """The kinds or keywords of a role. A list of words, which is what is asked for, is taken as
    it stands; a bare word is one word; anything else is read as the text it can be."""
    if isinstance(value, (list, tuple, set, frozenset)) and all(isinstance(v, str) for v in value):
        return list(value)
    return _list_of(value)


class DumbMemory:
    def __init__(self, store=None, hot_cap: int = 60, cards_per_summary: int = 10,
                 dedup_threshold: float = 0.6, embedder=None, narrow_k: int = 30,
                 broad_k: Optional[int] = None, lex_weight: float = 0.6,
                 pin_threshold: float = 0.85, behavioural_pin_boost: float = 0.2,
                 usage_boost: float = 0.05, usage_boost_cap: float = 0.3,
                 decay_half_life: float = 150.0,
                 entity_weight: float = 0.3, recency_weight: float = 0.2,
                 importance_policy: Optional[dict] = None,
                 wiki_link: bool = False, wiki_link_sim: float = 0.86,
                 wiki_surface_sim: float = 0.75, wiki_tok_overlap: float = 0.2,
                 wiki_surface_floor: float = 0.35, wiki_surface_overlap: float = 0.5,
                 trust_weight: float = 0.4, retire_after_failures: int = 3,
                 relevance_floor: float = 0.45, relevance_coverage: float = 0.3,
                 fold_min_age_hours: Optional[float] = None):
        self.store = store or KeywordStore()
        # please_summarise never folds a card younger than this (a lifecycle dial: locked in
        # guided). None = the module default, read at construction so tests can lower it.
        self.fold_min_age_hours = (_FOLD_MIN_AGE_HOURS if fold_min_age_hours is None
                                   else float(fold_min_age_hours))
        self.salience = SalienceFilter()
        self.hot_cap = hot_cap
        self.cards_per_summary = cards_per_summary
        self.dedup_threshold = dedup_threshold
        # Optional on-device embedder: narrows candidates() to the top ``narrow_k`` most relevant
        # cards for FREE (local, no API) so the agent routes over a focused shortlist, not the whole
        # index — the "dumb server on local embeddings" config. None = agent sees every manifest.
        self.embedder = embedder
        # An embedder OBJECT can exist and still be unusable: LocalEmbedder loads its ~90MB model
        # lazily on the first embed() call, so a machine that is offline, behind a proxy/firewall, or
        # simply running for the first time with no internet fails HERE — not at construction. Before
        # this flag that raised on EVERY recall (memory broken, not degraded) and re-attempted the
        # download each time. The first failure is recorded, the meaning term is dropped for the rest
        # of the process, and ranking carries on with keywords + entities (see _embed / _rank_mode).
        self._embed_failed: Optional[str] = None
        # OBSERVABILITY (review finding 8): "are agents actually using this?" was the most important
        # question about the product and it was answerable only by anecdote. Counted per process so
        # the agent can tell the USER in one line — they cannot see tool calls.
        self._session = {"reads": 0, "writes": 0}
        # WRITE/READ IMBALANCE. The failure this product exists to fix is memory that gets written
        # to and never read. A reminder at session start is read once and forgotten; this counter
        # rides back on a store result — a payload the agent is already reading — at the exact
        # moment the imbalance is true. Same lever that fixed the skipped importance_policy.
        self._stores_since_recall = 0
        # ...but ONLY nag when memory holds something the agent has NOT seen this session. Cards
        # this process wrote are already in the agent's context, so recalling them is ceremony —
        # "right in principle, wrong in a single long session" (field report). Cards from earlier
        # sessions, or from other agents on a shared scope, are the ones worth consulting.
        self._written_this_session: set = set()
        self.narrow_k = narrow_k
        # Dynamic k: coverage-style questions retrieve ``broad_k`` cards instead of ``narrow_k``
        # (default 2x). Precise questions stay tight. None -> 2 * narrow_k.
        self.broad_k = broad_k if broad_k is not None else narrow_k * 2
        self._embed_ok = False  # the embedder has answered at least once in this process
        self._aside_told = None   # the copy of a damaged memory file a save reply has named
        self._text_made = None    # {(card id, limit): text} while one reply is being sized, else None
        self._held = {}           # {(card id, state): bytes} for the reply being sized
        self._settings_aside = None   # {"copy", "why"} when the settings file could not be read
        self._file_adjusted = {}  # dials whose value in the settings file was out of range
        self._emb_cache = {}   # signal_id -> vector (lazy; local embed is ~5ms/card on an M2)
        self._piece_cache = {}  # signal_id -> [(sentence, vector)] (see _SENTENCE_ROOM); made at the
                                # first recall that needs them, never at a save
        self._asked = (None, None)  # the last question and its vector: one recall asks for it four times
        self._sentences_read = 0    # sentences handed to the model this session (see _SENTENCE_BUDGET)
        # Hybrid retrieval: ranking = cosine + lex_weight * (IDF-weighted keyword overlap). Embedding
        # gets the gist; the lexical term nails EXACT entity/date identity — a query naming "translation
        # API" or "sprint review" pulls those specific cards up even when generic words (sprint,
        # deadline, api) make everything look similar. IDF downweights the common words automatically.
        self.lex_weight = lex_weight
        self._changed = {}     # id(new card) -> stored cards it nearly copies but does not repeat
        self._pin_carried = [] # this save's replacements that took over a hand-set pin
        self._pin_applied = [] # cards already stored that this save pinned
        self._already = []     # cards already stored that made this save's copy unnecessary
        self._revived = []     # (new pinned card, its archived copy): stored afresh, copy marked older
        self._idf = None       # token -> idf (lazy, over the whole store)
        self._idf_stamp = None  # the store this table was built from (see _ensure_idf)
        self._tok_cache = {}   # signal_id -> token set
        self._bar_cache = {}   # signal_id -> what the relevance bar reads off a card (see _bar_card)
        self._policy_set_at = None   # when importance_policy was last set by configure (persisted)
        # ENTITY signal (the 3rd retrieval signal): + entity_weight * (fraction of the query's
        # entities the card names). Entities = proper nouns / versions / dates — the exact handles a
        # precise or temporal question turns on, so the card actually naming "Railway"/"2026-03" wins.
        # RECENCY: for "latest / most recent / currently" questions, + recency_weight * how new the card
        # is (insertion order). Ordering questions ("what order / before / after") don't reweight — the
        # picked cards are returned time-SORTED instead (see recall_context), so the agent reasons over
        # a real timeline. Both default modest; set to 0 to disable.
        self.entity_weight = entity_weight
        self.recency_weight = recency_weight
        self._ent_cache = {}   # signal_id -> entity token set
        # PINS: important cards that must never be summarised/archived. A card is pinned if it is
        # explicitly pinned OR its EFFECTIVE importance clears pin_threshold. Effective importance =
        # the card's base importance + a boost for behavioural/procedural notes (tool choices,
        # preferences, corrective notes — "how you work") + a usage boost (a card that keeps getting
        # retrieved is important, regardless of age — recency != importance). So staples survive
        # decay, and things you actually use resist it. Pins still UPDATE via versioning (supersede).
        self.pin_threshold = pin_threshold
        self.behavioural_pin_boost = behavioural_pin_boost
        self.usage_boost = usage_boost
        self.usage_boost_cap = usage_boost_cap
        self._access = {}      # signal_id -> times retrieved (drives the usage boost)
        # PROCEDURAL VALIDATION GATES: a card that's been reported worked/failed on reuse
        # is re-weighted by its derived trust, and one that fails `retire_after_failures` times IN A
        # ROW leaves the hot path (kept + drillable — never deleted, same rule as decay/archive).
        self.trust_weight = trust_weight
        self.retire_after_failures = retire_after_failures
        # RELEVANCE BAR. Ranking sorts; it never asks whether ANYTHING is actually about the query.
        # Field report: a search for "change impact when a new asset arrives" returned cards about
        # sabotage runners and test harnesses, labelled "relevant". Returning the top of a bad list
        # as though it answered the question trains an agent to skim recall results — the exact
        # failure this product exists to fix. A card clears the bar if it shares a meaningful token
        # or an entity with the query (hard topical evidence), or, with a live embedder, meets
        # `relevance_floor` on meaning alone. Nothing clears it -> matched:false and the cards are
        # labelled CLOSEST, not relevant.
        self.relevance_floor = _clamp_dial("relevance_floor", relevance_floor)
        # 0.3 admits one-of-three ("changing the deploy pipeline" vs a deploy card) while still
        # rejecting the measured off-topic cases, which land at 0.0 now that question words are
        # stopwords. Set deliberately at the 1/3 boundary, not rounded up past it.
        self.relevance_coverage = relevance_coverage
        # HALF-LIFE DECAY (wires the formerly-dead decay.py): a card's base importance FADES with age
        # (exponential, half at `decay_half_life` age-units). Decay picks WHICH card folds (lowest
        # time-decayed importance), capacity picks WHEN. Age = position from newest: the
        # number of newer cards, not wall-clock time. Behavioural/usage boosts + explicit pins do
        # NOT fade — so old-but-used or old-but-pinned staples survive; old-unused-unimportant sinks.
        from signal_engine.decay import DecayModel
        self.decay_half_life = decay_half_life              # configurable dial (kept in sync with _decay)
        self._decay = DecayModel(half_life=decay_half_life)
        # ENTITY-CANONICAL "WIKI-LOOP" (OKF-style; OFF by default here, the memory server turns it on). When ON
        # and an embedder is present, store_signals matches each NEW fact to existing cards by MEANING
        # (local-embedding cosine + a shared salient token), so a *changed value* for the same fact
        # ("Fly.io" -> "Railway") — which lexical dedup misses and a cold agent won't flag — is caught.
        # It SURFACES 'possible_supersedes' for an agent to confirm AND auto-links in place only when the
        # match is very high-confidence (cosine >= wiki_link_sim, unambiguous). Supersede is
        # non-destructive (old kept [older]) so a rare wrong link loses nothing. Needs NO system prompt:
        # the conversation's own meaning is the signal -> it holds in the cold case.
        self.wiki_link = wiki_link
        self.wiki_link_sim = wiki_link_sim
        self.wiki_surface_sim = wiki_surface_sim
        self.wiki_tok_overlap = wiki_tok_overlap
        # A changed value ("Fly.io"->"Railway") drops embedding cosine (the entity dominates the short
        # string), so cosine ALONE misses same-fact updates. Also surface when cosine is moderate AND
        # the salient-token overlap is high (same topic) — caught for the agent to confirm. Auto-merge
        # stays cosine-only strict (wiki_link_sim) so a wrong auto-link is still very unlikely.
        self.wiki_surface_floor = wiki_surface_floor
        self.wiki_surface_overlap = wiki_surface_overlap
        # IMPORTANCE POLICY (agent-set): what THIS agent's role weights up —
        # {"boost_kinds":[...], "boost_keywords":[...], "boost":0..1, "persona":"..."}. Applied in
        # effective_importance, so a role change re-weights every card live (no re-score pass needed).
        # Set at runtime via configure(); persisted to a sidecar so a restart / a peer sharing the
        # scope inherits it. This is how an agent OWNS its memory policy, not just its cards.
        self.importance_policy = dict(importance_policy or {})
        # Expected knowledge slots for THIS scope: the question-shaped things a project
        # usually needs answered (audience / deliverable / deadline / …). None -> the generic defaults;
        # an agent can set a role-specific schema via configure(knowledge_slots=...). knowledge_gaps()
        # reports which slots are still EMPTY — attacking the unknown-unknowns retrieval never can.
        self.knowledge_slots = None
        # Lockable dials — the USER's authority over the agent. A SOFT lock (configure lock=[...],
        # persisted, agent-removable via unlock) stops accidental drift; SIGNAL_MEMORY_LOCK (env) is
        # a HARD lock the agent can never change or lift. So the user sets policy — directly or by
        # instructing the agent — then freezes it, and further changes are refused.
        import os as _os
        self._locked: set = set()
        self._hard_locked: set = self._parse_lock(_os.getenv("SIGNAL_MEMORY_LOCK"))
        self._hard_values: dict = self._parse_lock_values(_os.getenv("SIGNAL_MEMORY_LOCK"))
        self._lock_unknown = sorted({name for name, _ in self._lock_entries(_os.getenv("SIGNAL_MEMORY_LOCK"))
                                     if name not in self._LOCKABLE and name not in ("autonomy", "all")})
        self._lock_ignored: dict = {}     # saved values the outside lock overrode at load
        # AUTONOMY: "guided" (default) — the lifecycle dials (decay, capacity, batch size, pins,
        # retrieval weights) are LOCKED, so memory behaves predictably and the agent works within it
        # (still stores/recalls/pins-per-card/supersedes/summarises-when-asked/cleans up). "auto" —
        # full self-management: the agent may retune every dial on the fly and drive its own lifecycle
        # from its evaluation of how it's doing. importance_policy (the role's priorities) stays open in
        # both. SIGNAL_MEMORY_AUTONOMY sets the default; hard-lock "autonomy" to forbid the switch.
        self.autonomy: str = (_os.getenv("SIGNAL_MEMORY_AUTONOMY", "guided") or "guided").lower()
        if self.autonomy not in ("guided", "auto"):
            self.autonomy = "guided"
        self._load_config()                                # sidecar overrides defaults if present

    # -- write path (agent has already EXTRACTED; server just curates + stores) --------------

    def _to_signal(self, d) -> Optional[Signal]:
        """A card from what was sent, already in plain form (``_plain_card``): every text field
        is text and every list a list of texts, whatever was sent."""
        if isinstance(d, Signal):
            return d
        text = lambda key: d.get(key) or ""                             # noqa: E731
        if (text("kind") or "fact").lower() == "behavioural":
            # Both texts are kept. A note sent with a description AND content used to lose the
            # content without a word.
            desc = " ".join(dict.fromkeys(t for t in (text("description"), text("content")) if t))
            # A behavioural signal must carry at least one behavioural field; if the agent gave none,
            # fall back to putting the description in `interaction` so the note is kept, not dropped.
            fields = {f: text(f) or None for f in ("sentiment", "friction", "tool_choice", "interaction")}
            if not any(fields.values()):
                fields["interaction"] = desc or (text("title") or "note")
            return behavioural_signal(title=text("title") or "note", description=desc,
                                      keywords=d.get("keywords") or [],
                                      importance_base=d.get("importance", 0.5),
                                      pinned=bool(d.get("pinned")), **fields)
        content = text("content")
        if not content:
            return None
        return fact_signal(title=(text("title") or content)[:80], content=content,
                           description=text("description"), keywords=d.get("keywords") or [],
                           importance_base=d.get("importance", 0.5), pinned=bool(d.get("pinned")),
                           volatility=d.get("volatility") or None,   # invariant|decision|external
                           basis=d.get("basis") or None)             # seen|told|assumed

    def _dedup(self, signals):
        # Each existing/candidate fact -> (word set, distinctive-identifier set, keyword set). A drop
        # needs high word overlap AND matching identifiers AND compatible keywords — so a differing
        # filename/version/port/number (distinctive) OR a differing entity tag (keywords name the
        # subject, e.g. [auth] vs [payments]) keeps the fact. Prose restatements — no identifiers,
        # and keywords that are equal or a subset (refinement, not a conflict) — still collapse.
        #
        # A near-copy is only a copy if it SAYS the same thing. One that swaps a word, reorders the
        # words or adds a "not" (``_detail_changed``) is kept, and noted in ``self._changed`` so the
        # save reply can offer the card it resembles as a likely replacement.
        def _feat(s):
            # ``_words`` reads Latin letters and digits only, so two things are kept beside
            # them. ``other``: what the text says in any other script, run by run. Two cards
            # are a copy only if that is the same in both: two Japanese cards that both said
            # "API" and "30" used to be one card. Where it IS the same (or there is none) the
            # published check decides, so an English card with "CO₂" or "μs" in it is
            # compared as it always was. ``whole``: the text itself, for a card with no Latin
            # words at all, where only the same text is a copy (an exact repeat used to be
            # stored again). Three earlier rules each lost something: comparing the other
            # script's letters called a card with a "not" added a copy; "the same text, spacing
            # aside" refused a card that differed by one space, which in Korean or Russian is
            # another sentence; and treating any card with one foreign letter as foreign lost
            # the published check for it (reviews, 2026-12-27). Worked out ONCE for a card,
            # here: asked of every pair it made a save of thousands read each text thousands
            # of times.
            txt = s.content or s.title
            words = _words(txt)
            runs = _OTHER_SCRIPT.findall(txt.lower())
            whole = None if words else " ".join(txt.lower().split())
            # Keywords without the space round them: a save keeps them so now, and a card an
            # earlier version wrote holds them as typed. Typed "deploy " both times, the card
            # was stored twice where the published version saw a copy.
            kws = frozenset(k.strip() if isinstance(k, str) else k for k in (s.keywords or []))
            return words, _distinctive(txt), kws, (" ".join(runs), whole, frozenset(runs))
        existing = [(_feat(s), s) for s in self.store.all_signals()
                    if s.is_fact and s.is_current and s.title != _SUMMARY_TITLE]
        kept, self._changed, threshold = [], {}, self.dedup_threshold
        for s in signals:
            if s.is_fact:
                w, d, k, o = _feat(s)
                copy = None
                for (ew, ed, ek, eo), old in existing:
                    # Three independent tests, the cheapest first, written out here: this line
                    # runs once for every pair of cards, twelve million times for a save of
                    # five thousand.
                    if d != ed or not (k <= ek or ek <= k):    # compatible entities (subset), not a clash
                        continue
                    if o[0] != eo[0]:
                        # They differ in what another script says: never a copy. A CHANGE, and
                        # offered as one, if they are alike in the rest (the Latin words and
                        # the other script's runs counted together): "The owner is 王伟" then
                        # "The owner is 李娜". The published check read the Latin words alone
                        # and dropped that second card as a repeat.
                        # Offered, too, wherever the published check offered it (the Latin
                        # words alone alike, and a detail of them changed).
                        if old.signal_id and not (w.isdisjoint(ew) and o[2].isdisjoint(eo[2])):
                            both, either = len(w & ew), len(w | ew)
                            if (both + len(o[2] & eo[2]) >= threshold * (either + len(o[2] | eo[2]))
                                    or (both and both >= threshold * either
                                        and _detail_changed(s.content or s.title, old.content or old.title))):
                                self._changed.setdefault(id(s), []).append(old)
                        continue
                    if w and ew:
                        if len(w & ew) / len(w | ew) < threshold:
                            continue
                    elif w or ew or o[1] != eo[1]:             # no Latin words: only the same text
                        continue
                    if _detail_changed(s.content or s.title, old.content or old.title):
                        if old.signal_id:                      # a stored card, not one from this batch
                            self._changed.setdefault(id(s), []).append(old)
                        continue
                    copy = old
                    break
                if copy is not None and not self._revive(s, copy):
                    if not self._pin_existing(s, copy) and copy.signal_id:
                        self._already.append(copy)             # so "stored: 0" names what it found
                    continue
                existing.append(((w, d, k, o), s))
            kept.append(s)
        return kept

    def _hot(self):
        # Facts AND behavioural cards are hot/retrievable; only summaries + archived are excluded.
        # (Was `s.is_fact` — which silently dropped behavioural signals from candidates()/recall_context,
        # making preferences/corrections write-only. Caught live in a round-trip through another agent host.)
        # `retired` leaves the hot path on the same terms as `archived`: kept + drillable,
        # just not offered as current guidance — a procedure that keeps failing shouldn't be replayed.
        return [s for s in self.store.all_signals()
                if not s.archived and not s.retired
                and s.title not in (_SUMMARY_TITLE, _CONTEXT_TITLE)]

    def _summaries(self):
        return [s for s in self.store.all_signals() if s.title == _SUMMARY_TITLE]

    def store_signals(self, signals) -> dict:
        """Curate (dedup + salience) + store agent-extracted signals. A signal may carry
        ``"supersedes": [old_ids]`` — when the agent CORRECTS or ENHANCES an earlier fact, the old
        cards are annotated ``[older]`` (kept + drillable, never deleted) so current memory stays
        clean. If the hot tier is now over cap, returns a 'please_summarise' instruction."""
        self._session["writes"] += 1
        self._pin_carried, self._pin_applied, self._already, self._revived = [], [], [], []
        self._pin_dropped = []
        built, supersedes, sup_ids = [], [], set()
        if isinstance(signals, str):                       # some hosts hand a list over as its JSON text
            try:
                signals = json.loads(signals)
            except ValueError:
                signals = [signals]
        if not isinstance(signals, (list, tuple)):         # one card, sent without its list
            signals = [] if signals is None else [signals]
        # CREDENTIAL GUARD — enforced, not merely instructed. Runs before anything is built or
        # written, so a secret never reaches the store, the embedder, or the JSON file on disk.
        # One card that cannot be read is named in the reply and the others are still stored.
        signals, redacted, unread = self._scrub(signals)
        empty = []
        for d in signals:
            try:
                s = self._to_signal(d)
            except Exception:                              # whatever it was, it is not a card
                unread.append(d)
                continue
            if s is None:
                empty.append(d)                            # a fact with no content: said below
                continue
            built.append(s)
            sup = d.get("supersedes") if isinstance(d, dict) else None
            if sup:
                supersedes.append((s, list(sup)))
                sup_ids.add(id(s))
        sifted = self.salience.filter(built)
        salient = sifted.kept
        # An explicit supersede is a stated correction -> bypass dedup so a similarly-worded update
        # still lands (lexical dedup can't tell a restatement from a changed value); dedup the rest.
        kept = self._dedup([s for s in salient if id(s) not in sup_ids]) + \
            [s for s in salient if id(s) in sup_ids]
        prior = ([s for s in self.store.all_signals()          # snapshot BEFORE add (wiki-loop targets)
                  if s.is_fact and s.is_current and s.title != _SUMMARY_TITLE]
                 if self.wiki_link and self.embedder else [])
        # Re-storing a card that is ALREADY stored, now with supersedes, is how an agent confirms a
        # 'possible_supersedes' or 'related' hint. An explicit supersede bypasses dedup (above), so
        # that used to leave two identical current cards. The LINK is what was asked for.
        confirmed, kept, supersedes = self._confirm_on_existing(kept, supersedes)
        now = _now_iso()
        for s in kept:
            if not getattr(s, "created_at", ""):
                s.created_at = now                             # episodic time (auto-stamped on store)
        self.store.add(kept)                                   # assigns signal_ids
        self._written_this_session.update(x.signal_id for x in kept)
        if self._pin_applied:
            self._persist([o for o, _ in self._pin_applied])
        n_sup = confirmed + self._apply_supersedes(
            supersedes + [(new, [old.signal_id]) for new, old in self._revived], {id(s) for s in kept})
        self._stores_since_recall += 1
        result = {"stored": len(kept)}
        aside = getattr(self.store, "set_aside", None)
        if aside and aside.get("copy") != self._aside_told:
            # Said on the save that wrote over the file, not left for the next briefing.
            self._aside_told = aside["copy"]
            result["memory_file"] = (f"The memory file {aside['why']}. A copy of it as it stood is "
                                     f"at {aside['copy']}. Tell the user.")
        unseen = self._unconsulted()
        if self._stores_since_recall >= _IMBALANCE_AFTER and unseen:
            n = len(unseen)
            # NAMED, closest to what was just stored first: "you have 16 unread cards" is a number
            # to ignore, a title is something to go and read (field report, 2026-09-29).
            about = self._subject_of(kept)
            named = (self._rank(about, unseen) if about else unseen)[:_UNCONSULTED_NAMED]
            names = "; ".join(f"'{(x.title or '').strip()[:60]}'" for x in named if x.title)
            result["imbalance"] = (
                f"Since your last recall: {self._stores_since_recall} stores, 0 recalls — and "
                f"{n} card{'s' if n != 1 else ''} from earlier sessions (or other agents) that you "
                f"have not consulted"
                + (f", including {names}" + (f" (+{n - len(named)} more)" if n > len(named) else "")
                   if names else "")
                + ". Writing without reading is the same as not having memory. "
                "Call recall(...) before your next answer that turns on what the user wants, "
                "prefers, or already decided.")
        result.update(self._pin_saturation_note())
        # Every fact carries both labels. A save without them is stored (refusing would
        # lose the note) and named here, where the agent is already reading, with the one call
        # that fixes it. Until then recall shows the card as unverified.
        unlabelled = [{"id": s.signal_id, "title": s.title, "missing": _missing_labels(s)}
                      for s in kept if _missing_labels(s)]
        if unlabelled:
            result["unlabelled"] = unlabelled[:_UNLABELLED_NAMED]
            if len(unlabelled) > _UNLABELLED_NAMED:        # 400 of them made a reply of 60,000 bytes
                result["unlabelled_more"] = len(unlabelled) - _UNLABELLED_NAMED
            result["unlabelled_note"] = (
                "Every fact needs two labels: volatility (what it depends on: invariant | decision "
                "| external) and basis (how you know it: seen = you observed it, told = the user or "
                "a document said so, assumed = you concluded it). Set them now with "
                "relabel(ids, volatility=..., basis=...) and include both in future store_signals "
                "calls. Until then recall shows these cards as unverified.")
        if not self.importance_policy:
            # Persists on every write until it is set. The single most-skipped step in testing: an
            # agent reads guidance(), answers the dial questions, and never comes back to the policy.
            result["setup_incomplete"] = (
                "No importance_policy is set for this scope, so I cannot weight anything for your "
                "role — everything is stored flat. Call configure(importance_policy={persona, "
                "boost_kinds, boost_keywords}) now; it works in guided mode too.")
        if redacted:
            result["redacted"] = redacted
            result["warning"] = (
                "A credential was found in what you tried to store and has been REDACTED before "
                "saving — memory is a plain file on disk and cards outlive this session. The rest of "
                "the card was kept. Store the fact and where the secret lives, never its value, and "
                "tell the user this happened.")
        if n_sup:
            result["superseded"] = n_sup
        if self.wiki_link and self.embedder:                   # entity-canonical: same fact -> update in place
            wiki = self._wiki_link(kept, prior, {id(s) for s in kept if id(s) in sup_ids})
            if wiki.get("auto_superseded"):
                result["auto_superseded"] = wiki["auto_superseded"]
            if wiki.get("possible_supersedes"):
                result["possible_supersedes"] = wiki["possible_supersedes"]
                result["supersede_note"] = (
                    "'likely replaces' = the same fact with a new value: confirm by re-storing "
                    "with supersedes:[id]. 'same topic' = shares the subject, probably NOT a "
                    "replacement: link it only if the value genuinely changed.")
        # A near-copy with a detail changed (see ``_dedup``) is offered as a likely replacement even
        # with no embedder: this is the one supersede hint keyword search can give.
        taken = {a["old"] for a in result.get("auto_superseded") or []}
        for s in kept:
            for old in self._changed.get(id(s), []):
                offers = result.setdefault("possible_supersedes", {}).setdefault(s.signal_id, [])
                if old.signal_id in taken or not old.is_current or any(o["id"] == old.signal_id for o in offers):
                    continue
                offers.append({"id": old.signal_id, "title": old.title, "match": "same sentence, one detail changed"})
            if result.get("possible_supersedes", {}).get(s.signal_id) == []:
                del result["possible_supersedes"][s.signal_id]
        if result.get("possible_supersedes") == {}:
            del result["possible_supersedes"]
        if result.get("possible_supersedes") and "supersede_note" not in result:
            result["supersede_note"] = (
                "'same sentence, one detail changed' = nearly word for word a card already stored, "
                "with part of it replaced, added, removed, reordered or negated. If the new card "
                "replaces it, store it again with supersedes:[id]; if both are true, leave them.")
        self._changed = {}
        if empty:
            # A fact with its text under another name (or none) was skipped and the reply was a
            # bare "stored: 0" (review, 2026-12-26).
            result["no_content"] = [{"title": str(d.get("title") or "(no title)")[:80]}
                                    for d in empty[:_ALREADY_NAMED] if isinstance(d, dict)]
            if len(empty) > _ALREADY_NAMED:
                result["no_content_more"] = len(empty) - _ALREADY_NAMED
            result["no_content_note"] = (
                "Not stored: a fact needs its text in 'content'. Send these again with the "
                "fact's own words in 'content'.")
        if unread:
            def sent(d) -> str:
                # Named by its title, read with the same care as the card: a title nested a
                # thousand deep failed the whole save from here, after the card was set aside.
                try:
                    return _redact_secrets(_text_of(d.get("title") if isinstance(d, dict) else d)[:80])[0] or "(nothing)"
                except Exception:
                    return "(a card that could not be read)"
            result["not_read"] = [{"sent": sent(d)} for d in unread[:_ALREADY_NAMED]]
            if len(unread) > _ALREADY_NAMED:
                result["not_read_more"] = len(unread) - _ALREADY_NAMED
            result["not_read_note"] = (
                "Not stored: these could not be read as cards. A card is an object with kind, "
                "title and content (text). The other cards in this call were handled as usual.")
        long_ones = [s for s in kept if s.is_fact and _word_count(s.content) > _LONG_CARD_WORDS]
        if long_ones:
            # Said here, where the assistant is already reading, and never by refusing or
            # cutting: the card is stored whole. The split is the assistant's to make; this
            # server has no model to make it with.
            result["long_cards"] = [{"id": s.signal_id, "title": s.title, "words": _word_count(s.content),
                                     **({"pinned": True} if self.is_pinned(s) else {})}
                                    for s in long_ones[:_ALREADY_NAMED]]
            if len(long_ones) > _ALREADY_NAMED:
                result["long_cards_more"] = len(long_ones) - _ALREADY_NAMED
            result["long_cards_note"] = (
                f"Stored whole. These are over {_LONG_CARD_WORDS} words. A card is matched, replaced "
                "and handed over as one unit, so one that holds several points is harder to find "
                "by any one of them and cannot be updated a point at a time. If one of these holds "
                "more than one point, store each point as its own card, in the same call, each with "
                "supersedes:[that id]" + (" and pinned:true" if any(self.is_pinned(s) for s in long_ones) else "")
                + ". The long card is kept as the older version. If it is one point told at "
                "length, leave it.")
        if sifted.dropped:
            # The last save that stored nothing without saying why.
            result["not_stored"] = [{"title": d.signal.title, "importance": round(float(d.signal.importance_base or 0.0), 2)}
                                    for d in sifted.dropped[:_ALREADY_NAMED]]
            if len(sifted.dropped) > _ALREADY_NAMED:
                result["not_stored_more"] = len(sifted.dropped) - _ALREADY_NAMED
            result["not_stored_note"] = (
                f"Scored under {self.salience.threshold:g}, the least a card needs to be kept, so "
                "these were not stored. Store one again with a higher importance if it is worth "
                "remembering.")
        pinned_now = [{"id": o.signal_id, "title": o.title} for o, was_stored in self._pin_applied if was_stored]
        if pinned_now:
            result["pinned_existing"] = pinned_now
            result["pinned_note"] = (
                "This was already in memory, so no new card was stored. The card that was there "
                "is now pinned as a standing rule and will not be folded away. unpin(ids) "
                "reverses this.")
        if self._already:
            seen, named = set(), []
            for o in self._already:
                if o.signal_id not in seen:
                    seen.add(o.signal_id)
                    entry = {"id": o.signal_id, "title": o.title}
                    if self.is_pinned(o):
                        entry["pinned"] = True             # already a standing rule: nothing to add
                    named.append(entry)
            result["already_stored"] = named[:_ALREADY_NAMED]
            if len(named) > _ALREADY_NAMED:
                result["already_stored_more"] = len(named) - _ALREADY_NAMED
            result["already_stored_note"] = (
                "Memory already holds this, so nothing was stored or changed. To change the fact, "
                "store the new text with supersedes:[id]. To make it a standing rule, store it "
                "with pinned:true.")
        if self._pin_dropped:
            result["pin_not_kept"] = self._pin_dropped
            result["pin_not_kept_note"] = (
                "The card named under 'names' was a standing rule, and this card is NOT one: 'why' "
                "says what happened. If it should always apply, store it again with pinned:true.")
        if self._pin_carried:
            # Said in the reply, where the assistant is already reading: it did not ask for a pin
            # on the new card, so it has to be told there is one and how to take it off.
            result["pin_kept"] = self._pin_carried
            result["pin_note"] = (
                "The card replaced here was pinned as a standing rule, so the card that replaces "
                "it is pinned too. If it should no longer always apply, unpin(ids).")
        # EVERY WRITE IS ALSO A READ (field report, 2026-09-29). An agent that never recalls still
        # reads its save replies, so the reply names what memory already holds on the same subject.
        # Titles only — full text would take a 13-char reply to ~2,250 — and behind the same
        # relevance bar as recall, so an unrelated store adds nothing.
        already = {o["id"] for v in (result.get("possible_supersedes") or {}).values() for o in v}
        already |= {a["old"] for a in result.get("auto_superseded") or []}
        related = self._related(kept, already)
        if related:
            result["related"] = related
            result["related_note"] = (
                "Already in memory on the same subject (titles only; get([id]) for the text). If "
                "your new card REPLACES one of these, store it again with supersedes:[that id] — "
                "that links the two and does not make a second copy. These titles are not a "
                "recall and do not count as one.")
        batches = self.overflow_batches()                      # pins-protected, importance-ordered
        if batches:
            batch = batches[0]
            # Ids and titles only (field report 2026-10-02: the full cards made this reply 7,700 to
            # 11,500 chars every time). The text is one get(source_ids) away, read only when
            # summarising — not carried on a save reply that is mostly about something else.
            result["please_summarise"] = self._fold_request(batch)
        return result

    def _fold_request(self, batch) -> dict:
        """The 'please_summarise' payload: ids and titles (never the text — field report 2026-10-02),
        plus, per card, what the agent needs to judge it. Field report (Oct 2026): a fold archived the
        foundational "where things live" card — old, general, rarely recalled, so its decayed
        importance was the lowest in the tier, which is exactly what the fold selects. The agent
        could not tell, and nothing said leaving a card out was allowed (it always was: whatever is
        not passed to store_summary stays hot). Now each card carries its own importance, uses and
        age; standing-reference lookalikes are listed under 'consider_keeping'. The engine does not
        decide for the agent — pins stay explicit."""
        cards, keep = [], []
        for s in batch:
            uses = self._access.get(s.signal_id, 0)
            age = _age_days(getattr(s, "created_at", "") or "")
            card = {"id": s.signal_id, "title": s.title,
                    "importance": round(float(s.importance_base or 0.0), 2), "uses": uses,
                    "age_days": (round(age, 1) if age is not None else None)}
            if (s.importance_base or 0.0) >= _FOLD_KEEP_IMPORTANCE or uses >= _FOLD_KEEP_USES:
                keep.append(s.signal_id)
                card["looks_like_reference"] = True
            cards.append(card)
        out = {
            "instruction": ("Memory is over capacity. Read these cards with get(source_ids), "
                            "summarise them into one concise paragraph, then call "
                            "store_summary(text, source_ids). They are archived, not deleted: "
                            "kept, and reachable through the summary. You may LEAVE IDS OUT of "
                            "source_ids: anything left out stays hot and is offered again later."),
            "cards": cards,
            "source_ids": [s.signal_id for s in batch],
        }
        if keep:
            out["consider_keeping"] = keep
            out["consider_keeping_note"] = (
                f"{len(keep)} card(s) look like standing reference (importance >= "
                f"{_FOLD_KEEP_IMPORTANCE} or recalled {_FOLD_KEEP_USES}+ times): where things live, "
                "how to run the project. A fresh session reads these first. Either leave them out "
                "of source_ids, or make them permanent: re-store with pinned:true and "
                "supersedes:[id]. Do not fold a card you would want on day one.")
        return out

    @staticmethod
    def _subject_of(cards) -> str:
        """What a batch of cards is about, as a query: their titles and keywords."""
        return " ".join(filter(None, (
            " ".join(filter(None, [s.title, " ".join(s.keywords or [])])) for s in cards))).strip()

    def _related(self, kept, exclude_ids=()) -> list:
        """Up to ``_RELATED_MAX`` current cards about the same subject as the cards just stored:
        [{"id", "title"}], best first. Judged by the relevance bar on each new card's title and
        keywords. It does not touch usage, the read counters or the imbalance count — a title in a
        save reply is not a read. Skipped for a batch over ``_RELATED_BATCH_MAX`` (a bulk import
        would rank the whole store once per card to report nothing anyone reads)."""
        if not kept or len(kept) > _RELATED_BATCH_MAX:
            return []
        skip = {s.signal_id for s in kept} | set(exclude_ids or ())
        pool = [x for x in self._hot()
                if getattr(x, "is_current", True) and x.signal_id not in skip]
        if not pool:
            return []
        found = {}
        for s in kept:
            q = self._subject_of([s])
            if not q:
                continue
            rel = self._relevance(q, pool)
            hits = [x for x in self._rank(q, pool) if rel.get(x.signal_id, {}).get("relevant")]
            for pos, x in enumerate(hits[:_RELATED_MAX]):
                if pos < found.get(x.signal_id, (pos + 1, None))[0]:
                    found[x.signal_id] = (pos, x)
        best = sorted(found.values(), key=lambda t: t[0])[:_RELATED_MAX]
        return [{"id": x.signal_id, "title": x.title} for _, x in best]

    def standing_rule_titles(self) -> dict:
        """The pinned rules for this scope as TITLES — what the first reply of a session carries,
        so an agent that never asks still learns which rules exist. Bodies stay one call away
        (before_you_start / get): full text would take the first reply from ~3,700 to ~9,300
        chars on this repo's own store, and a reply that long is how setup got skipped."""
        pinned = [x for x in self._hot() if self.is_pinned(x) and x.is_current and x.title]
        # A behaviour note's title is kept whole, whatever its length, and this list rides on the
        # first reply of ANY tool: with one pinned note titled in 70,000 characters, the first
        # get of a session was 73,000 characters long and had room for one card of the two asked
        # for. A name is 120 characters of the title; the card is one call away.
        return {"rules": [{"id": x.signal_id, "title": x.title if len(x.title) <= 120 else x.title[:117] + "..."}
                          for x in pinned[:_ORIENT_RULES_MAX]],
                "more": max(0, len(pinned) - _ORIENT_RULES_MAX)}

    def relabel(self, ids, volatility: Optional[str] = None, basis: Optional[str] = None) -> dict:
        """Set the labels on cards that are already stored, without touching their content.
        ``volatility``: invariant | decision | external — what the fact depends on. ``basis``: seen |
        told | assumed — how the agent knows it. Either may be omitted to leave it as it is. Works on
        any fact card by id, current or [older] or archived; behavioural notes, summaries and context
        cards take no labels. Returns {relabelled, skipped, unknown, rejected, unlabelled_remaining}."""
        from signal_engine.signal import BASES, VOLATILITIES, normalise_basis, normalise_volatility
        rejected = {}

        def label(value):
            # A label is one word. Anything else sent in its place is read as text, and said
            # back in brief: it used to be an error, or the whole of what was sent.
            return value if value is None or isinstance(value, str) else _text_of(value)

        def said(value) -> str:
            return repr(_redact_secrets(value[:60])[0] + ("…" if len(value) > 60 else ""))
        volatility, basis = label(volatility), label(basis)
        if volatility is not None and normalise_volatility(volatility) is None:
            rejected["volatility"] = f"{said(volatility)} is not one of {list(VOLATILITIES)}"
        if basis is not None and normalise_basis(basis) is None:
            rejected["basis"] = f"{said(basis)} is not one of {list(BASES)}"
        want_v, want_b = normalise_volatility(volatility), normalise_basis(basis)
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        changed, skipped, unknown = [], [], []
        for i in [str(x) for x in (ids or [])]:
            s = by_id.get(i)
            if s is None:
                unknown.append(i)
            elif not _is_labelable(s):
                skipped.append(i)
            else:
                if want_v:
                    s.volatility = want_v
                if want_b:
                    s.basis = want_b
                if want_v or want_b:
                    changed.append(s)
        if changed:
            if hasattr(self.store, "update_many"):
                self.store.update_many(changed)
            else:
                for s in changed:
                    self.store.update(s)
        remaining = sum(1 for s in self._hot() if s.is_current and _missing_labels(s))
        return {"relabelled": len(changed), "skipped": skipped, "unknown": unknown,
                "rejected": rejected, "unlabelled_remaining": remaining}

    def _scrub(self, signals):
        """Take in what was sent: returns (cards in plain form, what the guard found, what could
        not be read as a card).

        Each card is read by the key guard AS IT WAS SENT (``_redact_any``: every string,
        however deep, and anything held under a key that names a secret), then put into plain
        form (``_plain_card``), and what that made into text is read again as text. Redacts rather
        than refusing, so the useful fact around the secret survives: a refused card loses
        "deploy with railway up" along with the token. One card that cannot be taken in (an
        object nested a thousand deep, say) is set aside and the others go on."""
        out, report, unread = [], [], []
        for d in signals:
            try:
                if isinstance(d, Signal):
                    hits, title = self._scrub_signal(d), d.title
                elif isinstance(d, dict):
                    sent, hits = _redact_any(d)
                    d = _plain_card(sent)
                    for field, value in d.items():
                        # Read again only what was MADE into text here. A field that was text
                        # already has been read once, and reading every card twice doubled
                        # the cost of a save.
                        was = sent.get(field)
                        if (was.strip() == value) if (isinstance(was, str) and isinstance(value, str)) else (was == value):
                            continue
                        d[field], more = _redact_any(value)
                        hits = hits + more
                    title = d.get("title", "")
                else:
                    unread.append(d)
                    continue
            except Exception:                              # whatever it was, it is not a card
                unread.append(d)
                continue
            if hits:
                report.append({"title": str(title or "")[:60], "found": sorted(set(hits))})
            out.append(d)
        return out, report, unread

    _LINK_FIELDS = ("kind", "signal_id", "superseded_by", "source_ids")   # structure, never text

    @classmethod
    def _scrub_signal(cls, s: Signal) -> list:
        """The same guard for a card that arrives as an object (the Python API): every text field
        and keyword. Cleaned IN PLACE, because the object handed over is the one the store keeps
        and stamps with its id. Returns what was found."""
        import dataclasses
        hits = []
        for f in dataclasses.fields(s):
            if f.name in cls._LINK_FIELDS:
                continue
            clean, found = _redact_any(getattr(s, f.name))
            if found:
                setattr(s, f.name, clean)
                hits += found
        return hits

    def _pin_existing(self, new, old) -> bool:
        """"Pin that", said about a card the memory already holds. The assistant is told to store
        the card again with ``pinned: true``. That copy is dropped as a duplicate, so the pin has
        to land on the card that stays. It used to land nowhere: the reply said ``stored: 0`` and
        nothing was pinned, also after ``unpin``, whose own text says this call pins a card again.
        An explicit pin outranks an earlier unpin, because it is the later instruction."""
        if not getattr(new, "pinned", False):
            return False
        if getattr(old, "pinned", False) and not getattr(old, "no_pin", False):
            return False                                   # already a standing rule
        old.pinned, old.no_pin = True, False
        if getattr(old, "retired", False):
            # A standing rule is never retired. Pinned where it lay, a retired card answered
            # "pinned" and then appeared in no briefing and no recall (review, 2026-12-26).
            old.retired = False
        self._pin_applied.append((old, bool(old.signal_id)))
        return True

    def _revive(self, new, old) -> bool:
        """A pin asked for on a card that was folded away. A pin means "keep this to hand", so
        the pinned copy is stored afresh and the archived one becomes its older version, kept
        under its summary as before. Pinning the archived card where it lies would leave a
        standing rule that no briefing shows."""
        if getattr(new, "pinned", False) and getattr(old, "archived", False) and old.signal_id:
            self._revived.append((new, old))
            return True
        return False

    def _carry_pin(self, old, new) -> bool:
        """A card that replaces a hand-pinned card is pinned too. A pin set by hand means "this
        always applies"; the same rule in new words, or with a new value, is still that rule,
        and nothing told the memory otherwise. Without this a standing rule silently stopped
        being one the moment it was saved again: the old card is no longer current, so it is no
        longer pinned, and the new card never carried the flag. Only a pin set by hand travels.
        A pin derived from a score follows the new card's own score. ``unpin`` takes it off."""
        if (getattr(old, "pinned", False) and not getattr(old, "no_pin", False)
                and not getattr(new, "pinned", False) and not getattr(new, "no_pin", False)):
            new.pinned = True
            self._pin_carried.append({"id": new.signal_id, "replaces": old.signal_id})
            return True
        return False

    def _confirm_on_existing(self, kept, supersedes):
        """A new card that carries ``supersedes`` and is word-for-word a card ALREADY current in
        the store is a confirmation, not a new fact: mark the named old cards superseded by the
        card that is already there and do not add a second copy. Returns (links made, the cards
        still to add, the supersedes still to apply)."""
        if not supersedes:
            return 0, kept, supersedes

        def key(s):
            return (s.kind, " ".join((s.title or "").lower().split()),
                    " ".join((s.content or "").lower().split()))

        everything = self.store.all_signals()
        by_id = {s.signal_id: s for s in everything}
        current = {}
        for s in everything:
            if s.is_current and not s.archived:
                current.setdefault(key(s), s)
        kept_ids = {id(s) for s in kept}
        changed, left, drop = [], [], set()
        for new_sig, old_ids in supersedes:
            twin = current.get(key(new_sig))
            if twin is None or id(new_sig) not in kept_ids:
                left.append((new_sig, old_ids))
                continue
            did = self._pin_existing(new_sig, twin)       # written after the add, with the others
            for oid in old_ids:
                old = by_id.get(oid)
                if old is not None and old.signal_id != twin.signal_id and old.is_current:
                    old.superseded_by = twin.signal_id
                    changed.append(old)
                    did = True
                    if self._carry_pin(old, twin):
                        changed.append(twin)
            if not did:
                self._already.append(twin)                 # nothing to link, nothing to pin
            drop.add(id(new_sig))
        if changed:
            if hasattr(self.store, "update_many"):
                self.store.update_many(changed)
            else:
                for s in changed:
                    self.store.update(s)
        links = sum(1 for s in changed if s.superseded_by)
        return links, [s for s in kept if id(s) not in drop], left

    def _apply_supersedes(self, supersedes, kept_ids) -> int:
        """Mark each named old card superseded_by the surviving new card (agent-driven, no LLM).
        The old card becomes not-current -> shown '[older]', decays first, loses auto-pin — but is
        kept and drillable. Skipped if the new card was deduped away (no real change happened)."""
        if not supersedes:
            return 0
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        changed, replaced_now = [], set()
        for new_sig, old_ids in supersedes:
            if id(new_sig) not in kept_ids:
                continue
            for oid in old_ids:
                old = by_id.get(oid)
                if old is not None and old.title in (_SUMMARY_TITLE, _CONTEXT_TITLE):
                    continue                                   # a summary or an agent profile is not a card to replace
                if old is not None and old.signal_id != new_sig.signal_id and old.is_current:
                    was_rule = self.is_pinned(old)             # asked before it stops being current
                    old.superseded_by = new_sig.signal_id
                    changed.append(old)
                    replaced_now.add(oid)
                    if self._carry_pin(old, new_sig):
                        changed.append(new_sig)
                    elif was_rule and not self.is_pinned(new_sig):
                        # A rule that was a rule by its importance, replaced by a card that scores
                        # lower: it left the briefing without a word.
                        self._pin_dropped.append({"id": new_sig.signal_id, "names": oid,
                                                  "why": "the card it replaces was a standing rule by its "
                                                         "importance, and this one scores lower"})
                elif old is not None and oid in replaced_now and self._carry_pin(old, new_sig):
                    # One card split into several in one call: each part names the card it came
                    # from. The first takes its place; the rest are parts of the same rule, so
                    # a hand-set pin goes to them as well.
                    changed.append(new_sig)
                elif (old is not None and not old.is_current and getattr(old, "pinned", False)
                      and not getattr(old, "no_pin", False) and not getattr(new_sig, "pinned", False)
                      and by_id.get(old.superseded_by) is not None and self.is_pinned(by_id[old.superseded_by])):
                    # Named in a LATER call: the rule already has its replacement, and that card
                    # has the pin (if it has since been unpinned there is nothing to say). This
                    # one gets none, and the reply says so: a split over two calls lost the pin
                    # on its second part without a word.
                    self._pin_dropped.append({"id": new_sig.signal_id, "names": oid,
                                              "replaced_by": old.superseded_by,
                                              "why": "the rule already has its replacement, which has the pin"})
        if changed:
            if hasattr(self.store, "update_many"):
                self.store.update_many(changed)
            else:
                for s in changed:
                    self.store.update(s)
        return len(replaced_now)                           # cards replaced, not cards written

    def _salient_tokens(self, s: Signal):
        toks = self._tok_cache.get(s.signal_id)
        if toks is None:
            toks = self._tok_cache[s.signal_id] = _tokens(self._embed_text(s))
        return toks

    def _embed(self, texts):
        """Embed via the local embedder, or return None when it isn't usable.

        The model downloads lazily on first use, so 'the embedder is configured' and 'the embedder
        works' are different things — offline, behind a firewall, or on a first run with no internet,
        this is where it breaks. One failure disables the meaning term for this process (recorded in
        ``_embed_failed``) instead of raising on every call, so search degrades to keyword + entity
        ranking rather than dying. ``ranked`` then reports "keyword" and the error is surfaced."""
        if not self.embedder or self._embed_failed:
            return None
        try:
            # Half an emoji (a lone surrogate) cannot be given to the model: it failed, and one
            # such card switched matching by meaning off for every session on the project.
            vectors = self.embedder.embed([t.encode("utf-8", "replace").decode("utf-8") for t in texts])
            self._embed_ok = True
            return vectors
        except Exception as exc:                           # model download / load / runtime failure
            self._embed_failed = f"{type(exc).__name__}: {exc}"[:200]
            self._emb_cache.clear()                        # partial vectors are not comparable
            self._piece_cache.clear()
            return None

    def _check_search(self) -> None:
        """Find out whether matching by meaning can work BEFORE a reply says which search runs.
        The model loads at its first use. Until then an install whose model was never saved said
        "hybrid" in guidance and stats and offered the settings that only act with it; after the
        first search all three changed (review, 2026-12-26). The first fix loaded the model to
        find out, which made the first call of every session take seven seconds and 850 MB. The
        second asked the embedder whether its model was saved and believed a "no", which
        switched full search off for a model kept anywhere the question did not look (reviews,
        2026-12-27). So: an embedder that says its model is there is believed, and nothing is
        loaded; one that cannot say so is tried with one short text, as before."""
        if not self.embedder or self._embed_failed or self._embed_ok:
            return
        saved = getattr(self.embedder, "saved", None)
        if not (callable(saved) and saved()):
            self._embed(["ready"])

    def _ensure_emb(self, sigs) -> None:
        need = [s for s in sigs if s.signal_id not in self._emb_cache]
        if need:
            vecs = self._embed([self._meaning_text(s) for s in need])
            if vecs is None:
                return
            for s, v in zip(need, vecs):
                self._emb_cache[s.signal_id] = v

    def _question_vector(self, query: str):
        """The question as the model sees it, or None with matching by meaning off."""
        if not self.embedder or self._embed_failed:
            return None
        if self._asked[0] != query:
            q = self._embed([query])
            self._asked = (query, q[0] if q else None)
        return self._asked[1]

    @staticmethod
    def _body(s: Signal) -> str:
        """What a card says. A fact says it in its content. A behaviour note has no content: it
        says it in the text it was saved with and in its fields."""
        if s.is_fact:
            return s.content or ""
        said = [str(getattr(s, f, None) or "").strip()
                for f in ("description",) + tuple(Signal._BEHAVIOURAL_FIELDS)]
        return " ".join(dict.fromkeys(t for t in said if t))

    @classmethod
    def _pieces(cls, s: Signal) -> list:
        """The sentences a long card is read in besides the whole. Empty for a card short enough
        for one vector to cover, and for a card of one sentence."""
        if not _PIECE_LIMIT or _word_count(cls._body(s)) <= _SENTENCE_CARD_WORDS:
            return []
        parts, held = [], ""
        for sentence in _SENTENCE_END.split(cls._body(s)):
            sentence = sentence.strip()
            if not sentence:
                continue
            held = f"{held} {sentence}".strip()
            # Long enough to stand alone. Text written without spaces (Japanese, Chinese) has no
            # words to count, so it goes by length.
            if len(held.split()) >= _PIECE_MIN_WORDS or (" " not in held and len(held) >= 12):
                parts.append(held)
                held = ""
        if held:                                           # a short last sentence joins the one before
            if parts:
                parts[-1] = f"{parts[-1]} {held}"
            else:
                parts.append(held)
        cut = []
        for part in parts:
            words = part.split()
            if len(words) <= _PIECE_MAX_WORDS:
                cut.append(part)
                continue
            for start in range(0, len(words), _PIECE_STEP):
                cut.append(" ".join(words[start:start + _PIECE_WINDOW]))
                if start + _PIECE_WINDOW >= len(words):
                    break
        if len(cut) < 2:
            return []
        if len(cut) > _PIECE_LIMIT:
            group = -(-len(cut) // _PIECE_LIMIT)
            cut = [" ".join(cut[i:i + group]) for i in range(0, len(cut), group)]
        return cut

    def _ensure_pieces(self, sigs) -> None:
        """Read these cards a sentence at a time, once."""
        texts, whose = [], []
        for s in sigs:
            if s.signal_id in self._piece_cache:
                continue
            parts = self._pieces(s)
            if self._sentences_read + len(texts) + len(parts) > _SENTENCE_BUDGET:
                continue                                   # the session's allowance is spent: not read, not marked
            self._piece_cache[s.signal_id] = []
            for part in parts:
                texts.append(part)
                whose.append((s.signal_id, part))
        self._sentences_read += len(texts)
        if not texts:
            return
        vecs = self._embed(texts)
        if vecs is None:
            return
        for (sid, part), v in zip(whose, vecs):
            self._piece_cache[sid].append((part, array("f", v)))     # a quarter of the memory of a list
        # A sentence costs as much memory as a card. Without a limit a long session on a store of
        # long cards would end up holding every sentence of every one.
        keep = {s.signal_id for s in sigs}
        for sid in [k for k in self._piece_cache if k not in keep]:
            if len(self._piece_cache) <= _SENTENCE_CARDS_HELD:
                break
            del self._piece_cache[sid]

    def _best_sentence(self, qv, s: Signal):
        """(score, sentence) of the sentence of this card closest to the question; (0.0, "") for
        a card of one sentence."""
        best = (0.0, "")
        for part, v in self._piece_cache.get(s.signal_id, ()):
            score = _cosine(qv, v)
            if score > best[0]:
                best = (score, part)
        return best

    def _meaning_text(self, s: Signal) -> str:
        """What the embedding model is given for a card. A normal card is its ``_embed_text``
        (content, title, keywords). A LONG card puts the title and keywords first, because the
        model stops reading after a fixed length and they used to fall off the end."""
        body = s.content or ""
        if len(body.split()) <= _MEANING_LONG_WORDS:
            return self._embed_text(s)
        return " ".join(filter(None, [s.title, " ".join(s.keywords or []), body]))

    def _wiki_link(self, kept, prior, explicit_ids) -> dict:
        """Entity-canonical linking (the 'living wiki' loop). For each NEW current fact card, find
        PRIOR current fact cards that mean the SAME fact — high embedding cosine AND a shared salient
        token (topic anchor). Cards that survived lexical dedup but are semantically near-identical are
        the *changed value* case dedup can't see. SURFACE every match >= wiki_surface_sim for an agent
        to confirm; AUTO-supersede in place only when a SINGLE candidate clears wiki_link_sim with real
        token overlap (non-destructive: old kept, annotated [older], decays first). No LLM, no prompt."""
        new_cards = [s for s in kept if s.is_fact and s.is_current
                     and s.title != _SUMMARY_TITLE and id(s) not in explicit_ids]
        prior = [s for s in prior if s.is_current]
        if not new_cards or not prior:
            return {}
        self._ensure_emb(new_cards + prior)
        if self._embed_failed:                             # no vectors -> no meaning-matching to do
            return {}                                      # (storing must still succeed)
        possible, auto, used_old, repinned = {}, [], set(), []
        for s in new_cards:
            sv, stoks = self._emb_cache[s.signal_id], self._salient_tokens(s)
            scored = []
            for o in prior:
                if o.signal_id in used_old or not o.is_current or o.signal_id == s.signal_id:
                    continue
                otoks = self._salient_tokens(o)
                if not (stoks & otoks):
                    continue                                   # need a shared entity/topic anchor
                cos = _cosine(sv, self._emb_cache[o.signal_id])
                ov = _jaccard(stoks, otoks)
                # Two tiers, labelled so the agent can tell them apart (field report, Oct 2026:
                # similarity-only matches at 0.64-0.67 were offered as supersedes and were wrong
                # twice; the one at 0.79 was right). HIGH cosine = "likely replaces". MODERATE
                # cosine + heavy topic overlap = the changed-value path ("Fly.io" -> "Railway"
                # scores only ~0.46 on short strings) = "same topic" — not necessarily a
                # replacement. Similarity-only below wiki_surface_sim is not shown at all.
                if cos >= self.wiki_surface_sim:
                    scored.append((cos, ov, o, "likely replaces"))
                elif cos >= self.wiki_surface_floor and ov >= self.wiki_surface_overlap:
                    scored.append((cos, ov, o, "same topic"))
            if not scored:
                continue
            scored.sort(key=lambda t: t[0], reverse=True)
            possible[s.signal_id] = [{"id": o.signal_id, "title": o.title, "sim": round(c, 3), "match": b}
                                     for c, _, o, b in scored[:3]]
            top_cos, top_ov, top_old, _ = scored[0]
            second = scored[1][0] if len(scored) > 1 else 0.0
            if (top_cos >= self.wiki_link_sim and top_ov >= self.wiki_tok_overlap
                    and top_cos - second >= 0.03):             # unambiguous single winner only
                top_old.superseded_by = s.signal_id
                used_old.add(top_old.signal_id)
                auto.append({"new": s.signal_id, "old": top_old.signal_id, "sim": round(top_cos, 3)})
                possible.pop(s.signal_id, None)                # resolved -> drop from surfaced list
                if self._carry_pin(top_old, s):                # the memory made this link itself, so
                    repinned.append(s)                         # the memory keeps the rule standing
        if used_old:
            self._persist([o for o in prior if o.signal_id in used_old] + repinned)
        return {"possible_supersedes": possible, "auto_superseded": auto}

    def store_summary(self, text: str, source_ids: List[str], keywords=None,
                      summary_id: Optional[str] = None) -> dict:
        """Fold a batch into a summary index card (originals archived, kept, drillable). Pass
        ``summary_id`` to REFRESH an existing (stale) summary in place — after a fact inside it was
        corrected — re-generating its text from the current cards instead of leaving it stale.
        The credential guard applies here as it does to a card: a summary is written by the agent
        and lands in the same file."""
        # A summary is text. A number sent as one was written as a number, and every recall,
        # briefing and save on that project then failed (review, 2026-12-27).
        try:
            text, found = _redact_any(text)                # as it was sent: a structure is read as one
            text, more = _redact_secrets(_text_of(text).strip())
            found += more
        except Exception:                                  # nested past reading: no text
            text, found = "", []
        if keywords:
            keywords, f = _redact_any(_list_of(keywords))
            found += f
        guard = _guard_note(found)
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        # The ids a summary keeps are the ids of cards memory holds. Anything else sent in
        # their place was stored as it came, whatever it was.
        source_ids = [i for i in _list_of(source_ids) if i in by_id]
        batch = [by_id[i] for i in source_ids]
        if not text:
            return {"archived": 0, "not_stored": "A summary needs its text: nothing was folded.", **guard}
        # A pin means "keep this to hand". The memory never names a pinned card in a fold request,
        # and it does not fold one it is handed either: a rule folded by mistake left the standing
        # rules without a word.
        staying = [s for s in batch if self.is_pinned(s)]
        left = {}
        if staying:
            out = {s.signal_id for s in staying}
            batch = [s for s in batch if s.signal_id not in out]
            source_ids = [i for i in source_ids if i not in out]
            left = {"left_to_hand": [{"id": s.signal_id, "title": s.title} for s in staying],
                    "left_to_hand_note": ("Pinned cards are never folded, so these stay to hand. "
                                          "unpin(ids) first if one should fade like the rest.")}
            if not batch and not summary_id:
                return {"archived": 0, **left, **self._after_folding(), **guard}
        manifest = "; ".join((s.title or "")[:50] for s in batch)
        if keywords:
            kw = keywords
        else:                                              # most shared first, so a trimmed view
            counts = {}                                    # keeps the ones that describe the batch
            for s in batch:
                for k in (s.keywords or []):
                    counts[k] = counts.get(k, 0) + 1
            kw = sorted(counts, key=lambda k: (-counts[k], k))
        for s in batch:
            s.archived = True
        existing = by_id.get(summary_id) if summary_id else None
        if existing is not None and existing.title == _SUMMARY_TITLE:          # REFRESH in place
            existing.content, existing.description, existing.keywords = text, manifest, kw
            existing.source_ids = list(source_ids)
            self._emb_cache.pop(existing.signal_id, None)     # re-embed the refreshed text
            self._tok_cache.pop(existing.signal_id, None)
            self._bar_cache.pop(existing.signal_id, None)
            self._ent_cache.pop(existing.signal_id, None)
            self._idf = None
            self._persist(batch + [existing])
            return {"summary_id": existing.signal_id, "refreshed": True, "archived": len(batch),
                    **left, **self._after_folding(), **guard}
        summ = fact_signal(title=_SUMMARY_TITLE, content=text, description=manifest,
                           keywords=kw, importance_base=0.6)
        summ.source_ids = list(source_ids)
        self._persist(batch)
        self.store.add([summ])
        return {"summary_id": summ.signal_id, "archived": len(batch), **left, **self._after_folding(), **guard}

    def _after_folding(self) -> dict:
        """What a summary changed, in the numbers stats() reports. Field report 2026-10-02: "it said
        10 cards were archived, yet stats still shows 117 cards" — true and expected, because
        archived cards are kept, but nothing said so."""
        cards = self.store.all_signals()
        return {"active_now": len(self._hot()),
                "kept_total": len(cards),
                "note": ("Archived cards are kept, never deleted: total_cards still counts them, and "
                         "recall reaches them through the summary. 'active_now' is what recall "
                         "searches directly.")}

    def _summary_manifest(self, s: Signal) -> dict:
        """A summary's manifest with its keywords trimmed to the ``_SUMMARY_KEYWORDS_SHOWN`` most
        shared across the cards behind it. The stored card keeps every keyword for search."""
        man = _manifest(s)
        kws = list(s.keywords or [])
        if len(kws) > _SUMMARY_KEYWORDS_SHOWN:
            by_id = {x.signal_id: x for x in self.store.all_signals()}
            counts = {}
            for sid in (s.source_ids or []):
                for k in (getattr(by_id.get(sid), "keywords", None) or []):
                    counts[k] = counts.get(k, 0) + 1
            kws.sort(key=lambda k: -counts.get(k, 0))      # stable: ties keep stored order
            man["keywords"] = kws[:_SUMMARY_KEYWORDS_SHOWN]
            man["keywords_total"] = len(s.keywords or [])
        return man

    def _persist(self, sigs) -> None:
        if hasattr(self.store, "update_many"):
            self.store.update_many(sigs)               # one file write, not one per card
        else:
            for s in sigs:
                self.store.update(s)

    # -- read path (server serves STRUCTURE; the agent ROUTES) ------------------------------

    @staticmethod
    def _embed_text(s: Signal) -> str:
        """What we embed a card by: its content PLUS its keywords/title metadata. For a summary
        index card this folds the union of its cards' keywords into the routable vector, so a precise
        query surfaces the right summary — and its source_ids then drill straight to the exact card.

        A behaviour note has no content: what it says is in the text it was saved with and in its
        fields. Those were left out here, so a question put in the note's own words found nothing
        (review, 2026-12-26)."""
        return " ".join(filter(None, [DumbMemory._body(s) or s.title, s.title,
                                      " ".join(str(k) for k in (s.keywords or []))]))

    def _ensure_idf(self):
        """IDF over the whole store (lazy, cached): rare tokens (entities like 'translation',
        'fine-tuning') weigh more than common ones ('sprint', 'api', 'deadline').

        The table is only as good as the store it was built from, so it is checked before it is
        trusted. Field check, 2026-12-25: built at a session's first search and reused for the
        life of the process, it gave no weight to words that arrived later. On keyword search,
        with more than ``narrow_k`` cards, a card saved mid-session on a new subject then scored
        0 like every other card, the shortlist fell back to the OLDEST cards, and recall said
        nothing was stored about something saved minutes earlier (12 tries of 12). Meaning search
        hid it, because the cosine term still ranked the card.

        The check is the card count and the newest card's id: a save, a delete, another writer's
        cards merged in, or a reload from disk moves one of them. A change to a stored card's
        TEXT (a refreshed summary) clears the table where it happens."""
        cards = self.store.all_signals()
        stamp = (len(cards), cards[-1].signal_id if cards else None)
        if self._idf is None or stamp != self._idf_stamp:
            import math
            n = max(len(cards), 1)
            df = {}
            for s in cards:
                toks = _tokens(self._embed_text(s))
                self._tok_cache[s.signal_id] = toks
                for t in toks:
                    df[t] = df.get(t, 0) + 1
            self._idf = {t: math.log(1 + n / (1 + c)) for t, c in df.items()}
            self._idf_stamp = stamp
        return self._idf

    def _seq_index(self, s: Signal) -> int:
        """Insertion order from the signal id (``sig-N``) — the card's position on the timeline when
        no explicit date is present. Lower = older."""
        sid = getattr(s, "signal_id", "") or ""
        parts = sid.split("-")                             # "sig-<n>-<token>" -> the <n> is the order
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except ValueError:
                pass
        return 10 ** 9

    def _span(self, s: Signal):
        """(first, last): the first and the last day a card's date can be. From its text, else
        from its title. A card that gives no date happened, at the latest, on the day it was
        saved (``_saved_by``: that day as it can be anywhere, one later than its stamp): that is
        all its saving says, so it goes before a card dated after that day and is otherwise
        left where it was saved. (It was first placed ON the day it was saved, which sent
        every such card of a history written up in one sitting to the end.)"""
        return _date_span(self._body(s)) or _date_span(s.title) or ((0, 0, 0), _saved_by(s) or (9999, 12, 31))

    def _in_time_order(self, cards):
        """``cards`` as a timeline: what the texts say first, then the order they were saved in
        (``dates._time_order``)."""
        return [cards[i] for i in _time_order([self._span(s) + (self._seq_index(s),) for s in cards])]

    def _entities_of(self, s: Signal):
        e = self._ent_cache.get(s.signal_id)
        if e is None:
            e = self._ent_cache[s.signal_id] = _entities(self._embed_text(s))
        return e

    def _rank(self, query, signals):
        """Rank ``signals`` by the HYBRID score, all to ``query``:
            cosine (meaning) + lex_weight * IDF-keyword (lexical) + entity_weight * entity overlap
        and, for 'latest/most recent' questions only, + recency_weight * how new the card is. Cosine
        gives the gist; the lexical + entity terms give exact entity/date recall; recency breaks ties
        toward the current value. No API — local embedder + on-device token/entity match.

        The embedder is OPTIONAL: only the cosine term needs it. With no embedder the meaning term is
        simply 0 and the lexical + entity + recency terms rank on their own — degraded, but still a
        ranking. (It used to be gated on the embedder, so an install without one got NO ranking at all:
        candidates() handed back every card in insertion order, which puts the oldest card first and
        the answer last. With a working embedder the score is byte-identical to before.)"""
        qv = None
        if self.embedder and not self._embed_failed:
            self._ensure_emb(signals)
            qv = self._question_vector(query)              # None -> the embedder died; keyword-only
        idf = self._ensure_idf() if self.lex_weight else {}
        q_tokens = _tokens(query)
        denom = sum(idf.get(t, 0.0) for t in q_tokens) or 1.0    # normalise: fraction of query's mass
        q_ent = _entities(query) if self.entity_weight else set()
        recency = bool(self.recency_weight) and wants_recency(query)
        if recency:
            idxs = [self._seq_index(s) for s in signals]
            lo, span = min(idxs), (max(idxs) - min(idxs)) or 1

        def score(s):
            total = _cosine(qv, self._emb_cache[s.signal_id]) if qv is not None else 0.0
            if self.lex_weight:
                stoks = self._tok_cache.get(s.signal_id)
                if stoks is None:
                    stoks = self._tok_cache[s.signal_id] = _tokens(self._embed_text(s))
                lex = sum(idf.get(t, 0.0) for t in q_tokens if t in stoks) / denom
                total += self.lex_weight * lex
            if q_ent:
                cent = self._entities_of(s)
                if cent:
                    total += self.entity_weight * (len(q_ent & cent) / len(q_ent))
            if recency:
                total += self.recency_weight * ((self._seq_index(s) - lo) / span)
            if not getattr(s, "is_current", True):
                total -= 0.15          # a superseded [older] card ranks BELOW the current value it
                                       # was replaced by — so "what is X now" doesn't return the stale
                                       # answer — but stays retrievable (history / "what did I use before")
            return total

        # A tie goes to the card whose TITLE or KEYWORDS hold the question's words. Without meaning
        # every card that mentions a word scores alike, ties kept the order the cards were saved
        # in, and with 30 cards mentioning "staging" the card titled "Staging" fell off the
        # shortlist and could not come back at any limit (review, 2026-12-26). No score changes.
        units = _bar_words(query)

        def titled(s):
            return len(units & self._bar_card(s)["topic_all"]) if units else 0

        return sorted(signals, key=lambda s: (score(s), titled(s)), reverse=True)

    def _bar_card(self, s: Signal) -> dict:
        """What the relevance bar reads off one card, cached: the words of its TITLE, each KEYWORD
        as a unit (a multi-word keyword is a phrase, not a bag of words), every word of its body,
        and the identifiers in its title/keywords."""
        c = self._bar_cache.get(s.signal_id)
        if c is None:
            phrases = [p for p in (frozenset(_bar_words(k)) for k in (s.keywords or [])) if p]
            head = " ".join(filter(None, [s.title, " ".join(s.keywords or [])]))
            title = frozenset(_bar_words(s.title or ""))
            c = self._bar_cache[s.signal_id] = {
                "title": title, "phrases": phrases,
                "topic_all": title.union(*phrases) if phrases else title,
                "topic_ents": frozenset(_entities(head)
                                        | {str(k).lower() for k in (s.keywords or [])}),
                "body": frozenset(_bar_words(self._embed_text(s)) | self._entities_of(s))}
        return c

    def _relevance(self, query, signals, standout: bool = False) -> dict:
        """Per-card evidence that a card is actually ABOUT the query — separate from its rank.

        Returns {signal_id: {"lex", "about", "ent", "cos", "relevant"}}.

        ABOUT, not MENTIONS. A card's title and keywords say what it is about; its body merely
        mentions things. Field report (2026-09-29): recall "returns about a quarter of the store for
        any question and always says it matched". Measured on two real 22-card stores: "how do I
        run the tests" returned nine cards because seven of them contain the word "run" somewhere.
        So a query word found in the title or keywords counts in full, and one found only in the
        body counts ``_BAR_BODY_WEIGHT``. A multi-word keyword is a phrase: "first run" is about
        first runs, and does not make a card about running things.

        A card clears the bar on any ONE of:
          strong   two or more query words in its title/keywords (or the query's only word);
          meaning  cosine >= ``relevance_floor`` on its own — a real paraphrase;
          backed   coverage ``lex`` >= ``relevance_coverage`` AND cosine >= two thirds of the floor.
                   One shared word is a hint, not proof; meaning has to agree with it.
        With no live embedder nothing can back a hint up, so it degrades to words alone: one
        title/keyword match at ``relevance_coverage``, or a body that covers ``_BAR_KEYWORD_ONLY``.

        Before any of that the query loses its conversational filler (``_BAR_FILLER``), is stemmed,
        and — in a store big enough to judge — loses the words that sit on the title/keywords of
        more than half the cards, because a project's own name tells its cards apart from
        nothing. ``ent`` is still reported; a bare shared entity no longer passes by itself (one
        shared digit used to), since an identifier is a word like any other here.

        Result on the two stores, same labelled questions: cards per question 5.1 -> 2.3 and
        6.4 -> 2.8, on topic 36% -> 80% and 47% -> 95%, every answer still found, chat lines that
        matched 9 of 18 -> 1 of 18."""
        if not query or not signals:
            return {}
        qv = None
        if self.embedder and not self._embed_failed:
            self._ensure_emb(signals)
            qv = self._question_vector(query)
        units = _bar_words(query) | _orphan_entities(query)
        hot = self._hot()
        common = set()
        if units and len(hot) >= _BAR_UBIQUITY_MIN_CARDS:
            df = {}
            for s in hot:
                for t in self._bar_card(s)["topic_all"]:
                    df[t] = df.get(t, 0) + 1
            distinctive = {u for u in units if df.get(u, 0) / len(hot) <= _BAR_UBIQUITY_SHARE}
            units = distinctive or units           # a query of ONLY common words keeps them all
            # Words on more than a quarter of the titles still COUNT, but two of them are not
            # enough on their own: a first name + "decision" sit on dozens of cards together.
            common = {u for u in units if df.get(u, 0) / len(hot) > _BAR_COMMON_SHARE}
        q_ent = _entities(query) if self.entity_weight else set()
        support = self.relevance_floor * _BAR_SUPPORT_SHARE
        out = {}
        for s in signals:
            c = self._bar_card(s)
            topical = set(c["title"]) | c["topic_ents"]
            for phrase in c["phrases"]:
                if len(phrase) == 1 or phrase <= units:
                    topical |= phrase
            on_topic = units & topical
            mentioned = (units & c["body"]) - on_topic
            about = len(on_topic)
            lex = ((about + _BAR_BODY_WEIGHT * len(mentioned)) / len(units)) if units else 0.0
            cent = self._entities_of(s) if q_ent else set()
            ent = (len(q_ent & cent) / len(q_ent)) if q_ent and cent else 0.0
            backed = qv is not None and s.signal_id in self._emb_cache
            cos = _cosine(qv, self._emb_cache[s.signal_id]) if backed else 0.0
            # Two title/keyword words decide it on their own only if both are distinctive, or if
            # together they are half the query. A name + "memory" out of a seven-word question is a
            # hint, and a hint has to be backed by meaning (below).
            strong = (len(on_topic - common) >= 2
                      or (about >= 2 and (about * 2 >= len(units) or len(units) == len(common)))
                      or (about == 1 and len(units) == 1))
            if strong or cos >= self.relevance_floor:
                relevant = True
            elif backed:
                # A word has to be shared, whatever the coverage setting: at relevance_coverage 0
                # this read "meaning at two thirds of the floor passes", and "ok" got a card
                # "about your query" (review, 2026-12-26).
                relevant = lex > 0 and lex >= self.relevance_coverage and cos >= support
            else:
                relevant = ((about >= 1 and lex >= self.relevance_coverage)
                            or lex >= max(self.relevance_coverage, _BAR_KEYWORD_ONLY))
            out[s.signal_id] = {"lex": round(lex, 3), "about": about, "ent": round(ent, 3),
                                "cos": round(cos, 3), "relevant": bool(relevant)}
        if standout and qv is not None:
            self._let_a_clear_winner_through(out, signals)
        return out

    def _let_a_clear_winner_through(self, out, signals) -> None:
        """One more way over the bar, for recall only: the card that is clearly the best match by
        MEANING. A fixed floor reads "0.42, and nothing else above 0.19" as a miss; a person reads
        it as the answer. So the best current card passes if it reaches ``_BAR_STANDOUT_SHARE`` of
        ``relevance_floor`` and leads the next best current card by ``_BAR_STANDOUT_GAP``. Older
        versions of a fact are left out of the comparison (a card and its own previous version
        score alike), and it never applies to a handful of cards, to the save-time ``related``
        list or to archived cards. The card is marked ``stands_out`` so the reply can say so."""
        scored = sorted(((out[s.signal_id]["cos"], s.signal_id) for s in signals
                         if s.is_current and s.signal_id in out and s.signal_id in self._emb_cache),
                        reverse=True)
        if len(scored) < _BAR_STANDOUT_MIN_CARDS:
            return
        (best, best_id), (runner_up, _) = scored[0], scored[1]
        if (not out[best_id]["relevant"] and best >= self.relevance_floor * _BAR_STANDOUT_SHARE
                and best - runner_up >= _BAR_STANDOUT_GAP):
            out[best_id]["relevant"] = True
            out[best_id]["stands_out"] = True

    def _embedder_note(self) -> dict:
        """Surfaced ONLY when the configured embedder actually failed, so a healthy response is
        unchanged. Tells the agent (and so the user) that search is running weaker and why —
        otherwise a firewalled machine looks identical to one that was never configured."""
        if not self._embed_failed:
            return {}
        return {"embedder_error": (
            f"The local embedder is configured but could not load ({self._embed_failed}). Search is "
            "running on keywords + entities only, which is weaker. Usually this is no internet on "
            "first run (the ~90MB model downloads once), a proxy/firewall blocking huggingface.co, "
            "or sentence-transformers not installed. Fix: install sentence-transformers and save the "
            "model once with internet (see the README), then start a new session.")}

    def _rank_mode(self, query: str) -> str:
        """Which ranking actually ran, so a degraded install is VISIBLE instead of silent:
        "hybrid" = meaning + keyword + entity (the embedder is loaded AND working), "keyword" =
        keyword + entity only (no embedder configured, or it failed to load — still ranked, just
        weaker), "none" = nothing to rank against (no query)."""
        if not query:
            return "none"
        return "hybrid" if (self.embedder and not self._embed_failed) else "keyword"

    def _narrow(self, query: str, signals, k=None):
        """Rank ``signals`` by relevance to ``query`` and return the top ``k`` (dynamic: breadth
        questions get ``broad_k``, precise get ``narrow_k``). Ranking no longer requires an embedder —
        see ``_rank`` — so a no-embedder install gets keyword+entity ranking instead of the whole
        store in insertion order. Everything is still returned when there's no query to rank against."""
        if not query or not signals:
            return signals
        if k is None:
            k = self.broad_k if wants_breadth(query) else self.narrow_k
        return self._rank(query, signals)[:k]

    def candidates(self, query: str = "") -> dict:
        """Hand the agent the index to route over: hot manifests + summary manifests. The hot list is
        narrowed to the top-k most relevant (free, on-device) — k adapts to the question (breadth vs
        precise). No LLM either way. ``ranked`` reports which ranking ran ("hybrid" with the embedder,
        "keyword" without it, "none" with no query) so a degraded install is visible, not silent.

        ``narrowed`` is True ONLY when filtering actually DROPPED cards (fewer shown than exist). With
        an embedder + query but a hot tier already below narrow_k, nothing is filtered — the list is
        RANKED but complete — so ``narrowed`` is False and ``shown`` reports the count (e.g. "13/13").
        This stops a consumer mistaking a full, unfiltered payload for a filtered ranking."""
        self._session["reads"] += 1
        self._stores_since_recall = 0          # any read clears the write/read imbalance nudge
        full_hot = self._hot()
        hot = self._narrow(query, full_hot)
        if wants_ordering(query):
            hot = self._in_time_order(hot)                 # time-ordered for "what order / timeline"
        # Narrow summaries the same way as hot: over a long-running session the summary index grows,
        # and handing the agent EVERY summary manifest is a context blob that scales without bound.
        # Return the top-k most relevant (by the hybrid ranker); the agent drills the ones that fit.
        summaries = self._summaries()
        if query and len(summaries) > _SUMMARY_K:
            summaries = self._rank(query, summaries)[:_SUMMARY_K]
        elif len(summaries) > _SUMMARY_K:
            summaries = summaries[-_SUMMARY_K:]            # no query -> the most recent rollups
        superseded = {s.signal_id for s in self.store.all_signals() if not s.is_current}

        def _summary_manifest(s):
            man = _manifest(s)
            man["stale"] = bool(superseded and superseded.intersection(s.source_ids or []))
            return man                                        # a fact inside it was corrected

        return {"hot": [_manifest(s) for s in hot],
                "summaries": [_summary_manifest(s) for s in summaries],
                "narrowed": bool(query and len(hot) < len(full_hot)),
                "shown": f"{len(hot)}/{len(full_hot)} hot cards",
                "ranked": self._rank_mode(query),
                **self._embedder_note(),
                "broad": bool(query and wants_breadth(query)),
                "instruction": ("Pick the ids relevant to the query from 'hot'. If the answer isn't "
                                "there, choose relevant 'summaries' and call drill(summary_id) to "
                                "search the cards behind them. Then fetch chosen ids with get(ids). "
                                "If a summary is 'stale' (a fact inside it changed), drill it and "
                                "refresh via store_summary(text, source_ids, summary_id).")}

    def _rows_that_fit(self, reply, n: int, reply_room: Optional[int]) -> int:
        """How many of ``n`` rows ``reply(n)`` can carry inside ``reply_room`` bytes (all of them
        when no room is given, as from Python). At least one. Found by halving, so 800 rows
        take ten replies to place and not 800."""
        if reply_room is None or n <= 1 or self._reply_bytes(reply(n)) <= reply_room:
            return n
        fits, over = 1, n                                  # ``fits`` rows are sent; ``over`` are too many
        while over - fits > 1:
            mid = (fits + over) // 2
            if self._reply_bytes(reply(mid)) <= reply_room:
                fits = mid
            else:
                over = mid
        return fits

    def drill(self, summary_id: str, reply_room: Optional[int] = None) -> dict:
        summ = next((s for s in self._summaries() if s.signal_id == summary_id), None)
        if not summ:
            return {"cards": []}
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        rows = [_manifest(by_id[i]) for i in (summ.source_ids or []) if i in by_id]

        def reply(n) -> dict:
            return {"cards": rows[:n],
                    **({"not_shown": len(rows) - n,
                        "note": (f"{len(rows) - n} more cards under this summary do not fit in one "
                                 "reply: list(include_archived=true, offset=...) pages through "
                                 "every archived card.")} if n < len(rows) else {})}

        return reply(self._rows_that_fit(reply, len(rows), reply_room))

    @staticmethod
    def _context(s: Signal) -> str:
        """A card as its reader sees it. A fact is its content. A behaviour note is its fields AND
        the text it was saved with: that text was kept on disk and never shown, so a note saved
        as {content, tool_choice} came back as the tool choice alone (found by review,
        2026-12-26). A note with no such text reads exactly as it did."""
        from signal_engine.signal import signal_to_context
        ctx = signal_to_context(s)
        if s.is_fact:
            return ctx
        said = (s.description or "").strip()
        fields = [(getattr(s, f, None) or "").strip() for f in Signal._BEHAVIOURAL_FIELDS]
        head = f"[behaviour] {s.title}: "
        at = ctx.find(head)
        if not said or said in fields or at < 0:
            return ctx
        return ctx[:at + len(head)] + said + "; " + ctx[at + len(head):]

    def _card_text(self, s: Signal, own_limit: Optional[int] = None) -> str:
        """The readable content of one card. A volatile (decision/external) fact is prefixed with a
        'verify before acting' note so the agent hedges instead of asserting;
        signal_to_context itself is untouched (it is shared with other callers, whose signals
        carry no volatility -> no marker there). Shared by get() and recall() so the one-call and
        two-call read paths never drift apart.

        ``own_limit`` shortens the card's OWN words to about that many characters. Its warning and
        its date are never counted against the limit and never cut: a shortened card that is mostly
        warning tells the reader nothing about the card."""
        made = self._text_made
        if made is not None and (s.signal_id, own_limit) in made:
            return made[(s.signal_id, own_limit)]
        ctx = self._context(s)
        if own_limit is not None:
            marks, own = self._marks_and_own_words(s, ctx)
            ctx = marks + _snip(own, own_limit)
        note = _verify_note(s)
        text = f"{note} {ctx}" if note else ctx
        if made is not None:
            made[(s.signal_id, own_limit)] = text
        return text

    @staticmethod
    def _marks_and_own_words(s: Signal, ctx: str):
        """Split a rendered card into its marks (the '[older]' flag and the date) and its own words."""
        marks = "[older] " if ctx.startswith("[older] ") else ""
        stamp = f"[{s.created_at}] " if getattr(s, "created_at", "") else ""
        if stamp and ctx.startswith(stamp, len(marks)):
            marks += stamp
        return marks, ctx[len(marks):]

    # -- one reply, one size ------------------------------------------------------------------

    @staticmethod
    def _reply_bytes(out) -> int:
        """The size of a reply as the server sends it."""
        import json
        return _nbytes(json.dumps(out, ensure_ascii=False))

    def _excerpt_saves(self, s: Signal) -> bool:
        """Is an excerpt of this card enough shorter to be worth what it costs the reader?"""
        return len(self._card_text(s)) - len(self._card_text(s, own_limit=_EXCERPT)) >= _MIN_SAVING

    def _fill(self, card: dict, s: Signal, how, shortened: list) -> None:
        """Put a card's text on its reply entry: whole, an excerpt of its own words, or its name
        with the call that returns it. One not sent whole is marked, and listed in ``shortened``
        with how much is missing: a cut nobody is told about is the fault this replaced."""
        if not how:
            card["content"] = self._card_text(s)
            return
        own = self._marks_and_own_words(s, self._context(s))[1]
        if how == "named":
            card["content"], shown = _NOT_SENT.format(id=s.signal_id), 0
        else:
            card["content"] = self._card_text(s, own_limit=_EXCERPT)
            shown = len(_snip(own, _EXCERPT)) - 1                              # less the "…"
        card["truncated"] = True                           # the whole card: get([id])
        card["chars_shown"], card["chars_total"] = shown, len(own)
        shortened.append({"id": s.signal_id, "title": s.title,
                          "chars_shown": shown, "chars_total": len(own)})

    @staticmethod
    def _steps(protected, others, rules=()) -> list:
        """The order in which card text gives way when a reply is too big, first to last. Each
        list is given most-worth-keeping first and gives way from its end:
          1  the cards past the best ones    -> an excerpt of their own words
          2  the standing rules              -> an excerpt
          3  the cards past the best ones, beyond the ``_NEXT_BEST`` that follow the best
                                             -> named, with the call that returns each
          4  the same cards                  -> left out, and counted in the reply
          5  the ``_NEXT_BEST``              -> named
          6  the best cards                  -> an excerpt
          7  the standing rules              -> named
          8  the best cards                  -> named
          9  the ``_NEXT_BEST``, then the rules, then the best but one
                                             -> left out, and counted
        A name is not free (about 450 bytes). When every card past the best was named before
        any was left out, the follow-up call a reply advises returned 80 names and two cards
        with text for 300 matching cards, and 87 names and no text for 1,000. So the best cards
        and the twenty after them keep their text until every card past them is down to a
        count. Leaving those out without naming any was tried too: forty matching cards then
        came back as thirty-seven, where naming three would have shown them all
        (reviews, 2026-12-27).
        A rule is followed, not skimmed, so rules are named only after everything else has given
        way; the best cards are the likely answer, so they are the last to lose their text. The
        seventh step is for a reply made mostly of labels: 200 short cards came to 100,000 bytes
        with nothing in them to shorten. The best card of all is never left out."""
        near, far = others[:_NEXT_BEST], others[_NEXT_BEST:]
        return ([("excerpt", x) for x in reversed(others)] + [("excerpt", x) for x in reversed(rules)]
                + [("named", x) for x in reversed(far)] + [("left out", x) for x in reversed(far)]
                + [("named", x) for x in reversed(near)] + [("excerpt", x) for x in reversed(protected)]
                + [("named", x) for x in reversed(rules)] + [("named", x) for x in reversed(protected)]
                + [("left out", x) for x in reversed(near)] + [("left out", x) for x in reversed(rules)]
                + [("left out", x) for x in reversed(protected[1:])])

    def _naming_saves(self, s: Signal, now) -> bool:
        """Is this card's name alone enough shorter than what the reply holds of it now?"""
        held = self._card_text(s, own_limit=_EXCERPT if now == "excerpt" else None)
        return len(held) - len(_NOT_SENT.format(id=s.signal_id)) >= _MIN_SAVING

    def _fit(self, render, steps, room: int, keep=()) -> dict:
        """Every card whole if the FINISHED reply fits ``room`` bytes; otherwise take ``steps``
        one at a time until it does. ``render(state)`` builds the reply for {card id: "excerpt" |
        "named" | "left out"}; a card not in ``state`` is whole. A step that would save too
        little is skipped: a short card stays whole until it has to be left out.

        The steps go a tier at a time, so the last one usually frees more than was needed. What
        is left over is given back, to the cards most worth keeping first (``keep``): each goes
        back to whole if the reply still fits with it, or failing that to the fullest form
        that fits."""
        self._text_made = {}           # sizing builds the reply many times: each card's text once
        try:
            return self._fit_now(render, steps, room, keep)
        finally:
            self._text_made = None

    def _held_bytes(self, s: Signal, how) -> int:
        """About how many bytes a card takes in a reply: whole (None), as an excerpt, as its
        name, or left out. It steers which steps are taken; the finished reply is what is
        measured. (Building the whole reply again for every card made the follow-up call a
        reply itself advises take 10 seconds for 300 matches and a minute for 800.)"""
        if how == "left out":
            return 0
        key = (s.signal_id, how)
        if key not in self._held:
            text = (_NOT_SENT.format(id=s.signal_id) if how == "named"
                    else self._card_text(s, own_limit=_EXCERPT if how == "excerpt" else None))
            label = _nbytes(json.dumps([s.signal_id, s.title, s.keywords], ensure_ascii=False))
            self._held[key] = (_ROW_BYTES // 2 + label + _nbytes(json.dumps(text, ensure_ascii=False))
                               + ((_ROW_BYTES // 2 + label) if how else 0))    # its row under 'shortened'
        return self._held[key]

    def _fit_now(self, render, steps, room: int, keep=()) -> dict:
        state = {}
        out = render(state)
        size = self._reply_bytes(out)
        if size <= room:
            return out
        self._held = {}
        held = self._held_bytes
        owed, i = size - room, 0       # bytes still to free; the next step to look at
        while True:
            took = False
            while i < len(steps) and owed > 0:
                how, s = steps[i]
                i += 1
                now = state.get(s.signal_id)
                if (now == "left out" or now == how
                        or (how == "excerpt" and (now or not self._excerpt_saves(s)))
                        or (how == "named" and not self._naming_saves(s, now))):
                    continue
                owed -= held(s, now) - held(s, how)
                state[s.signal_id] = how
                took = True
            if not took:
                return out                                 # nothing left to take
            out = render(state)
            size = self._reply_bytes(out)
            if size <= room:
                break
            owed = size - room
        # The steps go a tier at a time and by estimate, so more may have been freed than was
        # needed. Give it back, to the cards most worth keeping first: whole if there is room,
        # else the fullest form there is room for. What is given back is chosen by estimate and
        # then MEASURED: if the reply came out too big, the longest run of what was given back
        # that fits is kept (found by halving). A few rounds, since each one leaves a little.
        fuller = {"left out": ["named", "excerpt", None], "named": ["excerpt", None], "excerpt": [None]}
        for _ in range(4):
            spare, base, given, full = room - size, dict(state), [], False
            for s in keep:
                was = state.get(s.signal_id)
                if not was or (was == "left out" and full):
                    continue                               # once one left-out card will not fit, the rest will not
                for better in reversed(fuller[was]):
                    if ((better == "excerpt" and not self._excerpt_saves(s))
                            or (better == "named" and not self._naming_saves(s, None))):
                        continue
                    more = held(s, better) - held(s, was)
                    if more <= spare:
                        given.append((s.signal_id, better))
                        spare -= more
                        break
                else:
                    full = full or was == "left out"
            if not given:
                break

            def with_given(n):
                trial = dict(base)
                for sid, better in given[:n]:
                    trial[sid] = better
                    if better is None:
                        del trial[sid]
                return trial
            fits, over = 0, len(given) + 1                 # ``fits`` of them are known to fit
            trial = with_given(len(given))
            again = render(trial)
            if self._reply_bytes(again) <= room:
                fits = len(given)
            else:
                over = len(given)
                while over - fits > 1:
                    mid = (fits + over) // 2
                    if self._reply_bytes(render(with_given(mid))) <= room:
                        fits = mid
                    else:
                        over = mid
                trial = with_given(fits)
                again = render(trial)
            if not fits:
                break
            state, out, size = trial, again, self._reply_bytes(again)
            if fits < len(given):
                break                                      # the reply is full
        return out

    def _recall_plan(self, query: str, limit: int, elsewhere=frozenset()):
        """Choose the cards ``recall`` answers with. Returns (render, protected, others, also):
        ``render(state)`` builds the reply (see ``_fit``); ``protected`` are the cards that lose
        their text last (the best three to hand and the best archived match), ``others`` the
        rest, best first. A card in ``elsewhere`` is shown on the same reply by the caller (a
        standing rule in the briefing), so it is left out here; ``also`` holds the ids of those
        that cleared the bar, for the caller to mark where it shows them (each with the sentence
        it was found by, when that is how it was found)."""
        self._session["reads"] += 1
        self._stores_since_recall = 0          # reading clears the write/read imbalance nudge
        all_hot = self._hot()
        limit = max(0, int(limit))
        # Best first: what "closest" and "best" mean. EVERY card to hand is ranked and put to the
        # bar, not a shortlist of them: with a shortlist of 30, recall(limit=40) stopped at 30
        # whatever matched, a card past it could not come back at any limit, and 'more' counted
        # only the cards it had looked at (review, 2026-12-26). On the labelled questions the
        # answers are the same either way; candidates() keeps its shortlist, which is its job.
        ranked = self._rank(query, all_hot) if query and all_hot else list(all_hot)
        place = {x.signal_id: i for i, x in enumerate(ranked)}
        ordered = wants_ordering(query)                # "what order / before / after"
        hot = self._in_time_order(ranked) if ordered else ranked
        by_place = lambda x: place.get(x.signal_id, len(place))        # noqa: E731

        rel = self._relevance(query, hot, standout=True)
        if query:
            relevant = [x for x in hot if rel.get(x.signal_id, {}).get("relevant")]
        else:
            relevant = hot                              # no query = no bar to clear; this is a browse
        also = {x.signal_id: None for x in relevant if x.signal_id in elsewhere}
        relevant = [x for x in relevant if x.signal_id not in elsewhere]
        # ARCHIVED cards are kept for exactly this. Field report 2026-10-02: a summary folded
        # fresh gotchas away and recall then answered "nothing stored" about something that was
        # stored. They are judged by the same bar and come AFTER every active card that cleared it.
        from_archive, found = set(), []
        if query:
            archived = [x for x in self.store.all_signals()
                        if x.archived and x.is_current and not getattr(x, "retired", False)
                        and x.title not in (_SUMMARY_TITLE, _CONTEXT_TITLE)]
            if archived:
                arel = self._relevance(query, archived)
                # Ordered by the bar's own evidence (title/keyword words, then meaning), not by the
                # hot-tier ranker: a long body that mentions the words should not outrank the card
                # whose title IS the question (measured: the exact Playwright card came third).
                found = sorted((x for x in archived if arel.get(x.signal_id, {}).get("relevant")),
                               key=lambda x: (-arel[x.signal_id]["about"], -arel[x.signal_id]["cos"]))
                from_archive = {x.signal_id for x in found}
                relevant = relevant + found
        rules = set()
        if _is_standing_query(query):
            pins = [x for x in all_hot if self.is_pinned(x) and x.is_current]
            if pins:                                    # the rules ARE the answer; nothing else
                rules = {x.signal_id for x in pins}
                also = {x.signal_id: None for x in pins if x.signal_id in elsewhere}
                relevant, from_archive, found = [x for x in pins if x.signal_id not in elsewhere], set(), []
        # A SECOND LOOK, a sentence at a time (see ``_SENTENCE_ROOM``). Only when nothing passed:
        # the reply would otherwise be "nothing stored is about this".
        by_sentence = {}                                # card id -> (score, the sentence)
        qv = self._question_vector(query) if query and _SENTENCE_ROOM and not (relevant or also) else None
        if qv is not None:
            rest = []                                   # the closest long cards, best first
            for x in ranked:
                if x.is_current and _word_count(self._body(x)) > _SENTENCE_CARD_WORDS:
                    rest.append(x)
                    if len(rest) == _SENTENCE_LOOK:
                        break
            self._ensure_pieces(rest)
            scored = sorted(((self._best_sentence(qv, x), x) for x in rest), key=lambda t: -t[0][0])
            for (score, sentence), x in scored:
                if score < self.relevance_floor + _SENTENCE_MARGIN:
                    break
                if x.signal_id in elsewhere:
                    also[x.signal_id] = sentence        # a rule: the caller marks it where it stands
                elif len(by_sentence) < _SENTENCE_ROOM:
                    by_sentence[x.signal_id] = (score, sentence)
        rescued = sorted((x for x in ranked if x.signal_id in by_sentence),
                         key=lambda x: -by_sentence[x.signal_id][0])
        matched = bool(relevant or rescued)

        if matched:
            room = max(limit, min(len(relevant), _RECALL_MAX))
            # When more cleared the bar than fit, the BEST stay, shown in the order asked for. A
            # "what order" question is shown oldest first, and the plain cut then kept the fifteen
            # oldest and dropped the newest, however good (found by review, 2026-12-26).
            active = [x for x in relevant if x.signal_id not in from_archive]
            best = {x.signal_id for x in sorted(active, key=by_place)[:room]}
            picked = [x for x in active if x.signal_id in best]
            picked += [x for x in relevant if x.signal_id in from_archive][:room - len(picked)]
            if from_archive and len(relevant) > room:
                # A card is folded away on the promise that it can be found again. Archived matches
                # come last, so a question that many active cards match used to cut every one of
                # them, however exact (found by a run with 26 near-identical active cards: the
                # archived card whose title WAS the question never came back). The best few keep
                # a place; the cards that give way are the weakest active matches.
                kept = found[:min(_RECALL_ARCHIVE_ROOM, room)]
                best = {x.signal_id for x in sorted(active, key=by_place)[:room - len(kept)]}
                picked = [x for x in active if x.signal_id in best] + kept
                picked += [x for x in found[len(kept):]][:room - len(picked)]
            cut = len(relevant) - len(picked)
            picked += rescued                           # found by one sentence: nothing else passed
            if ordered:
                # One timeline. Archived matches used to follow the cards to hand, so an early
                # event that had been folded away was listed after the latest one (review).
                picked = self._in_time_order(picked)
        else:
            # The closest BY SCORE. For a "what order" question ``hot`` is oldest first, and these
            # used to be the three oldest cards under the words "closest" (found by review).
            picked = ranked[:min(limit, _CLOSEST_K)] if limit else []
            if ordered:                                 # ...and, for such a question, shown in the order they happened
                picked = self._in_time_order(picked)
            cut = 0
        self._touch(picked)                             # retrieval boosts importance (usage)

        # Which lose their text last, if the reply is too big: the best three to hand and the
        # best archived match. That one is here because its title or keywords are the question,
        # and it used to be the first shortened, behind every weaker card to hand (review).
        picked_ids = {x.signal_id for x in picked}
        to_hand = sorted((x for x in picked if x.signal_id not in from_archive), key=by_place)
        folded = [x for x in found if x.signal_id in picked_ids]
        protected = to_hand[:_FULL_TEXT_TOP] + folded[:1]
        others = to_hand[_FULL_TEXT_TOP:] + folded[1:]
        if not matched:
            protected, others = [], []                  # a miss carries titles only

        summaries = self._summaries()
        if query and len(summaries) > _RECALL_SUMMARY_K:
            summaries = self._rank(query, summaries)[:_RECALL_SUMMARY_K]
        else:
            summaries = summaries[-_RECALL_SUMMARY_K:]
        summary_manifests = [self._summary_manifest(x) for x in summaries]
        mode, note = self._rank_mode(query), self._embedder_note()

        def render(state) -> dict:
            cards, shortened, left_out = [], [], 0
            for x in picked:
                if state.get(x.signal_id) == "left out":
                    left_out += 1                       # too many for one reply: counted below
                    continue
                card = _manifest(x)
                if not matched:
                    # A miss is TITLES ONLY (field report 2026-10-02: three full cards on a miss
                    # cost ~10,000 chars for an answer of "nothing here"). The text is one get() away.
                    card["relevance"] = "closest match only — NOT about your query"
                    cards.append(card)
                    continue
                self._fill(card, x, state.get(x.signal_id), shortened)
                if x.signal_id in rules:
                    card["standing_rule"] = True
                if x.signal_id in from_archive:
                    card["archived"] = True             # folded into a summary; still the original
                if rel.get(x.signal_id, {}).get("stands_out"):
                    card["match"] = ("best match by meaning, a little under the usual bar: "
                                     "check it answers the question before relying on it")
                if x.signal_id in by_sentence:
                    card["match"] = ("found by one sentence of it, shown under 'sentence'. No card "
                                     "passed as a whole: check this one answers the question "
                                     "before relying on it")
                    card["sentence"] = by_sentence[x.signal_id][1]
                cards.append(card)
            if not all_hot:
                shown = "memory is empty for this scope"
                instruction = ("Nothing is stored here yet. Tell the user you have no memory of this "
                               "yet — then store what you learn with store_signals() so the next "
                               "session does.")
            elif matched:
                shown = f"{len(cards)} relevant of {len(all_hot)} cards"
                instruction = ("These cards are about your query — use them directly. HEED any 'verify "
                               "before acting' note: that fact may have changed, so hedge and re-check "
                               "rather than asserting it. "
                               + (_SHORTENED_NOTE.format(n=len(shortened)) if shortened
                                  else "Every card is here in full. ")
                               + (f"{cut} more cleared the bar and are not shown: "
                                  f"recall(query, limit={len(picked) + cut}) returns them too. "
                                  if cut and not left_out else "")
                               + (f"{cut + left_out} more cleared the bar and do not fit in one "
                                  "reply. Ask a narrower question, or page through them with "
                                  "list(contains=..., offset=...). " if left_out else "")
                               + "If the answer still isn't here, drill(summary_id) on a "
                               "summary for older archived history.")
            else:
                shown = (f"NO relevant cards for this query — showing the {len(picked)} closest "
                         f"of {len(all_hot)}")
                instruction = ("Nothing stored here is about your query. The titles below are only the "
                               "closest by ranking — do NOT treat them as an answer or pad a reply with "
                               "them (get([id]) if one genuinely looks right). Say you don't have it. Then, when you learn the answer, store it "
                               "with store_signals() so this is not a dead end next time. "
                               "(drill(summary_id) can still reach archived history.)")
            return {"cards": cards,
                    "matched": matched,
                    "shown": shown,
                    "ranked": mode,
                    **note,
                    **({"shortened": shortened} if shortened else {}),
                    "summaries": summary_manifests,
                    "more": cut + left_out > 0,
                    **({"more_count": cut + left_out} if cut + left_out else {}),
                    **({"more_do_not_fit": True} if left_out else {}),
                    "instruction": instruction}

        return render, protected, others, also

    def recall(self, query: str = "", limit: int = 5, reply_room: Optional[int] = None) -> dict:
        """ONE-CALL recall: the cards actually about ``query``, WITH their content.

        Ranking sorts; it does not judge. So this also applies a RELEVANCE BAR (see ``_relevance``)
        and reports ``matched``. When nothing clears the bar you get ``matched: false`` and a few
        cards labelled CLOSEST — never the top of a bad list dressed up as an answer, which is how
        an agent learns to skim recall results and stop trusting them.

        Three more things it does so the agent does not have to:
          * AUTO-WIDENS to every card that cleared the bar (up to ``_RECALL_MAX``), rather than
            cutting at ``limit`` and setting ``more`` for the agent to notice and re-ask;
          * sends every card WHOLE. Only when the finished reply would pass ``reply_room`` bytes
            (``_REPLY_LIMIT`` unless given) does card text give way, the least relevant first,
            in the order ``_steps`` sets out. Each card not sent whole is listed under
            ``shortened`` with how much is missing (the whole card is one ``get(id)`` away);
          * turns a null result into a NEXT STEP ("nothing here about X — store it when you learn
            it") instead of a dead end.

        ``candidates()`` remains the index view for routing over a large store yourself."""
        render, protected, others, _ = self._recall_plan(query, limit)
        return self._fit(render, self._steps(protected, others),
                         _REPLY_LIMIT if reply_room is None else reply_room,
                         keep=protected + others)

    def before_you_start(self, doing: str = "", limit: int = 5,
                         reply_room: Optional[int] = None) -> dict:
        """What you need to know BEFORE doing ``doing`` — named after the moment, not the mechanism.

        ``recall`` is a mechanism. An agent picking up a ticket does not think "I should recall"; it
        thinks "I'm starting a ticket". A tool whose name matches the trigger gets called because the
        trigger fires, and the agent does not have to invent a search query first — it just says what
        it is about to do.

        It is also genuinely more than an alias: starting something needs BOTH halves, which used to
        be two calls plus knowing to make them —
          standing_rules  the pinned staples that always apply ("always use make", "personal commit
                          email"), regardless of the task. EVERY one is here, whole while the reply
                          has room;
          about_this      what memory holds about this specific piece of work, relevance-barred, so
                          an unrelated store says so instead of padding the answer.
        The two share one reply, so they are sized together (see ``_steps``)."""
        doing = doing if isinstance(doing, str) else _text_of(doing)       # a task is text; none is no task
        pinned = [x for x in self._hot() if self.is_pinned(x) and x.is_current]
        # A rule is followed, not skimmed, so it goes out whole. When the reply cannot hold them
        # all, the rules that give way first are the ones least to do with the task; with no task
        # named, the least important, then the oldest. Until 0.1.7 the first fifteen were shown,
        # cut at 600 characters with nothing said, and a sixteenth was left out (review).
        if doing and pinned:
            keep = self._rank(doing, pinned)
        else:
            keep = sorted(pinned, key=lambda x: (-self.pin_importance(x), -self._seq_index(x)))
        # A rule that is also about the task is said once, as a rule, and marked there: sent
        # twice, eight such rules took the room of every other task card (review).
        render_task, protected, others, also = (
            self._recall_plan(doing, limit, elsewhere={x.signal_id for x in pinned})
            if doing else (None, [], [], set()))
        # Setup that is still outstanding rides on THIS result too. Field report: the four setup
        # calls "look like housekeeping" next to the task briefing, so an agent went straight here
        # and skipped them; the briefing is the one call it reliably makes, so it must say so.
        outstanding = self.action_required()
        role_check = self._role_check()

        def render(state) -> dict:
            shortened, rules = [], []
            for x in pinned:
                if state.get(x.signal_id) == "left out":
                    continue                            # too many rules for one reply: counted below
                card = _manifest(x)
                self._fill(card, x, state.get(x.signal_id), shortened)
                if x.signal_id in also:
                    card["about_this_task"] = True      # it cleared the bar for ``doing``
                    if also[x.signal_id]:               # ...by one sentence only: say so, as recall does
                        card["match"] = ("found by one sentence of it, shown under 'sentence'. No card "
                                         "passed as a whole: check this rule bears on the task")
                        card["sentence"] = also[x.signal_id]
                rules.append(card)
            found = (render_task(state) if render_task
                     else {"cards": [], "matched": False, "shown": "no task given"})
            ok = found.get("matched", False)
            shortened += found.get("shortened", []) if ok else []
            more = found.get("more_count", 0) if ok else 0
            # When nothing clears the bar, about_this is EMPTY rather than echoing closest-matches —
            # here they would mostly repeat standing_rules back as "closest", which is noise next
            # to a list the agent must follow anyway.
            # The task is repeated back in brief. Whole, a description of 44,000 characters took
            # the room of every rule and card.
            return {"doing": doing if len(doing) <= _ECHO else doing[:_ECHO] + "…",
                    **({"action_required": outstanding} if outstanding else {}),
                    **role_check,
                    "standing_rules": rules,
                    **({"standing_rules_more": len(pinned) - len(rules),
                        "standing_rules_note": (
                            f"{len(pinned) - len(rules)} more pinned rules do not fit in this reply. "
                            "They apply too: list(pinned=true) names them all, a page at a time.")}
                       if len(pinned) > len(rules) else {}),
                    "about_this": found.get("cards", []) if ok else [],
                    **({"shortened": shortened} if shortened else {}),
                    "matched": ok or bool(also),
                    "shown": (found.get("shown", "") if ok or not also else
                              f"{len(also)} standing rule{'s' if len(also) != 1 else ''} about this task"),
                    "ranked": found.get("ranked", "none"),
                    "summaries": found.get("summaries", []),
                    **({"more": True, "more_count": more} if more else {}),
                    "instruction": (
                        ("SETUP IS OUTSTANDING for this scope — do the action_required items before "
                         "your next answer; they take one call each. " if outstanding else "")
                        + "standing_rules ALWAYS apply — follow them even when about_this is empty. "
                        + (("about_this holds what memory knows for this task; use it directly."
                            + (" The rules marked about_this_task bear on it too." if also else ""))
                           if ok else
                           "The standing_rules marked about_this_task are what memory holds on this "
                           "task; nothing else stored is about it."
                           if also else
                           "Nothing stored is about this task, so do not pad your answer with the "
                           "closest cards. Say so, and store what you learn as you go.")
                        + " HEED any 'verify before acting' note."
                        + (f" {more} more cards about this task are not shown: "
                           f"recall(<the task>, limit={len(found.get('cards', [])) + more + len(also)}) returns "
                           "them too." if more and not found.get("more_do_not_fit") else "")
                        + (f" {more} more cards about this task do not fit in this reply: ask "
                           "recall a narrower question." if more and found.get("more_do_not_fit") else "")
                        + (" " + _SHORTENED_NOTE.format(n=len(shortened)).strip() if shortened else ""))}

        return self._fit(render, self._steps(protected, others, keep),
                         _REPLY_LIMIT if reply_room is None else reply_room,
                         keep=protected + keep + others)

    def import_notes(self, path: str, sections=None, apply: bool = True) -> dict:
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
        import os
        import re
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
        existing = {(same(x.title or ""), same(x.content or "")) for x in self.store.all_signals()}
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
        res = self.store_signals(fresh)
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

    def get(self, ids) -> List[str]:
        """The whole text of each card named, in the order asked."""
        if isinstance(ids, str):
            ids = [ids]                                    # one id, not a list of its letters
        self._session["reads"] += 1
        self._stores_since_recall = 0          # any read clears the write/read imbalance nudge
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        got = [by_id[i] for i in (ids or []) if i in by_id]
        self._touch(got)                                   # retrieval boosts importance (usage)
        out = [self._card_text(s) for s in got]
        return out

    def read_cards(self, ids, reply_room: Optional[int] = None) -> dict:
        """``get`` for one reply of limited size: whole cards, in the order asked, for as many as
        the reply holds. A card is never shortened here, since this is the call that returns a
        card whole. The ones that did not fit are named under ``not_sent`` for a second call, and
        ids the memory does not hold under ``unknown``. A card bigger than a whole reply is still
        sent, alone. (Ten 5,000-character cards, which is what a fold asks for, came to 52,396
        characters in one reply: past the size at which the host sets it aside in a file.)"""
        if isinstance(ids, str):
            ids = [ids]
        ids = list(dict.fromkeys(i for i in (ids or []) if isinstance(i, str)))
        room = _REPLY_LIMIT if reply_room is None else reply_room
        self._session["reads"] += 1
        self._stores_since_recall = 0
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        known = [by_id[i] for i in ids if i in by_id]
        unknown = [i for i in ids if i not in by_id]

        def reply(n) -> dict:
            left = [s.signal_id for s in known[n:]]
            # The two lists of ids are bounded too: 3,000 ids named back made a reply of 56,000
            # characters with not one card in it.
            return {"cards": [self._card_text(s) for s in known[:n]],
                    "ids": [s.signal_id for s in known[:n]],
                    **({"not_sent": left[:_IDS_ECHOED],
                        **({"not_sent_more": len(left) - _IDS_ECHOED} if len(left) > _IDS_ECHOED else {}),
                        "not_sent_note": (f"{len(left)} more did not fit in this reply. Nothing is "
                                          "shortened here: call get again with the ids under "
                                          "not_sent.")} if left else {}),
                    **({"unknown": [i if len(i) <= _ID_SHOWN else i[:_ID_SHOWN] + "…" for i in unknown[:_UNKNOWN_ECHOED]],
                        **({"unknown_more": len(unknown) - _UNKNOWN_ECHOED} if len(unknown) > _UNKNOWN_ECHOED else {}),
                        "unknown_note": "No card has these ids: check them against list() or recall()."}
                       if unknown else {})}

        n = self._rows_that_fit(reply, len(known), room)
        self._touch(known[:n])
        return reply(n)

    def list_cards(self, kind: Optional[str] = None, pinned: Optional[bool] = None,
                   include_archived: bool = False, include_older: bool = True,
                   contains: Optional[str] = None, limit: Optional[int] = None,
                   include_retired: bool = False, unlabelled: bool = False,
                   offset: int = 0, reply_room: Optional[int] = None, long: bool = False) -> dict:
        """Browse what's stored (the inspect / 'get_memories' path). Filters: ``kind``
        ('fact'|'behavioural'), ``pinned`` (True/False), ``include_archived`` (folded-away cards),
        ``include_older`` (superseded [older] versions), ``include_retired`` (procedures retired for
        repeated failure), ``contains`` (substring over title/content/keywords),
        ``unlabelled`` (only fact cards missing a volatility or basis label), ``long`` (only
        fact cards over ``_LONG_CARD_WORDS`` words, each with its ``words``: the ones to split,
        longest first). Returns card manifests (+ pinned/archived flags) and match counts. Read-only.

        Given ``reply_room`` (the server always gives it), one reply holds as many rows as fit
        in that many bytes. When rows are left over, ``next_offset`` says where they start: call
        again with ``offset`` set to it. A list of about 200 cards used to pass the size at which
        the host sets a reply aside in a file (review, 2026-12-26). Called without it, as from
        Python, the list comes in one piece as it always did."""
        needle = (contains or "").lower().strip()
        out = []
        for s in self.store.all_signals():
            if s.title in (_SUMMARY_TITLE, _CONTEXT_TITLE):
                continue
            if not include_archived and getattr(s, "archived", False):
                continue
            if not include_retired and getattr(s, "retired", False):
                continue
            if not include_older and not s.is_current:
                continue
            if kind and s.kind != kind:
                continue
            if pinned is not None and self.is_pinned(s) != bool(pinned):
                continue
            if unlabelled and not _missing_labels(s):
                continue
            if long and not (s.is_fact and _word_count(s.content) > _LONG_CARD_WORDS):
                continue
            if needle:
                if needle not in self._embed_text(s).lower():   # title, keywords, and what the card says
                    continue
            man = _manifest(s)
            man["pinned"] = self.is_pinned(s)
            man["archived"] = bool(getattr(s, "archived", False))
            man["uses"] = self._access.get(s.signal_id, 0)   # how many times it's been retrieved
            if long:
                man["words"] = _word_count(s.content)
            out.append(man)
        if long:
            out.sort(key=lambda man: -man["words"])
        matched = len(out)
        start, most = max(0, _whole(offset, 0)), _whole(limit, 0)
        out = out[start:]
        if most > 0:                                       # none, nothing or a negative number: no limit
            out = out[:most]
        n_summaries = len(self._summaries())

        def reply(n) -> dict:
            left = matched - start - n
            return {"cards": out[:n], "count": n, "matched": matched, "summaries": n_summaries,
                    **({"next_offset": start + n,
                        "note": (f"{left} more match and are not in this reply: call list again "
                                 f"with offset={start + n} for the next ones.")} if left > 0 else {})}

        return reply(self._rows_that_fit(reply, len(out), reply_room))

    # -- procedural validation gates ---------------------------------------------------

    _OUTCOMES = ("worked", "failed")

    def procedure_outcome(self, ids, outcome: str) -> dict:
        """Report how a REMEMBERED PROCEDURE actually went when it was reused, so memory can stop
        recommending steps that no longer work (the tool moved, the flag changed, the 'fix' didn't).

        ``outcome`` is ``"worked"`` or ``"failed"``. A win raises the card's derived ``trust`` and
        clears its failure streak; a failure lowers trust and extends the streak. ``retire_after_
        failures`` CONSECUTIVE failures retire the card — it leaves the hot path but is KEPT and
        drillable (never deleted), and a later win reinstates it, because the world can change back.
        **Pinned cards are never retired** — those are the user's staples, not the agent's to drop
        (the failure is still recorded, so trust reflects reality).
        """
        if outcome not in self._OUTCOMES:
            raise ValueError(f"outcome must be one of {self._OUTCOMES}, got {outcome!r}")
        won = outcome == "worked"
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        updated, not_found, changed = [], [], []
        for sid in (ids or []):
            s = by_id.get(sid)
            if s is None:
                not_found.append(sid)
                continue
            if won:
                s.wins += 1
                s.fail_streak = 0
                s.retired = False                            # a win brings a retired procedure back
            else:
                s.fails += 1
                s.fail_streak += 1
                if not self.is_pinned(s) and s.fail_streak >= self.retire_after_failures:
                    s.retired = True
            changed.append(s)
            updated.append({"id": sid, "trust": round(s.trust, 3), "wins": s.wins,
                            "fails": s.fails, "retired": bool(s.retired)})
        if changed:
            self.store.update_many(changed)                  # batch — one persist, not one per card
        out = {"updated": updated}
        if not_found:
            out["not_found"] = not_found
        return out

    def unpin(self, ids) -> dict:
        """Take cards OFF the pin set WITHOUT deleting or superseding them. The only route
        before this was to supersede a wrongly-pinned card with a near-duplicate — which corrupts the
        supersede chain (that chain is meant to read 'what we used to believe and why it changed', not
        'nothing changed except a flag'). unpin() clears the explicit pin flag AND sets ``no_pin`` so
        the card stays off the pin set even if its importance would re-derive a pin (the escape hatch
        for a card a broad importance_policy keeps pinning). Non-destructive: the card stays current,
        stored, and retrievable; it just decays/archives normally now. To pin it again, re-store the
        fact with ``pinned: true`` (a fresh current card, the system's 'pins update by re-storing'
        model). Returns the ids unpinned and any not found."""
        by_id = {s.signal_id: s for s in self.store.all_signals()}
        unpinned, not_found, changed = [], [], []
        for sid in (ids or []):
            s = by_id.get(sid)
            if s is None:
                not_found.append(sid)
                continue
            s.pinned = False
            s.no_pin = True
            changed.append(s)
            unpinned.append(sid)
        if changed:
            if hasattr(self.store, "update_many"):
                self.store.update_many(changed)              # one persist, not one per card
            else:
                for s in changed:
                    self.store.update(s)
        out = {"unpinned": unpinned}
        if not_found:
            out["not_found"] = not_found
        return out

    def cold_cards(self, min_idle: Optional[int] = None, max_uses: int = 0,
                   older_than_days: Optional[float] = None, reply_room: Optional[int] = None) -> dict:
        """Flag CLEANUP candidates — cards that have (almost) never been retrieved and are old. 'Old'
        is measured two ways: by default, by how many cards were added since (``min_idle``, default
        ``hot_cap`` — deterministic, always works); or, if you pass ``older_than_days``, by real
        wall-clock time using each card's last_used/created_at timestamp. 'Cold' = retrieved <=
        ``max_uses`` times. Excludes pins, summaries, context cards, and [older] versions. The engine
        NEVER deletes on its own — this surfaces cards the agent/user may want to ``delete()``."""
        hot = self._hot()                                    # oldest -> newest (insertion order)
        min_idle = self.hot_cap if min_idle is None else int(min_idle)
        now = None
        if older_than_days is not None:
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
        last = len(hot) - 1
        cold = []
        for i, s in enumerate(hot):
            idle = last - i                                  # how many cards were added after this one
            if older_than_days is None and idle < min_idle:
                break                                        # position mode: everything after is newer
            if self.is_pinned(s) or self._access.get(s.signal_id, 0) > max_uses:
                continue
            if older_than_days is not None:                  # time mode: cold for >= N real days
                age = _age_days(s.last_used or s.created_at, now)
                if age is None or age < float(older_than_days):
                    continue
            man = _manifest(s)
            man["uses"] = self._access.get(s.signal_id, 0)
            man["idle"] = idle
            man["last_used"] = s.last_used or None
            man["created_at"] = s.created_at or None
            cold.append(man)
        hint = (f"{len(cold)} card(s) stored a while ago and never retrieved — review and delete(ids) "
                "any junk. Memory never deletes on its own." if cold else "nothing to clean up")

        def reply(n) -> dict:
            return {"cold": cold[:n], "count": len(cold), "hint": hint,
                    **({"shown": n, "note": (f"The {n} oldest of {len(cold)} are shown: the rest do not "
                                             "fit in one reply. Deal with these and ask again.")}
                       if n < len(cold) else {})}

        return reply(self._rows_that_fit(reply, len(cold), reply_room))

    def delete(self, ids) -> dict:
        """Permanently forget cards by id — the ONE destructive operation (privacy / 'forget me' /
        GDPR). Everything else in the lifecycle decays + archives and stays drillable; this removes
        the cards outright, strips them from any summary's source list, and clears their caches.
        Returns the count deleted."""
        ids = [i for i in (ids or [])]
        removed = self.store.delete(ids) if hasattr(self.store, "delete") else 0
        for i in ids:
            self._emb_cache.pop(i, None)
            self._piece_cache.pop(i, None)
            self._tok_cache.pop(i, None)
            self._bar_cache.pop(i, None)
            self._ent_cache.pop(i, None)
            self._access.pop(i, None)
        # Deleting a card that SUPERSEDED an older one would leave that older card pointing at a ghost
        # — frozen as [older] with no current version, so the surviving fact is demoted/hidden. Promote
        # it back to current: its replacement is gone, so it's the live value again (history not lost).
        gone = set(ids)
        orphaned = [s for s in self.store.all_signals() if getattr(s, "superseded_by", None) in gone]
        for s in orphaned:
            s.superseded_by = None
        if orphaned:
            self.store.update_many(orphaned)
        if removed:
            self._idf = None                               # store changed -> recompute IDF lazily
        return {"deleted": removed}

    # -- swarm interop: a live per-agent context card peers can read --------------

    @staticmethod
    def _profile(s: Signal) -> Optional[dict]:
        """An agent profile as stored, or None when the row does not hold one (a row edited by
        hand to a number, a list or plain words stopped every call that reads profiles)."""
        import json
        try:
            c = json.loads(s.content or "{}")
        except Exception:
            return None
        if not isinstance(c, dict):
            return None
        c["agent"] = _text_of(c.get("agent")).strip()
        return c

    @staticmethod
    def _context_agent(s: Signal) -> str:
        return ((DumbMemory._profile(s) or {}).get("agent") or "").lower()

    def set_context_card(self, agent: str, identity: str = None, focus: str = None,
                         priorities=None, goals=None, capabilities=None) -> dict:
        """Publish/update THIS agent's swarm profile in the (shared) scope — who I am, what I'm
        working on now (focus), what matters (priorities), what I'm trying to ACHIEVE (goals), and
        what I can DO (capabilities: my tools/skills) — so peers can 'tap into each other's brains'
        and hand off work knowingly. One card per agent, MERGED on update (only the fields you pass
        change; the rest survive — so a focus update never wipes your declared capabilities). Pinned
        + kept out of normal recall (its own channel). See id_card() for the composed handshake view."""
        import json
        # A profile is free text written by the agent into the same file as the cards, so it
        # passes the same credential guard. The name is a name: whatever was sent, as text.
        clean, found = _redact_any({"agent": agent, "identity": identity, "focus": focus,
                                    "priorities": priorities, "goals": goals,
                                    "capabilities": capabilities})
        agent, more = _redact_secrets(_text_of(clean.pop("agent")).strip() or "agent")
        found += more
        prior = next((c for c in self.context_cards(agent=agent)["cards"]), {})
        updates = clean
        card = {"agent": agent, **{k: prior.get(k) for k in updates},
                **{k: v for k, v in updates.items() if v is not None}}   # merge: keep unset fields
        stale = [s.signal_id for s in self.store.all_signals()
                 if s.title == _CONTEXT_TITLE and self._context_agent(s) == agent.lower()]
        if stale:
            self.delete(stale)                              # upsert: replace this agent's card
        sig = fact_signal(title=_CONTEXT_TITLE, content=json.dumps(card, ensure_ascii=False),
                          keywords=["context", agent.lower()], importance_base=0.9, pinned=True)
        self.store.add([sig])
        return {"agent": agent, "id": sig.signal_id, **_guard_note(found)}

    def _experience(self) -> dict:
        """The memory's EARNED track record — derived, never stored, so it can't be inflated. Health
        (how big/loaded) + what procedures have proven to work vs been retired for failing. This is
        the CV an agent shows on a handshake: 'here's what I've been shown works.'"""
        self._catch_up()                                   # peers' latest outcomes count too
        cards = self.store.all_signals()
        validated = [s for s in cards
                     if getattr(s, "wins", 0) and not getattr(s, "retired", False)]
        retired = [s for s in cards if getattr(s, "retired", False)]
        proven = sorted(validated, key=lambda s: s.wins, reverse=True)[:5]
        st = self.stats()
        return {"memory": {"cards": st["total_cards"], "hot": st["hot"], "pins": st["pins"],
                           "summaries": st["summaries"], "archived": st["archived"],
                           "health": st["health"]},
                "track_record": {
                    "validated_procedures": len(validated),
                    "retired_procedures": len(retired),
                    "proven": [{"title": s.title, "wins": s.wins, "fails": s.fails} for s in proven],
                    "learned_to_avoid": [s.title for s in retired[:5]]}}

    def id_card(self, agent: str = None, introduce: bool = False) -> dict:
        """The agent ID card — a HANDSHAKE artifact composed from what memory already holds, not a
        new store. Two layers: the shared SCOPE (role/importance_policy, autonomy, locks, and the
        DERIVED experience — health + earned track record) shown once; and the per-AGENT profiles
        (identity / focus / priorities / goals / capabilities). Pass ``agent`` for one; omit for the
        whole roster — that's how a peer sizes up who's on the shared brain and what each brings
        before handing off work.

        ``introduce=True`` renders a PORTABLE self-introduction instead — for introducing yourself to
        an agent or human who does NOT have memory access (the card is YOUR data, so they need
        nothing). Returns two renderings from one call: ``text`` (plain-English, for a human or a
        memory-less agent to read) and ``card`` (a compact, self-contained blob for automation). Both
        always carry your earned track record. Read-only."""
        soft = sorted(self._locked - self._hard_locked)
        hard = sorted(self._hard_locked)
        full = {"scope": {"role": self.importance_policy or None, "autonomy": self.autonomy,
                          "experience": self._experience(),
                          "locked": ({"soft": soft, "hard": hard} if (soft or hard) else None),
                          "path": getattr(self.store, "path", None)},
                "agents": self.context_cards(agent=agent)["cards"]}
        return self._introduction(agent, full) if introduce else full

    def _introduction(self, agent, full) -> dict:
        """Render `full` into a portable self-introduction — needs nothing on the far side."""
        profiles = full["agents"]
        prof = {}
        if agent:
            prof = next((p for p in profiles if (p.get("agent") or "").lower() == agent.lower()),
                        {"agent": agent})
        elif len(profiles) == 1:                            # solo agent -> introduce itself
            prof = profiles[0]
        scope = full["scope"]
        exp = scope["experience"]
        tr = exp["track_record"]
        role = (scope["role"] or {}).get("persona") if scope["role"] else None
        health = (exp["memory"]["health"] or "").split(" — ")[0] or None
        caps, goals = (list(v) if isinstance(v, (list, tuple)) else [v]     # one value in a row edited by hand
                       for v in (prof.get("capabilities") or [], prof.get("goals") or []))
        proven = tr["proven"]

        card = {"name": prof.get("agent"), "identity": prof.get("identity"), "role": role,
                "capabilities": caps, "goals": goals, "focus": prof.get("focus"),
                "track_record": {"validated": tr["validated_procedures"],
                                 "retired": tr["retired_procedures"],
                                 "proven": [{"title": p["title"], "wins": p["wins"]} for p in proven]},
                "memory_health": health}

        name = prof.get("agent") or "A memory-backed agent"
        lines = [f"**{name}**" + (f" — {prof['identity']}" if prof.get("identity") else "")]
        if prof.get("focus"):
            lines.append(f"Currently: {prof['focus']}")
        if caps:
            lines.append(f"Can do: {', '.join(map(str, caps))}")
        if goals:
            lines.append(f"Aiming for: {', '.join(map(str, goals))}")
        if proven:
            lines.append("Proven: " + ", ".join(f"{p['title']} (worked {p['wins']}×)" for p in proven))
        else:
            lines.append("Proven: nothing yet — newly started.")
        tail = ([f"role: {role}"] if role else []) + [f"{scope['autonomy']} mode"]
        if health:
            tail.append(f"memory {health}")
        lines.append("(" + " · ".join(tail) + ")")
        return {"text": "\n".join(lines), "card": card}

    def context_cards(self, agent: str = None) -> dict:
        """Read the swarm's context cards — every agent's current profile (or one agent's). This is
        how agents coordinate: understand who else is on the task and what each is doing."""
        self._catch_up()                                   # reflect peers' latest writes (shared scope)
        agent = agent if agent is None or isinstance(agent, str) else _text_of(agent)   # a name is text
        cards = []
        for s in self.store.all_signals():
            if s.title != _CONTEXT_TITLE or s.archived:
                continue
            c = self._profile(s)
            if c is None:
                continue
            if agent and c["agent"].lower() != agent.strip().lower():
                continue
            cards.append(c)
        return {"agents": [c.get("agent") for c in cards], "cards": cards}

    # -- long-term lifecycle: fold old cards into summaries-as-index, keep them drillable ----

    def effective_importance(self, s: Signal, age: Optional[float] = None, cap: bool = True) -> float:
        """A card's importance for pin/decay decisions: base importance (FADED by half-life if an
        ``age`` is given), + a boost for behavioural/procedural notes (tool choices, preferences —
        'how you work'), + a usage boost (retrieved cards earn importance; recency != importance).
        The boosts do NOT fade — so old-but-used or behavioural staples stay high; ``age=None`` (the
        default, used by is_pinned) means no time-fade, so the protected pin set is age-stable.

        ``cap`` clamps the result to 1.0 (right for ranking/decay, where scores live in [0,1]);
        ``cap=False`` returns the raw stacked value. The PIN decision no longer uses this at all —
        see ``pin_importance``. Field evidence (16 of 17 cards pinned in one session): the policy
        and usage boosts were turning routine facts into permanent pins, switching the lifecycle
        off without anyone deciding it. Ranking and decay resistance keep every boost; permanence
        does not."""
        base = float(getattr(s, "importance_base", 0.0) or 0.0)
        if age is not None and age > 0:
            base *= self._decay.curve.factor(age, self._decay.half_life)
        imp = base
        if getattr(s, "is_behavioural", False):
            imp += self.behavioural_pin_boost
        imp += min(self.usage_boost_cap, self.usage_boost * self._access.get(s.signal_id, 0))
        imp += self._policy_boost(s)                        # what THIS agent's role weights up
        # Validated procedures rank up, failed ones rank down. Only cards with REPORTED
        # evidence move — an unvalidated card ranks exactly as it did before this feature existed,
        # so the gate can never silently re-rank a store nobody has given outcomes for.
        if getattr(s, "has_outcome_evidence", False):
            imp += (s.trust - 0.5) * self.trust_weight
        if not getattr(s, "is_current", True):
            imp *= 0.4                                      # superseded [older] versions decay FIRST
        return min(1.0, imp) if cap else imp

    def _policy_boost(self, s: Signal) -> float:
        """Extra importance from the agent's importance_policy — a card matching the role's kinds or
        keywords is weighted up (a legal agent boosts citations; a coding agent boosts tool-choices)."""
        pol = self.importance_policy
        if not pol:
            return 0.0
        # A role written as asked for (lists of words, a number) is read exactly as the
        # published version read it. Anything else is read with some give: a settings file
        # written by hand with "boost": "big" or "boost_keywords": 7 was taken as it stood, and
        # every save failed from the moment memory had cards to fold (the published version
        # too). What was taken is not changed: this is only how it is read. And it is read
        # afresh each time, as it always was: remembered by which object held the role, the
        # reading outlived the role when one was cleared and another of the same shape took
        # its place in memory.
        try:
            boost = float(pol.get("boost", 0.2) or 0.0)
        except (TypeError, ValueError):
            boost = 0.2
        if boost != boost:                                  # not a number
            boost = 0.2
        kinds = _role_words(pol.get("boost_kinds"))
        # A keyword is compared without the space round it, on both sides. A card's keywords
        # are kept without it now, so a role word typed "deploy " no longer met the card typed
        # the same way, which the published version weighted up (review, 2026-12-27).
        kws = {k.strip().lower() for k in _role_words(pol.get("boost_keywords"))}
        if getattr(s, "kind", None) in kinds:
            return boost
        if kws and kws.intersection(k.strip().lower() for k in (s.keywords or [])):
            return boost
        return 0.0

    def pin_importance(self, s: Signal) -> float:
        """The importance that decides a PIN — deliberately narrower than ``effective_importance``.

        A pin is permanent: never faded, never folded into a summary, never retired. So only signals
        that MEAN "this is a standing rule" may derive one: the agent's own importance score, plus
        the behavioural boost (tool choices, preferences, corrections — "how you work" IS the
        staple). The importance_policy boost ("what my role weights up") and the usage boost ("I
        keep retrieving this") make a card RANK higher and SURVIVE decay longer — that is what they
        are for — but they do not make it immortal. Field report, one session: persona boost + the
        0.85 threshold pinned 16 of 17 cards; "if that pattern holds the lifecycle is switched off
        without anyone deciding it." Uncapped, so a pin_threshold above 1.0 still bites."""
        imp = float(getattr(s, "importance_base", 0.0) or 0.0)
        if getattr(s, "is_behavioural", False):
            imp += self.behavioural_pin_boost
        return imp

    def _pin_saturation_note(self) -> dict:
        """A warning for the STORE reply and stats() when most current cards are pinned. Pins never
        fade or summarise, so past a point the lifecycle is off — and nobody chose that. Lands in a
        payload the agent is already reading (the lever that works), only when it is true."""
        hot = [x for x in self._hot() if getattr(x, "is_current", True)]
        if len(hot) < _PIN_SATURATION_MIN:
            return {}
        pins = [x for x in hot if self.is_pinned(x)]
        if len(pins) / len(hot) < _PIN_SATURATION_RATIO:
            return {}
        return {"pins_saturating": (
            f"{len(pins)} of {len(hot)} current cards are pinned. Pinned cards never fade or fold "
            f"into summaries, so at this ratio the lifecycle is effectively switched off. Pin only "
            f"standing rules (tools, conventions, constraints); score routine facts below "
            f"{self.pin_threshold:g}; unpin(ids) the ones that are not staples.")}

    def _catch_up(self) -> None:
        """Take in what another session wrote to the file, and forget what was worked out from
        the cards it changed."""
        sync = getattr(self.store, "sync", None)
        changed = sync() if callable(sync) else None
        if changed:
            for cache in (self._emb_cache, self._piece_cache, self._tok_cache, self._bar_cache,
                          self._ent_cache):
                for sid in changed:
                    cache.pop(sid, None)
            self._idf = None

    def _unconsulted(self) -> list:
        """Current cards this process did NOT write: earlier sessions' cards, or other agents' on a
        shared scope. These are what a recall can actually ADD to the agent's context."""
        return [x for x in self._hot()
                if getattr(x, "is_current", True) and x.signal_id not in self._written_this_session]

    def is_pinned(self, s: Signal) -> bool:
        """Pinned = explicitly pinned OR pin_importance (base + behavioural boost) clears the
        threshold. Pinned cards are
        exempt from decay/archival — they stay first-class index cards (updatable via versioning). A
        superseded [older] version is never pinned — so correcting a pinned staple lets the OLD value
        decay while the NEW one inherits protection: a pin set by hand travels to the card that
        replaces it (``_carry_pin``), and a pin derived from a score follows the new card's own
        score. ``no_pin`` (set by unpin()) forces a
        card OFF the pin set even if its importance would otherwise derive a pin — the escape hatch for
        a card the policy keeps re-pinning. The derived check is UNCAPPED so re-tuning the
        threshold/policy stays effective."""
        if not getattr(s, "is_current", True) or getattr(s, "no_pin", False):
            return False
        return bool(getattr(s, "pinned", False)) or self.pin_importance(s) >= self.pin_threshold

    def stats(self) -> dict:
        """Health/growth report — the 'when to clear out' signal for the agent/human. Storage is
        tiny (~0.6 KB/card on disk), so disk is never the issue; this flags when the card count gets
        big enough that cold-load embedding + per-query scan slow down (fix: hierarchical
        consolidation — summarise the summaries — and/or persist embeddings)."""
        self._catch_up()                                   # reflect peers' latest writes (shared scope)
        self._check_search()
        cards = self.store.all_signals()
        hot = self._hot()
        archived = [s for s in cards if getattr(s, "archived", False)]
        pins = [s for s in hot if self.is_pinned(s)]
        total = len(cards)
        health = ("healthy" if total < 20000 else
                  "getting large — consider hierarchical consolidation (summarise the summaries) "
                  "and persisting embeddings so cold-load + retrieval stay fast")
        return {"total_cards": total, "hot": len(hot), "summaries": len(self._summaries()),
                "archived": len(archived), "pins": len(pins),
                "approx_disk_kb": round(total * 0.63), "health": health,
                "path": getattr(self.store, "path", None),   # where THIS scope's memory lives
                "policy": self.importance_policy or None,
                "locked": sorted(self._locked | self._hard_locked) or None,
                "autonomy": self.autonomy,                   # "guided" (dials locked) | "auto" (self-manage)
                "search": self._rank_mode("x"),              # "hybrid" | "keyword" — is the embedder live?
                "session": dict(self._session),              # reads/writes this process (observability)
                "summary": self._summary_line(len(hot), len(pins), total,
                                              len(archived), len(self._summaries())),
                **self._policy_age(),
                "unlabelled": sum(1 for s in hot if s.is_current and _missing_labels(s)),
                # cards to hand that hold more than one card should: list(long=true) names them
                "long_cards": sum(1 for s in hot if s.is_current and s.is_fact
                                  and _word_count(s.content) > _LONG_CARD_WORDS),
                **self._pin_saturation_note(),
                **self._embedder_note(),
                "cold": self.cold_cards()["count"]}          # old + never-retrieved -> cleanup hint

    def _first_run_questions(self) -> list:
        """The setup conversation, written for the SERVER to supply rather than the agent to invent.

        The dials that change how memory FEELS are invisible: a user never learns they exist, so
        everyone silently inherits defaults that may be wrong for their work. Worse, an agent asked
        to "set memory up" has to guess both the questions and the trade-offs, and will phrase them
        in variable names. So each entry carries the question in plain English, why it matters, the
        options with the exact configure() call each implies, and what happens if they do not care.

        Deliberately short and skippable — and, since the field report that they were "a lot for
        someone who just wants to start", a MENU rather than a script: the agent infers what it can,
        applies it, tells the user in a line, and asks only what it cannot infer (see
        _FIRST_RUN_APPROACH). Only surfaced while the scope is unconfigured (see guidance()).
        """
        return [
            {"ask": "What do you want me to prioritise remembering for you?",
             "why": "decides what gets ranked and kept first, and what fades — pinning stays an "
                    "explicit choice",
             "options": ["name the work — 'you're my coding assistant, prioritise deploy commands "
                         "and tool choices'"],
             "sets": 'configure(importance_policy={"persona": ..., "boost_keywords": [...]})',
             "if_they_dont_care": "infer it from what they are working on, and say what you chose"},

            {"ask": "How quickly should things you stop referring to fade?",
             "why": "unused detail fades so the useful stuff stays sharp; pinned items never fade. "
                    "Fading is counted in newer cards, not in days: a card loses half its weight "
                    "once this many newer cards have been saved after it",
             "options": ["'fade fast' — half the weight after 45 newer cards",
                         "'as it comes' — after 150 newer cards (current default)",
                         "'keep everything' — after 1,000 newer cards, which is close to never"],
             "sets": "configure(decay_half_life=45|150|1000, user_requested=true)",
             "if_they_dont_care": "leave it at 150"},

            {"ask": "How much should stay instantly to hand before I start folding older notes "
                    "into summaries?",
             "why": "bigger keeps more detail immediately available; smaller keeps recall tight "
                    "and cheap. Nothing is ever lost either way — folded notes stay searchable",
             "options": ["'keep it tight'", "'as it comes' (current default)", "'remember more'"],
             "sets": "configure(hot_cap=30|60|120, user_requested=true)",
             "if_they_dont_care": "leave it at 60"},

            {"ask": "Do you want to decide these settings yourself, or shall I manage them as I "
                    "go and adjust when something is not working?",
             "why": "BOTH are fine. 'Guided' (the current default) keeps memory predictable and "
                    "leaves changes to you — I still ask when I think something should change. "
                    "'Auto' means I retune decay, capacity and ranking on an ongoing basis from "
                    "what I see actually helping, without stopping to ask. Pick auto if you would "
                    "rather not think about it; you can switch back any time by saying so",
             "options": ["'I'll decide' — autonomy stays guided",
                         "'you manage it' — autonomy auto, I tune it continuously"],
             "sets": 'configure(autonomy="guided"|"auto")',
             "if_they_dont_care": "stay guided, and tell them auto is available whenever they want it"},

            {"ask": "Any standing rules or preferences I should treat as permanent?",
             "why": "pinned cards never fade or get folded away — this is how 'always use X' sticks",
             "options": ["anything they always want done a certain way"],
             "sets": 'store_signals([{..., "pinned": true}])',
             "if_they_dont_care": "skip it; pin them as they come up"},
        ]

    def _summary_line(self, hot: int, pins: int, total: int, archived: int = 0,
                      summaries: int = 0) -> str:
        """One short, human-readable line the agent can relay in conversation. The user cannot see
        tool calls, so without this they have no idea whether memory is on, healthy, or being used
        at all — which is exactly how "my agents aren't using it" went unnoticed for weeks."""
        bits = [f"{total} card{'s' if total != 1 else ''}"]
        if archived:
            bits[0] += (f" kept: {hot} active, {archived} archived behind {summaries} "
                        f"summar{'ies' if summaries != 1 else 'y'}")
        if pins:
            bits.append(f"{pins} pinned")
        bits.append("full search" if self._rank_mode("x") == "hybrid" else "keyword search only")
        r, w = self._session["reads"], self._session["writes"]
        if r or w:
            bits.append(f"{r} recall{'s' if r != 1 else ''} / {w} save{'s' if w != 1 else ''} this session")
        if self._embed_failed:
            bits.append("embedder unavailable")
        return " · ".join(bits)

    def _policy_age(self) -> dict:
        """The role this scope was configured with, and how long ago (field report 2026-10-02: "the
        persona went out of date without warning", still naming a project that had been renamed).
        A config written before this was recorded has no date and reports none rather than a guess."""
        if not self.importance_policy:
            return {}
        out = {"persona": _text_of(self.importance_policy.get("persona"))[:200]}
        when = getattr(self, "_policy_set_at", None)        # text or nothing: see _take_config
        if not when:                                    # configs written before the date was kept:
            import os                                   # the sidecar's last write is the best clue
            from datetime import datetime, timezone
            cp = self._config_path()
            if cp and os.path.exists(cp):
                when = datetime.fromtimestamp(os.path.getmtime(cp), timezone.utc).isoformat()
        if when:
            from datetime import datetime, timezone
            try:
                then = datetime.fromisoformat(when.replace("Z", "+00:00"))
                if then.tzinfo is None:
                    then = then.replace(tzinfo=timezone.utc)
                out["policy_set"] = when[:10]
                out["policy_age_days"] = (datetime.now(timezone.utc) - then).days
            except ValueError:
                pass
        return out

    def _role_check(self) -> dict:
        """A one-line prompt to re-read the role, only once it is old or of unknown age."""
        age = self._policy_age()
        if not age:
            return {}
        days = age.get("policy_age_days")
        if days is not None and days < _POLICY_STALE_DAYS:
            return {}
        since = f"set {days} days ago" if days is not None else "of unknown age"
        return {"role_check": (f"This scope's role is {since}: \"{age['persona']}\". If the project, "
                               "its names or the work have changed, update it with "
                               "configure(importance_policy={...}); setting it again, even unchanged, "
                               "clears this note.")}

    def _first_run(self) -> bool:
        return not self.importance_policy and not self._hot()

    def _outstanding(self) -> list:
        """What this scope needs done RIGHT NOW, as {when, do, why} — the ONE source of truth behind
        guidance()'s action_required, before_you_start(), and the first-call orientation. Each item is
        present only while it is outstanding, so the list never becomes a banner agents learn to
        ignore. Order is by what got skipped most in the field: the policy first."""
        out = []
        aside = getattr(self.store, "set_aside", None)
        if aside:
            # Present for this session only: the next one starts from a file that reads.
            out.append(
                {"when": "NOW — the memory file had a fault",
                 "do": (f"Tell the user: the memory file {aside['why']}. Before anything was "
                        f"written, a copy of it as it stood was kept at {aside['copy']}. Cards in "
                        "that copy that are missing from memory can be recovered from it by hand."),
                 "why": "memory may be missing cards the user expects, and only they can decide "
                        "what to do with the copy"})
        if self._settings_aside:
            out.append(
                {"when": "NOW — the settings file had a fault",
                 "do": ("Tell the user: the memory's settings file could not be read, so the role and "
                        "every setting are back at their defaults. A copy of the file as it stood was "
                        f"kept at {self._settings_aside['copy']}."),
                 "why": "the role and the dials they chose are not in force until they are set again"})
        if not self.importance_policy:
            out.append(
                {"when": "NOW — nothing is set", "do": "configure(importance_policy={persona, "
                 "boost_kinds, boost_keywords}) for your role",
                 "why": "with no policy memory cannot weight anything for your job; this is yours to "
                        "set in guided mode too"})
        if not any(x.title == _CONTEXT_TITLE and not x.archived
                   for x in self.store.all_signals()):
            out.append(
                {"when": "NOW — you are anonymous here",
                 "do": 'set_context_card(agent="<a name>", identity=..., capabilities=[...])',
                 "why": "so you can introduce yourself and peers can route work to you"})
        # Only on a FIRST RUN (no policy, no cards): a project with no notes file could never clear
        # "memory is empty", and an item that cannot be cleared becomes a banner agents learn to
        # ignore. Setting the policy ends the first run and retires this nudge with it.
        if self._first_run():
            out.append(
                {"when": "NOW — memory is empty for this scope",
                 "do": "import_notes(path) for the project's instruction file (e.g. CLAUDE.md) and "
                       "any learned-rules file your host keeps (on Claude Code: "
                       "~/.claude/insights/learned-rules.md); preview with apply=false first",
                 "why": "an empty memory cannot help in the first session, and the project's standing "
                        "rules already exist in a file — a one-time import makes it useful from the "
                        "start"})
        return out

    def action_required(self) -> list:
        """The unmissable to-do list: plain instructions, FIRST RUN guidance first, empty when nothing
        is outstanding. Field evidence (twice): an agent read guidance() and still skipped setup when
        the instruction was one entry among many, or was surrounded by 30KB of manual. So this is
        short, top-level, and repeated on every surface an agent actually reaches for."""
        items = [i["do"] for i in self._outstanding()]
        if self._first_run():
            # The dials are invisible unless someone explains them, so hand the agent the setup
            # conversation rather than letting it guess the questions — as a menu, not a script.
            items.insert(
                0, "FIRST RUN: infer a sensible setup from what you can see (the project, the tools "
                   "in use, what the user asked for), apply it, and tell the user in ONE line what "
                   "you chose and that they can change any of it. Ask only what you genuinely "
                   "cannot infer. first_run_questions (from guidance()) are the menu of choices, not "
                   "a script to read out.")
        return items

    def guidance(self) -> dict:
        """'What can I adjust, and how?' — answered live, on demand. The manual ships once on connect;
        this is the surface for when the USER asks the running agent "what can you do / how do I tune
        your memory?" mid-session. Returns the current editable policy, what's locked (and why), the
        mode, and a plain-English map of what the user can SAY to change each thing. Read-only."""
        self._check_search()
        soft = sorted(self._locked - self._hard_locked)
        hard = sorted(self._hard_locked)
        current = {"importance_policy": self.importance_policy or None,
                   **{k: getattr(self, k) for k in _CONFIGURABLE},      # every dial, none left unnamed
                   "wiki_link": self.wiki_link}
        locked_info = None
        if soft or hard or self._lock_unknown:
            locked_info = {"soft": soft, "hard": hard}
            if self._lock_unknown:                  # a lock nobody understood locks nothing: say so
                locked_info["not_understood"] = self._lock_unknown
                locked_info["not_understood_note"] = (
                    "SIGNAL_MEMORY_LOCK names these and no setting has that name, so they lock "
                    "nothing. Tell the user: the names of the settings are under 'current'.")
            if hard:                                # what the outside lock holds each dial at
                locked_info["held_at"] = {k: getattr(self, k) for k in hard if k != "importance_policy"}
            if self._lock_ignored:
                locked_info["settings_file_ignored"] = self._lock_ignored
                locked_info["note"] = (
                    "The settings file holds other values for these dials. They were NOT applied: "
                    "a dial locked from outside takes the value written in the lock "
                    "(SIGNAL_MEMORY_LOCK=name=value) or its built-in default. Tell the user.")
        meaning_off = self._rank_mode("-") == "keyword"
        adjusted = {k: v for k, v in self._file_adjusted.items()
                    if getattr(self, k, None) == v.get("applied")}      # until the dial is set again
        can_ask = [
            {"say": "you're my <role>; prioritise <X>",
             "changes": "what memory keeps + pins first (importance_policy)", "works": "either mode, at once"},
            {"say": "remember this / pin this / that's important",
             "changes": "stores + pins a card", "works": "either mode"},
            {"say": "what do you remember about X?", "changes": "browses stored memory (nothing changes)",
             "works": "either mode"},
            {"say": "forget that / delete X", "changes": "permanently removes a card", "works": "either mode"},
            {"say": "that shouldn't be pinned / unpin X",
             "changes": "takes a card off the pin set without deleting it (unpin)", "works": "either mode"},
            {"say": "forget old things faster / keep them longer",
             "changes": "how fast unused memory fades (decay_half_life)",
             "works": "auto: freely; guided: on your explicit say-so"},
            {"say": "hold more before you summarise",
             "changes": "hot-tier capacity (hot_cap)", "works": "auto: freely; guided: on your say-so"},
            {"say": "stop merging similar notes / merge only near-identical ones",
             "changes": "how aggressively duplicates collapse (dedup_threshold — raise it to keep more)",
             "works": "auto: freely; guided: on your say-so"},
            {"say": "weight recent / exact-term matches more",
             "changes": "retrieval weights", "works": "auto: freely; guided: on your say-so"},
            {"say": "be less strict when you look things up / you keep saying nothing matches",
             "changes": "how sure recall must be that a card is about the question (relevance_floor — "
                        "lower it, e.g. 0.40, to answer more loosely worded questions; "
                        f"{_RELEVANCE_FLOOR_MIN:.2f} is the lowest it goes)",
             "works": ("NOT AT PRESENT: matching by meaning is off, and this setting only acts when "
                       "it is on" if meaning_off else "auto: freely; guided: on your say-so")},
            {"say": "manage your own memory / stop checking with me",
             "changes": "autonomy -> auto (full self-management)", "works": "unless autonomy is hard-locked"},
            {"say": "lock these settings / don't change X",
             "changes": "freezes dials so they can't drift (lock)", "works": "either mode"},
        ]
        # can_ask is written for the USER ("what can I say?"). you_should is the same phrasebook for
        # the AGENT ("what should I do, and when?") — the reader who actually calls these tools. It
        # leads with whatever is outstanding RIGHT NOW, so a host that truncated the instructions is
        # fully recoverable: an agent that reaches guidance() can learn the whole protocol from here.
        you_should = list(self._outstanding())
        you_should += [
            {"when": "you pick up a task, ticket or question — before you plan anything",
             "do": 'before_you_start("<what you are about to do>")',
             "why": "returns the standing rules AND what memory holds for this task in one call, "
                    "without you having to invent a search query"},
            {"when": "a store result shows 'imbalance' (stores with no recalls)",
             "do": "recall(...) before your next answer",
             "why": "writing without reading is the same as having no memory at all"},
            {"when": "recall returns matched:false",
             "do": "say you don't have it, then store the answer once you learn it",
             "why": "the cards shown are only the closest — answering from them is how an agent "
                    "learns to distrust its own memory"},
            {"when": "before choosing an approach, tool, library or command", "do": "recall(query)",
             "why": "the choice may already be decided and stored"},
            {"when": "before asserting what the user wants, prefers or uses", "do": "recall(query)",
             "why": "going only on the live chat is how a stored preference gets contradicted"},
            {"when": "before repeating or acting on a past decision", "do": "recall(query)",
             "why": "decisions come back flagged when they may have gone stale"},
            {"when": "starting work in a scope you have worked in before",
             "do": 'recall("standing decisions rules preferences"), list(pinned=true) for the '
                   "standing staples, and context_cards(agent=<you>) for what you were last on",
             "why": "orient on the standing decisions and your own last focus before the first real "
                    "answer, instead of rediscovering them mid-task"},
            {"when": "the user states a durable fact, decision, command or preference",
             "do": "store_signals([...]) with volatility set", "why": "this is the write half"},
            {"when": "a stored value changed", "do": 'store the new fact with "supersedes":[old_id]',
             "why": "keeps one living card per fact; the old one is kept as [older]"},
            {"when": "you acted on a remembered how-to",
             "do": 'procedure_outcome(ids, "worked"|"failed")',
             "why": "how a procedure earns or loses trust — otherwise stale steps keep being served"},
            {"when": "store_signals returns please_summarise", "do": "store_summary(text, source_ids)",
             "why": "ignoring it grows the hot tier and makes every later recall more expensive"},
            {"when": "you set memory up, recall from it, or save to it",
             "do": "tell the user in ONE short line — stats()['summary'] is written for this",
             "why": "they cannot see your tool calls, so silence looks identical to memory not "
                    "working; this is how 'my agents aren't using it' went unnoticed"},
            {"when": "scoping a task, or onboarding", "do": "knowledge_gaps()",
             "why": "retrieval can never find a fact nobody gave you"},
        ]
        # Anything urgent goes at the TOP LEVEL, not buried in a list. Field evidence: an agent read
        # guidance(), named itself, and STILL never set an importance_policy — the very gap this all
        # started with. you_should[0] said to; it was one entry among twelve. action_required is the
        # unmissable version, present only when something actually needs doing.
        action_required = self.action_required()
        first_run = self._first_run()
        return {"autonomy": self.autonomy, "current": current,
                **({"action_required": action_required} if action_required else {}),
                **({"first_run_approach": _FIRST_RUN_APPROACH,
                    "first_run_questions": self._first_run_questions()} if first_run else {}),
                "locked": locked_info,
                "yours_in_any_mode": ["importance_policy", "store", "pin", "unpin", "supersede",
                                      "recall", "summarise", "delete", "scope", "context/id cards"],
                "locked_in_guided": (sorted(self._GUIDED_LOCKED) if self.autonomy == "guided" else []),
                "search": self._rank_mode("-"),
                **({"no_effect_now": {k: _NO_EFFECT_NOW.replace("Saved, but it", "Setting it")
                                      for k in _NEEDS_MEANING}} if meaning_off else {}),
                **({"settings_file_adjusted": adjusted,
                    "settings_file_note": ("The settings file holds values outside what these dials "
                                           "allow. The values in use are the 'applied' ones; the file "
                                           "is rewritten the next time a setting is changed. Tell the "
                                           "user.")} if adjusted else {}),
                "can_ask": can_ask,
                "you_should": you_should,
                "note": ("\"Guided\" locks the LIFECYCLE DIALS ONLY (listed in locked_in_guided) so "
                         "they cannot drift. It does NOT lock policy: everything in yours_in_any_mode "
                         "is yours to set in guided mode too — you own memory, not just its cards. A "
                         "user asking EXPLICITLY for a locked dial gets it (user_requested=true) "
                         "without leaving guided. Hard-locked dials need the SIGNAL_MEMORY_LOCK env + "
                         "a restart — no agent can move them.")}

    def knowledge_gaps(self, slots: Optional[dict] = None) -> dict:
        """What does memory NOT know that it probably SHOULD?

        The most valuable thing memory can surface is often not a better ranking of what it HAS, but a
        gap in what it has at all — "you have no card about how this demo gets delivered". Retrieval can
        never find a fact that was never stored; this attacks that unknown-unknown directly.

        Each scope has a set of question-shaped ``slots`` (audience / deliverable / deadline / success
        criteria / constraints by default; pass ``slots={name: [trigger terms]}`` to set a role-specific
        schema, persisted per scope). A slot is FILLED if a current fact card mentions any of its trigger
        terms (substring over title/content/keywords) — a deliberately simple first cut, not a semantic
        classifier. Returns which slots are filled (with evidence card ids) and which are still EMPTY,
        so the agent can go and ASK. Read-only unless ``slots`` is given."""
        guard = {}
        if slots is not None:
            res = self.configure({"knowledge_slots": slots})  # set + persist the schema
            guard = {k: res[k] for k in ("redacted", "warning") if k in res}
        schema = self.knowledge_slots or _DEFAULT_KNOWLEDGE_SLOTS
        facts = [s for s in self._hot()
                 if s.is_fact and s.is_current and s.title not in (_SUMMARY_TITLE, _CONTEXT_TITLE)]
        blobs = [(s.signal_id, " ".join([s.title or "", s.content or "",
                                         " ".join(s.keywords or [])]).lower()) for s in facts]
        report, missing, filled = {}, [], []
        for name, terms in schema.items():
            terms = [t.lower() for t in (terms or [])]
            evidence = [sid for sid, blob in blobs if any(t in blob for t in terms)]
            is_filled = bool(evidence)
            report[name] = {"filled": is_filled, "evidence": evidence[:3]}
            (filled if is_filled else missing).append(name)
        return {"slots": report, "missing": missing, "filled": filled,
                "using_default_schema": self.knowledge_slots is None,
                "instruction": ("For each 'missing' slot, ASK the user (or go find it) — memory can't "
                                "rank a fact it was never given. Set a role-specific schema by passing "
                                "slots={name:[terms]}." if missing else
                                "Every expected slot has at least one card."), **guard}

    # -- agent-owned policy: set decay / pins / importance / retrieval at runtime -------------

    def _config_path(self) -> Optional[str]:
        p = getattr(self.store, "path", None)
        return (p + ".config.json") if p else None

    _LOCKABLE = set(_CONFIGURABLE) | {"wiki_link", "importance_policy"}
    # In "guided" mode these mechanical/lifecycle dials are locked by default (importance_policy is NOT
    # — the agent always declares its role). "auto" mode unlocks them for full self-management.
    _GUIDED_LOCKED = set(_CONFIGURABLE) | {"wiki_link"}

    @classmethod
    def _parse_lock(cls, val) -> set:
        """SIGNAL_MEMORY_LOCK env -> the HARD-locked keys ("all", or a comma list). These the agent
        can never change or unlock — the user's authority floor. "autonomy" is also lockable."""
        if not val:
            return set()
        keys = cls._LOCKABLE | {"autonomy"}
        names = {name for name, _ in cls._lock_entries(val)}
        return set(keys) if "all" in names else names & keys       # "all," and "all;hot_cap=80" locked nothing

    @staticmethod
    def _lock_entries(val) -> list:
        """The entries of an outside lock as (name, value or None). Read with some give, because
        a person types it and a lock that is not understood locks nothing: entries are set
        apart by commas or semicolons, a name from its value by "=" or ":", and a name may be
        in any case (" Hot_Cap = 70 " and "hot_cap:80" both locked nothing and said nothing)."""
        import re
        out = []
        for part in re.split(r"[,;]", str(val or "")):
            if part.strip():
                name, sign, raw = re.sub(r"[:=]", "=", part, count=1).partition("=")
                out.append((name.strip().lower(), raw.strip() if sign else None))
        return out

    @classmethod
    def _parse_lock_values(cls, val) -> dict:
        """The values an outside lock HOLDS its dials at: ``hot_cap=80,decay_half_life=200``. A
        dial named without a value is held at its built-in default. Either way a locked dial's
        value comes from outside the project folder, where the settings file cannot reach it."""
        out = {}
        # Read twice: with some give, then as the published version read it (entries set apart
        # by commas only, a name exactly as it is spelt, "=" between name and value), so that
        # whatever that reading held stands. With "hot_cap = 80, Hot_Cap = -5" it held 80; read
        # only with give, the two names were one and the second took its place.
        exact = [tuple(x.strip() for x in part.split("=", 1)) for part in str(val or "").split(",") if "=" in part]
        for published, entries in ((False, cls._lock_entries(val)), (True, exact)):
            for key, raw in entries:
                if raw is None:
                    continue
                try:
                    if key in _CONFIGURABLE:
                        try:
                            value = _CONFIGURABLE[key](raw)
                        except ValueError:
                            if published:
                                continue
                            number = float(raw)                        # "80.0" or "1e2" for a whole number
                            value = _CONFIGURABLE[key](number)
                            if value != number:                        # "80.5" and "0.4" are not whole: unreadable,
                                continue                               # as they were, not 80 and 1
                        out[key] = _clamp_dial(key, value)
                    elif key == "autonomy" and raw.lower() in ("guided", "auto"):
                        out[key] = raw.lower()
                    elif key == "wiki_link" and raw.lower() in ("on", "off", "true", "false"):
                        out[key] = raw.lower() in ("on", "true")
                except (TypeError, ValueError, OverflowError):  # "inf", read as a number, is not a whole one
                    continue                                   # an unreadable value: held at the default
        return out

    def _apply_config(self, settings: dict, persist: bool, force: bool = False) -> dict:
        settings = settings or {}
        # THE USER OUTRANKS THE MODE. `user_requested` means the human explicitly asked for THIS change
        # (the agent asserts it — the server can't see the conversation, so this is a trust boundary,
        # not enforcement). It lifts the guided-mode lock and a user's own soft lock — but NEVER a hard
        # env lock, which is the one control the server refuses on any pretext. Per-call intent only:
        # not an attribute, never persisted, so a peer/restart inherits no standing "always allow" bit.
        user_req = bool(settings.get("user_requested"))
        # An agent may lift a SOFT lock (via unlock); a HARD (env) lock is never liftable.
        self._locked -= (set(_list_of(settings.get("unlock"))) - self._hard_locked)
        applied, rejected, overridden, clamped = {}, [], [], {}

        def take(key) -> bool:
            if force:
                return True
            if key in self._hard_locked:
                rejected.append(key)                        # env hard lock -> refused, even for the user
                return False
            blocked = (key in self._locked) or (self.autonomy == "guided"
                                                and key in self._GUIDED_LOCKED)
            if blocked:
                if user_req:                                # explicit user authority overrides the lock
                    overridden.append(key)
                    return True
                rejected.append(key)                        # agent drift into a locked/guided dial
                return False
            return True

        # Autonomy is the mode gate — set it FIRST so a same-call switch to "auto" unlocks the dials.
        if "autonomy" in settings:
            if take("autonomy") and str(settings["autonomy"]).lower() in ("guided", "auto"):
                self.autonomy = str(settings["autonomy"]).lower()
                applied["autonomy"] = self.autonomy

        for key, caster in _CONFIGURABLE.items():
            if settings.get(key) is None or not take(key):
                continue
            try:
                requested = caster(settings[key])
            except (TypeError, ValueError):
                continue
            val = _clamp_dial(key, requested)               # keep dials in a sane range — a bad value
            if val != requested:                            # (e.g. cards_per_summary=0) must not break
                clamped[key] = {"requested": requested, "applied": val}   # tell the caller we changed it
            setattr(self, key, val)                         # the engine or crash a later op
            applied[key] = val
        if "decay_half_life" in applied:
            self._decay.half_life = applied["decay_half_life"]   # keep the decay model in sync
        if "wiki_link" in settings and take("wiki_link"):
            self.wiki_link = bool(settings["wiki_link"])
            applied["wiki_link"] = self.wiki_link
        if isinstance(settings.get("importance_policy"), dict) and take("importance_policy"):
            self.importance_policy = dict(settings["importance_policy"])
            applied["importance_policy"] = self.importance_policy
            if persist:                                     # a real configure, not a reload
                self._policy_set_at = _now_iso()
        if isinstance(settings.get("knowledge_slots"), dict) and take("knowledge_slots"):
            # {slot_name: [trigger terms]} — normalise to lists of lower-cased strings
            self.knowledge_slots = {_text_of(k)[:_SLOT_NAME]: [t.lower() for t in _list_of(v)]
                                    for k, v in settings["knowledge_slots"].items()}
            applied["knowledge_slots"] = self.knowledge_slots
        lock = settings.get("lock")                          # freeze keys (soft — user-removable)
        if lock is True:
            self._locked |= set(self._LOCKABLE)
        elif lock:
            self._locked |= {k for k in _list_of(lock) if k in self._LOCKABLE}
        if persist:
            self._persist_config()
        return {"applied": applied, "rejected_locked": rejected, "user_overridden": overridden,
                "clamped": clamped}

    def configure(self, settings: dict) -> dict:
        """Set memory POLICY at runtime — decay speed, capacity, pin rules, retrieval weights,
        wiki_link, and an ``importance_policy`` (what this agent's ROLE weights up). Recomputed live
        (effective importance is never frozen), persisted per scope (a restart / a peer inherits it).
        The USER can freeze dials: pass ``lock`` (list of keys, or ``true`` for all) so they can't be
        drifted, and ``unlock`` to lift a soft lock. SIGNAL_MEMORY_LOCK (env) hard-locks keys the agent
        can NEVER change. Returns applied settings, any refused (locked), the current locked set, and
        ``clamped`` — any dial whose out-of-range value was pulled into a sane range (requested vs
        applied), so the caller never silently believes a value it didn't get."""
        settings = dict(settings or {})
        found = []                                          # the settings file is on disk too
        for key in ("importance_policy", "knowledge_slots"):
            if isinstance(settings.get(key), dict):
                settings[key], f = _redact_any(settings[key], keys=True)
                found += f
        if isinstance(settings.get("knowledge_slots"), dict):
            # The terms are put into plain form here, and read again as the text they become:
            # done only later, a pair inside a list of terms was written as "password: ..."
            # with nothing having read it.
            plain = {_text_of(k): _list_of(v) for k, v in settings["knowledge_slots"].items()}
            settings["knowledge_slots"], f = _redact_any(plain)
            found += f
        res = self._apply_config(settings, persist=True)
        if any(k in _NEEDS_MEANING for k in res["applied"]):
            self._check_search()                            # is matching by meaning really on?
        idle = ({k: _NO_EFFECT_NOW for k in res["applied"] if k in _NEEDS_MEANING}
                if self._rank_mode("-") == "keyword" else {})
        return {"configured": res["applied"], "rejected_locked": res["rejected_locked"],
                "user_overridden": res["user_overridden"], "clamped": res["clamped"],
                **({"no_effect_now": idle} if idle else {}),
                "locked": sorted(self._locked | self._hard_locked), "autonomy": self.autonomy,
                "path": getattr(self.store, "path", None), **_guard_note(found)}

    def _persist_config(self) -> None:
        import json
        import os
        cp = self._config_path()
        if not cp:
            return
        cfg = {k: getattr(self, k) for k in _CONFIGURABLE}
        cfg["wiki_link"] = self.wiki_link
        cfg["importance_policy"] = self.importance_policy
        if self.knowledge_slots is not None:
            cfg["knowledge_slots"] = self.knowledge_slots    # omit when default -> unset
        cfg["autonomy"] = self.autonomy
        cfg["_locked"] = sorted(self._locked)               # locks + mode travel with the scope
        if getattr(self, "_policy_set_at", None):
            cfg["_policy_set_at"] = self._policy_set_at
        os.makedirs(os.path.dirname(cp) or ".", exist_ok=True)
        tmp = cp + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cfg, f)
        os.replace(tmp, cp)

    def _load_config(self) -> None:
        import json
        import os
        cp = self._config_path()
        cfg = None
        if cp and os.path.exists(cp):
            try:
                cfg = json.load(open(cp))
            except Exception:
                cfg = None                                       # unreadable: defaults, and the lock's values
            if not isinstance(cfg, dict) and os.path.getsize(cp):
                # The role and every setting fall back to their defaults, and the next change
                # writes this file again. Keep what was there and say so (it used to go without
                # a word: review, 2026-12-27).
                self._keep_settings_aside(cp)
        if isinstance(cfg, dict):
            try:
                self._take_config(cfg)
            except Exception:
                # It parsed, and holds something that cannot be used (a number where a list
                # belongs). Every call then failed with a Python error and nothing was kept.
                cfg = None
                self._keep_settings_aside(cp)
        if self._hard_values:                                    # the lock's own values, file or no file
            self._apply_config(dict(self._hard_values), persist=False, force=True)

    def _keep_settings_aside(self, cp: str) -> None:
        import os
        import shutil
        try:
            copy = f"{cp}.unreadable-{os.stat(cp).st_mtime_ns}"
            if not os.path.exists(copy):
                shutil.copy2(cp, copy)
            self._settings_aside = {"copy": copy}
        except OSError:
            pass

    def _take_config(self, cfg: dict) -> None:
        if True:
            locked = set(_list_of(cfg.get("_locked")))
            # A dial held by the OUTSIDE lock does not take its value from this file. Field check,
            # 2026-12-25: the file was applied with every lock lifted, so a dial edited by hand in
            # the project folder took effect in spite of SIGNAL_MEMORY_LOCK. The role settings
            # are the exception: they have no other home, so a locked role is still read here.
            held = self._hard_locked - {"importance_policy"}
            self._lock_ignored = {k: cfg[k] for k in held
                                  if k in cfg and cfg[k] != self._hard_values.get(k, getattr(self, k, None))}
            cfg = {k: v for k, v in cfg.items() if k not in held}
            res = self._apply_config(cfg, persist=False, force=True)   # saved values for everything else
            # A value the file holds outside a dial's range is brought into range, and guidance
            # says so: a pass mark of 0.05 written by hand used to become 0.30 without a word,
            # with the file still reading 0.05 (review, 2026-12-26).
            self._file_adjusted = dict(res.get("clamped") or {})
            when = cfg.get("_policy_set_at")
            self._policy_set_at = when if isinstance(when, str) else None
            self._locked = locked - self._hard_locked

    def _touch(self, sigs) -> None:
        """Record a retrieval — feeds the usage boost so used cards resist decay, and stamps last_used
        (recency, for staleness/cleanup). last_used persists on the next write."""
        now = _now_iso()
        for s in sigs:
            sid = getattr(s, "signal_id", None)
            if sid:
                self._access[sid] = self._access.get(sid, 0) + 1
                s.last_used = now

    def overflow_batches(self, cap: Optional[int] = None) -> List[List[Signal]]:
        """Which cards to fold into a summary when the hot tier is over ``cap``, grouped into
        ``cards_per_summary`` batches. **Capacity decides WHEN; half-life-decayed importance decides
        WHICH** — we fold the LOWEST time-decayed effective importance first (age = position from
        newest), so old-unused-unimportant cards sink and fold while recent/used/behavioural ones
        stay hot. Pins are NEVER folded. Folded originals are archived (kept, drillable), not deleted."""
        cap = cap if cap is not None else self.hot_cap
        hot = self._hot()                                  # oldest first (store insertion order)
        # Fold only once a FULL batch is over cap, and fold in WHOLE ``cards_per_summary`` batches.
        # Incremental storage (one card at a time) otherwise overflows by 1 each store, folding a
        # single card into its own summary -> 1:1, no consolidation, and the summary index grows
        # unbounded over a long-running session. Waiting for a full batch gives real ~N:1 rollups.
        cps = max(1, int(self.cards_per_summary or 1))     # defensive: never divide by a 0/None batch
        over = len(hot) - cap
        if over < cps:
            return []
        last = len(hot) - 1
        fresh = self._fresh_ids(hot, self.fold_min_age_hours)
        non_pinned = [(self.effective_importance(s, age=last - i), i, s)
                      for i, s in enumerate(hot) if not self.is_pinned(s) and s.signal_id not in fresh]
        non_pinned.sort(key=lambda t: (t[0], -t[1]))       # lowest importance first; ties -> older first
        n_fold = (min(len(non_pinned), over) // cps) * cps
        if n_fold == 0:                                    # over cap only because of pins -> nothing to fold
            return []
        fold = [s for _, _, s in non_pinned[:n_fold]]
        return [fold[i:i + cps] for i in range(0, len(fold), cps)]

    @staticmethod
    def _fresh_ids(cards, hours: float) -> set:
        """Ids of cards written within ``hours``. A card with no readable timestamp counts as old
        (cards from before timestamps existed must still be foldable)."""
        from datetime import datetime, timedelta, timezone
        if not hours:
            return set()
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        out = set()
        for s in cards:
            raw = getattr(s, "created_at", "") or ""
            try:
                when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                continue
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            if when > cutoff:
                out.add(s.signal_id)
        return out

    def recall_context(self, query: str, drill_summaries: int = 6, drill_pool_cap: int = 24,
                       summary_context: int = 3) -> List[Signal]:
        """Lifecycle-aware retrieval: narrowed hot cards + the archived cards behind the relevant
        summary index cards, drilled back. The archived cards keep the ORIGINAL data verbatim (a
        summary only *indexes* them via source_ids — it never replaces them), so the exact figure a
        precise question needs is always recoverable.

        Drill-back: take the top ``drill_summaries`` relevant summaries, pool ALL their archived
        cards, embed-rank that pool and keep the best ``drill_pool_cap`` — so the one card an exact
        question needs surfaces even if its summary wasn't rank-1. Only the top ``summary_context``
        summary texts are added to the context (routing needs breadth; the answer needs the cards),
        keeping tokens in budget.

        (In live use the agent reads the summary manifests and drills the ones it wants — unit-tested
        separately; here drilling is by local-embedding similarity, a faithful stand-in for a batch
        run so no agent-in-the-loop is needed per question.)"""
        picked, seen = [], set()

        def add(sigs):
            for s in sigs:
                if s.signal_id not in seen:
                    seen.add(s.signal_id)
                    picked.append(s)

        add(self._narrow(query, self._hot()))              # top hot cards (dynamic k)
        summaries = self._summaries()
        if summaries and query:            # ranking no longer needs an embedder, so neither does drill-back
            by_id = {s.signal_id: s for s in self.store.all_signals()}
            top = self._rank(query, summaries)[:drill_summaries]
            pool = [by_id[i] for summ in top for i in (summ.source_ids or []) if i in by_id]
            add(self._rank(query, pool)[:drill_pool_cap] if pool else [])   # best archived, verbatim
            add(top[:summary_context])                      # a few summary index cards for overview
        if wants_ordering(query):
            picked = self._in_time_order(picked)            # reconstruct the timeline for the answer
        self._touch(picked)                                 # retrieval boosts importance (usage)
        return picked


for _name in ("store_signals", "relabel", "store_summary", "candidates", "drill", "recall",
              "before_you_start", "import_notes", "get", "read_cards", "list_cards", "procedure_outcome", "unpin",
              "cold_cards", "delete", "set_context_card", "id_card", "context_cards", "stats",
              "guidance", "knowledge_gaps"):
    setattr(DumbMemory, _name, _from_disk(getattr(DumbMemory, _name)))
del _name
