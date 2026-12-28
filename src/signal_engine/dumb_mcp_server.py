"""Dumb-server MCP (approach A) — Signal Engine memory where the HOST AGENT does the reasoning.

Dependency-free stdio JSON-RPC (same transport as mcp_server.py). Exposes the DumbMemory tools and
ships OPERATING_MANUAL as the server's ``instructions`` so the connecting agent (your Claude Code)
knows how to extract / route / summarise. ZERO LLM calls here, no embedder — the agent's own model
does the thinking, for free.

Run:  python -m signal_engine.dumb_mcp_server (with src on the path), or the signal-memory-mcp script.
Set SIGNAL_DUMB_EMBED=local and install sentence-transformers for full search: without them there is no on-device embedder, and search degrades to
keyword-only ranking (reported as ``ranked: "keyword"`` in every search response).
"""

from __future__ import annotations

import json
import os
import time
import sys
from typing import Optional

from signal_engine import __version__
from signal_engine.dumb_memory import DumbMemory, OPERATING_MANUAL, _REPLY_LIMIT, _nbytes, _whole
from signal_engine.intake import _text_of
from signal_engine.operating_manual import _PROTOCOL  # noqa: F401

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "signal-memory", "version": __version__}

TOOLS = [
    {"name": "before_you_start",
     "description": "CALL THIS WHEN YOU PICK UP A TASK — before you plan, choose an approach, or "
                    "write anything. Say what you are about to do in plain words (doing=\"fixing the "
                    "deploy pipeline\" / \"answering a question about pricing\") and it returns BOTH "
                    "halves you need: 'standing_rules' (the pinned staples that always apply — tools, "
                    "conventions, constraints) and 'about_this' (what memory holds about THIS task). "
                    "You do not have to invent a search query — describe the moment. Every standing "
                    "rule is there, whole unless the reply would be too big to send in one piece (then "
                    "named under 'shortened'; get([id]) gives one whole; 'standing_rules_more' counts "
                    "any that did not fit at all); a rule that bears on the task "
                    "is marked 'about_this_task'. If 'matched' is "
                    "false nothing stored is about this task: say so rather than padding your answer "
                    "with the closest cards. If the reply carries 'action_required', setup for this scope is "
                    "still outstanding — do those items (one call each) before your next answer. Args: "
                    "doing, limit (default 5). Use recall(query) instead for a deliberate lookup of one "
                    "specific thing.",
     "inputSchema": {"type": "object", "properties": {"doing": {"type": "string"},
                     "limit": {"type": "integer"}}, "required": ["doing"]}},
    {"name": "store_signals",
     # Hosts cut a tool description at 2,048 chars (Claude Code logs that it truncated one); this
     # description ran over that and lost its last two rules for a while. The test suite now
     # fails any description over DESCRIPTION_LIMIT.
     "description": "Store what is worth remembering. signals = array of {kind:'fact'|'behavioural', title, "
                    "content, keywords[], importance 0..1, pinned?, volatility, basis, supersedes?}. ONE "
                    "POINT PER CARD, 150 words at most (a card is found and replaced whole). EVERY "
                    "fact needs both labels: volatility = what it depends on ('invariant' | 'decision' | "
                    "'external'; decision/external are flagged 'verify before acting') and basis = how "
                    "you know it ('seen' observed | 'told' by the user or a document | 'assumed' concluded, "
                    "not checked; flagged on recall). An unlabelled save is kept but named under "
                    "'unlabelled'; fix it with relabel(). 'supersedes':[old_ids] marks cards this one "
                    "CORRECTS (kept as [older]). Capture commands, procedures, the WHY behind decisions and "
                    "what NOT to retry; skip abandoned exploration. WHAT BELONGS "
                    "HERE: what an agent needs mid-task (commands, gotchas, decisions, preferences) and "
                    "anything cross-project; the project's instruction file (CLAUDE.md) keeps its story for "
                    "humans. Never both: import the file once with import_notes. NEVER store secrets (API "
                    "keys, tokens, passwords, private keys, credentialed URLs): store that a credential "
                    "exists and where (\"RAILWAY_TOKEN in .env\"), never its value. The server redacts "
                    "obvious ones and replies 'redacted' + 'warning': tell the user. If you decline to "
                    "store a credential, SAY SO: silence looks identical to storing it. Returns 'stored', "
                    "and may add 'superseded'; 'please_summarise' (memory full: get(source_ids), summarise, "
                    "store_summary); 'related' (titles already stored on this subject; if yours replaces "
                    "one, store it again with supersedes:[id]); "
                    "'imbalance' (saving without reading; names unread cards); 'pins_saturating' (unpin "
                    "non-staples); 'unlabelled'; 'long_cards' (stored whole; split one that holds several "
                    "points); 'no_content' (a fact with no 'content': not stored); 'not_stored' "
                    "(scored too low to keep); 'pinned_existing' or 'already_stored' (already in "
                    "memory: now pinned if you sent pinned:true, else unchanged); 'pin_kept' (the card "
                    "that replaces a pinned card stays pinned).",
     "inputSchema": {"type": "object", "properties": {"signals": {"type": "array"}},
                     "required": ["signals"]}},
    {"name": "recall",
     "description": "CHECK WHAT YOU ALREADY KNOW, before you answer or act. Searches your long-term "
                    "memory and returns the most relevant cards WITH their content, in ONE call. Use "
                    "it whenever you're about to state what the user wants or prefers, act on a past "
                    "decision, pick a tool/branch/command for this project, or answer 'why is it like "
                    "this / what did we decide about X' — recall first instead of guessing from the "
                    "live chat. RECALL AT THESE MOMENTS, as a checklist: before choosing an "
                    "approach/tool/library/command; before asserting what the user wants or "
                    "prefers; before repeating or acting on a past decision; when starting work "
                    "in a scope you have worked in before; when asked why something is so. "
                    "Args: query (what you want to know), limit (how many cards, default "
                    "5). Returns cards (id/title/content/keywords; one that carries 'match' did not pass the usual test, e.g. a long card found by the one 'sentence' shown: check it), 'summaries' (for a query, each holds a folded card of this reply; drill(id) "
                    "lists the rest), 'more' and 'more_count' (cards that cleared the bar "
                    "and are not shown; a bigger limit returns them, unless 'more_do_not_fit'), "
                    "'ranked' ('hybrid'|'keyword'|'none'), and 'matched' — FALSE means nothing stored is "
                    "about your query and the cards are only the CLOSEST by ranking (titles only), so "
                    "say you don't have it rather than answering from them. Cards folded into a summary are "
                    "searched too and come back in their place, marked 'archived'. A query made only of words "
                    "like standing/rules/decisions/preferences returns the pinned rules. A card clears the bar by being "
                    "ABOUT your query (its title/keywords, or its meaning), not by mentioning a word of "
                    "it, so ask in the subject's own words. Cards that cleared the bar "
                    "come back WHOLE; only a reply too big to send in one piece shortens the least "
                    "relevant, each named under 'shortened' (get([id]) gives one whole). HEED any "
                    "'verify before acting', 'assumed' or 'unlabelled' note on a card: that fact may have gone "
                    "stale, or was never checked. (candidates: the index view, no content.)",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"},
                     "limit": {"type": "integer"}}, "required": ["query"]}},
    {"name": "candidates",
     "description": "The INDEX view, for routing over a large store yourself: hot + summary manifests, titles and "
                    "keywords only, NO content. Pick ids, then get(ids); drill() a summary if the answer is not in "
                    "hot. Prefer recall(query) for the everyday case — it answers in one call instead of two. "
                    "Reports 'ranked'.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}},
                     "required": ["query"]}},
    {"name": "drill",
     "description": "Given a summary_id, return the manifests of the cards that summary folded, so you can search "
                    "deeper into archived history. 'not_shown' counts any that do not fit in one reply.",
     "inputSchema": {"type": "object", "properties": {"summary_id": {"type": "string"}},
                     "required": ["summary_id"]}},
    {"name": "get",
     "description": "Fetch chosen cards WHOLE by id: a card is never shortened here. Args: ids (a list). "
                    "Returns 'cards' in the order asked and their 'ids'; 'not_sent' = ids that did not "
                    "fit in this reply (call get again with them); 'unknown' = ids memory does not hold.",
     "inputSchema": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
                     "required": ["ids"]}},
    {"name": "store_summary",
     "description": "After a 'please_summarise', store your summary: text + source_ids from that instruction. The "
                    "sources are archived (kept, drillable via this summary). Pass summary_id to REFRESH a stale "
                    "summary in place.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"},
                     "source_ids": {"type": "array"}, "summary_id": {"type": "string"}},
                     "required": ["text", "source_ids"]}},
    {"name": "stats",
     "description": "Memory health/growth: total cards, hot, summaries, archived, pins, approx disk, "
                    "a health hint, and 'summary' — a ready-made one-line status you can relay to the user "
                    "in chat (they cannot see tool calls, so this is how they know memory is "
                    "working). Also reports 'session' read/write counts for this process, "
                    "and 'search' (hybrid vs keyword).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "guidance",
     "description": "CALL THIS FIRST, ON CONNECT — and whenever the human asks what your memory can do. It is the "
                    "authoritative, never-truncated copy of your operating rules (the server's instructions text is "
                    "cut short by some hosts; a tool result is not). IF THE REPLY CONTAINS 'action_required', DO "
                    "THOSE THINGS BEFORE YOUR NEXT ANSWER — they are setup steps this scope is missing, such as no "
                    "importance_policy being set. Also returns: 'you_should' (what to do and when), "
                    "'yours_in_any_mode' (what you control even in guided mode — policy, pins, storing, recalling), "
                    "'locked_in_guided' (the lifecycle dials, the ONLY things guided freezes), 'can_ask' (what the "
                    "USER can say to change each thing), plus the live policy, locks and autonomy mode. Pass "
                    "full=true to also get the long-form manual. Read-only.",
     "inputSchema": {"type": "object", "properties": {"full": {"type": "boolean"}}}},
    {"name": "import_notes",
     "description": "ONE-TIME IMPORT of a markdown notes file into memory — the project's instruction "
                    "file (CLAUDE.md or equivalent) and any learned-rules file your host keeps (on "
                    "Claude Code: ~/.claude/insights/learned-rules.md) — so a fresh scope is useful from "
                    "the first session instead of empty. Imports markdown LIST ITEMS only, bulleted or "
                    "numbered (narrative "
                    "stays in the file), from headings that look like rules by default (gotchas, rules, "
                    "conventions, decisions, commands, build/test, setup, learned) or the ones you name. "
                    "Each item becomes one unpinned card with its source recorded; the credential guard "
                    "and dedup apply; re-runs skip what is already present. Args: path (the file; ~ is "
                    "expanded), sections (optional list of heading words to include), apply (default "
                    "true; pass false to PREVIEW what would be imported without writing). Returns "
                    "imported, candidates, already_present, sections_used, sections_skipped, preview, "
                    "and 'left_out' (items too short to be a rule, and code blocks outside any item).",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string"}, "sections": {"type": "array"}, "apply": {"type": "boolean"}},
         "required": ["path"]}},
    {"name": "list",
     "description": "Browse/inspect what's stored (the 'get_memories' equivalent). Filters: kind "
                    "('fact'|'behavioural'), pinned, contains (substring over title/content/keywords), "
                    "include_archived, include_older, include_retired (procedures retired for repeated failure), "
                    "unlabelled (only fact cards missing a volatility or basis label — then relabel them), "
                    "long (only fact cards over 150 words, longest first, each with its 'words': the ones "
                    "to split into one card per point), limit, offset (start after this many). Returns card "
                    "manifests (id/title/keywords/kind/pinned/archived/older/uses, plus "
                    "volatility/basis/unlabelled) + match counts, and 'next_offset' when more match than "
                    "one reply holds: call again with offset set to it. Use it for 'what do you remember "
                    "about X' or to find a card's id before forgetting. Read-only.",
     "inputSchema": {"type": "object", "properties": {
         "kind": {"type": "string"}, "pinned": {"type": "boolean"}, "contains": {"type": "string"},
         "include_archived": {"type": "boolean"}, "include_older": {"type": "boolean"},
         "include_retired": {"type": "boolean"}, "unlabelled": {"type": "boolean"},
         "long": {"type": "boolean"}, "limit": {"type": "integer"}, "offset": {"type": "integer"}}}},
    {"name": "relabel",
     "description": "Set the labels on cards ALREADY stored, without changing their text. Args: ids (card ids), "
                    "volatility ('invariant'|'decision'|'external' — what the fact depends on), basis ('seen'|"
                    "'told'|'assumed' — how you know it); give one or both. Use it when a save reply lists "
                    "'unlabelled' cards, when list(unlabelled=true) or stats().unlabelled shows older cards with "
                    "no label, or when you learn a fact was only assumed. Returns relabelled (count), skipped "
                    "(ids that take no label: behavioural notes, summaries), unknown (ids not found), rejected "
                    "(a bad value, with the allowed ones) and unlabelled_remaining for this scope.",
     "inputSchema": {"type": "object", "properties": {
         "ids": {"type": "array", "items": {"type": "string"}},
         "volatility": {"type": "string"}, "basis": {"type": "string"}}, "required": ["ids"]}},
    {"name": "delete",
     "description": "Permanently forget cards by id (privacy / 'forget me' / GDPR) — the ONLY destructive op; "
                    "everything else decays and stays drillable. Also strips them from any summary's source list. "
                    "Confirm the ids before calling.",
     "inputSchema": {"type": "object", "properties": {"ids": {"type": "array"}},
                     "required": ["ids"]}},
    {"name": "knowledge_gaps",
     "description": "What does memory NOT know that it probably SHOULD? Reports which expected, question-shaped "
                    "slots for this scope (audience / deliverable / deadline / success criteria / constraints by "
                    "default) are still EMPTY — so you ASK the user instead of guessing or missing scope. Retrieval "
                    "can never find a fact that was never stored; this attacks that gap. CALL IT when starting or "
                    "onboarding in a scope, and when scoping a task. Pass slots={name:[trigger terms]} to set a "
                    "role-specific schema (persisted). Read-only unless slots is given.",
     "inputSchema": {"type": "object", "properties": {"slots": {"type": "object"}}}},
    {"name": "unpin",
     "description": "Take cards OFF the pin set by id, WITHOUT deleting or superseding them — the fix for a "
                    "wrongly-pinned card (a bad early policy, or a pin that no longer belongs). ids = the card ids "
                    "to unpin. Never supersede a card just to un-pin it; that corrupts the [older] history with a "
                    "fake change. The card stays current and retrievable, decays and archives normally from now on, "
                    "and will NOT be re-pinned even if its importance would otherwise derive a pin. Reversible: "
                    "re-store the fact with pinned:true to pin it again. If a store reply or stats() says "
                    "'pins_saturating', this is the tool to fix it with.",
     "inputSchema": {"type": "object", "properties": {"ids": {"type": "array"}},
                     "required": ["ids"]}},
    {"name": "configure",
     "description": "Set memory POLICY at runtime — call it on connect to make memory fit YOUR role, so you own memory, not "
                     "just its cards. importance_policy {persona, boost_kinds, boost_keywords, boost} = what your role weights "
                     "up (ranked + kept first; it never pins — pins are explicit or your own importance >= pin_threshold) — "
                     "settable in EVERY mode, guided included. LIFECYCLE DIALS (the only things guided locks): decay_half_life "
                     "(newer cards until an unused card's weight halves), hot_cap, cards_per_summary, fold_min_age_hours "
                     "(never fold a younger card), pin_threshold, behavioural_pin_boost, usage_boost, usage_boost_cap, "
                     "dedup_threshold (raise it for coding facts where filenames/versions look alike but differ), lex_weight, "
                     "entity_weight, recency_weight, trust_weight, retire_after_failures (failures in a row that retire a "
                     "how-to), narrow_k, broad_k, relevance_floor (how strict recall is about meaning, 0.35 unless set; RAISE it, e.g. 0.45, if "
                     "replies bring cards not about the question; 0.30 is the lowest; it acts only with "
                     "matching by meaning on), relevance_coverage (share of a question's words a card "
                     "must cover), wiki_link, wiki_surface_sim (meaning score at which a stored card is offered as 'likely "
                     "replaces'; raise it if suggestions are noise), wiki_link_sim (score at which a reworded fact replaces "
                     "the old one by itself). autonomy='guided' (default, predictable) | 'auto' (self-manage, retune freely). "
                     "user_requested=true means the HUMAN explicitly asked for THIS change: it applies even a guided-locked "
                     "dial and lifts a soft lock, without switching mode — set it ONLY on a direct user instruction, never for "
                     "your own tuning. lock=[keys] (or true) freezes dials, unlock=[keys] lifts a soft lock; keys in the "
                     "SIGNAL_MEMORY_LOCK env are hard-locked: no agent can move them and the settings file cannot either. "
                     "Persisted per scope (a swarm shares it), recomputed live. Returns applied, rejected_locked, "
                     "user_overridden, clamped, no_effect_now, locked, autonomy.",
     "inputSchema": {"type": "object", "properties": {
         "autonomy": {"type": "string", "enum": ["guided", "auto"]}, "user_requested": {"type": "boolean"}, "importance_policy": {"type": "object"},
         "decay_half_life": {"type": "number"}, "hot_cap": {"type": "integer"}, "cards_per_summary": {"type": "integer"},
         "fold_min_age_hours": {"type": "number"}, "pin_threshold": {"type": "number"}, "behavioural_pin_boost": {"type": "number"},
         "usage_boost": {"type": "number"}, "usage_boost_cap": {"type": "number"}, "dedup_threshold": {"type": "number"},
         "lex_weight": {"type": "number"}, "entity_weight": {"type": "number"}, "recency_weight": {"type": "number"},
         "trust_weight": {"type": "number"}, "retire_after_failures": {"type": "integer"}, "narrow_k": {"type": "integer"},
         "broad_k": {"type": "integer"}, "relevance_floor": {"type": "number"}, "relevance_coverage": {"type": "number"},
         "wiki_link": {"type": "boolean"}, "wiki_surface_sim": {"type": "number"}, "wiki_link_sim": {"type": "number"},
         "lock": {}, "unlock": {"type": "array"}}}},
    {"name": "use_scope",
     "description": "Situational (multi-project / swarm) — Switch which memory (scope) this session uses, on the fly — for an agent or orchestrator "
                    "working across several things. scope=<name> gives the shared brain for that thing (a swarm "
                    "shares one), path=<file> an explicit file, neither the per-folder default. All later calls use "
                    "it until switched again. Returns the active path + stats.",
     "inputSchema": {"type": "object", "properties": {
         "scope": {"type": "string"}, "path": {"type": "string"}}}},
    {"name": "set_context_card",
     "description": "Situational (swarm / multi-agent) — Publish/update YOUR live profile in the shared scope so peers can coordinate: agent (your "
                    "name/id), identity (who you are), focus (what you're on right now), priorities, goals "
                    "(outcomes you're after), capabilities (your tools/skills). MERGED on update — only the fields "
                    "you pass change, the rest survive — so a focus update never wipes your capabilities. One card "
                    "per agent; refresh as your focus changes. See id_card for the composed handshake view.",
     "inputSchema": {"type": "object", "properties": {
         "agent": {"type": "string"}, "identity": {"type": "string"}, "focus": {"type": "string"},
         "priorities": {}, "goals": {}, "capabilities": {}}, "required": ["agent"]}},
    {"name": "context_cards",
     "description": "Situational (swarm / multi-agent) — Read the swarm's context cards — every agent's current profile (who is on this task and what "
                    "each is doing), or pass agent=<name> for one. This is how agents understand each other and "
                    "coordinate.",
     "inputSchema": {"type": "object", "properties": {"agent": {"type": "string"}}}},
    {"name": "id_card",
     "description": "Situational (swarm / handoff) — The composed agent ID CARD, a handshake artifact: the shared scope (role, autonomy, locks, and "
                    "the EARNED track record derived from procedure_outcome) plus per-agent profiles. Omit agent "
                    "for the whole roster, to size up who is on the shared brain before handing off work. "
                    "introduce=true returns a portable self-introduction for someone with no memory access. Read- "
                    "only.",
     "inputSchema": {"type": "object", "properties": {
         "agent": {"type": "string"}, "introduce": {"type": "boolean"}}}},
    {"name": "cold_cards",
     "description": "Situational (housekeeping) — Flag CLEANUP candidates — cards stored a while ago that have (almost) never been retrieved. "
                    "Excludes pins, summaries and context cards. Review them and delete(ids) any junk; memory never "
                    "deletes on its own, so this is a suggestion, not an action. Args: min_idle (how old, counted "
                    "by cards-added-since; defaults to the hot capacity), older_than_days (age by real wall-clock "
                    "time instead), max_uses (default 0). stats() also reports a 'cold' count. When they "
                    "do not all fit in one reply the oldest are sent, with 'shown' beside 'count'.",
     "inputSchema": {"type": "object", "properties": {
         "min_idle": {"type": "integer"}, "older_than_days": {"type": "number"},
         "max_uses": {"type": "integer"}}}},
    {"name": "procedure_outcome",
     "description": "Report how a remembered PROCEDURE actually went when you reused it, so memory stops "
                    "recommending steps that no longer work. ids = the cards you acted on, outcome = "
                    "'worked'|'failed'. A win raises that card's trust and clears its failure streak; a failure "
                    "lowers trust. Repeated CONSECUTIVE failures RETIRE the card — out of recall, but KEPT and "
                    "still fetchable by id — and a later win reinstates it. Pinned cards are never retired. Call "
                    "this after you act on a remembered command or fix and see whether it worked.",
     "inputSchema": {"type": "object", "properties": {
         "ids": {"type": "array"}, "outcome": {"type": "string", "enum": ["worked", "failed"]}},
         "required": ["ids", "outcome"]}},
]

# One DumbMemory per scope (path), so an agent can switch scopes on the fly within a session — e.g.
# an orchestrator routing sub-tasks to different memories — without a restart. The on-device embedder
# is loaded ONCE and shared across scopes (it's stateless — just the model), so switching is cheap.
# FIRST-CALL ORIENTATION (host-agnostic delivery). The ``instructions`` channel is unreliable: some
# hosts truncate it (cut at 2,048 bytes, which delivered only the start of the manual), some snapshot it
# at session start so it goes stale, and some do not surface it at all. Tool RESULTS have none of
# those problems. So the first tool call of a process carries the operating protocol back with it,
# once. Costs nothing until memory is actually used, and cannot be truncated away.
_oriented = False
# Re-orientation after a long gap. Two field reports (Oct 2026) said the same thing: the agent ran
# the connect ritual, used memory well, then STOPPED after its conversation was compacted — no
# recall before choosing an approach, no saves. The server cannot see a compaction, but it can see
# a long silence, and the first result after one is a channel the agent is certainly reading.
# One short nudge, not the protocol again.
REORIENT_AFTER_SECONDS = 20 * 60
_last_call_at = 0.0

_mems: dict = {}
_active_path: Optional[str] = None
_embedder = None
_embedder_built = False


def _shared_embedder():
    global _embedder, _embedder_built
    if not _embedder_built:
        import os
        _embedder_built = True
        if os.getenv("SIGNAL_DUMB_EMBED", "").lower() == "local":  # free on-device narrowing
            from signal_engine.embedder import LocalEmbedder
            _embedder = LocalEmbedder(os.getenv("SIGNAL_EMBED_MODEL", "all-MiniLM-L6-v2"))
    return _embedder


def _build_memory(path: str) -> DumbMemory:
    import os
    from signal_engine.keyword_store import KeywordStore
    # Product default: the FULL engine is ON — wiki-loop + pins + behavioural boost + decay/summaries +
    # drill-back. The wiki-loop needs the local embedder; SIGNAL_DUMB_WIKI=off disables just it.
    wiki = os.getenv("SIGNAL_DUMB_WIKI", "on").lower() != "off"
    return DumbMemory(store=KeywordStore(path), embedder=_shared_embedder(), wiki_link=wiki)


class _NotAMemoryFile(ValueError):
    """What use_scope was pointed at exists and is not a memory file."""


def switch_scope(scope: Optional[str] = None, path: Optional[str] = None, asked: bool = False) -> DumbMemory:
    """Point the session at a different scope (a named scope, an explicit path, or — with neither —
    the per-folder default). Builds the store on first use, caches it, and makes it active.

    ``asked``: the agent chose this file (use_scope). A file that is there, is not empty and
    cannot be read as a list of cards is then left alone: pointed at NOTES.md, the next save
    wrote memory over it (the published version kept no copy; a copy beside it is not what
    the owner of NOTES.md expects either). The file a session STARTS on is another matter:
    that one is set aside and reported, because there is no other memory to stay on."""
    global _active_path
    from signal_engine.scope import resolve_memory_path
    wanted = resolve_memory_path(explicit=path, scope=scope)
    # Tried before it is made the scope in use, when the agent asks for it. A path that cannot
    # be a file (a name too long, half an emoji) used to become the scope, and every call after
    # it failed until another scope was chosen. The place a session STARTS on is not tried:
    # there is no other memory to stay on, so a folder or an impossible name given from
    # outside (SIGNAL_MEMORY_PATH) is opened as it always was: what is asked is answered from
    # an empty memory and a save says why it cannot be written. Refused here, every call of
    # the session failed with nothing but the path.
    if asked:
        try:
            os.stat(wanted)
        except FileNotFoundError:
            pass
        if os.path.isdir(wanted):                          # a folder: saves failed and recall found nothing
            raise IsADirectoryError(wanted)
    if asked and wanted not in _mems and os.path.isfile(wanted):
        try:
            with open(wanted) as f:
                text = f.read()
            rows = json.loads(text) if text.strip() else []        # an empty file is a memory with no cards
        except Exception:
            rows = None
        # A list is not enough: [{"id": 1, "name": "alice"}] and [1, 2, 3] were taken, and memory
        # was written over them. A memory file is a list of cards, or an empty list.
        if not isinstance(rows, list) or (rows and not any(isinstance(r, dict) and "signal_id" in r for r in rows)):
            raise _NotAMemoryFile(wanted)
    if wanted not in _mems:
        _mems[wanted] = _build_memory(wanted)
    _active_path = wanted
    return _mems[_active_path]


def _memory() -> DumbMemory:
    if _active_path is None:
        return switch_scope()                              # resolve the default scope on first use
    return _mems[_active_path]


# The tools whose answer is card text or a row for each card, and so can be large. Each is told how many bytes it has,
# which is the limit for one reply less what this server adds to it (the first reply of a session
# carries the protocol; one after a long silence carries a reminder). The limit is on the FINISHED
# reply: a session's first recall used to pass it by the size of the protocol.
_SIZED = ("recall", "before_you_start", "get", "list", "drill", "cold_cards")


def _held_lists(value, where=""):
    """Every list of two or more items, and every object of more than twenty entries, inside a
    reply, each with where it sits."""
    for key, held in (value.items() if isinstance(value, dict) else enumerate(value)):
        at = f"{where}.{key}" if where and isinstance(value, dict) else f"{where}[{key}]" if where else str(key)
        if (isinstance(held, list) and len(held) > 1) or (isinstance(held, dict) and len(held) > 20):
            yield at, held
        if isinstance(held, (list, dict)):
            yield from _held_lists(held, at)


def _held_texts(value, where=""):
    """Every text of more than 2,000 characters inside a reply: (where it sits, what holds it, under what)."""
    for key, held in (value.items() if isinstance(value, dict) else enumerate(value)):
        at = f"{where}.{key}" if where and isinstance(value, dict) else f"{where}[{key}]" if where else str(key)
        if isinstance(held, str) and len(held) > 2000:
            yield at, value, key, held
        elif isinstance(held, (list, dict)):
            yield from _held_texts(held, at)


def _held_parts(value, where=""):
    """Every entry of every object inside a reply: (where it sits, what holds it, under what, it)."""
    if isinstance(value, dict):
        for key, held in list(value.items()):
            at = f"{where}.{key}" if where else str(key)
            yield at, value, key, held
            if isinstance(held, (dict, list)):
                yield from _held_parts(held, at)
    elif isinstance(value, list):
        for i, held in enumerate(value):
            if isinstance(held, (dict, list)):
                yield from _held_parts(held, f"{where}[{i}]")


def _cut_to_fit(out: dict, limit: int = _REPLY_LIMIT) -> dict:
    """A reply that grows with what it was given or with the store (a long list from candidates,
    thousands of unknown ids echoed back, dozens of agent profiles, a role with thousands of
    keywords) and does not size itself. Past the size a host takes in one piece, its longest
    list is halved, and again,
    until it fits; the reply says which lists and by how much. What the call DID is not changed."""
    size = lambda value: _nbytes(json.dumps(value, ensure_ascii=False))            # noqa: E731
    if size(out) <= limit:
        return out
    # Cut a COPY. A reply can hold the very lists memory keeps (a role's keywords): cutting
    # those in place shortened what was stored.
    out, cut = json.loads(json.dumps(out, ensure_ascii=False)), {}
    for _ in range(64):
        found = [(size(held), at, held) for at, held in _held_lists(out)]
        if not found:
            break                                      # one item is itself too big: nothing to halve
        _, at, held = max(found, key=lambda t: t[0])
        keep = len(held) // 2
        cut[at] = cut.get(at, 0) + len(held) - keep
        if isinstance(held, list):
            del held[keep:]
        else:
            for key in list(held)[keep:]:
                del held[key]
        if size({**out, "cut_to_fit": cut, "cut_note": _CUT_NOTE}) <= limit:
            break
    for _ in range(8):
        # Still too big with every list halved away: one text is itself the size of a reply (a
        # very long argument said back, an introduction that lists thousands of skills).
        over = size({**out, "cut_to_fit": cut, "cut_note": _CUT_NOTE}) - limit
        texts = [(len(held), at, box, key) for at, box, key, held in _held_texts(out)]
        if over <= 0 or not texts:
            break
        length, at, box, key = max(texts, key=lambda t: t[0])
        keep = max(200, length - over - 200)
        if keep >= length:
            break
        box[key] = box[key][:keep] + "…"
        cut[at] = f"{length - keep} characters"
    for _ in range(64):
        # Still too big: the size is in a shape with no list to halve and no long text (a
        # role sent as objects inside objects, an enormous name). The smallest
        # part that is big enough to make the reply fit is left out, and named.
        over = size({**out, "cut_to_fit": cut, "cut_note": _CUT_NOTE}) - limit
        if over <= 0:
            break
        parts = [(size(held) + size(key), at, box, key) for at, box, key, held in _held_parts(out)]
        if not parts:
            break
        enough = [p for p in parts if p[0] >= over + 200]
        weight, at, box, key = min(enough, key=lambda p: p[0]) if enough else max(parts, key=lambda p: p[0])
        del box[key]
        cut[at if len(at) <= 120 else at[:120] + "…"] = f"left out, {weight} bytes"
    if cut:
        out["cut_to_fit"] = cut
        out["cut_note"] = _CUT_NOTE
    return out


_CUT_NOTE = ("This reply was too big to send in one piece. The lists named under cut_to_fit were cut "
             "short by that many items, from their ends (a text, by that many characters). What the "
             "call did is not changed. Ask for less in one call to see the rest.")


def _extras(m, name: str, idle: float) -> dict:
    """What this server adds to a tool's own answer. Reads only; the caller sets ``_oriented``."""
    out = {}
    if _oriented and idle >= REORIENT_AFTER_SECONDS:
        out["reorientation"] = (
            f"{int(idle // 60)} min since your last memory call — a compaction, a break, or a "
            "new task. The rules still apply: before_you_start(doing) or recall(query) BEFORE "
            "choosing an approach or stating what the user wants; store_signals as decisions "
            "are made; say in one line what you recalled or saved.")
    if not _oriented:
        # Field report (2026-09-26): with the COMPLETE manual attached here, "do this
        # first" was a few lines inside a very long reply and got skipped — by an agent running
        # the infer-first code. So orientation now carries the 2KB protocol plus ONLY what is
        # outstanding; the manual is one call away (guidance(full=true)) and the tool
        # descriptions carry the detail. Delivery on a truncating host is unchanged: the
        # protocol is the survival copy, and this is a tool result, never cut.
        outstanding = m.action_required() if hasattr(m, "action_required") else []
        # Field report (2026-09-29): "push memory into session start". The standing rules
        # ride on the first reply as TITLES — an agent that never asks still learns which
        # rules exist — and their text stays one call away, because a long first reply is
        # how setup got skipped. Not on before_you_start: that reply already has them whole.
        rules = (m.standing_rule_titles()
                 if name != "before_you_start" and hasattr(m, "standing_rule_titles")
                 else {"rules": [], "more": 0})
        out["orientation"] = {
            "note": ("First call this session. Your operating protocol is below (your host "
                     "may have truncated or skipped the server instructions; this is a tool "
                     "result, so it is complete). "
                     + ("SETUP IS OUTSTANDING — action_required lists it; do those before "
                        "your next answer. " if outstanding else "")
                     + ("standing_rules names the pinned rules that ALWAYS apply in this "
                        "scope — titles only; read them with before_you_start(<your task>) "
                        "before you plan. " if rules["rules"] else "")
                     + "The full manual is available with guidance(full=true)."),
            **({"action_required": outstanding} if outstanding else {}),
            **({"standing_rules": rules["rules"]} if rules["rules"] else {}),
            **({"standing_rules_more": rules["more"]} if rules["more"] else {}),
            "tell_the_user": ("They cannot see tool calls, so say in ONE short line that "
                              "memory is on and what it holds — stats()['summary'] is "
                              "written for this. Then keep them posted the same way when "
                              "you recall or save something."),
            "protocol": _PROTOCOL}
    return out


def handle_message(msg: dict, memory=_memory) -> Optional[dict]:
    if not isinstance(msg, dict):                          # a list, a number: nothing to answer, and no reason to stop
        return None
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        # Ship the PROTOCOL, not the whole manual. Hosts that truncate cut at ~2KB anyway, and hosts
        # that don't were paying for the whole manual every session, detail the agent rarely needs in
        # context. The detail stays one call away (guidance(full=true)), the protocol also rides on
        # the first tool result, and the tool descriptions carry the rest. SIGNAL_MEMORY_MANUAL=full
        # restores the old behaviour for a host that genuinely wants everything up front.
        import os as _o
        full = (_o.getenv("SIGNAL_MEMORY_MANUAL", "").lower() == "full")
        result = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                  "serverInfo": SERVER_INFO,
                  "instructions": OPERATING_MANUAL if full else _PROTOCOL}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = msg.get("params") or {}
        if not isinstance(params, dict):                   # "params": [] raised out of here, and the server ended
            params = {}
        name, args = params.get("name"), (params.get("arguments") or {})
        try:
            m = memory()
            global _oriented, _last_call_at
            now = time.time()
            idle = now - _last_call_at if _last_call_at else 0.0
            _last_call_at = now
            # The room a sized tool's own answer has, in bytes. These four only read, so what the
            # server will add to their reply can be measured before they run.
            room = (_REPLY_LIMIT - _nbytes(json.dumps(_extras(m, name, idle), ensure_ascii=False))
                    ) if name in _SIZED else None
            if name == "store_signals":
                out = m.store_signals(args.get("signals") or [])
            elif name == "before_you_start":
                # What is asked is text. Whatever was sent in its place is read as text (nothing for
                # none or false), where it used to be answered with a Python error.
                out = m.before_you_start(_text_of(args.get("doing")), limit=_whole(args.get("limit"), 5),
                                         reply_room=room)
            elif name == "recall":
                out = m.recall(_text_of(args.get("query")), limit=_whole(args.get("limit"), 5),
                               reply_room=room)
            elif name == "candidates":
                out = m.candidates(_text_of(args.get("query")))
            elif name == "drill":
                out = m.drill(args.get("summary_id", ""), reply_room=room)
            elif name == "get":
                out = m.read_cards(args.get("ids") or [], reply_room=room)
            elif name == "store_summary":
                out = m.store_summary(args.get("text", ""), args.get("source_ids") or [],
                                      summary_id=args.get("summary_id"))
            elif name == "stats":
                out = m.stats()
            elif name == "guidance":
                out = m.guidance()
                if args.get("full"):
                    from signal_engine.operating_manual import _DETAIL
                    out["manual"] = _DETAIL
            elif name == "import_notes":
                out = m.import_notes(args.get("path", ""), sections=args.get("sections"),
                                     apply=bool(args.get("apply", True)))
            elif name == "list":
                out = m.list_cards(kind=args.get("kind"), pinned=args.get("pinned"),
                                   include_archived=bool(args.get("include_archived", False)),
                                   include_older=bool(args.get("include_older", True)),
                                   include_retired=bool(args.get("include_retired", False)),
                                   contains=args.get("contains"), limit=args.get("limit"),
                                   unlabelled=bool(args.get("unlabelled", False)),
                                   long=bool(args.get("long", False)),
                                   offset=_whole(args.get("offset"), 0), reply_room=room)
            elif name == "relabel":
                out = m.relabel(args.get("ids") or [], volatility=args.get("volatility"),
                                basis=args.get("basis"))
            elif name == "delete":
                out = m.delete(args.get("ids") or [])
            elif name == "unpin":
                out = m.unpin(args.get("ids") or [])
            elif name == "knowledge_gaps":
                out = m.knowledge_gaps(slots=args.get("slots"))
            elif name == "configure":
                out = m.configure(args)
            elif name == "use_scope":
                try:
                    switch_scope(scope=args.get("scope"), path=args.get("path"), asked=True)
                    m = memory()                           # re-fetch: now the switched-to scope
                    out = {"switched": True, "path": getattr(m.store, "path", None), "stats": m.stats()}
                except (OSError, ValueError) as e:
                    # A name that cannot be a file (too long, half an emoji). It used to become the
                    # memory in use, and every call after it failed.
                    m = memory()
                    out = {"switched": False, "path": getattr(m.store, "path", None),
                           "error": ("There is a file there already and it is not a memory file (or cannot "
                                     "be read as one). It was left as it is, and the memory in use is "
                                     "unchanged. Choose another path, or ask the user to move the file."
                                     if isinstance(e, _NotAMemoryFile) else
                                     f"That cannot be used as a memory file ({type(e).__name__}): a "
                                     "shorter name, in plain letters, will do. The memory in use is "
                                     "unchanged.")}
            elif name == "set_context_card":
                out = m.set_context_card(args.get("agent", ""), identity=args.get("identity"),
                                         focus=args.get("focus"), priorities=args.get("priorities"),
                                         goals=args.get("goals"), capabilities=args.get("capabilities"))
            elif name == "context_cards":
                out = m.context_cards(agent=args.get("agent"))
            elif name == "id_card":
                out = m.id_card(agent=args.get("agent"), introduce=bool(args.get("introduce", False)))
            elif name == "cold_cards":
                out = m.cold_cards(min_idle=args.get("min_idle"),
                                   max_uses=_whole(args.get("max_uses"), 0),
                                   older_than_days=args.get("older_than_days"), reply_room=room)
            elif name == "procedure_outcome":
                out = m.procedure_outcome(args.get("ids") or [], args.get("outcome", ""))
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown tool: {str(name)[:200]}"}}
            if isinstance(out, dict):
                out.update(_extras(m, name, idle))
                _oriented = True
                # The tools that size their own reply are measured here as well. They fit card
                # TEXT; a behaviour note with an enormous title went out at well over a reply's size.
                # Only get is left alone: asked for one card, it sends that card whole.
                if name != "get":
                    out = _cut_to_fit(out)
            # The reply text keeps its own characters. Escaped, every accented letter and every
            # dash cost six characters ("\\u2014"), so a reply in French ran much longer and one
            # in Japanese six times as long: past the size at which a host sets a reply aside in a
            # file. The line written to the pipe below is still plain ASCII.
            result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]}
        except Exception as e:
            # An error says back what it could not use, and what it was handed can be any size
            # (cold_cards(older_than_days=<a very long text>) was answered with all of it).
            said = f"Error: {e}"
            return {"jsonrpc": "2.0", "id": mid,
                    "result": {"content": [{"type": "text", "text": said if len(said) <= 2000 else said[:2000] + "…"}],
                               "isError": True}}
    elif method is not None and mid is None:
        return None
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {str(method)[:200]}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(stdin=None, stdout=None, memory=_memory):
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        # Whatever one line does, the next is still read. A line that cannot be read is passed
        # over however the reading stopped: a number with thousands of digits and brackets nested
        # very deep stop it in ways of their own, and each ended the server (review, 2026-12-27).
        # An answer that cannot be written out is answered as any other failure is.
        try:
            msg = json.loads(line)
        except Exception:
            continue
        try:
            resp = handle_message(msg, memory)
            out = None if resp is None else json.dumps(resp)
        except Exception as e:
            out = (json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": f"Internal error: {str(e)[:200]}"}})
                   if isinstance(msg, dict) and msg.get("id") is not None else None)
        if out is not None:
            stdout.write(out + "\n")
            stdout.flush()


def main():
    serve()


if __name__ == "__main__":
    main()
