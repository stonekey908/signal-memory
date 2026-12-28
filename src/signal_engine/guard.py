"""The key guard: credentials are taken out of anything that is about to be written.

Part of the product: it ships in the plugin, and imports nothing outside it."""

from __future__ import annotations

import gc
import json
import re


# --- credential guard -------------------------------------------------------------------------
# Memory is a plain JSON file on disk, shared across a scope, and cards outlive the session that
# wrote them. An agent extracting "durable facts" from a coding session will otherwise persist an
# API key. Telling it not to is an instruction; this is enforcement.
#
# REDACT, don't refuse. Refusing loses the whole card including the legitimate fact around the
# secret ("deploy with TOKEN=sk-... via railway up" is worth keeping, minus the token). Redaction
# keeps the fact, drops the value, and reports what happened so the agent can tell the user.
#
# Patterns are chosen for PRECISION over recall: a vendor-prefixed key is unambiguous, so it is
# matched anywhere; a generic "token = ..." only counts with an assignment AND a long opaque value,
# so "the deploy token lives in 1Password" and "run tests with make test" are untouched. This
# guard is a floor against the obvious accident, NOT a DLP system.
# A name, a sign, a long value. (?=...) is what must follow a name's first letter for the rest
# to match at all: the run of letters it is in (and "-key" after api, access or private), then
# the sign and sixteen characters of a value. Without it a long run holding the name many
# times ("tokentokentoken...", 200,000 characters) was read to its end once for every time the
# name is in it: two minutes for one save, and longer in the published version. A filter only:
# it lets through every text the pattern matches.
_ASSIGNED = (r"""(?=\w*(?:(?:(?<=api)|(?<=access)|(?<=private))-key\w*)?\s*[:=]\s*['"]?[A-Za-z0-9+/_-]{16})"""
             r"""(\w*(?:api[_-]?key|secret|password|passwd|token|access[_-]?key|private[_-]?key)\w*"""
             r"""\s*[:=]\s*)(['"]?)[A-Za-z0-9+/_-]{16,}(['"]?)""")

_SECRET_PATTERNS = [
    # Vendor-prefixed keys are unambiguous, so they are matched anywhere and replaced whole.
    ("Anthropic key",     re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), "[redacted: credential]"),
    ("OpenAI key",        re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"), "[redacted: credential]"),
    ("GitHub token",      re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"),
                          "[redacted: credential]"),
    ("Slack token",       re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"), "[redacted: credential]"),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[redacted: credential]"),
    ("Google API key",    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"), "[redacted: credential]"),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
                          "[redacted: credential]"),
    ("JWT",               re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
                          "[redacted: credential]"),
    # Keep the scheme + host: "it is a postgres db at db.internal" is a fact worth keeping.
    # Read by ``_redact_url_credentials``, not by a pattern: see there.
    ("credentials in a URL", None, None),
    # Keep the NAME of the setting, drop the value: "RAILWAY_TOKEN=[redacted]" still records which
    # credential the project uses and where it is set. Requires an assignment AND a long opaque
    # value, so prose like "the deploy token lives in 1Password" is untouched.
    ("assigned secret",
     # \w* on both sides so RAILWAY_TOKEN / MY_API_KEY / db_password match too — "_" is a word
     # char, so a bare \btoken\b never fires inside RAILWAY_TOKEN.
     # WHERE IT STARTS is worked out in ``_redact_assigned``, not here: this pattern is tried
     # only where a run of letters starts, and there the look-ahead reads the run once.
     # NOTHING ELSE is allowed between the name, the sign and the value. A version that let
     # quotes, brackets, backticks and asterisks stand there rewrote ordinary lines about
     # tokens: `total_tokens = (prompt_tokens_count + ...)`, `secrets: [NPM_PUBLISH_TOKEN, ...]`,
     # "token_endpoint_auth_method": "client_secret_basic" (review, 2026-12-27).
     # THE QUOTES ROUND A VALUE ARE KEPT (the published pattern took them out with the value):
     # {"cmd": "deploy --token=<value>"} lost the quote that closed it, and what is no longer
     # JSON cannot be read as the structure it is by the reading that follows.
     # (?=\w): and a name starts with a letter. Without it the look-ahead was run from every
     # space of a long run of spaces, each time to the run's end: a text of 150,000 spaces
     # took two and a half minutes (found by timing generated texts; the published pattern
     # gives up at once there).
     re.compile(r"(?i)(?<!\w)(?=\w)" + _ASSIGNED), r"\1\2[redacted]\3"),
]
_ASSIGNED_AT_A_RUN = _SECRET_PATTERNS[-1][1]
_ASSIGNED_HERE = re.compile("(?i)" + _ASSIGNED)
_KEY_BLOCK = next(pat for name, pat, _ in _SECRET_PATTERNS if name == "private key block")
_KEY_BLOCK_END = re.compile(r"-----END [A-Z ]*PRIVATE KEY-----")


def _redact_assigned(text: str, put: str = r"\1\2[redacted]\3"):
    """A long value set against a name: ``PASSWORD=...``, ``api_key: "..."``. Returns the text and
    whether anything was taken out.

    The published pattern could start anywhere, and was tried from every letter of a long run
    (a hash dump, base64): a card holding 40,000 such characters took a minute to save. A
    match that exists from the middle of a run of letters also exists from the run's first
    letter, so the pattern is tried only where a run starts, with ONE exception, which is
    why this is a loop and not one substitution: the run's first letters can belong to the
    match before. In "token=<value>とpassword=<value>" (no spaces, as Japanese is written) the
    first value ends at と, and the published pattern read the second secret from there. So
    after each match the pattern is tried once more exactly where that match ended.

    Two shorter ways were both wrong. Trying only where a run starts lost that second secret
    (found by comparing 3.8 million random texts with the published pattern). Trying also
    wherever the text turns from Latin letters to another script read a text of alternating
    scripts ("aあaあ...", 20,000 characters) to its end ten thousand times (review, 2026-12-27)."""
    out, copied = [], 0
    m = _ASSIGNED_AT_A_RUN.search(text)
    while m:
        out += [text[copied:m.start()], m.expand(put)]
        copied = m.end()
        m = _ASSIGNED_HERE.match(text, copied) or _ASSIGNED_AT_A_RUN.search(text, copied)
    return ("".join(out) + text[copied:], True) if out else (text, False)


_NAMES = r"(?:api[_-]?key|secret|password|passwd|token|access[_-]?key|private[_-]?key)"
_SECRET_NAME = re.compile("(?i)" + _NAMES)                 # is a secret named anywhere in a text?
_KEY_ENDS = re.compile("(?i)" + _NAMES + r"[\s:=]*$")      # the name of an entry ENDS with one
_OPAQUE = re.compile(r"""['"]?[A-Za-z0-9+/_.=-]{16,}['"]?""")
_MARK = re.compile(r"\[redacted(?:: credential)?\]")        # what a reading leaves where a secret was
_OPAQUE_LEFT = re.compile(r"""['"]?[A-Za-z0-9+/_.=-]+['"]?""")   # the rest of a value a piece was taken from
# A JSON or Python entry written inside a text, name and value both in quotes: "password": "..."
_QUOTED_ENTRY = re.compile(r"""(["'])([\w .-]{1,80})\1(\s*:\s*)(["'])[A-Za-z0-9+/_.=-]{16,}\4""")
_JSON = json.JSONDecoder()
_JSON_TEXT = re.compile(r'"(?:[^"\\]|\\.)*"')            # one text inside a JSON object, as written
_EMBEDDED_TRIES = 200         # objects looked for in one text
_EMBEDDED_READS = 30          # and how many times over the tries that fail may read a long text
_EMBEDDED_FLOOR = 2_000_000   # (characters: a text under 10,000 can be read whole by every try)


def _names_a_secret(key) -> bool:
    """Does the NAME of an entry say its value is a secret? It does when the name ends with one
    of the words (password, db_password, API_KEY, accessToken, "password:"), not when the word
    is inside a longer one or leads it: tokenizer, max_tokens, token_endpoint_auth_method,
    secret_name, private_key_path, jsonwebtoken. Those are settings ABOUT secrets, and their
    values are ordinary words."""
    if not isinstance(key, str):
        return False
    m = _KEY_ENDS.search(key)
    if not m:
        return False
    i = m.start()
    return i == 0 or not key[i - 1].isalnum() or (key[i].isupper() and key[i - 1].islower())


_URL_USERINFO = re.compile(r"://[^\s:/@]+:[^\s:/@]{4,}@")
_SCHEME = frozenset("abcdefghijklmnopqrstuvwxyz0123456789+.-")
_WORD = re.compile(r"\w")


def _redact_key_blocks(text: str):
    """A private key: everything from the line that BEGINs one to the line that ENDs it. The
    published pattern, read only as far as the last line that can end a block: with such a
    line ahead of them and none after, 7,000 lines that begin one were each read to the end
    of the text (200,000 characters: ten seconds, in the published version too).

    The last such line is looked for from the end, one place at a time. Looked for from the
    start, the way a pattern finds things one after another, a line that shares its dashes
    with the one before it was passed over ("-----END PRIVATE KEY-----END PRIVATE KEY-----"
    holds two), and a block the published pattern took out was left (review, 2026-12-27)."""
    end = len(text)
    while True:
        at = text.rfind("-----END ", 0, end)
        if at < 0:
            return text, False
        last = _KEY_BLOCK_END.match(text, at)
        if last:
            break
        end = at + 8                                       # the next one to the left of this
    head = _KEY_BLOCK.sub("[redacted: credential]", text[:last.end()])
    return (head + text[last.end():], True) if head != text[:last.end()] else (text, False)


_JWT_PART = re.compile(r"[A-Za-z0-9_-]*")


def _redact_jwts(text: str, after=_WORD):
    """A signed token: "eyJ" where a word starts, then three runs of ten or more letters, digits,
    "_" or "-" with a full stop between them. The published pattern is
    ``\\beyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}`` and this reads the same
    texts. It is written out by hand because the pattern read one long run from every "eyJ" in
    it ("eyJaaaaaaaaaa-" 14,000 times over: three seconds, in the published version too): every
    "eyJ" in one run ends at the same place, so when the first cannot be a token none can.

    ``after``: what may NOT stand before the "eyJ" (a letter, digit or "_")."""
    out, copied, at = [], 0, text.find("eyJ")
    while at >= 0:
        if at and after.match(text[at - 1]):
            at = text.find("eyJ", at + 1)
            continue
        one = _JWT_PART.match(text, at + 3).end()
        two = _JWT_PART.match(text, one + 1).end() if text[one:one + 1] == "." else one
        three = _JWT_PART.match(text, two + 1).end() if text[two:two + 1] == "." and two > one else two
        if one - at - 3 >= 10 and two - one - 1 >= 10 and three - two - 1 >= 10:
            out += [text[copied:at], "[redacted: credential]"]
            copied = one = three
        at = text.find("eyJ", max(one, at + 1))
    return ("".join(out) + text[copied:], True) if out else (text, False)


def _redact_url_credentials(text: str, after=_WORD):
    """A password in a web address: "postgres://admin:<password>@db" keeps its scheme and host.

    The published pattern is ``\\b([a-z][a-z0-9+.-]*://)[^\\s:/@]+:[^\\s:/@]{4,}@``, and this
    reads the same texts and writes the same result: a user and a password after "://", and
    before it a scheme that starts with a letter where a word starts. It is written out by hand
    because the pattern read a long run of letters and dots to its end from every dot (200,000
    such characters took 12 seconds). Two shorter fixes were both wrong: refusing to start
    inside a run let "-postgres://admin:<password>@db" through, and a limit on the scheme's
    length would not have been the same reading (review, 2026-12-27).

    ``after``: what may NOT stand before the scheme's first letter (a letter, digit or "_")."""
    out, copied = [], 0
    for m in _URL_USERINFO.finditer(text):
        at = start = m.start()
        while start and text[start - 1] in _SCHEME:
            start -= 1
        if any("a" <= text[i] <= "z" and (i == 0 or not after.match(text[i - 1])) for i in range(start, at)):
            out += [text[copied:at], "://[redacted]@"]
            copied = m.end()
    return ("".join(out) + text[copied:], True) if out else (text, False)


# THE SAME KEYS STRAIGHT AFTER A LETTER OF ANOTHER SCRIPT. The published patterns let a key start
# only where a word starts (\b), and a letter of any script counts as part of a word, so a key
# written straight after Japanese or Chinese text ("キーはsk-proj-...", with no space, as those
# are written) was never read. These let it start anywhere but after a Latin letter, a digit or
# "_" (accented letters included: "påsk-och-midsommarhelgerna" is a word, not a key). They run
# AFTER the published patterns, on what those left: run in their place, an earlier pattern
# could take a piece of text a later one needed, and a value the published guard took out
# stayed in (found by comparing random texts with the published guard, 2026-12-27).
_LATIN = r"A-Za-z0-9_\u00aa\u00b5\u00ba\u00c0-\u024f\u1e00-\u1eff"
_LATIN_CHAR = re.compile(f"[{_LATIN}]")
_START, _END = f"(?<![{_LATIN}])", f"(?![{_LATIN}])"
_GLUED_PATTERNS = [
    ("Anthropic key",     re.compile(_START + r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI key",        re.compile(_START + r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("GitHub token",      re.compile(_START + r"(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("Slack token",       re.compile(_START + r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("AWS access key id", re.compile(_START + r"(?:AKIA|ASIA)[0-9A-Z]{16}" + _END)),
    ("Google API key",    re.compile(_START + r"AIza[0-9A-Za-z_-]{30,}")),
]


def _in_place(written: str, value, clean) -> str:
    """A JSON object as it was written, with only the texts the guard changed written anew.

    Written out afresh from what was read, the whole object changed: "python": 3.10 came back
    as 3.1, 1e400 as Infinity, an object set out over ten lines as one line, and the first of
    two entries with one name was gone (review, 2026-12-27). The texts of an object stand in
    it in the order they are read (each name, then what it holds), so the ones to change are
    found by counting. Anything that does not add up (a name the guard changed, a name used
    twice, what comes back not being what was meant) raises, and the caller writes the object
    out afresh as before: a secret is never left in for the sake of the layout."""
    swaps = []                                             # for each text in the object, in order: None, or what to write

    def walk(was, now):
        if isinstance(was, dict):
            if not isinstance(now, dict) or list(was) != list(now):
                raise ValueError("a name changed")
            for name in was:
                swaps.append(None)
                walk(was[name], now[name])
        elif isinstance(was, list):
            if not isinstance(now, list) or len(was) != len(now):
                raise ValueError("a list changed")
            for one, other in zip(was, now):
                walk(one, other)
        elif isinstance(was, str):
            if not isinstance(now, str):
                raise ValueError("a text became something else")
            swaps.append(None if was == now else now)
    walk(value, clean)
    if len(_JSON_TEXT.findall(written)) != len(swaps):
        raise ValueError("a name used twice, or texts that do not add up")
    todo = iter(swaps)

    def one(m):
        to = next(todo)
        return m.group(0) if to is None else json.dumps(to, ensure_ascii=False)
    out = _JSON_TEXT.sub(one, written)
    if json.loads(out) != clean:
        raise ValueError("not what was meant")
    return out


def _redact_embedded(text: str):
    """JSON objects written inside a text (a pasted setting in a note, a line of a notes file):
    'the rule is {"password": {"value": "..."}} and nothing else'. Each object is read as the
    structure it is, by ``_redact_any``, and written back only if something was found in it.
    A text with no name of a secret in it is not looked at."""
    found, out, copied, skip, tries = [], [], 0, 0, 0
    # Objects opened and never closed are each read to the end of the text before the reading
    # fails: 200 of them round 200,000 characters of nested lists took two seconds, where the
    # published guard, which reads no structure, takes none. So the tries that fail may read
    # the text thirty times over between them, which is thirty objects open round a secret.
    room = max(_EMBEDDED_READS * len(text), _EMBEDDED_FLOOR)
    # The collector is paused while the objects are read. What is read is a tree, with nothing
    # in it for the collector to find, but every list and object read counts towards its next
    # run, and a full run looks at everything the process holds: with the search model's
    # library loaded, 100,000 small lists read thirty times over cost three and a half seconds
    # in collector runs alone (Python 3.9 to 3.11; later versions do not run it in mid-reading).
    collecting = gc.isenabled()
    gc.disable()
    try:
        for m in re.finditer(r"\{", text):
            at = m.start()
            if at < skip:
                continue                                       # inside an object already read
            if tries >= _EMBEDDED_TRIES or room <= 0:
                break
            tries += 1
            try:
                value, end = _JSON.raw_decode(text, at)
                clean, f = _redact_any(value) if value else (value, [])
            except (ValueError, RecursionError) as e:
                # How far it read: to the place the error names, or to the end of the text when
                # it names none (and for a string that never ends it names where that began).
                named = isinstance(e, json.JSONDecodeError) and not e.msg.startswith("Unterminated")
                room -= (e.pos if named else len(text)) - at
                continue
            skip = end
            if f:
                try:
                    anew = _in_place(text[at:end], value, clean)
                except Exception:                          # whatever did not add up: written out afresh, as before
                    anew = json.dumps(clean, ensure_ascii=False)
                out += [text[copied:at], anew]
                copied = end
                found += f
    finally:
        if collecting:
            gc.enable()
    return ("".join(out) + text[copied:], found) if found else (text, [])


def _redact_secrets(text: str):
    """Return (clean_text, [what was found]). Empty list means nothing was touched.

    The patterns of ``_SECRET_PATTERNS`` are the published ones, and they read what the
    published guard read. Three readings are added. Two are for a secret held under its name
    in structured data written out as text, and both ask the name to END with the word
    (``_names_a_secret``): a JSON object inside the text, read as a structure; and one entry
    with name and value in quotes ("password": "..."). The third is for a key written
    straight after a letter of another script (``_GLUED_PATTERNS``)."""
    if not text:
        return text, []
    found = []
    # 1. WHAT THE PUBLISHED GUARD READ, FIRST, on the text as it was sent. Every reading added
    # since comes after it and works on what it left, so nothing it took out can stay in
    # because of them. Run before it, an added reading changed the text a published pattern
    # was about to match: a JSON object written back with a space in it broke a web address
    # that ran across it, and a long name taken out first ("db_password_for_reporting = ...")
    # left its value behind (found by comparing random texts with the published guard).
    for name, pat, repl in _SECRET_PATTERNS:
        if pat is None:
            text, hit = _redact_url_credentials(text)
        elif name == "JWT":
            text, hit = _redact_jwts(text)
        elif name == "assigned secret":
            text, hit = _redact_assigned(text)
        elif name == "private key block":
            text, hit = _redact_key_blocks(text)
        else:
            hit = bool(pat.search(text))
            if hit:
                text = pat.sub(repl, text)
        if hit:
            found.append(name)
    # 2. A secret held under its name in structured data written out as text.
    if _SECRET_NAME.search(text):
        if "{" in text:
            text, more = _redact_embedded(text)
            found += more
        if '"' in text or "'" in text:
            taken = []

            def entry(m):
                if not _names_a_secret(m.group(2)):
                    return m.group(0)
                taken.append(m.group(2))
                return f"{m.group(1)}{m.group(2)}{m.group(1)}{m.group(3)}{m.group(4)}[redacted]{m.group(4)}"
            text = _QUOTED_ENTRY.sub(entry, text)
            if taken:
                found.append("assigned secret")
    # 3. The same keys straight after a letter of another script.
    if not text.isascii():                                 # with only ASCII there is nothing they add
        for name, pat in _GLUED_PATTERNS:
            if pat.search(text):
                found.append(name)
                text = pat.sub("[redacted: credential]", text)
        if text.count(".") >= 2:
            text, hit = _redact_jwts(text, after=_LATIN_CHAR)
            if hit:
                found.append("JWT")
        if "://" in text:
            text, hit = _redact_url_credentials(text, after=_LATIN_CHAR)
            if hit:
                found.append("credentials in a URL")
    return text, found


def _redact_any(value, keys: bool = False, _named: bool = False):
    """Redact credentials in a string, or in every string inside a list, tuple or dict, however
    deep. Numbers, booleans and None pass through. Returns (clean_value, [what was found]).

    Besides what ``_redact_secrets`` finds in one string, a value is taken out when its NAME
    says what it is and the name is the key it is held under ({"password": "..."},
    {"password": {"value": "..."}}, {"api_key": ["old", "..."]}, {"token": "Bearer ..."}).
    ``_named`` is set inside such a place, and there any run of 16 or more letters and digits
    is a secret. A list is read item by item and nothing more: a rule that took the item after
    a bare name for its value replaced keywords (["oauth2", "token", "oauth2-client-credentials"]).

    The save path used to NAME the fields it scanned. Field check, 2026-12-25: a test key in a
    behaviour note's ``friction`` or ``sentiment`` went to disk as it was, because neither was on
    the list, and the reply still said "redacted" for the one field that was. Walking every string
    means a field added later cannot be forgotten. (``keys`` is kept for its callers: the names
    of an object's entries are always read.)"""
    if isinstance(value, str):
        clean, found = _redact_secrets(value)              # what the published guard read, first
        if _named:
            # Then every run of 16 or more letters and digits, and every run the reading above
            # took a piece out of ("token=[redacted].Zz9": what is left of one value).
            parts = re.split(r"(\s+)", clean)
            hit = [i for i, part in enumerate(parts) if _OPAQUE.fullmatch(part)
                   or (_MARK.search(part) and _OPAQUE_LEFT.fullmatch(_MARK.sub("", part)))]
            if hit:
                for i in hit:
                    parts[i] = "[redacted]"
                return "".join(parts), ["assigned secret"] + found
        return clean, found
    if isinstance(value, (list, tuple)):
        out, found = [], []
        for v in value:
            clean, f = _redact_any(v, keys, _named)
            out.append(clean)
            found += f
        return (tuple(out) if isinstance(value, tuple) else out), found
    if isinstance(value, dict):
        out, found = {}, []
        for k, v in value.items():
            under = _named or _names_a_secret(k)
            if isinstance(k, str):
                k, f = _redact_secrets(k)
                found += f
            clean, f = _redact_any(v, keys, under)
            out[k] = clean
            found += f
        return out, found
    return value, []


# What a write that is not a card save tells the agent when the guard fired (a summary, an agent
# profile, a settings change). store_signals keeps its own wording, which names the card.
_REDACTED_WARNING = (
    "A credential was found in what you tried to store and has been REDACTED before saving — "
    "memory is a plain file on disk and outlives this session. The rest was kept. Store the fact "
    "and where the secret lives, never its value, and tell the user this happened.")


def _guard_note(found) -> dict:
    """The reply keys for a redaction: empty when nothing was found, so a clean write is unchanged."""
    return {"redacted": sorted(set(found)), "warning": _REDACTED_WARNING} if found else {}
