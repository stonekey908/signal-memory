"""Plain-file store — signals on disk as JSON, keyword index, **NO embeddings**.

Built for the **LLM-as-retriever** design: retrieval is done by an LLM reading candidate
manifests, so the store needs no embedding model — a *single* LLM (e.g. Claude) does extraction
AND retrieval, a direct plug with no second model to configure. Meaning search, when it is on,
sits above this store and keeps its vectors in memory only.

Persists to a plain JSON file (signals are ``to_dict``/``from_dict`` serialisable). One corrupt
row is skipped, not fatal.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from typing import List, Optional, Sequence

from signal_engine.signal import Signal
from signal_engine.signal import _keyword_hits


class _FileLock:
    """Tiny cross-platform advisory lock (atomic O_EXCL lockfile). Serialises the read-merge-write of
    a shared scope file so two agents can't interleave. Breaks a stale lock after ``timeout`` so a
    crashed writer can't wedge the scope forever. No-op when there's no path."""

    def __init__(self, target: str, timeout: float = 8.0, poll: float = 0.02):
        self._lockfile = target + ".lock"
        self._timeout = timeout
        self._poll = poll
        self._fd = None

    def __enter__(self):
        start = time.monotonic()
        while True:
            try:
                self._fd = os.open(self._lockfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.monotonic() - start > self._timeout:
                    try:
                        os.remove(self._lockfile)          # assume stale (crashed writer); reclaim
                    except OSError:
                        pass
                else:
                    time.sleep(self._poll)

    def __exit__(self, *exc):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        try:
            os.remove(self._lockfile)
        except OSError:
            pass


class KeywordStore:
    """Duck-types the bits of the store interface the LLM path needs: ``add`` / ``all_signals`` /
    ``count`` / ``search_keyword`` / ``update``. No ``search_similar`` (that's the vector path)."""

    name = "keyword"

    def __init__(self, path: Optional[str] = None):
        self._path = path
        self._signals: List[Signal] = []
        self._next_id = 0
        # A per-instance token makes new ids (``sig-<n>-<token>``) globally unique, so two agents
        # sharing one scope file never mint the same id for different cards.
        self._token = uuid.uuid4().hex[:6]
        # Two sessions on one project share this file. ``_stamp`` is what the file looked like when
        # we last read or wrote it, so a save or a reload can tell whether someone else has written
        # since (and the single-writer path stays cheap: one stat, no re-read). ``_on_disk`` is the
        # ids it held then: a card we still hold that the file no longer has was deleted by the
        # other session. ``_forgotten`` is the ids THIS session deleted: nothing brings them back.
        self._stamp = None
        self._last_mtime: Optional[float] = None
        self._on_disk: set = set()
        self._forgotten: set = set()
        # Set when the file could not be read, or held cards that could not be: {"copy", "why"}.
        # The file is copied beside itself BEFORE this session writes over it, and the memory
        # says so. An unreadable file was read as empty and the next save replaced it (a file
        # with merge-conflict marks in it holds every card of both sides); a card that failed
        # to load was dropped and then gone from the file (review, 2026-12-26).
        self.set_aside: Optional[dict] = None
        if path and os.path.exists(path):
            self._load()

    def _read_rows(self):
        """The rows on disk, or None when the file cannot be read as a list. None is not "empty":
        a file that cannot be read says nothing about what another session did, so no card may be
        dropped on its account."""
        try:
            with open(self._path) as f:
                rows = json.load(f)
        except Exception:
            return None
        return rows if isinstance(rows, list) else None

    def _stat(self):
        try:
            st = os.stat(self._path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _mark(self) -> None:
        """Remember the file as it stands now, and which cards it holds."""
        self._stamp = self._stat()
        try:
            self._last_mtime = os.path.getmtime(self._path)
        except OSError:
            self._last_mtime = None
        self._on_disk = {s.signal_id for s in self._signals}

    def _seq_of(self, sid: str) -> int:
        parts = (sid or "").split("-")
        try:
            return int(parts[1]) if len(parts) >= 2 else -1
        except ValueError:
            return -1

    def _keep_aside(self, why: str) -> None:
        """Copy the file as it stands, once per version of it, and remember that it was needed."""
        try:
            st = os.stat(self._path)
            if not st.st_size:
                return                                  # an empty file holds nothing to keep
            copy = f"{self._path}.unreadable-{st.st_mtime_ns}"
            if not os.path.exists(copy):
                shutil.copy2(self._path, copy)
            self.set_aside = {"copy": copy, "why": why}
        except OSError:
            pass

    @staticmethod
    def _card_of(d) -> Signal:
        """One row of the file as a card. A card an older version stored with a number where
        text belongs (a keyword, a behaviour field) is read as text, so that it cannot stop
        every later call. Used wherever a row is read: at a load, and when another session's
        cards are merged in during a save."""
        s = Signal.from_dict(d)
        s.keywords = [k if isinstance(k, str) else str(k) for k in (s.keywords or []) if k is not None]
        for f in ("title", "content", "description", "sentiment", "friction", "tool_choice", "interaction",
                  "signal_id", "superseded_by", "session_ref"):
            v = getattr(s, f, None)
            if v is not None and not isinstance(v, str):
                setattr(s, f, str(v))
        # A row edited by hand: a number where a time belongs stopped recall and the briefing, a
        # number as an id stopped every call. A time that is not text is not known; ids are text.
        for f in ("created_at", "last_used"):
            if not isinstance(getattr(s, f, ""), str):
                setattr(s, f, "")
        for f in ("wins", "fails", "fail_streak"):         # "3" stopped recall; null stopped procedure_outcome
            v = getattr(s, f, 0)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:   # and -3 divided by nought in many tools
                try:
                    setattr(s, f, max(0, int(float(v))))
                except (TypeError, ValueError, OverflowError):
                    setattr(s, f, 0)
        ids = getattr(s, "source_ids", None)
        if ids is not None:
            s.source_ids = [i if isinstance(i, str) else str(i) for i in (ids if isinstance(ids, (list, tuple)) else [ids])
                            if i is not None]
        return s

    def _take(self, rows) -> None:
        """Hold exactly what these rows say, except a card this session deleted."""
        self._signals, max_seq, bad = [], -1, 0
        for d in rows:
            try:
                s = self._card_of(d)                    # skip a corrupt row, don't brick the store
            except Exception:
                bad += 1
                continue
            if s.signal_id in self._forgotten:
                continue
            self._signals.append(s)
            max_seq = max(max_seq, self._seq_of(s.signal_id or ""))
        self._next_id = max(self._next_id, max_seq + 1)
        if bad:
            self._keep_aside(f"held {bad} card{'s' if bad != 1 else ''} that could not be read, "
                             "so they are not in memory")
        self._mark()

    def _load(self) -> None:
        rows = self._read_rows()
        if rows is None:
            self._keep_aside("could not be read when this session started, so memory began empty")
            rows = []
        self._take(rows)

    @property
    def path(self) -> Optional[str]:
        return self._path

    def _drop(self, ids) -> int:
        """Take cards out of what is held, and out of every summary's list of sources."""
        before = len(self._signals)
        self._signals = [s for s in self._signals if s.signal_id not in ids]
        for s in self._signals:                     # keep summaries' source lists consistent
            src = getattr(s, "source_ids", None)
            if src:
                kept = [i for i in src if i not in ids]
                if len(kept) != len(src):
                    s.source_ids = kept
        return before - len(self._signals)

    def _save(self) -> None:
        if not self._path:
            return
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        with _FileLock(self._path):
            # Another session wrote since we last looked. What it ADDED is merged in, and what it
            # DELETED is dropped here too: writing our older copy over the file used to bring a
            # deleted card back. Skipped when we are the only writer (the stamp is unchanged), so
            # bulk ingest stays fast.
            now = self._stat()
            changed = now is not None and now != self._stamp
            rows = self._read_rows() if changed else None
            if changed and rows is None:
                self._keep_aside("was changed by another session into something that could not "
                                 "be read, and has been replaced with what this session holds")
            if rows is not None:
                there = {d.get("signal_id") for d in rows if isinstance(d, dict)}
                gone = {s.signal_id for s in self._signals
                        if s.signal_id in self._on_disk and s.signal_id not in there}
                if gone:
                    self._drop(gone)
                have = {s.signal_id for s in self._signals}
                for d in rows:
                    sid = d.get("signal_id") if isinstance(d, dict) else None
                    if sid and sid not in have and sid not in self._forgotten:
                        try:
                            self._signals.append(self._card_of(d))
                            have.add(sid)
                        except Exception:
                            pass
            # Atomic write (temp + rename): a reader never sees a half-written file.
            tmp = self._path + "." + self._token + ".tmp"
            with open(tmp, "w") as f:
                json.dump([s.to_dict() for s in self._signals], f)
            os.replace(tmp, self._path)
            self._mark()

    def add(self, signals: Sequence[Signal]) -> None:
        for s in signals:
            if s.signal_id is None:
                s.signal_id = f"sig-{self._next_id}-{self._token}"   # globally unique across writers
                self._next_id += 1
            self._signals.append(s)
        self._save()

    def sync(self):
        """Reload from disk IF another session changed the file since we last read or wrote it, so
        this session sees what the other one saved, pinned, replaced or deleted. One stat when
        nothing changed. Call it at the START of an operation, never between changing a card in
        memory and saving it: every change here is saved at once, so nothing unsaved is lost.

        Returns the ids whose card was added, removed or changed by the reload (so caches keyed
        by id can be dropped), or None when nothing was reloaded. A file that cannot be read is
        left alone: what is held in memory stays."""
        if not self._path:
            return None
        now = self._stat()
        if now is None or now == self._stamp:
            return None
        rows = self._read_rows()
        if rows is None:
            return None
        before = {s.signal_id: s.to_dict() for s in self._signals}
        self._take(rows)
        after = {s.signal_id: s.to_dict() for s in self._signals}
        return {i for i in set(before) | set(after) if before.get(i) != after.get(i)}

    def all_signals(self) -> List[Signal]:
        return list(self._signals)

    def count(self) -> int:
        return len(self._signals)

    def search_keyword(self, words: Sequence[str], k: int = 10) -> List[Signal]:
        return _keyword_hits(self._signals, words, k)

    def update(self, signal: Signal) -> None:
        self._save()            # signals are held by reference, so field changes are already live

    def update_many(self, signals: Sequence[Signal]) -> None:
        """Persist a batch of in-memory field changes with ONE file write (not one per signal).
        Avoids O(n^2) rewrites when archiving thousands of cards during a large decay."""
        self._save()            # all changes are live by reference; a single save captures them

    def delete(self, ids: Sequence[str]) -> int:
        """Hard-remove cards by id (the 'forget me' / privacy path — the only destructive op; the
        lifecycle otherwise decays + archives, never deletes). Also strips the removed ids from any
        summary's ``source_ids`` so drill-back stays consistent. Returns the count removed."""
        drop = set(ids)
        if not drop:
            return 0
        self._forgotten |= drop                     # a merge or a reload must never bring these back
        removed = self._drop(drop)
        if removed:
            self._save()
        return removed
