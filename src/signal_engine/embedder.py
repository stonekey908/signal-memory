"""Pluggable embedder — turns text into vectors for semantic (meaning) search.

``MockEmbedder`` (deterministic, no key) for tests; ``LocalEmbedder`` (on-device, no key) for the
product. Same interface, swap freely. This module must stay free of API clients and credentials:
it ships to users.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Optional, Protocol, runtime_checkable


EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one vector per input text."""
        ...


class MockEmbedder:
    """Deterministic hash bag-of-words embeddings (no key). Same text -> same vector;
    texts sharing words -> higher cosine. For tests/offline only.
    """

    name = "mock"

    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def _vec(self, text: str) -> List[float]:
        v = [0.0] * self.dim
        for tok in (text or "").lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]




class LocalEmbedder:
    """Fully-local, offline embedder via sentence-transformers.

    No API key, runs on your own machine. The model is downloaded once; a saved copy is loaded from
    its own folder, because loading it by name makes the library ask the site it came from about its
    files every time, and wait when that site is busy. Default ``all-MiniLM-L6-v2`` is small (~90MB,
    384-dim) and fast. The model loads lazily on first use so importing this module stays cheap
    and keyless. Requires the sentence-transformers package (the ``local`` extra).

    Note: embeddings are NOT interchangeable with OpenAI's (different dimensions), so a store
    built with one embedder must not be reused with another — pick one per memory store.
    """

    name = "local"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self.dim = 384 if "MiniLM-L6" in model_name else 0   # set precisely on first load

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            folder = self._saved_in()
            if folder and self._complete(folder):          # everything is here: nothing to ask anybody
                try:
                    self._model = SentenceTransformer(folder)
                except Exception:                          # a damaged copy: load it the usual way below
                    self._model = None
            if self._model is None:
                self._model = SentenceTransformer(self.model_name)
            self.dim = self._model.get_sentence_embedding_dimension()
        return self._model

    @staticmethod
    def _weights_in(folder: str) -> bool:
        """Are the model's weights in this folder, and whole? A safetensors file says in its
        first bytes how long it must be, so one cut short is known without reading it."""
        import json
        import os
        import struct
        path = os.path.join(folder, "model.safetensors")
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                head = struct.unpack("<Q", f.read(8))[0]
                if not 0 < head < min(size, 100_000_000):
                    return False
                tensors = json.loads(f.read(head))
            return size == 8 + head + max(t["data_offsets"][1] for name, t in tensors.items() if name != "__metadata__")
        except (OSError, ValueError, KeyError, TypeError, IndexError, struct.error):
            pass
        try:
            return os.path.getsize(os.path.join(folder, "pytorch_model.bin")) > 0
        except OSError:
            return False

    @classmethod
    def _model_in(cls, folder: str) -> bool:
        """Is everything the model library loads in this folder: the settings, the weights, and
        the parts the model is put together from? Asked strictly, because the answer "yes" is
        believed without loading anything, and "no" only costs one try at loading."""
        import json
        import os
        def settings(*where) -> bool:                       # a file of settings that can be read as one
            with open(os.path.join(folder, *where, "config.json")) as f:
                return isinstance(json.load(f), dict)
        try:
            if not settings() or not cls._weights_in(folder):
                return False
            with open(os.path.join(folder, "modules.json")) as f:
                parts = json.load(f)
            return all(settings(part["path"])
                       for part in parts if part.get("path") and str(part.get("type", "")).endswith("Pooling"))
        except Exception:                                  # whatever the files hold: "no" is found out by loading
            return False

    @staticmethod
    def _complete(folder: str) -> bool:
        """Are the files here that the library does not miss when they are gone? Without its settings
        for long texts, or without its words, a model still loads and gives other vectors. A copy that
        lacks one is loaded by name, which fetches what is missing."""
        import os
        try:
            return all(os.path.getsize(os.path.join(folder, name)) > 0
                       for name in ("sentence_bert_config.json", "tokenizer.json"))
        except OSError:
            return False

    def saved(self) -> bool:
        """Is the model known to be on this machine, weights and all? Looked up where models are
        kept, by reading folders and nothing else: no library is loaded to answer. A folder
        given as the model's name; else the cache the model library would use: the folder
        ``SENTENCE_TRANSFORMERS_HOME`` names if it is set, otherwise ``HF_HUB_CACHE``, or ``hub``
        under ``HF_HOME``, or under ``~/.cache/huggingface``. False means "not found where I
        looked", never "not there": the caller then finds out by using it. (A folder with its
        settings and no weights is not a saved model: one such said "hybrid" until the first
        search failed.)"""
        return self._model is not None or self._saved_in() is not None

    def _saved_in(self) -> Optional[str]:
        """The folder that holds the saved model, or None if it is not where ``saved`` looks."""
        import os
        if os.path.isdir(self.model_name):
            return self.model_name if self._model_in(self.model_name) else None
        env = os.environ
        cache = (env.get("SENTENCE_TRANSFORMERS_HOME") or env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
                 or os.path.join(env.get("HF_HOME") or os.path.join(env.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"),
                                                                     "huggingface"), "hub"))
        name = self.model_name if "/" in self.model_name else f"sentence-transformers/{self.model_name}"
        try:
            repo = os.path.join(cache, "models--" + name.replace("/", "--"))
            with open(os.path.join(repo, "refs", "main")) as f:        # which copy the library will load
                folder = os.path.join(repo, "snapshots", f.read().strip())
            return folder if self._model_in(folder) else None
        except (OSError, ValueError):                      # not there, or not text
            return None

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vecs = self._ensure().encode(list(texts), normalize_embeddings=True)
        return [v.tolist() for v in vecs]
