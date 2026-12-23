"""Token estimation utility with hash-keyed LRU caching.

Uses `tiktoken` (cl100k_base / o200k_base) when installed, with a fast,
deterministic calibrated heuristic fallback so the proxy works offline with
zero native dependency failures.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from functools import lru_cache

try:
    import tiktoken  # type: ignore
except ImportError:  # pragma: no cover
    tiktoken = None

_TOKEN_CHUNK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]|\s+")

# Bounded LRU cache: (encoding_name, sha256_hex) -> exact token count.
# Turns O(N^2) multi-turn re-tokenization into O(1) for unchanged prefix units!
_HASH_TOKEN_CACHE: OrderedDict[tuple[str, str], int] = OrderedDict()
_HASH_TOKEN_CACHE_MAX = 16_384


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str):
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:  # pragma: no cover
        return None


def _select_encoding_name(model: str) -> str:
    lower = model.lower()
    if any(k in lower for k in ("gpt-4o", "o1", "o3", "o4", "gpt-5")):
        return "o200k_base"
    return "cl100k_base"


def count_tokens(text: str, model: str = "") -> int:
    """Count (or accurately estimate) tokens for a text or JSON payload."""
    if not text:
        return 0

    enc = _get_encoding(_select_encoding_name(model))
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))

    # Calibrated fallback (~3.7 chars/token on prose + code + JSON punctuation)
    chunks = _TOKEN_CHUNK_RE.findall(text)
    est = 0.0
    for ch in chunks:
        n = len(ch)
        if ch.isspace():
            est += max(0.25, n / 4.0)
        elif n <= 4:
            est += 0.85
        else:
            est += math.ceil(n / 3.8)
    return max(1, int(round(est)))


def count_tokens_cached(content_hash: str, text: str, model: str = "") -> int:
    """Count tokens using an LRU cache keyed by `(encoding_name, content_hash)`."""
    if not text:
        return 0
    enc_name = _select_encoding_name(model)
    key = (enc_name, content_hash)
    cached = _HASH_TOKEN_CACHE.get(key)
    if cached is not None:
        _HASH_TOKEN_CACHE.move_to_end(key)
        return cached

    toks = count_tokens(text, model=model)
    _HASH_TOKEN_CACHE[key] = toks
    if len(_HASH_TOKEN_CACHE) > _HASH_TOKEN_CACHE_MAX:
        _HASH_TOKEN_CACHE.popitem(last=False)
    return toks


def tokenizer_backend() -> str:
    """Return the active tokenizer backend name."""
    if _get_encoding("cl100k_base") is not None:
        return "tiktoken"
    return "heuristic-fallback"
