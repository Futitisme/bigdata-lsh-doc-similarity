"""k-shingling  ---  OWNED BY PERSON 2.

Converts a token list into a set of integer shingle ids. Each shingle is a
window of ``k`` consecutive tokens joined by a space, hashed to a 32-bit int so
that downstream MinHash works over integers rather than strings.
"""
from __future__ import annotations

import zlib


def _hash_shingle(shingle: str) -> int:
    """Stable 32-bit hash of a shingle string (crc32 is deterministic across runs)."""
    return zlib.crc32(shingle.encode("utf-8")) & 0xFFFFFFFF


def shingle(tokens: list[str], k: int) -> set[int]:
    """Return the set of hashed k-shingles for ``tokens``.

    If the document has fewer than ``k`` tokens, the whole token list is used
    as a single shingle so that short documents still produce a signature.
    """
    if k <= 0:
        raise ValueError("shingle size k must be >= 1")
    if len(tokens) < k:
        if not tokens:
            return set()
        return {_hash_shingle(" ".join(tokens))}
    # Slide a width-k window with one zip over k offset views of the list.
    # This avoids creating a fresh slice for every window position.
    windows = zip(*(tokens[offset:] for offset in range(k)))
    return {_hash_shingle(" ".join(window)) for window in windows}
