"""MinHash signatures  ---  OWNED BY PERSON 2.

Builds ``num_hashes`` random hash functions of the form ``h(x) = (a*x + b) mod p``
(universal hashing) and computes, for each one, the minimum hashed value over a
document's shingle set. The resulting signature estimates Jaccard similarity:
the probability that two documents share a given MinHash value equals their
Jaccard similarity.

Performance: the signature is computed with a single vectorised NumPy expression
(all ``num_hashes`` functions against all shingles at once) instead of a Python
double loop, which is the dominant cost of MinHashing.

Why a 31-bit prime: vectorising in ``int64`` requires ``a*s + b`` to stay below
2**63. With the Mersenne prime ``2**31 - 1`` every factor is < 2**31, so the
product is < 2**62 and never overflows. The shingle universe (2**31 buckets) is
vastly larger than any document's shingle count, so collisions are negligible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Mersenne prime 2**31 - 1: large enough to avoid shingle collisions, small
# enough that (a*s + b) fits in a signed 64-bit integer for vectorised math.
_PRIME = (1 << 31) - 1


@dataclass(frozen=True)
class HashFunctions:
    """The (a, b) coefficients for ``num_hashes`` universal hash functions."""

    a: np.ndarray  # shape (num_hashes,), int64, in [1, prime)
    b: np.ndarray  # shape (num_hashes,), int64, in [0, prime)
    prime: int = _PRIME

    def __len__(self) -> int:
        return int(self.a.shape[0])


def generate_hash_functions(num_hashes: int, seed: int = 42) -> HashFunctions:
    """Deterministically generate ``num_hashes`` hash-function coefficients."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _PRIME, size=num_hashes, dtype=np.int64)
    b = rng.integers(0, _PRIME, size=num_hashes, dtype=np.int64)
    return HashFunctions(a=a, b=b)


def minhash_signature(shingles: set[int], hashes: HashFunctions) -> list[int]:
    """Compute the MinHash signature of a shingle set.

    Returns a list of length ``len(hashes)``. Empty documents get a signature
    of ``prime`` values (a sentinel that never collides with real minima, which
    lie in ``[0, prime)``).
    """
    prime = hashes.prime
    if not shingles:
        return [prime] * len(hashes)

    # Reduce shingles into [0, prime) once, then hash every (function, shingle)
    # pair in a single outer product and take the per-function minimum.
    s = np.fromiter(shingles, dtype=np.int64, count=len(shingles)) % prime
    hashed = (np.multiply.outer(hashes.a, s) + hashes.b[:, None]) % prime
    return hashed.min(axis=1).tolist()
