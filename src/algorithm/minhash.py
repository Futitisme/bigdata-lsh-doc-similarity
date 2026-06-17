"""MinHash signatures  ---  OWNED BY PERSON 2 (baseline by Person 1).

Builds ``num_hashes`` random hash functions of the form ``h(x) = (a*x + b) mod p``
(universal hashing) and computes, for each one, the minimum hashed value over a
document's shingle set. The resulting signature estimates Jaccard similarity:
the probability that two documents share a given MinHash value equals their
Jaccard similarity.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# A Mersenne prime larger than the 32-bit shingle space, used as the modulus.
_PRIME = (1 << 61) - 1


@dataclass(frozen=True)
class HashFunctions:
    """The (a, b) coefficients for ``num_hashes`` universal hash functions."""

    a: tuple[int, ...]
    b: tuple[int, ...]
    prime: int = _PRIME

    def __len__(self) -> int:
        return len(self.a)


def generate_hash_functions(num_hashes: int, seed: int = 42) -> HashFunctions:
    """Deterministically generate ``num_hashes`` hash-function coefficients."""
    rng = random.Random(seed)
    a = tuple(rng.randrange(1, _PRIME) for _ in range(num_hashes))
    b = tuple(rng.randrange(0, _PRIME) for _ in range(num_hashes))
    return HashFunctions(a=a, b=b)


def minhash_signature(shingles: set[int], hashes: HashFunctions) -> list[int]:
    """Compute the MinHash signature of a shingle set.

    Returns a list of length ``len(hashes)``. Empty documents get a signature
    of ``prime`` values (a sentinel that never collides with real minima).
    """
    prime = hashes.prime
    if not shingles:
        return [prime] * len(hashes)
    signature = []
    for a, b in zip(hashes.a, hashes.b):
        signature.append(min(((a * s + b) % prime) for s in shingles))
    return signature
