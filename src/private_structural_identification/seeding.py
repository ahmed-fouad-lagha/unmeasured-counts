"""Deterministic, process-independent seed derivation for reproducible experiments.

Python's built-in :func:`hash` is salted per process (``PYTHONHASHSEED``), so
seeding a generator with ``hash((...))`` makes results non-reproducible across
runs.  :func:`stable_seed` derives a seed from a SHA-256 digest instead, giving
identical values on every process, platform, and interpreter run.
"""

from __future__ import annotations

import hashlib

__all__ = ["stable_seed"]

# 2**63 stays comfortably inside signed 64-bit integer ranges used by NumPy.
_MODULUS = 2**63


def stable_seed(*parts: object) -> int:
    """Return a deterministic non-negative seed derived from ``parts``.

    The seed depends only on the ``repr`` of each part, so callers should pass
    simple, stable values (strings, integers, floats).  For example::

        stable_seed("adult", "Adult-T1", 2000, 1.0, 7)

    returns the same integer in every process.  Distinct tuples give distinct
    seeds with overwhelming probability.
    """
    digest = hashlib.sha256()
    for part in parts:
        digest.update(repr(part).encode("utf-8"))
        digest.update(b"\x1f")
    return int.from_bytes(digest.digest()[:8], "big") % _MODULUS
