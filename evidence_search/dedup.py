"""Near-duplicate test for sibling steps.

Two steps are near-duplicates when their normalised texts have character similarity >= tau and contain the same
multiset of numbers (so "x = 3" and "x = 5" are never merged).
"""
from __future__ import annotations

import difflib
import re
from collections import Counter

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_step(text: str) -> str:
    """Drop the step marker ("N:" at the start, a trailing "Step" stop string), collapse whitespace, lower-case."""
    text = re.sub(r"^\s*\d+\s*:", " ", text)
    text = re.sub(r"Step\s*$", " ", text.strip())
    return re.sub(r"\s+", " ", text).strip().lower()


def is_duplicate(a: str, b: str, tau: float = 0.9) -> bool:
    """a, b: normalised step texts."""
    if a != b:
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        # cheap upper bounds first; together equivalent to sm.ratio() >= tau
        if not (sm.real_quick_ratio() >= tau and sm.quick_ratio() >= tau and sm.ratio() >= tau):
            return False
    return Counter(NUMBER.findall(a)) == Counter(NUMBER.findall(b))
