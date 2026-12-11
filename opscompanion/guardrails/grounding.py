"""Numeric grounding: numbers in an answer that appear in no tool result, tool
argument or the question. A review flag, not a verdict: a correct figure the
model worked out (a share, a sum) is flagged too, and a wrong small count or a
misread number that happens to appear elsewhere is not.

Numbers are compared as values, and an answer may round a tool value (64 for
64.3, 4.8 for 4.80). Thousands separators (comma, narrow or no-break space), a
k or M suffix and a typographic minus are understood. Whole numbers up to
SMALL_INT (ranks, "top 10") are not checked, and neither are citation tags
([T2]) or 32-character IDs.

On the stored `fit` sweep (1,070 answers) this flags 35, and 4 of the 6 numeric
slips the judge confirmed (tests/test_grounding.py replays it).
"""
import re
from decimal import Decimal, InvalidOperation

SMALL_INT = 20

_TAG = re.compile(r"\[[TM]\d+\]")
_HEX32 = re.compile(r"\b[0-9a-f]{32}\b")
_COMMA_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SPACE_THOUSANDS = re.compile(r"(?<=\d)[   ](?=\d{3}\b)")
_MINUS = str.maketrans({"‑": "-", "‒": "-", "–": "-", "−": "-"})
_SUFFIX = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)[    ]?([kKM])\b")
_NUMBER = re.compile(r"(?<![\w.])([kKM]?)(-?\d+(?:\.\d+)?)(?![\w])")
_SCALE = {"": Decimal(1), "k": Decimal(1000), "K": Decimal(1000), "M": Decimal(1_000_000)}


def _numbers(text: str) -> list[tuple[str, str]]:
    """(scale letter or "", number text) for every number in text."""
    text = _TAG.sub(" ", text or "")
    text = _HEX32.sub(" ", text)
    text = _COMMA_THOUSANDS.sub("", text)
    text = _SPACE_THOUSANDS.sub("", text)
    text = text.translate(_MINUS)
    text = _SUFFIX.sub(lambda m: m.group(2) + m.group(1), text)   # "472 k" -> "k472"
    return _NUMBER.findall(text)


def _decimals(n: str) -> int:
    return len(n.split(".", 1)[1]) if "." in n else 0


def _is_grounded(scale: str, n: str, known: list[Decimal]) -> bool:
    value = abs(Decimal(n)) * _SCALE[scale]
    tolerance = Decimal("0.5") * (Decimal(10) ** -_decimals(n)) * _SCALE[scale]
    return any(abs(abs(k) - value) <= tolerance for k in known)


def ungrounded_numbers(answer: str, sources: list[str]) -> tuple[int, list[str]]:
    """(how many numbers in answer were checked, the ones found in no source)."""
    known = []
    for text in sources:
        for scale, n in _numbers(text):
            try:
                known.append(Decimal(n) * _SCALE[scale])
            except InvalidOperation:
                continue
    checked, bad = 0, []
    for scale, n in _numbers(answer):
        if not scale and "." not in n and abs(int(n)) <= SMALL_INT:
            continue
        checked += 1
        if not _is_grounded(scale, n, known):
            bad.append(f"{n}{scale}")
    return checked, bad
