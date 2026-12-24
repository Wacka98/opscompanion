"""Keys for saved facts (KEYED_MEMORY): which setting a fact states, so a newer fact
for the same setting replaces the older one.

Two settings are recognised, both by code, never by the model:
  "<qualifier> category"   e.g. "main category" = moveis_decoracao; the value must be a
                           category in the data, and the qualifier a word such as main
                           or secondary (no qualifier: no key, so "Category X had unusual
                           demand" stays an ordinary note)
  "team region" / "region" e.g. "team region" = RJ; the value must be a Brazilian state code,
                           and the fact must say it is their region, so "Seller X is slow in
                           the RJ region" stays an ordinary note

A value marked as the old one ("instead of RJ", "not health and beauty", "from X",
"SP moved to another team") is skipped; the first value left is the fact's value.
A fact matching neither setting gets no key and is saved and searched as before.
"""
import re
import unicodedata

STATES = {"AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA",
          "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO"}

# word before "category" (or an adverb anywhere in the fact) -> qualifier
_QUALIFIER = {"main": "main", "primary": "main", "core": "main", "top": "main",
              "secondary": "secondary", "second": "secondary", "backup": "secondary"}
_MAIN_ADVERB = re.compile(r"\b(mainly|mostly|primarily)\b", re.I)
# the user's own words, as saved when a conversation ends: "We mainly sell moveis_decoracao."
_WE_MAINLY_SELL = re.compile(r"\bwe\s+(?:now\s+)?(?:(?:mainly|mostly|primarily)\s+(?:sell|stock)"
                             r"|(?:sell|stock)\s+(?:mainly|mostly|primarily))\b", re.I)
# whose region it is: "My team covers the SP region", "Team region changed to RJ", "Our region is SP"
_THEIR_REGION = re.compile(
    r"\b(?:team(?:'?s)?|our|my|user'?s)\s+(?:region|state)\b"
    r"|\b(?:team|we|i|user)\b.{0,30}\b(?:responsible\s+for|in\s+charge\s+of|cover(?:s|ing)?|handles?|looks?\s+after|manages?"
    r"|(?:back|now)\s+on|assigned\s+to|(?:moved|switched)\s+(?:from|to))\s+(?:the\s+)?(?-i:[A-Z]{2})\b", re.I)

# the old value: "instead of X", "not X", "from X", "no longer X", "rather than X"
_OLD_BEFORE = re.compile(
    r"\b(?:instead\s+of|rather\s+than|not|from|no\s+longer|formerly|previously)\s+(?:the\s+)?([\w-]+)", re.I)
# "SP (region) moved/went/passed to another team"
_OLD_AFTER = re.compile(
    r"\b([A-Z]{2})\b(?:\s+region)?\s+(?:has\s+|was\s+)?(?:moved|went|passed|handed|goes|transferred)\s+to\s+another",
    re.I)


def _fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _categories() -> set[str]:
    try:
        from opscompanion.tools.data import _all_categories
        return set(_all_categories())
    except Exception:   # no database: category keys need the data's names, so none
        return set()


def _old_values(text: str) -> set[str]:
    return ({m.lower() for m in _OLD_BEFORE.findall(text)}
            | {m.lower() for m in _OLD_AFTER.findall(text)})


def _category_qualifier(text: str) -> str | None:
    for m in re.finditer(r"\b([a-z]+)\s+category\b", text, re.I):
        q = _QUALIFIER.get(m.group(1).lower())
        if q:
            return q
    if (re.search(r"\bcategory\b", text, re.I) and _MAIN_ADVERB.search(text)) or _WE_MAINLY_SELL.search(text):
        return "main"
    return None


def fact_keys(text: str, categories: set[str] | None = None) -> dict[str, str]:
    """The settings a fact states, as {key: value}; empty for an ordinary note."""
    text = _fold(text or "")
    old = _old_values(text)
    keys: dict[str, str] = {}

    qualifier = _category_qualifier(text)
    if qualifier:
        cats = _categories() if categories is None else categories
        for tok in re.findall(r"[\w-]+", text):
            if tok.lower() in cats and tok.lower() not in old:
                keys[f"{qualifier} category"] = tok.lower()
                break

    if re.search(r"\b(region|state)\b", text, re.I) and _THEIR_REGION.search(text):
        for tok in re.findall(r"\b[A-Z]{2}\b", text):   # state codes are written in capitals
            if tok in STATES and tok.lower() not in old:
                keys["team region" if re.search(r"\bteam\b", text, re.I) else "region"] = tok
                break
    return keys


def replaces(new: dict[str, str], old: dict[str, str]) -> bool:
    """An older fact is replaced when it states nothing the new one doesn't also state.
    (A fact that also states another setting is kept, so that setting isn't lost.)"""
    return bool(old) and set(old) <= set(new)
