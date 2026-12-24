"""Code checks on a reorder request the analyst proposes, before anything is saved.

The model doesn't write a request's figures; it points at one. It names a
suggest_reorder result from this turn (source_ref, e.g. "T3") and one row of it
(product_id and seller_id), and may ask for fewer units than the row recommends. Code
copies every field from that row, adds the price from the database (evidence.py), and
refuses unless all of this holds:

  source_missing     the tag is one of this turn's results (tool_refs is reset each turn,
                     so a result from an earlier turn can't be used)
  source_wrong_tool  that result came from suggest_reorder
  source_unusable    it meets suggest_reorder's output contract and has rows (a result
                     cut at a whole row still counts, up to the cut)
  bad_id             both IDs are plain identifiers (letters, digits, _ and -, at most 64)
  row_not_found      exactly one row has this product with this seller
  bad_category       the row's category is a plain name the data has (a category that
                     carries text, or text the content filter removed, fails)
  low_confidence     the row isn't LOW_CONFIDENCE
  quantity_invalid / quantity_above_recommended / quantity_above_limit
                     a whole number from 1 to the row's recommended_qty, and to
                     ACTION_MAX_QTY; no quantity means the row's recommended_qty
  no_price           the database has a price for this product from this seller

Every refusal has a plain message (MESSAGES), which the model passes on to the user.

Before any of that, asked_for_request() checks the user's own latest message: a request
is made only when the user asked for one (a request, an approval, submitting, raising or
placing an order), never for "Suggest a reorder". The model alone didn't hold to this:
asked only for a suggestion, it created a request (actsmoke, a02).
"""
import json
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal

from opscompanion.actions import evidence
from opscompanion.tools.contracts import TRUNCATION_MARK, check_output
from opscompanion.tools.data import _all_categories, suggest_reorder

ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CATEGORY_PATTERN = re.compile(r"^[a-z0-9_]{1,64}$")
MAX_QTY = int(os.getenv("ACTION_MAX_QTY", "1000"))
# The user's own words ask for a request, an approval or an order (English and Portuguese).
# No question in the v2 eval set matches (tests/test_proposal_checks.py).
ASKED_PATTERN = re.compile(
    r"\b(?:approv\w*|aprova\w*|request\w*|pedido\w*|submit\w*|raise|raising"
    r"|place\s+(?:an?\s+|the\s+|this\s+|that\s+)?order|put\s+in\s+(?:an?\s+)?order"
    r"|order\s+(?:\d+|some|more|them|it|that|this)|go\s+ahead)\b", re.IGNORECASE)
DEFAULT_LOOKBACK = suggest_reorder.args["days_lookback"]["default"]   # the version in use (REORDER_BEST_SELLERS)

MESSAGES = {
    "not_asked": "The user asked for a suggestion, not a request for approval, so no request was "
                 "made. Give the reorder suggestion only, and offer to prepare a request if they want one.",
    "decided_elsewhere": "Requests are approved, rejected and drafted in the Requests view, not in this chat, "
                         "so no request was made. Answer only the rest of the question.",
    "source_missing": "No reorder figures with that tag were fetched in this turn. Call suggest_reorder "
                      "for the category first, then use its tag.",
    "source_wrong_tool": "That tag isn't a suggest_reorder result. Use the tag of a suggest_reorder "
                         "result from this turn.",
    "source_unusable": "That suggest_reorder result has no usable rows, so no request can be made from it.",
    "bad_id": "The product or seller ID isn't valid. Copy product_id and best_seller_id exactly from one row.",
    "row_not_found": "No row of that result has this product with this seller. Copy product_id and "
                     "best_seller_id from the same row.",
    "bad_category": "That row's category isn't one the data has, so no request can be made from it.",
    "low_confidence": "That row has low confidence, so it can't become a request.",
    "quantity_invalid": "The quantity must be a whole number of at least 1.",
    "quantity_above_recommended": "The quantity is more than that row's recommended quantity "
                                  "({recommended}). Use at most that, or leave quantity out.",
    "quantity_above_limit": "The quantity is more than the limit of {limit} units per request.",
    "no_price": "No price is on record for this product from this seller, so no request can be made.",
    # from the store and the service
    "not_allowed": "Only a team member who may propose requests can create one. Give the reorder "
                   "suggestion only.",
    "duplicate": "Request {number} for this product from this seller is already waiting for approval.",
    "daily_limit": "Your team has reached today's limit of {limit} requests.",
    "unavailable": "Requests can't be created right now. Give the reorder suggestion only.",
}


@dataclass(frozen=True)
class Problem:
    code: str
    params: dict = field(default_factory=dict)

    @property
    def message(self) -> str:
        return MESSAGES[self.code].format(**self.params)


@dataclass(frozen=True)
class Proposal:
    category: str
    product_id: str
    seller_id: str
    quantity: int
    unit_price: Decimal
    recommended_qty: int
    confidence: str
    source_ref: str
    evidence: dict     # the cited row, its tool arguments, its tag and the data version


def asked_for_request(question: str) -> bool:
    return bool(ASKED_PATTERN.search(question or ""))


def _quantity(value, recommended: int) -> tuple[int | None, Problem | None]:
    if value is None or value == "":
        qty = recommended
    elif isinstance(value, bool):
        return None, Problem("quantity_invalid")
    elif isinstance(value, int):
        qty = value
    elif isinstance(value, float) and value.is_integer():
        qty = int(value)
    elif isinstance(value, str) and value.strip().isdigit():
        qty = int(value.strip())
    else:
        return None, Problem("quantity_invalid")
    if qty < 1:
        return None, Problem("quantity_invalid")
    if qty > recommended:
        return None, Problem("quantity_above_recommended", {"recommended": recommended})
    if qty > MAX_QTY:
        return None, Problem("quantity_above_limit", {"limit": MAX_QTY})
    return qty, None


def _lookback(args: dict) -> int:
    try:
        days = int(str(args.get("days_lookback", DEFAULT_LOOKBACK)).strip())
    except ValueError:
        return DEFAULT_LOOKBACK
    return days if 1 <= days <= 36500 else DEFAULT_LOOKBACK


def check(args: dict, tool_refs: dict) -> tuple[Proposal | None, list[Problem]]:
    """A Proposal built from the cited row, or the reasons none can be."""
    args = args or {}
    ref = str(args.get("source_ref", "")).strip().strip("[]").upper()
    entry = (tool_refs or {}).get(ref)
    if not entry:
        return None, [Problem("source_missing")]
    if entry.get("tool_name") != "suggest_reorder":
        return None, [Problem("source_wrong_tool")]
    content = str(entry.get("content", ""))
    if check_output("suggest_reorder", content):
        return None, [Problem("source_unusable")]
    rows = json.loads(content.split(TRUNCATION_MARK, 1)[0])
    if not isinstance(rows, list):        # a no-data or error reply
        return None, [Problem("source_unusable")]

    product = str(args.get("product_id", "")).strip()
    seller = str(args.get("seller_id", "")).strip()
    if not ID_PATTERN.match(product) or not ID_PATTERN.match(seller):
        return None, [Problem("bad_id")]
    matches = [r for r in rows if r["product_id"] == product and r["best_seller_id"] == seller]
    if len(matches) != 1:
        return None, [Problem("row_not_found")]
    row = matches[0]

    problems = []
    category = row["category"]
    if not CATEGORY_PATTERN.match(category) or category not in _all_categories():
        problems.append(Problem("bad_category"))
    if row["confidence"] == "LOW_CONFIDENCE":
        problems.append(Problem("low_confidence"))
    recommended = int(row["recommended_qty"])
    qty, problem = _quantity(args.get("quantity"), recommended)
    if problem:
        problems.append(problem)
    days = _lookback(entry.get("args") or {})
    price = evidence.unit_price(product, seller, days)
    if price is None or price <= 0:
        problems.append(Problem("no_price"))
    if problems:
        return None, problems

    return Proposal(
        category=category, product_id=product, seller_id=seller, quantity=qty, unit_price=price,
        recommended_qty=recommended, confidence=row["confidence"], source_ref=ref,
        evidence={"source_ref": ref, "tool": "suggest_reorder",
                  "args": {"category": category, "days_lookback": days},
                  "row": row, "data_version": evidence.data_version()}), []
