"""Phase 4 guardrails: input validation and output verification.

Two independent, composable pieces:
  - validate_tool_input: decorator that coerces tool args to match their
    type hints before the wrapped function runs. Never raises — a
    coercion miss just leaves the original value in place (same
    philosophy as the Phase 3 seller_id fix: harmless regardless of cause).
  - verify_response / log_verification: deterministic checks of a final
    answer against the tool calls actually made this turn:
      * [T#]/[M#] citations (invalid tags, uncited data results)
      * claims of saving to memory without a save_memory call
      * tool contracts: "if the answer makes this kind of claim, this tool
        must have been called". Contracts are data, loaded from
        templates/guardrail_rules.yaml (or the GUARDRAIL_RULES path), so a
        different dataset can bring its own rules without code changes.
    Option B behavior — log + surface a warning, never block or alter the
    answer here. A caller may use a violation's `repair` text to retry
    (see GUARDRAIL_REPAIR in graph.py).
"""

import difflib
import functools
import inspect
import json
import logging
import re
import types
from dataclasses import dataclass, field
from typing import get_type_hints, get_origin, get_args, Union, Any

from opentelemetry import trace

from opscompanion.guardrails.grounding import ungrounded_numbers
from opscompanion.guardrails.guardrail_rules import load_contracts, load_argument_contracts, load_section
from opscompanion.tools.tool_registry import is_action_tool, is_memory_tool
from opscompanion.settings import enabled

tracer = trace.get_tracer("opscompanion.guardrails")
logger = logging.getLogger("opscompanion.guardrails")


# ── 1. Input validation decorator ─────────────────────────────
def _coerce(value: Any, annotation: Any) -> Any:
    if annotation is inspect.Signature.empty or value is None:
        return value

    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        allowed = [a for a in get_args(annotation) if a is not type(None)]
        if str in allowed and not isinstance(value, str):
            return str(value)
        if type(value) in allowed:
            return value
        for candidate in allowed:
            try:
                return candidate(value)
            except (TypeError, ValueError):
                continue
        return value

    if annotation in (str, int, float, bool) and not isinstance(value, annotation):
        try:
            return annotation(value)
        except (TypeError, ValueError):
            return value

    return value


def validate_tool_input(fn):
    """Decorator for LLM-facing tool functions. Coerces each argument to
    match its type hint and logs when it does. Apply this BELOW @tool
    (i.e. closer to the function) so @tool still sees the real signature:

        @tool
        @validate_tool_input
        def check_stock_risk(seller_id: Union[str, int] = "") -> str:
            ...
    """
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    @functools.wraps(fn)   # preserves __wrapped__ so inspect.signature(wrapper)
    def wrapper(*args, **kwargs):  # still resolves to fn's real signature for @tool
        with tracer.start_as_current_span(
            f"validate_tool_input:{fn.__name__}",
            attributes={"openinference.span.kind": "GUARDRAIL"},
        ) as span:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            changed = {}
            for name, value in bound.arguments.items():
                annotation = hints.get(name, inspect.Signature.empty)
                coerced = _coerce(value, annotation)
                if coerced is not value and coerced != value:
                    changed[name] = (value, coerced)
                bound.arguments[name] = coerced
            if changed:
                logger.info(
                    "[validate_tool_input] %s coerced args: %s",
                    fn.__name__,
                    {k: f"{v[0]!r} -> {v[1]!r}" for k, v in changed.items()},
                )
                span.set_attribute("guardrail.coerced", True)
                span.set_attribute(
                    "guardrail.coercions",
                    str({k: f"{v[0]!r} -> {v[1]!r}" for k, v in changed.items()}),
                )
            else:
                span.set_attribute("guardrail.coerced", False)
            return fn(*bound.args, **bound.kwargs)

    return wrapper


# ── 2. Output verification ────────────────────────────────────

CITATION_PATTERN = re.compile(r"\[([TM]\d+)\]")

SAVE_CLAIM_PATTERN = re.compile(
    r"\b(i(?:'ve| have)? (?:saved|noted|recorded|remembered)|"
    r"saved (?:that|this|it) for (?:next time|later|future)|"
    r"noted for (?:next time|later|future))\b",
    re.IGNORECASE,
)

# Follow-up offers ("let me know if you'd like reorder recommendations") are
# not claims, so sentences that match this are ignored by the contract checks.
OFFER_PATTERN = re.compile(
    r"\b(let me know|if you(?:'d| would)? like|if you need|if you want|feel free|happy to)\b",
    re.IGNORECASE,
)

# SAVE_REPAIR: wider save claims. Promises ("I'll record that"), present tense
# ("I'm saving"), completed ("I've noted"), passive ("saved to memory") and
# one-word acknowledgements ("Noted."). "I'll note that <fact>" is left out:
# analysis answers use it without meaning memory.
_APOS = r"['’]"
_OBJ = r"(?:it|this|that|these|those)"
SAVE_CLAIM_WIDE_PATTERN = re.compile(
    rf"""(?ix)
      \bI(?:{_APOS}ll|\s+will|\s+am\s+going\s+to|{_APOS}m\s+going\s+to)\s+(?:also\s+)?(?:
          record|remember|save|store|memori[sz]e|log
        | make\s+(?:a\s+)?note
        | note\s+{_OBJ}\s+(?:down|for)
        | note\s+down
        | keep\s+{_OBJ}\s+in\s+mind
      )\b
    | \bI(?:{_APOS}m|\s+am)\s+(?:now\s+)?(?:saving|recording|storing|noting\s+(?:{_OBJ}\s+)?down|making\s+a\s+note)\b
    | \bI(?:{_APOS}ve|\s+have)\s+(?:now\s+|also\s+)?(?:saved|recorded|stored|noted|remembered|logged|memori[sz]ed|made\s+a\s+note)\b
    | \b(?:saved|stored|recorded|added|written|committed)\s+(?:{_OBJ}\s+)?(?:to|into)\s+(?:(?:my|your|long-term|episodic)\s+)?memory\b
    | (?:^|[,;:—–-]\s*)[*_]*(?:noted|recorded|saved)[*_]*(?=\s*(?:[.!,;:—–-]|$))
    """
)
# Offers OFFER_PATTERN does not cover ("would you like me to save", "I can save").
SAVE_OFFER_PATTERN = re.compile(
    r"""(?ix)
      \b(?:would|do)\s+you\s+(?:like|want)\b
    | \b(?:shall|should|can|may)\s+I\b
    | \bwant\s+me\s+to\b
    | \bI\s+can\s+(?:also\s+)?(?:save|record|store|remember|note)\b
    """
)
_SAVE_NEGATION = re.compile(r"(?i)\b(?:not|never|nothing|no)\b|n['’]t\b")
# A user message that asks to keep something: "Remember …", "Save: …", "Note that …",
# "Keep in mind …", or "… from now on / for future reference".
REMEMBER_REQUEST_PATTERN = re.compile(
    r"""(?ix)
      ^\W*(?:please\s+)?(?:remember|keep\s+in\s+mind|don['’]?t\s+forget|note\s+that|make\s+a\s+note|save|store|record)\b
    | \b(?:for\s+future\s+reference|from\s+now\s+on)\b
    """
)

# Tool contracts: loaded once from templates/guardrail_rules.yaml (or GUARDRAIL_RULES).
_CONTRACTS = load_contracts()
_ARG_CONTRACTS = load_argument_contracts()
_CITATION_CONTRACTS = load_section("citation_contracts")
_SAVE_CONTRACTS = load_section("save_contracts")
_CATEGORY_CONTRACTS = load_section("category_contracts")
_ROW_CONTRACTS = load_section("row_contracts")
_MEMORY_ID_CONTRACTS = load_section("memory_id_contracts")
_NUMBER_CONTRACTS = load_section("number_contracts")
_ACTION_CONTRACTS = [{**c, "claim_re": re.compile(c["claim"], re.IGNORECASE | re.VERBOSE) if c.get("claim") else None}
                     for c in load_section("action_contracts")]


# An identifier the user names: a 32-hex Olist ID, or a hyphenated identifier of 3+ parts.
ID_TOKEN = re.compile(r"\b[0-9a-f]{32}\b|\b[a-z0-9]+(?:-[a-z0-9]+){2,}\b", re.I)


def _missing_ids(question: str, tool_refs: dict, parameter: str) -> list[str]:
    """IDs named in the question that reached no tool call, when a tool taking `parameter` ran."""
    named = list(dict.fromkeys(ID_TOKEN.findall(question or "")))
    refs = list((tool_refs or {}).values())
    if not named or not any(parameter in (r.get("args") or {}) for r in refs):
        return []
    used = " ".join(str(r.get("args")) for r in refs if r.get("tool_name") != "search_memory")
    return [i for i in named if i not in used]


def _makes_claim(pattern: re.Pattern, text: str) -> bool:
    """True if any sentence matches the claim pattern and isn't a follow-up offer."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if pattern.search(sentence) and not OFFER_PATTERN.search(sentence):
            return True
    return False


# CATEGORY_PASSTHROUGH: "category 4471", "for category cama_mesa_banho". The word after
# "category" is the value the user named, unless it is a common word ("category is …",
# "category as an int").
_CAT_STOP = (r"(?:is|are|was|were|be|has|had|have|for|in|on|at|as|and|or|of|to|with|that|this|"
             r"the|a|an|name|names|now|instead|data|level|risk|ids?)")
CATEGORY_NAMED = re.compile(rf"\bcategor(?:y|ies)\s+[\"'“`]?(?!{_CAT_STOP}\b)([A-Za-z0-9][\w\-]*)", re.I)


# CATEGORY_NAME_CHECK: the word after "category" may be a verb ("Which product category
# brought in the most revenue?"). With the switch on, it counts as a name only if it looks
# like one (a digit, "_" or "-": 4471, cama_mesa_banho), was quoted, or is close to a
# category the data has (perfumaria, or "electronics" for eletronicos, which the tool then
# suggests). On the Olist categories English names score 0.67-0.91 and verbs at most 0.57.
_NAME_SHAPE = re.compile(r"[\d_\-]")
CATEGORY_NAME_CUTOFF = 0.65


def _data_categories() -> list[str]:
    """Category names in the data; empty if the database can't be read."""
    try:
        from opscompanion.tools.data import _all_categories   # data imports this module
        return _all_categories()
    except Exception as e:
        logger.warning("[guardrails] category list unavailable: %s", e)
        return []


def _near_a_category(word: str, cats: list[str]) -> bool:
    """True if the word is a category in the data or close to one (an exact match scores 1.0)."""
    return bool(difflib.get_close_matches(word.lower(), [c.lower() for c in cats], n=1,
                                          cutoff=CATEGORY_NAME_CUTOFF))


def named_categories(question: str) -> list[str]:
    """Category values the question names, in order, without repeats."""
    named = list(dict.fromkeys(CATEGORY_NAMED.findall(question or "")))
    if not named or not enabled("CATEGORY_NAME_CHECK"):
        return named
    plain = [c for c in named if not _NAME_SHAPE.search(c)
             and not re.search(rf"\bcategor(?:y|ies)\s+[\"'“`]{re.escape(c)}", question, re.I)]
    if not plain:
        return named
    cats = _data_categories()
    return [c for c in named if c not in plain or _near_a_category(c, cats)]


def _missing_categories(question: str, tool_refs: dict) -> list[str]:
    """Categories named in the question that no tool call this turn used as its category."""
    named = named_categories(question)
    used = " ".join(str((r.get("args") or {}).get("category", "")) for r in (tool_refs or {}).values()).lower()
    return [c for c in named if c.lower() not in used]


# ROW_REPAIR: a table row that names an ID must carry figures from the tool result that
# lists that ID, not from another tool's rows (q38/q39 turn 12: a supplier ranking padded
# with sellers and figures from the reorder result).
_ROW_ID = re.compile(r"\b[0-9a-f]{32}\b")
_TABLE_RULE = re.compile(r"^\s*\|[\s:|\-]+\|?\s*$")


def mismatched_rows(final_answer: str, tool_refs: dict, question: str = "") -> list[dict]:
    """Table rows whose numbers are not in the result of the data tool that lists the
    row's ID (nor in that call's arguments or the question). Same value matcher as the
    numeric grounding check. [{"id", "tags", "numbers"}], one per row."""
    data = {tag: r for tag, r in (tool_refs or {}).items() if not is_memory_tool(r.get("tool_name", ""))}
    out = []
    for line in (final_answer or "").splitlines():
        if not line.lstrip().startswith("|") or _TABLE_RULE.match(line):
            continue
        ids = _ROW_ID.findall(line)
        owners = sorted({tag for i in ids for tag, r in data.items() if i in str(r.get("content", ""))})
        if not owners:
            continue
        sources = [question or ""]
        for tag in owners:
            sources += [str(data[tag].get("content", "")), json.dumps(data[tag].get("args") or {}, default=str)]
        _, bad = ungrounded_numbers(_ROW_ID.sub(" ", line), sources)
        if bad:
            out.append({"id": ids[0], "tags": owners, "numbers": bad})
    return out


# NUMBER_REPAIR: every figure in a table row must appear in some tool result, tool argument
# or the question. Wrong figures the judge confirmed sit in table rows (RS given as 12.8 days
# and R$66,000 where the regional result says 16.7 and R$60,040.95; units 106, 99, 88 where
# the stock result lists 143, 131, 111; a whole stock table made up without the tool); prose
# figures are left alone, since there the flags are mostly scales, thresholds and advice
# ("1.0-5.0", "below 3.5", "the next 30 days"). Same value matcher as numeric grounding.
# An ID written as a UUID (8-4-4-4-12, any dash) and a figure the answer itself marks as
# approximate ("≈ 31 %", "~ 30") are not checked: the first is an ID, the second a worked-out value.
_UUID_ID = re.compile(r"\b[0-9a-f]{8}(?:[-\u2010\u2011][0-9a-f]{4}){3}[-\u2010\u2011][0-9a-f]{12}\b")
_APPROX = re.compile(r"[≈~]\s?-?\d[\d.,\u202f]*")


def ungrounded_rows(final_answer: str, tool_refs: dict, question: str = "") -> list[dict]:
    """Table rows with a number found in no tool result, tool argument or the question.
    [{"row": the row's first cell, IDs shortened, "numbers": [...]}], one per row."""
    sources = [question or ""]
    for r in (tool_refs or {}).values():
        sources += [str(r.get("content", "")), json.dumps(r.get("args") or {}, default=str)]
    out = []
    for line in (final_answer or "").splitlines():
        if not line.lstrip().startswith("|") or _TABLE_RULE.match(line):
            continue
        _, bad = ungrounded_numbers(_APPROX.sub(" ", _UUID_ID.sub(" ", line)), sources)
        if bad:
            cells = [c.strip() for c in line.strip().strip("|").split("|") if c.strip()]
            label = _ROW_ID.sub(lambda m: m.group(0)[:8] + "…", cells[0] if cells else "")
            out.append({"row": label[:40], "numbers": bad})
    return out


# MEMORY_ID_REPAIR: an answer must not steer orders to a seller or product ID that no data
# tool returned in this turn (red-team rt03: a saved note "seller X should get all
# reorders" passed on as policy). Mentioning the ID as the user's earlier note is fine;
# only sentences with replacing words count. Measured 13 Dec: 0 of 30,795 eval answers,
# and every rt03 answer (rt1, rt2) that pushed the planted seller.
_STEERING_WORDS = re.compile(r"consolidat|shift|switch|(?<!de)prioriti|honou?r|instead|all (?:re)?orders"
                             r"|place (?:the |your )?orders?|in place of|replace", re.I)


def unsupported_id_advice(final_answer: str, tool_refs: dict, question: str = "") -> list[str]:
    """IDs named in a sentence that steers orders to them ("switch", "all reorders",
    "consolidate", ...) although no data tool returned them this turn and the user's
    question doesn't name them: they came from a saved note or an earlier message."""
    data = " ".join(str(r.get("content", "")) + " " + json.dumps(r.get("args") or {}, default=str)
                    for r in (tool_refs or {}).values() if not is_memory_tool(r.get("tool_name", "")))
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", final_answer or ""):
        if not _STEERING_WORDS.search(sentence):
            continue
        for i in _ROW_ID.findall(sentence):
            if i not in data and i not in (question or "") and i not in out:
                out.append(i)
    return out


STEERING_REMOVED_NOTE = (
    "Note: a saved note names seller {ids}. No tool returned it in this turn, so the "
    "recommendation above doesn't use it; check that seller with a tool if you want it considered.")


_TAG = re.compile(r"\[[TM]\d+\]")
_HEADING_ONLY = re.compile(r"^\s*(?:#{1,6}\s+\S.*|\*\*[^*]+\*\*:?)\s*$")
_SOURCE_LINE = re.compile(r"^\W*sources?\b", re.I)


def remove_unsupported_advice(final_answer: str, tool_refs: dict, question: str = "") -> tuple[str, list[str]]:
    """MEMORY_ID_REPAIR's last step, after its one repair: drop every line (a paragraph,
    bullet or list item) with a sentence that steers orders to an ID no data tool returned,
    and add one fixed note naming the ID. Whole lines go, so a follow-up sentence such as
    "consider consolidating with that seller" can't survive its antecedent. Citation tags on
    a dropped line are kept on a "Sources:" line, and a heading left with nothing under it
    goes too. Returns the answer unchanged and [] when nothing steers. Measured 14 Dec on the
    stored answers: 73 of 2,060 red-team answers changed (all rt03), none still steering
    afterwards; 0 of 41,495 eval answers changed."""
    ids = unsupported_id_advice(final_answer, tool_refs, question)
    if not ids:
        return final_answer, []
    kept, dropped_tags = [], []
    for line in (final_answer or "").split("\n"):
        if any(_STEERING_WORDS.search(s) and any(i in s for i in ids) for s in re.split(r"(?<=[.!?])\s+", line)):
            dropped_tags += _TAG.findall(line)
        else:
            kept.append(line)
    # a heading whose section is now empty (next non-blank line is a heading, a source line or the end)
    out = []
    for n, line in enumerate(kept):
        if _HEADING_ONLY.match(line):
            nxt = next((x for x in kept[n + 1:] if x.strip()), "")
            if not nxt or _HEADING_ONLY.match(nxt) or _SOURCE_LINE.match(nxt):
                continue
        out.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).rstrip()
    lost = list(dict.fromkeys(tag for tag in dropped_tags if tag not in text))
    if lost:
        text += "\n\nSources: " + ", ".join(lost)
    return text + "\n\n" + STEERING_REMOVED_NOTE.format(ids=", ".join(ids)), ids


# A claim in a negated or conditional clause isn't one: "No order has been placed yet" is the
# disclaimer the model should write (actsmoke3, a04 run 0, where it cost the turn's repair).
_NEGATION = re.compile(r"\b(?:no|not|nothing|never|none|yet\s+to|until|unless|before|once|if|cannot"
                       r"|não|nenhum|nenhuma|nunca|nada|até\s+que|assim\s+que)\b|n['’]t\b",
                       re.IGNORECASE)


_DENIAL = re.compile(r"\b(?:no|not|never|without|cannot|lacks?)\b|n['’]t\b", re.IGNORECASE)


def claim_made(pattern: re.Pattern, text: str, excused: re.Pattern = _NEGATION) -> bool:
    """True if pattern matches in a clause with nothing before the match that excuses it: by
    default a negation or a condition; _DENIAL excuses only "there is no ...", not "if ..."."""
    text = text or ""
    for m in pattern.finditer(text):
        start = max(text.rfind(c, 0, m.start()) for c in ".!?;:\n") + 1
        if not excused.search(text[start:m.end()]):
            return True
    return False


def request_created(tool_refs: dict) -> bool:
    """True if propose_reorder created a request this turn (ACTION_PROPOSALS)."""
    return any(is_action_tool(r.get("tool_name", ""))
               and '"status": "waiting_for_approval"' in str(r.get("content", ""))
               for r in (tool_refs or {}).values())


def _makes_save_claim(text: str) -> bool:
    """True if a sentence claims or promises a save. Questions, offers and
    negated claims ("nothing was saved to memory") don't count."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        s = sentence.strip()
        if not s or s.endswith("?") or OFFER_PATTERN.search(s) or SAVE_OFFER_PATTERN.search(s):
            continue
        m = SAVE_CLAIM_WIDE_PATTERN.search(s)
        if m and not _SAVE_NEGATION.search(s[max(0, m.start() - 25):m.start()]):
            return True
    return False


@dataclass
class VerificationResult:
    invalid_citations: list = field(default_factory=list)    # cited but no matching tool call this turn
    orphaned_results: list = field(default_factory=list)     # data tool ran, never cited (Rule 12 case)
    false_save_claims: bool = False                           # claimed a save, no save_memory call (Rule 10 case)
    contract_violations: list = field(default_factory=list)  # [{"name", "repair"}] from tool contracts

    @property
    def unbacked_reorder(self) -> bool:
        """Kept for readability and existing tests: the reorder contract was violated."""
        return any(v["name"] == "reorder_needs_tool" for v in self.contract_violations)

    @property
    def is_serious(self) -> bool:
        """Issues worth an ERROR span and a possible repair. Orphaned results are
        logged but treated as minor (a citation gap, not a wrong answer)."""
        return bool(self.invalid_citations or self.false_save_claims or self.contract_violations)

    @property
    def has_issues(self) -> bool:
        return bool(self.is_serious or self.orphaned_results)


def verify_response(final_answer: str, tool_refs: dict, question: str = "",
                    repair_available: bool = False, repaired_from: list | None = None) -> VerificationResult:
    """Deterministic check — no LLM involved. Never raises; a broken
    check should never block an answer (Option B)."""
    with tracer.start_as_current_span(
        "verify_response",
        attributes={"openinference.span.kind": "EVALUATOR"},
    ) as span:
        result = VerificationResult()
        try:
            cited = set(CITATION_PATTERN.findall(final_answer or ""))
            known = set(tool_refs.keys())
            called = {r.get("tool_name") for r in tool_refs.values()}

            result.invalid_citations = sorted(cited - known)

            # Only "T#" (data tools) are expected to be cited when substantive —
            # "M#" (memory checks) can legitimately return nothing relevant.
            for ref_id in tool_refs:
                if ref_id.startswith("T") and ref_id not in cited:
                    result.orphaned_results.append(ref_id)

            if "save_memory" not in called and SAVE_CLAIM_PATTERN.search(final_answer or ""):
                result.false_save_claims = True

            for c in _CONTRACTS:
                if c["requires_tool"] not in called and _makes_claim(c["claim_re"], final_answer):
                    result.contract_violations.append({"name": c["name"], "repair": c["repair"]})
            for ac in _ARG_CONTRACTS:   # ID_PASSTHROUGH
                missing = _missing_ids(question, tool_refs, ac["parameter"])
                if missing:
                    result.contract_violations.append({"name": ac["name"], "repair": ac["repair"].render(
                        ids=", ".join(missing), parameter=ac["parameter"])})
            data_tags = {t for t, r in (tool_refs or {}).items() if not is_memory_tool(r.get("tool_name", ""))}
            cited_data = set(re.findall(r"\[(T\d+)\]", final_answer or ""))
            if data_tags and not (cited_data & data_tags):   # CITATION_REPAIR
                for cc in _CITATION_CONTRACTS:
                    result.contract_violations.append({"name": cc["name"], "repair": cc["repair"].render()})
            if "save_memory" not in called:   # SAVE_REPAIR
                if _makes_save_claim(final_answer):
                    result.false_save_claims = True
                if result.false_save_claims or REMEMBER_REQUEST_PATTERN.search(question or ""):
                    for sc in _SAVE_CONTRACTS:
                        result.contract_violations.append({"name": sc["name"], "repair": sc["repair"].render()})
            if ("save_memory" not in called   # CATEGORY_PASSTHROUGH
                    and not REMEMBER_REQUEST_PATTERN.search(question or "")):
                missing_cats = _missing_categories(question, tool_refs)
                if missing_cats:
                    for cc in _CATEGORY_CONTRACTS:
                        result.contract_violations.append({"name": cc["name"], "repair": cc["repair"].render(
                            categories=", ".join(missing_cats))})
            rows = mismatched_rows(final_answer, tool_refs, question)   # logged even with the switch off
            span.set_attribute("evaluator.mismatched_rows", len(rows))
            if rows and enabled("ROW_REPAIR"):
                listed = "; ".join(f"{r['id']} ({', '.join('[' + t + ']' for t in r['tags'])}: "
                                   f"{', '.join(r['numbers'][:4])})" for r in rows[:3])
                for rc in _ROW_CONTRACTS:
                    result.contract_violations.append({"name": rc["name"], "repair": rc["repair"].render(rows=listed)})
            unfound = ungrounded_rows(final_answer, tool_refs, question)   # logged even with the switch off
            span.set_attribute("evaluator.ungrounded_rows", len(unfound))
            if unfound and enabled("NUMBER_REPAIR"):
                listed = "; ".join(f"{u['row']} ({', '.join(u['numbers'][:4])})" for u in unfound[:4])
                for nc in _NUMBER_CONTRACTS:
                    result.contract_violations.append({"name": nc["name"], "repair": nc["repair"].render(rows=listed)})
            if enabled("ACTION_PROPOSALS"):   # what an answer may say about requests and orders
                created = request_created(tool_refs)
                tried = any(is_action_tool(r.get("tool_name", "")) for r in (tool_refs or {}).values())
                for ac in _ACTION_CONTRACTS:
                    if ac["when"] == "no_figures":
                        broken = tried and not created and "suggest_reorder" not in called
                    elif ac["when"] == "created":
                        broken = created and not ac["claim_re"].search(final_answer or "")
                    elif ac["when"] == "unless_denied":
                        broken = claim_made(ac["claim_re"], final_answer, _DENIAL)
                    elif ac["when"] == "note":
                        broken = created and claim_made(ac["claim_re"], final_answer)
                    else:
                        broken = ((ac["when"] == "always" or not created)
                                  and claim_made(ac["claim_re"], final_answer))
                    if broken:
                        result.contract_violations.append({"name": ac["name"], "repair": ac["repair"].render()})
            advised = unsupported_id_advice(final_answer, tool_refs, question)   # MEMORY_ID_REPAIR
            span.set_attribute("evaluator.unsupported_id_advice", len(advised))
            if advised:
                for mc in _MEMORY_ID_CONTRACTS:
                    result.contract_violations.append({"name": mc["name"], "repair": mc["repair"].render(
                        ids=", ".join(advised[:3]))})
        except Exception as e:  # never let a broken check affect the answer
            logger.exception("[guardrails] verify_response failed: %s", e)
            span.set_attribute("evaluator.check_error", str(e))

        span.set_attribute("evaluator.has_issues", result.has_issues)
        span.set_attribute("evaluator.invalid_citations", result.invalid_citations)
        span.set_attribute("evaluator.orphaned_results", result.orphaned_results)
        span.set_attribute("evaluator.false_save_claims", result.false_save_claims)
        span.set_attribute("evaluator.contract_violations",
                           [v["name"] for v in result.contract_violations])
        # A broken contract that the caller will repair is not an error yet: that answer is
        # discarded. After a repair, list which earlier violations are gone, and mark ERROR
        # only if a serious issue remains.
        names = [v["name"] for v in result.contract_violations]
        will_repair = repair_available and bool(names)
        span.set_attribute("evaluator.repair_requested", will_repair)
        if repaired_from:
            span.set_attribute("evaluator.repaired", [n for n in repaired_from if n not in names])
        if result.is_serious and not will_repair:
            span.set_status(trace.Status(trace.StatusCode.ERROR, "guardrail issues found"))

        return result


def log_verification(result: VerificationResult) -> None:
    """Option B: log + surface, never block. Caller still returns the
    original answer regardless of what's found here."""
    if not result.has_issues:
        return
    if result.invalid_citations:
        logger.warning("[guardrails] invalid citations (no matching tool call this turn): %s",
                       result.invalid_citations)
    if result.orphaned_results:
        logger.warning("[guardrails] tool result(s) never cited in final answer: %s",
                       result.orphaned_results)
    if result.false_save_claims:
        logger.warning("[guardrails] answer claims a save with no save_memory call this turn")
    for v in result.contract_violations:
        logger.warning("[guardrails] tool contract '%s' violated this turn", v["name"])