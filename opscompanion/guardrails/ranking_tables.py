"""Supplier ranking tables, put right by code (RANKING_TABLE_FIX).

A table headed "Top suppliers for RJ" sometimes lists sellers the ranking never returned:
sellers from the previous answer (q38 and q39, turn 13), or best sellers from the reorder
result with made-up order counts, while the real top ten sat in the ranking result (q16).
NUMBER_REPAIR catches some of these, but its one repair often fails: the model repeats the
table, or with thinking on returns nothing. The right table is already in the tool result,
so code writes it.

fix_ranking_tables() runs on the final answer, after the model's one repair. It only touches
a table that
  - names sellers and has at least two of their metrics as columns (no product columns),
  - presents itself as the ranking: numbered rows, or a title that says so,
  - lists at least one seller of a ranking made this turn, and
  - has a row that is wrong: a seller no seller tool returned this turn, or a figure that
    isn't that seller's.
Such a table gets the ranking's own rows, as many as it had, and a note says so. A row for a
seller the user named, or that the delivery tool returned with these figures, is kept, below
the ranking. A table that shows a selection or another order keeps it: its figures are
corrected and only the rows that don't belong go. Every other table is left as it is.
"""
import json
import re
import unicodedata

from opscompanion.tools.contracts import TRUNCATION_MARK

_RANKING_TOOL = "analyze_supplier_quality"
_SELLER_TOOLS = {_RANKING_TOOL, "get_delivery_performance"}      # same metrics per seller

# column heading -> field, first match wins
_COLUMNS = [(field, re.compile(pattern)) for field, pattern in (
    ("product", r"product|produto|\bqty\b|quantit|quantidade|\bunits?\b|unidades"),
    ("rank", r"^(?:rank(?:ing)?|#|no\.?|n[ºo°]\.?|pos\w*\.?)$"),
    ("other", r"\bearly\b|\bahead\b|adiantad|antecip"                       # "days early": the delay's opposite
              r"|^(?!.*(?:%|pct|percent|rate)).*\blate\b.*\borders?\b"),       # "late orders": a count
    ("late_pct", r"\blate\b|atras\w*\s*\(?%|%\s*(?:de\s+)?atras|atrasad"),
    ("avg_delay_days", r"delay|atraso"),
    ("reviewed_orders", r"\breviewed\b|\breviews\b|avaliados"),
    ("avg_review_score", r"review|score|rating|\bnota\b|avalia"),
    ("quality_tier", r"\btier\b|n[íi]vel|faixa"),
    ("total_orders", r"\borders?\b|\bpedidos\b"),
    ("state", r"^(?:seller\s+)?(?:state|uf|estado)$"),
    ("seller_id", r"seller|supplier|vendedor|fornecedor"),
    ("source", r"^(?:sources?|fontes?)$"),
)]
_METRICS = ("total_orders", "avg_delay_days", "late_pct", "avg_review_score", "reviewed_orders", "quality_tier")
_COUNTS = ("total_orders", "reviewed_orders")

_RULE = re.compile(r"^\s*\|[\s:|\-]+\|?\s*$")
_SAYS_RANKING = re.compile(r"(?i)\brank|\btop\b|\bbest\b|\bmelhor")
_PORTUGUESE = re.compile(r"(?i)vendedor|fornecedor|pedidos|atraso|avalia|\bnota\b")
_EARLY = re.compile(r"(?i)\bearly\b|\bahead\b|adiantad|antecedência")
_ONLY_TAGS = re.compile(r"^(?:\s*\[[TM]\d+\]\s*)*$")
NOTE = {
    "en": "*This table was filled in directly from the supplier ranking [{tag}], because the assistant's own "
          "version had sellers or figures that don't belong in it.*",
    "pt": "*Esta tabela foi preenchida diretamente com o ranking de fornecedores [{tag}], porque a versão do "
          "assistente trazia vendedores ou números que não pertencem a ele.*",
}


def _plain(cell: str) -> str:
    """Cell text without markup, with every dash as '-' and every space plain."""
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", unicodedata.normalize("NFKC", cell))
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", text)).strip()


def _cells(line: str) -> list[str]:
    body = line.strip()
    body = body[1:] if body.startswith("|") else body
    return [c.strip() for c in (body[:-1] if body.endswith("|") else body).split("|")]


def _fields(header: list[str]) -> list[str | None]:
    """The field each column holds; None for a column of another kind, or a second one of a kind."""
    out: list[str | None] = []
    for cell in header:
        text = _plain(cell).lower()
        field = next((f for f, pattern in _COLUMNS if pattern.search(text)), None)
        out.append(None if field == "other" or field in out else field)
    return out


def _entries(ref: dict) -> list[dict]:
    """The seller rows of a tool result, up to where it was cut."""
    try:
        rows = json.loads(str(ref.get("content", "")).split(TRUNCATION_MARK, 1)[0])
    except ValueError:
        return []
    return [r for r in rows if isinstance(r, dict) and r.get("seller_id")] if isinstance(rows, list) else []


def _is_blank(cell: str) -> bool:
    return not re.sub(r"[-.…\s/]|n/?a", "", _plain(cell), flags=re.I)


def _same(field: str, cell: str, value) -> bool:
    """True if the cell shows this value, to the decimals it shows, or leaves it out."""
    text = _plain(cell)
    if _is_blank(cell):
        return True
    if field == "state":
        return not re.fullmatch(r"[A-Z]{2}", text) or text == value
    if field == "quality_tier":
        shown, known = re.search(r"\d", text), re.search(r"\d", str(value))
        return (shown and shown.group()) == (known and known.group())
    number = re.search(r"-?\d[\d.,]*(?: \d{3}\b)*", text)
    if not number:
        return True
    if value is None:
        return False
    digits = number.group().rstrip(".,").replace(" ", "")
    if field in _COUNTS:
        return re.sub(r"\D", "", digits) == str(value)
    digits = re.sub(r",(\d{1,2})$", r".\1", digits).replace(",", "")
    try:
        shown = float(digits)
    except ValueError:
        return True
    decimals = len(digits.partition(".")[2])
    if field == "avg_delay_days" and _EARLY.search(text):
        shown, value = abs(shown), abs(value)
    return abs(shown - value) <= 0.5 * 10 ** -decimals + 1e-9


def _seller(cell: str, known) -> str | None:
    """The known seller this cell names, also when the ID is shortened with an ellipsis."""
    text = _plain(cell)
    if text in known:
        return text
    start = re.match(r"([0-9a-f]{6,})(?:…|\.\.\.)", text)
    found = [s for s in known if start and s.startswith(start.group(1))]
    return found[0] if len(found) == 1 else None


def _write(entry: dict, fields: list, rank: int, tag: str, old: list[str] | None, days: str, tier: str) -> str:
    """One table row from a tool entry. Columns of another kind keep the old cell. days: the
    unit to add to a delay; tier: the character between TIER and its number."""
    out = []
    for n, field in enumerate(fields):
        value = entry.get(field) if field else None
        if field == "rank":
            out.append(str(rank))
        elif field == "source":
            out.append(f"[{tag}]")
        elif field is None:
            out.append(old[n] if old else "–")
        elif value is None:
            out.append("–")
        elif field in _COUNTS:
            out.append(f"{value:,}")
        elif field == "late_pct":
            out.append(f"{value}%")
        elif field == "avg_delay_days":
            out.append(f"{value}{days}")
        elif field == "quality_tier":
            out.append(str(value).replace("_", tier))
        else:
            out.append(str(value))
    return "| " + " | ".join(out) + " |"


def _rebuild(table: list[str], title: str, tool_refs: dict, question: str) -> tuple[list[str], str] | None:
    """(the corrected table's lines and the note, the ranking's tag), or None to leave the table alone."""
    if len(table) < 3 or not _RULE.match(table[1]):
        return None
    header, fields = _cells(table[0]), _fields(_cells(table[0]))
    if "product" in fields or "seller_id" not in fields or sum(f in fields for f in _METRICS) < 2:
        return None
    rows = [_cells(line) for line in table[2:]]
    rows = [r[:len(header)] if _ONLY_TAGS.match("".join(r[len(header):])) else r for r in rows]   # "| … | [T2]"
    rows[-1] += [""] * (len(header) - len(rows[-1]))                # an answer cut off inside the table
    if any(len(r) != len(header) for r in rows):
        return None
    at = fields.index("seller_id")
    ranks = fields.index("rank") if "rank" in fields else None
    gaps = [n for n, r in enumerate(rows) if _is_blank(r[at])]                       # "| 9 | … | … |"
    listed = [n for n in range(len(rows)) if n not in gaps]

    seller_refs = {tag: _entries(r) for tag, r in tool_refs.items() if r.get("tool_name") in _SELLER_TOOLS}
    known: dict[str, list[dict]] = {}
    for entries in seller_refs.values():
        for e in entries:
            known.setdefault(e["seller_id"], []).append(e)
    names = {n: _seller(rows[n][at], known) for n in listed}
    rankings = {tag: [e["seller_id"] for e in entries] for tag, entries in seller_refs.items()
                if tool_refs[tag]["tool_name"] == _RANKING_TOOL and entries
                and not (tool_refs[tag].get("args") or {}).get("seller_id")}
    shared = {tag: len(set(names.values()) & set(ids)) for tag, ids in rankings.items()}
    tag = max(shared, key=shared.get, default=None)
    if tag is None or not shared[tag]:
        return None

    def numbered(n: int) -> bool:
        return bool(re.search(r"\d", rows[n][ranks])) if ranks is not None else bool(_SAYS_RANKING.search(title))

    def right(n: int) -> bool:
        return any(all(_same(f, rows[n][k], e.get(f)) for k, f in enumerate(fields) if f in _METRICS or f == "state")
                   for e in known.get(names[n], []))

    good = {n for n in listed if right(n)}
    asked = {n for n in listed if names[n] is None and _plain(rows[n][at]) in (question or "")}
    if not any(numbered(n) for n in listed if n not in good | asked):
        return None

    ranking = rankings[tag]
    ranked = list(dict.fromkeys(names[n] for n in listed if names[n] in ranking))    # in the table's order
    extras = [n for n in listed if (n in good or n in asked) and names[n] not in ranking]
    if ranked == ranking[:len(ranked)]:                                              # the ranking itself
        ranked = ranking[:len(listed) - len(extras)]
    entry = {e["seller_id"]: e for e in seller_refs[tag]}
    old = {names[n]: rows[n] for n in sorted(good, reverse=True)}
    delay = _plain(header[fields.index("avg_delay_days")]) if "avg_delay_days" in fields else ""
    lang = "pt" if _PORTUGUESE.search(table[0]) else "en"
    days = "" if re.search(r"(?i)day|dia", delay) else {"en": " days", "pt": " dias"}[lang]
    tier = "_" if "TIER_" in "".join(table) else " "
    out = table[:2] + [_write(entry[s], fields, rank, tag, old.get(s), days, tier) for rank, s in enumerate(ranked, 1)]
    for n in extras:
        cells = ["–" if k == ranks else c for k, c in enumerate(rows[n])]
        out.append("| " + " | ".join(cells) + " |")
    if len(ranked) < len(ranking):
        out += [table[2 + n] for n in gaps]
    return out + ["", NOTE[lang].format(tag=tag)], tag


def fix_ranking_tables(answer: str, tool_refs: dict, question: str = "") -> tuple[str, list[str]]:
    """The answer with wrong supplier ranking tables rebuilt from the tool result, and the
    tag of each ranking used; the answer unchanged and [] when there is nothing to fix."""
    if not any(r.get("tool_name") == _RANKING_TOOL for r in (tool_refs or {}).values()):
        return answer, []
    out, table, tags = [], [], []
    for line in (answer or "").split("\n") + [None]:
        if line is not None and line.lstrip().startswith("|"):
            table.append(line)
            continue
        if table:
            title = " ".join([x for x in out if x.strip() and not x.lstrip().startswith("|")][-2:])
            fixed = _rebuild(table, title, tool_refs, question)
            if fixed:
                out += fixed[0] + ([""] if line and line.strip() else [])
                tags.append(fixed[1])
            else:
                out += table
            table = []
        if line is not None:
            out.append(line)
    return ("\n".join(out), tags) if tags else (answer, [])
