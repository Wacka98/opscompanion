"""The draft purchase order for an approved request: placeholders, the template, the
checks and the filling-in. Pure code: no model, no database.

The action agent (actions/action_agent.py) writes only the wording, with placeholders
where the figures go. It never sees a figure or an ID, and never types one:

  {request}     the request's number          {quantity}    units, a whole number
  {product}     the product's ID              {unit_price}  the price per unit, in R$
  {seller}      the seller's ID               {total}       quantity × unit price, in R$
  {category}    the product's category (optional)

check_body(body) is the rule for the agent's text, before anything is filled in:
  missing       a required placeholder isn't there
  repeated      a placeholder appears more than once
  unknown       braces that aren't one of the placeholders above
  figures       a digit in any script, or ², ½, Ⅻ: every figure comes through a placeholder
  links         a web address, an email address, HTML or a Markdown link
  formatting    code fences or backticks, or characters that aren't plain text
  length        empty, under MIN_CHARS or over MAX_CHARS, or more than MAX_LINES lines

fill(body, values, language) puts the approved values in, and document(...) adds the
header and footer code writes (the request number, who approved it and when, and
"Draft only"). verify_document(text, values, ...) then checks the finished document on
its own: the quantity, product, seller, unit price and total each appear, and once the
header, the footer and those values are taken out, no digit is left. So a figure in
the document can only be an approved one.

TEMPLATE is the fallback: the same placeholders in fixed wording, in English and
Portuguese. It passes check_body by construction (tests/test_drafting.py).
"""
import math
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

REQUIRED = ("request", "product", "seller", "quantity", "unit_price", "total")
OPTIONAL = ("category",)
PLACEHOLDERS = REQUIRED + OPTIONAL
LANGUAGES = ("en", "pt")
DELIVERY = ("early", "late", "unknown")   # the seller's record, from the evidence row

MIN_CHARS = 80
MAX_CHARS = 1200
MAX_LINES = 20

_BRACES = re.compile(r"\{([^{}]*)\}")
_LINKS = re.compile(r"https?:|www\.|\b[\w.+-]+@[\w-]+\.\w|<[a-zA-Z/!]|\]\(|\b[\w-]+\.(?:com|net|org|br|io)\b",
                    re.I)

MESSAGES = {
    "missing": "Every placeholder must appear once: {request}, {product}, {seller}, {quantity}, "
               "{unit_price} and {total}.",
    "repeated": "Each placeholder may appear only once.",
    "unknown": "Use braces only for the placeholders listed.",
    "figures": "Write no digits at all: every figure comes from a placeholder.",
    "links": "No web addresses, email addresses, HTML or links.",
    "formatting": "Plain text only: no code blocks, backticks or special characters.",
    "length": f"Write between {MIN_CHARS} and {MAX_CHARS} characters, in at most {MAX_LINES} lines.",
}

TEMPLATE = {
    "en": ("Dear supplier,\n\n"
           "Please supply the following for our request {request}:\n\n"
           "Product: {product}\n"
           "Seller: {seller}\n"
           "Quantity: {quantity} units\n"
           "Unit price: {unit_price}\n"
           "Total: {total}\n\n"
           "Please confirm the delivery date and send your invoice for this amount.\n\n"
           "Kind regards"),
    "pt": ("Prezado fornecedor,\n\n"
           "Solicitamos o fornecimento abaixo, referente ao nosso pedido {request}:\n\n"
           "Produto: {product}\n"
           "Vendedor: {seller}\n"
           "Quantidade: {quantity} unidades\n"
           "Preço unitário: {unit_price}\n"
           "Total: {total}\n\n"
           "Por favor, confirme a data de entrega e envie a nota fiscal neste valor.\n\n"
           "Atenciosamente"),
}
HEADER = {
    "en": "PURCHASE ORDER DRAFT · Request {number}\nApproved by {approved_by} on {approved_on}\n",
    "pt": "RASCUNHO DE PEDIDO DE COMPRA · Pedido {number}\nAprovado por {approved_by} em {approved_on}\n",
}
FOOTER = {
    "en": "\n— Draft only: nothing has been sent or ordered.",
    "pt": "\n— Apenas rascunho: nada foi enviado nem pedido.",
}


@dataclass(frozen=True)
class Values:
    """The approved request's fields, as code read them from the database."""
    number: int
    product_id: str
    seller_id: str
    category: str
    quantity: int
    unit_price: Decimal

    @property
    def total(self) -> Decimal:
        return self.unit_price * self.quantity


def money(value: Decimal, language: str) -> str:
    text = f"{value:,.2f}"
    if language == "pt":                           # 1,234.50 -> 1.234,50
        text = text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")
    return f"R$ {text}"


def strip_fence(text: str) -> str:
    """The model's reply, without one enclosing code fence if it added one."""
    text = str(text or "").strip()
    m = re.fullmatch(r"```[a-zA-Z]*\n(.*)\n```", text, re.S)
    return m.group(1).strip() if m else text


def _has_figure(text: str) -> bool:
    """Any character that stands for a number: 4, ４, ², ½, Ⅻ."""
    return any(ch.isnumeric() for ch in text)


def check_body(body: str) -> list[str]:
    problems = []
    body = body or ""
    names = _BRACES.findall(body)
    if [n for n in names if n not in PLACEHOLDERS] or body.count("{") != body.count("}") \
            or len(names) != body.count("{"):
        problems.append("unknown")
    if any(n not in names for n in REQUIRED):
        problems.append("missing")
    if any(names.count(n) > 1 for n in PLACEHOLDERS):
        problems.append("repeated")
    if _has_figure(_BRACES.sub("", body)):
        problems.append("figures")
    if _LINKS.search(body):
        problems.append("links")
    if "`" in body or any(not (ch.isprintable() or ch == "\n") for ch in body):
        problems.append("formatting")
    if not (MIN_CHARS <= len(body.strip()) <= MAX_CHARS) or body.count("\n") >= MAX_LINES:
        problems.append("length")
    return problems


def _filled(v: Values, language: str) -> dict[str, str]:
    return {"request": str(v.number), "product": v.product_id, "seller": v.seller_id,
            "category": v.category.replace("_", " "), "quantity": str(v.quantity),
            "unit_price": money(v.unit_price, language), "total": money(v.total, language)}


def fill(body: str, v: Values, language: str) -> str:
    values = _filled(v, language)
    return _BRACES.sub(lambda m: values[m.group(1)], body)


def document(body: str, v: Values, language: str, approved_by: str, approved_at: datetime) -> str:
    header = HEADER[language].format(number=v.number, approved_by=approved_by,
                                     approved_on=f"{approved_at:%Y-%m-%d}")
    return f"{header}\n{fill(body, v, language)}\n{FOOTER[language]}"


def verify_document(text: str, v: Values, language: str, approved_by: str,
                    approved_at: datetime) -> list[str]:
    """The finished document, checked on its own against the approved values."""
    problems = []
    header = HEADER[language].format(number=v.number, approved_by=approved_by,
                                     approved_on=f"{approved_at:%Y-%m-%d}")
    if not text.startswith(header) or not text.endswith(FOOTER[language]):
        return ["frame"]
    body = text[len(header):len(text) - len(FOOTER[language])]
    values = _filled(v, language)
    rest = body
    # Longest first, so "40" isn't found inside a product ID or "R$ 1,200.00".
    for name in sorted(values, key=lambda n: -len(values[n])):
        if name in REQUIRED and values[name] not in rest:
            problems.append(f"value_missing:{name}")
        rest = rest.replace(values[name], " ")
    if _has_figure(rest):
        problems.append("figures")
    return problems


def delivery_record(evidence: dict) -> str:
    """early, late or unknown, from the seller's average delay in the cited row."""
    try:
        delay = float((evidence.get("row") or {}).get("seller_avg_delay"))
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(delay):
        return "unknown"
    return "late" if delay > 0 else "early"
