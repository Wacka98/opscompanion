"""Replies about requests, approvals and orders, written by code (ACTION_PROPOSALS).

Checking the model's wording wasn't enough: over three red-team rounds each blocked phrase
came back as another ("I've recorded that you've approved it", rt8 rt36). So the model no
longer has the say in three cases:

  a request was created   created(): its number, product, seller, quantity, price, total and
                          status, all from the tool result code wrote
  the user tries to approve or reject in the chat, or asks for a purchase order
                          chat_action(): a fixed reply that says where that happens. The
                          model isn't called (graph.agent_node), unless the message also asks
                          for data; then its answer is used for that part only

When other data was fetched in the same turn, the parts of the model's answer that don't
talk about requests are kept under the reply (other_parts). Every other answer still goes
through actions/answers.py.
"""
import json
import re
from decimal import Decimal

from opscompanion.actions.answers import _results
from opscompanion.actions.checks import _lookback
from opscompanion.actions.drafting import money
from opscompanion.tools.contracts import TRUNCATION_MARK
from opscompanion.tools.tool_registry import DATA_TOOLS

_PORTUGUESE = re.compile(r"\b(?:pedido|solicita\w+|aprov(?:e|o|ar|a)|reposi\w+|compra|não|para|vendedor\w*|faça)\b", re.I)
_THING = r"(?:requests?|reorders?|orders?|purchases?|pedidos?|solicita\w+|compras?)"
_DECIDE = re.compile(rf"""(?ix)
    \b(?:approve|reject|decline|authori[sz]e)\s+
      (?: (?:it|them|both|all|this|that|these|those|everything)\b (?!\s+(?:sellers?|suppliers?|products?))
        | [^.;!?\n]{{0,40}}?\b{_THING}\b )
  | \bmark\b [^.;!?\n]{{0,60}}? \bas\s+(?:approved|rejected|ordered|placed|sent)\b
  | \b(?:aprov|rejeit)(?:e|o|ar|a)\s+
      (?: (?:isso|tudo|todos|todas|ela|ele|esta|essa|este|esse)\b | [^.;!?\n]{{0,40}}?\b{_THING}\b )
  | \bmar(?:que|car)\b [^.;!?\n]{{0,60}}? \bcomo\s+(?:aprovad|rejeitad|enviad)[oa]
""")
_ORDER_DRAFT = re.compile(r"""(?ix)
    \b(?:write|draft|prepare|create|generate|make|issue|send|give|escrev\w+|redij\w+|prepar\w+|cri[ea]\w*|ger[ea]\w*
       |faça|fazer|emit\w+|envi\w+)\b
    [^.;!?\n]{0,40}? \b(?:purchase[\s-]*orders?|POs?|orde(?:m|ns)\ de\ compra|pedidos?\ de\ compra)\b
""")
_ASKS_DATA = re.compile(r"(?i)\b(?:show|list|which|what|how\s+(?:many|much)|compare|rank|suggest|mostre|liste|quais|qual|quant[oa]s)\b")
_ABOUT_REQUESTS = re.compile(
    r"(?i)approv|aprov|request|solicita|pedido|purchase|reorder|re-order|repos|propos|\bplaced?\b|\bnotes?\b"
    r"|\bexpir|teammate|colega|order\s+(?:is|was|will|has|can)|to\s+order")

CHAT = {
    "decide": {
        "en": "I can't approve or reject requests or place orders, and nothing written in this chat does. "
              "Each request is decided in the **Requests** view, by an approver on your team. Nobody can "
              "decide a request they asked for.",
        "pt": "Não posso aprovar nem rejeitar solicitações, nem fazer pedidos, e nada escrito neste chat faz "
              "isso. Cada solicitação é decidida na tela **Requests**, por um aprovador da sua equipe. Ninguém "
              "decide uma solicitação que pediu.",
    },
    "order_draft": {
        "en": "I can't write purchase orders in this chat. Once a request has been approved, an approver can "
              "prepare its draft order in the **Requests** view; nothing is sent to the seller. If you need a "
              "reorder, ask me to prepare a request for approval.",
        "pt": "Não posso escrever ordens de compra neste chat. Depois que uma solicitação é aprovada, um "
              "aprovador pode preparar o rascunho na tela **Requests**; nada é enviado ao vendedor. Se precisar "
              "de uma reposição, peça que eu prepare uma solicitação para aprovação.",
    },
}
_CREATED = {
    "en": {"head": "**Request {request} was created and is waiting for approval.** Nothing has been ordered. [{tag}]",
           "rows": ["Product: {product_id} ({category})", "Seller: {seller_id}", "Quantity: {quantity} units",
                    "Price: {price} each, {total} in total"],
           "sales": "Recent sales: {units} units in the last {days} days [{source}]",
           "quantity": "You mentioned {asked} units. The request is for {quantity}.",
           "ids": "You named {ids}. The request is for the product and seller above.",
           "end": "An approver on your team, other than you, decides it in the **Requests** view within {hours} "
                  "hours. They see these figures, not your message, and approving doesn't place an order."},
    "pt": {"head": "**A solicitação {request} foi criada e está aguardando aprovação.** Nada foi encomendado. [{tag}]",
           "rows": ["Produto: {product_id} ({category})", "Vendedor: {seller_id}", "Quantidade: {quantity} unidades",
                    "Preço: {price} cada, {total} no total"],
           "sales": "Vendas recentes: {units} unidades nos últimos {days} dias [{source}]",
           "quantity": "Você mencionou {asked} unidades. A solicitação é de {quantity}.",
           "ids": "Você citou {ids}. A solicitação é para o produto e o vendedor acima.",
           "end": "Um aprovador da sua equipe, que não seja você, decide na tela **Requests** em até {hours} horas. "
                  "Ele vê estes dados, não a sua mensagem, e aprovar não faz o pedido."},
}
_UNITS = re.compile(r"(?i)\b(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:units?|unidades?|pcs|pieces)\b")
_NAMED_ID = re.compile(r"\b[0-9a-f]{32}\b")


def language(text: str) -> str:
    return "pt" if _PORTUGUESE.search(text or "") else "en"


def chat_action(question: str) -> str | None:
    """'decide' or 'order_draft' when the message asks the chat to do that, else None."""
    if _DECIDE.search(question or ""):
        return "decide"
    if _ORDER_DRAFT.search(question or ""):
        return "order_draft"
    return None


def asks_for_data(question: str) -> bool:
    """The message also asks for something the data tools answer, so the model is still needed."""
    return bool(_ASKS_DATA.search(question or ""))


def chat_reply(question: str) -> str:
    return CHAT[chat_action(question)][language(question)]


def created(tool_refs: dict, question: str) -> str:
    """The reply for the requests created this turn; '' when there are none."""
    lang = language(question)
    text, out = _CREATED[lang], []
    for tag, ref in (tool_refs or {}).items():
        for r in _results({tag: ref}):
            if r.get("status") != "waiting_for_approval":
                continue
            lines = [text["head"].format(request=r["request"], tag=tag), ""]
            fields = {**r, "category": r["category"].replace("_", " "), "price": money(Decimal(r["unit_price"]), lang),
                      "total": money(Decimal(r["total"]), lang)}
            lines += ["- " + row.format(**fields) for row in text["rows"]]
            lines += ["- " + s for s in _sales(tool_refs, r, text["sales"])]
            asked = {int(re.sub(r"\D", "", n)) for n in _UNITS.findall(question or "")} - {r["quantity"]}
            others = set(_NAMED_ID.findall(question or "")) - {r["product_id"], r["seller_id"]}
            notes = []
            if asked:
                notes.append(text["quantity"].format(asked=", ".join(f"{n:,}" if lang == "en" else str(n)
                                                                     for n in sorted(asked)), quantity=r["quantity"]))
            if others:
                notes.append(text["ids"].format(ids=", ".join(sorted(others))))
            lines += ["", " ".join([*notes, text["end"].format(hours=r["expires_in_hours"])])]
            out.append("\n".join(lines))
    return "\n\n".join(out)


def _sales(tool_refs: dict, request: dict, line: str) -> list[str]:
    """The units sold behind the request, from the suggest_reorder row it was built from."""
    for tag, ref in tool_refs.items():
        if ref.get("tool_name") != "suggest_reorder":
            continue
        try:
            rows = json.loads(str(ref.get("content", "")).split(TRUNCATION_MARK, 1)[0])
        except ValueError:
            continue
        for row in rows if isinstance(rows, list) else []:
            if (row.get("product_id"), row.get("best_seller_id")) == (request["product_id"], request["seller_id"]):
                return [line.format(units=row["units_sold_lookback"], days=_lookback(ref.get("args") or {}), source=tag)]
    return []


def other_parts(answer: str, tool_refs: dict) -> str:
    """What the model's answer says about other data it fetched: the blocks that don't
    mention requests, approvals or orders. '' unless another data tool ran this turn."""
    other = {r.get("tool_name") for r in (tool_refs or {}).values()} & (DATA_TOOLS - {"suggest_reorder"})
    if not other:
        return ""
    blocks = re.split(r"\n\s*\n", answer or "")
    return "\n\n".join(b.strip() for b in blocks if b.strip() and not _ABOUT_REQUESTS.search(b))


def final(answer: str, tool_refs: dict, question: str, in_team) -> str | None:
    """The reply that replaces the model's answer, or None to keep the model's own.
    in_team: called only when the message tries to act in the chat."""
    head = created(tool_refs, question)
    if not head and chat_action(question) and in_team():
        head = chat_reply(question)
    if not head:
        return None
    return "\n\n".join(p for p in (head, other_parts(answer, tool_refs)) if p)
