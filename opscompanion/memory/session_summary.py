"""What a finished conversation leaves in long-term memory.

A message that only states a decision or a fact is saved by the assistant during the
conversation. One stated next to a question ("We'll hold off on garden tools until March.
What else is at risk?") is answered but not saved: 0 of 6 on the real model (24 Dec 2026).
This module finds those when the user leaves the conversation.

Code lists the sentences in which the user states something, the model only picks the ones
worth keeping, and what is saved is the user's own sentence. The model sees those sentences
and nothing else, so no text from an answer or from the data can become a memory, and
neither can anything it makes up. What a sentence points at ("the second one") is worked
out by code and written behind it as an ID, category or state; a sentence where that isn't
certain is left out. A conversation of questions only needs no model call.

    items = said(messages)            # code
    reply = model(prompt(items))      # "1\\n3" or "NONE"
    for fact in facts(reply, items)   # code
"""
import re
from typing import NamedTuple

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from opscompanion.guardrails.safety import mask_pii, save_allowed
from opscompanion.memory.memory_keys import STATES, _categories, fact_keys
from opscompanion.prompting.context import compact_turn, split_turns

MAX_MESSAGE_CHARS = 1000    # longer messages are mostly pasted text, not the user's own statement
MAX_SENTENCE_CHARS = 300
MAX_ITEMS = 30              # sentences offered to the model, the latest ones
MAX_FACTS = 5               # saved from one conversation

# What the app writes when the user clicks a saved note (ui/suggestions.py). The rest of that
# message is the note itself, so it says nothing new.
SAVED_NOTE = "Follow up on this saved note using the latest data: "

INSTRUCTIONS = """You pick what to remember from a conversation between a user and their supply chain assistant. It has ended, and your picks are kept for later conversations.

You get sentences the user wrote, numbered, oldest first. Pick those that will still matter later:
- a decision, such as who to buy from or what to stop, delay or skip
- a rule, limit, budget or preference of theirs
- a problem they report, such as a supplier sending damaged goods
- a fact about their business

Don't pick:
- requests for data, even short ones ("Stock risk for toys"), thanks, or remarks about an answer
- something they are only considering
- a sentence they changed or took back later: pick the later one only
- a sentence marked (already saved)

Reply with the numbers only, one per line. If nothing is worth keeping, reply NONE."""


# ---------- the user's sentences that state something ----------
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_LEAD_IN = re.compile(     # "OK, ", "Thanks! ", with a comma or stop after it
    r"^(?:(?:ok(?:ay)?|great|good|nice|perfect|thanks|thank\s+you|hi|hello|hey|yes|sure|right|well|also"
    r"|by\s+the\s+way|btw|got\s+it|understood|makes\s+sense|that\s+(?:makes\s+sense|settles\s+it|helps)|fair\s+enough|al(?:l\s+)?right"
    r"|cool|in\s+that\s+case|sim|obrigad[oa]|[óo]timo|bom|ol[áa]|oi|entendi|certo|beleza|nesse\s+caso)\s*[,.!:;–—-]+\s*)+", re.I)
_ASKED = r"what|which|who|whose|how|why|where|qual|quais|quant[oa]s?|quem|como|onde|por\s*que|o\s+que"
_REQUEST = (r"show|list|rank|compare|suggest|give\s+(?:me|us)|tell\s+(?:me|us)|check|cross-check|find|get|analy[sz]e|recommend"
            r"|calculate|look\s+up|pull|run|summari[sz]e|explain|write|help|prepare|raise|place|submit|create|draft|send"
            r"|approve|reject|(?:re)?order\s+\d+|let\s+me|let'?s\s+(?:see|look|check|compare)"
            r"|i(?:'d|\s+would)?\s+(?:need|want|like)\s+(?:to\s+(?:see|know|check|compare|look|find|get)|the|a|an|some|all|your|you)"
            r"|mostr[ea]|list[ea]|sug[ei]r[ae]|analis[ea]|verifi(?:que|ca)|calcul[ea]|expli(?:que|ca)|prepar[ea]|cri[ea]"
            r"|envi[ea]|me\s+(?:mostr[ea]|dig[ao]|d[êe]|ajud[ea])|quero\s+ver|preciso\s+(?:ver|saber|d[eo])")
_ASKS = re.compile(rf"^(?:\W*(?:ok(?:ay)?|so|and|but|also|then|now|please|great|e|mas|agora|por\s+favor)\b)*\W*"
                   rf"(?:{_ASKED}|is|are|was|were|does|did|do(?!\s+not\b)|can(?!['’]t\b)|could|should|would|will|has|{_REQUEST})\b", re.I)
_AND_THEN = r"(?:(?:so|and|but|then|now|please|e|mas|ent[ãa]o)\s+)"
_THEN_REQUESTS = re.compile(rf"\s*[,;:–—]\s*{_AND_THEN}*(?=(?:{_REQUEST})\b)", re.I)       # ", show me SP demand"
# ", so what else ...?" or " and is it ...?", but not "was bad but is fine now": a verb needs its subject after it
_THEN_ASKED = re.compile(rf"(?:\s*[,;:–—]\s*{_AND_THEN}*|\s+(?:so|and|but|e|mas)\s+)"
                         rf"(?=(?:{_ASKED}|any|(?:is|are|was|were|does|did|do|can|could|should|would|will|has|have)\s+"
                         r"(?:i|you|we|they|it|he|she|there))\b)", re.I)
# ... and where a statement starts after a request: "Show me SP demand, we'll skip X this quarter"
_THEN_STATES = re.compile(r"\s*[,;–—]\s*(?=(?:we|our|i|my|n[óo]s|nossos?|nossas?|vamos)\b)", re.I)
_CONDITION = re.compile(r"^(?:if|when|whenever|unless|se|caso|quando)\b", re.I)
_UNDECIDED = re.compile(r"^(?:suppose|supposing|assuming|imagine|let'?s\s+say)\b"
                        r"|\b(?:thinking\s+(?:about|of)|considering|might|maybe|perhaps|not\s+sure|wondering"
                        r"|talvez|pensando\s+em)\b", re.I)
_REMARK = re.compile(r"\b(?:that|this|your|the\s+last|the\s+previous)\s+(?:last\s+|previous\s+)?(?:table|answer|list|result|response|reply"
                     r"|chart|ranking|figure|number|report|question)s?\b|\bin\s+this\s+chat\b", re.I)

# "Stock risk for beleza_saude.": a topic without a verb is a request too
_TOPIC = re.compile(r"^(?:the\s+|an?\s+)?(?:full|complete|quick|overall|current|latest|stock|delivery|regional|supplier|seller"
                    r"|product|top|best|worst|demand|sales|quality|risk|performance|overview|summary|details|reorder"
                    r"|risco|demanda|entregas?|vendas|fornecedores|ranking)\b", re.I)
_VERB = re.compile(r"\b(?:is|are|was|were|has|have|had|will|must|should|can|keeps?|needs?|gets?|got|goes|went|gives?|gave|sent"
                   r"|fell|rose|grew|costs?|takes?|took|makes?|sells?|sold|ships?|stays?|comes?|came"
                   r"|[a-z]+ed|é|est[áa][o]?|foi|foram|tem|t[êe]m|caiu|subiu|precisa\w*)\b|['’](?:s|re|ll|ve|t)\b", re.I)

# "Given regional demand for X and its stock risk, what ...?": the half before the question states nothing
_OPENING = re.compile(r"^(?:given|based\s+on|considering|looking\s+at|with|for|in|on|at|from|about|regarding|as\s+for|besides"
                      r"|apart\s+from|compared\s+(?:to|with)|among|across|between|dad[oa]s?|considerando|com|para|em|sobre)\b", re.I)


def _incomplete(text: str) -> bool:
    """A topic or an opening without anyone doing something in it. "Given our budget of 40
    units" does state something: it names a figure of theirs."""
    if not (_TOPIC.match(text) or _OPENING.match(text)):
        return False
    rest = _OPENING.sub("", text)
    return not (_VERB.search(rest) or re.search(r"\b(?:we|i|they|n[óo]s)\b", rest, re.I)
                or (re.search(r"\b(?:our|my|noss[oa])\b", rest, re.I) and re.search(r"\d", rest)))


def statements(message: str) -> list[str]:
    """The sentences of a message that state something, in the user's own words. Questions,
    requests, "what if", undecided ones and remarks about an answer are left out, and a
    question at the end of a sentence is cut off."""
    out = []
    if len(message) > MAX_MESSAGE_CHARS or message.startswith(SAVED_NOTE):
        return out
    for sentence in _SENTENCE.split(message):
        text = _LEAD_IN.sub("", sentence.strip())
        if _ASKS.match(text) and "?" not in text:
            text = (_THEN_STATES.split(text, maxsplit=1) + [""])[1]
        text = _THEN_REQUESTS.split(text, maxsplit=1)[0]
        if "?" in text:
            text = _THEN_ASKED.split(text, maxsplit=1)[0]
        text = text.rstrip(" ,;:–—-")
        words = re.findall(r"\w+", re.sub(r"^(?:and|so|but|e|mas)\s", "", text, flags=re.I))
        if ("?" in text or len(words) < 3 or len(text) > MAX_SENTENCE_CHARS
                or _ASKS.match(text) or _UNDECIDED.search(text) or _REMARK.search(text)
                or _incomplete(text)
                or (_CONDITION.match(text) and "," not in text)):   # "If we dropped X" without what follows
            continue
        out.append(text)
    return out


# ---------- what a sentence points at ----------
_ID = re.compile(r"\b[0-9a-f]{32}\b|\b[A-Z]{1,3}_\w+\b")
_NOUN = r"(?:seller|supplier|product|item)"
_NTH = re.compile(         # points at a place in a list; "the first two weeks" doesn't
    rf"\bthe\s+(?:(?:first|top|second|third|fourth|fifth)\s+(?:one\b|(?:two|three)\b(?!\s+(?!(?:as|is|was|has|this|us|{_NOUN}s?)\b)[a-z]+s\b))"
    rf"|(?:first|second|third|fourth|fifth)\s+{_NOUN}\b)"
    r"|\b(?:take|use|pick|choose|with|keep|prefer|drop|skip|want|try)\s+the\s+(?:first|second|third|fourth|fifth)(?=\s+as\b|\s*[.,;]|\s*$)"
    r"|\bo\s+(?:primeir|segund|terceir)o(?=\s+(?:como|fornecedor|vendedor|produto)\b|\s*[.,;]|\s*$)", re.I)
_NARROWED = re.compile(    # "the second one in SP" isn't row 2; "the second one in the table" is
    r"\s+(?:(?:with|that|who|which|we|i)\b|(?:in|on|from|at|of)\s+(?!(?:the|that|this|your)\s+(?:list|table|ranking)\b))", re.I)
_ORDER = {"first": 1, "top": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
          "primeir": 1, "segund": 2, "terceir": 3}
_THAT_ONE = re.compile(rf"\b(?:(?:the|that|this|these|those)\s+(?:\w+\s+){{0,2}}ones?|(?:that|this|these|those|the\s+same)\s+(?:{_NOUN}s?|category|categories)"
                       r"|(?:these|those|the\s+other)\s+two|ess[ea]s?|est[ea]s?|aquel[ea]s?)\b", re.I)
_PRONOUN = re.compile(r"\b(?:it|its|they|them|their|there(?!['’]|\s+(?:is|are|was|were|will|has|have)\b)"
                      rf"|both(?=\s*[.,;]|\s*$|\s+(?:as|for|of\s+them|{_NOUN}s)\b)|el[ea]s?)\b(?:['’]\w+)?", re.I)
# "that" as the whole answer, which no name can stand for: "That's too slow for us", "We'll do that."
_THAT_IS = re.compile(
    r"^(?:(?:and|but|so)\s+)?(?:that|this|isso|isto)(?:['’]s|\s+(?:is|was|will|would|won['’]t|isn['’]t|doesn['’]t|looks?|sounds?"
    r"|seems?|works?|é|foi|parece))(?!\s+why\b)\b(?!.*[,;–—]\s*(?:(?:so|and|then)\s+)?(?:we|i|our|my|let['’]?s|n[óo]s|vamos)\b)", re.I)
_DO_THAT = re.compile(r"\b(?:do|doing|did)\s+(?:that|this)\b|(?<!remember\s)\b(?:that|this|isso)(?=\s*[.;!]|\s*$)", re.I)
_NOUN_BEFORE = re.compile(r"\b(?:our|my|the|an?|nossos?|nossas?|os?|as?|uma?)\s+\w+", re.I)   # "Our customers say they ..."


def _names(text: str, categories: set[str]) -> list[str]:
    """IDs, categories and states in the text, in order, each once."""
    return list(dict.fromkeys(t for t in re.findall(r"\w+", text)
                              if _ID.fullmatch(t) or t.lower() in categories or t in STATES))


def _points(sentence: str, categories: set[str]) -> bool:
    """True when the sentence can't be understood without the messages before it."""
    if _NTH.search(sentence):
        return True
    if _ID.search(sentence):
        return False
    if _THAT_ONE.search(sentence) or _DO_THAT.search(sentence):
        return True
    if _THAT_IS.match(sentence) and all(n in STATES for n in _names(sentence, categories)):
        return True                     # but not "This is the last year we sell perfumaria"
    m = _PRONOUN.search(sentence)
    before = sentence[:m.start()] if m else ""
    return bool(m) and not _names(before, categories) and not _NOUN_BEFORE.search(before)


def _rows(answer: str, categories: set[str]) -> list[str]:
    """What each row of the answer's table or list is about. [] when "the second one" would be
    unclear: several tables, or a row with two IDs (a product and its seller)."""
    tables, rows = [], []
    for line in answer.splitlines():
        if re.match(r"\s*(?:\||\d+[.)]\s|[-*•]\s)", line):
            if about := _ID.findall(line) or [n for n in _names(line, categories) if n not in STATES]:
                rows.append(about)
        elif line.strip() and rows:
            tables.append(rows)
            rows = []
    tables += [rows] if rows else []
    if len(tables) != 1 or any(len(set(about)) != 1 for about in tables[0]):
        return []
    return [about[0] for about in tables[0]]


def _spelled_out(sentence: str, question: str, answer: str, categories: set[str]) -> str | None:
    """The sentence with the ID, category or state behind each thing it points at in the
    exchange before it: "the second one (<id>)". None when that isn't certain."""
    def named_after(m, names):
        return sentence[:m.end()] + f" ({', '.join(names)})" + sentence[m.end():]

    places = list(_NTH.finditer(sentence))
    if places:
        rows = _rows(answer, categories)
        for m in reversed(places):      # from the end, so the earlier positions stay right
            start = next(n for word, n in _ORDER.items() if re.search(rf"\b{word}", m[0], re.I)) - 1
            stop = start + (2 if re.search(r"\btwo\b", m[0], re.I) else 3 if re.search(r"\bthree\b", m[0], re.I) else 1)
            if len(rows) < stop or _NARROWED.match(sentence, m.end()):
                return None
            sentence = named_after(m, rows[start:stop])
        return sentence

    m = _THAT_ONE.search(sentence) or _PRONOUN.search(sentence)
    what = m[0].lower() if m else ""
    if not m or (what.startswith("it") and not m.start()) or what.startswith("the other"):
        return None                     # "That's too slow for us", "It's been a slow month"
    asked = _names(question, categories)
    if "categor" in what:
        names = [n for n in asked if n.lower() in categories]
    elif re.match(r"(?:it|its|there|el[ea])\b", what) and len(asked) == 1:
        names = asked                   # "Stock risk for beleza_saude?" ... "we'll skip it"
    else:                               # the only seller or product in view
        names = list(dict.fromkeys(_ID.findall(f"{question}\n{answer}")))
    two = re.search(r"\b(?:both|two)\b", what)
    several = re.search(r"\b(?:ones|these|those|\w+s)$", what) and what not in ("its", "elas", "eles")
    if len(names) != (2 if two else 1) or (several and not two):
        return None
    return named_after(m, names)


# ---------- the three steps ----------
class Said(NamedTuple):
    text: str               # the user's sentence, with what it points at
    saved: bool             # the assistant saved it during the conversation


def _saved_in(turn) -> list[str]:
    """The facts save_memory saved, or found already saved, in this turn."""
    results = [str(m.content) for m in turn if getattr(m, "name", None) == "save_memory"]
    return [r.split(": ", 1)[-1] for r in results
            if re.match(r"(?:\[\w+\] )?(?:Saved to long-term memory|Already remembered)\b", r)]


def said(messages: list[BaseMessage]) -> list[Said]:
    """What the user stated in the conversation, oldest first; [] if nothing is left to save.
    Sentences the assistant already saved stay in the list, marked, because they show the
    model that an earlier decision has changed since."""
    categories = {c.lower() for c in _categories()}
    items, question, answer = [], "", ""
    for turn in split_turns(messages):
        if not isinstance(turn[0], HumanMessage):
            continue
        message = str(turn[0].content)
        mine, saves = statements(message), _saved_in(turn)
        for text in mine:
            saved = bool(saves) and (len(mine) == 1 or any(save_allowed(fact, text) for fact in saves))
            if not saved and _points(text, categories):
                earlier = message[:message.find(text)]   # "How is seller X? We'll stop using them."
                before = (earlier, "") if _names(earlier, categories) else (question, answer)
                text = _spelled_out(text, *before, categories)
            if text:
                items.append(Said(text, saved))
        question, answer = message, "".join(str(m.content) for m in compact_turn(turn)[1:])
    # A setting (main category, team region) stated again later: only its last value counts.
    kept, later = [], set()
    for item in reversed(items):
        keys = set(fact_keys(item.text, categories))
        if not keys & later:
            kept.insert(0, item)
        later |= keys
    kept = kept[-MAX_ITEMS:]
    return kept if any(not i.saved for i in kept) else []


def prompt(items: list[Said]) -> list[BaseMessage]:
    lines = [f"{n}. {'(already saved) ' if item.saved else ''}{item.text}" for n, item in enumerate(items, 1)]
    return [SystemMessage(content=INSTRUCTIONS), HumanMessage(content="\n".join(lines))]


def facts(reply: str, items: list[Said]) -> list[str]:
    """The sentences picked, ready to save. Only the numbers in the reply are used."""
    picked = set()
    for line in (reply or "").splitlines():
        if re.fullmatch(r"\W*\d+(?:\W+\d+)*\W*", line):   # "3", or "1, 3"
            picked.update(int(n) for n in re.findall(r"\d+", line))
        elif m := re.match(r"\W*(\d+)\b", line):          # "3. We'll hold off on ..."
            picked.add(int(m[1]))
    return [mask_pii(item.text) for n, item in enumerate(items, 1) if n in picked and not item.saved][-MAX_FACTS:]
