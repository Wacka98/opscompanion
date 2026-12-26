import contextvars
import os
import re
import time
import uuid
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, VectorParams, PointStruct, Filter, FilterSelector,
                                  FieldCondition, MatchValue, MatchAny, KeywordIndexParams)
from sentence_transformers import SentenceTransformer

from opscompanion.settings import enabled

_embedder = SentenceTransformer("all-MiniLM-L6-v2")
DEDUP_THRESHOLD = 0.85
VECTOR_SIZE = 384

# Words that don't change what a fact says, left out when two near-identical facts are compared.
# "not", "no" and "never" are not among them.
_FILLER = set("a an the is are was be to for of in on at as and our my we i user s ll re ve m that this it has have".split())


def says_the_same(new: str, old: str) -> bool:
    """True when the older fact already has every word of the new one that carries meaning.
    Near-identical is not enough: "until March" and "until June", or the same sentence with
    another seller ID, score 0.97, and those are changed decisions, not duplicates."""
    def words(text):
        return set(re.findall(r"\w+", text.lower())) - _FILLER
    return words(new) <= words(old)


def _stamp(when: datetime | None) -> str:
    return (when or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()

# ---------- tenant scope ----------
# Every memory belongs to one tenant (an account's random UUID). The tenant for
# the current run is a context variable, like the database engine in db.py:
# set per run (app: every rerun and in the worker thread; eval: a fixed eval
# tenant; CLI: a fixed local tenant) and copied into threads with the context.
# Every MemoryStore read and write filters by it, and raises without one.
EVAL_TENANT = "00000000-0000-4000-8000-00000000e7a1"  # eval/ runs (own collection too)
CLI_TENANT = "00000000-0000-4000-8000-0000000c1100"   # agent.py, the single local user

_tenant = contextvars.ContextVar("tenant_id", default=None)


class TenantRequired(RuntimeError):
    """Memory was used without a tenant in scope."""


def _checked(tenant_id: str | None) -> str | None:
    if tenant_id is None:
        return None
    return str(uuid.UUID(str(tenant_id)))  # rejects a login name passed by mistake


def use_tenant(tenant_id: str | None):
    """Set the tenant for this context (None clears it). Returns a reset token."""
    return _tenant.set(_checked(tenant_id))


@contextmanager
def tenant_scope(tenant_id: str):
    token = use_tenant(tenant_id)
    try:
        yield
    finally:
        _tenant.reset(token)


def current_tenant() -> str:
    t = _tenant.get()
    if not t:
        raise TenantRequired("long-term memory needs a tenant: call use_tenant() for this run")
    return t


def _only(tenant_id: str, *extra) -> Filter:
    return Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)), *extra])


def _visible(tenant_id: str, *extra) -> Filter:
    """_only, without facts a newer one replaced (KEYED_MEMORY). Replaced facts stay
    stored, so erasing personal data still finds them; only searches skip them."""
    f = _only(tenant_id, *extra)
    if enabled("KEYED_MEMORY"):
        f.must_not = [FieldCondition(key="superseded", match=MatchValue(value=True))]
    return f


def client_from_env(host: str, port: int) -> QdrantClient:
    """A Qdrant client, with QDRANT_API_KEY when it is set (docker compose requires one).
    Plain HTTP: Qdrant is reached on this machine or on the compose network, so the
    client's warning about an API key on an insecure connection is silenced here."""
    api_key = os.getenv("QDRANT_API_KEY") or None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Api key is used with an insecure connection")
        return QdrantClient(host=host, port=port, timeout=30, api_key=api_key, https=False)


class MemoryStore:
    def __init__(self, host: str = None, port: int = None, collection: str = "episodic_memory"):
        # env vars set by docker-compose; falls back to localhost for running
        # the app outside Docker during local dev
        host = host or os.getenv("QDRANT_HOST", "localhost")
        port = port or int(os.getenv("QDRANT_PORT", 6333))
        self.client = client_from_env(host, port)
        self.collection = collection
        if not self.client.collection_exists(self.collection):
            self._create()
        self._ensure_tenant_index()

    def _create(self):
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

    def _ensure_tenant_index(self):
        # Qdrant's multitenancy setup: a keyword index on tenant_id marked is_tenant,
        # so each tenant's points are stored together and filtered searches stay fast.
        schema = self.client.get_collection(self.collection).payload_schema or {}
        if "tenant_id" not in schema:
            self.client.create_payload_index(
                collection_name=self.collection, field_name="tenant_id",
                field_schema=KeywordIndexParams(type="keyword", is_tenant=True), wait=True)

    def reset_collection(self, retries: int = 3):
        """Eval-only: remove the current tenant's points. Never called from the main
        app path. Emptying is much cheaper than delete + create, which timed out
        when repeated hundreds of times in a sweep."""
        tenant = current_tenant()
        for attempt in range(retries):
            try:
                if self.client.collection_exists(self.collection):
                    self.client.delete(
                        collection_name=self.collection,
                        points_selector=FilterSelector(filter=_only(tenant)),
                        wait=True,
                    )
                else:
                    self._create()
                    self._ensure_tenant_index()
                return
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))

    def add_memory(self, text: str, session_id: str, source: str, tags: list[str] | None = None,
                   extra: dict | None = None, said_at: datetime | None = None) -> str:
        tenant = current_tenant()
        vector = _embedder.encode(text).tolist()
        point_id = str(uuid.uuid4())
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "tenant_id": tenant,
                    "text": text,
                    "session_id": session_id,
                    "source": source,
                    "tags": tags or [],
                    "created_at": _stamp(said_at),
                    **(extra or {}),
                },
            )],
        )
        return point_id

    def save_fact(self, text: str, session_id: str, source: str,
                  said_at: datetime | None = None) -> tuple[bool, list[str]]:
        """KEYED_MEMORY: save a fact the user stated. If it states a setting
        (memory_keys.fact_keys, e.g. "main category" = moveis_decoracao), every current
        fact that states only settings this one also states is marked replaced, and the
        new one is saved even if it reads almost the same (a change back to an earlier
        value scored 0.91 against the fact it reverses, above the duplicate cut-off).
        Facts without a key go through add_memory_if_new as before.
        said_at is for a conversation summarised after it ended: the fact is dated then, and
        a setting saved since is newer, so it stays and this one is not saved.
        Returns (saved, texts it replaced)."""
        from opscompanion.memory.memory_keys import fact_keys, replaces
        keys = fact_keys(text)
        if not keys:
            return self.add_memory_if_new(text, session_id=session_id, source=source, said_at=said_at), []
        tenant = current_tenant()
        old, offset = [], None
        while True:   # keys are worked out from the text, so facts saved before the switch count too
            points, offset = self.client.scroll(
                collection_name=self.collection, scroll_filter=_visible(tenant),
                limit=500, offset=offset, with_payload=True)
            old += [p for p in points if replaces(keys, fact_keys(p.payload.get("text", "")))]
            if offset is None:
                break
        if said_at and any(p.payload.get("created_at", "") > _stamp(said_at) for p in old):
            return False, []
        new_id = self.add_memory(text, session_id=session_id, source=source, extra={"fact_keys": keys},
                                 said_at=said_at)
        if old:
            self.client.set_payload(
                collection_name=self.collection,
                payload={"superseded": True, "superseded_by": new_id,
                         "superseded_at": datetime.now(timezone.utc).isoformat()},
                points=[p.id for p in old], wait=True)
        return True, [p.payload.get("text", "") for p in old]

    def add_memory_if_new(self, text: str, session_id: str, source: str, tags: list[str] | None = None,
                           dedup_threshold: float = DEDUP_THRESHOLD, said_at: datetime | None = None) -> bool:
        """Save a memory unless this tenant already has it. True if it saved, False if
        it was skipped as a duplicate.

        A duplicate is what the newest near-identical memory already says (says_the_same).
        The newest, because a decision can change back: 40 units, then 60, then 40 again.

        dedup_threshold is deliberately much higher than the retrieval threshold (0.5):
        retrieval wants loose "this might be relevant" matching, this wants strict
        "essentially the same sentence" matching.
        """
        near = self._near_identical(text, dedup_threshold)
        if near and says_the_same(text, near[0]):
            return False
        self.add_memory(text, session_id=session_id, source=source, tags=tags, said_at=said_at)
        return True

    def _near_identical(self, text: str, min_score: float, k: int = 20) -> list[str]:
        """This tenant's current memories that read almost the same as text, newest first."""
        hits = self.client.query_points(
            collection_name=self.collection, query=_embedder.encode(text).tolist(), limit=k,
            query_filter=_visible(current_tenant()), score_threshold=min_score).points
        hits.sort(key=lambda h: h.payload.get("created_at", ""), reverse=True)
        return [h.payload["text"] for h in hits]

    def retrieve_relevant(self, query: str, k: int = 3, min_score: float = DEDUP_THRESHOLD) -> list[str]:
        tenant = current_tenant()
        if not query.strip():
            return []
        vector = _embedder.encode(query).tolist()
        hits = self.client.query_points(
            collection_name=self.collection, query=vector, limit=k, query_filter=_visible(tenant)
        ).points
        return [h.payload["text"] for h in hits if h.score >= min_score]

    def created_at_for(self, texts: list[str]) -> dict[str, str]:
        """When each of these memory texts was saved (latest copy wins), as ISO timestamps."""
        tenant = current_tenant()
        if not texts:
            return {}
        points, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=_only(tenant, FieldCondition(key="text", match=MatchAny(any=list(texts)))),
            limit=500, with_payload=True)
        out: dict[str, str] = {}
        for pt in points:
            t, c = pt.payload.get("text"), pt.payload.get("created_at", "")
            if t in texts and c > out.get(t, ""):
                out[t] = c
        return out

    def recent(self, k: int = 3) -> list[str]:
        """This tenant's most recently saved memories, newest first."""
        tenant = current_tenant()
        points, _ = self.client.scroll(
            collection_name=self.collection, scroll_filter=_visible(tenant),
            limit=200, with_payload=True
        )
        points = sorted(points, key=lambda p: p.payload.get("created_at", ""), reverse=True)
        return [p.payload["text"] for p in points[:k] if p.payload.get("text")]

    def texts(self, page: int = 500) -> list[str]:
        """Every memory text of this tenant (for checking what still refers to kept
        personal data before it is erased)."""
        tenant = current_tenant()
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection, scroll_filter=_only(tenant),
                limit=page, offset=offset, with_payload=True)
            out += [p.payload.get("text", "") for p in points]
            if offset is None:
                return out


def key_values_note(text: str) -> str:
    """MEMORY_KEY_VALUES: the settings a fact states, as the exact values the tools take
    (' (saved setting: main category = moveis_decoracao)'), or '' for an ordinary note.
    Worked out from the text by memory_keys, so facts saved earlier get it too. q45: the
    fact "main category is furniture and decor (moveis_decoracao)" sent the English words
    to the stock tool, which found no data."""
    from opscompanion.memory.memory_keys import fact_keys
    keys = fact_keys(text)
    if not keys:
        return ""
    return " (saved setting: " + "; ".join(f"{k} = {v}" for k, v in keys.items()) + ")"


def format_recency(hits: list[str], dates: dict[str, str], key_values: bool = False) -> str:
    """Render hits (already newest first) as '- [YYYY-MM-DD HH:MM:SS UTC] text' lines;
    with key_values, each fact that states a setting ends with its value."""
    return "\n".join(f"- [{dates.get(h, '')[:19].replace('T', ' ')} UTC] {h}"
                     + (key_values_note(h) if key_values else "") for h in hits)


# REFERENCE_QUERY: "my team's region", "our main category". Embedding the whole question
# dilutes these with data words ("show delivery performance"); the phrase alone matches
# the saved fact far better (all-MiniLM-L6-v2: 0.19 -> 0.48 for q43).
_REF_STOP = r"(?:is|are|was|were|be|for|in|on|at|and|or|but|with|to|of|from|by|as|that|this|than|now|instead)"
_REF_PHRASE = re.compile(
    rf"\b(?:my|our)\s+[\w'’-]+(?:\s+(?!{_REF_STOP}\b)[\w'’-]+){{0,2}}", re.IGNORECASE)


def reference_phrases(text: str) -> list[str]:
    """Each "my/our ..." phrase (up to three words after the pronoun), in order, without repeats."""
    out = []
    for p in _REF_PHRASE.findall(text or ""):
        p = p.strip(" .,;:!?'’")
        if p.lower() not in (x.lower() for x in out):
            out.append(p)
    return out


def search_with_references(retrieve, query: str, k: int, min_score: float) -> list[str]:
    """retrieve(query, k=, min_score=) for the full query, then for each reference phrase;
    results merged in that order without duplicates."""
    hits = list(retrieve(query, k=k, min_score=min_score))
    for phrase in reference_phrases(query):
        hits += [h for h in retrieve(phrase, k=k, min_score=min_score) if h not in hits]
    return hits