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
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")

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

    def add_memory(self, text: str, session_id: str, source: str, tags: list[str] | None = None):
        tenant = current_tenant()
        vector = _embedder.encode(text).tolist()
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "tenant_id": tenant,
                    "text": text,
                    "session_id": session_id,
                    "source": source,
                    "tags": tags or [],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )],
        )

    def add_memory_if_new(self, text: str, session_id: str, source: str, tags: list[str] | None = None,
                           dedup_threshold: float = 0.85) -> bool:
        """Save a memory only if this tenant has nothing near-identical already.
        Returns True if it saved, False if it was skipped as a duplicate.

        dedup_threshold is deliberately much higher than the retrieval
        threshold (0.5) — retrieval wants loose "this might be relevant"
        matching, dedup wants strict "this is essentially the same fact"
        matching. Conflating the two would either block legitimately
        distinct memories or let obvious duplicates through.
        """
        existing = self.retrieve_relevant(text, k=1, min_score=dedup_threshold, exact_ids=False)
        if existing:
            return False
        self.add_memory(text, session_id=session_id, source=source, tags=tags)
        return True

    def retrieve_relevant(self, query: str, k: int = 3, min_score: float = DEDUP_THRESHOLD,
                          exact_ids: bool = True) -> list[str]:
        tenant = current_tenant()
        if not query.strip():
            return []
        vector = _embedder.encode(query).tolist()
        hits = self.client.query_points(
            collection_name=self.collection, query=vector, limit=k, query_filter=_only(tenant)
        ).points
        texts = [h.payload["text"] for h in hits if h.score >= min_score]
        # Hybrid (HYBRID_MEMORY=1): memories containing an exact ID from the
        # query go first, since embeddings are poor at matching 32-char IDs.
        if exact_ids and enabled("HYBRID_MEMORY"):
            ids = set(HEX32.findall(query.lower()))
            if ids:
                points, _ = self.client.scroll(
                    collection_name=self.collection, scroll_filter=_only(tenant),
                    limit=200, with_payload=True)
                exact = [p.payload["text"] for p in points
                         if any(i in p.payload.get("text", "").lower() for i in ids)]
                texts = (exact + [t for t in texts if t not in exact])[:k]
        return texts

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
            collection_name=self.collection, scroll_filter=_only(tenant),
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


def format_recency(hits: list[str], dates: dict[str, str], tiebreak: bool = False) -> str:
    """Render hits (already newest first) as '- [YYYY-MM-DD HH:MM:SS UTC] text' lines.
    With tiebreak, hits whose times fall in the same second also show milliseconds,
    so two facts saved in quick succession can be told apart."""
    secs = [dates.get(h, "")[:19].replace("T", " ") for h in hits]
    lines = []
    for h, sec in zip(hits, secs):
        stamp = sec
        if tiebreak and sec and secs.count(sec) > 1:
            frac = dates.get(h, "")[19:]
            stamp = f"{sec}.{frac[1:4] if frac.startswith('.') else '000'}"
        lines.append(f"- [{stamp} UTC] {h}")
    return "\n".join(lines)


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


def search_with_references(retrieve, query: str, k: int, min_score: float, use_refs: bool) -> list[str]:
    """retrieve(query, k=, min_score=) for the full query, then (use_refs) for each reference
    phrase; results merged in that order without duplicates."""
    hits = list(retrieve(query, k=k, min_score=min_score))
    if use_refs:
        for phrase in reference_phrases(query):
            hits += [h for h in retrieve(phrase, k=k, min_score=min_score) if h not in hits]
    return hits