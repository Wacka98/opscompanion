"""Conversations (threads): who owns each one, and where its history lives.

Each conversation is a LangGraph thread. Its full message history (questions,
tool calls, tool results, answers) is kept by the Postgres checkpointer, keyed
by thread_id. app_threads records the owner (tenant_id), the title, the
thread's empty root checkpoint and the checkpoint at the end of each
completed turn.

The checkpointer knows nothing about tenants, so it is only reached through
ThreadStore, which checks the owner first. A thread that doesn't exist and a
thread owned by someone else give the same ThreadNotFound.

Every run forks from a checkpoint recorded here (the root, or the end of the
last completed turn), and only a completed turn moves the head. A stopped or
failed turn may leave checkpoints behind, but they are never on the path that
is loaded or continued, so a half-written turn (a tool call without its
result, say) never reaches the model.
"""
import contextvars
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

from opscompanion.auth.accounts import database_url
from opscompanion.usage import limits
from opscompanion.storage import pii_vault
from opscompanion.memory.memory_store import current_tenant
from opscompanion.telemetry.observability import trace_ids

TITLE_CHARS = 60       # a title is the first question, shortened to this
MAX_TITLE_CHARS = 80   # a renamed title is cut to this
LIST_LIMIT = 50
# A conversation left by closing the tab gets its summary at the next sign-in, once it
# has been idle this long (so a conversation open in another tab isn't summarised
# half-way), and at most this many per sign-in, oldest first.
LEFT_IDLE_MINUTES = 30
LEFT_MAX_PER_SIGN_IN = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_threads (
    thread_id           uuid PRIMARY KEY,
    tenant_id           uuid NOT NULL,
    title               text NOT NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    root_checkpoint_id  text NOT NULL,
    -- one entry per completed turn: checkpoint_id, n_messages, elapsed, thinking
    turns               jsonb NOT NULL DEFAULT '[]'::jsonb,
    -- messages already summarized into long-term memory
    summarized_upto     integer NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS app_threads_tenant_recent ON app_threads (tenant_id, updated_at DESC);
"""
log = logging.getLogger(__name__)

# Personal data vault tokens ([phone:1], [email:2]) wherever a conversation keeps text:
# its title and every checkpoint, including branches left by edits.
_TOKEN_BYTES = re.compile(rb"\[(?:phone|email):\d+\]")
_THREAD_TEXT = """
SELECT convert_to(title, 'UTF8') FROM app_threads WHERE thread_id = %(t)s::text::uuid
UNION ALL SELECT blob FROM checkpoint_blobs WHERE thread_id = %(t)s::text AND blob IS NOT NULL
UNION ALL SELECT blob FROM checkpoint_writes WHERE thread_id = %(t)s::text
UNION ALL SELECT convert_to(checkpoint::text, 'UTF8') FROM checkpoints WHERE thread_id = %(t)s::text
"""
_TOKEN_IN_USE = """
SELECT EXISTS (SELECT 1 FROM app_threads t WHERE t.tenant_id = %(tenant)s::uuid AND (
    strpos(t.title, %(s)s::text) > 0
    OR EXISTS (SELECT 1 FROM checkpoint_blobs b WHERE b.thread_id = t.thread_id::text
               AND position(%(b)s::bytea IN b.blob) > 0)
    OR EXISTS (SELECT 1 FROM checkpoint_writes w WHERE w.thread_id = t.thread_id::text
               AND position(%(b)s::bytea IN w.blob) > 0)
    OR EXISTS (SELECT 1 FROM checkpoints c WHERE c.thread_id = t.thread_id::text
               AND strpos(c.checkpoint::text, %(s)s::text) > 0)))
"""
_COLUMNS = "thread_id, title, root_checkpoint_id, turns, summarized_upto, updated_at"


class ThreadNotFound(LookupError):
    """No such conversation for this tenant (it may not exist, or belong to someone else)."""

    def __init__(self):
        super().__init__("conversation not found")


class ThreadChanged(RuntimeError):
    """The conversation moved on (another tab finished a turn) while this turn ran."""


@dataclass(frozen=True)
class Thread:
    thread_id: str
    title: str
    root: str
    turns: list          # [{"checkpoint_id", "n_messages", "elapsed", "thinking", "span_id"?, "feedback"?}, ...]
    summarized_upto: int
    updated_at: datetime

    @property
    def head(self) -> tuple[str, int]:
        """(checkpoint_id, number of messages) where the next turn starts."""
        if self.turns:
            return self.turns[-1]["checkpoint_id"], self.turns[-1]["n_messages"]
        return self.root, 0


def title_from(question: str, limit: int = TITLE_CHARS) -> str:
    """The first question, on one line, cut at a word boundary."""
    text = " ".join(str(question).split())
    if len(text) <= limit:
        return text or "New chat"
    cut = text[:limit - 1]
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space]
    return cut.rstrip(" ,.;:-?!") + "…"


def connect() -> psycopg.Connection:
    """A new connection. Tests replace this to use their own schema."""
    return psycopg.connect(database_url())


def ensure_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


def make_checkpointer(conninfo: str | None = None, **connect_kwargs) -> PostgresSaver:
    """The LangGraph Postgres checkpointer on a small connection pool; creates its tables."""
    pool = ConnectionPool(
        conninfo or database_url(), min_size=1, max_size=10, open=True,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                **connect_kwargs})
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def _thread(row) -> Thread:
    tid, title, root, turns, upto, updated = row
    return Thread(str(tid), title, root, list(turns or []), upto, updated)


class ThreadStore:
    """The current tenant's conversations. Every method needs a tenant in scope
    (memory_store.use_tenant) and raises TenantRequired without one."""

    def __init__(self, graph):
        if graph.checkpointer is None:
            raise ValueError("the graph must be compiled with a checkpointer")
        self.graph = graph

    # ---------- helpers ----------
    @staticmethod
    def _config(thread_id: str, checkpoint_id: str | None = None) -> dict:
        conf = {"thread_id": str(thread_id)}
        if checkpoint_id:
            conf["checkpoint_id"] = checkpoint_id
        return {"configurable": conf}

    @staticmethod
    def _get(conn, thread_id, lock: bool = False) -> Thread:
        tenant = current_tenant()
        try:
            tid = str(uuid.UUID(str(thread_id)))
        except ValueError:
            raise ThreadNotFound() from None
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM app_threads WHERE thread_id = %s AND tenant_id = %s"
            + (" FOR UPDATE" if lock else ""), (tid, tenant)).fetchone()
        if row is None:
            raise ThreadNotFound()
        return _thread(row)

    def _messages_at(self, thread_id: str, checkpoint_id: str) -> list:
        state = self.graph.get_state(self._config(thread_id, checkpoint_id))
        return list(state.values.get("messages", []))

    # ---------- reading ----------
    def get(self, thread_id) -> Thread:
        with connect() as conn:
            return self._get(conn, thread_id)

    def list_threads(self, limit: int = LIST_LIMIT) -> list[Thread]:
        """Conversations with at least one completed turn, most recently used first."""
        with connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM app_threads WHERE tenant_id = %s "
                "AND jsonb_array_length(turns) > 0 ORDER BY updated_at DESC, thread_id LIMIT %s",
                (current_tenant(), limit)).fetchall()
        return [_thread(r) for r in rows]

    def left_unsummarized(self, idle_minutes: int = LEFT_IDLE_MINUTES,
                          limit: int = LEFT_MAX_PER_SIGN_IN) -> list[Thread]:
        """This tenant's conversations with a part not yet summarised and no turn for
        idle_minutes: left by closing the tab. Oldest first, at most limit."""
        with connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM app_threads WHERE tenant_id = %s "
                "AND jsonb_array_length(turns) > 0 "
                "AND (turns -> -1 ->> 'n_messages')::int > summarized_upto "
                "AND updated_at < now() - make_interval(mins => %s) "
                "ORDER BY updated_at, thread_id LIMIT %s",
                (current_tenant(), int(idle_minutes), int(limit))).fetchall()
        return [_thread(r) for r in rows]

    def messages(self, thread_id) -> list:
        """The full history at the head: questions, tool calls, tool results, answers."""
        thread = self.get(thread_id)
        return self._messages_at(thread.thread_id, thread.head[0]) if thread.turns else []

    def turns(self, thread_id) -> list[tuple[dict, list]]:
        """Each completed turn with its messages (from its question to its answer)."""
        thread = self.get(thread_id)
        if not thread.turns:
            return []
        msgs = self._messages_at(thread.thread_id, thread.head[0])
        out, start = [], 0
        for rec in thread.turns:
            out.append((rec, msgs[start:rec["n_messages"]]))
            start = rec["n_messages"]
        return out

    # ---------- running a turn ----------
    def create(self, title: str) -> Thread:
        """A new, empty conversation owned by the current tenant."""
        tenant = current_tenant()
        tid = str(uuid.uuid4())
        root = self.graph.update_state(self._config(tid), {"messages": []}, as_node="__start__")
        with connect() as conn:
            row = conn.execute(
                "INSERT INTO app_threads (thread_id, tenant_id, title, root_checkpoint_id) "
                f"VALUES (%s, %s, %s, %s) RETURNING {_COLUMNS}",
                (tid, tenant, title_from(title), root["configurable"]["checkpoint_id"])).fetchone()
        return _thread(row)

    def run_config(self, thread_id) -> tuple[dict, str, int]:
        """(config, parent checkpoint, messages before the turn) for the next turn.
        The run forks from the recorded head, never from whatever was written last."""
        thread = self.get(thread_id)
        parent, n = thread.head
        conf = self._config(thread.thread_id, parent)
        conf["configurable"]["tenant_id"] = current_tenant()
        return conf, parent, n

    def record_turn(self, thread_id, parent: str, checkpoint_id: str, n_messages: int, *,
                    question: str, elapsed: float = 0.0, thinking: bool = False,
                    span_id: str | None = None) -> Thread:
        """A turn completed: its last checkpoint becomes the head. The first completed
        turn also sets the title. span_id is the turn's chat.turn span, for user
        feedback. Raises ThreadChanged if the head moved meanwhile."""
        with connect() as conn:
            thread = self._get(conn, thread_id, lock=True)
            if thread.head[0] != parent:
                raise ThreadChanged("the conversation changed while this turn ran")
            rec = {"checkpoint_id": checkpoint_id, "n_messages": n_messages,
                   "elapsed": round(float(elapsed), 1), "thinking": bool(thinking)}
            if span_id:
                rec["span_id"] = span_id
            turns = thread.turns + [rec]
            title = thread.title if thread.turns else title_from(question)
            row = conn.execute(
                "UPDATE app_threads SET turns = %s, title = %s, updated_at = now() "
                f"WHERE thread_id = %s RETURNING {_COLUMNS}",
                (Jsonb(turns), title, thread.thread_id)).fetchone()
        return _thread(row)

    def set_feedback(self, thread_id, checkpoint_id: str, feedback: dict) -> Thread:
        """Keep the user's feedback on one answer with its turn, so it shows again when
        the conversation is reopened. Raises ThreadNotFound for another tenant's thread
        or for a turn that is no longer in the conversation (edited away)."""
        with connect() as conn:
            thread = self._get(conn, thread_id, lock=True)
            turns = [dict(t) for t in thread.turns]
            match = [t for t in turns if t["checkpoint_id"] == checkpoint_id]
            if not match:
                raise ThreadNotFound()
            match[0]["feedback"] = feedback
            row = conn.execute(
                f"UPDATE app_threads SET turns = %s WHERE thread_id = %s RETURNING {_COLUMNS}",
                (Jsonb(turns), thread.thread_id)).fetchone()
        return _thread(row)

    def truncate_to(self, thread_id, checkpoint_id: str | None) -> Thread:
        """Edit and rerun: keep the turns up to and including the one ending at
        checkpoint_id (None keeps none), so the next turn forks from there."""
        with connect() as conn:
            thread = self._get(conn, thread_id, lock=True)
            if checkpoint_id is None:
                keep = 0
            else:
                ids = [t["checkpoint_id"] for t in thread.turns]
                if checkpoint_id not in ids:
                    raise ThreadNotFound()
                keep = ids.index(checkpoint_id) + 1
            turns = thread.turns[:keep]
            n = turns[-1]["n_messages"] if turns else 0
            row = conn.execute(
                "UPDATE app_threads SET turns = %s, summarized_upto = LEAST(summarized_upto, %s) "
                f"WHERE thread_id = %s RETURNING {_COLUMNS}",
                (Jsonb(turns), n, thread.thread_id)).fetchone()
        return _thread(row)

    # ---------- managing ----------
    def rename(self, thread_id, title: str) -> Thread:
        clean = " ".join(str(title or "").split())[:MAX_TITLE_CHARS]
        if not clean:
            raise ValueError("a title can't be empty")
        with connect() as conn:
            thread = self._get(conn, thread_id, lock=True)
            row = conn.execute(
                f"UPDATE app_threads SET title = %s WHERE thread_id = %s RETURNING {_COLUMNS}",
                (clean, thread.thread_id)).fetchone()
        return _thread(row)

    def delete(self, thread_id, memories=None) -> None:
        """Remove the conversation: its checkpoints, then its row. Then the personal data
        kept for it (pii_vault): the values of its tokens that no other conversation of
        the tenant, and no memory (memories(): the tenant's memory texts), still uses.
        If that check can't be made, the values are kept ("Erase my personal data"
        removes them all)."""
        thread = self.get(thread_id)  # owner check first
        tokens = self._pii_tokens(thread.thread_id)
        self.graph.checkpointer.delete_thread(thread.thread_id)
        with connect() as conn:
            conn.execute("DELETE FROM app_threads WHERE thread_id = %s AND tenant_id = %s",
                         (thread.thread_id, current_tenant()))
        if tokens:
            self._forget_unused(tokens, memories)

    @staticmethod
    def _pii_tokens(thread_id: str) -> set[str]:
        try:
            with connect() as conn:
                rows = conn.execute(_THREAD_TEXT, {"t": thread_id}).fetchall()
        except Exception as e:
            log.warning("[threads] personal data of a deleted conversation kept: %s", type(e).__name__)
            return set()
        return {m.decode() for (b,) in rows if b for m in _TOKEN_BYTES.findall(bytes(b))}

    @staticmethod
    def _forget_unused(tokens: set[str], memories) -> None:
        tenant = current_tenant()
        try:
            with connect() as conn:
                used = {t for t in tokens if conn.execute(
                    _TOKEN_IN_USE, {"tenant": tenant, "s": t, "b": t.encode()}).fetchone()[0]}
            if memories is not None and tokens - used:
                remembered = "\n".join(memories())
                used |= {t for t in tokens if t in remembered}
            pii_vault.forget(tenant, tokens - used)
        except Exception as e:
            log.warning("[threads] personal data of a deleted conversation kept: %s", type(e).__name__)

    # ---------- long-term memory ----------
    def claim_summary(self, thread_id) -> tuple[list, datetime]:
        """The messages added since the last summary, marked as summarized now (so each
        part of a conversation is summarized at most once; [] if none), and when the
        conversation was last used."""
        with connect() as conn:
            thread = self._get(conn, thread_id, lock=True)
            head, n = thread.head
            if n <= thread.summarized_upto:
                return [], thread.updated_at
            conn.execute("UPDATE app_threads SET summarized_upto = %s WHERE thread_id = %s",
                         (n, thread.thread_id))
        return self._messages_at(thread.thread_id, head)[thread.summarized_upto:n], thread.updated_at

    def summarize(self, thread_id, summarizer) -> bool:
        """Summarize the new part of a conversation into long-term memory.
        summarizer(messages, session_id=..., said_at=...) gets the new messages as they
        are, tool calls included, which show what was saved during the conversation, and
        when the conversation was last used. False if nothing new."""
        new, last_used = self.claim_summary(thread_id)
        if not new:
            return False
        summarizer(new, session_id=str(thread_id), said_at=last_used)
        return True


def _summarize_traced(store: ThreadStore, thread_id, summarizer) -> None:
    """One conversation's summary, traced under its session and the tenant like its
    turns. Its tokens count against the tenant's day budget only: nobody waits for a
    summary, so it must not use up the minute budget the next question needs."""
    try:
        tenant = current_tenant()
        with trace_ids(user_id=tenant, session_id=thread_id), \
                limits.count_tokens(tenant, per_minute=False):
            store.summarize(thread_id, summarizer)
    except Exception as e:  # never break the UI over a summary
        print(f"[threads] summary of {thread_id} skipped: {type(e).__name__}: {e}")


def _in_background(work) -> threading.Thread:
    """A daemon thread with this context (the tenant) copied."""
    t = threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True)
    t.start()
    return t


def summarize_in_background(store: ThreadStore, thread_id, summarizer) -> threading.Thread:
    """Summarize what's new in a conversation without waiting for the model call
    (leaving it: new chat, opening another, signing out)."""
    return _in_background(lambda: _summarize_traced(store, thread_id, summarizer))


def summarize_left_behind(store: ThreadStore, summarizer,
                          idle_minutes: int = LEFT_IDLE_MINUTES,
                          limit: int = LEFT_MAX_PER_SIGN_IN) -> threading.Thread | None:
    """At sign-in: summarize, one after another in the background, the conversations
    this tenant left by closing the tab (store.left_unsummarized). None if there are none."""
    left = [t.thread_id for t in store.left_unsummarized(idle_minutes, limit)]
    if not left:
        return None
    return _in_background(lambda: [_summarize_traced(store, tid, summarizer) for tid in left])
