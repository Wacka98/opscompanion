"""Cost control in Redis: usage limits per account and sign-in rate limits.

Runs against a real Redis (REDIS_URL, default redis://localhost:6379/0); each test
uses its own key prefix and a fixed clock. Skipped without Redis, unless
REQUIRE_REDIS=1 (CI), where a missing server is a failure.
"""
import importlib
import os
import sys
import threading
import time
import types
import uuid
from typing import TypedDict

import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from opscompanion.usage import limits

APP_CONNECT = limits.connect  # the app's own client factory, before any test replaces it

URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
TENANT_A, TENANT_B = str(uuid.uuid4()), str(uuid.uuid4())
NOON = 20431 * 86400 + 12 * 3600 + 15  # 12:00:15 UTC on 9 Dec 2025


def _reachable() -> bool:
    try:
        return redis.Redis.from_url(URL, socket_connect_timeout=2).ping()
    except redis.RedisError:
        return False


if not _reachable():
    if os.getenv("REQUIRE_REDIS") == "1":
        raise RuntimeError("REQUIRE_REDIS=1 but Redis is not reachable at REDIS_URL")
    pytestmark = pytest.mark.skip(reason="needs Redis (REDIS_URL)")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Own key prefix, the shipped default limits, and cleanup afterwards."""
    if not _reachable():
        yield None
        return
    client = redis.Redis.from_url(URL, decode_responses=True)
    prefix = f"test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(limits, "PREFIX", prefix)
    monkeypatch.setattr(limits, "connect", lambda: client)
    for name, value in {"USAGE_QUESTIONS_PER_MINUTE": "1", "USAGE_QUESTIONS_PER_DAY": "15",
                        "USAGE_TOKENS_PER_MINUTE": "4000", "USAGE_TOKENS_PER_DAY": "30000",
                        "LOGIN_USER_MAX_FAILURES": "10", "LOGIN_USER_WINDOW_MINUTES": "60",
                        "LOGIN_IP_MAX_FAILURES": "20", "LOGIN_IP_WINDOW_MINUTES": "15"}.items():
        monkeypatch.setenv(name, value)
    yield client
    for key in client.scan_iter(f"{prefix}:*"):
        client.delete(key)


@pytest.fixture
def redis_down(monkeypatch):
    """A client pointed at a port where nothing listens."""
    dead = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.5, decode_responses=True,
                       retry=Retry(NoBackoff(), 0))
    monkeypatch.setattr(limits, "connect", lambda: dead)


# ---------- usage limits ----------
def test_one_question_per_minute(monkeypatch):
    assert limits.admit_question(TENANT_A, now=NOON).allowed
    refused = limits.admit_question(TENANT_A, now=NOON + 10)
    assert not refused.allowed and refused.retry_after == 35
    assert refused.message == ("You've reached the limit of 1 question per minute. "
                               "Try again in 35 s.")
    assert limits.admit_question(TENANT_A, now=NOON + 45).allowed  # next minute


def test_questions_per_day_reset_at_midnight_utc(monkeypatch):
    monkeypatch.setenv("USAGE_QUESTIONS_PER_MINUTE", "0")  # 0 = no limit
    monkeypatch.setenv("USAGE_QUESTIONS_PER_DAY", "3")
    for i in range(3):
        assert limits.admit_question(TENANT_A, now=NOON + i).allowed
    refused = limits.admit_question(TENANT_A, now=NOON + 3)
    assert not refused.allowed
    assert "today's 3 questions" in refused.message and "00:00 UTC" in refused.message
    assert refused.retry_after == 12 * 3600 - 15 - 3
    assert limits.admit_question(TENANT_A, now=NOON + 12 * 3600).allowed  # next day


def test_refused_questions_are_not_counted():
    limits.admit_question(TENANT_A, now=NOON)
    for _ in range(5):
        assert not limits.admit_question(TENANT_A, now=NOON + 1).allowed
    assert limits.usage(TENANT_A, now=NOON)["questions_day"] == 1


def test_token_budgets(monkeypatch):
    monkeypatch.setenv("USAGE_QUESTIONS_PER_MINUTE", "0")
    limits.add_tokens(TENANT_A, 3999, now=NOON)
    assert limits.admit_question(TENANT_A, now=NOON).allowed
    limits.add_tokens(TENANT_A, 1, now=NOON)
    refused = limits.admit_question(TENANT_A, now=NOON + 1)
    assert not refused.allowed and "4,000 model tokens" in refused.message
    assert limits.admit_question(TENANT_A, now=NOON + 60).allowed  # next minute

    for minute in range(2, 9):  # 7 more minutes at 4,000 tokens: 32,000 today
        limits.add_tokens(TENANT_A, 4000, now=NOON + 60 * minute)
    refused = limits.admit_question(TENANT_A, now=NOON + 600)
    assert not refused.allowed and "today's budget of 30,000 model tokens" in refused.message
    assert limits.usage(TENANT_A, now=NOON + 600)["tokens_day"] == 32000


def test_accounts_have_separate_budgets():
    assert limits.admit_question(TENANT_A, now=NOON).allowed
    assert not limits.admit_question(TENANT_A, now=NOON).allowed
    assert limits.admit_question(TENANT_B, now=NOON).allowed  # A's limit doesn't touch B
    limits.add_tokens(TENANT_A, 50_000, now=NOON)
    assert limits.usage(TENANT_B, now=NOON)["tokens_day"] == 0


def test_the_apps_client_gives_up_at_once_when_redis_is_down(monkeypatch):
    """No retries with backoff: a refused question or an allowed sign-in must not hang."""
    monkeypatch.setattr(limits, "_client", None)
    monkeypatch.setattr(limits, "connect", APP_CONNECT)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    start = time.monotonic()
    assert not limits.admit_question(TENANT_A).allowed
    assert limits.login_wait("203.0.113.9", "alice") == 0
    assert time.monotonic() - start < 1.0
    monkeypatch.setattr(limits, "_client", None)  # don't leave the dead client for later tests


def test_questions_fail_closed_without_redis(redis_down):
    refused = limits.admit_question(TENANT_A, now=NOON)
    assert not refused.allowed and refused.message == limits.PAUSED
    limits.add_tokens(TENANT_A, 100, now=NOON)  # logged, not raised


# ---------- token counting ----------
def _model(*totals):
    return GenericFakeChatModel(messages=iter(
        AIMessage(content="ok", usage_metadata={"input_tokens": t - 10, "output_tokens": 10,
                                                "total_tokens": t}) for t in totals))


def test_count_tokens_counts_model_calls_inside_the_block():
    model = _model(1200, 300, 7000)
    with limits.count_tokens(TENANT_A):
        model.invoke("q1")
        t = threading.Thread(target=__import__("contextvars").copy_context().run,
                             args=(model.invoke, "q2"))
        t.start(); t.join()  # a copied context counts too, as in the app's worker thread
    model.invoke("outside")  # not counted
    assert limits.usage(TENANT_A)["tokens_day"] == 1500


def test_count_tokens_reaches_model_calls_in_langgraph_nodes():
    from langgraph.graph import END, START, StateGraph

    class S(TypedDict):
        x: str

    model = _model(800, 900)

    def node(state):
        model.invoke(state["x"])
        return {"x": "done"}

    g = StateGraph(S)
    g.add_node("a", node); g.add_node("b", node)
    g.add_edge(START, "a"); g.add_edge("a", "b"); g.add_edge("b", END)
    with limits.count_tokens(TENANT_B):
        g.compile().invoke({"x": "q"})
    assert limits.usage(TENANT_B)["tokens_day"] == 1700
    assert limits.usage(TENANT_A)["tokens_day"] == 0


def test_background_summary_tokens_count_toward_the_day_only():
    """A summary nobody waits for must not use up the minute budget of the next question."""
    limits.add_tokens(TENANT_A, 5000, now=NOON, per_minute=False)
    assert limits.usage(TENANT_A, now=NOON) == {
        "questions_minute": 0, "questions_day": 0, "tokens_minute": 0, "tokens_day": 5000}
    assert limits.admit_question(TENANT_A, now=NOON).allowed  # 5,000 > the 4,000 per minute
    with limits.count_tokens(TENANT_B, per_minute=False):
        _model(1200).invoke("summary")
    assert limits.usage(TENANT_B)["tokens_minute"] == 0
    assert limits.usage(TENANT_B)["tokens_day"] == 1200


def test_summaries_left_or_left_behind_count_toward_the_day_only():
    from opscompanion.storage import threads
    from opscompanion.memory.memory_store import tenant_scope

    class _Store:
        def summarize(self, thread_id, summarizer):
            summarizer([], session_id=thread_id)

    with tenant_scope(TENANT_A):
        threads.summarize_in_background(_Store(), "t1", lambda m, session_id: _model(900).invoke("s")
                                        ).join(timeout=30)
    assert limits.usage(TENANT_A)["tokens_minute"] == 0
    assert limits.usage(TENANT_A)["tokens_day"] == 900


def test_no_tenant_counts_nothing():
    with limits.count_tokens(None):
        _model(500).invoke("q")
    assert limits.usage(TENANT_A)["tokens_day"] == 0


# ---------- the app: admission before any model call, tokens counted per turn ----------
class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


@pytest.fixture
def jobs(monkeypatch):
    """ui.jobs with a stub agent module and a plain dict as session state."""
    monkeypatch.setitem(sys.modules, "agent", types.SimpleNamespace(RECURSION_LIMIT=15))
    monkeypatch.delitem(sys.modules, "ui.jobs", raising=False)
    monkeypatch.delitem(sys.modules, "ui.edit", raising=False)
    mod = importlib.import_module("ui.jobs")
    edit = importlib.import_module("ui.edit")
    state = _State(tenant_id=TENANT_A, thread_id=None, turns=[], job=None, editing=None)
    monkeypatch.setattr(mod, "ss", state)
    monkeypatch.setattr(edit, "ss", state)
    mod.edit = edit
    return mod


def test_a_refused_question_never_starts_a_run(jobs, monkeypatch):
    limits.admit_question(TENANT_A)  # this minute's one question is used
    monkeypatch.setattr(jobs, "store", lambda: pytest.fail("no conversation may be created"))
    jobs.start_job("Stock risk for brinquedos?", False)
    assert jobs.ss["job"] is None and jobs.ss["thread_id"] is None
    user, answer = jobs.ss["turns"]
    assert user["content"] == "Stock risk for brinquedos?"
    assert answer["error"].startswith("You've reached the limit of 1 question per minute.")


def test_a_refused_edit_leaves_the_conversation_alone(jobs, monkeypatch):
    jobs.ss.update(thread_id="t1", editing=0, edit_text_0="Edited question?", turns=[
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "A.", "checkpoint_id": "c1"}])
    limits.admit_question(TENANT_A)
    monkeypatch.setattr(jobs.edit, "store", lambda: pytest.fail("nothing may be truncated"))
    jobs.edit.confirm_edit(0)
    assert jobs.ss["thread_id"] == "t1" and jobs.ss["job"] is None
    assert [t["content"] for t in jobs.ss["turns"][:2]] == ["Q?", "A."]
    assert jobs.ss["turns"][3]["error"]  # the refusal is shown after the conversation


def test_the_worker_counts_the_turns_tokens_for_its_tenant(jobs):
    import queue

    class Graph:
        def stream(self, state_input, config, stream_mode):
            _model(2100).invoke("q")  # a model call inside the run
            yield ("values", {"messages": []})

    q = queue.Queue()
    jobs._worker(q, threading.Event(), Graph(), {}, {"configurable": {
        "tenant_id": TENANT_B, "thread_id": str(uuid.uuid4())}}, 0)
    assert q.get_nowait() == ("span", None)  # tracing is off in tests: no span id
    assert q.get_nowait()[0] == "done"
    assert limits.usage(TENANT_B)["tokens_day"] == 2100


# ---------- sign-in rate limits ----------
def test_failures_per_user_id_apply_to_made_up_ids_too(monkeypatch):
    monkeypatch.setenv("LOGIN_USER_MAX_FAILURES", "3")
    for user_id in ("alice", "no-such-user"):
        assert [limits.login_failed(None, user_id) > 0 for _ in range(3)] == [False, False, True]
        assert 0 < limits.login_wait(None, user_id) <= 3600
    assert limits.login_wait(None, "bob") == 0


def test_user_id_is_normalized(monkeypatch):
    monkeypatch.setenv("LOGIN_USER_MAX_FAILURES", "2")
    limits.login_failed(None, "Alice ")
    limits.login_failed(None, "alice")
    assert limits.login_wait(None, "ALICE") > 0


def test_failures_per_ip_across_user_ids(monkeypatch):
    monkeypatch.setenv("LOGIN_IP_MAX_FAILURES", "3")
    for user_id in ("u1", "u2", "u3"):
        limits.login_failed("203.0.113.9", user_id)
    assert 0 < limits.login_wait("203.0.113.9", "anyone-else") <= 900
    assert limits.login_wait("198.51.100.7", "anyone-else") == 0  # another client
    assert limits.login_wait(None, "anyone-else") == 0             # localhost: no IP limit


def test_success_clears_the_user_ids_failures_but_not_the_ips(monkeypatch):
    monkeypatch.setenv("LOGIN_USER_MAX_FAILURES", "2")
    monkeypatch.setenv("LOGIN_IP_MAX_FAILURES", "2")
    limits.login_failed("203.0.113.9", "alice")
    limits.login_succeeded("alice")
    limits.login_failed("203.0.113.9", "alice")
    assert limits.login_wait(None, "alice") == 0          # one failure since the success
    assert limits.login_wait("203.0.113.9", "zed") > 0    # the IP still has two


def test_sign_in_fails_open_without_redis(redis_down):
    assert limits.login_wait("203.0.113.9", "alice") == 0
    assert limits.login_failed("203.0.113.9", "alice") == 0
    limits.login_succeeded("alice")


def test_sign_in_form_waits_after_too_many_failures(monkeypatch):
    """The real sign-in form: after the Redis limit is reached the password isn't even
    checked, and the same countdown as the Postgres lockout is shown."""
    from streamlit.testing.v1 import AppTest
    from opscompanion.actions import drafts
    from opscompanion.auth import accounts

    monkeypatch.setenv("LOGIN_USER_MAX_FAILURES", "2")
    calls = []

    def fake_sign_in(user_id, password):
        calls.append(user_id)
        return accounts.SignIn(None, 0)

    monkeypatch.setattr(accounts, "sign_in", fake_sign_in)
    monkeypatch.setattr(drafts, "ensure_schema", lambda: None)   # what the sign-in page calls
    monkeypatch.setattr(accounts, "has_accounts", lambda: True)

    def page():
        from ui.login import render_login
        render_login()

    # Generous timeout: the first runs import the UI and can take a few seconds on a slow machine.
    at = AppTest.from_function(page, default_timeout=30).run()
    for _ in range(3):
        at.text_input[0].input("mallory")
        at.text_input[1].input("wrong-password")
        at.button[0].click().run()
    assert calls == ["mallory", "mallory"]  # the third attempt never reached the password check
    assert any("Too many failed sign-in attempts" in e.value for e in at.error)


def test_the_leave_summary_counts_for_its_tenant():
    from opscompanion.storage import threads
    from opscompanion.memory.memory_store import tenant_scope

    class Store:  # stands in for ThreadStore: summarize makes one model call
        def summarize(self, thread_id, summarizer):
            summarizer()

    with tenant_scope(TENANT_A):
        threads.summarize_in_background(Store(), "t1", lambda: _model(450).invoke("s")).join(30)
    assert limits.usage(TENANT_A)["tokens_day"] == 450
