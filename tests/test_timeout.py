"""A model call that hangs must not cost the app a thread for good: all model calls share the four
in graph._llm_executor. No GPU, no network: a local server that accepts a connection and never
answers stands in for a hung Ollama."""
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from groq import APITimeoutError

import opscompanion.graph as graph_module
from opscompanion.actions import action_agent
from opscompanion.graph import _invoke_with_hard_timeout


class _Slow:
    def invoke(self, messages):
        time.sleep(2)
        return "late"


class _Fast:
    def invoke(self, messages):
        return "ok"


def test_slow_call_times_out():
    with pytest.raises(TimeoutError):
        _invoke_with_hard_timeout(_Slow(), [], timeout=0.5)


def test_fast_call_returns_result():
    assert _invoke_with_hard_timeout(_Fast(), [], timeout=5) == "ok"


# ---------- every model client has a timeout of its own ----------
# Each model the app builds: how, and the setting that says how long its caller waits.
MODELS = {
    "agent": (lambda backend: graph_module.build_llm(backend=backend).bound,
              graph_module, "LLM_CALL_HARD_TIMEOUT"),
    "content filter": (graph_module._safeguard_llm, graph_module, "CONTENT_FILTER_TIMEOUT"),
    "session summary": (graph_module._summary_llm, graph_module, "OLLAMA_SUMMARY_TIMEOUT"),
    "draft order": (action_agent._draft_llm, action_agent, "TIMEOUT"),
}
every_model = pytest.mark.parametrize("name", MODELS)


@pytest.fixture(autouse=True)
def groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")      # lets ChatGroq build; nothing is sent


@every_model
def test_ollama_client_gives_up_when_its_caller_does(monkeypatch, name):
    build, module, setting = MODELS[name]
    monkeypatch.setattr(module, setting, 7)
    timeout = build("ollama")._client._client.timeout
    assert timeout.read == 7 and timeout.connect == 7


@every_model
def test_an_unreachable_ollama_is_given_up_after_ten_seconds(name):
    assert MODELS[name][0]("ollama")._client._client.timeout.connect == 10


@every_model
def test_groq_client_fits_all_its_tries_in_its_callers_wait(name):
    build, module, setting = MODELS[name]
    client = build("groq").client._client
    assert client.timeout and client.timeout * (client.max_retries + 1) <= getattr(module, setting)


def test_ollama_timeout_setting_can_only_shorten_the_wait(monkeypatch):
    read = lambda: MODELS["agent"][0]("ollama")._client._client.timeout.read
    monkeypatch.setattr(graph_module, "OLLAMA_TIMEOUT", 300)
    assert read() == graph_module.LLM_CALL_HARD_TIMEOUT
    monkeypatch.setattr(graph_module, "OLLAMA_TIMEOUT", 60)
    assert read() == 60


# ---------- a hung server ----------
@pytest.fixture
def hung_ollama(monkeypatch):
    """Ollama accepts connections and never answers; the app starts with four free threads."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(16)
    host, port = server.getsockname()
    monkeypatch.setattr(graph_module, "OLLAMA_REMOTE_HOST", host)
    monkeypatch.setattr(graph_module, "OLLAMA_REMOTE_PORT", port)
    monkeypatch.setattr(graph_module, "_llm_executor", ThreadPoolExecutor(max_workers=4))
    yield
    server.close()          # ends any call still waiting, so a failing test can't hang the run


@every_model
def test_four_hung_calls_leave_the_app_working(hung_ollama, monkeypatch, name):
    build, module, setting = MODELS[name]
    monkeypatch.setattr(module, setting, 0.5)
    with ThreadPoolExecutor(max_workers=4) as users:
        calls = [users.submit(_invoke_with_hard_timeout, build("ollama"), "hi", timeout=0.5)
                 for _ in range(4)]
        assert all(isinstance(c.exception(), TimeoutError) for c in calls)
    assert _invoke_with_hard_timeout(_Fast(), [], timeout=3) == "ok"


def test_a_call_nobody_waits_for_any_more_never_starts(monkeypatch):
    pool, release, started = ThreadPoolExecutor(max_workers=1), threading.Event(), []
    monkeypatch.setattr(graph_module, "_llm_executor", pool)
    pool.submit(release.wait, 5)                         # the only thread is busy

    class _Queued:
        def invoke(self, messages):
            started.append(1)

    with pytest.raises(TimeoutError):
        _invoke_with_hard_timeout(_Queued(), [], timeout=0.1)
    release.set()
    pool.shutdown(wait=True)
    assert started == []


@pytest.mark.parametrize("error", [
    httpx.ReadTimeout("silent"), httpx.ConnectTimeout("unreachable"),
    APITimeoutError(request=httpx.Request("POST", "http://groq.test"))], ids=lambda e: type(e).__name__)
def test_a_clients_own_timeout_is_the_same_error(error):
    """TimeoutError is what the screen has a plain message for, and what the fallback counts."""
    class _GivesUp:
        def invoke(self, messages):
            raise error

    with pytest.raises(TimeoutError):
        _invoke_with_hard_timeout(_GivesUp(), [], timeout=5)
