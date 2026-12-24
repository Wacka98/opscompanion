"""Ollama -> Groq circuit breaker (MODEL_FALLBACK). No GPU, no network:
a fake clock, a fake probe and fake models."""
import threading
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

import opscompanion.graph as graph_module
from opscompanion.llm.circuit_breaker import (
    CLOSED, HALF_OPEN, OPEN, CircuitBreaker, is_backend_failure)
from opscompanion.settings import SWITCHES

ROOT = Path(__file__).resolve().parents[1]


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ---------- the breaker on its own ----------
def test_opens_after_two_failures_in_a_row():
    b = CircuitBreaker(failures=2, cooldown=120, clock=_Clock())
    b.record_failure()
    assert b.state == CLOSED and b.allow_primary()
    b.record_failure()
    assert b.state == OPEN and not b.allow_primary()


def test_a_success_resets_the_count():
    b = CircuitBreaker(failures=2, cooldown=120, clock=_Clock())
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state == CLOSED


def test_host_down_opens_at_once():
    b = CircuitBreaker(failures=2, cooldown=120, clock=_Clock())
    b.record_failure(host_down=True)
    assert b.state == OPEN


def test_half_open_check_passes_then_one_failure_reopens():
    clock, probes = _Clock(), []
    b = CircuitBreaker(failures=2, cooldown=120, clock=clock, probe=lambda: probes.append(1) or True)
    b.record_failure(); b.record_failure()
    clock.t += 119
    assert not b.allow_primary() and probes == []      # still cooling down, no check
    clock.t += 1
    assert b.allow_primary() and probes == [1] and b.state == CLOSED
    b.record_failure()                                  # first real call fails
    assert b.state == OPEN


def test_half_open_check_fails_and_cooldown_restarts():
    clock = _Clock()
    b = CircuitBreaker(failures=2, cooldown=120, clock=clock, probe=lambda: False)
    b.record_failure(host_down=True)
    clock.t += 120
    assert not b.allow_primary() and b.state == OPEN
    clock.t += 60
    assert not b.allow_primary()                        # new cooldown from the failed check


def test_probe_that_raises_counts_as_failed():
    clock = _Clock()

    def boom():
        raise RuntimeError("probe blew up")

    b = CircuitBreaker(failures=1, cooldown=10, clock=clock, probe=boom)
    b.record_failure()
    clock.t += 10
    assert not b.allow_primary() and b.state == OPEN


def test_callers_during_the_check_use_the_fallback():
    clock, started, release = _Clock(), threading.Event(), threading.Event()

    def slow_probe():
        started.set()
        release.wait(5)
        return True

    b = CircuitBreaker(failures=1, cooldown=10, clock=clock, probe=slow_probe)
    b.record_failure()
    clock.t += 10
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("first", b.allow_primary()))
    t.start()
    assert started.wait(5)
    assert b.state == HALF_OPEN and b.allow_primary() is False
    release.set(); t.join(5)
    assert result["first"] is True and b.state == CLOSED


@pytest.mark.parametrize("exc, counted", [
    (TimeoutError("hard timeout"), True),
    (ConnectionError("Failed to connect to Ollama"), True),
    (httpx.ConnectError("refused"), True),
    (httpx.ReadTimeout("slow"), True),
    (type("E", (Exception,), {"status_code": 503})(), True),
    (type("E", (Exception,), {"status_code": 400})(), False),
    (ValueError("bad tool args"), False),
])
def test_which_errors_count(exc, counted):
    assert is_backend_failure(exc) is counted


# ---------- wired into graph.py ----------
class _Model:
    def __init__(self, name, log, fail=None):
        self.name, self.log, self.fail = name, log, fail

    def invoke(self, messages):
        self.log.append(self.name)
        if self.fail:
            raise self.fail
        return AIMessage(content=f"answer from {self.name}")


class _NoLimits:
    def maybe_reset_window(self): pass
    def wait_if_over_budget(self, n): pass
    def record_usage(self, r): pass
    def failover(self): return False


@pytest.fixture
def fallback(monkeypatch):
    """Startup chose Ollama in auto mode, a Groq key is set, MODEL_FALLBACK=1."""
    clock = _Clock()
    state = {"ollama_fail": None, "host_up": True, "probe": True, "log": []}
    monkeypatch.setattr(graph_module, "BACKEND", "ollama")
    monkeypatch.setattr(graph_module, "BACKEND_MODE", "auto")
    monkeypatch.setattr(graph_module, "GROQ_API_KEY_1", "test-key")
    monkeypatch.setenv("MODEL_FALLBACK", "1")
    monkeypatch.setattr(graph_module, "_rate_limiter", _NoLimits())
    monkeypatch.setattr(graph_module, "is_host_reachable", lambda h, p: state["host_up"])
    monkeypatch.setattr(graph_module, "_breaker", CircuitBreaker(
        failures=2, cooldown=120, clock=clock, probe=lambda: state["probe"]))
    state["clock"] = clock

    def make_llm(backend):
        return _Model(backend, state["log"], state["ollama_fail"] if backend == "ollama" else None)

    state["make_llm"] = make_llm
    return state


def _ask(state):
    return graph_module._model_call(state["make_llm"], [HumanMessage("hi")]).content


def test_ollama_timeout_is_rerun_on_groq(fallback):
    fallback["ollama_fail"] = TimeoutError("LLM call exceeded hard timeout of 180s")
    assert _ask(fallback) == "answer from groq"
    assert fallback["log"] == ["ollama", "groq"]
    assert graph_module._breaker.state == CLOSED         # one failure, host still up


def test_two_failures_open_and_skip_ollama(fallback):
    fallback["ollama_fail"] = TimeoutError("hung")
    _ask(fallback); _ask(fallback)
    assert graph_module._breaker.state == OPEN
    fallback["log"].clear()
    assert _ask(fallback) == "answer from groq"
    assert fallback["log"] == ["groq"]                    # no 180 s wait on Ollama


def test_host_down_opens_after_one_failure(fallback):
    fallback["ollama_fail"] = ConnectionError("Failed to connect to Ollama")
    fallback["host_up"] = False
    _ask(fallback)
    assert graph_module._breaker.state == OPEN


def test_back_to_ollama_after_cooldown(fallback):
    fallback["ollama_fail"] = ConnectionError("down")
    fallback["host_up"] = False
    _ask(fallback)
    fallback["ollama_fail"], fallback["host_up"] = None, True
    fallback["clock"].t += 120
    fallback["log"].clear()
    assert _ask(fallback) == "answer from ollama"
    assert fallback["log"] == ["ollama"] and graph_module._breaker.state == CLOSED


def test_request_errors_are_not_fallen_back(fallback):
    fallback["ollama_fail"] = ValueError("bad request")
    with pytest.raises(ValueError):
        _ask(fallback)
    assert fallback["log"] == ["ollama"] and graph_module._breaker.state == CLOSED


@pytest.mark.parametrize("change", ["switch_off", "explicit_ollama", "no_groq_key"])
def test_no_fallback_outside_auto_with_groq(fallback, monkeypatch, change):
    if change == "switch_off":
        monkeypatch.setenv("MODEL_FALLBACK", "0")
    elif change == "explicit_ollama":
        monkeypatch.setattr(graph_module, "BACKEND_MODE", "ollama")
    else:
        monkeypatch.setattr(graph_module, "GROQ_API_KEY_1", None)
    fallback["ollama_fail"] = TimeoutError("hung")
    with pytest.raises(TimeoutError):
        _ask(fallback)
    assert fallback["log"] == ["ollama"]


def test_agent_node_answers_from_groq_when_ollama_times_out(fallback, monkeypatch):
    fallback["ollama_fail"] = TimeoutError("hung")
    monkeypatch.setattr(graph_module, "MEMORY_FIRST", False)
    monkeypatch.setattr(graph_module, "GUARDRAIL_REPAIR", False)
    monkeypatch.setattr(graph_module, "_retrieve_and_format_memories", lambda q: None)
    monkeypatch.setattr(graph_module, "build_llm",
                        lambda thinking=False, backend=None: fallback["make_llm"](backend))
    out = graph_module.agent_node({"messages": [HumanMessage("Which seller is best?")], "thinking": False})
    assert out["messages"][0].content == "answer from groq"
    assert fallback["log"] == ["ollama", "groq"]


def test_session_summary_falls_back_too(fallback, monkeypatch):
    saved = []

    class _Store:
        def save_fact(self, text, **kw):
            saved.append(text)
            return True, []

    class _Picks(_Model):
        def invoke(self, messages):
            super().invoke(messages)
            return AIMessage(content="1")   # the first sentence

    fallback["ollama_fail"] = TimeoutError("hung")
    monkeypatch.setattr(graph_module, "_memory_store", _Store())
    monkeypatch.setattr(graph_module, "_summary_llm", lambda backend: _Picks(
        backend, fallback["log"], fallback["ollama_fail"] if backend == "ollama" else None))
    graph_module.close_session([HumanMessage("Set the Q3 reorder budget to 40 units")])
    assert saved == ["Set the Q3 reorder budget to 40 units"] and fallback["log"] == ["ollama", "groq"]


def test_switch_is_on_by_default_and_evals_turn_it_off():
    assert SWITCHES["MODEL_FALLBACK"] is True
    for script in ("eval/run_eval.py", "eval/run_eval_v2.py"):
        assert 'os.environ["MODEL_FALLBACK"] = "0"' in (ROOT / script).read_text(encoding="utf-8")
