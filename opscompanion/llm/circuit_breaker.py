"""Circuit breaker for the Ollama model backend (MODEL_FALLBACK).

closed     calls go to Ollama. A failed call (timeout, connection error, Ollama
           5xx) counts; `failures` in a row, or one failure while the host is
           unreachable, opens the breaker.
open       calls go to Groq until `cooldown` seconds have passed.
half-open  the next caller checks Ollama once with `probe` (a cheap HTTP
           request). Success closes the breaker with one failure already
           counted, so a failing first real call opens it again; a failed check
           opens it for another cooldown. Callers that arrive during the check
           use Groq; nobody waits on it.

No LangChain and no network here: graph.py supplies the probe, and tests
supply a fake probe and clock.
"""
import threading
import time

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


def is_backend_failure(exc: BaseException) -> bool:
    """True for errors that say the backend is down or stuck, not that the
    request was wrong: timeouts, connection errors and HTTP 5xx."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    try:
        import httpx
        if isinstance(exc, httpx.TransportError):
            return True
    except ImportError:  # pragma: no cover - httpx comes with the ollama client
        pass
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status >= 500


class CircuitBreaker:
    def __init__(self, failures: int = 2, cooldown: float = 120.0, probe=None,
                 clock=time.monotonic, label: str = "ollama"):
        self.failures = max(1, int(failures))
        self.cooldown = float(cooldown)
        self.probe = probe or (lambda: True)
        self.clock = clock
        self.label = label
        self._lock = threading.Lock()
        self._state = CLOSED
        self._count = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        return self._state

    def _set(self, new: str, why: str) -> None:
        # caller holds the lock
        if new != self._state:
            print(f"[breaker] {self.label}: {self._state} -> {new} ({why})")
        self._state = new
        if new == OPEN:
            self._opened_at = self.clock()

    def allow_primary(self) -> bool:
        """True if this call should go to the primary backend (Ollama)."""
        with self._lock:
            if self._state == CLOSED:
                return True
            if self._state == HALF_OPEN:          # someone else is checking
                return False
            if self.clock() - self._opened_at < self.cooldown:
                return False
            self._set(HALF_OPEN, f"cooldown of {self.cooldown:g} s over; checking")
        try:
            ok = bool(self.probe())
        except Exception:
            ok = False
        with self._lock:
            if ok:
                self._count = self.failures - 1    # one more failure reopens it
                self._set(CLOSED, "check passed; trying the next call")
            else:
                self._set(OPEN, f"check failed; fallback for {self.cooldown:g} s")
        return ok

    def record_success(self) -> None:
        with self._lock:
            self._count = 0
            self._set(CLOSED, "call succeeded")

    def record_failure(self, host_down: bool = False) -> None:
        with self._lock:
            self._count += 1
            if self._state == OPEN:
                return
            if host_down:
                self._set(OPEN, f"host unreachable; fallback for {self.cooldown:g} s")
            elif self._count >= self.failures:
                self._set(OPEN, f"{self._count} failures in a row; fallback for {self.cooldown:g} s")
