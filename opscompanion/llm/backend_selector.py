"""
Shared backend-selection logic: prefer a remote GPU-hosted Ollama
instance when reachable, fall back to Groq otherwise. Used by both
graph.py (the agent) and eval/deepeval_score.py (the judge), so the
connectivity check and its logging only need to exist in one place.
"""
import socket


def is_host_reachable(host: str, port: int, timeout: float = 2.0) -> bool:
    """Cheap TCP connect check — no Ollama-specific handshake, just
    confirms something is listening on the port before we commit to
    routing traffic there."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_backend(mode: str, ollama_host: str, ollama_port: int, label: str = "backend") -> str:
    """
    mode: "groq" | "ollama" | "auto"
      - "groq"/"ollama": explicit, no probing, honored as-is
      - "auto": probe ollama_host:ollama_port, use ollama if reachable, else groq
    label: just for clearer log output when multiple things call this
    (e.g. the agent vs. the DeepEval judge) so it's obvious which
    decision is being logged.
    """
    mode = mode.lower()
    if mode in ("groq", "ollama"):
        print(f"[{label}] backend explicitly set to '{mode}' — skipping auto-detect")
        return mode

    if mode != "auto":
        print(f"[{label}] unrecognized mode '{mode}', defaulting to 'groq'")
        return "groq"

    if not ollama_host:
        print(f"[{label}] no OLLAMA_REMOTE_HOST set → using 'groq'")
        return "groq"

    reachable = is_host_reachable(ollama_host, ollama_port)
    chosen = "ollama" if reachable else "groq"
    print(f"[{label}] auto-detect: {ollama_host}:{ollama_port} "
          f"{'reachable' if reachable else 'unreachable'} → using '{chosen}'")
    return chosen