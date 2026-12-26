"""User feedback on an answer: thumbs up or down, with an optional comment on a thumbs
down, sent to Phoenix as a `user_feedback` annotation on the answer's chat.turn span.

The vote is also kept with the turn (threads.ThreadStore.set_feedback), so a Phoenix
outage never loses it. Sending never raises.

An annotation is keyed by (name, span, identifier), so a changed vote replaces the
earlier one. Clearing a vote sends the label "withdrawn".
Phoenix: filter spans with `annotations['user_feedback'].label == 'down'`.
"""
import logging
import os
import re

import httpx

logger = logging.getLogger(__name__)

NAME = "user_feedback"
VOTES = ("up", "down", "withdrawn")
COMMENT_MAX = 500
TIMEOUT_S = 3.0


def phoenix_base_url() -> str:
    """PHOENIX_BASE_URL, or the collector endpoint with its gRPC port 4317 swapped for the
    HTTP port 6006 (docker compose: http://phoenix:4317 -> http://phoenix:6006)."""
    url = os.environ.get("PHOENIX_BASE_URL")
    if url:
        return url.rstrip("/")
    collector = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317").rstrip("/")
    return re.sub(r":4317$", ":6006", collector)


def auth_headers() -> dict:
    """The Bearer header Phoenix requires (PHOENIX_API_KEY); none when the key is unset."""
    key = os.environ.get("PHOENIX_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def clean_comment(comment: str | None) -> str:
    """One line, at most COMMENT_MAX characters, with phone numbers, emails and CPF
    masked (CNPJ kept): the comment is kept in Postgres and sent to Phoenix."""
    from opscompanion.guardrails.safety import mask_pii
    return mask_pii(" ".join((comment or "").split()))[:COMMENT_MAX]


def annotation(span_id: str, vote: str, comment: str = "") -> dict:
    """The Phoenix span annotation for one vote. A comment is kept on a thumbs down only."""
    if vote not in VOTES:
        raise ValueError(f"vote must be one of {VOTES}, not {vote!r}")
    result = {"label": vote}
    if vote != "withdrawn":
        result["score"] = 1.0 if vote == "up" else 0.0
    comment = clean_comment(comment)
    if vote == "down" and comment:
        result["explanation"] = comment
    return {"span_id": span_id, "name": NAME, "annotator_kind": "HUMAN", "result": result}


def send(span_id: str | None, vote: str, comment: str = "", *, client: httpx.Client | None = None) -> bool:
    """Post the vote to Phoenix. True if Phoenix accepted it; False (and a log line) if the
    answer has no span or Phoenix can't be reached. Never raises."""
    body = {"data": [annotation(span_id or "", vote, comment)]}  # a bad vote raises before this
    if not span_id:
        return False
    try:
        own = client is None
        client = client or httpx.Client(base_url=phoenix_base_url(), timeout=TIMEOUT_S)
        try:
            client.post("/v1/span_annotations", json=body, headers=auth_headers()).raise_for_status()
        finally:
            if own:
                client.close()
        return True
    except Exception as e:
        logger.warning("[feedback] not sent to Phoenix: %s: %s", type(e).__name__, e)
        return False
