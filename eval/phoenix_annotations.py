"""Attach evaluation scores to Phoenix spans as annotations, so Phoenix can
summarise and compare them across sweeps. Never raises: a Phoenix problem
must not break an eval run."""
import os

from dotenv import load_dotenv

load_dotenv()  # PHOENIX_API_KEY, which phoenix.client sends; never overrides what is already set
PHOENIX_URL = os.getenv("PHOENIX_BASE_URL", "http://localhost:6006")


def span_id_of(span) -> str:
    return format(span.get_span_context().span_id, "016x")


def log_annotations(rows: list[dict], annotator_kind: str) -> None:
    """rows: [{"span_id": ..., "name": ..., "score": float, "label": str | None}]"""
    if not rows:
        return
    try:
        from phoenix.client import Client
        anns = [{"name": r["name"], "span_id": r["span_id"], "annotator_kind": annotator_kind,
                 "result": {"score": float(r["score"]), **({"label": r["label"]} if r.get("label") else {})}}
                for r in rows]
        client = Client(base_url=PHOENIX_URL)
        for i in range(0, len(anns), 500):              # send in batches
            client.spans.log_span_annotations(span_annotations=anns[i:i + 500])
        print(f"[phoenix] logged {len(anns)} {annotator_kind} annotations")
    except Exception as e:
        print(f"[phoenix] annotation logging skipped: {e}")


def trace_id_of(span) -> str:
    return format(span.get_span_context().trace_id, "032x")


def log_trace_annotations(rows: list[dict], annotator_kind: str) -> None:
    """rows: [{"trace_id": ..., "name": ..., "score": float, "label": str | None}]. Never raises."""
    if not rows:
        return
    try:
        from phoenix.client import Client
        client = Client(base_url=PHOENIX_URL)
        anns = [{"name": r["name"], "trace_id": r["trace_id"], "annotator_kind": annotator_kind,
                 "result": {"score": float(r["score"]), **({"label": r["label"]} if r.get("label") else {})}}
                for r in rows]
        for i in range(0, len(anns), 500):
            client.traces.log_trace_annotations(trace_annotations=anns[i:i + 500])
        print(f"[phoenix] logged {len(anns)} {annotator_kind} trace annotations")
    except Exception as e:
        print(f"[phoenix] trace annotation logging skipped: {e}")
