"""Attach evaluation scores to Phoenix spans as annotations, so Phoenix can
summarise and compare them across sweeps. Never raises: a Phoenix problem
must not break an eval run."""
import os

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
