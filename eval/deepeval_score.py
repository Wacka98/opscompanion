# eval/deepeval_score.py
"""
Scores all eval turns using DeepEval's Faithfulness, ContextualRelevancy,
AnswerRelevancy, and ToolCorrectness metrics.

Judge model routing:
- If the GPU-hosted Ollama instance (OLLAMA_REMOTE_HOST:OLLAMA_REMOTE_PORT)
  is reachable, use it as the judge (DEEPEVAL_OLLAMA_JUDGE_MODEL) — no
  Groq TPM ceiling, no per-request rate limiting.
- Otherwise, fall back to Groq via LiteLLM (DEEPEVAL_JUDGE_MODEL).

ToolCorrectness needs an explicit `model=` too — it silently defaults to
OpenAIModel otherwise and fails without an OPENAI_API_KEY.

Each turn's scoring is wrapped in an OTel span (kind: EVALUATOR, same
convention as guardrails.py's verify_response) so these scores show up
in Phoenix alongside the agent's own execution traces — previously this
data only existed in flat JSONL files, invisible to the dashboard.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on sys.path

from opscompanion.observability import setup_tracing
setup_tracing()

from opscompanion.llm.backend_selector import resolve_backend
from deepeval.models import LiteLLMModel
from deepeval.metrics import (
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    AnswerRelevancyMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, ToolCall
from opentelemetry import trace
RESULTS_DIR = Path(__file__).resolve().parent / "results"
tracer = trace.get_tracer("opscompanion.deepeval_score")

# --- config, all from .env ---
OLLAMA_REMOTE_HOST = os.environ.get("OLLAMA_REMOTE_HOST", "")
OLLAMA_REMOTE_PORT = int(os.environ.get("OLLAMA_REMOTE_PORT", "11434"))
DEEPEVAL_OLLAMA_JUDGE_MODEL = os.environ.get("DEEPEVAL_OLLAMA_JUDGE_MODEL", "qwen3.8:27b")
DEEPEVAL_JUDGE_MODEL = os.environ.get("DEEPEVAL_JUDGE_MODEL", "groq/openai/gpt-oss-20b")
DEEPEVAL_JUDGE_TEMPERATURE = float(os.environ.get("DEEPEVAL_JUDGE_TEMPERATURE", "0"))
DEEPEVAL_METRIC_THRESHOLD = float(os.environ.get("DEEPEVAL_METRIC_THRESHOLD", "0.7"))

DEEPEVAL_INPUT_FILE = os.environ.get("DEEPEVAL_INPUT_FILE", "think_off_run.jsonl")
DEEPEVAL_CALL_PACING_SECONDS = float(os.environ.get("DEEPEVAL_CALL_PACING_SECONDS", "2"))

# --- judge model routing ---
deepeval_backend = resolve_backend(
    mode=os.environ.get("DEEPEVAL_BACKEND", "auto"),
    ollama_host=OLLAMA_REMOTE_HOST,
    ollama_port=OLLAMA_REMOTE_PORT,
    label="deepeval-judge",
)

if deepeval_backend == "ollama":
    from deepeval.models import OllamaModel
    judge_model = OllamaModel(
        model=DEEPEVAL_OLLAMA_JUDGE_MODEL,
        base_url=f"http://{OLLAMA_REMOTE_HOST}:{OLLAMA_REMOTE_PORT}",
        temperature=DEEPEVAL_JUDGE_TEMPERATURE,
    )
else:
    judge_model = LiteLLMModel(
        model=DEEPEVAL_JUDGE_MODEL,
        api_key=os.environ.get("GROQ_API_KEY"),
        temperature=DEEPEVAL_JUDGE_TEMPERATURE,
    )

faithfulness = FaithfulnessMetric(model=judge_model, threshold=DEEPEVAL_METRIC_THRESHOLD)
contextual_relevancy = ContextualRelevancyMetric(model=judge_model, threshold=DEEPEVAL_METRIC_THRESHOLD)
answer_relevancy = AnswerRelevancyMetric(model=judge_model, threshold=DEEPEVAL_METRIC_THRESHOLD)
tool_correctness = ToolCorrectnessMetric(threshold=DEEPEVAL_METRIC_THRESHOLD, model=judge_model)


def load_records(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def score_turn(question_content: str, final_answer: str, tool_refs: dict,
               called_tools: list, expected_tools: list,
               question_id: str = "unknown", turn_index: int = -1,
               shape: str = "unknown", thinking: bool = False) -> dict:
    retrieval_context = [str(ref["content"]) for ref in tool_refs.values()] or [""]

    test_case = LLMTestCase(
        input=question_content,
        actual_output=final_answer,
        retrieval_context=retrieval_context,
        tools_called=[ToolCall(name=name) for name in called_tools],
        expected_tools=[ToolCall(name=name) for name in expected_tools],
    )

    result = {}
    with tracer.start_as_current_span(
        f"deepeval_score:{question_id}:turn{turn_index}",
        attributes={
            "openinference.span.kind": "EVALUATOR",
            "eval.question_id": question_id,
            "eval.turn_index": turn_index,
            "eval.shape": shape,
            "eval.thinking": thinking,
            "eval.judge_backend": deepeval_backend,
        },
    ) as span:
        for name, metric in [
            ("faithfulness", faithfulness),
            ("contextual_relevancy", contextual_relevancy),
            ("answer_relevancy", answer_relevancy),
            ("tool_correctness", tool_correctness),
        ]:
            with tracer.start_as_current_span(
                f"metric:{name}",
                attributes={"openinference.span.kind": "EVALUATOR", "eval.metric_name": name},
            ) as metric_span:
                try:
                    metric.measure(test_case)
                    result[name] = metric.score
                    metric_span.set_attribute("eval.score", metric.score)
                    reason = getattr(metric, "reason", None)
                    if reason:
                        result[f"{name}_reason"] = reason
                        metric_span.set_attribute("eval.reason", reason)
                except Exception as e:
                    result[f"{name}_error"] = str(e)
                    metric_span.set_attribute("eval.error", str(e))
                    metric_span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
        span.set_attribute("eval.metrics_scored", ",".join(
            n for n in ["faithfulness", "contextual_relevancy", "answer_relevancy", "tool_correctness"]
            if n in result
        ))

    return result


def main():
    records = load_records(RESULTS_DIR / DEEPEVAL_INPUT_FILE)

    judge_label = DEEPEVAL_OLLAMA_JUDGE_MODEL if deepeval_backend == "ollama" else DEEPEVAL_JUDGE_MODEL
    print(f"Scoring {len(records)} question(s) from {DEEPEVAL_INPUT_FILE} "
          f"using judge model '{judge_label}' via {deepeval_backend} "
          f"(4 metrics: faithfulness, contextual_relevancy, answer_relevancy, tool_correctness)")

    out_path = RESULTS_DIR / f"deepeval_scores_{DEEPEVAL_INPUT_FILE}"
    scored = 0

    with open(out_path, "w") as out:
        for record in records:
            for i, turn in enumerate(record["turns"]):
                if "error" in turn or not turn.get("final_answer"):
                    continue

                print(f"  scoring {record['id']} turn {i}...")
                scores = score_turn(
                    turn["turn_content"], turn["final_answer"], turn.get("tool_refs", {}),
                    turn.get("called_tools", []), turn.get("expected_tool_calls", []),
                    question_id=record["id"], turn_index=i,
                    shape=record["shape"], thinking=record.get("thinking", False),
                )
                out.write(json.dumps({
                    "id": record["id"], "turn": i, "shape": record["shape"],
                    "thinking": record.get("thinking"), "judge_backend": deepeval_backend,
                    **scores,
                }) + "\n")
                scored += 1
                time.sleep(DEEPEVAL_CALL_PACING_SECONDS)

    print(f"\nScored {scored} turn(s). Written to {out_path}")


if __name__ == "__main__":
    main()