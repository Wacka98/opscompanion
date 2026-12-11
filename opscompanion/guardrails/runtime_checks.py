"""Runtime checks, log only: they add spans to the trace and change nothing the
model sees.

  tool_output_contract  one per data tool call: the result as the model sees it
                        (after any cut for length) against its contract in
                        tools/contracts.py. A broken contract is a code or data
                        bug, so the span is marked ERROR.
  numeric_grounding     one per final answer: numbers that appear in no tool
                        result, tool argument or the question (guardrails/
                        grounding.py). A review flag, so the span stays OK;
                        filter on grounding.ok == false.

Neither check ever raises into the agent.
"""
import json
import logging

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from opscompanion.guardrails.grounding import ungrounded_numbers
from opscompanion.tools.contracts import ROW_MODELS, check_output

tracer = trace.get_tracer("opscompanion.runtime_checks")
logger = logging.getLogger("opscompanion.guardrails")
MAX_LISTED = 10


def record_contract(tool_name: str, ref_id: str, text: str) -> list[str]:
    """Check one data tool result against its contract; [] for tools without one."""
    if tool_name not in ROW_MODELS:
        return []
    with tracer.start_as_current_span(
        "tool_output_contract",
        attributes={"openinference.span.kind": "GUARDRAIL",
                    "tool.name": tool_name, "tool.ref": ref_id},
    ) as span:
        try:
            problems = check_output(tool_name, text)
        except Exception as e:                     # a broken check must not break the turn
            problems = [f"check failed: {type(e).__name__}: {e}"]
        span.set_attribute("contract.ok", not problems)
        if problems:
            span.set_attribute("contract.violations", problems[:MAX_LISTED])
            span.set_status(Status(StatusCode.ERROR, f"{tool_name} broke its output contract"))
            logger.warning("[runtime_checks] %s (%s) broke its output contract: %s",
                           tool_name, ref_id, problems[:3])
        return problems


def record_grounding(answer: str, tool_refs: dict, question: str = "") -> list[str]:
    """Numbers in the final answer found in no tool result, tool argument or the question."""
    with tracer.start_as_current_span(
        "numeric_grounding",
        attributes={"openinference.span.kind": "EVALUATOR"},
    ) as span:
        try:
            sources = [question]
            for ref in (tool_refs or {}).values():
                sources.append(str(ref.get("content", "")))
                sources.append(json.dumps(ref.get("args", {}), default=str))
            checked, bad = ungrounded_numbers(answer, sources)
        except Exception as e:
            span.set_attribute("grounding.error", f"{type(e).__name__}: {e}")
            return []
        span.set_attribute("grounding.checked", checked)
        span.set_attribute("grounding.ok", not bad)
        if bad:
            span.set_attribute("grounding.ungrounded", bad[:MAX_LISTED])
            logger.info("[runtime_checks] numbers in the answer found in no tool result: %s",
                        bad[:MAX_LISTED])
        return bad
