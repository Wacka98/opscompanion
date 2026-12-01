# Phase 5 Eval — Guardrail Firing Rate

| Shape | Mode | Clean turns | Error turns | Invalid citations | Orphaned results | False save claims |
|---|---|---|---|---|---|---|
| compound_multi_tool | think_off | 10 | 0 | 0 (0%) | 1 (10%) | 0 (0%) |
| compound_multi_tool | think_on | 10 | 0 | 0 (0%) | 3 (30%) | 0 (0%) |
| irrelevant_memory_followup | think_off | 21 | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| irrelevant_memory_followup | think_on | 21 | 0 | 0 (0%) | 1 (5%) | 0 (0%) |
| single_tool | think_off | 11 | 0 | 0 (0%) | 1 (9%) | 0 (0%) |
| single_tool | think_on | 10 | 1 | 0 (0%) | 3 (30%) | 0 (0%) |

## ⚠️ Incomplete data

- **single_tool / think_on**: 1 error turn(s) across questions ['q05'] — excluded from rates above, NOT zero-firing, just missing data.
## Tool Trajectory Score (threshold = 0.8)

| Shape | Mode | Scored turns | Exact avg | Exact pass? | Subset avg | Subset pass? |
|---|---|---|---|---|---|---|
| compound_multi_tool | think_off | 10 | 0.1 | ❌ | 0.933 | ✅ |
| compound_multi_tool | think_on | 10 | 0.1 | ❌ | 0.967 | ✅ |
| irrelevant_memory_followup | think_off | 21 | 0.857 | ✅ | 0.929 | ✅ |
| irrelevant_memory_followup | think_on | 21 | 0.905 | ✅ | 1.0 | ✅ |
| single_tool | think_off | 11 | 0.182 | ❌ | 1.0 | ✅ |
| single_tool | think_on | 10 | 0.2 | ❌ | 1.0 | ✅ |

*Exact = ADK-style strict trajectory match (order + no extras). Subset = lenient, order-agnostic, tolerates optional extra calls like a proactive `search_memory` check.*
## DeepEval Semantic Scores (LLM-judged)

| Shape | Mode | Faithfulness | Contextual Relevancy | Answer Relevancy | Tool Correctness |
|---|---|---|---|---|---|
| compound_multi_tool | think_off | 0.824 (n=9) | 0.597 (n=10) | 0.961 (n=8) | 0.783 (n=10) |
| compound_multi_tool | think_on | 1.0 (n=7) | 0.673 (n=8) | 0.962 (n=7) | 0.812 (n=8) |
| irrelevant_memory_followup | think_off | 0.948 (n=20) | 0.777 (n=21) | 0.97 (n=21) | 0.929 (n=21) |
| irrelevant_memory_followup | think_on | 1.0 (n=20) | 0.845 (n=21) | 0.973 (n=20) | 1.0 (n=21) |
| single_tool | think_off | 0.993 (n=11) | 0.712 (n=11) | 0.986 (n=9) | 1.0 (n=11) |
| single_tool | think_on | 1.0 (n=9) | 0.648 (n=10) | 0.984 (n=9) | 1.0 (n=10) |

*Computed independently from `eval/deepeval_score.py` output — deliberately kept as a separate table, not blended into the deterministic guardrail/trajectory scores above.*