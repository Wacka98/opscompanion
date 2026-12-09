"""eval/phoenix_experiments.py with a fake Phoenix client (no server, no [eval] install)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import phoenix_experiments as px  # noqa: E402

QUESTIONS = [
    {"id": "q01", "shape": "single_tool",
     "turns": [{"content": "Stock risk for cama_mesa_banho?",
                "expected_tool_calls": ["search_memory", "check_stock_risk"]}]},
    {"id": "q02", "shape": "multi_turn",
     "turns": [{"content": "Remember beleza_saude.", "expected_tool_calls": ["save_memory"]},
               {"content": "And its risk?", "expected_tool_calls": ["check_stock_risk"]}]},
]
GROUND_TRUTH = {"q01:0": ["99a4"], "q02:0": [], "q02:1": []}


def _turn(ok=True, adherence=None, precision=1.0, recall=1.0, error=None):
    t = {"final_answer": "answer", "called_tools": ["check_stock_risk"], "completed": ok,
         "trace_id": "abc123", "metrics": {
             "tool_selection": {"precision": precision, "recall": recall},
             "adherence": adherence or {"memory_first": True, "no_inventory": True,
                                        "ids_grounded": None}}}
    if error:
        t["error"] = error
    return t


def _rows():
    rows = []
    for thinking in (False, True):
        for run in range(2):
            rows.append({"id": "q01", "shape": "single_tool", "thinking": thinking, "run": run,
                         "completed": True, "turns": [_turn()]})
            bad = thinking and run == 1
            rows.append({"id": "q02", "shape": "multi_turn", "thinking": thinking, "run": run,
                         "completed": not bad,
                         "turns": [_turn(), _turn(ok=not bad, precision=0.5,
                                                  adherence={"no_inventory": not bad},
                                                  error="timeout" if bad else None)]})
    return rows


@pytest.fixture
def results_dir(tmp_path):
    stem = "v2_ollama_20261209_101500_demo"
    (tmp_path / f"{stem}.jsonl").write_text("\n".join(json.dumps(r) for r in _rows()) + "\n")
    (tmp_path / f"{stem}.questions.json").write_text(json.dumps(QUESTIONS))
    (tmp_path / f"{stem}.ground_truth.json").write_text(json.dumps(GROUND_TRUTH))
    (tmp_path / f"{stem}.config.json").write_text(json.dumps(
        {"switches": {"TOOL_RESULT_FIT": True}, "lineage": {"git_commit": "b522c49"}}))
    judge = [{"id": "q02", "thinking": False, "run": 0, "turn": t, "faithfulness": f,
              "answer_relevancy": 1.0, "contextual_relevancy": None}
             for t, f in ((1, 0.5), (0, 1.0))]
    (tmp_path / f"deepeval_scores_{stem}.jsonl").write_text(
        "\n".join(json.dumps(j) for j in judge) + "\n")
    return tmp_path


class FakeClient:
    """Records calls; mirrors the arize-phoenix-client 3.8.0 return shapes used."""

    def __init__(self):
        self.datasets_store, self.experiments_store = {}, []
        self.runs, self.evals = [], []
        self.datasets = SimpleNamespace(list=self._ds_list, get_dataset=self._ds_get,
                                        create_dataset=self._ds_create)
        self.experiments = SimpleNamespace(
            list=self._exp_list, create=self._exp_create, log_run=self._log_run,
            log_evaluation=self._log_eval,
            get_experiment_url=lambda d, e: f"http://px/{d}/{e}",
            get_dataset_experiments_url=lambda d: f"http://px/{d}")

    def _ds_list(self):
        return [{"name": n} for n in self.datasets_store]

    def _ds_get(self, dataset):
        return self.datasets_store[dataset]

    def _ds_create(self, name, examples, dataset_description=None):
        ex = [{**e, "id": f"ex{i}"} for i, e in enumerate(examples)]
        ds = SimpleNamespace(id="ds1", name=name, version_id="v1", examples=ex)
        self.datasets_store[name] = ds
        return ds

    def _exp_list(self, dataset_id):
        return [e for e in self.experiments_store if e["dataset_id"] == dataset_id]

    def _exp_create(self, dataset_id, dataset_version_id, experiment_name,
                    experiment_description, experiment_metadata, repetitions):
        e = {"id": f"exp{len(self.experiments_store)}", "dataset_id": dataset_id,
             "name": experiment_name, "metadata": experiment_metadata,
             "repetitions": repetitions, "successful_run_count": 0, "failed_run_count": 0}
        self.experiments_store.append(e)
        return e

    def _log_run(self, **kw):
        run = {**kw, "id": f"run{len(self.runs)}"}
        self.runs.append(run)
        e = next(x for x in self.experiments_store if x["id"] == kw["experiment_id"])
        e["failed_run_count" if kw.get("error") else "successful_run_count"] += 1
        return run

    def _log_eval(self, **kw):
        self.evals.append(kw)
        return {"id": f"ev{len(self.evals)}"}


def _sweep(results_dir):
    return px.load_sweep(px.find_sweep("demo", results_dir))


def test_find_and_label(results_dir):
    p = px.find_sweep("demo", results_dir)
    assert px.sweep_label(p) == "demo"
    assert px.sweep_time(p).strftime("%Y%m%d %H%M%S") == "20261209 101500"
    with pytest.raises(FileNotFoundError):
        px.find_sweep("nope", results_dir)


def test_build_examples():
    ex = px.build_examples(QUESTIONS, GROUND_TRUTH)
    assert len(ex) == 2
    assert ex[1]["input"] == {"turns": ["Remember beleza_saude.", "And its risk?"]}
    assert ex[1]["output"]["expected_tool_calls"] == [["save_memory"], ["check_stock_risk"]]
    assert ex[0]["output"]["must_contain"] == [["99a4"]]
    assert ex[0]["metadata"] == {"id": "q01", "shape": "single_tool"}


def test_match_examples_accepts_subset_rejects_changed():
    ds = [{**e, "id": f"ex{i}"} for i, e in enumerate(px.build_examples(QUESTIONS, GROUND_TRUTH))]
    assert px.match_examples(px.build_examples(QUESTIONS[1:], GROUND_TRUTH), ds) == {"q02": "ex1"}
    changed = [dict(QUESTIONS[0], turns=[{"content": "other", "expected_tool_calls": []}])]
    assert px.match_examples(px.build_examples(changed, GROUND_TRUTH), ds) is None


def test_run_evaluations_mapping(results_dir):
    sweep = _sweep(results_dir)
    judges = px.judge_index(sweep["judge"])
    ok = next(r for r in sweep["rows"] if r["id"] == "q02" and not r["thinking"] and r["run"] == 0)
    evs = {e["name"]: e for e in px.run_evaluations(ok, judges[("q02", False, 0)])}
    assert evs["completed"]["score"] == 1.0 and evs["completed"]["label"] == "pass"
    assert evs["tool_precision"]["score"] == 0.75
    assert evs["tool_precision"]["explanation"] == "t0 1.00, t1 0.50"
    assert evs["faithfulness"]["score"] == 0.75 and evs["faithfulness"]["annotator_kind"] == "LLM"
    assert evs["faithfulness"]["explanation"] == "t0 1.00, t1 0.50"   # sorted by turn
    assert "contextual_relevancy" not in evs                          # judge gave no score

    bad = next(r for r in sweep["rows"] if r["id"] == "q02" and r["thinking"] and r["run"] == 1)
    evs = {e["name"]: e for e in px.run_evaluations(bad, [])}
    assert evs["completed"]["score"] == 0.0 and evs["completed"]["explanation"] == "failed turns: 1"
    assert evs["adherence"]["score"] == 0.5 and evs["adherence"]["explanation"] == "t1: no_inventory"
    assert "faithfulness" not in evs
    assert px.run_error(bad) == "turn 1: timeout"
    assert px.run_trace_id(bad) == "abc123"


def test_publish_and_skip_if_exists(results_dir):
    client, sweep, log = FakeClient(), _sweep(results_dir), []
    ds, created = px.get_or_create_dataset(
        client, px.build_examples(sweep["questions"], sweep["ground_truth"]))
    assert created and len(ds.examples) == 2

    names = px.publish_sweep(client, sweep, ds, log=log.append)
    assert names == ["demo · thinking off", "demo · thinking on"]
    assert len(client.runs) == 8
    exp_on = client.experiments_store[1]
    assert exp_on["repetitions"] == 2
    assert exp_on["metadata"]["pass_at_1"] == 0.75          # q01 1.0, q02 0.5
    assert exp_on["metadata"]["switches"] == {"TOOL_RESULT_FIT": True}
    assert exp_on["metadata"]["git_commit"] == "b522c49"
    run = next(r for r in client.runs if r["error"])
    assert run["repetition_number"] == 2 and run["dataset_example_id"] == "ex1"
    assert run["output"]["turns"][1]["called_tools"] == ["check_stock_risk"]
    assert sum(e["name"] == "faithfulness" for e in client.evals) == 1   # judge on one run only

    ds2, created2 = px.get_or_create_dataset(client, [])
    assert not created2 and ds2 is ds
    log.clear()
    assert px.publish_sweep(client, sweep, ds, log=log.append) == []
    assert len(client.runs) == 8
    assert all("skipped: already on the dataset" in line and "incomplete" not in line
               for line in log)


def test_skip_different_question_set(results_dir):
    client, sweep = FakeClient(), _sweep(results_dir)
    other = [dict(q, turns=[{"content": "changed", "expected_tool_calls": []}]) for q in QUESTIONS]
    ds, _ = px.get_or_create_dataset(client, px.build_examples(other, {}))
    log = []
    assert px.publish_sweep(client, sweep, ds, log=log.append) == []
    assert client.runs == [] and "differ" in log[0]


def test_incomplete_experiment_is_flagged(results_dir):
    client, sweep = FakeClient(), _sweep(results_dir)
    ds, _ = px.get_or_create_dataset(
        client, px.build_examples(sweep["questions"], sweep["ground_truth"]))
    client.experiments_store.append({"id": "old", "dataset_id": ds.id,
                                     "name": "demo · thinking off",
                                     "successful_run_count": 1, "failed_run_count": 0})
    log = []
    px.publish_sweep(client, sweep, ds, log=log.append)
    assert "incomplete: 1 of 4 runs" in log[0]
    assert log[1].startswith("[demo · thinking on] logged 4 runs")