import json
from pathlib import Path

import pytest

from harness import Transport, load, run_main

SAMPLE = Path(__file__).parent / "sample.jsonl"
SCRIPTS = {
    "mixed": ["Hello?", "REQUEST TEST: CBC", "When did it\nstart?", "DIAGNOSIS READY: Myasthenia gravis"],
    "never": [f"Question {i}?" if i % 3 else f"REQUEST TEST: T{i}" for i in range(20)],
    "last_turn": [f"Question {i}?" for i in range(19)] + ["DIAGNOSIS READY: Myasthenia gravis"],
}


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_fork_makes_exactly_the_original_model_calls(name, tmp_path):
    original = Transport(SCRIPTS[name])
    run_main(load("original", original), tmp_path, SAMPLE)
    fork = Transport(SCRIPTS[name])
    (tmp_path / "f").mkdir()
    run_main(load("fork", fork), tmp_path / "f", SAMPLE, scenario_ids=[0])
    assert fork.calls == original.calls
    assert original.calls


def test_scenario_ids_select_and_order_cases(tmp_path):
    fork = Transport(["DIAGNOSIS READY: x", "DIAGNOSIS READY: y"])
    rows = [json.loads(line)["OSCE_Examination"] for line in SAMPLE.read_text().splitlines()]
    run_main(load("fork", fork), tmp_path, SAMPLE, scenario_ids=[2, 0])
    moderator = [c for c in fork.calls if c["role"] == "moderator"]
    assert rows[2]["Correct_Diagnosis"] in moderator[0]["prompt"] and rows[0]["Correct_Diagnosis"] in moderator[1]["prompt"]


def test_results_file_records_each_case(tmp_path):
    fork = Transport(["Hello?", "DIAGNOSIS READY: Myasthenia gravis"] + [f"Q{i}" for i in range(20)], moderator_reply="Yes")
    results = tmp_path / "results.jsonl"
    run_main(load("fork", fork), tmp_path, SAMPLE, scenario_ids=[0, 1], results_file=str(results))
    lines = [json.loads(line) for line in results.read_text().splitlines()]
    assert lines[0] == {
        "scenario_id": 0,
        "correct": True,
        "diagnosis": "DIAGNOSIS READY: Myasthenia gravis",
        "correct_diagnosis": "Myasthenia gravis",
        "moderator_reply": "yes",
        "turns": 2,
        "served_models": ["gpt-4o-mini-2024-07-18"],
    }
    assert lines[1]["scenario_id"] == 1 and lines[1]["correct"] is False and lines[1]["diagnosis"] is None and lines[1]["turns"] == 20


def test_api_key_falls_back_to_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    ns = load("fork", Transport(["DIAGNOSIS READY: x"]))
    (tmp_path / "agentclinic_medqa_extended.jsonl").write_text(SAMPLE.read_text())
    monkeypatch.chdir(tmp_path)
    ns["main"](None, None, "llm", "None", "None", "gpt-4o-mini", "gpt-4o-mini", "gpt-4o-mini", "gpt-4o-mini", 1, "MedQA_Ext", False, 20, scenario_ids=[0])
    assert ns["openai"].api_key == "from-env"


def test_parse_scenario_ids():
    ns = load("fork", Transport([]))
    assert ns["parse_scenario_ids"]("6,7, 8,") == [6, 7, 8]
