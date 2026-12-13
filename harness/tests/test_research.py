import copy
import json

import pytest

from enpire_aspire.envs import make_env
from enpire_aspire.proposer import ScriptedProposer
from enpire_aspire.research import ContractChanged, Gate, run_research
from enpire_aspire.skills import SkillLibrary
from enpire_aspire.tasks import load_task

from .conftest import REPO


def _fix_offset(program):
    fixed = copy.deepcopy(program)
    for phase in fixed.phases[2:]:
        phase["ee_pos"][1] = 0.0
    return fixed


def _break_grasp(program):
    broken = copy.deepcopy(program)
    broken.phases[1]["ee_pos"] = [0.30, -0.20, 1.05]
    return broken


def test_loop_keeps_a_real_fix_and_records_it(skills_copy, tmp_path):
    task = load_task("mock_insert")
    library = SkillLibrary(skills_copy)
    result = run_research(
        task,
        make_env(task),
        ScriptedProposer(_fix_offset, "the slot is 3 mm off in y; aim at y=0"),
        library,
        repo=REPO,
        out_dir=tmp_path / "research",
        iterations=1,
        trials=60,
        engagements={"card"},
        log=lambda _: None,
    )
    assert result["best_version"] == "v1"
    assert library.meta("mock_insert", "v1")["status"] == "validated"
    assert library.best("mock_insert") == "v1"
    lessons = library.lessons("mock_insert")
    assert lessons[-1]["outcome"] == "kept"
    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "research" / "ledger.jsonl").read_text().splitlines()
    ]
    assert events == ["baseline", "iteration", "holdout"]


def test_loop_rejects_a_regression(skills_copy, tmp_path):
    task = load_task("mock_insert")
    library = SkillLibrary(skills_copy)
    result = run_research(
        task,
        make_env(task),
        ScriptedProposer(_break_grasp, "grasp further left"),
        library,
        repo=REPO,
        out_dir=tmp_path / "research",
        iterations=1,
        trials=20,
        engagements={"card"},
        log=lambda _: None,
    )
    assert result["best_version"] == "v0"
    assert library.meta("mock_insert", "v1")["status"] == "rejected"


def test_invalid_proposals_never_run(skills_copy, tmp_path):
    task = load_task("mock_insert")
    library = SkillLibrary(skills_copy)

    def nonsense(program):
        bad = copy.deepcopy(program)
        bad.phases[0]["carry"] = ["not_an_engagement"]
        return bad

    run_research(
        task,
        make_env(task),
        ScriptedProposer(nonsense, "bad"),
        library,
        repo=REPO,
        out_dir=tmp_path / "r",
        iterations=1,
        trials=5,
        engagements={"card"},
        log=lambda _: None,
    )
    assert library.versions("mock_insert") == ["v0"]
    assert library.lessons("mock_insert")[-1]["outcome"] == "invalid"


def test_contract_change_stops_the_loop(skills_copy, tmp_path):
    task = load_task("mock_insert")
    watched = tmp_path / "watched.txt"
    watched.write_text("v1")
    task.contract_files = ["watched.txt"]

    def tamper(program):
        watched.write_text("v2")
        return _fix_offset(program)

    with pytest.raises(ContractChanged):
        run_research(
            task,
            make_env(task),
            ScriptedProposer(tamper, "tamper"),
            SkillLibrary(skills_copy),
            repo=tmp_path,
            out_dir=tmp_path / "r",
            iterations=2,
            trials=5,
            engagements={"card"},
            log=lambda _: None,
        )


def test_gate_needs_gain():
    from enpire_aspire.evaluate import EvalSummary

    def summary(k, n):
        return EvalSummary("p", "t", n, k, k / n, 0, 1, None, 0, {}, [])

    gate = Gate(min_gain=0.1, alpha=0.05)
    assert gate.decide(summary(5, 20), summary(15, 20))[0]
    assert not gate.decide(summary(10, 20), summary(10, 20))[0]
    assert not gate.decide(summary(10, 20), summary(11, 20))[0]
