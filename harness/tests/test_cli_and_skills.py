import json

from enpire_aspire import cli
from enpire_aspire.skills import SkillLibrary
from enpire_aspire.tasks import list_tasks, load_task

from .conftest import REPO


def test_all_tasks_load_and_contract_files_exist():
    names = list_tasks()
    assert {"mock_insert", "gpu_pcie_screw", "knuckle_bearing", "deutsch_connector", "yam_kitting"} <= set(
        names
    )
    for name in names:
        task = load_task(name)
        for relative in task.contract_files:
            assert (REPO / relative).exists(), f"{name}: {relative}"


def test_cli_eval_compares_policies(tmp_path, monkeypatch, skills_copy):
    monkeypatch.setattr(cli, "harness_dir", lambda: skills_copy.parent)
    out = tmp_path / "eval"
    code = cli.main(
        [
            "eval",
            "--task",
            "mock_insert",
            "--policy",
            "skill:mock_insert/v0",
            "--policy",
            "skill:mock_insert/v0",
            "--trials",
            "5",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "Fisher p" in (out / "report.md").read_text()
    summary = json.loads((out / "skill_mock_insert_v0" / "summary.json").read_text())
    assert summary["n"] == 5


def test_cli_min_rate_gate_fails(tmp_path, monkeypatch, skills_copy):
    monkeypatch.setattr(cli, "harness_dir", lambda: skills_copy.parent)
    code = cli.main(
        [
            "eval",
            "--task",
            "mock_insert",
            "--policy",
            "skill:mock_insert/v0",
            "--trials",
            "5",
            "--out",
            str(tmp_path / "e"),
            "--min-rate",
            "1.0",
        ]
    )
    assert code == 1


def test_seed_skill_from_teammate_cell(tmp_path):
    library = SkillLibrary(tmp_path / "skills")
    version = library.seed_from_cell("gpu_pcie_screw", "gpu_pcie_screw", REPO)
    program = library.load("gpu_pcie_screw", version)
    assert version == "v0" and program.phases[0]["name"] == "reach_magazine"
    from enpire_aspire.safety import validate_program

    assert validate_program(program, engagements={"card", "m3"}) == []


def test_dataset_export(tmp_path):
    from enpire_aspire.dataset import export
    from enpire_aspire.envs import make_env
    from enpire_aspire.policies import make_policy
    from enpire_aspire.runner import run_trial

    task = load_task("mock_yam_reach")
    run_trial(
        make_env(task), make_policy("goal_hint", task), seed=1, max_steps=5, run_dir=tmp_path / "runs" / "a"
    )
    stats = export([tmp_path / "runs"], tmp_path / "data")
    assert stats["episodes"] == 1 and stats["samples"] >= 1
    import numpy as np

    arrays = np.load(tmp_path / "data" / "arrays.npz")
    assert arrays["chunks"].shape[1:] == (30, 14)
