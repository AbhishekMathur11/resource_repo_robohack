import copy

from enpire_aspire.envs import make_env
from enpire_aspire.evaluate import evaluate
from enpire_aspire.policies import make_policy
from enpire_aspire.policies.phase_program import PhaseProgramPolicy
from enpire_aspire.runner import run_trial
from enpire_aspire.tasks import load_task


def test_mock_cell_is_deterministic_per_seed(skills_copy):
    task = load_task("mock_insert")
    env = make_env(task)
    policy = make_policy("skill:mock_insert/v0", task, skills_root=skills_copy)
    first = [run_trial(env, policy, seed=s, max_steps=1).success for s in range(10)]
    second = [run_trial(env, policy, seed=s, max_steps=1).success for s in range(10)]
    assert first == second


def test_removing_the_offset_improves_the_mock(skills_copy):
    task = load_task("mock_insert")
    env = make_env(task)
    policy = make_policy("skill:mock_insert/v0", task, skills_root=skills_copy)
    baseline = evaluate(env, policy, task=task.name, seeds=range(60), max_steps=1)
    fixed = copy.deepcopy(policy.program)
    for phase in fixed.phases[2:]:
        phase["ee_pos"][1] = 0.0
    better = evaluate(env, PhaseProgramPolicy(fixed), task=task.name, seeds=range(60), max_steps=1)
    assert better.rate > baseline.rate + 0.1
    assert set(baseline.failure_modes) <= {"jammed", "short", "missed_grasp"}


def test_missing_the_part_is_reported(skills_copy):
    task = load_task("mock_insert")
    env = make_env(task)
    policy = make_policy("skill:mock_insert/v0", task, skills_root=skills_copy)
    program = copy.deepcopy(policy.program)
    program.phases[1]["ee_pos"] = [0.30, -0.20, 1.05]
    record = run_trial(env, PhaseProgramPolicy(program), seed=1, max_steps=1)
    assert not record.success and record.failure_mode == "missed_grasp"


def test_mock_yam_chunk_pipeline_records_episode(tmp_path):
    task = load_task("mock_yam_reach")
    env = make_env(task)
    record = run_trial(
        env, make_policy("goal_hint", task), seed=3, max_steps=task.max_steps, run_dir=tmp_path
    )
    assert record.success, record
    assert (tmp_path / "episode.npz").exists()
    assert (tmp_path / "result.json").exists()
    assert any((tmp_path / "frames").glob("0000_top.jpg"))


def test_hold_policy_fails_mock_yam():
    task = load_task("mock_yam_reach")
    record = run_trial(make_env(task), make_policy("hold", task), seed=3, max_steps=3)
    assert not record.success and record.failure_mode in {"not_reached", "gripper_open"}
