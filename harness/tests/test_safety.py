import math

import numpy as np
import pytest

from enpire_aspire.contracts import ActionChunk, PhaseProgram, YamState
from enpire_aspire.safety import Workspace, YamLimits, clamp_steps, downsample, validate_program


def test_downsample_keeps_every_third_row_like_blupe():
    rows = np.zeros((30, 14))
    rows[:, 0] = np.arange(1, 31)
    kept = downsample(ActionChunk(rows, hz=30.0), 10.0)
    assert kept[:, 0].tolist() == list(range(3, 31, 3))


def test_downsample_rejects_non_integer_ratio():
    with pytest.raises(ValueError):
        downsample(ActionChunk(np.zeros((30, 14)), hz=25.0), 10.0)


def test_clamp_scales_big_steps_along_their_direction():
    start = YamState.home().to_vector()
    target = start.copy()
    target[0], target[1] = 1.0, 0.5
    safe, clipped = clamp_steps(start, target[None, :], YamLimits(max_step_deg=9.0))
    assert clipped == 1
    step = safe[0] - start
    assert math.isclose(abs(step[0]), math.radians(9.0), rel_tol=1e-9)
    assert math.isclose(step[1] / step[0], 0.5, rel_tol=1e-9)


def test_clamp_clips_grippers_to_unit_range():
    start = YamState.home().to_vector()
    target = start.copy()
    target[6], target[13] = 1.7, -0.2
    safe, _ = clamp_steps(start, target[None, :], YamLimits())
    assert safe[0, 6] == 1.0 and safe[0, 13] == 0.0


def test_action_chunk_shape_and_finite_checks():
    with pytest.raises(ValueError):
        ActionChunk(np.zeros((30, 7)))
    bad = np.zeros((2, 14))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        ActionChunk(bad)


def test_validate_program_reports_every_problem():
    program = PhaseProgram(
        phases=[
            {"name": "a", "seconds": 0, "ee_pos": [0, 0], "ee_quat": [1, 1, 0, 0], "carry": ["ghost"]},
            {"name": "b", "seconds": 1.0, "ee_pos": [5, 0, 0], "bogus": 1},
        ]
    )
    errors = validate_program(program, engagements={"card"}, workspace=Workspace((-1, -1, 0), (1, 1, 2)))
    text = " ".join(errors)
    for fragment in (
        "seconds",
        "ee_pos must be 3",
        "unit quaternion",
        "unknown engagements",
        "outside",
        "unknown keys",
    ):
        assert fragment in text


def test_validate_program_accepts_seed_skill(skills_copy):
    from enpire_aspire.policies.phase_program import load_program

    program = load_program(skills_copy / "mock_insert" / "v0" / "program.yaml")
    assert validate_program(program, engagements={"card"}) == []
