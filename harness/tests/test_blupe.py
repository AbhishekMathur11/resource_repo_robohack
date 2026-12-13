import math

import numpy as np
import pytest

from enpire_aspire.envs.blupe_yam import (
    BluPeYamEnv,
    MotionNotAuthorized,
    ObservationSchemaError,
    parse_observation,
    trajectory_payload,
)


def test_trajectory_payload_converts_to_degrees_and_numbers_steps():
    rows = np.zeros((3, 14))
    rows[:, 0] = math.radians(10.0)
    rows[:, 6] = 0.25
    packet = trajectory_payload(
        rows, episode_id="ep", lease_id="lease", trajectory_id="ep_t0", first_step_id=40, cadence_hz=10.0
    )
    assert [w["step_id"] for w in packet["waypoints"]] == [40, 41, 42]
    assert packet["waypoints"][0]["left_joints_deg"][0] == pytest.approx(10.0)
    assert packet["waypoints"][0]["left_gripper"] == 0.25
    assert packet["cadence_hz"] == 10.0 and packet["schema_version"] == 1


def test_trajectory_payload_respects_packet_limit():
    with pytest.raises(ValueError):
        trajectory_payload(
            np.zeros((301, 14)),
            episode_id="e",
            lease_id="l",
            trajectory_id="t",
            first_step_id=0,
            cadence_hz=10,
        )


def test_parse_observation_flat_and_nested():
    flat = {
        "left_joints_deg": [90, 0, 0, 0, 0, 0],
        "right_joints_deg": [0] * 6,
        "left_gripper": 1,
        "right_gripper": 0,
    }
    state = parse_observation({"observation": flat})
    assert state.left_joints[0] == pytest.approx(math.pi / 2)
    nested = {
        "arms": {
            "left": {"joints_deg": [0] * 6, "gripper": 0.5},
            "right": {"joints_deg": [0] * 6, "gripper": 0.5},
        }
    }
    assert parse_observation(nested).left_gripper == 0.5
    with pytest.raises(ObservationSchemaError):
        parse_observation({"unexpected": 1})


def test_reset_refuses_without_motion_confirmation():
    env = BluPeYamEnv(instruction="x", confirm_motion=False, reset_fn=lambda: None)
    with pytest.raises(MotionNotAuthorized):
        env.reset(seed=0)


def test_event_parsing_follows_payload_shape():
    from enpire_aspire.envs.blupe_yam import _lifecycle_state, _trajectory_status

    assert _lifecycle_state({"type": "lifecycle", "payload": {"state": "running"}}) == "running"
    assert _lifecycle_state({"type": "observation", "payload": {}}) is None
    done = {"type": "trajectory_result", "payload": {"trajectory_id": "t1", "status": "completed"}}
    assert _trajectory_status(done, "t1") == "completed"
    assert _trajectory_status(done, "t2") is None
    accepted = {"type": "trajectory_result", "payload": {"trajectory_id": "t1", "status": "accepted"}}
    assert _trajectory_status(accepted, "t1") is None
    replayed = {
        "type": "trajectory_result",
        "payload": {"trajectory_id": "t1", "status": "completed", "replayed": True},
    }
    assert _trajectory_status(replayed, "t1") is None
