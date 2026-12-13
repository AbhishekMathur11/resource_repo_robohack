import math

import numpy as np
import pytest

from enpire_aspire.contracts import ActionChunk, VerificationResult
from enpire_aspire.dataset import export
from enpire_aspire.envs.so101 import SO101Env
from enpire_aspire.profiles import SO101, YAM
from enpire_aspire.teleop.config import load_rig
from enpire_aspire.teleop.devices import FakeSO101, FakeYamLeader, yam_home
from enpire_aspire.teleop.retarget import BimanualRetarget, fit_from_pairs, fit_joint, rate_limit
from enpire_aspire.teleop.session import TeleopConfig, collect_pairs, ramp_to, run_teleop


def _leader(angles_deg, gripper=1.0):
    return np.r_[np.radians(angles_deg), gripper]


def test_profiles_layout():
    assert YAM.bimanual_dim == 14 and SO101.bimanual_dim == 12
    assert SO101.gripper_columns == [5, 11]
    assert SO101.joint_columns == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    assert SO101.bimanual_names()[6] == "right_shoulder_pan"


def test_default_retarget_drops_yam_joint_5_and_scales_gripper():
    target = BimanualRetarget().apply(_leader([10, 20, 30, 40, 50, 60], 0.25), _leader([0] * 6, 1.0))
    assert target.shape == (12,)
    np.testing.assert_allclose(target[:5], [10, 20, 30, 40, 60])
    assert target[5] == pytest.approx(25.0) and target[11] == pytest.approx(100.0)


def test_joint_limits_and_gripper_inversion():
    retarget = BimanualRetarget()
    retarget.left.joints[0].max_deg = 15.0
    retarget.left.invert_gripper = True
    target = retarget.apply(_leader([90, 0, 0, 0, 0, 0], 1.0), _leader([0] * 6))
    assert target[0] == 15.0 and target[5] == 0.0


def test_fit_recovers_a_known_map():
    rng = np.random.default_rng(0)
    leader_deg = rng.uniform(-60, 60, size=(10, 6))
    leader = np.hstack([np.radians(leader_deg), np.ones((10, 1))])
    truth_scale, truth_offset = np.array([1.0, -1.0, 0.9, 1.1, 1.0]), np.array([0.0, 90.0, -5.0, 3.0, 12.0])
    follower_arm = leader_deg[:, [0, 1, 2, 3, 5]] * truth_scale + truth_offset
    follower = np.hstack([follower_arm, np.full((10, 1), 50.0)])
    retarget, residuals = fit_from_pairs(
        BimanualRetarget(), np.hstack([leader, leader]), np.hstack([follower, follower])
    )
    assert retarget.calibrated
    for index, joint in enumerate(retarget.left.joints):
        assert joint.scale == pytest.approx(truth_scale[index], abs=1e-6)
        assert joint.offset_deg == pytest.approx(truth_offset[index], abs=1e-6)
    assert max(residuals.values()) < 1e-6


def test_fit_rejects_poses_that_do_not_move_the_joint():
    with pytest.raises(ValueError):
        fit_joint(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))


def test_rate_limit_keeps_direction():
    previous = np.zeros(12)
    target = np.zeros(12)
    target[0], target[1], target[5] = 30.0, 15.0, 80.0
    limited = rate_limit(previous, target, 6.0, SO101.joint_columns)
    assert limited[0] == pytest.approx(6.0) and limited[1] == pytest.approx(3.0)
    assert limited[5] == 80.0  # grippers are not rate-limited


def test_ramp_refuses_to_jump():
    follower = FakeSO101()
    far = np.zeros(12)
    far[0] = 120.0
    with pytest.raises(RuntimeError):
        ramp_to(follower, far, step_deg=1.0, hz=30, max_s=1.0, sleep=lambda _: None)
    assert all(abs(w[0]) <= 31.0 for w in follower.writes)


def test_ramp_then_stream_records_an_episode(tmp_path):
    leader = FakeYamLeader(
        [(_leader([0, 10, 0, 0, 0, 0]), yam_home())] * 5 + [(_leader([0, 20, 0, 0, 0, 0]), yam_home())]
    )
    follower = FakeSO101()
    labels = VerificationResult(success=True, score=1.0, metrics={"failure_mode": "none"})
    record = run_teleop(
        leader,
        follower,
        BimanualRetarget(),
        seconds=0.5,
        out_dir=tmp_path / "ep",
        task="bimanual_fastener",
        config=TeleopConfig(hz=30, frame_every=3),
        verifier=lambda obs: labels,
        sleep=lambda _: None,
    )
    assert record.success and record.steps == 15
    data = np.load(tmp_path / "ep" / "episode.npz")
    assert data["states"].shape == (15, 12) and data["actions"].shape == (15, 12)
    assert data["leader"].shape == (15, 14)
    assert follower.state[1] == pytest.approx(20.0)
    stats = export([tmp_path], tmp_path / "data")
    assert stats == {"episodes": 1, "samples": 5}
    arrays = np.load(tmp_path / "data" / "arrays.npz")
    assert arrays["chunks"].shape == (5, 30, 12)


def test_dry_run_never_writes(tmp_path):
    follower = FakeSO101()
    run_teleop(
        FakeYamLeader([(_leader([30] * 6), yam_home())]),
        follower,
        BimanualRetarget(),
        seconds=0.2,
        out_dir=tmp_path,
        task="t",
        dry_run=True,
        sleep=lambda _: None,
    )
    assert follower.writes == []


def test_calibration_pairs_average_samples():
    leader = FakeYamLeader([(_leader([5] * 6), yam_home())])
    leaders, followers = collect_pairs(leader, FakeSO101(), poses=2, ask=lambda _: "")
    assert leaders.shape == (2, 14) and followers.shape == (2, 12)
    assert leaders[0, 0] == pytest.approx(math.radians(5))


def test_so101_env_checks_width_motion_and_limits():
    follower = FakeSO101()
    env = SO101Env(
        follower,
        verifier=lambda obs: VerificationResult(success=True),
        reset_fn=lambda: None,
        sleep=lambda _: None,
    )
    with pytest.raises(PermissionError):
        env.reset(seed=0)
    env.confirm_motion = True
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(ActionChunk(np.zeros((3, 14))))
    big = np.zeros((1, 12))
    big[0, 0] = 90.0
    result = env.step(ActionChunk(big))
    assert result.info["clipped_rows"] == 1 and follower.state[0] == pytest.approx(SO101.max_step)


def test_rig_and_retarget_files_load():
    rig = load_rig("harness/teleop/rig.yaml")
    assert rig.leader["left_port"] == 11335 and rig.follower["robot_id"] == "bi_so101"
    retarget = rig.load_retarget()
    assert [j.source for j in retarget.left.joints] == [0, 1, 2, 3, 5] and not retarget.calibrated
