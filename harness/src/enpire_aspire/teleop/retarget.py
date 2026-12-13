"""YAM leader (6 joints, rad, gripper 0-1) to SO-101 follower (5 joints, deg, gripper 0-100).

The arms have different kinematics, so each follower joint follows one leader joint through a
linear map ``follower_deg = scale * leader_deg + offset_deg`` and is clipped to its own limits.
The YAM joint with no SO-101 counterpart is ignored. ``fit_from_pairs`` fits scale and offset from
poses where both arms were held in the same configuration (``ea teleop calibrate``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from enpire_aspire.profiles import SO101, YAM, ArmProfile


@dataclass
class JointMap:
    source: int  # leader joint index
    scale: float = 1.0
    offset_deg: float = 0.0
    min_deg: float = -170.0
    max_deg: float = 170.0

    def apply(self, leader_deg: float) -> float:
        return float(np.clip(self.scale * leader_deg + self.offset_deg, self.min_deg, self.max_deg))


@dataclass
class ArmRetarget:
    joints: list[JointMap]
    invert_gripper: bool = False
    gripper_closed: float = 0.0
    gripper_open: float = 100.0

    def apply(self, leader: np.ndarray, leader_profile: ArmProfile = YAM) -> np.ndarray:
        leader = np.asarray(leader, dtype=float)
        if leader.shape != (leader_profile.per_arm,):
            raise ValueError(f"leader arm needs {leader_profile.per_arm} values, got {leader.shape}")
        to_deg = math.degrees if leader_profile.joint_units == "rad" else float
        out = [joint.apply(to_deg(leader[joint.source])) for joint in self.joints]
        low, high = leader_profile.gripper_range
        grip = float(np.clip((leader[-1] - low) / (high - low), 0.0, 1.0))
        if self.invert_gripper:
            grip = 1.0 - grip
        out.append(self.gripper_closed + grip * (self.gripper_open - self.gripper_closed))
        return np.asarray(out)


def _default_arm() -> ArmRetarget:
    # SO-101: pan, lift, elbow, wrist flex, wrist roll. YAM joint 5 (index 4) is dropped.
    return ArmRetarget(joints=[JointMap(source=i) for i in (0, 1, 2, 3, 5)])


@dataclass
class BimanualRetarget:
    left: ArmRetarget = field(default_factory=_default_arm)
    right: ArmRetarget = field(default_factory=_default_arm)
    leader: str = YAM.name
    follower: str = SO101.name
    max_step_deg: float = SO101.max_step
    calibrated: bool = False

    def apply(self, left_leader: np.ndarray, right_leader: np.ndarray) -> np.ndarray:
        return np.concatenate([self.left.apply(left_leader), self.right.apply(right_leader)])

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(asdict(self), sort_keys=False))
        return target

    @classmethod
    def load(cls, path: str | Path) -> BimanualRetarget:
        data = yaml.safe_load(Path(path).read_text())

        def arm(spec: dict) -> ArmRetarget:
            return ArmRetarget(
                joints=[JointMap(**j) for j in spec["joints"]],
                **{k: v for k, v in spec.items() if k != "joints"},
            )

        return cls(left=arm(data.pop("left")), right=arm(data.pop("right")), **data)


def rate_limit(
    previous: np.ndarray, target: np.ndarray, max_step: float, joint_columns: list[int]
) -> np.ndarray:
    """Scale the joint part of the step so no joint moves more than ``max_step`` this tick."""
    out = np.asarray(target, dtype=float).copy()
    delta = out[joint_columns] - previous[joint_columns]
    largest = float(np.max(np.abs(delta))) if delta.size else 0.0
    if largest > max_step:
        out[joint_columns] = previous[joint_columns] + delta * (max_step / largest)
    return out


def fit_joint(
    leader_deg: np.ndarray, follower_deg: np.ndarray, min_spread_deg: float = 10.0
) -> tuple[float, float, float]:
    """Least-squares ``follower = scale * leader + offset``. Returns (scale, offset, rms_error_deg)."""
    leader_deg = np.asarray(leader_deg, dtype=float)
    follower_deg = np.asarray(follower_deg, dtype=float)
    if len(leader_deg) < 3:
        raise ValueError("need at least 3 matched poses")
    if np.ptp(leader_deg) < min_spread_deg:
        raise ValueError(f"leader joint moved only {np.ptp(leader_deg):.1f} deg; spread the poses wider")
    scale, offset = np.polyfit(leader_deg, follower_deg, 1)
    rms = float(np.sqrt(np.mean((scale * leader_deg + offset - follower_deg) ** 2)))
    return float(scale), float(offset), rms


def fit_from_pairs(
    retarget: BimanualRetarget, leader: np.ndarray, follower: np.ndarray, leader_profile: ArmProfile = YAM
) -> tuple[BimanualRetarget, dict[str, float]]:
    """Fit every follower joint from matched samples.

    ``leader`` is (K, 14) YAM bimanual vectors, ``follower`` is (K, 12) SO-101 vectors (degrees).
    Joints whose leader joint did not move enough keep their old map; their residual is reported as NaN.
    """
    leader = np.asarray(leader, dtype=float)
    follower = np.asarray(follower, dtype=float)
    residuals: dict[str, float] = {}
    to_deg = np.degrees if leader_profile.joint_units == "rad" else (lambda v: v)
    for side, arm, l_off, f_off in (
        ("left", retarget.left, 0, 0),
        ("right", retarget.right, leader_profile.per_arm, SO101.per_arm),
    ):
        for index, joint in enumerate(arm.joints):
            name = f"{side}_{SO101.joint_names[index]}"
            try:
                scale, offset, rms = fit_joint(
                    to_deg(leader[:, l_off + joint.source]), follower[:, f_off + index]
                )
            except ValueError:
                residuals[name] = float("nan")
                continue
            joint.scale, joint.offset_deg = scale, offset
            residuals[name] = rms
    retarget.calibrated = True
    return retarget, residuals
