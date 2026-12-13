"""Robot profiles: joint names, units and the bimanual vector layout.

Bimanual vectors are ``[left joints..., left gripper, right joints..., right gripper]`` in the
profile's own units, so recordings match what the driver reads and writes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArmProfile:
    name: str
    joint_names: tuple[str, ...]
    joint_units: str  # "rad" or "deg"
    gripper_range: tuple[float, float]  # (low, high) of the driver's gripper value
    max_step: float  # largest joint change allowed per control tick, in joint_units

    @property
    def arm_joints(self) -> int:
        return len(self.joint_names)

    @property
    def per_arm(self) -> int:
        return self.arm_joints + 1

    @property
    def bimanual_dim(self) -> int:
        return 2 * self.per_arm

    @property
    def joint_columns(self) -> list[int]:
        n = self.arm_joints
        return [*range(0, n), *range(n + 1, 2 * n + 1)]

    @property
    def gripper_columns(self) -> list[int]:
        return [self.arm_joints, 2 * self.arm_joints + 1]

    def bimanual_names(self) -> list[str]:
        names = []
        for side in ("left", "right"):
            names += [f"{side}_{joint}" for joint in self.joint_names] + [f"{side}_gripper"]
        return names


# I2RT YAM through ENPIRE's arm servers: radians, gripper 0-1.
YAM = ArmProfile(
    name="yam",
    joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
    joint_units="rad",
    gripper_range=(0.0, 1.0),
    max_step=0.157,  # 9 degrees
)

# SO-101 through LeRobot's SOFollower with use_degrees=True: degrees, gripper 0-100.
SO101 = ArmProfile(
    name="so101",
    joint_names=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
    joint_units="deg",
    gripper_range=(0.0, 100.0),
    max_step=6.0,  # 180 deg/s at 30 Hz
)

PROFILES = {profile.name: profile for profile in (YAM, SO101)}
