"""Shared types.

When ENPIRE is installed its contracts are re-exported, so every environment here also runs
inside ENPIRE's own TrialRunner. Without ENPIRE the same shapes are defined locally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

try:  # pragma: no cover - depends on the optional ENPIRE install
    from enpire.env.forge.interface import Environment, StepResult, VerificationResult
    from enpire.policy.interface import Policy

    HAVE_ENPIRE = True
except ImportError:
    HAVE_ENPIRE = False

    @dataclass(frozen=True)
    class StepResult:
        observation: Any
        reward: float = 0.0
        terminated: bool = False
        truncated: bool = False
        info: dict[str, Any] = field(default_factory=dict)

    @dataclass(frozen=True)
    class VerificationResult:
        success: bool
        score: float | None = None
        reason: str | None = None
        metrics: dict[str, float | int | bool | str | None] = field(default_factory=dict)

    @runtime_checkable
    class Environment(Protocol):
        def reset(self, *, seed: int | None = None) -> Any: ...

        def observe(self) -> Any: ...

        def step(self, action: Any) -> StepResult: ...

        def verify(self) -> VerificationResult: ...

        def close(self) -> None: ...

    @runtime_checkable
    class Policy(Protocol):
        def reset(self) -> None: ...

        def act(self, observation: Any) -> Any: ...

        def close(self) -> None: ...


__all__ = [
    "ACTION_DIM",
    "ARM_JOINTS",
    "ActionChunk",
    "Environment",
    "HAVE_ENPIRE",
    "Observation",
    "PhaseProgram",
    "Policy",
    "StepResult",
    "VectorState",
    "VerificationResult",
    "YamState",
]

ARM_JOINTS = 6
# Bimanual YAM row: left joints (rad) x6, left gripper, right joints (rad) x6, right gripper.
# Grippers are normalized: 0 closed, 1 open. This is the BluPe custom end-point layout.
ACTION_DIM = 14
LEFT_JOINTS = slice(0, 6)
LEFT_GRIPPER = 6
RIGHT_JOINTS = slice(7, 13)
RIGHT_GRIPPER = 13
JOINT_COLUMNS = [*range(0, 6), *range(7, 13)]
GRIPPER_COLUMNS = [LEFT_GRIPPER, RIGHT_GRIPPER]


@dataclass
class YamState:
    left_joints: np.ndarray
    left_gripper: float
    right_joints: np.ndarray
    right_gripper: float

    def to_vector(self) -> np.ndarray:
        return np.concatenate(
            [self.left_joints, [self.left_gripper], self.right_joints, [self.right_gripper]]
        ).astype(np.float64)

    @classmethod
    def from_vector(cls, vector) -> YamState:
        values = np.asarray(vector, dtype=np.float64).reshape(-1)
        if values.shape != (ACTION_DIM,):
            raise ValueError(f"YAM state needs {ACTION_DIM} values, got {values.shape}")
        return cls(
            values[LEFT_JOINTS].copy(),
            float(values[LEFT_GRIPPER]),
            values[RIGHT_JOINTS].copy(),
            float(values[RIGHT_GRIPPER]),
        )

    @classmethod
    def home(cls) -> YamState:
        return cls.from_vector(np.r_[np.zeros(6), 1.0, np.zeros(6), 1.0])


@dataclass
class VectorState:
    """Robot state as a flat vector in the units of its profile (see ``profiles.py``)."""

    values: np.ndarray
    profile: str

    def to_vector(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64).copy()


@dataclass
class Observation:
    state: YamState | VectorState
    images: dict[str, np.ndarray] = field(default_factory=dict)  # camera role -> HxWx3 uint8 RGB
    t: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionChunk:
    """Absolute joint targets, one row per tick at ``hz``. Width is set by the robot profile."""

    actions: np.ndarray
    hz: float = 30.0
    done: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        actions = np.asarray(self.actions, dtype=np.float64)
        if actions.ndim != 2 or len(actions) == 0 or actions.shape[1] == 0:
            raise ValueError(f"action chunk must be (N, dim), got {actions.shape}")
        if not np.all(np.isfinite(actions)):
            raise ValueError("action chunk contains non-finite values")
        if self.hz <= 0:
            raise ValueError("hz must be positive")
        self.actions = actions


@dataclass
class PhaseProgram:
    """A robohack cell ``demo.phases`` list: the code-as-policy unit for the Isaac cells."""

    phases: list[dict[str, Any]]
    name: str = "program"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_yaml_dict(self) -> dict[str, Any]:
        return {"name": self.name, "meta": self.meta, "phases": self.phases}
