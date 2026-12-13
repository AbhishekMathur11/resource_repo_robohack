"""Kinematic bimanual YAM stand-in for the action-chunk path (policies, /act server, recorder)."""

from __future__ import annotations

import math

import numpy as np

from enpire_aspire.contracts import (
    ACTION_DIM,
    ActionChunk,
    Observation,
    StepResult,
    VerificationResult,
    YamState,
)
from enpire_aspire.safety import YamLimits, clamp_steps, downsample


class MockYamEnv:
    action_kind = "chunk"
    cameras = ("top", "left", "right")

    def __init__(self, cadence_hz: float = 10.0, tolerance_deg: float = 3.0, limits: YamLimits | None = None):
        self.cadence_hz = cadence_hz
        self.tolerance = math.radians(tolerance_deg)
        self.limits = limits or YamLimits()
        self.reset(seed=0)

    def reset(self, *, seed: int | None = None) -> Observation:
        rng = np.random.default_rng(seed)
        self._state = YamState.home().to_vector()
        self._goal = rng.uniform(-0.6, 0.6, size=6)
        self._t = 0.0
        return self.observe()

    def _render(self) -> np.ndarray:
        image = np.zeros((96, 128, 3), dtype=np.uint8)
        image[..., 1] = 40
        u = int(np.clip(64 + 50 * self._state[0], 0, 127))
        v = int(np.clip(48 + 40 * self._state[1], 0, 95))
        image[max(v - 3, 0) : v + 3, max(u - 3, 0) : u + 3] = (255, 80, 0)
        return image

    def observe(self) -> Observation:
        frame = self._render()
        return Observation(
            state=YamState.from_vector(self._state),
            images={role: frame for role in self.cameras},
            t=self._t,
            # Mock only: real stations never hand the policy its goal.
            extra={"goal_hint": self._goal.copy()},
        )

    def step(self, action: ActionChunk) -> StepResult:
        if action.actions.shape[1] != ACTION_DIM:
            raise ValueError(f"YAM takes {ACTION_DIM}-wide chunks, got {action.actions.shape[1]}")
        rows = downsample(action, self.cadence_hz)
        safe, clipped = clamp_steps(self._state, rows, self.limits)
        self._state = safe[-1].copy()
        self._t += len(safe) / self.cadence_hz
        done = self.verify().success
        return StepResult(
            observation=self.observe(),
            reward=1.0 if done else 0.0,
            terminated=done,
            info={"rows": len(safe), "clipped_rows": clipped},
        )

    def verify(self) -> VerificationResult:
        error = float(np.max(np.abs(self._state[0:6] - self._goal)))
        closed = self._state[6] < 0.2
        reached = error <= self.tolerance
        failure = "none" if reached and closed else ("not_reached" if not reached else "gripper_open")
        return VerificationResult(
            success=reached and closed,
            score=float(max(0.0, 1.0 - error / 1.2)),
            reason=failure,
            metrics={"max_joint_error_rad": error, "gripper": float(self._state[6]), "failure_mode": failure},
        )

    def close(self) -> None:
        return None
