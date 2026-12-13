"""Kinematic stand-in for a robohack insertion cell.

It follows the same rules the Isaac cells use (carry inside ``capture_m``, seat past
``seated_depth_m`` along ``seat_axis``) so phase programs and the improvement loop can be
tested in CI. It is not a physics model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from enpire_aspire.contracts import PhaseProgram, StepResult, VerificationResult
from enpire_aspire.safety import validate_program


@dataclass(frozen=True)
class MockCellConfig:
    engagement: str = "card"
    pick: tuple[float, float, float] = (0.355, -0.26, 1.05)
    seat_point: tuple[float, float, float] = (0.714, 0.0, 1.05)
    seat_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    seated_depth_m: float = 0.002
    capture_m: float = 0.02
    lateral_tol_m: float = 0.0025
    pose_noise_m: float = 0.002  # where the part sits in the magazine, per seed
    track_noise_m: float = 0.0005  # arm tracking error, per phase


class MockCellEnv:
    action_kind = "phase_program"

    def __init__(self, config: MockCellConfig | None = None):
        self.config = config or MockCellConfig()
        self._axis = np.asarray(self.config.seat_axis, dtype=float)
        self._axis /= np.linalg.norm(self._axis)
        self._seat = np.asarray(self.config.seat_point, dtype=float)
        self.reset(seed=0)

    def reset(self, *, seed: int | None = None):
        self._rng = np.random.default_rng(seed)
        noise = self._rng.normal(0.0, self.config.pose_noise_m, size=3)
        self._part = np.asarray(self.config.pick, dtype=float) + noise
        self._ee = np.array([0.3, 0.0, 1.3])
        self._held = False
        self._ever_held = False
        self._offset = np.zeros(3)
        self._mode = "free"
        self._phase = "settle"
        return self.observe()

    def _depth_lateral(self) -> tuple[float, float]:
        rel = self._part - self._seat
        depth = float(rel @ self._axis)
        lateral = float(np.linalg.norm(rel - depth * self._axis))
        return depth, lateral

    def observe(self) -> dict:
        depth, lateral = self._depth_lateral()
        mech = {
            "mode": self._mode,
            "depth_m": depth,
            "lateral_m": lateral,
            "seated": self._mode == "seated",
            "goal_depth_m": self.config.seated_depth_m,
        }
        name = self.config.engagement
        return {"phase": self._phase, "mechanisms": {name: mech}, name: mech}

    def step(self, action: PhaseProgram) -> StepResult:
        if not isinstance(action, PhaseProgram):
            raise TypeError(f"mock_cell takes a PhaseProgram, got {type(action).__name__}")
        errors = validate_program(action, engagements={self.config.engagement})
        if errors:
            raise ValueError("invalid program: " + "; ".join(errors))
        for phase in action.phases:
            self._run_phase(phase)
        seated = self._mode == "seated"
        return StepResult(
            observation=self.observe(),
            reward=1.0 if seated else 0.0,
            terminated=True,
            info={"phases": len(action.phases)},
        )

    def _run_phase(self, phase: dict) -> None:
        self._phase = phase["name"]
        if "ee_pos" in phase:
            self._ee = np.asarray(phase["ee_pos"], dtype=float) + self._rng.normal(
                0.0, self.config.track_noise_m, size=3
            )
        carrying = self.config.engagement in (phase.get("carry") or [])
        if self._mode == "seated":
            return
        if carrying and not self._held and np.linalg.norm(self._ee - self._part) <= self.config.capture_m:
            self._held = True
            self._ever_held = True
            self._offset = self._part - self._ee
        if self._held and not carrying:
            self._held = False
        if not self._held:
            return
        self._part = self._ee + self._offset
        depth, lateral = self._depth_lateral()
        if depth >= self.config.seated_depth_m and lateral <= self.config.lateral_tol_m:
            self._mode = "seated"
            self._held = False
        elif depth > 0.0 and lateral > self.config.lateral_tol_m:
            # Face contact: the part rests on the slot lip instead of entering it.
            self._part = self._part - depth * self._axis
            self._mode = "jammed"
        else:
            self._mode = "carried"

    def verify(self) -> VerificationResult:
        depth, lateral = self._depth_lateral()
        seated = self._mode == "seated"
        if seated:
            failure = "none"
        elif not self._ever_held:
            failure = "missed_grasp"
        elif self._mode == "jammed":
            failure = "jammed"
        else:
            failure = "short"
        return VerificationResult(
            success=seated,
            score=float(np.clip(depth / self.config.seated_depth_m, 0.0, 1.0)),
            reason=failure,
            metrics={"depth_m": depth, "lateral_m": lateral, "mode": self._mode, "failure_mode": failure},
        )

    def close(self) -> None:
        return None
