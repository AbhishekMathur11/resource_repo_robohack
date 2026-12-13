"""ENPIRE environment over a bimanual SO-101 follower, for evaluating policies trained on teleop demos.

Chunks are 12 wide in SO-101 units (degrees, gripper 0-100) at their own rate. Every row is
rate-limited before it is sent. Success comes from the task verifier (Claude judge or operator).
"""

from __future__ import annotations

import time
from collections.abc import Callable

from enpire_aspire.contracts import ActionChunk, Observation, StepResult, VectorState, VerificationResult
from enpire_aspire.profiles import SO101
from enpire_aspire.safety import YamLimits, clamp_steps
from enpire_aspire.teleop.devices import FollowerArms


class SO101Env:
    action_kind = "chunk"

    def __init__(
        self,
        follower: FollowerArms,
        *,
        verifier: Callable[[Observation], VerificationResult] | None = None,
        reset_fn: Callable[[], None] | None = None,
        confirm_motion: bool = False,
        max_step_deg: float = SO101.max_step,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.follower = follower
        self.verifier = verifier
        self.reset_fn = reset_fn or (lambda: input("[ea] Reset the scene, then press Enter: "))
        self.confirm_motion = confirm_motion
        self.max_step_deg = max_step_deg
        self.sleep = sleep

    def reset(self, *, seed: int | None = None) -> Observation:
        if not self.confirm_motion:
            raise PermissionError("SO-101 motion needs confirm_motion=True (CLI: --confirm-motion)")
        self.reset_fn()
        return self.observe()

    def observe(self) -> Observation:
        state = self.follower.read_state()
        return Observation(
            state=VectorState(state, SO101.name), images=self.follower.read_images(), t=time.time()
        )

    def step(self, action: ActionChunk) -> StepResult:
        if action.actions.shape[1] != SO101.bimanual_dim:
            raise ValueError(f"SO-101 takes {SO101.bimanual_dim}-wide chunks, got {action.actions.shape[1]}")
        start = self.follower.read_state()
        rows, clipped = clamp_steps(
            start,
            action.actions,
            YamLimits(),
            joint_columns=SO101.joint_columns,
            gripper_columns=SO101.gripper_columns,
            gripper_range=SO101.gripper_range,
            max_step=self.max_step_deg,
        )
        for row in rows:
            self.follower.write(row)
            self.sleep(1.0 / action.hz)
        return StepResult(
            observation=self.observe(),
            terminated=bool(action.done),
            info={"rows": len(rows), "clipped_rows": clipped},
        )

    def verify(self) -> VerificationResult:
        if self.verifier is None:
            raise RuntimeError("so101 env needs a verifier (claude_judge or human)")
        return self.verifier(self.observe())

    def close(self) -> None:
        self.follower.close()
