"""Operator verdict at the terminal. Use when the judge is unsure or as ground truth for judge accuracy."""

from __future__ import annotations

from collections.abc import Callable

from enpire_aspire.contracts import Observation, VerificationResult
from enpire_aspire.tasks import TaskSpec


class HumanVerifier:
    def __init__(self, task: TaskSpec, ask: Callable[[str], str] = input):
        self.task = task
        self.ask = ask

    def __call__(self, observation: Observation | None = None) -> VerificationResult:
        answer = self.ask(
            f"[ea] {self.task.success_rubric or self.task.instruction}\n     Success? [y/n] "
        ).strip()
        success = answer.lower().startswith("y")
        failure = "none"
        if not success:
            modes = self.task.failure_modes or ["other"]
            listing = "  ".join(f"{i}={m}" for i, m in enumerate(modes))
            pick = self.ask(f"     Failure mode ({listing}): ").strip()
            failure = modes[int(pick)] if pick.isdigit() and int(pick) < len(modes) else (pick or "other")
        return VerificationResult(
            success=success,
            score=1.0 if success else 0.0,
            reason="operator",
            metrics={"failure_mode": failure, "verifier": "human"},
        )
