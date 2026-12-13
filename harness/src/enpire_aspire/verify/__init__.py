"""Verifiers for environments that cannot score themselves (the real YAM)."""

from __future__ import annotations

from enpire_aspire.tasks import TaskSpec


def make_verifier(task: TaskSpec, kind: str | None = None):
    kind = kind or task.verifier
    if kind == "claude_judge":
        from enpire_aspire.verify.judge import ClaudeJudge

        return ClaudeJudge(task)
    if kind == "human":
        from enpire_aspire.verify.human import HumanVerifier

        return HumanVerifier(task)
    if kind == "env":
        return None
    raise ValueError(f"unknown verifier '{kind}'")
