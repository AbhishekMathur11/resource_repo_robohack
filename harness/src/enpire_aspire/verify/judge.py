"""Claude vision judge: camera frames plus the task rubric in, a structured verdict out.

The judge is part of the environment contract. Policy code must not import or change it.
"""

from __future__ import annotations

import base64
from typing import Literal

from pydantic import BaseModel, Field

from enpire_aspire.contracts import Observation, VerificationResult
from enpire_aspire.imaging import encode_jpeg
from enpire_aspire.tasks import TaskSpec

DEFAULT_MODEL = "claude-opus-5-5"


class Verdict(BaseModel):
    success: bool
    score: float = Field(description="0.0 to 1.0 progress toward the rubric")
    failure_mode: str = Field(description="'none' on success, otherwise one of the listed failure modes")
    reason: str = Field(description="One or two sentences citing what is visible in the frames")
    confidence: Literal["low", "medium", "high"]


def build_prompt(task: TaskSpec) -> str:
    modes = ", ".join(task.failure_modes) or "other"
    return (
        "You are the success detector for a robot manipulation trial. Judge only what the camera frames "
        "show; do not assume anything happened off-camera.\n\n"
        f"Task: {task.instruction}\n"
        f"Success rubric: {task.success_rubric}\n"
        f"Failure modes (pick exactly one when the trial failed): {modes}\n\n"
        "If the frames do not show enough to decide, set success to false, confidence to low, and say "
        "what is missing in the reason."
    )


class ClaudeJudge:
    def __init__(
        self, task: TaskSpec, *, model: str = DEFAULT_MODEL, cameras=("top", "left", "right"), client=None
    ):
        import anthropic

        self.task = task
        self.model = model
        self.cameras = cameras
        self.client = client or anthropic.Anthropic()
        self.prompt = build_prompt(task)

    def judge(self, images: dict[str, bytes]) -> Verdict | None:
        content: list[dict] = []
        for role in self.cameras:
            if role not in images:
                continue
            content.append({"type": "text", "text": f"Camera: {role}"})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(images[role]).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": self.prompt})
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=16000,
            messages=[{"role": "user", "content": content}],
            output_format=Verdict,
        )
        if response.stop_reason == "refusal":
            return None
        return response.parsed_output

    def __call__(self, observation: Observation) -> VerificationResult:
        frames = {role: encode_jpeg(image, size=None) for role, image in observation.images.items()}
        verdict = self.judge(frames)
        if verdict is None:
            return VerificationResult(
                success=False,
                score=0.0,
                reason="judge_refused",
                metrics={"failure_mode": "judge_refused", "needs_human": True},
            )
        return VerificationResult(
            success=verdict.success,
            score=max(0.0, min(1.0, verdict.score)),
            reason=verdict.reason,
            metrics={
                "failure_mode": "none" if verdict.success else verdict.failure_mode,
                "confidence": verdict.confidence,
                "judge_model": self.model,
                "needs_human": verdict.confidence == "low",
            },
        )
