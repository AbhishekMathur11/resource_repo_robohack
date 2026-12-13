"""Proposers turn evidence from the last evaluation into one falsifiable hypothesis and a new program."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, Field

from enpire_aspire.contracts import PhaseProgram
from enpire_aspire.policies.phase_program import load_program

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class ProposalContext:
    task: str
    instruction: str
    program: PhaseProgram
    summary: dict[str, Any]
    failed_trials: list[dict[str, Any]]
    lessons: list[dict[str, Any]] = field(default_factory=list)
    engagements: list[str] = field(default_factory=list)


@dataclass
class Proposal:
    hypothesis: str
    program: PhaseProgram


class Proposer(Protocol):
    def propose(self, context: ProposalContext) -> Proposal: ...


class ScriptedProposer:
    """Applies a function to the program. For tests and for hand-written sweeps."""

    def __init__(self, edit: Callable[[PhaseProgram], PhaseProgram], hypothesis: str):
        self.edit, self.hypothesis = edit, hypothesis

    def propose(self, context: ProposalContext) -> Proposal:
        return Proposal(self.hypothesis, self.edit(context.program))


class FileProposer:
    """Human or coding-agent in the loop: reads a program another agent wrote to disk."""

    def __init__(self, path: str | Path, hypothesis: str):
        self.path, self.hypothesis = Path(path), hypothesis

    def propose(self, context: ProposalContext) -> Proposal:
        return Proposal(self.hypothesis, load_program(self.path))


class HandTarget(BaseModel):
    joint: str
    value: float


class PhaseModel(BaseModel):
    name: str
    seconds: float
    ee_pos: list[float] | None = None
    ee_quat: list[float] | None = None
    preset: list[float] | None = None
    gripper: float | None = None
    carry: list[str] | None = None
    drive: list[str] | None = None
    slide: list[str] | None = None
    hand: list[HandTarget] | None = None


class ProposalModel(BaseModel):
    hypothesis: str = Field(
        description="One falsifiable sentence: what change, and which failure it should fix"
    )
    phases: list[PhaseModel]


def _phase_dict(phase: PhaseModel) -> dict[str, Any]:
    data = phase.model_dump(exclude_none=True)
    if "hand" in data:
        data["hand"] = {item["joint"]: item["value"] for item in data["hand"]}
    return data


SYSTEM = """You improve robot phase programs for an industrial assembly cell.
A phase program is a list of phases. Each phase moves the end effector to ee_pos (metres, world frame)
with orientation ee_quat (w, x, y, z) over `seconds`, sets the gripper, and lists which engagements are
active: carry (part follows the tool once inside its capture radius), drive (screw advances), slide.

Rules:
- Change the policy only. The scene, the success check and the safety limits are fixed.
- Make the smallest change that tests one hypothesis. Keep phase names stable when you can.
- Use only these engagement names: {engagements}.
- Positions must be finite and near the existing ones; never move more than 5 cm from any existing waypoint.
- Insertions usually fail on lateral error. Approach along the seat axis, and consider a short search
  (small lateral offsets while pressing) before giving up.
"""


class ClaudeProposer:
    def __init__(self, model: str = DEFAULT_MODEL, client=None):
        import anthropic

        self.model = model
        self.client = client or anthropic.Anthropic()

    def propose(self, context: ProposalContext) -> Proposal:
        evidence = {
            "task": context.task,
            "instruction": context.instruction,
            "last_eval": context.summary,
            "failed_trials": context.failed_trials[:8],
            "lessons_so_far": context.lessons[-12:],
        }
        prompt = (
            "Current program:\n```yaml\n"
            + yaml.safe_dump(context.program.phases, sort_keys=False)
            + "```\n\nEvidence:\n```yaml\n"
            + yaml.safe_dump(evidence, sort_keys=False, default_flow_style=None)
            + "```\n\nPropose the next program."
        )
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM.format(engagements=", ".join(context.engagements) or "(see program)"),
            messages=[{"role": "user", "content": prompt}],
            output_format=ProposalModel,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"proposer returned no program (stop_reason={response.stop_reason})")
        parsed = response.parsed_output
        program = PhaseProgram(
            phases=[_phase_dict(p) for p in parsed.phases], name=f"{context.task}/proposed"
        )
        return Proposal(parsed.hypothesis, program)
