"""Code-as-policy for the robohack cells: a phase program loaded from the skill library."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from enpire_aspire.contracts import PhaseProgram


def load_program(path: str | Path) -> PhaseProgram:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if isinstance(data, list):
        return PhaseProgram(phases=data, name=Path(path).stem)
    return PhaseProgram(
        phases=data["phases"], name=data.get("name", Path(path).stem), meta=data.get("meta") or {}
    )


def save_program(program: PhaseProgram, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(program.to_yaml_dict(), sort_keys=False))
    return target


class PhaseProgramPolicy:
    """Returns its program once; the env runs the whole cycle in one step."""

    def __init__(self, program: PhaseProgram):
        self.program = program
        self.name = program.name

    def reset(self) -> None:
        return None

    def act(self, observation: Any) -> PhaseProgram:
        return self.program

    def close(self) -> None:
        return None
