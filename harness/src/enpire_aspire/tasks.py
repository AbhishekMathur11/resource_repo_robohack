"""Task specs and repository paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

TASK_PACKAGE = "enpire_aspire.tasks_data"


def repo_root(start: Path | None = None) -> Path:
    """The robohack checkout: EA_REPO_ROOT, else the nearest parent holding configs/cells."""
    override = os.environ.get("EA_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "cells").is_dir() and (candidate / "harness").is_dir():
            return candidate
    return here


def harness_dir(root: Path | None = None) -> Path:
    base = root or repo_root()
    return base / "harness" if (base / "harness").is_dir() else base


@dataclass
class TaskSpec:
    name: str
    env: str  # mock_cell | mock_yam | isaac_cell | blupe_yam
    instruction: str
    max_steps: int = 1
    trials: int = 20
    seed_base: int = 1000
    holdout_seed_base: int = 9000
    failure_modes: list[str] = field(default_factory=list)
    success_rubric: str = ""
    reset_instructions: str = ""
    contract_files: list[str] = field(default_factory=list)
    env_args: dict[str, Any] = field(default_factory=dict)
    verifier: str = "env"  # env | claude_judge | human

    def seeds(self, n: int | None = None) -> list[int]:
        return [self.seed_base + i for i in range(n or self.trials)]

    def holdout_seeds(self, n: int | None = None) -> list[int]:
        return [self.holdout_seed_base + i for i in range(n or self.trials)]


def list_tasks() -> list[str]:
    return sorted(
        entry.name.removesuffix(".yaml")
        for entry in resources.files(TASK_PACKAGE).iterdir()
        if entry.name.endswith(".yaml")
    )


def load_task(name_or_path: str) -> TaskSpec:
    path = Path(name_or_path)
    if path.suffix in {".yaml", ".yml"} and path.exists():
        text = path.read_text()
    else:
        resource = resources.files(TASK_PACKAGE) / f"{name_or_path}.yaml"
        if not resource.is_file():
            raise KeyError(f"unknown task '{name_or_path}'. Known: {', '.join(list_tasks())}")
        text = resource.read_text()
    data = yaml.safe_load(text) or {}
    known = set(TaskSpec.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"task '{name_or_path}' has unknown keys {sorted(unknown)}")
    return TaskSpec(**data)
