"""Rig file: where the leaders and followers are, and which retarget map to use."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from enpire_aspire.tasks import repo_root
from enpire_aspire.teleop.retarget import BimanualRetarget


@dataclass
class Rig:
    leader: dict[str, Any] = field(default_factory=dict)
    follower: dict[str, Any] = field(default_factory=dict)
    retarget: str = "harness/teleop/retarget.yaml"
    hz: float = 30.0
    path: Path | None = None

    def retarget_path(self) -> Path:
        path = Path(self.retarget)
        return path if path.is_absolute() else repo_root() / path

    def load_retarget(self) -> BimanualRetarget:
        path = self.retarget_path()
        return BimanualRetarget.load(path) if path.exists() else BimanualRetarget()


def load_rig(path: str | Path) -> Rig:
    file = Path(path)
    if not file.is_absolute() and not file.exists():
        file = repo_root() / file
    data = yaml.safe_load(file.read_text()) or {}
    return Rig(**data, path=file)


def make_leader(rig: Rig):
    from enpire_aspire.teleop.devices import EnpireYamLeader

    return EnpireYamLeader(**rig.leader)


def make_follower(rig: Rig):
    from enpire_aspire.teleop.devices import LeRobotBiSO101

    return LeRobotBiSO101(**rig.follower)
