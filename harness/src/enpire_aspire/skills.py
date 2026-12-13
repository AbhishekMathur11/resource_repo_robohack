"""ASPIRE-style skill library: versioned phase programs plus the lessons learned while improving them.

Layout::

    skills/<task>/v<N>/program.yaml   the policy
    skills/<task>/v<N>/meta.json      parent, hypothesis, status, eval history
    skills/<task>/lessons.jsonl       validated and rejected fixes, fed back to the proposer
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from enpire_aspire.contracts import PhaseProgram
from enpire_aspire.policies.phase_program import load_program, save_program

STATUSES = ("baseline", "candidate", "validated", "rejected")


class SkillLibrary:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def task_dir(self, task: str) -> Path:
        return self.root / task

    def versions(self, task: str) -> list[str]:
        folder = self.task_dir(task)
        if not folder.is_dir():
            return []
        found = [p.name for p in folder.iterdir() if p.is_dir() and p.name[1:].isdigit() and p.name[0] == "v"]
        return sorted(found, key=lambda name: int(name[1:]))

    def meta(self, task: str, version: str) -> dict[str, Any]:
        path = self.task_dir(task) / version / "meta.json"
        return json.loads(path.read_text()) if path.exists() else {"version": version, "status": "baseline"}

    def _write_meta(self, task: str, version: str, meta: dict[str, Any]) -> None:
        path = self.task_dir(task) / version / "meta.json"
        path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")

    def resolve(self, task: str, version: str = "best") -> str:
        versions = self.versions(task)
        if not versions:
            raise KeyError(f"no skills for task '{task}' under {self.root}; run `ea skills seed`")
        if version == "best":
            return self.best(task)
        if version == "latest":
            return versions[-1]
        if version not in versions:
            raise KeyError(f"task '{task}' has no version '{version}' (have {versions})")
        return version

    def load(self, task: str, version: str = "best") -> PhaseProgram:
        resolved = self.resolve(task, version)
        program = load_program(self.task_dir(task) / resolved / "program.yaml")
        program.name = f"{task}/{resolved}"
        return program

    def add(
        self,
        task: str,
        program: PhaseProgram,
        *,
        parent: str | None,
        hypothesis: str,
        status: str = "candidate",
    ) -> str:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        versions = self.versions(task)
        version = f"v{int(versions[-1][1:]) + 1}" if versions else "v0"
        save_program(
            PhaseProgram(phases=program.phases, name=f"{task}/{version}"),
            self.task_dir(task) / version / "program.yaml",
        )
        self._write_meta(
            task,
            version,
            {
                "version": version,
                "parent": parent,
                "hypothesis": hypothesis,
                "status": status,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "evals": [],
            },
        )
        return version

    def record_eval(self, task: str, version: str, summary: dict[str, Any]) -> None:
        meta = self.meta(task, version)
        meta.setdefault("evals", []).append(summary)
        self._write_meta(task, version, meta)

    def set_status(self, task: str, version: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        meta = self.meta(task, version)
        meta["status"] = status
        self._write_meta(task, version, meta)

    def best(self, task: str) -> str:
        """Highest-rate validated version; otherwise the newest baseline; otherwise v0."""
        versions = self.versions(task)
        validated = []
        for version in versions:
            meta = self.meta(task, version)
            if meta.get("status") == "validated" and meta.get("evals"):
                validated.append((meta["evals"][-1].get("rate", 0.0), int(version[1:]), version))
        if validated:
            return max(validated)[2]
        baselines = [v for v in versions if self.meta(task, v).get("status") == "baseline"]
        return baselines[-1] if baselines else versions[0]

    def lessons(self, task: str) -> list[dict[str, Any]]:
        path = self.task_dir(task) / "lessons.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def add_lesson(self, task: str, lesson: dict[str, Any]) -> None:
        path = self.task_dir(task) / "lessons.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(lesson, sort_keys=True) + "\n")

    def seed_from_cell(self, task: str, cell: str, repo: Path) -> str:
        """Copy a cell's YAML demo phases in as the v0 baseline."""
        if self.versions(task):
            raise FileExistsError(f"task '{task}' already has skills; refusing to overwrite")
        data = yaml.safe_load((repo / "configs" / "cells" / f"{cell}.yaml").read_text())
        program = PhaseProgram(phases=data["demo"]["phases"], name=f"{task}/v0")
        return self.add(
            task,
            program,
            parent=None,
            hypothesis=f"open-loop demo from configs/cells/{cell}.yaml",
            status="baseline",
        )
