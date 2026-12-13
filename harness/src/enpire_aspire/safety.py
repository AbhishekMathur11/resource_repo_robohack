"""Motion limits and program validation. Policies never edit this module (it is in every task contract)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from enpire_aspire.contracts import GRIPPER_COLUMNS, JOINT_COLUMNS, ActionChunk, PhaseProgram


@dataclass(frozen=True)
class YamLimits:
    # BluPe's gateway rejects joint steps over 9 degrees at 10 Hz; stay at or under it client-side.
    max_step_deg: float = 9.0
    joint_min_rad: tuple[float, ...] | None = None
    joint_max_rad: tuple[float, ...] | None = None


def downsample(chunk: ActionChunk, cadence_hz: float) -> np.ndarray:
    """Keep every k-th row. 30 rows at 30 Hz to 10 Hz keeps rows 3, 6, ..., 30 like the BluPe runner."""
    stride = chunk.hz / cadence_hz
    k = int(round(stride))
    if k < 1 or abs(stride - k) > 1e-6:
        raise ValueError(f"chunk rate {chunk.hz} Hz is not an integer multiple of {cadence_hz} Hz")
    rows = chunk.actions[k - 1 :: k]
    if len(rows) == 0:
        raise ValueError(f"chunk of {len(chunk.actions)} rows is shorter than one {cadence_hz} Hz step")
    return rows


def clamp_steps(
    start: np.ndarray,
    waypoints: np.ndarray,
    limits: YamLimits,
    *,
    joint_columns: list[int] = JOINT_COLUMNS,
    gripper_columns: list[int] = GRIPPER_COLUMNS,
    gripper_range: tuple[float, float] = (0.0, 1.0),
    max_step: float | None = None,
) -> tuple[np.ndarray, int]:
    """Scale any over-limit step down along its own direction. Returns the safe rows and how many were cut.

    Defaults are the YAM layout in radians. Pass the columns, gripper range and ``max_step`` (in the
    joint units of the vector) for other robots.
    """
    max_rad = math.radians(limits.max_step_deg) if max_step is None else max_step
    out = np.array(waypoints, dtype=np.float64, copy=True)
    previous = np.asarray(start, dtype=np.float64).copy()
    clipped = 0
    for row in out:
        delta = row[joint_columns] - previous[joint_columns]
        largest = float(np.max(np.abs(delta))) if delta.size else 0.0
        if largest > max_rad:
            row[joint_columns] = previous[joint_columns] + delta * (max_rad / largest)
            clipped += 1
        if limits.joint_min_rad is not None:
            row[joint_columns] = np.maximum(row[joint_columns], limits.joint_min_rad)
        if limits.joint_max_rad is not None:
            row[joint_columns] = np.minimum(row[joint_columns], limits.joint_max_rad)
        row[gripper_columns] = np.clip(row[gripper_columns], *gripper_range)
        previous = row
    return out, clipped


@dataclass(frozen=True)
class Workspace:
    low: tuple[float, float, float]
    high: tuple[float, float, float]

    def contains(self, point) -> bool:
        return all(lo <= float(v) <= hi for v, lo, hi in zip(point, self.low, self.high, strict=True))


_PHASE_KEYS = {"name", "seconds", "ee_pos", "ee_quat", "preset", "gripper", "hand", "carry", "drive", "slide"}


def validate_program(
    program: PhaseProgram,
    *,
    engagements: set[str] | None = None,
    workspace: Workspace | None = None,
    max_phase_seconds: float = 20.0,
    max_phases: int = 40,
) -> list[str]:
    """Return every problem found. An empty list means the program may run."""
    errors: list[str] = []
    if not program.phases:
        return ["program has no phases"]
    if len(program.phases) > max_phases:
        errors.append(f"{len(program.phases)} phases exceeds the limit of {max_phases}")
    for index, phase in enumerate(program.phases):
        label = f"phase {index} ({phase.get('name', '?')})"
        unknown = set(phase) - _PHASE_KEYS
        if unknown:
            errors.append(f"{label}: unknown keys {sorted(unknown)}")
        if not isinstance(phase.get("name"), str) or not phase.get("name"):
            errors.append(f"{label}: needs a name")
        seconds = phase.get("seconds")
        if not isinstance(seconds, (int, float)) or not 0 < float(seconds) <= max_phase_seconds:
            errors.append(f"{label}: seconds must be in (0, {max_phase_seconds}]")
        ee_pos = phase.get("ee_pos")
        if ee_pos is not None:
            if len(ee_pos) != 3 or not all(math.isfinite(float(v)) for v in ee_pos):
                errors.append(f"{label}: ee_pos must be 3 finite numbers")
            elif workspace is not None and not workspace.contains(ee_pos):
                errors.append(f"{label}: ee_pos {list(ee_pos)} is outside the workspace")
        ee_quat = phase.get("ee_quat")
        if ee_quat is not None:
            norm = math.sqrt(sum(float(v) ** 2 for v in ee_quat)) if len(ee_quat) == 4 else 0.0
            if abs(norm - 1.0) > 1e-3:
                errors.append(f"{label}: ee_quat must be a unit quaternion (w, x, y, z)")
        gripper = phase.get("gripper")
        if gripper is not None and not isinstance(gripper, (int, float)):
            errors.append(f"{label}: gripper must be a number")
        for key in ("carry", "drive", "slide"):
            names = phase.get(key)
            if names is None:
                continue
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                errors.append(f"{label}: {key} must be a list of engagement names")
            elif engagements is not None and set(names) - engagements:
                errors.append(f"{label}: {key} names unknown engagements {sorted(set(names) - engagements)}")
    return errors
