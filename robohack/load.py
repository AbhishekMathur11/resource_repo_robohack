"""Load cell, robot, material, and physics YAML. No Isaac Lab imports."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
GENERATED = ROOT / "assets" / "generated"


def load_yaml(path: Path) -> dict:
    with path.open() as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{path} must be a mapping, got {type(data).__name__}")
    return data


def list_cells() -> list[str]:
    return sorted(path.stem for path in (CONFIG / "cells").glob("*.yaml"))


def _as_list(value) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"expected a list, got {type(value).__name__}")
    return value


def load_cell(name: str) -> dict:
    """Return one bundle: cell, robot, materials, physics, paths."""
    cell_path = CONFIG / "cells" / f"{name}.yaml"
    if not cell_path.is_file():
        known = ", ".join(list_cells()) or "(none)"
        raise FileNotFoundError(f"Unknown cell '{name}'. Known cells: {known}")

    cell = load_yaml(cell_path)
    parts: list = []
    compounds: list = []
    for rel in _as_list(cell.get("include")):
        included = load_yaml(CONFIG / rel)
        parts.extend(_as_list(included.get("parts")))
        compounds.extend(_as_list(included.get("compounds")))
    parts.extend(_as_list(cell.get("parts")))
    compounds.extend(_as_list(cell.get("compounds")))
    cell["parts"] = parts
    cell["compounds"] = compounds

    robot_rel = cell.get("robot")
    if not robot_rel:
        raise KeyError(f"{cell_path} is missing 'robot'")
    robot = load_yaml(CONFIG / robot_rel)

    materials = load_yaml(CONFIG / "materials.yaml")
    physics = load_yaml(CONFIG / "physics.yaml")
    override = cell.get("physics_override") or {}
    if not isinstance(override, dict):
        raise TypeError("physics_override must be a mapping")
    physics.update(override)

    return {
        "name": name,
        "cell": cell,
        "robot": robot,
        "materials": materials,
        "physics": physics,
        "cell_path": cell_path,
    }
