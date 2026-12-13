"""Validate YAML, expand fixtures, and write compound USDA without launching Isaac Sim."""

from __future__ import annotations

from robohack.compound import write_compound
from robohack.geom import expand_parts
from robohack.load import GENERATED, list_cells, load_cell

_REQUIRED = ("robot", "demo", "engagement", "camera", "parts")


def _names(bundle) -> set[str]:
    cell = bundle["cell"]
    names = {part["name"] for part in cell["parts"]}
    names.update(compound["name"] for compound in cell["compounds"])
    tool = bundle["robot"].get("tool")
    if tool:
        names.add(tool["name"])
    return names


def _check_bundle(name: str) -> None:
    bundle = load_cell(name)
    cell = bundle["cell"]
    for key in _REQUIRED:
        if key not in cell:
            raise SystemExit(f"{name}: missing '{key}'")
    materials = bundle["materials"]["pairs"]
    prims = expand_parts(cell["parts"])
    for prim in prims:
        material = prim.get("material")
        if material and material not in materials:
            raise SystemExit(f"{name}: material '{material}' is not defined")
    for compound in cell["compounds"]:
        material = compound.get("material")
        if material and material not in materials:
            raise SystemExit(f"{name}: material '{material}' is not defined")
        usda = write_compound(GENERATED / f"{name}_{compound['name']}.usda", compound)
        if usda.stat().st_size < 50:
            raise SystemExit(f"{name}: empty USDA for {compound['name']}")
    tool = bundle["robot"].get("tool")
    if tool:
        write_compound(GENERATED / f"{name}_{tool['name']}.usda", {**tool, "kinematic": True, "mass": 0.1})
    known = _names(bundle)
    expanded = {prim["name"] for prim in prims}
    for eng_name, spec in cell["engagement"].items():
        part = spec["part"]
        if part not in known and part not in expanded:
            raise SystemExit(f"{name}: engagement '{eng_name}' part '{part}' is not in the cell")
        if spec["type"] not in {"carry", "screw", "slide"}:
            raise SystemExit(f"{name}: engagement '{eng_name}' has unknown type '{spec['type']}'")
    if not cell["demo"]["phases"]:
        raise SystemExit(f"{name}: demo has no phases")
    robot = bundle["robot"]
    for key in ("asset", "ee_body", "arm_joints"):
        if key not in robot:
            raise SystemExit(f"{name}: robot file missing '{key}'")
    print(
        f"[ok] {name}: {len(prims)} prims, {len(cell['compounds'])} compounds, "
        f"{len(cell['demo']['phases'])} phases"
    )


def main() -> None:
    cells = list_cells()
    if not cells:
        raise SystemExit("No cells found in configs/cells")
    for name in cells:
        _check_bundle(name)
    print(f"[ok] {len(cells)} cells")


if __name__ == "__main__":
    main()
