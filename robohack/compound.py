"""Write a compound rigid body to USDA text. Isaac Lab loads the file later."""

from __future__ import annotations

from pathlib import Path


def _color(values) -> str:
    red, green, blue = (float(v) for v in values)
    return f"({red:.6f}, {green:.6f}, {blue:.6f})"


def _vec3(values) -> str:
    x, y, z = (float(v) for v in values)
    return f"({x:.8f}, {y:.8f}, {z:.8f})"


def write_compound(path: Path, spec: dict) -> Path:
    """Author one Xform rigid with cylinder and cube colliders."""
    name = spec["name"]
    shapes = spec.get("shapes") or []
    if not shapes:
        raise ValueError(f"Compound '{name}' has no shapes")
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{name}"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        f'def Xform "{name}" (',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        ")",
        "{",
        f"    float physics:mass = {float(spec.get('mass', 0.1)):.8f}",
        f"    bool physics:kinematicEnabled = {'true' if spec.get('kinematic') else 'false'}",
        f"    bool physics:rigidBodyEnabled = true",
    ]
    for index, shape in enumerate(shapes):
        lines.extend(_shape_block(index, shape))
    lines.append("}")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def _shape_block(index: int, shape: dict) -> list[str]:
    kind = shape["type"]
    prim = shape.get("name", f"{kind}_{index}")
    translate = _vec3(shape.get("translate", [0.0, 0.0, 0.0]))
    color = _color(shape.get("color", [0.6, 0.6, 0.62]))
    # Scale is applied about the prim origin, then the origin is translated.
    order = (
        '["xformOp:scale", "xformOp:translate"]'
        if kind == "cube"
        else '["xformOp:translate"]'
    )
    common = [
        f"        double3 xformOp:translate = {translate}",
        f"        uniform token[] xformOpOrder = {order}",
        "        bool physics:collisionEnabled = true",
        f"        color3f[] primvars:displayColor = [{color}]",
    ]
    if kind == "cylinder":
        radius = float(shape["radius"])
        height = float(shape["height"])
        axis = str(shape.get("axis", "Z")).upper()
        return [
            f'    def Cylinder "{prim}" (',
            '        prepend apiSchemas = ["PhysicsCollisionAPI"]',
            "    )",
            "    {",
            f"        double radius = {radius:.8f}",
            f"        double height = {height:.8f}",
            f'        uniform token axis = "{axis}"',
            *common,
            "    }",
        ]
    if kind == "cube":
        size = shape["size"]
        if len(size) != 3:
            raise ValueError(f"cube '{prim}' size must have 3 values")
        scale = _vec3(size)
        return [
            f'    def Cube "{prim}" (',
            '        prepend apiSchemas = ["PhysicsCollisionAPI"]',
            "    )",
            "    {",
            "        float size = 1",
            f"        double3 xformOp:scale = {scale}",
            *common,
            "    }",
        ]
    raise ValueError(f"Unsupported compound shape '{kind}'")
