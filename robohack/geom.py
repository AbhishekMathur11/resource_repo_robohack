"""Expand fixture macros into cuboids. Pure Python, no simulator."""

from __future__ import annotations

_AXES = {"x": 0, "y": 1, "z": 2}


def _vec(values, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{name} must be a length-3 list")
    return [float(v) for v in values]


def _add(pos, axis: int, distance: float) -> list[float]:
    out = list(pos)
    out[axis] += distance
    return out


def _inherit(src: dict, name: str, position, size) -> dict:
    kept = {
        "material",
        "color",
        "kinematic",
        "mass",
        "contact_offset",
        "rest_offset",
        "solver_position_iterations",
        "solver_velocity_iterations",
        "max_depenetration_velocity",
        "linear_damping",
        "angular_damping",
        "sleep_threshold",
        "collision",
    }
    prim = {"name": name, "shape": "cuboid", "size": size, "position": position}
    for key in kept:
        if key in src:
            prim[key] = src[key]
    return prim


def expand_part(part: dict) -> list[dict]:
    """Return one or more cuboid/cylinder prims for a YAML part."""
    shape = part.get("shape", "cuboid")
    if shape == "cuboid":
        _vec(part["size"], f"{part.get('name', 'cuboid')}.size")
        _vec(part["position"], f"{part.get('name', 'cuboid')}.position")
        return [dict(part)]
    if shape == "cylinder":
        return [dict(part)]
    if shape == "aperture":
        return _aperture(part)
    if shape == "channel":
        return _channel(part)
    raise ValueError(f"Unsupported shape '{shape}' on '{part.get('name')}'")


def _aperture(part: dict) -> list[dict]:
    """Four walls around a rectangular hole. `opening` is the clear width and height."""
    name = part["name"]
    axis = _AXES[part.get("axis", "z").lower()]
    opening = part["opening"]
    if len(opening) != 2:
        raise ValueError(f"{name}.opening must be [width, height]")
    span = [0, 1, 2]
    span.remove(axis)
    width_axis, height_axis = span
    width, height = float(opening[0]), float(opening[1])
    length = float(part["length"])
    wall = float(part["wall"])
    center = _vec(part["position"], f"{name}.position")

    def size_of(along_length, along_width, along_height):
        size = [0.0, 0.0, 0.0]
        size[axis] = along_length
        size[width_axis] = along_width
        size[height_axis] = along_height
        return size

    specs = [
        (
            f"{name}_neg_w",
            _add(center, width_axis, -(width / 2.0 + wall / 2.0)),
            size_of(length, wall, height),
        ),
        (
            f"{name}_pos_w",
            _add(center, width_axis, width / 2.0 + wall / 2.0),
            size_of(length, wall, height),
        ),
        (
            f"{name}_neg_h",
            _add(center, height_axis, -(height / 2.0 + wall / 2.0)),
            size_of(length, width + 2.0 * wall, wall),
        ),
        (
            f"{name}_pos_h",
            _add(center, height_axis, height / 2.0 + wall / 2.0),
            size_of(length, width + 2.0 * wall, wall),
        ),
    ]
    return [_inherit(part, spec_name, pos, size) for spec_name, pos, size in specs]


def _channel(part: dict) -> list[dict]:
    """A slot: two lips, a back wall, and an optional entrance chamfer.

    The entrance is on the negative side of `depth_axis`. The mouth center is
    `position - depth_axis * depth / 2`.
    """
    name = part["name"]
    depth_axis = _AXES[part.get("depth_axis", "x").lower()]
    gap_axis = _AXES[part["gap_axis"].lower()]
    if depth_axis == gap_axis:
        raise ValueError(f"{name}: depth_axis and gap_axis must differ")
    length_axis = ({0, 1, 2} - {depth_axis, gap_axis}).pop()
    center = _vec(part["position"], f"{name}.position")
    depth = float(part["depth"])
    gap = float(part["gap"])
    length = float(part["length"])
    wall = float(part["wall"])
    chamfer = float(part.get("chamfer", 0.0))

    def size_of(depth_size, length_size, gap_size):
        size = [0.0, 0.0, 0.0]
        size[depth_axis] = depth_size
        size[length_axis] = length_size
        size[gap_axis] = gap_size
        return size

    lips = []
    for sign, tag in ((-1.0, "neg"), (1.0, "pos")):
        lips.append(
            (
                f"{name}_{tag}",
                _add(center, gap_axis, sign * (gap / 2.0 + wall / 2.0)),
                size_of(depth, length, wall),
            )
        )
    if part.get("back", True):
        back_pos = _add(center, depth_axis, depth / 2.0 + wall / 2.0)
        lips.append((f"{name}_back", back_pos, size_of(wall, length, gap + 2.0 * wall)))
    if chamfer > 0.0:
        # Entrance flare: lips sit just outside the mouth, opened by `chamfer`.
        mouth = _add(center, depth_axis, -(depth / 2.0 + chamfer / 2.0))
        for sign, tag in ((-1.0, "neg"), (1.0, "pos")):
            lips.append(
                (
                    f"{name}_chamfer_{tag}",
                    _add(mouth, gap_axis, sign * (gap / 2.0 + chamfer + wall / 2.0)),
                    size_of(chamfer, length, wall),
                )
            )
    return [_inherit(part, spec_name, pos, size) for spec_name, pos, size in lips]


def expand_parts(parts: list[dict]) -> list[dict]:
    prims: list[dict] = []
    for part in parts:
        prims.extend(expand_part(part))
    names = [prim["name"] for prim in prims]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise ValueError(f"Duplicate prim names: {sorted(duplicates)}")
    return prims
