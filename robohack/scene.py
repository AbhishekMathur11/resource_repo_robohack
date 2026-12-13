"""Turn a cell bundle into an Isaac Lab InteractiveScene."""

from __future__ import annotations

import copy
import importlib
import re

from robohack.compound import write_compound
from robohack.geom import expand_parts
from robohack.load import GENERATED
from robohack.physics import make_material

_ASSETS = {
    "franka_panda": ("isaaclab_assets.robots.franka", "FRANKA_PANDA_CFG"),
    "ur10e": ("isaaclab_assets.robots.universal_robots", "UR10e_CFG"),
    "ur10": ("isaaclab_assets.robots.universal_robots", "UR10_CFG"),
    "shadow_hand": ("isaaclab_assets.robots.shadow_hand", "SHADOW_HAND_CFG"),
}

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"Prim name '{name}' must be a python identifier")
    return name


def _cfg_fields(cfg_cls) -> set[str]:
    return set(getattr(cfg_cls, "__dataclass_fields__", {}))


def _filter(cfg_cls, values: dict):
    allowed = _cfg_fields(cfg_cls)
    return cfg_cls(**{key: value for key, value in values.items() if key in allowed})


def _rigid_props(prim: dict):
    try:
        from isaaclab_physx.sim.schemas.schemas_cfg import PhysxRigidBodyPropertiesCfg as cfg_cls
    except ImportError:
        import isaaclab.sim as sim_utils

        cfg_cls = sim_utils.RigidBodyPropertiesCfg
    kinematic = bool(prim.get("kinematic", False))
    values = {
        "kinematic_enabled": kinematic,
        "disable_gravity": kinematic or bool(prim.get("disable_gravity", False)),
        "solver_position_iteration_count": int(prim.get("solver_position_iterations", 16 if kinematic else 32)),
        "solver_velocity_iteration_count": int(prim.get("solver_velocity_iterations", 1)),
        "max_depenetration_velocity": float(prim.get("max_depenetration_velocity", 5.0 if kinematic else 1.0)),
        "linear_damping": float(prim.get("linear_damping", 0.0 if kinematic else 0.08)),
        "angular_damping": float(prim.get("angular_damping", 0.0 if kinematic else 0.08)),
        "sleep_threshold": float(prim.get("sleep_threshold", 1.0e-4)),
        "enable_gyroscopic_forces": not kinematic,
    }
    return _filter(cfg_cls, values)


def _collision_props(prim: dict):
    try:
        from isaaclab_physx.sim.schemas.schemas_cfg import PhysxCollisionPropertiesCfg as cfg_cls
    except ImportError:
        import isaaclab.sim as sim_utils

        cfg_cls = sim_utils.CollisionPropertiesCfg
    values = {
        "contact_offset": float(prim.get("contact_offset", 0.002 if prim.get("kinematic", False) else 0.001)),
        "rest_offset": float(prim.get("rest_offset", 0.0)),
    }
    if prim.get("collision") is False:
        values["collision_enabled"] = False
    return _filter(cfg_cls, values)


def _visual(prim: dict):
    import isaaclab.sim as sim_utils

    color = tuple(float(channel) for channel in prim.get("color", [0.45, 0.47, 0.50]))
    return sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5, metallic=0.2)


def _material(prim: dict, materials: dict):
    pairs = materials["pairs"]
    name = prim.get("material", materials.get("default", "epoxy_floor"))
    if name not in pairs:
        raise KeyError(f"Material '{name}' is not in configs/materials.yaml")
    return make_material(pairs[name], materials.get("combine", "multiply"))


def _pose(prim: dict) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    position = tuple(float(v) for v in prim["position"])
    rotation = prim.get("rotation", [0.0, 0.0, 0.0, 1.0])
    if len(rotation) != 4:
        raise ValueError(f"{prim.get('name')} rotation must be xyzw")
    return position, tuple(float(v) for v in rotation)


def _spawn_primitive(prim: dict, materials: dict):
    import isaaclab.sim as sim_utils

    shared = dict(
        rigid_props=_rigid_props(prim),
        mass_props=sim_utils.MassPropertiesCfg(mass=float(prim.get("mass", 1.0 if prim.get("kinematic") else 0.2))),
        collision_props=_collision_props(prim),
        physics_material=_material(prim, materials),
        visual_material=_visual(prim),
        activate_contact_sensors=not bool(prim.get("kinematic", False)),
    )
    shape = prim["shape"]
    if shape == "cuboid":
        size = tuple(float(v) for v in prim["size"])
        return sim_utils.CuboidCfg(size=size, **shared)
    if shape == "cylinder":
        return sim_utils.CylinderCfg(
            radius=float(prim["radius"]),
            height=float(prim["height"]),
            axis=str(prim.get("axis", "Z")).upper(),
            **shared,
        )
    raise ValueError(f"Cannot spawn shape '{shape}'")


def _spawn_compound(prim: dict, materials: dict, usda_path):
    import isaaclab.sim as sim_utils

    return sim_utils.UsdFileCfg(
        usd_path=str(usda_path),
        rigid_props=_rigid_props(prim),
        mass_props=sim_utils.MassPropertiesCfg(mass=float(prim.get("mass", 0.1))),
        collision_props=_collision_props(prim),
        physics_material=_material(prim, materials),
        activate_contact_sensors=not bool(prim.get("kinematic", False)),
    )


def _rigid_object(name: str, spawn, position, rotation):
    from isaaclab.assets import RigidObjectCfg

    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/parts/{name}",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=rotation),
    )


def _load_asset(asset_name: str, fallback: str | None):
    def resolve(name: str):
        module_name, attr = _ASSETS[name]
        module = importlib.import_module(module_name)
        if not hasattr(module, attr):
            raise AttributeError(attr)
        return copy.deepcopy(getattr(module, attr))

    try:
        return resolve(asset_name)
    except (AttributeError, KeyError, ModuleNotFoundError):
        if not fallback:
            raise
        print(f"[robohack] Asset '{asset_name}' is unavailable, using '{fallback}'.")
        return resolve(fallback)


def _tune_articulation(cfg, spec: dict) -> None:
    iterations = int(spec.get("solver_position_iterations", 32))
    spawn = cfg.spawn
    if getattr(spawn, "rigid_props", None) is not None:
        spawn.rigid_props.disable_gravity = bool(spec.get("disable_gravity", True))
        if hasattr(spawn.rigid_props, "solver_position_iteration_count"):
            spawn.rigid_props.solver_position_iteration_count = iterations
        if hasattr(spawn.rigid_props, "solver_velocity_iteration_count"):
            spawn.rigid_props.solver_velocity_iteration_count = 1
        if hasattr(spawn.rigid_props, "max_depenetration_velocity"):
            spawn.rigid_props.max_depenetration_velocity = float(spec.get("max_depenetration_velocity", 5.0))
    if getattr(spawn, "articulation_props", None) is not None:
        spawn.articulation_props.solver_position_iteration_count = iterations
        spawn.articulation_props.solver_velocity_iteration_count = 1
    if hasattr(spawn, "activate_contact_sensors"):
        spawn.activate_contact_sensors = True
    gains = spec.get("actuator_gains") or {}
    for group, gain in gains.items():
        actuator = cfg.actuators[group]
        if "stiffness" in gain:
            actuator.stiffness = float(gain["stiffness"])
        if "damping" in gain:
            actuator.damping = float(gain["damping"])


def _prepare_articulation(spec: dict, prim_name: str):
    cfg = _load_asset(spec["asset"], spec.get("fallback_asset"))
    cfg.prim_path = "{ENV_REGEX_NS}/" + prim_name
    cfg.init_state.pos = tuple(float(v) for v in spec.get("base_pos", (0.0, 0.0, 0.0)))
    cfg.init_state.rot = tuple(float(v) for v in spec.get("base_rot", (0.0, 0.0, 0.0, 1.0)))
    joint_pos = dict(cfg.init_state.joint_pos)
    joint_pos.update(spec.get("joint_pos") or {})
    cfg.init_state.joint_pos = joint_pos
    _tune_articulation(cfg, spec)
    return cfg


def _tool_spec(tool: dict) -> dict:
    spec = {
        "name": tool["name"],
        "kinematic": True,
        "mass": float(tool.get("mass", 0.15)),
        "material": tool.get("material", "screw_steel"),
        "color": tool.get("color", [0.75, 0.76, 0.78]),
        "position": tool.get("position", [0.3, 0.0, 1.2]),
        "rotation": tool.get("rotation", [0.0, 0.0, 0.0, 1.0]),
        "contact_offset": tool.get("contact_offset", 0.001),
        "rest_offset": 0.0,
        "solver_position_iterations": 16,
        "max_depenetration_velocity": 1.0,
        "shapes": tool["shapes"],
        "disable_gravity": True,
    }
    return spec


def _disable_joint(prim) -> None:
    """Author an override on a referenced joint. RemovePrim does not touch the payload."""
    from pxr import UsdPhysics

    prim.SetActive(False)
    joint = UsdPhysics.Joint(prim)
    enabled = joint.GetJointEnabledAttr()
    if enabled.IsValid():
        enabled.Set(False)
    else:
        joint.CreateJointEnabledAttr(False)
    exclude = joint.GetExcludeFromArticulationAttr()
    if exclude.IsValid():
        exclude.Set(True)
    else:
        joint.CreateExcludeFromArticulationAttr(True)


def _drop_open_ee_joint() -> None:
    """Stop two world-snaps that close the Kit window.

    UR10e's ee_joint names wrist_3 and then leaves the other body empty, so PhysX
    yanks the wrist. Shadow's rootJoint welds the palm to the world, and the demo
    writes that palm onto the moving flange. The weld lets go the moment the arm
    moves. The UR base weld (root_joint under the arm) stays.
    """
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import UsdPhysics

    stage = get_current_stage()
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):
            continue
        path = str(prim.GetPath())
        name = prim.GetName()
        joint = UsdPhysics.Joint(prim)
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        broken_flange = name == "ee_joint" and (not body0 or not body1)
        hand_world_weld = name == "rootJoint" and "/hand/" in path and (not body0 or not body1)
        if not broken_flange and not hand_world_weld:
            continue
        _disable_joint(prim)
        state = "inactive" if not prim.IsActive() else "STILL ACTIVE"
        print(f"[robohack] Disabled {path} ({state}).")


def build_scene(bundle: dict, num_envs: int, env_spacing: float):
    """Create the InteractiveScene and a small handle the demo uses to find bodies."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass

    cell = bundle["cell"]
    robot = bundle["robot"]
    materials = bundle["materials"]
    entities = {}

    floor = materials["pairs"][materials.get("default", "epoxy_floor")]
    entities["ground"] = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            color=(0.12, 0.12, 0.13),
            physics_material=make_material(floor, materials.get("combine", "multiply")),
        ),
    )

    entities["robot"] = _prepare_articulation(robot, "robot")
    hand = robot.get("hand")
    if hand:
        hand_spec = dict(hand)
        hand_spec.setdefault("base_pos", [0.45, 0.0, 1.15])
        hand_spec.setdefault("base_rot", hand.get("offset_quat", [0.0, 0.0, 0.0, 1.0]))
        hand_spec.setdefault("disable_gravity", True)
        entities["hand"] = _prepare_articulation(hand_spec, "hand")

    for prim in expand_parts(cell["parts"]):
        name = _check_name(prim["name"])
        position, rotation = _pose(prim)
        entities[name] = _rigid_object(name, _spawn_primitive(prim, materials), position, rotation)

    for compound in cell["compounds"]:
        name = _check_name(compound["name"])
        usda = write_compound(GENERATED / f"{bundle['name']}_{name}.usda", compound)
        position, rotation = _pose(compound)
        entities[name] = _rigid_object(name, _spawn_compound(compound, materials, usda), position, rotation)

    tool = robot.get("tool")
    if tool:
        spec = _tool_spec(tool)
        name = _check_name(spec["name"])
        usda = write_compound(GENERATED / f"{bundle['name']}_{name}.usda", spec)
        position, rotation = _pose(spec)
        entities[name] = _rigid_object(name, _spawn_compound(spec, materials, usda), position, rotation)

    entities["dome_light"] = AssetBaseCfg(
        prim_path="/World/dome_light",
        spawn=sim_utils.DomeLightCfg(intensity=2800.0, color=(0.86, 0.88, 0.90)),
    )

    namespace = {"__annotations__": {}}
    for name, cfg in entities.items():
        namespace["__annotations__"][name] = type(cfg)
        namespace[name] = cfg
    scene_cls = configclass(type("CellSceneCfg", (InteractiveSceneCfg,), namespace))
    scene_cfg = scene_cls(num_envs=num_envs, env_spacing=env_spacing)
    scene = InteractiveScene(scene_cfg)
    _drop_open_ee_joint()
    handle = {
        "ee_body": robot["ee_body"],
        "arm_joints": robot["arm_joints"],
        "arm_joint_order": robot.get("arm_joint_order") or [],
        "gripper_joints": robot.get("gripper_joints"),
        "tool": tool,
        "hand": hand,
        "cell": cell,
    }
    return scene, handle
