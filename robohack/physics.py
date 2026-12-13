"""Build an Isaac Lab SimulationCfg from configs/physics.yaml."""

from __future__ import annotations

import dataclasses


def _fields(cfg_cls) -> set[str]:
    if hasattr(cfg_cls, "__dataclass_fields__"):
        return set(cfg_cls.__dataclass_fields__)
    return {field.name for field in dataclasses.fields(cfg_cls)}


def _physx_cfg_cls():
    try:
        from isaaclab_physx.physics import PhysxCfg

        return PhysxCfg
    except ImportError:
        import isaaclab.sim as sim_utils

        return sim_utils.PhysxCfg


def _material_cls():
    try:
        from isaaclab_physx.sim.spawners.materials.physics_materials_cfg import PhysxRigidBodyMaterialCfg

        return PhysxRigidBodyMaterialCfg
    except ImportError:
        import isaaclab.sim as sim_utils

        return sim_utils.RigidBodyMaterialCfg


def make_material(spec: dict, combine: str):
    """One rigid-body material. Unknown keys are dropped so Lab 2.3 and Lab 3 both load."""
    cfg_cls = _material_cls()
    allowed = _fields(cfg_cls)
    values = {
        "static_friction": float(spec.get("static_friction", 0.5)),
        "dynamic_friction": float(spec.get("dynamic_friction", 0.5)),
        "restitution": float(spec.get("restitution", 0.0)),
        "friction_combine_mode": spec.get("friction_combine_mode", combine),
        "restitution_combine_mode": spec.get("restitution_combine_mode", "min"),
    }
    if spec.get("compliant_contact_stiffness") is not None:
        values["compliant_contact_stiffness"] = float(spec["compliant_contact_stiffness"])
        values["compliant_contact_damping"] = float(spec.get("compliant_contact_damping", 0.0))
    return cfg_cls(**{key: value for key, value in values.items() if key in allowed})


def _render_interval(physics: dict) -> int:
    """Physics steps between viewport frames. 120 Hz physics and 30 Hz drawing is 4."""
    dt = float(physics["dt"])
    render_hz = float(physics.get("render_hz", 30.0))
    if render_hz <= 0.0 or dt <= 0.0:
        return 1
    return max(1, int(round((1.0 / render_hz) / dt)))


def _preview_render_cfg(sim_utils):
    """RTX performance preset for a single station on a 12 GB GPU.

    Geometry streaming stays off. With Fabric transform reads it stalls dynamic
    parts and makes the Kit window stop answering the desktop.
    """
    cfg_cls = sim_utils.RenderCfg
    allowed = _fields(cfg_cls)
    values = {
        "rendering_mode": "performance",
        "enable_translucency": False,
        "enable_reflections": False,
        "enable_global_illumination": False,
        "enable_dlssg": False,
        "enable_dl_denoiser": False,
        "dlss_mode": 0,
        "enable_direct_lighting": True,
        "samples_per_pixel": 1,
        "enable_shadows": True,
        "enable_ambient_occlusion": False,
        "carb_settings": {
            "/rtx-transient/hydra/geometrystreaming/active": False,
        },
    }
    return cfg_cls(**{key: value for key, value in values.items() if key in allowed})


def make_simulation_cfg(physics: dict, materials: dict, device: str | None):
    """Scene-level PhysX settings. Per-body iteration counts live on the prims."""
    import isaaclab.sim as sim_utils

    physx_cls = _physx_cfg_cls()
    allowed = _fields(physx_cls)
    reserved = {"dt", "decimation", "gravity", "render_hz"}
    physx_values = {}
    for key, value in physics.items():
        if key in reserved or key not in allowed:
            continue
        physx_values[key] = value
    physx = physx_cls(**physx_values)

    combine = materials.get("combine", "multiply")
    default_name = materials.get("default", "epoxy_floor")
    default_spec = dict(materials["pairs"][default_name])
    sim_fields = _fields(sim_utils.SimulationCfg)
    kwargs = {
        "dt": float(physics["dt"]),
        "gravity": tuple(float(v) for v in physics["gravity"]),
        "physics_material": make_material(default_spec, combine),
    }
    if device:
        kwargs["device"] = device
    if "render_interval" in sim_fields:
        kwargs["render_interval"] = _render_interval(physics)
    if "render" in sim_fields and hasattr(sim_utils, "RenderCfg"):
        kwargs["render"] = _preview_render_cfg(sim_utils)
    if "physics" in sim_fields:
        kwargs["physics"] = physx
    elif "physx" in sim_fields:
        kwargs["physx"] = physx
    else:
        raise RuntimeError("This Isaac Lab build has neither SimulationCfg.physics nor SimulationCfg.physx.")
    return sim_utils.SimulationCfg(**{key: value for key, value in kwargs.items() if key in sim_fields or key in {"physics", "physx"}})
