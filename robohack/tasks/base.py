"""Open-loop station demo: differential IK, grasp welds, screw pitch, and slide locks.

Pose constraints are applied in the physics substep. Numbers come from the cell YAML.
"""

from __future__ import annotations

import torch

from robohack.compat import (
    as_torch,
    body_pose,
    root_pose,
    set_joint_position,
    write_joint_state,
    write_root_pose,
    write_root_velocity,
)

_IDENTITY = (0.0, 0.0, 0.0, 1.0)


def _quat_from_z(axis: torch.Tensor) -> torch.Tensor:
    """Rotate local +Z onto `axis`. Returns xyzw."""
    z_axis = torch.tensor([0.0, 0.0, 1.0], device=axis.device, dtype=axis.dtype)
    direction = axis / torch.linalg.norm(axis).clamp(min=1.0e-8)
    cos_theta = torch.dot(z_axis, direction)
    if float(cos_theta) > 0.9999:
        return torch.tensor(_IDENTITY, device=axis.device, dtype=axis.dtype)
    if float(cos_theta) < -0.9999:
        return torch.tensor([1.0, 0.0, 0.0, 0.0], device=axis.device, dtype=axis.dtype)
    cross = torch.cross(z_axis, direction, dim=0)
    quat = torch.cat([cross, cos_theta.new_tensor([cos_theta + 1.0])])
    return quat / torch.linalg.norm(quat)


class StationDemo:
    def __init__(self, scene, handle: dict, score_fn):
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from isaaclab.utils.math import quat_apply, quat_inv, quat_mul

        self.quat_apply = quat_apply
        self.quat_inv = quat_inv
        self.quat_mul = quat_mul
        self.scene = scene
        self.score_fn = score_fn
        self.cell = handle["cell"]
        self.robot = scene["robot"]
        self.device = self.robot.device
        self.origins = as_torch(scene.env_origins)
        self.num_envs = int(scene.num_envs)
        self.ee_index = self._body_index(self.robot, handle["ee_body"])
        order = handle.get("arm_joint_order") or [handle["arm_joints"]]
        self.arm_ids, self.arm_names = self.robot.find_joints(order, preserve_order=True)
        gripper = handle.get("gripper_joints")
        if gripper:
            self.gripper_ids, _ = self.robot.find_joints(gripper, preserve_order=True)
        else:
            self.gripper_ids = []
        self.tool = handle.get("tool")
        self.tool_asset = scene[self.tool["name"]] if self.tool else None
        self.hand_spec = handle.get("hand")
        self.hand = scene["hand"] if self.hand_spec else None
        self.mount_index = None
        if self.hand_spec:
            self.mount_index = self._body_index(self.robot, self.hand_spec["parent_body"])
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
                ik_params={"lambda_val": 0.08},
            ),
            num_envs=self.num_envs,
            device=self.device,
        )
        self.ik_ready = True
        self._jac_warned = False
        self.phases = self.cell["demo"]["phases"]
        self.settle_s = float(self.cell["demo"].get("settle_s", 0.5))
        self.phase_index = -1
        self.phase_time = 0.0
        self.cycle = 0
        self.mechanisms = {}
        for name, spec in (self.cell.get("engagement") or {}).items():
            self.mechanisms[name] = self._blank_mechanism(name, spec)
        self._home_q = as_torch(self.robot.data.default_joint_pos).clone()
        self._hand_home = as_torch(self.hand.data.default_joint_pos).clone() if self.hand is not None else None
        self._initial_pose = {}
        for name in self._moving_parts():
            pos, quat = root_pose(scene[name])
            self._initial_pose[name] = torch.cat([pos, quat], dim=-1).clone()
        self._zeros = torch.zeros(self.num_envs, 6, device=self.device)
        self._printed_at = -1.0
        self._clock = 0.0
        self._robot_target = self._home_q.clone()
        self._hand_target = None if self._hand_home is None else self._hand_home.clone()

    def _blank_mechanism(self, name: str, spec: dict) -> dict:
        axis = spec.get("hole_axis") or spec.get("seat_axis") or spec.get("axis") or [0.0, 0.0, 1.0]
        axis_t = torch.tensor(axis, device=self.device, dtype=torch.float32)
        axis_t = axis_t / torch.linalg.norm(axis_t).clamp(min=1.0e-8)
        point = spec.get("hole_point") or spec.get("seat_point") or [0.0, 0.0, 0.0]
        return {
            "name": name,
            "spec": spec,
            "mode": "boot" if spec.get("type") == "slide" else "free",
            "turns": 0.0,
            "travel_m": 0.0,
            "depth_m": 0.0,
            "axis": axis_t,
            "point": torch.tensor(point, device=self.device, dtype=torch.float32),
            "rel_pos": None,
            "rel_quat": None,
            "frozen": None,
            "helix_origin": None,
            "helix_quat": None,
            "goal_depth_m": float(spec.get("seated_depth_m", 0.0)),
            "goal_turns": float(spec.get("turns", 0.0)),
            "goal_travel_m": float(spec.get("travel_m", 0.0)),
            "advance": False,
        }

    def _moving_parts(self) -> list[str]:
        names = []
        for spec in (self.cell.get("engagement") or {}).values():
            names.append(spec["part"])
        return names

    def _body_index(self, asset, name: str) -> int:
        indices, names = asset.find_bodies(name)
        if not indices:
            raise RuntimeError(f"No body matching '{name}'. Bodies: {asset.body_names}")
        return int(indices[0])

    def _part(self, spec: dict):
        return self.scene[spec["part"]]

    def _world_point(self, local: torch.Tensor) -> torch.Tensor:
        return self.origins + local.view(1, 3)

    def startup(self) -> None:
        self.apply(0.0)

    def control(self, dt: float) -> dict:
        self.phase_time += dt
        self._clock += dt
        self._advance_phase()
        phase = None if self.phase_index < 0 else self.phases[self.phase_index]
        self._command_robot(phase)
        self._update_mechanisms(phase)
        report = self.report(phase)
        self._maybe_print(report)
        return report

    def apply(self, sim_dt: float) -> None:
        """Joint targets and kinematic constraints. Call before write_data_to_sim."""
        set_joint_position(self.robot, self._robot_target)
        if self.hand is not None and self._hand_target is not None:
            set_joint_position(self.hand, self._hand_target)
        self._follow_mounts()
        self._apply_constraints(sim_dt)

    def reset_cycle(self) -> None:
        self.cycle += 1
        self.phase_index = -1
        self.phase_time = 0.0
        if hasattr(self.scene, "reset"):
            self.scene.reset()
        write_joint_state(self.robot, self._home_q, torch.zeros_like(self._home_q))
        set_joint_position(self.robot, self._home_q)
        if self.hand is not None:
            write_joint_state(self.hand, self._hand_home, torch.zeros_like(self._hand_home))
            set_joint_position(self.hand, self._hand_home)
        for name, pose in self._initial_pose.items():
            write_root_pose(self.scene[name], pose)
            write_root_velocity(self.scene[name], self._zeros)
        for name, spec in (self.cell.get("engagement") or {}).items():
            self.mechanisms[name] = self._blank_mechanism(name, spec)

    def _advance_phase(self) -> None:
        if self.phase_index < 0:
            if self.phase_time >= self.settle_s:
                self.phase_index = 0
                self.phase_time = 0.0
                print(f"[robohack] phase {self.phases[0]['name']}")
            return
        phase = self.phases[self.phase_index]
        if self.phase_time < float(phase["seconds"]):
            return
        if self.phase_index + 1 < len(self.phases):
            self.phase_index += 1
            self.phase_time = 0.0
            print(f"[robohack] phase {self.phases[self.phase_index]['name']}")
            return
        scored = self.score_fn(self.report(phase))
        print(f"[robohack] cycle {self.cycle} score {scored}")
        self.reset_cycle()

    def _command_robot(self, phase) -> None:
        current = as_torch(self.robot.data.joint_pos).clone()
        target = current.clone()
        if phase is None:
            target[:, self.arm_ids] = self._home_q[:, self.arm_ids]
            gripper = 0.04 if self.gripper_ids else None
            hand_pose = {}
        else:
            arm_target = self._arm_target(phase, current)
            if arm_target is not None:
                target[:, self.arm_ids] = arm_target
            gripper = phase.get("gripper")
            hand_pose = phase.get("hand") or {}
        if gripper is not None and self.gripper_ids:
            target[:, self.gripper_ids] = float(gripper)
        self._robot_target = target
        self._hand_target = None
        if self.hand is not None:
            hand_target = as_torch(self.hand.data.joint_pos).clone()
            for joint_name, value in hand_pose.items():
                ids, _ = self.hand.find_joints(joint_name, preserve_order=True)
                if ids:
                    hand_target[:, ids] = float(value)
            self._hand_target = hand_target

    def _arm_target(self, phase, current):
        jac = self._arm_jacobian()
        if jac is not None and "ee_pos" in phase:
            ee_pos, ee_quat = body_pose(self.robot, self.ee_index)
            local = torch.tensor(phase["ee_pos"], device=self.device, dtype=ee_pos.dtype)
            quat = torch.tensor(phase["ee_quat"], device=self.device, dtype=ee_pos.dtype)
            command = torch.cat(
                [
                    self.origins + local.view(1, 3),
                    quat.view(1, 4).expand(self.num_envs, 4),
                ],
                dim=-1,
            )
            self.ik.set_command(command)
            arm_pos = current[:, self.arm_ids]
            solved = self._solve_arm(ee_pos, ee_quat, jac, arm_pos)
            if solved is not None:
                return solved
        preset = phase.get("preset")
        if not preset:
            return None
        if len(preset) != len(self.arm_ids):
            if not self._jac_warned:
                print(
                    f"[robohack] Preset for '{phase['name']}' has {len(preset)} joints, "
                    f"arm has {len(self.arm_ids)} ({self.arm_names}). Holding position."
                )
                self._jac_warned = True
            return None
        goal = torch.tensor(preset, device=self.device, dtype=current.dtype).view(1, -1)
        frac = min(self.phase_time / max(float(phase["seconds"]), 1.0e-3), 1.0)
        return current[:, self.arm_ids] * (1.0 - frac) + goal * frac

    def _solve_arm(self, ee_pos, ee_quat, jac, arm_pos):
        """One damped IK step, limited so a bad Jacobian cannot fling the arm."""
        try:
            solved = self.ik.compute(ee_pos, ee_quat, jac, arm_pos)
        except Exception as exc:
            self._warn_jac(f"IK failed ({exc}). Using the joint preset.")
            return None
        if not torch.isfinite(solved).all():
            self._warn_jac("IK returned a non-finite target. Using the joint preset.")
            return None
        # 0.05 rad per 60 Hz command stays inside the UR velocity limits.
        return arm_pos + (solved - arm_pos).clamp(-0.05, 0.05)

    def _jacobian_body_index(self, body_rows: int) -> int | None:
        """PhysX drops the fixed root from the Jacobian, so wrist_3 is one row higher than the buffer."""
        body_count = len(self.robot.body_names)
        if body_rows == body_count - 1:
            index = self.ee_index - 1
        elif body_rows == body_count:
            index = self.ee_index
        else:
            self._warn_jac(
                f"Jacobian has {body_rows} bodies, the robot has {body_count}. Using the joint preset."
            )
            return None
        if index < 0 or index >= body_rows:
            self._warn_jac(
                f"End-effector body {self.ee_index} is outside the Jacobian "
                f"({body_rows} rows). Using the joint preset."
            )
            return None
        return index

    def _arm_jacobian(self):
        jac = None
        data = self.robot.data
        if hasattr(data, "body_link_jacobian_w"):
            try:
                full = as_torch(data.body_link_jacobian_w)
                index = self._jacobian_body_index(int(full.shape[1]))
                if index is not None:
                    jac = full[:, index, :, :]
            except (NotImplementedError, AttributeError, RuntimeError, IndexError):
                jac = None
        if jac is None:
            view = getattr(self.robot, "root_physx_view", None)
            if view is not None and hasattr(view, "get_jacobians"):
                raw = view.get_jacobians()
                index = self._jacobian_body_index(int(raw.shape[1]))
                if index is not None:
                    jac = raw[:, index, :, :]
        if jac is None:
            self._warn_jac("No geometric Jacobian on this robot view.")
            return None
        dof = as_torch(self.robot.data.joint_pos).shape[-1]
        if jac.shape[-1] == dof + 6:
            columns = [index + 6 for index in self.arm_ids]
        elif jac.shape[-1] == dof:
            columns = list(self.arm_ids)
        else:
            self._warn_jac(f"Jacobian width {jac.shape[-1]} does not match {dof} dofs.")
            return None
        index = torch.tensor(columns, device=jac.device, dtype=torch.long)
        return jac[:, :, index]

    def _warn_jac(self, message: str) -> None:
        if self._jac_warned:
            return
        self._jac_warned = True
        print(f"[robohack] {message} Falling back to joint presets.")

    def _ee_pose(self):
        return body_pose(self.robot, self.ee_index)

    def _grasp_pose(self):
        """Tool tip when the robot yaml defines one, otherwise the ee body."""
        if self.tool_asset is not None:
            return root_pose(self.tool_asset)
        if self.hand is not None:
            return root_pose(self.hand)
        return self._ee_pose()

    def _update_mechanisms(self, phase) -> None:
        carry = set() if phase is None else set(phase.get("carry") or [])
        drive = set() if phase is None else set(phase.get("drive") or [])
        slide = set() if phase is None else set(phase.get("slide") or [])
        ee_pos, ee_quat = self._grasp_pose()
        for mech in self.mechanisms.values():
            spec = mech["spec"]
            kind = spec["type"]
            part = self._part(spec)
            pos, quat = root_pose(part)
            mech["depth_m"] = self._depth(mech, pos)
            if kind == "slide" and mech["mode"] == "boot":
                self._latch_slide(mech, pos, quat)
            if kind == "carry":
                self._update_carry(mech, pos, quat, ee_pos, ee_quat, carry)
            elif kind == "screw":
                self._update_screw(mech, pos, quat, ee_pos, ee_quat, carry, drive)
            elif kind == "slide":
                self._update_slide(mech, slide)

    def _depth(self, mech, pos) -> float:
        spec = mech["spec"]
        if "seat_point" not in spec and "hole_point" not in spec:
            return 0.0
        point = self._world_point(mech["point"])
        delta = pos - point
        return float(torch.dot(delta[0], mech["axis"]))

    def _capture(self, mech, pos, quat, ee_pos, ee_quat) -> None:
        rel_pos = self.quat_apply(self.quat_inv(ee_quat), pos - ee_pos)
        rel_quat = self.quat_mul(self.quat_inv(ee_quat), quat)
        mech["rel_pos"] = rel_pos
        mech["rel_quat"] = rel_quat
        mech["mode"] = "held"

    def _distance(self, pos, ee_pos) -> float:
        return float(torch.linalg.norm(pos[0] - ee_pos[0]))

    def _update_carry(self, mech, pos, quat, ee_pos, ee_quat, carry) -> None:
        name = mech["name"]
        # Lock as soon as the part crosses the seat plane, including while it is
        # still on the tool, so the arm can keep pushing and then let go.
        if mech["goal_depth_m"] > 0.0 and mech["depth_m"] >= mech["goal_depth_m"] and mech["mode"] in {"free", "held"}:
            mech["mode"] = "seated"
            mech["frozen"] = torch.cat([pos, quat], dim=-1).clone()
            return
        capture = float(mech["spec"].get("capture_m", 0.03))
        if name in carry and mech["mode"] in {"free", "held"} and self._distance(pos, ee_pos) <= capture:
            if mech["mode"] == "free":
                self._capture(mech, pos, quat, ee_pos, ee_quat)
        elif mech["mode"] == "held" and name not in carry:
            mech["mode"] = "free"

    def _update_screw(self, mech, pos, quat, ee_pos, ee_quat, carry, drive) -> None:
        name = mech["name"]
        spec = mech["spec"]
        capture = float(spec.get("capture_m", 0.03))
        hole = self._world_point(mech["point"])
        near_hole = float(torch.linalg.norm(pos[0] - hole[0])) <= float(spec.get("hole_capture_m", 0.02))
        keep = name in carry or (name in drive and mech["mode"] in {"held", "driving", "seated"})
        if keep and mech["mode"] == "free" and self._distance(pos, ee_pos) <= capture:
            self._capture(mech, pos, quat, ee_pos, ee_quat)
        if name in drive and mech["mode"] == "held" and near_hole:
            mech["mode"] = "driving"
            mech["turns"] = 0.0
            mech["helix_origin"] = pos.clone()
            quat_align = _quat_from_z(mech["axis"])
            mech["helix_quat"] = quat_align.view(1, 4).expand(self.num_envs, 4).clone()
        if not keep and mech["mode"] == "held":
            mech["mode"] = "free"
        bit = float(spec.get("bit_seat_m", 0.03))
        mech["advance"] = mech["mode"] == "driving" and self._distance(pos, ee_pos) <= bit

    def _latch_slide(self, mech, pos, quat) -> None:
        parent_name = mech["spec"]["parent"]
        parent = self.mechanisms[parent_name]
        parent_pos, parent_quat = root_pose(self._part(parent["spec"]))
        mech["rel_pos"] = self.quat_apply(self.quat_inv(parent_quat), pos - parent_pos)
        mech["rel_quat"] = self.quat_mul(self.quat_inv(parent_quat), quat)
        mech["mode"] = "riding"

    def _update_slide(self, mech, slide) -> None:
        if mech["mode"] == "riding" and mech["name"] in slide:
            pos, quat = root_pose(self._part(mech["spec"]))
            parent = self.mechanisms[mech["spec"]["parent"]]
            _, parent_quat = root_pose(self._part(parent["spec"]))
            if parent["mode"] == "held":
                _, parent_quat = self._grasp_pose()
                parent_quat = self.quat_mul(parent_quat, parent["rel_quat"])
            elif parent["mode"] == "seated" and parent["frozen"] is not None:
                parent_quat = parent["frozen"][:, 3:]
            local = mech["axis"].view(1, 3).expand(self.num_envs, 3)
            world = self.quat_apply(parent_quat, local)[0]
            mech["axis"] = world / torch.linalg.norm(world).clamp(min=1.0e-8)
            mech["mode"] = "sliding"
            mech["travel_m"] = 0.0
            mech["helix_origin"] = pos.clone()
            mech["helix_quat"] = quat.clone()
        if mech["mode"] == "sliding" and mech["travel_m"] >= mech["goal_travel_m"]:
            mech["mode"] = "seated"

    def _follow_mounts(self) -> None:
        if self.tool_asset is not None:
            self._write_offset(
                self.tool_asset,
                self.ee_index,
                self.tool.get("offset_pos", [0.0, 0.0, 0.0]),
                self.tool.get("offset_quat", list(_IDENTITY)),
            )
        if self.hand is not None:
            self._write_offset(
                self.hand,
                self.mount_index,
                self.hand_spec.get("offset_pos", [0.0, 0.0, 0.0]),
                self.hand_spec.get("offset_quat", list(_IDENTITY)),
            )

    def _write_offset(self, asset, body_index: int, offset_pos, offset_quat) -> None:
        parent_pos, parent_quat = body_pose(self.robot, body_index)
        local = torch.tensor(offset_pos, device=self.device, dtype=parent_pos.dtype).view(1, 3)
        local = local.expand(self.num_envs, 3)
        quat = torch.tensor(offset_quat, device=self.device, dtype=parent_pos.dtype).view(1, 4)
        quat = quat.expand(self.num_envs, 4)
        pos = parent_pos + self.quat_apply(parent_quat, local)
        orientation = self.quat_mul(parent_quat, quat)
        write_root_pose(asset, torch.cat([pos, orientation], dim=-1))
        write_root_velocity(asset, self._zeros)

    def _apply_constraints(self, sim_dt: float) -> None:
        # Screws and carries first so a slide can follow the parent pose written below.
        ordered = sorted(self.mechanisms.values(), key=lambda mech: mech["spec"]["type"] == "slide")
        for mech in ordered:
            kind = mech["spec"]["type"]
            part = self._part(mech["spec"])
            if kind == "screw" and mech["mode"] == "driving":
                self._advance_screw(mech, sim_dt)
                self._write_helix(part, mech)
            elif mech["mode"] == "seated" and mech["frozen"] is not None:
                write_root_pose(part, mech["frozen"])
                write_root_velocity(part, self._zeros)
            elif mech["mode"] == "held":
                self._write_held(part, mech, *self._grasp_pose())
            elif kind == "slide" and mech["mode"] == "riding":
                self._write_ride(part, mech)
            elif kind == "slide" and mech["mode"] == "sliding":
                self._advance_slide(mech, sim_dt)
                self._write_helix(part, mech)

    def _write_held(self, part, mech, ee_pos, ee_quat) -> None:
        pos = ee_pos + self.quat_apply(ee_quat, mech["rel_pos"])
        quat = self.quat_mul(ee_quat, mech["rel_quat"])
        write_root_pose(part, torch.cat([pos, quat], dim=-1))
        write_root_velocity(part, self._zeros)

    def _advance_screw(self, mech, sim_dt: float) -> None:
        if not mech["advance"] or sim_dt <= 0.0:
            return
        rpm = float(mech["spec"].get("rpm", 60.0))
        mech["turns"] = min(mech["goal_turns"], mech["turns"] + rpm / 60.0 * sim_dt)
        if mech["turns"] >= mech["goal_turns"] - 1.0e-6:
            origin, orientation = self._helix_pose(mech)
            mech["frozen"] = torch.cat([origin, orientation], dim=-1).clone()
            mech["mode"] = "seated"

    def _advance_slide(self, mech, sim_dt: float) -> None:
        if sim_dt <= 0.0:
            return
        speed = float(mech["spec"].get("speed_m_s", 0.01))
        mech["travel_m"] = min(mech["goal_travel_m"], mech["travel_m"] + speed * sim_dt)
        if mech["travel_m"] >= mech["goal_travel_m"] - 1.0e-6:
            origin, orientation = self._helix_pose(mech)
            mech["frozen"] = torch.cat([origin, orientation], dim=-1).clone()
            mech["mode"] = "seated"

    def _helix_pose(self, mech):
        if mech["spec"]["type"] == "screw":
            travel = mech["turns"] * float(mech["spec"]["pitch_m"])
        else:
            travel = mech["travel_m"]
        origin = mech["helix_origin"] + mech["axis"].view(1, 3) * travel
        return origin, mech["helix_quat"]

    def _write_helix(self, part, mech) -> None:
        origin, orientation = self._helix_pose(mech)
        write_root_pose(part, torch.cat([origin, orientation], dim=-1))
        write_root_velocity(part, self._zeros)

    def _write_ride(self, part, mech) -> None:
        parent = self.mechanisms[mech["spec"]["parent"]]
        parent_pos, parent_quat = root_pose(self._part(parent["spec"]))
        # If the parent was just pose-written, the buffer still has the previous pose.
        # Held and seated parents publish `frozen` / the held pose through the same step
        # only after write_data_to_sim, so ride against the command when we have one.
        if parent["mode"] == "held":
            ee_pos, ee_quat = self._grasp_pose()
            parent_pos = ee_pos + self.quat_apply(ee_quat, parent["rel_pos"])
            parent_quat = self.quat_mul(ee_quat, parent["rel_quat"])
        elif parent["mode"] == "seated" and parent["frozen"] is not None:
            parent_pos = parent["frozen"][:, :3]
            parent_quat = parent["frozen"][:, 3:]
        pos = parent_pos + self.quat_apply(parent_quat, mech["rel_pos"])
        quat = self.quat_mul(parent_quat, mech["rel_quat"])
        write_root_pose(part, torch.cat([pos, quat], dim=-1))
        write_root_velocity(part, self._zeros)

    def report(self, phase) -> dict:
        mechanisms = {}
        for name, mech in self.mechanisms.items():
            mechanisms[name] = {
                "mode": mech["mode"],
                "depth_m": mech["depth_m"],
                "turns": mech["turns"],
                "travel_m": mech["travel_m"],
                "seated": mech["mode"] == "seated",
                "goal_depth_m": mech["goal_depth_m"],
                "goal_turns": mech["goal_turns"],
                "goal_travel_m": mech["goal_travel_m"],
            }
        return {
            "phase": "settle" if phase is None else phase["name"],
            "cycle": self.cycle,
            "mechanisms": mechanisms,
            **mechanisms,
        }

    def _maybe_print(self, report: dict) -> None:
        if self._clock - self._printed_at < 0.5:
            return
        self._printed_at = self._clock
        bits = [f"{name}:{mech['mode']}" for name, mech in self.mechanisms.items()]
        print(f"[robohack] {report['phase']}  " + "  ".join(bits))
