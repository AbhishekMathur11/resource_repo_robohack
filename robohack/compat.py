"""Small adapters between Isaac Lab 2.3 tensors and the later ProxyArray API."""

from __future__ import annotations

import torch


def as_torch(value):
    if hasattr(value, "torch"):
        return value.torch
    return value


def write_root_pose(asset, pose: torch.Tensor) -> None:
    if hasattr(asset, "write_root_pose_to_sim_index"):
        asset.write_root_pose_to_sim_index(root_pose=pose)
    else:
        asset.write_root_pose_to_sim(pose)


def write_root_velocity(asset, velocity: torch.Tensor) -> None:
    if hasattr(asset, "write_root_velocity_to_sim_index"):
        asset.write_root_velocity_to_sim_index(root_velocity=velocity)
    else:
        asset.write_root_velocity_to_sim(velocity)


def set_joint_position(asset, target: torch.Tensor, joint_ids=None) -> None:
    if hasattr(asset, "set_joint_position_target_index"):
        asset.set_joint_position_target_index(target=target, joint_ids=joint_ids)
        return
    if joint_ids is None:
        asset.set_joint_position_target(target)
    else:
        asset.set_joint_position_target(target, joint_ids=joint_ids)


def write_joint_state(asset, position: torch.Tensor, velocity: torch.Tensor) -> None:
    if hasattr(asset, "write_joint_state_to_sim_index"):
        asset.write_joint_state_to_sim_index(position=position, velocity=velocity)
        return
    asset.write_joint_state_to_sim(position, velocity)


def root_pose(asset) -> tuple[torch.Tensor, torch.Tensor]:
    data = asset.data
    pos = as_torch(data.root_pos_w)
    quat = as_torch(data.root_quat_w)
    return pos, quat


def body_pose(asset, body_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = asset.data
    pos = as_torch(getattr(data, "body_pos_w"))
    quat = as_torch(getattr(data, "body_quat_w"))
    return pos[:, body_index, :], quat[:, body_index, :]
