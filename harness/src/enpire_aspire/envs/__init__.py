"""Environment backends. Heavy ones (Isaac Lab, BluPe) import lazily."""

from __future__ import annotations

from typing import Any

from enpire_aspire.tasks import TaskSpec

ENV_KINDS = ("mock_cell", "mock_yam", "isaac_cell", "blupe_yam")


def make_env(task: TaskSpec, **overrides: Any):
    args = {**task.env_args, **overrides}
    if task.env == "mock_cell":
        from enpire_aspire.envs.mock_cell import MockCellConfig, MockCellEnv

        return MockCellEnv(MockCellConfig(**args))
    if task.env == "mock_yam":
        from enpire_aspire.envs.mock_yam import MockYamEnv

        return MockYamEnv(**args)
    if task.env == "isaac_cell":
        from enpire_aspire.envs.isaac_cell import IsaacCellEnv

        if "simulation_app" not in args:
            raise ValueError("isaac_cell needs simulation_app (start it with envs.isaac_cell.launch_app)")
        return IsaacCellEnv(**args)
    if task.env == "blupe_yam":
        from enpire_aspire.envs.blupe_yam import BluPeYamEnv

        return BluPeYamEnv(instruction=task.instruction, **args)
    raise ValueError(f"unknown env kind '{task.env}', expected one of {ENV_KINDS}")
