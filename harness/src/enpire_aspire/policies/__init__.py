"""Policy specs used on the command line.

- ``skill:<task>/<version|best|latest>``  phase program from the skill library
- ``program:<path.yaml>``                 phase program from a file
- ``hold``                                hold still (YAM baseline)
- ``goal_hint``                           mock_yam only
- ``remote:<url>``                        BluPe-style /act end-point
- ``best_of_<n>:<spec>``                  sample n chunks from <spec>, keep the smoothest
- ``py:<module>:<factory>``               factory(task) -> policy
"""

from __future__ import annotations

import importlib

from enpire_aspire.tasks import TaskSpec


def make_policy(spec: str, task: TaskSpec, *, skills_root=None):
    if spec.startswith("skill:"):
        from enpire_aspire.policies.phase_program import PhaseProgramPolicy
        from enpire_aspire.skills import SkillLibrary
        from enpire_aspire.tasks import harness_dir

        target = spec.removeprefix("skill:")
        skill_task, _, version = target.partition("/")
        library = SkillLibrary(skills_root or harness_dir() / "skills")
        return PhaseProgramPolicy(library.load(skill_task, version or "best"))
    if spec.startswith("program:"):
        from enpire_aspire.policies.phase_program import PhaseProgramPolicy, load_program

        return PhaseProgramPolicy(load_program(spec.removeprefix("program:")))
    if spec == "hold":
        from enpire_aspire.policies.chunk import HoldPolicy

        return HoldPolicy()
    if spec == "goal_hint":
        from enpire_aspire.policies.chunk import GoalHintPolicy

        return GoalHintPolicy()
    if spec.startswith("remote:"):
        from enpire_aspire.policies.remote_act import RemoteActPolicy

        robot_id = task.env_args.get("robot_id", "yam-1")
        return RemoteActPolicy(spec.removeprefix("remote:"), instruction=task.instruction, robot_id=robot_id)
    if spec.startswith("best_of_"):
        from enpire_aspire.policies.best_of_n import BestOfNPolicy

        head, _, inner = spec.partition(":")
        return BestOfNPolicy(
            make_policy(inner, task, skills_root=skills_root), n=int(head.removeprefix("best_of_"))
        )
    if spec.startswith("py:"):
        module_name, _, factory = spec.removeprefix("py:").rpartition(":")
        return getattr(importlib.import_module(module_name), factory)(task)
    raise ValueError(f"unknown policy spec '{spec}'")
