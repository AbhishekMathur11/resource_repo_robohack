"""ENPIRE environment over a robohack Isaac Lab cell.

One ``step`` runs one full phase program (one assembly cycle). The scene, engagement rules,
physics and ``robohack.tasks`` score functions are the environment; the phase program is the
policy. Start Isaac Sim first (``launch_app``), then build the env in the same process.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from enpire_aspire.contracts import PhaseProgram, StepResult, VerificationResult
from enpire_aspire.safety import validate_program


def launch_app(headless: bool = True, device: str = "cuda:0"):
    """Start Isaac Sim through Isaac Lab's AppLauncher and return the SimulationApp."""
    import argparse

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(["--device", device] + (["--headless"] if headless else []))
    return AppLauncher(args).app


def run_program_cycle(demo, tick: Callable[[], None], ctrl_dt: float, max_ticks: int) -> tuple[dict, int]:
    """Tick the StationDemo through its phases and return the report from the last phase.

    StationDemo scores and resets itself when the last phase ends, so stop one tick before that
    and read the report directly.
    """
    ticks = 0
    last = len(demo.phases) - 1
    while ticks < max_ticks:
        if demo.phase_index == last and demo.phase_time + ctrl_dt >= float(demo.phases[last]["seconds"]):
            return demo.report(demo.phases[last]), ticks
        tick()
        ticks += 1
    phase = None if demo.phase_index < 0 else demo.phases[demo.phase_index]
    report = demo.report(phase)
    report["timed_out"] = True
    return report, ticks


def score_to_verification(scored: dict[str, Any]) -> VerificationResult:
    checks: dict[str, bool] = {}
    for key, value in scored.items():
        if key == "success":
            continue
        if isinstance(value, list):
            for index, item in enumerate(value):
                checks[f"{key}[{index}]"] = bool(item)
        else:
            checks[key] = bool(value)
    failed = [key for key, ok in checks.items() if not ok]
    success = bool(scored.get("success"))
    metrics: dict[str, Any] = dict(checks)
    metrics["failure_mode"] = "none" if success else (f"{failed[0]}_failed" if failed else "unknown")
    return VerificationResult(
        success=success,
        score=(sum(checks.values()) / len(checks)) if checks else float(success),
        reason=metrics["failure_mode"],
        metrics=metrics,
    )


class IsaacCellEnv:
    action_kind = "phase_program"

    def __init__(
        self,
        cell: str,
        *,
        simulation_app,
        device: str = "cuda:0",
        num_envs: int = 1,
        env_spacing: float = 3.0,
        randomize_m: float = 0.0,
        max_cycle_s: float = 90.0,
        render: bool = False,
    ):
        import torch
        from isaaclab.sim import SimulationContext
        from robohack.load import load_cell
        from robohack.physics import make_simulation_cfg
        from robohack.scene import build_scene
        from robohack.tasks import SCORES
        from robohack.tasks.base import StationDemo

        self._torch = torch
        self.app = simulation_app
        self.cell_name = cell
        bundle = load_cell(cell)
        self.engagements = set((bundle["cell"].get("engagement") or {}).keys())
        self.sim = SimulationContext(make_simulation_cfg(bundle["physics"], bundle["materials"], device))
        self.scene, handle = build_scene(bundle, num_envs, env_spacing)
        self.sim.reset()
        self.score_fn = SCORES[cell]
        self.demo = StationDemo(self.scene, handle, self.score_fn)
        self.sim_dt = self.sim.get_physics_dt()
        self.decimation = int(bundle["physics"]["decimation"])
        self.ctrl_dt = self.sim_dt * self.decimation
        self.max_ticks = int(max_cycle_s / self.ctrl_dt)
        self.randomize_m = randomize_m
        self.render = render
        self.default_program = PhaseProgram(phases=list(self.demo.phases), name=f"{cell}/yaml")
        self._nominal = {name: pose.clone() for name, pose in self.demo._initial_pose.items()}
        self._report: dict = {}
        self.demo.startup()
        self.scene.write_data_to_sim()
        self.sim.step(render=render)
        self.scene.update(self.sim_dt)

    def _tick(self) -> None:
        self.demo.control(self.ctrl_dt)
        for _ in range(self.decimation):
            self.demo.apply(self.sim_dt)
            self.scene.write_data_to_sim()
            self.sim.step(render=self.render)
            self.scene.update(self.sim_dt)

    def reset(self, *, seed: int | None = None) -> dict:
        torch = self._torch
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0 if seed is None else int(seed))
        poses = {}
        for name, pose in self._nominal.items():
            moved = pose.clone()
            if self.randomize_m > 0:
                noise = torch.randn((moved.shape[0], 2), generator=generator) * self.randomize_m
                moved[:, 0:2] += noise.to(moved.device, moved.dtype)
            poses[name] = moved
        self.demo._initial_pose = poses
        self.demo.reset_cycle()
        self._report = self.demo.report(None)
        return self.observe()

    def observe(self) -> dict:
        return self._report

    def step(self, action: PhaseProgram) -> StepResult:
        errors = validate_program(action, engagements=self.engagements)
        if errors:
            raise ValueError("invalid program: " + "; ".join(errors))
        self.demo.phases = list(action.phases)
        self.demo.phase_index = -1
        self.demo.phase_time = 0.0
        self._report, ticks = run_program_cycle(self.demo, self._tick, self.ctrl_dt, self.max_ticks)
        scored = self.score_fn(self._report)
        return StepResult(
            observation=self._report,
            reward=1.0 if scored.get("success") else 0.0,
            terminated=True,
            truncated=bool(self._report.get("timed_out")),
            info={"ticks": ticks, "sim_s": ticks * self.ctrl_dt},
        )

    def verify(self) -> VerificationResult:
        return score_to_verification(self.score_fn(self._report))

    def close(self) -> None:
        return None
