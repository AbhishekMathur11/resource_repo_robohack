"""Teleop loop and calibration.

Every tick: read both YAM leaders, retarget to SO-101, rate-limit, command the followers, and record
follower state, the command, the raw leader reading and (every few ticks) camera frames. The
episode is written in the harness trial format, so ``ea export`` turns demos into training data.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from enpire_aspire.contracts import Observation, VectorState, VerificationResult
from enpire_aspire.profiles import SO101
from enpire_aspire.runner import TrialRecord, TrialStore
from enpire_aspire.teleop.devices import FollowerArms, LeaderArms
from enpire_aspire.teleop.retarget import BimanualRetarget, fit_from_pairs, rate_limit


@dataclass
class TeleopConfig:
    hz: float = 30.0
    frame_every: int = 3  # save camera frames every n ticks (10 Hz at 30 Hz)
    ramp_s: float = 3.0  # slow approach from the follower's pose to the leader's before streaming
    ramp_step_deg: float = 1.0


class _Clock:
    def __init__(self, hz: float, sleep: Callable[[float], None], now: Callable[[], float]):
        self.period, self.sleep, self.now = 1.0 / hz, sleep, now
        self.next = now()

    def wait(self) -> None:
        self.next += self.period
        delay = self.next - self.now()
        if delay > 0:
            self.sleep(delay)
        else:
            self.next = self.now()  # fell behind; do not try to catch up with a burst


def ramp_to(
    follower: FollowerArms,
    target: np.ndarray,
    *,
    step_deg: float,
    hz: float,
    max_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Move the follower to ``target`` slowly so streaming never starts with a jump."""
    current = follower.read_state()
    ticks = 0
    for _ in range(int(max_s * hz) + 1):
        if np.max(np.abs(target[SO101.joint_columns] - current[SO101.joint_columns])) <= step_deg:
            break
        current = rate_limit(current, target, step_deg, SO101.joint_columns)
        follower.write(current)
        ticks += 1
        sleep(1.0 / hz)
    gap = float(np.max(np.abs(target[SO101.joint_columns] - current[SO101.joint_columns])))
    if gap > step_deg:
        raise RuntimeError(
            f"follower still {gap:.1f} deg from the leader after {max_s:.0f} s; "
            "bring the YAM leaders near the SO-101 pose and start again"
        )
    follower.write(target)
    return ticks


def run_teleop(
    leader: LeaderArms,
    follower: FollowerArms,
    retarget: BimanualRetarget,
    *,
    seconds: float,
    out_dir: str | Path,
    task: str,
    config: TeleopConfig | None = None,
    dry_run: bool = False,
    verifier: Callable[[Observation], VerificationResult] | None = None,
    stop: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
) -> TrialRecord:
    config = config or TeleopConfig()
    store = TrialStore(out_dir)
    started = now()
    left, right = leader.read()
    command = retarget.apply(left, right)
    if not dry_run:
        ramp_to(
            follower, command, step_deg=config.ramp_step_deg, hz=config.hz, max_s=config.ramp_s, sleep=sleep
        )
    store.event({"event": "start", "task": task, "dry_run": dry_run, "hz": config.hz})
    states, actions, leaders, stamps = [], [], [], []
    clock = _Clock(config.hz, sleep, now)
    tick = 0
    previous = follower.read_state() if dry_run else command
    while tick < int(seconds * config.hz) and not stop():
        left, right = leader.read()
        state = follower.read_state()
        command = rate_limit(
            previous, retarget.apply(left, right), retarget.max_step_deg, SO101.joint_columns
        )
        if not dry_run:
            follower.write(command)
        if tick % config.frame_every == 0:
            store.frame(
                tick, Observation(state=VectorState(state, SO101.name), images=follower.read_images())
            )
        states.append(state)
        actions.append(command)
        leaders.append(np.concatenate([left, right]))
        stamps.append(now() - started)
        previous = command
        tick += 1
        clock.wait()
    np.savez_compressed(
        store.root / "episode.npz",
        states=np.asarray(states),
        actions=np.asarray(actions),
        leader=np.asarray(leaders),
        t=np.asarray(stamps),
        hz=config.hz,
        kind="teleop",
        profile=SO101.name,
        frame_every=config.frame_every,
    )
    final = Observation(state=VectorState(follower.read_state(), SO101.name), images=follower.read_images())
    verification = verifier(final) if verifier else VerificationResult(success=False, reason="unlabelled")
    record = TrialRecord(
        policy="teleop:yam->so101" + (" (dry run)" if dry_run else ""),
        seed=None,
        success=bool(verification.success),
        score=verification.score,
        failure_mode=str(
            verification.metrics.get("failure_mode", "none" if verification.success else "unlabelled")
        ),
        steps=tick,
        termination="stopped" if tick < int(seconds * config.hz) else "time",
        elapsed_s=now() - started,
        metrics={**verification.metrics, "operator": "human", "calibrated": retarget.calibrated},
        run_dir=str(store.root),
    )
    store.write_json("result.json", record)
    return record


def collect_pairs(
    leader: LeaderArms,
    follower: FollowerArms,
    *,
    poses: int,
    ask: Callable[[str], Any] = input,
    samples_per_pose: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Operator holds leader and follower in the same pose, presses Enter, repeat."""
    leaders, followers = [], []
    for index in range(poses):
        ask(f"[ea] pose {index + 1}/{poses}: match the SO-101 to the YAM by hand, hold still, press Enter ")
        readings = [np.concatenate(leader.read()) for _ in range(samples_per_pose)]
        states = [follower.read_state() for _ in range(samples_per_pose)]
        leaders.append(np.mean(readings, axis=0))
        followers.append(np.mean(states, axis=0))
    return np.asarray(leaders), np.asarray(followers)


def calibrate(
    leader: LeaderArms, follower: FollowerArms, retarget: BimanualRetarget, *, poses: int = 8, ask=input
) -> dict[str, float]:
    leader_samples, follower_samples = collect_pairs(leader, follower, poses=poses, ask=ask)
    _, residuals = fit_from_pairs(retarget, leader_samples, follower_samples)
    return residuals
