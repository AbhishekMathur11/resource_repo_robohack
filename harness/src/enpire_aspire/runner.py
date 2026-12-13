"""One trial: reset, act until done, verify, record. Every trial writes a self-contained folder."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from enpire_aspire.contracts import ActionChunk, Observation, PhaseProgram
from enpire_aspire.imaging import encode_jpeg


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


class TrialStore:
    """Writes events.jsonl, result.json, program.yaml or episode.npz, and frames/."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def event(self, record: dict[str, Any]) -> None:
        with (self.root / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")

    def write_json(self, name: str, value: Any) -> Path:
        path = self.root / name
        path.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n")
        return path

    def frame(self, step: int, observation: Observation) -> None:
        for role, image in observation.images.items():
            path = self.root / "frames" / f"{step:04d}_{role}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(encode_jpeg(image, size=None))


@dataclass
class TrialRecord:
    policy: str
    seed: int | None
    success: bool
    score: float | None
    failure_mode: str
    steps: int
    termination: str
    elapsed_s: float
    metrics: dict[str, Any] = field(default_factory=dict)
    run_dir: str | None = None


def run_trial(
    env,
    policy,
    *,
    seed: int | None,
    max_steps: int,
    run_dir: str | Path | None = None,
    policy_name: str | None = None,
    save_frames: bool = True,
) -> TrialRecord:
    store = TrialStore(run_dir) if run_dir else None
    name = policy_name or getattr(policy, "name", type(policy).__name__)
    started = time.monotonic()
    policy.reset()
    observation = env.reset(seed=seed)
    if store:
        store.event({"event": "reset", "seed": seed, "policy": name})
    states, chunks = [], []
    termination = "max_steps"
    steps = 0
    for index in range(max_steps):
        if store and save_frames and isinstance(observation, Observation):
            store.frame(index, observation)
        action = policy.act(observation)
        if isinstance(action, ActionChunk) and isinstance(observation, Observation):
            states.append(observation.state.to_vector())
            chunks.append(action.actions)
        if store and isinstance(action, PhaseProgram):
            from enpire_aspire.policies.phase_program import save_program

            save_program(action, store.root / "program.yaml")
        result = env.step(action)
        observation = result.observation
        steps = index + 1
        if store:
            store.event(
                {
                    "event": "step",
                    "index": index,
                    "reward": result.reward,
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                    "info": result.info,
                }
            )
        if result.terminated:
            termination = "terminated"
            break
        if result.truncated:
            termination = "truncated"
            break
        if isinstance(action, ActionChunk) and action.done:
            termination = "policy_done"
            break
    verification = env.verify()
    metrics = dict(verification.metrics)
    record = TrialRecord(
        policy=name,
        seed=seed,
        success=bool(verification.success),
        score=verification.score,
        failure_mode=str(metrics.get("failure_mode", "none" if verification.success else "unknown")),
        steps=steps,
        termination=termination,
        elapsed_s=time.monotonic() - started,
        metrics=metrics,
        run_dir=str(store.root) if store else None,
    )
    if store:
        if chunks:
            lengths = {len(c) for c in chunks}
            stacked = np.stack(chunks) if len(lengths) == 1 else np.array(chunks, dtype=object)
            np.savez_compressed(store.root / "episode.npz", states=np.stack(states), actions=stacked)
        store.event({"event": "verify", "verification": verification})
        store.write_json("result.json", record)
    return record
