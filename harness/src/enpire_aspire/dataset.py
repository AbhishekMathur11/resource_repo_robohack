"""Turn recorded chunk episodes into fine-tuning samples (state, frames, next 30-row chunk).

Output: ``index.jsonl`` (one line per sample: episode, step, frame paths, success) and
``arrays.npz`` (``states`` (S, 14), ``chunks`` (S, 30, 14)). Convert to LeRobot format from there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CHUNK_ROWS = 30


def _pad(chunk: np.ndarray, rows: int) -> np.ndarray:
    if len(chunk) >= rows:
        return chunk[:rows]
    return np.vstack([chunk, np.tile(chunk[-1], (rows - len(chunk), 1))])


def _teleop_samples(trial: Path, data, result: dict, states: list, chunks: list) -> list[dict]:
    """One sample per saved frame: follower state, frames, and the next CHUNK_ROWS teleop commands."""
    actions = np.asarray(data["actions"], dtype=float)
    every = int(data["frame_every"]) if "frame_every" in data else 1
    lines = []
    for step in range(0, len(actions), every):
        states.append(np.asarray(data["states"][step], dtype=float))
        chunks.append(_pad(actions[step : step + CHUNK_ROWS], CHUNK_ROWS))
        frames = sorted(str(p) for p in (trial / "frames").glob(f"{step:04d}_*.jpg"))
        lines.append(
            {
                "episode": str(trial),
                "step": step,
                "frames": frames,
                "success": result["success"],
                "profile": str(data["profile"]),
                "operator": "human",
            }
        )
    return lines


def export(run_dirs: list[Path], out_dir: Path, *, success_only: bool = True) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    states, chunks, lines = [], [], []
    episodes = 0
    for root in run_dirs:
        for result_path in sorted(Path(root).rglob("result.json")):
            trial = result_path.parent
            episode = trial / "episode.npz"
            if not episode.exists():
                continue
            result = json.loads(result_path.read_text())
            if success_only and not result["success"]:
                continue
            data = np.load(episode, allow_pickle=True)
            episodes += 1
            if "kind" in data and str(data["kind"]) == "teleop":
                lines += _teleop_samples(trial, data, result, states, chunks)
                continue
            for step, (state, chunk) in enumerate(zip(data["states"], data["actions"], strict=True)):
                states.append(np.asarray(state, dtype=float))
                chunks.append(_pad(np.asarray(chunk, dtype=float), CHUNK_ROWS))
                frames = sorted(str(p) for p in (trial / "frames").glob(f"{step:04d}_*.jpg"))
                lines.append(
                    {"episode": str(trial), "step": step, "frames": frames, "success": result["success"]}
                )
    if states:
        np.savez_compressed(out_dir / "arrays.npz", states=np.stack(states), chunks=np.stack(chunks))
    with (out_dir / "index.jsonl").open("w") as stream:
        for line in lines:
            stream.write(json.dumps(line) + "\n")
    return {"episodes": episodes, "samples": len(lines)}
