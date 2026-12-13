"""Inference-time steering: sample N chunks, score each, execute the best."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from enpire_aspire.contracts import JOINT_COLUMNS, ActionChunk, Observation

Scorer = Callable[[Observation, ActionChunk], float]


def smoothness_score(observation: Observation, chunk: ActionChunk) -> float:
    """Prefer chunks that start near the current state and have low jerk."""
    rows = np.vstack([observation.state.to_vector()[None, :], chunk.actions])[:, JOINT_COLUMNS]
    jump = float(np.max(np.abs(rows[1] - rows[0])))
    jerk = float(np.mean(np.abs(np.diff(rows, n=3, axis=0)))) if len(rows) > 3 else 0.0
    return -(jump + 10.0 * jerk)


class BestOfNPolicy:
    def __init__(self, base, scorer: Scorer = smoothness_score, n: int = 4):
        if n < 1:
            raise ValueError("n must be at least 1")
        self.base, self.scorer, self.n = base, scorer, n
        self.name = f"best_of_{n}({getattr(base, 'name', type(base).__name__)})"
        self.last_scores: list[float] = []

    def reset(self) -> None:
        self.base.reset()

    def act(self, observation: Observation) -> ActionChunk:
        candidates = [self.base.act(observation) for _ in range(self.n)]
        self.last_scores = [float(self.scorer(observation, c)) for c in candidates]
        best = candidates[int(np.argmax(self.last_scores))]
        best.meta = {**best.meta, "best_of_n_scores": self.last_scores}
        return best

    def close(self) -> None:
        self.base.close()
