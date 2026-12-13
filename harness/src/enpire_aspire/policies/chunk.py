"""Baseline chunk policies for the YAM: hold still, and linear moves to waypoints."""

from __future__ import annotations

import numpy as np

from enpire_aspire.contracts import ACTION_DIM, ActionChunk, Observation


class HoldPolicy:
    """Repeat the current state. The safe no-op baseline."""

    name = "hold"

    def __init__(self, rows: int = 30, hz: float = 30.0):
        self.rows, self.hz = rows, hz

    def reset(self) -> None:
        return None

    def act(self, observation: Observation) -> ActionChunk:
        state = observation.state.to_vector()
        return ActionChunk(np.tile(state, (self.rows, 1)), hz=self.hz)

    def close(self) -> None:
        return None


class WaypointPolicy:
    """Move through 14-d targets in order, ``seconds`` per segment, then report done."""

    name = "waypoints"

    def __init__(self, targets: list[np.ndarray], seconds: float = 1.0, hz: float = 30.0):
        self.targets = [np.asarray(t, dtype=float).reshape(ACTION_DIM) for t in targets]
        self.seconds, self.hz = seconds, hz
        self._index = 0

    def reset(self) -> None:
        self._index = 0

    def act(self, observation: Observation) -> ActionChunk:
        start = observation.state.to_vector()
        if self._index >= len(self.targets):
            return ActionChunk(start[None, :], hz=self.hz, done=True)
        goal = self.targets[self._index]
        self._index += 1
        steps = max(1, int(round(self.seconds * self.hz)))
        fractions = np.linspace(1.0 / steps, 1.0, steps)[:, None]
        return ActionChunk(
            start + (goal - start) * fractions, hz=self.hz, done=self._index >= len(self.targets)
        )

    def close(self) -> None:
        return None


class GoalHintPolicy:
    """Mock-only: reads the mock env's goal hint and drives there. Used to test the chunk pipeline."""

    name = "goal_hint"

    def __init__(self, seconds: float = 1.0, hz: float = 30.0):
        self.seconds, self.hz = seconds, hz

    def reset(self) -> None:
        return None

    def act(self, observation: Observation) -> ActionChunk:
        goal = observation.state.to_vector()
        goal[0:6] = observation.extra["goal_hint"]
        goal[6] = 0.0
        return WaypointPolicy([goal], self.seconds, self.hz).act(observation)

    def close(self) -> None:
        return None
