"""BluPe-compatible custom end-point: GET /health and POST /act.

Register the public HTTPS URL in the BluPe playground as a custom end-point. Each /act call returns
30 rows x 14 absolute targets at 30 Hz (radians, grippers 0 closed to 1 open); BluPe executes every
third row at 10 Hz. Plug a model in with ``--backend py:module:factory``.
"""

from __future__ import annotations

import hmac
import importlib
import os
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel

from enpire_aspire.contracts import ACTION_DIM, ActionChunk, Observation, YamState
from enpire_aspire.imaging import from_b64_jpeg

NUM_ACTIONS = 30


class ActRequest(BaseModel):
    robot_id: str | None = None
    instruction: str = ""
    state: dict[str, Any] | list[float]
    images: dict[str, str] = {}
    action_units: str = "radians"
    gripper_units: str = "normalized_0_closed_1_open"


class ActBackend(Protocol):
    def predict(self, observation: Observation, instruction: str) -> np.ndarray: ...


class HoldBackend:
    """Returns the current state for every row. Safe default for wiring tests."""

    def predict(self, observation: Observation, instruction: str) -> np.ndarray:
        return np.tile(observation.state.to_vector(), (NUM_ACTIONS, 1))


class PolicyBackend:
    """Wraps any chunk policy from this package (e.g. a fine-tuned VLA wrapper)."""

    def __init__(self, policy):
        self.policy = policy

    def predict(self, observation: Observation, instruction: str) -> np.ndarray:
        chunk: ActionChunk = self.policy.act(observation)
        rows = chunk.actions
        if len(rows) >= NUM_ACTIONS:
            return rows[:NUM_ACTIONS]
        return np.vstack([rows, np.tile(rows[-1], (NUM_ACTIONS - len(rows), 1))])


def parse_state(state: Any) -> YamState:
    if isinstance(state, dict):
        return YamState(
            np.asarray(state["left_joints"], dtype=float),
            float(state["left_gripper"]),
            np.asarray(state["right_joints"], dtype=float),
            float(state["right_gripper"]),
        )
    return YamState.from_vector(state)


def load_backend(spec: str) -> ActBackend:
    if spec == "hold":
        return HoldBackend()
    if spec.startswith("py:"):
        module_name, _, factory = spec.removeprefix("py:").rpartition(":")
        return getattr(importlib.import_module(module_name), factory)()
    raise ValueError(f"unknown backend '{spec}' (use 'hold' or 'py:module:factory')")


def create_app(backend: ActBackend, *, robot_id: str = "yam-1", api_key_env: str = "ACT_API_KEY"):
    from fastapi import FastAPI, Header, HTTPException

    app = FastAPI(title="enpire-aspire act server")
    # BluPe's runner reads these back from /act and compares them to /health.
    identity = {
        "robot_id": robot_id,
        "model": getattr(backend, "model", type(backend).__name__),
        "revision": getattr(backend, "revision", "dev"),
        "device": getattr(backend, "device", "cpu"),
        "action_units": "radians",
        "gripper_units": "normalized_0_closed_1_open",
    }
    expected_key = os.environ.get(api_key_env)

    def check_auth(authorization: str | None) -> None:
        if not expected_key:
            return
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, expected_key):
            raise HTTPException(status_code=401, detail="bad or missing bearer key")

    @app.get("/health")
    def health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        return {**identity, "ok": True, "action_dim": ACTION_DIM, "num_actions": NUM_ACTIONS}

    @app.post("/act")
    def act(request: ActRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        if request.action_units != "radians":
            raise HTTPException(status_code=422, detail="only radians are supported")
        try:
            state = parse_state(request.state)
            images = {role: from_b64_jpeg(data) for role, data in request.images.items()}
        except (KeyError, ValueError) as error:
            raise HTTPException(status_code=422, detail=f"bad request: {error}") from error
        observation = Observation(state=state, images=images, extra={"robot_id": request.robot_id})
        actions = np.asarray(backend.predict(observation, request.instruction), dtype=float)
        if actions.shape != (NUM_ACTIONS, ACTION_DIM) or not np.all(np.isfinite(actions)):
            raise HTTPException(
                status_code=500,
                detail=f"backend returned {actions.shape}, need ({NUM_ACTIONS}, {ACTION_DIM})",
            )
        actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)
        return {**identity, "actions": actions.tolist()}

    return app
