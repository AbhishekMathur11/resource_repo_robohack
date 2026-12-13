"""Client for a BluPe-style custom end-point (GET /health, POST /act).

The same server can be registered in the BluPe playground as a custom end-point and evaluated
locally through this client, so a fine-tuned VLA is scored the same way in both places.
"""

from __future__ import annotations

import os

import httpx
import numpy as np

from enpire_aspire.contracts import ACTION_DIM, ActionChunk, Observation
from enpire_aspire.imaging import to_b64_jpeg

ACT_CHUNK_HZ = 30.0


def act_request(observation: Observation, *, robot_id: str, instruction: str) -> dict:
    state = observation.state
    return {
        "robot_id": robot_id,
        "instruction": instruction,
        "state": {
            "left_joints": [float(v) for v in state.left_joints],
            "left_gripper": float(state.left_gripper),
            "right_joints": [float(v) for v in state.right_joints],
            "right_gripper": float(state.right_gripper),
        },
        "images": {role: to_b64_jpeg(image) for role, image in observation.images.items()},
        "action_units": "radians",
        "gripper_units": "normalized_0_closed_1_open",
    }


class RemoteActPolicy:
    def __init__(
        self,
        base_url: str,
        *,
        instruction: str,
        robot_id: str = "yam-1",
        api_key_env: str = "ACT_API_KEY",
        actions_key: str = "actions",
        client: httpx.Client | None = None,
        timeout_s: float = 12.0,
    ):
        self.name = f"remote:{base_url}"
        self.instruction = instruction
        self.robot_id = robot_id
        self.actions_key = actions_key
        headers = {}
        key = os.environ.get(api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self.http = client or httpx.Client(base_url=base_url, timeout=timeout_s)
        self.http.headers.update(headers)
        self.health: dict | None = None

    def reset(self) -> None:
        if self.health is None:
            response = self.http.get("/health")
            response.raise_for_status()
            self.health = response.json()
            if int(self.health.get("action_dim", ACTION_DIM)) != ACTION_DIM:
                raise ValueError(f"end-point action_dim {self.health.get('action_dim')} != {ACTION_DIM}")

    def act(self, observation: Observation) -> ActionChunk:
        payload = act_request(observation, robot_id=self.robot_id, instruction=self.instruction)
        response = self.http.post("/act", json=payload)
        response.raise_for_status()
        actions = np.asarray(response.json()[self.actions_key], dtype=float)
        return ActionChunk(actions, hz=ACT_CHUNK_HZ, meta={"source": self.name})

    def close(self) -> None:
        self.http.close()
