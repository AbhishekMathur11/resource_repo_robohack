"""ENPIRE environment over BluPe's Session API (Robo-house YAM and YAM1).

Shapes follow BluPe's published API guide (sessions, lease, joint trajectories in degrees,
0-1 grippers, events WebSocket). Observation and event payloads are parsed defensively:
run ``ea blupe probe`` on site and check ``parse_observation`` against what it saves.

Real motion is opt-in: the env refuses to create a session unless ``confirm_motion=True``.
"""

from __future__ import annotations

import io
import json
import math
import time
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np

from enpire_aspire.contracts import (
    ACTION_DIM,
    ActionChunk,
    Observation,
    StepResult,
    VerificationResult,
    YamState,
)
from enpire_aspire.safety import YamLimits, clamp_steps, downsample

DEFAULT_BASE_URL = "https://yam-session-api.n5hthc3gj4cqy.us-east-1.cs.amazonlightsail.com"
MAX_WAYPOINTS_PER_PACKET = 300
MAX_WAYPOINTS_PER_SESSION = 3000


class MotionNotAuthorized(RuntimeError):
    pass


class ObservationSchemaError(ValueError):
    pass


def _first(payload: dict, *keys: str):
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def parse_observation(payload: dict) -> YamState:
    """Map a BluPe observation to radians. Accepts flat *_deg keys or nested per-arm objects."""
    body = payload.get("observation", payload)
    left_deg = _first(body, "left_joints_deg", "left_joint_positions_deg")
    right_deg = _first(body, "right_joints_deg", "right_joint_positions_deg")
    left_grip = _first(body, "left_gripper", "left_gripper_position")
    right_grip = _first(body, "right_gripper", "right_gripper_position")
    if left_deg is None and isinstance(body.get("arms"), dict):
        arms = body["arms"]
        left, right = arms.get("left", {}), arms.get("right", {})
        left_deg, right_deg = _first(left, "joints_deg"), _first(right, "joints_deg")
        left_grip, right_grip = _first(left, "gripper"), _first(right, "gripper")
    if left_deg is None or right_deg is None or left_grip is None or right_grip is None:
        raise ObservationSchemaError(
            f"unrecognized observation keys {sorted(body)}; run `ea blupe probe` and extend parse_observation"
        )
    return YamState(
        np.radians(np.asarray(left_deg, dtype=float)),
        float(left_grip),
        np.radians(np.asarray(right_deg, dtype=float)),
        float(right_grip),
    )


def trajectory_payload(
    rows_rad: np.ndarray,
    *,
    episode_id: str,
    lease_id: str,
    trajectory_id: str,
    first_step_id: int,
    cadence_hz: float,
) -> dict[str, Any]:
    """Build one BluPe trajectory packet from (N, 14) radian rows."""
    if len(rows_rad) > MAX_WAYPOINTS_PER_PACKET:
        raise ValueError(f"{len(rows_rad)} waypoints exceeds {MAX_WAYPOINTS_PER_PACKET} per packet")
    waypoints = []
    for offset, row in enumerate(rows_rad):
        waypoints.append(
            {
                "step_id": first_step_id + offset,
                "left_joints_deg": [round(math.degrees(v), 4) for v in row[0:6]],
                "right_joints_deg": [round(math.degrees(v), 4) for v in row[7:13]],
                "left_gripper": float(row[6]),
                "right_gripper": float(row[13]),
            }
        )
    return {
        "schema_version": 1,
        "episode_id": episode_id,
        "lease_id": lease_id,
        "trajectory_id": trajectory_id,
        "cadence_hz": float(cadence_hz),
        "waypoints": waypoints,
    }


# Session events are {"type", "payload", ...} (BluPe API guide, "Wait for control").
TERMINAL_STATES = {"complete", "resetting", "stopped", "timed_out", "disconnected", "safety_aborted"}


def _payload(message: dict) -> dict:
    payload = message.get("payload")
    return payload if isinstance(payload, dict) else {}


def _event_kind(message: dict) -> str:
    return str(message.get("type") or "")


def _lifecycle_state(message: dict) -> str | None:
    if _event_kind(message) == "lifecycle":
        return str(_payload(message).get("state") or "")
    if _event_kind(message) == "snapshot":
        return str(_payload(message).get("status") or "") or None
    return None


def _trajectory_status(message: dict, trajectory_id: str) -> str | None:
    """Final status of our packet, or None for anything else (including replayed results)."""
    payload = _payload(message)
    if _event_kind(message) != "trajectory_result" or payload.get("replayed") is True:
        return None
    if payload.get("trajectory_id") != trajectory_id:
        return None
    status = str(payload.get("status") or "")
    return status if status in {"completed", "rejected", "aborted"} else None


class BluPeYamEnv:
    action_kind = "chunk"
    cameras = ("top", "left", "right")

    def __init__(
        self,
        *,
        instruction: str,
        robot_id: str = "yam-1",
        base_url: str = DEFAULT_BASE_URL,
        run_duration_s: int = 300,
        cadence_hz: float = 10.0,
        confirm_motion: bool = False,
        verifier: Callable[[Observation], VerificationResult] | None = None,
        reset_fn: Callable[[], None] | None = None,
        limits: YamLimits | None = None,
        runner_name: str = "enpire-aspire",
        wait_timeout_s: float = 900.0,
        client: httpx.Client | None = None,
    ):
        self.instruction = instruction
        self.robot_id = robot_id
        self.run_duration_s = int(run_duration_s)
        self.cadence_hz = float(cadence_hz)
        self.confirm_motion = confirm_motion
        self.verifier = verifier
        self.reset_fn = reset_fn or self._ask_operator_reset
        self.limits = limits or YamLimits()
        self.runner_name = runner_name
        self.wait_timeout_s = wait_timeout_s
        self.http = client or httpx.Client(base_url=base_url, timeout=30.0)
        self.base_url = str(self.http.base_url).rstrip("/")
        self._session: dict[str, Any] | None = None
        self._ws = None
        self._next_step = 0
        self._packets = 0
        self._last_obs: Observation | None = None

    @staticmethod
    def _ask_operator_reset() -> None:
        input("[ea] Reset the scene, step clear of the robot, then press Enter: ")

    # ---- public reads -------------------------------------------------
    def _camera(self, role: str) -> np.ndarray:
        from PIL import Image

        response = self.http.get(f"/v1/robots/{self.robot_id}/cameras/{role}.jpg")
        response.raise_for_status()
        return np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB"))

    def observe(self) -> Observation:
        response = self.http.get(f"/v1/robots/{self.robot_id}/observation")
        response.raise_for_status()
        state = parse_observation(response.json())
        images = {role: self._camera(role) for role in self.cameras}
        self._last_obs = Observation(state=state, images=images, t=time.time())
        return self._last_obs

    # ---- session lifecycle -------------------------------------------
    def _auth(self) -> dict[str, str]:
        assert self._session is not None
        return {"Authorization": f"Bearer {self._session['session_capability']}"}

    def _open_events(self) -> None:
        from websockets.sync.client import connect

        url = self._session.get("events_url") or f"/v1/sessions/{self._session['session_id']}/events"
        if url.startswith("/"):
            url = self.base_url.replace("https://", "wss://").replace("http://", "ws://") + url
        self._ws = connect(url, additional_headers=self._auth(), open_timeout=30)

    def _wait_for(self, predicate: Callable[[dict], bool], timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            raw = self._ws.recv(timeout=max(0.1, deadline - time.monotonic()))
            message = json.loads(raw)
            if _event_kind(message) == "queue_update":
                print(f"[ea] session queued (position {_payload(message).get('position')})")
            if predicate(message):
                return message
            state = _lifecycle_state(message)
            if state in TERMINAL_STATES:
                raise RuntimeError(
                    f"session ended ({state}) while waiting: {_payload(message).get('reason')}"
                )
            if _event_kind(message) == "error":
                raise RuntimeError(f"session error: {_payload(message)}")
        raise TimeoutError("timed out waiting for BluPe session event")

    def reset(self, *, seed: int | None = None) -> Observation:
        if not self.confirm_motion:
            raise MotionNotAuthorized("real YAM motion needs confirm_motion=True (CLI: --confirm-motion)")
        self.close()
        self.reset_fn()
        body = {
            "schema_version": 1,
            "robot_id": self.robot_id,
            "prompt": self.instruction,
            "run_duration_s": self.run_duration_s,
            "runner_name": self.runner_name,
            "cadence_hz": self.cadence_hz,
        }
        response = self.http.post("/v1/sessions", json=body)
        response.raise_for_status()
        self._session = response.json()
        self._next_step = 0
        self._packets = 0
        self._open_events()
        self._wait_for(lambda m: _lifecycle_state(m) == "running", self.wait_timeout_s)
        return self.observe()

    def step(self, action: ActionChunk) -> StepResult:
        if self._session is None:
            raise RuntimeError("call reset() before step()")
        start = self._last_obs.state.to_vector() if self._last_obs else self.observe().state.to_vector()
        if action.actions.shape[1] != ACTION_DIM:
            raise ValueError(f"YAM takes {ACTION_DIM}-wide chunks, got {action.actions.shape[1]}")
        rows = downsample(action, self.cadence_hz)
        safe, clipped = clamp_steps(start, rows, self.limits)
        if self._next_step + len(safe) > MAX_WAYPOINTS_PER_SESSION:
            return StepResult(observation=self.observe(), truncated=True, info={"reason": "waypoint_budget"})
        trajectory_id = f"{self._session['episode_id']}_t{self._packets}"
        packet = trajectory_payload(
            safe,
            episode_id=self._session["episode_id"],
            lease_id=self._session["lease_id"],
            trajectory_id=trajectory_id,
            first_step_id=self._next_step,
            cadence_hz=self.cadence_hz,
        )
        response = self.http.post(
            f"/v1/sessions/{self._session['session_id']}/trajectories", json=packet, headers=self._auth()
        )
        response.raise_for_status()
        result = self._wait_for(
            lambda m: _trajectory_status(m, trajectory_id) is not None,
            timeout_s=len(safe) / self.cadence_hz + 30.0,
        )
        self._next_step += len(safe)
        self._packets += 1
        status = _trajectory_status(result, trajectory_id)
        observation = self.observe()
        return StepResult(
            observation=observation,
            terminated=bool(action.done),
            truncated=status != "completed",
            info={"trajectory_id": trajectory_id, "status": status, "clipped_rows": clipped},
        )

    def verify(self) -> VerificationResult:
        observation = self._last_obs or self.observe()
        if self.verifier is None:
            raise RuntimeError("blupe_yam needs a verifier (claude_judge or human)")
        return self.verifier(observation)

    def close(self) -> None:
        if self._session is not None:
            try:
                self.http.post(
                    f"/v1/sessions/{self._session['session_id']}/stop",
                    json={"reason": "policy_complete"},
                    headers=self._auth(),
                )
            except httpx.HTTPError as error:
                print(f"[ea] stop request failed: {error}")
            self._session = None
        if self._ws is not None:
            self._ws.close()
            self._ws = None


def probe(base_url: str = DEFAULT_BASE_URL, robot_id: str | None = None, out_dir=None) -> dict[str, Any]:
    """Save the public, unauthenticated endpoints so the parsers can be checked on site."""
    from pathlib import Path

    out = Path(out_dir or "blupe_probe")
    out.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Any] = {}
    with httpx.Client(base_url=base_url, timeout=30.0) as http:
        paths = ["/v1/robots", "/v1/contracts"]
        if robot_id:
            paths += [
                f"/v1/robots/{robot_id}/{p}" for p in ("observation", "calibration", "camera-poses", "queue")
            ]
        for path in paths:
            try:
                response = http.get(path)
                body = (
                    response.json() if "json" in response.headers.get("content-type", "") else response.text
                )
                saved[path] = {"status": response.status_code, "body": body}
            except httpx.HTTPError as error:
                saved[path] = {"error": str(error)}
    (out / "probe.json").write_text(json.dumps(saved, indent=2, default=str))
    return saved
