"""Hardware adapters for teleop. Real drivers import lazily; fakes are for tests and dry runs.

- ``EnpireYamLeader`` reads ENPIRE's YAM leader servers (``arm_server.py --mode leader``, ports
  11335/11336). ``get_info`` returns 6 joint angles in radians plus the teaching-handle gripper (0-1).
- ``LeRobotBiSO101`` drives two SO-101 followers through LeRobot's ``BiSOFollower`` (LeRobot 0.7):
  joints in degrees (``use_degrees=True``), gripper 0-100, keys like ``left_shoulder_pan.pos``.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from enpire_aspire.profiles import SO101, YAM


class LeaderArms(Protocol):
    def read(self) -> tuple[np.ndarray, np.ndarray]: ...

    def close(self) -> None: ...


class FollowerArms(Protocol):
    def read_state(self) -> np.ndarray: ...

    def read_images(self) -> dict[str, np.ndarray]: ...

    def write(self, target: np.ndarray) -> None: ...

    def close(self) -> None: ...


class EnpireYamLeader:
    def __init__(self, host: str = "127.0.0.1", left_port: int = 11335, right_port: int = 11336):
        import portal

        self._left = portal.Client(f"{host}:{left_port}")
        self._right = portal.Client(f"{host}:{right_port}")
        self.io_inputs: tuple[Any, Any] = (None, None)

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        left_future, right_future = self._left.get_info(), self._right.get_info()
        (left, left_io), (right, right_io) = left_future.result(), right_future.result()
        self.io_inputs = (left_io, right_io)
        return np.asarray(left, dtype=float), np.asarray(right, dtype=float)

    def close(self) -> None:
        for client in (self._left, self._right):
            getattr(client, "close", lambda: None)()


class LeRobotBiSO101:
    def __init__(
        self,
        left_port: str,
        right_port: str,
        *,
        robot_id: str = "bi_so101",
        cameras: dict[str, dict[str, Any]] | None = None,
        max_relative_target: float | None = 10.0,
        calibrate: bool = True,
    ):
        from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
        from lerobot.robots.so_follower import SOFollowerConfig

        camera_configs = {}
        if cameras:
            from lerobot.cameras.opencv import OpenCVCameraConfig

            camera_configs = {name: OpenCVCameraConfig(**spec) for name, spec in cameras.items()}
        config = BiSOFollowerConfig(
            id=robot_id,
            left_arm_config=SOFollowerConfig(port=left_port, max_relative_target=max_relative_target),
            right_arm_config=SOFollowerConfig(port=right_port, max_relative_target=max_relative_target),
            cameras=camera_configs,
        )
        self.robot = BiSOFollower(config)
        self.robot.connect(calibrate=calibrate)
        self.keys = [f"{name}.pos" for name in SO101.bimanual_names()]
        self.camera_names = list(camera_configs)
        self._last_obs: dict[str, Any] = {}

    def _observe(self) -> dict[str, Any]:
        self._last_obs = self.robot.get_observation()
        return self._last_obs

    def read_state(self) -> np.ndarray:
        obs = self._observe()
        return np.asarray([float(obs[key]) for key in self.keys])

    def read_images(self) -> dict[str, np.ndarray]:
        obs = self._last_obs or self._observe()
        return {name: np.asarray(obs[name]) for name in self.camera_names if name in obs}

    def write(self, target: np.ndarray) -> None:
        self.robot.send_action({key: float(value) for key, value in zip(self.keys, target, strict=True)})

    def close(self) -> None:
        self.robot.disconnect()


class FakeYamLeader:
    """Plays back a list of (left, right) leader readings; repeats the last one."""

    def __init__(self, readings: list[tuple[np.ndarray, np.ndarray]]):
        self.readings = readings
        self.index = 0

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        reading = self.readings[min(self.index, len(self.readings) - 1)]
        self.index += 1
        return np.asarray(reading[0], dtype=float), np.asarray(reading[1], dtype=float)

    def close(self) -> None:
        return None


class FakeSO101:
    """Follower that tracks its command exactly. Records every write."""

    def __init__(self, start: np.ndarray | None = None):
        self.state = np.zeros(SO101.bimanual_dim) if start is None else np.asarray(start, dtype=float)
        self.writes: list[np.ndarray] = []

    def read_state(self) -> np.ndarray:
        return self.state.copy()

    def read_images(self) -> dict[str, np.ndarray]:
        return {"top": np.zeros((48, 64, 3), dtype=np.uint8)}

    def write(self, target: np.ndarray) -> None:
        self.state = np.asarray(target, dtype=float).copy()
        self.writes.append(self.state.copy())

    def close(self) -> None:
        return None


def yam_home() -> np.ndarray:
    return np.r_[np.zeros(YAM.arm_joints), 1.0]
