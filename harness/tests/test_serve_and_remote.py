import numpy as np
import pytest
from fastapi.testclient import TestClient

from enpire_aspire.contracts import Observation, YamState
from enpire_aspire.policies.remote_act import RemoteActPolicy
from enpire_aspire.serve import HoldBackend, create_app


def _observation():
    state = YamState.from_vector(np.r_[np.linspace(-0.5, 0.5, 6), 0.8, np.zeros(6), 0.3])
    image = np.full((360, 640, 3), 120, dtype=np.uint8)
    return Observation(state=state, images={"top": image, "left": image, "right": image})


def test_health_matches_blupe_contract():
    client = TestClient(create_app(HoldBackend()))
    body = client.get("/health").json()
    for key, value in {
        "ok": True,
        "robot_id": "yam-1",
        "action_dim": 14,
        "num_actions": 30,
        "action_units": "radians",
        "gripper_units": "normalized_0_closed_1_open",
    }.items():
        assert body[key] == value
    act = client.post("/act", json={"state": [0.0] * 14}).json()
    assert {k: act[k] for k in ("robot_id", "model", "revision", "device")} == {
        k: body[k] for k in ("robot_id", "model", "revision", "device")
    }


def test_remote_policy_round_trip_through_server():
    client = TestClient(create_app(HoldBackend()))
    policy = RemoteActPolicy("http://testserver", instruction="hold", client=client)
    policy.reset()
    observation = _observation()
    chunk = policy.act(observation)
    assert chunk.actions.shape == (30, 14) and chunk.hz == 30.0
    np.testing.assert_allclose(chunk.actions[0], observation.state.to_vector())


def test_bearer_key_is_enforced(monkeypatch):
    monkeypatch.setenv("ACT_API_KEY", "secret-test-key")
    client = TestClient(create_app(HoldBackend()))
    assert client.get("/health").status_code == 401
    assert client.get("/health", headers={"Authorization": "Bearer secret-test-key"}).status_code == 200


def test_backend_shape_is_checked():
    class Broken:
        def predict(self, observation, instruction):
            return np.zeros((10, 14))

    client = TestClient(create_app(Broken()))
    response = client.post("/act", json={"state": [0.0] * 14})
    assert response.status_code == 500


@pytest.mark.parametrize("state", [[0.0] * 13, {"left_joints": [0] * 6}])
def test_bad_state_is_rejected(state):
    client = TestClient(create_app(HoldBackend()))
    assert client.post("/act", json={"state": state}).status_code == 422
