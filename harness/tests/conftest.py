from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1]
REPO = HARNESS.parent


@pytest.fixture(autouse=True)
def repo_root_env(monkeypatch):
    monkeypatch.setenv("EA_REPO_ROOT", str(REPO))


@pytest.fixture
def skills_copy(tmp_path):
    import shutil

    target = tmp_path / "skills"
    shutil.copytree(HARNESS / "skills", target)
    return target
