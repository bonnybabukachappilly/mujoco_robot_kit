import importlib.metadata
import tomllib
from pathlib import Path

import mujoco_robot_kit

PYPROJECT = Path(__file__).parent.parent / "pyproject.toml"


def test_version():
    with PYPROJECT.open("rb") as f:
        declared = tomllib.load(f)["project"]["version"]
    assert importlib.metadata.version("mujoco-robot-kit") == declared


def test_import():
    assert mujoco_robot_kit.__name__ == "mujoco_robot_kit"
