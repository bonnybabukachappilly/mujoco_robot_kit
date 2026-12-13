import importlib.metadata

import mujoco_robot_kit


def test_version():
    assert importlib.metadata.version("mujoco-robot-kit") == "0.1.0"


def test_import():
    assert mujoco_robot_kit.__name__ == "mujoco_robot_kit"
