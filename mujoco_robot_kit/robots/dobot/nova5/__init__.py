"""Dobot Nova 5."""

from pathlib import Path

from mujoco_robot_kit.robots.base import SerialArm

_HERE: Path = Path(__file__).parent


class Nova5(SerialArm):
    """Dobot Nova 5: only its data files differ from any SerialArm."""

    model_path: Path = _HERE / "nova5.xml"
    config_path: Path = _HERE / "config.yaml"
