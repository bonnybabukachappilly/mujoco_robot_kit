"""Generic serial arm that lives in a shared MuJoCo model."""

from pathlib import Path

import numpy as np
import yaml
from mujoco import MjData, MjModel
from numpy.typing import NDArray

from mujoco_robot_kit.kinematics.chain import Chain


class SerialArm:
    """A serial arm. Subclasses give model_path and config_path."""

    model_path: Path
    config_path: Path

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.joint_names: tuple[str, ...] = tuple(config["joints"])
        self.max_velocity = np.radians(config["max_velocity_deg"])  # rad/s
        self.home = np.radians(config["home_deg"])
        self.max_linear_speed = float(config["max_linear_speed"])  # m/s
        self.max_angular_speed = float(np.radians(config["max_angular_speed_deg"]))
        if not len(self.joint_names) == len(self.max_velocity) == len(self.home):
            raise ValueError("config lists must have one value per joint")

    def bind(self, model: MjModel, data: MjData) -> None:
        """Find this copy's joints, sites and actuators by prefixed name."""
        p = self.prefix
        names = [p + name for name in self.joint_names]
        self.chain = Chain(model, names, base=p + "base_link", tip=f"{p}flange")
        self._act_ids = [
            model.actuator(f"{p}actuator_{i}").id for i in range(1, self.chain.n + 1)
        ]
        self._data = data

    def reset(self) -> None:
        """Place the arm at home, at rest, and command it to stay there."""
        self._data.qpos[self.chain.qpos_adr] = self.home
        self._data.qvel[self.chain.dof_adr] = 0.0
        self._data.ctrl[self._act_ids] = self.home

    @property
    def q(self) -> NDArray[np.float64]:
        """Measured joint positions in radians (a copy)."""
        return self._data.qpos[self.chain.qpos_adr].copy()
