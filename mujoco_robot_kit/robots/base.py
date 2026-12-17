"""Generic serial arm that lives in a shared MuJoCo model."""

from pathlib import Path

import numpy as np
import yaml
from mujoco import MjData, MjModel
from numpy.typing import ArrayLike, NDArray

from mujoco_robot_kit.kinematics.chain import Chain
from mujoco_robot_kit.motion.trajectory import JointTrajectory, plan_joint_move


class SerialArm:
    """Generic serial manipulator bound to a MuJoCo model and data instance.

    Subclasses must define ``model_path`` and ``config_path`` pointing to the
    arm's MuJoCo XML/MJCF model and YAML configuration file.

    Parameters
    ----------
    prefix : str, optional
        Name prefix applied to joints, links, and actuators in a shared
        MuJoCo model (default is ``""``).
    """

    model_path: Path
    config_path: Path

    def __init__(self, prefix: str = "") -> None:
        self.prefix: str = prefix

        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.joint_names: tuple[str, ...] = tuple(config["joints"])
        self.max_velocity = np.radians(config["max_velocity_deg"])  # rad/s
        self.home = np.radians(config["home_deg"])
        self.max_linear_speed = float(config["max_linear_speed"])  # m/s
        self.max_angular_speed = float(
            np.radians(config["max_angular_speed_deg"]),
        )

        if not (len(self.joint_names) == len(self.max_velocity) == len(self.home)):
            raise ValueError("config lists must have one value per joint")

        self._plan: JointTrajectory | None = None

    def bind(self, model: MjModel, data: MjData) -> None:
        """Bind this arm to a MuJoCo model and data instance by prefixed name.

        Resolves the kinematic chain from ``<prefix>base_link`` to
        ``<prefix>flange`` and looks up actuator IDs for each joint.

        Parameters
        ----------
        model : MjModel
            MuJoCo model containing the arm's bodies, joints, and actuators.
        data : MjData
            MuJoCo simulation state associated with ``model``.
        """
        p: str = self.prefix
        names: list[str] = [p + name for name in self.joint_names]
        self.chain = Chain(
            model,
            names,
            base=f"{p}base_link",
            tip=f"{p}flange",
        )
        self._act_ids = [
            model.actuator(f"{p}actuator_{i}").id for i in range(1, self.chain.n + 1)
        ]
        self._data = data
        self._plan = None

    def reset(self) -> None:
        """Place the arm at home with zero velocity and clear active plans."""
        self._data.qpos[self.chain.qpos_adr] = self.home
        self._data.qvel[self.chain.dof_adr] = 0.0
        self._data.ctrl[self._act_ids] = self.home
        self._plan = None

    @property
    def q(self) -> NDArray[np.float64]:
        """Current joint positions in radians as a new array copy."""
        return self._data.qpos[self.chain.qpos_adr].copy()

    def move_j(self, target: ArrayLike) -> float:
        """Plan a point-to-point joint move to ``target``.

        Parameters
        ----------
        target : ArrayLike
            Target joint angles in radians, matching the arm's degree of
            freedom count and joint limits.

        Returns
        -------
        float
            Total trajectory duration in seconds.

        Raises
        ------
        ValueError
            If ``target`` does not match the number of joints in the chain or
            falls outside ``[q_min, q_max]``.
        """
        target = np.asarray(target, dtype=float)
        if target.shape != (self.chain.n,):
            raise ValueError(f"target must have {self.chain.n} values")
        if np.any(target < self.chain.q_min) or np.any(
            target > self.chain.q_max,
        ):
            raise ValueError("target is outside the joint limits")
        start = self._data.ctrl[self._act_ids].copy()
        self._plan = plan_joint_move(start, target, self.max_velocity)
        self._t0 = self._data.time
        return self._plan.duration

    def update(self) -> None:
        """Write the current trajectory sample to actuator controls.

        Should be called once per simulation tick before ``mujoco.mj_step``.
        Clears the active plan once its duration has elapsed.
        """
        if self._plan is None:
            return
        t = self._data.time - self._t0
        self._data.ctrl[self._act_ids] = self._plan.sample(t)
        if t >= self._plan.duration:
            self._plan = None

    @property
    def is_busy(self) -> bool:
        """Whether a joint trajectory is currently active."""
        return self._plan is not None
