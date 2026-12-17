"""Generic serial arm that lives in a shared MuJoCo model."""

from pathlib import Path

import numpy as np
import yaml
from mujoco import MjData, MjModel
from numpy.typing import ArrayLike, NDArray

from mujoco_robot_kit.kinematics.chain import Chain
from mujoco_robot_kit.kinematics.rotation import rotation_error, rotation_exp
from mujoco_robot_kit.motion.trajectory import (
    JointTrajectory,
    PathTrajectory,
    line_fractions,
    plan_joint_move,
    plan_line_move,
)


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

        self._plan: JointTrajectory | PathTrajectory | None = None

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

    def move_l(self, pos: ArrayLike, rot: ArrayLike | None = None) -> float:
        """Plan a straight flange move in the base frame.

        Keeps the current flange orientation when ``rot`` is ``None``. Leaves
        any active plan unchanged if ``ValueError`` is raised.

        Parameters
        ----------
        pos : ArrayLike
            Target flange position ``(x, y, z)`` in meters in the base frame.
        rot : ArrayLike or None, optional
            Target 3x3 flange rotation matrix in the base frame; defaults to
            the starting orientation when ``None``.

        Returns
        -------
        float
            Total trajectory duration in seconds.

        Raises
        ------
        ValueError
            If ``pos`` is not three finite values, ``rot`` is not a valid 3x3
            rotation matrix, or any sampled point along the path is unreachable.
        """
        start_q = self._data.ctrl[self._act_ids].copy()
        start_pos, start_rot = self.chain.forward(start_q)
        pos = np.asarray(pos, dtype=float)
        rot = start_rot if rot is None else np.asarray(rot, dtype=float)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("pos must be 3 finite values")
        if (
            rot.shape != (3, 3)
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
            or np.linalg.det(rot) < 0
        ):
            raise ValueError("rot must be a 3x3 rotation matrix")

        delta = pos - start_pos
        w: NDArray[np.float64] = rotation_error(start_rot, rot)
        distance = float(np.linalg.norm(delta))
        angle = float(np.linalg.norm(w))

        path = [start_q]
        for f in line_fractions(distance, angle)[1:]:
            try:
                q = self.chain.solve_ik(
                    start_pos + f * delta,
                    rotation_exp(f * w) @ start_rot,
                    path[-1],
                )
            except ValueError as err:
                raise ValueError(
                    f"unreachable at {f:.0%} of the line: {err}",
                ) from err
            path.append(q)

        self._plan = plan_line_move(
            path,
            distance,
            angle,
            self.max_velocity,
            self.max_linear_speed,
            self.max_angular_speed,
        )
        self._t0 = self._data.time
        return self._plan.duration
