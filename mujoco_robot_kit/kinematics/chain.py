"""Generic kinematic chain: forward kinematics, Jacobian and inverse kinematics."""

from collections.abc import Sequence

import numpy as np
from mujoco import (
    MjData,
    MjModel,
    mj_comPos,
    mj_jacSite,
    mj_kinematics,
    mj_name2id,
    mjtJoint,
    mjtObj,
)
from numpy.typing import ArrayLike, NDArray

from mujoco_robot_kit.kinematics.rotation import rotation_error

# Joint types with exactly one entry in qpos and one in qvel.
_ONE_DOF: set[int] = {
    int(mjtJoint.mjJNT_HINGE),
    int(mjtJoint.mjJNT_SLIDE),
}
# IK settings (brief section 7).
_DAMPING = 0.05  # lambda in the damped least squares step
_POS_TOL = 1e-4  # m
_ROT_TOL = 1e-3  # rad
_MAX_STEP = 0.5  # rad, largest change of one joint per iteration
_MAX_ITER = 100


def _lookup(model: MjModel, kind: mjtObj, label: str, name: str) -> int:
    """Return the id of a named object, or raise ValueError if it is missing.

    ``mj_name2id`` returns -1 for an unknown name. Used as an index, -1 would
    silently select the last element, so it is turned into an error here.
    """
    index = mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"no {label} named {name!r} in the model")

    return index


class Chain:
    """A serial chain: ordered joints between a base body and a tip site.

    The chain only reads the model. It never touches the simulation's MjData;
    all computations use a private scratch MjData. Names must already include
    any component prefix (for example "left/joint_1").

    Attributes
    ----------
    model : MjModel
        The model the chain belongs to.
    joints : tuple[str, ...]
        Joint names, in the order the caller gave them.
    base_id : int
        Id of the base body. Poses are expressed in its frame.
    tip_id : int
        Id of the tip site.
    qpos_adr : NDArray[np.intp]
        Index of each joint in ``data.qpos``.
    dof_adr : NDArray[np.intp]
        Index of each joint in ``data.qvel`` (and the Jacobian column).
    """

    def __init__(
        self,
        model: MjModel,
        joints: Sequence[str],
        base: str,
        tip: str,
    ) -> None:
        """Resolve and validate names.

        Parameters
        ----------
        model : MjModel
            Compiled model that contains every named object.
        joints : Sequence[str]
            Names of hinge or slide joints, in chain order.
        base : str
            Name of the base body. Poses are expressed in its frame.
        tip : str
            Name of the tip site (a flange, or later a tool centre point).

        Raises
        ------
        ValueError
            If the list is empty or has duplicates, a name is unknown, a joint is
            not a hinge or slide, the tip is not below the base, or a joint is not
            between the base and the tip.
        """
        if len(joints) == 0:
            raise ValueError("at least one joint is required")
        if len(set(joints)) != len(joints):
            raise ValueError("duplicate joint names")

        body = mjtObj.mjOBJ_BODY
        site = mjtObj.mjOBJ_SITE
        joint = mjtObj.mjOBJ_JOINT

        self.model: MjModel = model
        self.joints: tuple[str, ...] = tuple(joints)
        self.base_id: int = _lookup(model, body, "body", base)
        self.tip_id: int = _lookup(model, site, "site", tip)
        joint_ids: list[int] = [_lookup(model, joint, "joint", n) for n in joints]

        for name, jid in zip(joints, joint_ids, strict=True):
            if int(model.jnt_type[jid]) not in _ONE_DOF:
                raise ValueError(f"joint {name!r} is not a hinge or slide joint")

        # Bodies strictly below the base, on the path down to the tip.
        path: set[int] = set()
        current = int(model.site_bodyid[self.tip_id])
        while current != self.base_id:
            if current == 0:
                raise ValueError("tip site is not below the base body")
            path.add(current)
            current = int(model.body_parentid[current])

        for name, jid in zip(joints, joint_ids, strict=True):
            if int(model.jnt_bodyid[jid]) not in path:
                raise ValueError(f"joint {name!r} is not between the base and the tip")

        self.qpos_adr: NDArray[np.intp] = np.array(
            [model.jnt_qposadr[j] for j in joint_ids], dtype=np.intp
        )
        self.dof_adr: NDArray[np.intp] = np.array(
            [model.jnt_dofadr[j] for j in joint_ids], dtype=np.intp
        )

        self.q_min: NDArray[np.float64] = np.full(len(joint_ids), -np.inf)
        self.q_max: NDArray[np.float64] = np.full(len(joint_ids), np.inf)
        for i, j in enumerate(joint_ids):
            if model.jnt_limited[j]:
                self.q_min[i], self.q_max[i] = model.jnt_range[j]

        self._data: MjData = MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    @property
    def n(self) -> int:
        """Number of joints in the chain."""
        return len(self.joints)

    def _check_q(self, q: ArrayLike) -> NDArray[np.float64]:
        """Return q as a float array of length n, or raise ValueError."""
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n,):
            raise ValueError(f"q must have shape ({self.n},), got {q.shape}")
        if not np.isfinite(q).all():
            raise ValueError("q must be finite")

        return q

    def _update(self, q: ArrayLike) -> None:
        """Write q into the scratch data and run forward kinematics.

        Parameters
        ----------
        q : ArrayLike
            Joint positions, one per chain joint (radians for hinges, metres for
            slides). Checked by ``_check_q``.
        """
        q = self._check_q(q)
        self._data.qpos[self.qpos_adr] = q
        mj_kinematics(self.model, self._data)

    def forward(self, q: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute the tip pose for joint angles q, in the base frame.

        Parameters
        ----------
        q : ArrayLike
            Joint positions, one per chain joint (radians for hinges, metres for
            slides).

        Returns
        -------
        tuple[NDArray[np.float64], NDArray[np.float64]]
            Position (3,) in metres and rotation matrix (3, 3).

        Raises
        ------
        ValueError
            If q has the wrong shape or contains NaN or infinity.
        """
        self._update(q)

        p_tip = self._data.site_xpos[self.tip_id]
        r_tip = self._data.site_xmat[self.tip_id].reshape(3, 3)
        p_base = self._data.xpos[self.base_id]
        r_base = self._data.xmat[self.base_id].reshape(3, 3)

        return r_base.T @ (p_tip - p_base), r_base.T @ r_tip

    def jacobian(self, q: ArrayLike) -> NDArray[np.float64]:
        """Compute the 6xN tip Jacobian at q, in the base frame.

        Rows 0-2 map joint speeds to tip linear velocity, rows 3-5 to tip
        angular velocity. Column order follows the joint list.

        Parameters
        ----------
        q : ArrayLike
            Joint positions, one per chain joint.

        Returns
        -------
        NDArray[np.float64]
            Jacobian of shape (6, N).

        Raises
        ------
        ValueError
            If q has the wrong shape or contains NaN or infinity.
        """
        self._update(q)
        mj_comPos(self.model, self._data)
        mj_jacSite(self.model, self._data, self._jacp, self._jacr, self.tip_id)

        r_base_t = self._data.xmat[self.base_id].reshape(3, 3).T
        linear = r_base_t @ self._jacp[:, self.dof_adr]
        angular = r_base_t @ self._jacr[:, self.dof_adr]
        return np.vstack((linear, angular))

    def solve_ik(
        self,
        target_pos: ArrayLike,
        target_rot: ArrayLike,
        q0: ArrayLike,
        *,
        max_iter: int = _MAX_ITER,
    ) -> NDArray[np.float64]:
        """Find joint positions that put the tip at a target pose.

        Damped least squares, seeded from q0, with the joints kept inside their
        limits. Target and result use the base frame, like forward().

        Parameters
        ----------
        target_pos : ArrayLike
            Wanted tip position, shape (3,), in metres.
        target_rot : ArrayLike
            Wanted tip orientation, a (3, 3) rotation matrix.
        q0 : ArrayLike
            Starting joint positions. Different seeds can give different
            solutions; pass the previous solution to stay on the same branch.
        max_iter : int, optional
            Largest number of iterations.

        Returns
        -------
        NDArray[np.float64]
            Joint positions, one per chain joint.

        Raises
        ------
        ValueError
            If an input has the wrong shape or is not finite, or if the target
            is not reached within the tolerances in max_iter iterations.
        """
        pos_goal: NDArray = np.asarray(target_pos, dtype=float)
        rot_goal: NDArray = np.asarray(target_rot, dtype=float)
        if pos_goal.shape != (3,) or rot_goal.shape != (3, 3):
            raise ValueError("target_pos must have shape (3,), target_rot (3, 3)")
        if not (np.isfinite(pos_goal).all() and np.isfinite(rot_goal).all()):
            raise ValueError("target must be finite")

        q: NDArray[np.float64] = np.clip(self._check_q(q0), self.q_min, self.q_max)
        damping = _DAMPING**2 * np.eye(6)

        for iteration in range(max_iter + 1):
            pos, rot = self.forward(q)
            error: NDArray[np.float64] = np.concatenate(
                (pos_goal - pos, rotation_error(rot, rot_goal))
            )
            pos_err = float(np.linalg.norm(error[:3]))
            rot_err = float(np.linalg.norm(error[3:]))
            if pos_err < _POS_TOL and rot_err < _ROT_TOL:
                return q
            if iteration == max_iter:
                break

            jac: NDArray[np.float64] = self.jacobian(q)
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping, error)
            biggest = float(np.max(np.abs(step)))
            if biggest > _MAX_STEP:
                step *= _MAX_STEP / biggest
            q = np.clip(q + step, self.q_min, self.q_max)

        raise ValueError(
            f"IK did not converge in {max_iter} iterations "
            f"(position error {pos_err:.3g} m, rotation error {rot_err:.3g} rad)"
        )
