"""Rotation helpers (pure numpy, no MuJoCo)."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rotation_error(r_current: ArrayLike, r_target: ArrayLike) -> NDArray[np.float64]:
    """Rotation vector that turns r_current into r_target.

    Solves ``r_target = Exp(w) @ r_current`` for ``w``. Both matrices and the
    result are in the same frame. The vector's direction is the rotation axis
    and its length is the angle in radians, in [0, pi].

    Parameters
    ----------
    r_current : ArrayLike
        Current orientation, a (3, 3) rotation matrix.
    r_target : ArrayLike
        Wanted orientation, a (3, 3) rotation matrix.

    Returns
    -------
    NDArray[np.float64]
        Rotation vector w, shape (3,).
    """
    delta = np.asarray(r_target, dtype=float) @ np.asarray(r_current, dtype=float).T

    # The antisymmetric part of delta equals sin(angle) * axis.
    v = 0.5 * np.array(
        [
            delta[2, 1] - delta[1, 2],
            delta[0, 2] - delta[2, 0],
            delta[1, 0] - delta[0, 1],
        ]
    )
    s = float(np.linalg.norm(v))  # sin(angle)
    c = 0.5 * (np.trace(delta) - 1.0)  # cos(angle)
    angle = float(np.arctan2(s, c))

    if s > 1e-6:
        return v * (angle / s)
    if c > 0.0:
        return v  # angle is about 0, so w is about sin(angle) * axis
    # Angle is about pi: sin(angle) carries no direction, use delta = 2aa' - I.
    b = 0.5 * (delta + np.eye(3))
    k = int(np.argmax(np.diag(b)))
    axis = b[:, k] / np.sqrt(b[k, k])
    if axis @ v < 0.0:
        axis = -axis

    return angle * axis


def rotation_exp(w: ArrayLike) -> NDArray[np.float64]:
    """Rotation matrix for the rotation vector w (axis times angle in radians).

    The inverse of rotation_error: ``rotation_exp(w) @ r_current`` is r_target.
    """
    w = np.asarray(w, dtype=float)
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)

    x, y, z = w / angle
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
