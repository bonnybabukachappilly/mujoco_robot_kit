"""Tests for mujoco_robot_kit.kinematics.rotation."""

import numpy as np
import pytest

from mujoco_robot_kit.kinematics.rotation import rotation_error

X, Y, Z = np.eye(3)


def rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix about an axis, by Rodrigues' formula."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def test_identity_gives_zero() -> None:
    """Equal orientations have no error."""
    np.testing.assert_allclose(rotation_error(np.eye(3), np.eye(3)), 0, atol=1e-15)


@pytest.mark.parametrize("axis", [X, Y, Z])
def test_single_axis(axis: np.ndarray) -> None:
    """A turn of 0.3 rad about one axis gives 0.3 along that axis."""
    np.testing.assert_allclose(
        rotation_error(np.eye(3), rot(axis, 0.3)), 0.3 * axis, atol=1e-12
    )


def test_error_is_in_the_base_frame() -> None:
    """The target is Rz(0.3) applied after the current pose, so w is [0, 0, 0.3]."""
    current = rot(X, 0.7)
    target = rot(Z, 0.3) @ current
    np.testing.assert_allclose(rotation_error(current, target), [0, 0, 0.3], atol=1e-12)


@pytest.mark.parametrize("w", [[0.1, -0.2, 0.3], [1.0, 0.5, -0.7], [0.0, 0.0, 1e-9]])
def test_composition(w: list[float]) -> None:
    """Building target = Exp(w) @ current and asking for the error returns w."""
    current = rot(X, 0.7) @ rot(Y, -0.4)
    w = np.asarray(w)
    target = rot(w, np.linalg.norm(w)) @ current if np.linalg.norm(w) else current
    np.testing.assert_allclose(rotation_error(current, target), w, atol=1e-12)


def test_large_angle() -> None:
    """2.5 rad about a tilted axis comes back unchanged (angle above pi/2)."""
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    np.testing.assert_allclose(
        rotation_error(np.eye(3), rot(axis, 2.5)), 2.5 * axis, atol=1e-12
    )


def test_half_turn() -> None:
    """At exactly pi the sign is ambiguous, but length and axis are right."""
    err = rotation_error(np.eye(3), rot(X, np.pi))
    np.testing.assert_allclose(np.abs(err), [np.pi, 0, 0], atol=1e-9)
