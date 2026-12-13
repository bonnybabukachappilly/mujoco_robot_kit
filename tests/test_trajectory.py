"""Unit tests for joint-space and straight-line trajectory planning functions.

Verifies quintic time-scaling behavior, minimum-duration calculations under
joint, linear, and angular speed limits, array immutability on plan creation,
sampling edge cases, and input validation errors for
``mujoco_robot_kit.motion.trajectory``.
"""

from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

from mujoco_robot_kit.motion.trajectory import (
    JointTrajectory,
    PathTrajectory,
    joint_duration,
    line_duration,
    line_fractions,
    plan_joint_move,
    plan_line_move,
    quintic_blend,
)

VMAX: np.float64 = np.radians(100.0)
ZERO: NDArray[np.float64] = np.zeros(6)
HOME: NDArray[np.float64] = np.radians([0, 0, -90, 0, 90, 0])


def test_blend_ends_middle_and_clamping() -> None:
    """Verify quintic blend values at boundaries, midpoint, and clamping."""
    assert quintic_blend(0.0) == 0.0
    assert quintic_blend(0.5) == pytest.approx(0.5)
    assert quintic_blend(1.0) == 1.0
    assert quintic_blend(-1.0) == 0.0
    assert quintic_blend(2.0) == 1.0


def test_duration_zero_to_home() -> None:
    """Verify joint move duration calculation from ZERO to HOME pose."""
    # 1.875 * 90 deg / 100 deg/s
    assert joint_duration(ZERO, HOME, VMAX) == pytest.approx(1.6875)


def test_per_joint_speed_limit() -> None:
    """Verify per-joint vmax limits select the slowest joint duration."""
    assert joint_duration([0, 0], [1, 1], [1.0, 0.5]) == pytest.approx(3.75)


def test_sample_start_middle_end() -> None:
    """Verify JointTrajectory.sample across start, midpoint, and clamped times."""
    plan: JointTrajectory = plan_joint_move(ZERO, HOME, VMAX)
    np.testing.assert_allclose(plan.sample(0.0), ZERO)
    np.testing.assert_allclose(plan.sample(plan.duration / 2), HOME / 2)
    np.testing.assert_allclose(plan.sample(plan.duration), HOME)
    np.testing.assert_allclose(plan.sample(plan.duration + 5), HOME)
    np.testing.assert_allclose(plan.sample(-5), ZERO)


def test_peak_speed_reaches_but_does_not_exceed_vmax() -> None:
    """Verify numerical peak joint speed matches vmax without exceeding it."""
    plan: JointTrajectory = plan_joint_move(ZERO, HOME, VMAX)
    times: NDArray[np.float64] = np.linspace(0, plan.duration, 2001)
    q: NDArray[np.float64] = np.array([plan.sample(t) for t in times])
    speed = np.abs(np.diff(q, axis=0)) / np.diff(times)[:, None]
    assert speed.max() <= VMAX + 1e-9
    assert speed.max() == pytest.approx(VMAX, rel=1e-4)


def test_move_to_same_pose() -> None:
    """Verify zero-distance moves give zero duration and return target pose."""
    plan: JointTrajectory = plan_joint_move(HOME, HOME, VMAX)
    assert plan.duration == 0.0
    np.testing.assert_allclose(plan.sample(0.0), HOME)


def test_plan_does_not_share_the_callers_arrays() -> None:
    """Verify mutating caller input arrays does not alter stored poses."""
    target: NDArray[np.float64] = HOME.copy()
    plan: JointTrajectory = plan_joint_move(ZERO, target, VMAX)
    target[:] = 0
    np.testing.assert_allclose(plan.q_end, HOME)


@pytest.mark.parametrize(
    ("q_start", "q_end", "vmax"),
    [
        ([0, 0], [1], 1.0),
        ([], [], 1.0),
        ([0, 0], [1, 1], [1.0]),
        ([0, 0], [1, 1], 0.0),
        ([0, 0], [1, np.nan], 1.0),
        ([0, 0], [1, 1], np.nan),
    ],
)
def test_bad_input_is_rejected(
    q_start: list[float],
    q_end: list[float],
    vmax: float | list[float],
) -> None:
    """Verify invalid joint shapes, NaNs, or non-positive vmax raise ValueError."""
    with pytest.raises(ValueError):
        joint_duration(q_start, q_end, vmax)


def test_zero_length_move_before_start() -> None:
    """Verify sampling a zero-duration move before t=0 returns target pose."""
    plan: JointTrajectory = plan_joint_move(HOME, HOME, VMAX)
    np.testing.assert_allclose(plan.sample(-1.0), HOME)


def test_line_fractions_spacing() -> None:
    """Verify line_fractions sample counts and zero-length endpoints."""
    assert len(line_fractions(0.1)) == 21
    assert len(line_fractions(0.0, np.radians(90))) == 46
    np.testing.assert_allclose(line_fractions(0.0), [0.0, 1.0])


@pytest.mark.parametrize(
    ("end", "angle", "expected"),
    [
        ([0.2, 0.1], 0.0, 0.75),  # tool speed is slowest
        ([1.5708, 0.0], 0.0, 1.6875),  # a joint is slowest
        ([0.2, 0.1], np.pi, 3.75),  # rotation is slowest
    ],
)
def test_line_duration_takes_the_slowest_limit(
    end: list[float],
    angle: float,
    expected: float,
) -> None:
    """Verify line_duration picks the slowest linear, joint, or angular limit."""
    path: ArrayLike = np.outer(line_fractions(0.1), end)
    duration: float = line_duration(path, 0.1, angle, VMAX)
    assert duration == pytest.approx(expected, rel=1e-4)


def test_line_move_samples_along_the_path() -> None:
    """Verify PathTrajectory.sample interpolates along line waypoints."""
    path = np.outer(line_fractions(0.1), [0.2, 0.1])
    plan: PathTrajectory = plan_line_move(path, 0.1, 0.0, VMAX)
    np.testing.assert_allclose(plan.sample(0.0), path[0])
    np.testing.assert_allclose(plan.sample(plan.duration / 2), [0.1, 0.05])
    np.testing.assert_allclose(plan.sample(plan.duration + 5), path[-1])


def test_joint_flip_is_rejected() -> None:
    """Verify large joint step jumps along a line raise ValueError."""
    with pytest.raises(ValueError, match="flip"):
        line_duration([[0.0], [0.6]], 0.005, 0.0, VMAX)


@pytest.mark.parametrize(
    ("q_path", "vmax"),
    [
        ([0.0, 0.1], 1.0),
        ([[0.0]], 1.0),
        ([[0.0], [np.nan]], 1.0),
        ([[0.0], [0.1]], 0.0),
    ],
)
def test_bad_path_is_rejected(q_path: ArrayLike, vmax: Any) -> None:
    """Verify malformed paths, NaNs, and invalid vmax raise ValueError."""
    with pytest.raises(ValueError):
        line_duration(q_path, 0.005, 0.0, vmax)


@pytest.mark.parametrize(
    ("linear_speed", "angular_speed"),
    [(0.0, 1.0), (-0.25, 1.0), (0.25, 0.0)],
)
def test_bad_speed_is_rejected(linear_speed: float, angular_speed: float) -> None:
    """Verify zero or negative tool speeds raise ValueError."""
    with pytest.raises(ValueError, match="speeds"):
        line_duration([[0.0], [0.1]], 0.005, 0.0, 1.0, linear_speed, angular_speed)
