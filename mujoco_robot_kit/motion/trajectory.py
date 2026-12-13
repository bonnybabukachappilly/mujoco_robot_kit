"""Joint-space and straight-line motion trajectory planning utilities.

Provides quintic time-scaling (`quintic_blend`), minimum-duration timing
under joint, linear, and angular speed limits (`joint_duration`,
`line_duration`), straight-line sampling fractions (`line_fractions`), and
immutable trajectory containers (`JointTrajectory`, `plan_joint_move`,
`PathTrajectory`, `plan_line_move`).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Peak speed of the quintic blend divided by its average speed.
PEAK_TO_AVERAGE = 1.875

# Spacing of the IK samples along a straight line.
LINEAR_STEP = 0.005  # m
ANGULAR_STEP: np.float64 = np.radians(2.0)

# A larger joint change between two samples means IK switched solution.
MAX_JOINT_STEP = 0.5  # rad


def quintic_blend(t: float) -> float:
    """Map a normalized time fraction to a path fraction using a quintic blend.

    Evaluates the quintic time-scaling polynomial:

        s(τ) = 10τ³ - 15τ⁴ + 6τ⁵

    for a normalized time parameter τ clamped to [0.0, 1.0]. Both velocity
    and acceleration are zero at the start (τ = 0) and end (τ = 1) of the
    blend.

    Parameters
    ----------
    t : float
        Normalized time fraction (elapsed time divided by total duration). Values
        outside [0.0, 1.0] are clamped to that range.

    Returns
    -------
    float
        Path (position) fraction in [0.0, 1.0].
    """
    tau: float = min(max(t, 0.0), 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)


def joint_duration(q_start: ArrayLike, q_end: ArrayLike, vmax: ArrayLike) -> float:
    """Compute the shortest duration that keeps every joint at or below vmax.

    For a quintic blend s(τ) = 10τ³ - 15τ⁴ + 6τ⁵ over normalized time
    τ = t / T in [0, 1], the derivative is:

        s'(τ) = 30τ² - 60τ³ + 30τ⁴

    which peaks at τ = 0.5 with s'(0.5) = 1.875 (`PEAK_TO_AVERAGE`). Joint
    speed is |Δq| * s'(τ) / T, so keeping peak speed within `vmax` requires:

        T >= 1.875 * max(|q_end - q_start| / vmax)

    Parameters
    ----------
    q_start : ArrayLike
        Starting joint positions in radians (1-D sequence of length N).
    q_end : ArrayLike
        Ending joint positions in radians (1-D sequence of length N).
    vmax : ArrayLike
        Maximum allowed joint speed in rad/s, either a positive scalar or a
        1-D array of positive values with the same length as `q_start`.

    Returns
    -------
    float
        Minimum trajectory duration T in seconds.

    Raises
    ------
    ValueError
        If `q_start` and `q_end` are not non-empty 1-D arrays of equal shape,
        if `vmax` is neither scalar nor matching `q_start` shape, if joint
        positions are non-finite, or if `vmax` has non-positive entries.
    """
    q0: NDArray = np.asarray(q_start, dtype=float)
    q1: NDArray = np.asarray(q_end, dtype=float)
    limit: NDArray = np.asarray(vmax, dtype=float)

    if q0.ndim != 1 or q0.size == 0 or q0.shape != q1.shape:
        raise ValueError("q_start and q_end must be 1-D and the same length")

    if limit.shape not in ((), q0.shape):
        raise ValueError("vmax must be a scalar or one value per joint")

    if not (np.isfinite(q0).all() and np.isfinite(q1).all()):
        raise ValueError("joint positions must be finite")

    if not (limit > 0).all():
        raise ValueError("vmax must be positive")

    return float(PEAK_TO_AVERAGE * np.max(np.abs(q1 - q0) / limit))


@dataclass(frozen=True, eq=False)
class JointTrajectory:
    """A planned joint move. Build it with plan_joint_move().

    Attributes
    ----------
    q_start : NDArray[np.float64]
        Starting joint positions in radians (1-D array of length N).
    q_end : NDArray[np.float64]
        Ending joint positions in radians (1-D array of length N).
    duration : float
        Total trajectory duration T in seconds.
    """

    q_start: NDArray[np.float64]
    q_end: NDArray[np.float64]
    duration: float

    def sample(self, t: float) -> NDArray[np.float64]:
        """Evaluate joint positions at elapsed time t.

        Interpolates smoothly using the quintic blend s(τ):

            q(t) = q_start + s(t / duration) * (q_end - q_start)

        Returns a copy of `q_end` immediately if `duration` is zero or if
        `t >= duration`.

        Parameters
        ----------
        t : float
            Elapsed time in seconds from the start of the trajectory.

        Returns
        -------
        NDArray[np.float64]
            Joint positions at time `t` in radians (1-D array of length N).
        """
        if self.duration == 0.0 or t >= self.duration:
            return self.q_end.copy()

        blend: float = quintic_blend(t / self.duration)

        return self.q_start + blend * (self.q_end - self.q_start)


def plan_joint_move(
    q_start: ArrayLike, q_end: ArrayLike, vmax: ArrayLike
) -> JointTrajectory:
    """Plan a time-scaled quintic joint trajectory between two configurations.

    Computes the minimum duration that respects `vmax` via `joint_duration` and
    returns a `JointTrajectory` holding float64 copies of `q_start` and `q_end`.

    Parameters
    ----------
    q_start : ArrayLike
        Starting joint positions in radians (1-D sequence of length N).
    q_end : ArrayLike
        Ending joint positions in radians (1-D sequence of length N).
    vmax : ArrayLike
        Maximum allowed joint speed in rad/s, either a positive scalar or a
        1-D sequence of positive values matching `q_start` length.

    Returns
    -------
    JointTrajectory
        Planned trajectory object ready to sample over elapsed time.
    """
    duration: float = joint_duration(q_start, q_end, vmax)
    return JointTrajectory(
        np.array(q_start, dtype=float),
        np.array(q_end, dtype=float),
        duration,
    )


def line_fractions(distance: float, angle: float = 0.0) -> NDArray[np.float64]:
    """Compute path fractions in [0.0, 1.0] for sampling a straight move for IK.

    Determines the number of segments needed so neither linear displacement nor
    angular rotation per step exceeds `LINEAR_STEP` or `ANGULAR_STEP`, then
    returns evenly spaced fractions including both endpoints (`0.0` and `1.0`).
    A small `1e-9` offset prevents floating-point inaccuracies like `20.000000000000004`
    from creating an extra segment.

    Parameters
    ----------
    distance : float
        Total straight-line Cartesian translation distance along the move.
    angle : float, optional
        Total angular rotation over the move, by default 0.0.

    Returns
    -------
    NDArray[np.float64]
        1-D array of `segments + 1` evenly spaced path fractions from `0.0` to
        `1.0` (at least `[0.0, 1.0]` when `segments == 1`).
    """
    count = max(distance / LINEAR_STEP, angle / ANGULAR_STEP)

    segments: int = max(1, int(np.ceil(count - 1e-9)))

    return np.linspace(0.0, 1.0, segments + 1)


def line_duration(
    q_path: ArrayLike,
    distance: float,
    angle: float,
    vmax: ArrayLike,
    linear_speed: float = 0.25,
    angular_speed: float = np.radians(90.0),
) -> float:
    """Compute move duration respecting linear, angular, and joint speed limits.

    Evaluates the slowest time requirement across Cartesian translation,
    orientation rotation, and per-joint motion along `q_path` (which holds one
    row of joint positions per line fraction), then scales by `PEAK_TO_AVERAGE`
    to account for the smooth velocity profile peak. Also verifies that no
    consecutive waypoint step exceeds `MAX_JOINT_STEP`.

    Parameters
    ----------
    q_path : ArrayLike
        2-D array or sequence of shape `(M, N)` (`M >= 2`) containing finite
        joint positions for each sampled line fraction across `N` joints.
    distance : float
        Total straight-line Cartesian translation distance.
    angle : float
        Total angular rotation over the move (in radians, matching `angular_speed`).
    vmax : ArrayLike
        Maximum allowed joint speed (in joint velocity units per second, e.g.,
        rad/s), scalar or broadcastable to joint steps.
    linear_speed : float, optional
        Target maximum Cartesian linear speed in distance units per second,
        by default 0.25.
    angular_speed : float, optional
        Target maximum angular speed in rad/s, by default `np.radians(90.0)`.

    Returns
    -------
    float
        Trajectory duration in seconds scaled by `PEAK_TO_AVERAGE` for the
        limiting constraint.

    Raises
    ------
    ValueError
        If `q_path` is not a 2-D array with at least two finite rows, if any
        consecutive joint step exceeds `MAX_JOINT_STEP`, or if any entry in
        `vmax` is not positive.
    """
    path: NDArray[np.floating] = np.asarray(q_path, dtype=float)
    if path.ndim != 2 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("q_path must be at least two rows of finite joints")

    steps: NDArray[np.floating] = np.abs(np.diff(path, axis=0))
    if steps.max() > MAX_JOINT_STEP:
        raise ValueError("joint jump along the line, the arm would flip")

    limit: NDArray[np.floating] = np.asarray(vmax, dtype=float)
    if not (limit > 0).all():
        raise ValueError("vmax must be positive")
    if linear_speed <= 0 or angular_speed <= 0:
        raise ValueError("speeds must be positive")

    joint_time: np.floating = np.max(steps * len(steps) / limit)
    slowest: float | np.floating = max(  # type: ignore
        distance / linear_speed, angle / angular_speed, joint_time
    )

    return float(PEAK_TO_AVERAGE * slowest)


@dataclass(frozen=True, eq=False)
class PathTrajectory:
    """A planned move through rows of joint positions. See plan_line_move().

    Attributes
    ----------
    q_path : NDArray[np.float64]
        2-D array of joint configurations along the path, one row per sample.
    duration : float
        Total trajectory duration in seconds.
    """

    q_path: NDArray[np.float64]
    duration: float

    def sample(self, t: float) -> NDArray[np.float64]:
        """Evaluate joint positions at elapsed time t, held at both ends.

        Maps `t` through `quintic_blend` to a continuous segment index `x` in
        `[0, segments]` and linearly interpolates between adjacent rows of
        `q_path`. Times `t <= 0` blend to the first row (`s = 0`), times
        `t >= duration` (or zero duration) return a copy of the last row.

        Parameters
        ----------
        t : float
            Elapsed time in seconds from the start of the trajectory.

        Returns
        -------
        NDArray[np.float64]
            Interpolated 1-D joint position vector at time `t`.
        """
        if self.duration == 0.0 or t >= self.duration:
            return self.q_path[-1].copy()

        segments: int = len(self.q_path) - 1

        x: float = quintic_blend(t / self.duration) * segments
        i: int = min(int(x), segments - 1)
        return self.q_path[i] + (x - i) * (self.q_path[i + 1] - self.q_path[i])


def plan_line_move(
    q_path: ArrayLike,
    distance: float,
    angle: float,
    vmax: ArrayLike,
    linear_speed: float = 0.25,
    angular_speed: float = np.radians(90.0),
) -> PathTrajectory:
    """Plan a move along joint rows solved at line_fractions().

    Computes the trajectory duration via `line_duration` using the Cartesian
    translation, rotation, and joint speed limits, then returns a
    `PathTrajectory` storing a float64 copy of `q_path` and that duration.

    Parameters
    ----------
    q_path : ArrayLike
        2-D sequence of joint configurations along the line move (one row per
        sampled fraction from `line_fractions()`).
    distance : float
        Total straight-line Cartesian translation distance.
    angle : float
        Total angular rotation over the move (in radians).
    vmax : ArrayLike
        Maximum allowed joint speed (scalar or per-joint sequence).
    linear_speed : float, optional
        Target maximum Cartesian linear speed, by default 0.25.
    angular_speed : float, optional
        Target maximum angular speed in rad/s, by default `np.radians(90.0)`.

    Returns
    -------
    PathTrajectory
        Planned path trajectory ready to sample over elapsed time.
    """
    duration: float = line_duration(
        q_path, distance, angle, vmax, linear_speed, angular_speed
    )
    return PathTrajectory(np.array(q_path, dtype=float), duration)
