"""Tests for Chain.solve_ik and the joint limits."""

import mujoco
import numpy as np
import pytest
from planar import JOINTS, XML

from mujoco_robot_kit.kinematics.chain import Chain

CASES = [
    ([0.3, -0.5, 0.8], [0.1, -0.3, 0.6]),
    ([1.2, 0.4, -0.9], [1.0, 0.2, -0.7]),
    ([0.5, 0.5, 0.5], [0.3, 0.7, 0.3]),
]
Q_TRUE = [0.3, -0.5, 0.8]
SEED = [0.1, -0.3, 0.6]


def make_chain(xml: str = XML) -> Chain:
    """Build a Chain on the planar arm, optionally from changed XML."""
    model = mujoco.MjModel.from_xml_string(xml)
    return Chain(model, JOINTS, base="base", tip="tip")


def with_range(low: float, high: float) -> str:
    """The planar arm with the same joint range on all three joints."""
    xml = XML.replace('axis="0 -1 0"/>', f'axis="0 -1 0" range="{low} {high}"/>')
    assert xml != XML
    return xml


@pytest.mark.parametrize(("q_true", "seed"), CASES)
def test_round_trip(q_true: list[float], seed: list[float]) -> None:
    """Forward kinematics of the IK result reaches the target pose."""
    chain = make_chain()
    pos, rot = chain.forward(q_true)
    q = chain.solve_ik(pos, rot, seed)
    pos_back, rot_back = chain.forward(q)
    np.testing.assert_allclose(pos_back, pos, atol=1e-4)
    np.testing.assert_allclose(rot_back, rot, atol=1e-3)


def test_seed_at_the_solution_needs_no_iterations() -> None:
    """With max_iter=0 a seed that already solves the target is returned."""
    chain = make_chain()
    pos, rot = chain.forward(Q_TRUE)
    q = chain.solve_ik(pos, rot, Q_TRUE, max_iter=0)
    np.testing.assert_allclose(q, Q_TRUE)


def test_seed_is_not_modified() -> None:
    """solve_ik must not change the caller's array."""
    chain = make_chain()
    pos, rot = chain.forward(Q_TRUE)
    seed = np.array(SEED)
    chain.solve_ik(pos, rot, seed)
    np.testing.assert_array_equal(seed, SEED)


def test_unreachable_target_raises() -> None:
    """A point 2 m away cannot be reached by a 0.9 m arm."""
    with pytest.raises(ValueError, match="did not converge"):
        make_chain().solve_ik([2.0, 0.0, 0.0], np.eye(3), SEED)


def test_too_few_iterations_raises() -> None:
    """One iteration from a seed 0.2 rad away is not enough."""
    chain = make_chain()
    pos, rot = chain.forward(Q_TRUE)
    with pytest.raises(ValueError, match="did not converge"):
        chain.solve_ik(pos, rot, SEED, max_iter=1)


@pytest.mark.parametrize(
    ("pos", "rot"),
    [([0, 0], np.eye(3)), ([0, 0, 0], np.eye(2)), ([0, 0, np.nan], np.eye(3))],
)
def test_bad_target_is_rejected(pos: list[float], rot: np.ndarray) -> None:
    """Wrong shapes and NaN raise ValueError."""
    with pytest.raises(ValueError):
        make_chain().solve_ik(pos, rot, SEED)


def test_limits_are_read_from_the_model() -> None:
    """Limited joints give their range, unlimited ones give infinity."""
    limited = make_chain(with_range(-1.5, 1.5))
    np.testing.assert_array_equal(limited.q_min, [-1.5] * 3)
    np.testing.assert_array_equal(limited.q_max, [1.5] * 3)
    free = make_chain()
    assert np.isinf(free.q_min).all() and (free.q_min < 0).all()
    assert np.isinf(free.q_max).all() and (free.q_max > 0).all()


def test_result_stays_inside_the_limits() -> None:
    """A seed outside the range is clipped, and the solution respects the range."""
    chain = make_chain(with_range(-1.5, 1.5))
    pos, rot = chain.forward([1.2, 0.4, -0.9])
    q = chain.solve_ik(pos, rot, [1.7, 0.2, -0.7])
    assert (q >= -1.5).all() and (q <= 1.5).all()
    np.testing.assert_allclose(chain.forward(q)[0], pos, atol=1e-4)


def test_target_beyond_the_limits_raises() -> None:
    """With joints limited to +-0.1 rad, a far pose cannot be reached."""
    pos, rot = make_chain().forward([1.0, 0.5, 0.5])
    with pytest.raises(ValueError, match="did not converge"):
        make_chain(with_range(-0.1, 0.1)).solve_ik(pos, rot, [0.05, 0.05, 0.05])
