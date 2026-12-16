"""Tests for Chain.jacobian."""

import mujoco
import numpy as np
import pytest
from planar import JOINTS, LINKS, XML

from mujoco_robot_kit.kinematics.chain import Chain

Q_SAMPLES = [[0, 0, 0], [0.3, -0.5, 0.8], [1.2, 0.4, -0.9]]
TURN_BASE = '<body name="base" euler="0 0 1.5707963267948966"'
H = 1e-6


def make_chain(xml: str = XML, joints: list[str] = JOINTS) -> Chain:
    """Build a Chain on the planar arm, optionally from changed XML."""
    model = mujoco.MjModel.from_xml_string(xml)
    return Chain(model, joints, base="base", tip="tip")


def planar_jacobian(q: list[float]) -> np.ndarray:
    """Closed-form Jacobian of the planar arm, in the base frame."""
    phi = np.cumsum(q)
    jac = np.zeros((6, 3))
    for i in range(3):
        jac[0, i] = -np.dot(LINKS[i:], np.sin(phi[i:]))
        jac[2, i] = np.dot(LINKS[i:], np.cos(phi[i:]))
        jac[4, i] = -1.0
    return jac


def numeric_jacobian(chain: Chain, q: list[float]) -> np.ndarray:
    """Jacobian from central differences of chain.forward."""
    q = np.asarray(q, dtype=float)
    _, rot = chain.forward(q)
    columns = []
    for i in range(chain.n):
        step = np.zeros(chain.n)
        step[i] = H
        p_hi, r_hi = chain.forward(q + step)
        p_lo, r_lo = chain.forward(q - step)
        linear = (p_hi - p_lo) / (2 * H)
        skew = (r_hi - r_lo) / (2 * H) @ rot.T
        angular = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        columns.append(np.concatenate([linear, angular]))
    return np.array(columns).T


def test_shape() -> None:
    """The Jacobian has 6 rows and one column per joint."""
    assert make_chain().jacobian([0.1, 0.2, 0.3]).shape == (6, 3)


@pytest.mark.parametrize("q", Q_SAMPLES)
def test_matches_closed_form(q: list[float]) -> None:
    """The Jacobian equals the hand-derived planar formula."""
    np.testing.assert_allclose(make_chain().jacobian(q), planar_jacobian(q), atol=1e-12)


@pytest.mark.parametrize("q", Q_SAMPLES)
def test_matches_finite_differences(q: list[float]) -> None:
    """The Jacobian agrees with numerical derivatives of forward()."""
    chain = make_chain()
    np.testing.assert_allclose(chain.jacobian(q), numeric_jacobian(chain, q), atol=1e-7)


def test_rotated_base_gives_the_same_result() -> None:
    """Turning the base in the world must not change the base-frame Jacobian."""
    turned = XML.replace('<body name="base"', TURN_BASE)
    assert turned != XML
    q = [0.3, -0.5, 0.8]
    np.testing.assert_allclose(
        make_chain(turned).jacobian(q), make_chain().jacobian(q), atol=1e-12
    )


def test_columns_follow_the_joint_order() -> None:
    """Listing the joints in reverse order reverses the columns."""
    q = [0.3, -0.5, 0.8]
    forward_order = make_chain().jacobian(q)
    reverse_order = make_chain(joints=["j3", "j2", "j1"]).jacobian(q[::-1])
    np.testing.assert_allclose(reverse_order, forward_order[:, ::-1], atol=1e-12)


def test_result_is_a_copy() -> None:
    """A returned Jacobian does not change on later calls."""
    chain = make_chain()
    first = chain.jacobian([0.3, -0.5, 0.8])
    saved = first.copy()
    chain.jacobian([1.2, 0.4, -0.9])
    np.testing.assert_array_equal(first, saved)
