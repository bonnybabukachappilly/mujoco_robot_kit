"""Tests for Chain.forward."""

import mujoco
import numpy as np
import pytest
from planar import JOINTS, XML, tip_in_base

from mujoco_robot_kit.kinematics.chain import Chain

Q_SAMPLES = [[0, 0, 0], [0.3, -0.5, 0.8], [1.2, 0.4, -0.9]]
TURN_BASE = '<body name="base" euler="0 0 1.5707963267948966"'


def make_chain(xml: str = XML) -> Chain:
    """Build a Chain on the planar arm, optionally from changed XML."""
    model = mujoco.MjModel.from_xml_string(xml)
    return Chain(model, JOINTS, base="base", tip="tip")


def world_tip(xml: str, q: list[float]) -> np.ndarray:
    """Tip position in the world frame, straight from MuJoCo."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    return data.site("tip").xpos.copy()


@pytest.mark.parametrize("q", Q_SAMPLES)
def test_position_matches_formula(q: list[float]) -> None:
    """The tip position in the base frame equals the closed-form formula."""
    pos, _ = make_chain().forward(q)
    np.testing.assert_allclose(pos, tip_in_base(q), atol=1e-12)


@pytest.mark.parametrize("q", Q_SAMPLES)
def test_rotation_follows_the_last_link(q: list[float]) -> None:
    """The tip x axis points along the last link, and R is a rotation matrix."""
    _, rot = make_chain().forward(q)
    phi = np.sum(q)
    np.testing.assert_allclose(rot[:, 0], [np.cos(phi), 0, np.sin(phi)], atol=1e-12)
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert np.linalg.det(rot) == pytest.approx(1.0)


def test_rotated_base_gives_the_same_result() -> None:
    """Turning the base in the world must not change the base-frame pose."""
    turned = XML.replace('<body name="base"', TURN_BASE)
    q = [0.3, -0.5, 0.8]
    # Guard: the world pose really differs, so this test can fail.
    assert not np.allclose(world_tip(XML, q), world_tip(turned, q))
    pos_a, rot_a = make_chain().forward(q)
    pos_b, rot_b = make_chain(turned).forward(q)
    np.testing.assert_allclose(pos_b, pos_a, atol=1e-12)
    np.testing.assert_allclose(rot_b, rot_a, atol=1e-12)


def test_results_do_not_change_on_later_calls() -> None:
    """A returned pose is a copy, not a view into the scratch data."""
    chain = make_chain()
    pos, rot = chain.forward([0.3, -0.5, 0.8])
    pos_saved, rot_saved = pos.copy(), rot.copy()
    chain.forward([1.2, 0.4, -0.9])
    np.testing.assert_array_equal(pos, pos_saved)
    np.testing.assert_array_equal(rot, rot_saved)


@pytest.mark.parametrize("q", [[0, 0], [0, 0, 0, 0], [0, 0, np.nan], [[0, 0, 0]]])
def test_bad_q_is_rejected(q: list) -> None:
    """Wrong length, wrong shape or NaN raises ValueError."""
    with pytest.raises(ValueError):
        make_chain().forward(q)
