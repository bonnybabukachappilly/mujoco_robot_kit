"""Tests for Chain on a real 6-axis arm, the Dobot Nova 5 (kinematics only)."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from test_chain_jacobian import numeric_jacobian

import mujoco_robot_kit
from mujoco_robot_kit.kinematics.chain import Chain

MODEL = Path(mujoco_robot_kit.__file__).parent / "robots/dobot/nova5/nova5.xml"
JOINTS = [f"joint_{i}" for i in range(1, 7)]
HOME = np.radians([0, 0, -90, 0, 90, 0])

OFFSETS_DEG = [
    [20, -15, 10, 25, -20, 30],
    [-30, 10, -20, 15, 25, -40],
    [5, 5, 5, 5, 5, 5],
]


def make_chain() -> Chain:
    """Build a Chain on the Nova 5 from base_link to the flange site."""
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    return Chain(model, JOINTS, base="base_link", tip="flange")


def test_builds_with_six_joints_and_the_published_limits() -> None:
    """Six joints, with ranges taken from the model."""
    chain = make_chain()
    limits = np.array([6.28, 3.14, 2.79, 6.28, 6.28, 6.28])
    assert chain.n == 6
    np.testing.assert_allclose(chain.q_min, -limits)
    np.testing.assert_allclose(chain.q_max, limits)


def test_zero_pose_is_the_stretched_arm() -> None:
    """Brief section 6: flange at [0, -0.2233, 1.09], tool Z pointing along -Y."""
    pos, rot = make_chain().forward(np.zeros(6))
    np.testing.assert_allclose(pos, [0, -0.2233, 1.09], atol=1e-3)
    np.testing.assert_allclose(rot[:, 2], [0, -1, 0], atol=1e-4)


def test_home_pose_points_the_tool_down() -> None:
    """Brief section 6: flange at [0.45, -0.135, 0.552], tool Z pointing down."""
    pos, rot = make_chain().forward(HOME)
    np.testing.assert_allclose(pos, [0.45, -0.135, 0.552], atol=1e-3)
    np.testing.assert_allclose(rot[:, 2], [0, 0, -1], atol=1e-4)


@pytest.mark.parametrize("offset_deg", [[0] * 6, OFFSETS_DEG[0]])
def test_jacobian_matches_finite_differences(offset_deg: list[float]) -> None:
    """On a real arm with rotated joint frames the Jacobian still agrees."""
    chain = make_chain()
    q = HOME + np.radians(offset_deg)
    np.testing.assert_allclose(
        chain.jacobian(q), numeric_jacobian(chain, list(q)), atol=1e-6
    )


@pytest.mark.parametrize("offset_deg", OFFSETS_DEG)
def test_ik_round_trip_from_the_home_seed(offset_deg: list[float]) -> None:
    """IK finds the pose and stays on the same solution as the original angles."""
    chain = make_chain()
    q_true = HOME + np.radians(offset_deg)
    pos, rot = chain.forward(q_true)
    q = chain.solve_ik(pos, rot, HOME)
    pos_back, rot_back = chain.forward(q)
    np.testing.assert_allclose(pos_back, pos, atol=1e-4)
    np.testing.assert_allclose(rot_back, rot, atol=1e-3)
    np.testing.assert_allclose(q, q_true, atol=np.radians(0.1))


def test_ik_straight_down_keeps_the_orientation() -> None:
    """A 0.15 m move down from home, the move_l case in the brief."""
    chain = make_chain()
    pos, rot = chain.forward(HOME)
    target = pos + np.array([0.0, 0.0, -0.15])
    q = chain.solve_ik(target, rot, HOME)
    pos_back, rot_back = chain.forward(q)
    np.testing.assert_allclose(pos_back, target, atol=1e-4)
    np.testing.assert_allclose(rot_back, rot, atol=1e-3)


def test_unreachable_target_raises() -> None:
    """A point 3 m away is outside the 0.7 m reach."""
    with pytest.raises(ValueError, match="did not converge"):
        make_chain().solve_ik([3.0, 0.0, 0.0], np.eye(3), HOME)


def test_model_has_the_contract_names() -> None:
    """Sites base and flange exist, and the actuators are in order."""
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    assert model.site("base").id >= 0
    assert model.site("flange").id >= 0
    names = [model.actuator(i).name for i in range(model.nu)]
    assert names == [f"actuator_{i}" for i in range(1, 7)]
