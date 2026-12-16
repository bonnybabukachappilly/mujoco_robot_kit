"""Tests for mujoco_robot_kit.kinematics.chain.Chain."""

import mujoco
import numpy as np
import pytest
from planar import JOINTS, make_model  # type: ignore

from mujoco_robot_kit.kinematics.chain import Chain

# Two separate bodies: "a" has a free joint, "b" has a hinge.
# Neither is below the other.
SIBLINGS_XML = """
<mujoco>
  <worldbody>
    <body name="a" pos="0 0 1">
      <freejoint name="free"/>
      <geom type="sphere" size="0.1"/>
      <site name="sa"/>
    </body>
    <body name="b" pos="1 0 1">
      <joint name="h" type="hinge" axis="0 0 1"/>
      <geom type="sphere" size="0.1"/>
      <site name="sb"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_resolves_the_planar_arm() -> None:
    """The planar arm gives three joints with addresses 0, 1, 2."""
    chain = Chain(make_model(), JOINTS, base="base", tip="tip")
    assert chain.n == 3
    np.testing.assert_array_equal(chain.qpos_adr, [0, 1, 2])
    np.testing.assert_array_equal(chain.dof_adr, [0, 1, 2])


def test_order_follows_the_joint_list() -> None:
    """Addresses come out in the order the caller listed the joints."""
    chain = Chain(make_model(), ["j3", "j2", "j1"], base="base", tip="tip")
    np.testing.assert_array_equal(chain.qpos_adr, [2, 1, 0])


@pytest.mark.parametrize(
    ("joints", "base", "tip", "message"),
    [
        (["j1", "nope"], "base", "tip", "no joint named"),
        (["j1"], "nope", "tip", "no body named"),
        (["j1"], "base", "nope", "no site named"),
    ],
)
def test_unknown_name_is_rejected(
    joints: list[str], base: str, tip: str, message: str
) -> None:
    """A name that is not in the model raises ValueError naming the kind."""
    with pytest.raises(ValueError, match=message):
        Chain(make_model(), joints, base, tip)


def test_empty_joint_list_is_rejected() -> None:
    """A chain needs at least one joint."""
    with pytest.raises(ValueError, match="at least one"):
        Chain(make_model(), [], "base", "tip")


def test_duplicate_joint_is_rejected() -> None:
    """The same joint twice would make two Jacobian columns for one DOF."""
    with pytest.raises(ValueError, match="duplicate"):
        Chain(make_model(), ["j1", "j1"], "base", "tip")


@pytest.mark.parametrize("joints", [["j1"], ["j2"]])
def test_joint_at_or_above_the_base_is_rejected(joints: list[str]) -> None:
    """With base link2, j1 is above it and j2 sits on it. Both are rejected."""
    with pytest.raises(ValueError, match="not between"):
        Chain(make_model(), joints, base="link2", tip="tip")


def test_tip_not_below_the_base_is_rejected() -> None:
    """A tip on a sibling body is not reachable from the base."""
    model = mujoco.MjModel.from_xml_string(SIBLINGS_XML)
    with pytest.raises(ValueError, match="not below"):
        Chain(model, ["h"], base="a", tip="sb")


def test_free_joint_is_rejected() -> None:
    """Free joints have 7 qpos but 6 dof entries, so they are not allowed."""
    model = mujoco.MjModel.from_xml_string(SIBLINGS_XML)
    with pytest.raises(ValueError, match="hinge or slide"):
        Chain(model, ["free"], base="world", tip="sa")


def test_joint_list_is_copied() -> None:
    """Changing the caller's list afterwards must not change the chain."""
    names = list(JOINTS)
    chain = Chain(make_model(), names, base="base", tip="tip")
    names.append("j4")
    assert chain.n == 3
