"""Tests for SerialArm, using the shipped Nova 5."""

import mujoco
import numpy as np
import pytest

from mujoco_robot_kit.robots.dobot.nova5 import Nova5


def make_arm() -> tuple[Nova5, mujoco.MjModel, mujoco.MjData]:
    """A Nova 5 bound to a world that holds only its own model."""
    arm = Nova5()
    model = mujoco.MjModel.from_xml_path(str(arm.model_path))
    # The Station will set this; the default Euler is not what the arm needs.
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    arm.bind(model, data)
    return arm, model, data


def test_config_is_in_radians() -> None:
    arm = Nova5()
    np.testing.assert_allclose(arm.home, np.radians([0, 0, -90, 0, 90, 0]))
    np.testing.assert_allclose(arm.max_velocity, np.radians([100] * 6))


def test_bind_moves_nothing() -> None:
    arm, _, data = make_arm()
    np.testing.assert_array_equal(arm.q, np.zeros(6))
    np.testing.assert_array_equal(data.ctrl, np.zeros(6))


def test_reset_goes_home_at_rest() -> None:
    arm, _, data = make_arm()
    data.qvel[:] = 1.0
    arm.reset()
    np.testing.assert_allclose(arm.q, arm.home)
    np.testing.assert_allclose(data.ctrl, arm.home)
    np.testing.assert_array_equal(data.qvel, np.zeros(6))


def test_home_flange_pose() -> None:
    arm, _, _ = make_arm()
    arm.reset()
    pos, _ = arm.chain.forward(arm.q)
    np.testing.assert_allclose(pos, [0.45, -0.135, 0.552], atol=1e-3)


def test_wrong_prefix_is_rejected() -> None:
    _, model, data = make_arm()
    with pytest.raises(ValueError, match="named"):
        Nova5(prefix="left/").bind(model, data)


def test_holds_home_under_gravity() -> None:
    arm, model, data = make_arm()
    arm.reset()
    for _ in range(500):
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(arm.q, arm.home, atol=0.02)
