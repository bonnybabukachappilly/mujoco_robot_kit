"""Tests for SerialArm, using the shipped Nova 5."""

import mujoco
import numpy as np
import pytest

from mujoco_robot_kit.kinematics.rotation import rotation_exp
from mujoco_robot_kit.robots.dobot.nova5 import Nova5

TARGET = np.radians([30, -20, -80, 0, 75, 45])
DOWN = np.array([0.0, 0.0, -0.15])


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


def run(arm: Nova5, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Step until the planned move is finished."""
    for _ in range(5000):
        if not arm.is_busy:
            return
        arm.update()
        mujoco.mj_step(model, data)
    pytest.fail("the move never finished")


def test_move_j_only_plans() -> None:
    arm, _, data = make_arm()
    arm.reset()
    # Largest step is 45 deg at 100 deg/s, times the quintic peak factor.
    assert arm.move_j(TARGET) == pytest.approx(1.875 * 45 / 100)
    assert arm.is_busy
    np.testing.assert_allclose(data.ctrl, arm.home)


def test_move_j_reaches_the_target() -> None:
    arm, model, data = make_arm()
    arm.reset()
    duration = arm.move_j(TARGET)
    run(arm, model, data)
    assert data.time >= duration
    np.testing.assert_allclose(data.ctrl, TARGET)
    for _ in range(500):
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(arm.q, TARGET, atol=0.02)


def test_move_starts_from_the_command() -> None:
    arm, _, data = make_arm()
    arm.reset()
    data.qpos[:] += 0.1
    arm.move_j(TARGET)
    arm.update()
    np.testing.assert_allclose(data.ctrl, arm.home)


@pytest.mark.parametrize(
    "target",
    [[0] * 5, [0, 0, 3.0, 0, 0, 0], [0, 0, np.nan, 0, 0, 0]],
)
def test_bad_target_is_rejected(target: list[float]) -> None:
    arm, _, _ = make_arm()
    arm.reset()
    with pytest.raises(ValueError):
        arm.move_j(target)
    assert not arm.is_busy


def test_reset_cancels_the_move() -> None:
    arm, _, data = make_arm()
    arm.reset()
    arm.move_j(TARGET)
    arm.reset()
    assert not arm.is_busy
    arm.update()
    np.testing.assert_allclose(data.ctrl, arm.home)


def test_move_l_only_plans() -> None:
    arm, _, data = make_arm()
    arm.reset()
    pos, _ = arm.chain.forward(data.ctrl)
    # 0.15 m at 0.25 m/s is the slowest limit, times the quintic peak factor.
    assert arm.move_l(pos + DOWN) == pytest.approx(1.875 * 0.15 / 0.25, rel=1e-3)
    np.testing.assert_allclose(data.ctrl, arm.home)


def test_move_l_follows_a_straight_line() -> None:
    arm, model, data = make_arm()
    arm.reset()
    start_pos, start_rot = arm.chain.forward(data.ctrl)
    arm.move_l(start_pos + DOWN)
    while arm.is_busy:
        arm.update()
        pos, rot = arm.chain.forward(data.ctrl)
        np.testing.assert_allclose(pos[:2], start_pos[:2], atol=1e-3)
        np.testing.assert_allclose(rot, start_rot, atol=2e-3)
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(pos, start_pos + DOWN, atol=2e-4)


def test_move_l_turns_in_the_base_frame() -> None:
    arm, model, data = make_arm()
    arm.reset()
    pos, rot = arm.chain.forward(data.ctrl)
    target = rotation_exp([0, 0, np.pi / 2]) @ rot
    arm.move_l(pos, target)
    run(arm, model, data)
    end_pos, end_rot = arm.chain.forward(data.ctrl)
    np.testing.assert_allclose(end_pos, pos, atol=2e-4)
    np.testing.assert_allclose(end_rot, target, atol=2e-3)


def test_unreachable_line_moves_nothing() -> None:
    arm, _, data = make_arm()
    arm.reset()
    with pytest.raises(ValueError, match="unreachable"):
        arm.move_l([2.0, 0.0, 0.5])
    assert not arm.is_busy
    np.testing.assert_allclose(data.ctrl, arm.home)


@pytest.mark.parametrize(
    ("pos", "rot"),
    [
        ([0, 0], None),
        ([np.nan, 0, 0.5], None),
        ([0.45, -0.135, 0.5], 2 * np.eye(3)),
        ([0.45, -0.135, 0.5], np.diag([1, 1, -1])),
    ],
)
def test_bad_line_target_is_rejected(pos: list, rot: np.ndarray | None) -> None:
    arm, _, _ = make_arm()
    arm.reset()
    with pytest.raises(ValueError, match="must be"):
        arm.move_l(pos, rot)
    assert not arm.is_busy
