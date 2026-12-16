"""Check that the planar test model agrees with its closed-form formula."""

import mujoco
import numpy as np
import pytest
from planar import BASE_POS, JOINTS, make_model, tip_in_base  # type: ignore


def test_model_has_three_named_joints() -> None:
    """The model has the joints j1, j2, j3 in this order."""
    model = make_model()
    assert model.njnt == 3
    assert [model.joint(i).name for i in range(model.njnt)] == JOINTS


@pytest.mark.parametrize("q", [[0, 0, 0], [0.3, -0.5, 0.8], [1.2, 0.4, -0.9]])
def test_tip_matches_formula(q: list[float]) -> None:
    """MuJoCo's tip position equals base position plus the formula."""
    model = make_model()
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(
        data.site("tip").xpos, np.array(BASE_POS) + tip_in_base(q), atol=1e-12
    )


def test_positive_angle_lifts_the_arm() -> None:
    """A quarter turn of j1 points the whole arm straight up (+z)."""
    model = make_model()
    data = mujoco.MjData(model)
    data.qpos[:] = [np.pi / 2, 0, 0]
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.site("tip").xpos, [0.1, 0.0, 1.4], atol=1e-12)
