import numpy as np
import pytest

from mujoco_robot_kit.kinematics.rotation import rotation_error, rotation_exp


def test_zero_vector_is_identity():
    np.testing.assert_allclose(rotation_exp([0.0, 0.0, 0.0]), np.eye(3))


def test_quarter_turn_about_z_maps_x_to_y():
    r = rotation_exp([0.0, 0.0, np.pi / 2])
    np.testing.assert_allclose(r @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    "w", [[0.3, 0.0, 0.0], [0.2, -0.5, 0.9], [1e-8, 0.0, 0.0], [0.0, 3.0, 0.0]]
)
def test_rotation_error_recovers_the_vector(w):
    r = rotation_exp(w)

    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(rotation_error(np.eye(3), r), w, atol=1e-9)
