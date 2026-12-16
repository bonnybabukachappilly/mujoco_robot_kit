"""A 3-joint planar arm with a closed-form tip position, used as a test model."""

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray

LINKS = (0.4, 0.3, 0.2)  # m
BASE_POS = (0.1, 0.0, 0.5)  # m, in the world frame
JOINTS = ["j1", "j2", "j3"]

XML = f"""
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="{BASE_POS[0]} {BASE_POS[1]} {BASE_POS[2]}">
      <body name="link1">
        <joint name="j1" type="hinge" axis="0 -1 0"/>
        <geom type="capsule" fromto="0 0 0 {LINKS[0]} 0 0" size="0.02"/>
        <body name="link2" pos="{LINKS[0]} 0 0">
          <joint name="j2" type="hinge" axis="0 -1 0"/>
          <geom type="capsule" fromto="0 0 0 {LINKS[1]} 0 0" size="0.02"/>
          <body name="link3" pos="{LINKS[1]} 0 0">
            <joint name="j3" type="hinge" axis="0 -1 0"/>
            <geom type="capsule" fromto="0 0 0 {LINKS[2]} 0 0" size="0.02"/>
            <site name="tip" pos="{LINKS[2]} 0 0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def make_model() -> mujoco.MjModel:
    """Build the planar arm model."""
    return mujoco.MjModel.from_xml_string(XML)


def tip_in_base(q: ArrayLike) -> NDArray[np.float64]:
    """Closed-form tip position in the base frame for joint angles q."""
    phi = np.cumsum(np.asarray(q, dtype=float))
    return np.array([np.dot(LINKS, np.cos(phi)), 0.0, np.dot(LINKS, np.sin(phi))])
